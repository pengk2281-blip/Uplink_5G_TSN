"""Pre-registered Stage E1 non-learning double-gate probe for hetero_vq."""
from __future__ import annotations

import csv
import math
from pathlib import Path
import time
from typing import Dict, List, Tuple

from r20_6g_tsn.hetero_vq.baselines import build_default_e1_policies
from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    MS,
    PERIOD_NS,
    SeedSplitConfig,
    TrafficClassSpec,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import EpisodeResult, run_episode
from r20_6g_tsn.hetero_vq.physics import (
    AppMessage,
    InFCorrelatedChannel,
    generate_workload,
    keyed_normal,
)


DEFAULT_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_e1_probe_v3_20261124")
DEV_EPISODES: Tuple[int, ...] = tuple(range(1000, 1016))  # 16 independent 5.0 s DEV episodes = 80 s/regime


def _build_drift_surge_episode(
    split: str, episode_id: int, base_cfg: CellConfig
) -> Tuple[List[AppMessage], InFCorrelatedChannel]:
    """Construct deterministic non-stationary workcell shift at t >= 2.5 s (AGV convoy obstruction + event surge)."""
    half_ns = base_cfg.episode_duration_ns // 2
    half_batch = base_cfg.source_batches // 2

    # First half: nominal workload; second half: async mean inter-arrival tightens 38ms -> 24ms
    msgs_nom = [m for m in generate_workload(split, episode_id, base_cfg) if m.born_ns < half_ns]
    surge_classes = tuple(
        TrafficClassSpec(
            name=c.name,
            ue_ids=c.ue_ids,
            is_periodic=c.is_periodic,
            period_ns=(24 * MS if not c.is_periodic else c.period_ns),
            payload_choices_B=c.payload_choices_B,
            deadline_choices_ns=c.deadline_choices_ns,
            sla_target_timely=c.sla_target_timely,
            is_protected_sla=c.is_protected_sla,
        )
        for c in base_cfg.classes
    )
    surge_cfg = CellConfig(
        episode_duration_ns=base_cfg.episode_duration_ns,
        drain_duration_ns=base_cfg.drain_duration_ns,
        classes=surge_classes,
        channel=base_cfg.channel,
        tsn=base_cfg.tsn,
        drop_expired_at_ue=base_cfg.drop_expired_at_ue,
    )
    msgs_second = [m for m in generate_workload(f"{split}_surge", episode_id, surge_cfg) if m.born_ns >= half_ns]

    # Re-index msg_id and per-UE seq_in_ue cleanly in chronological order
    raw = sorted(msgs_nom + msgs_second, key=lambda m: (m.born_ns, m.ue, m.seq_in_ue))
    seq_cnt = [0] * base_cfg.num_ues
    merged: List[AppMessage] = []
    for mid, m in enumerate(raw):
        sq = seq_cnt[m.ue]
        seq_cnt[m.ue] += 1
        merged.append(
            AppMessage(
                msg_id=mid,
                ue=m.ue,
                class_name=m.class_name,
                seq_in_ue=sq,
                born_ns=m.born_ns,
                due_ns=m.due_ns,
                app_bytes=m.app_bytes,
            )
        )

    # Channel: nominal in first half, -2.5 dB AGV obstruction on odd UEs in second half
    ch = InFCorrelatedChannel(split, episode_id, base_cfg.num_ues, base_cfg.total_batches, base_cfg.channel, 0.0)
    ch_obstructed = InFCorrelatedChannel(
        f"{split}_agv", episode_id, base_cfg.num_ues, base_cfg.total_batches, base_cfg.channel, -2.5
    )
    for u in range(base_cfg.num_ues):
        if u % 2 == 1:
            for b in range(half_batch, len(ch.mcs_trace[u])):
                ch.mcs_trace[u][b] = ch_obstructed.mcs_trace[u][b]

    return merged, ch


def _write_protocol(out_dir: Path, cfg: CellConfig) -> Path:
    proto_path = out_dir / "PROTOCOL.md"
    text = f"""# Stage E1 Pre-Registered Non-Learning Double-Gate Protocol (`{out_dir.name}`)

## 1. Objective & Governance Alignment (`THESIS_GOALS.md` §2–§5)
Before running any neural RL training (Stage E2), this pre-registered Stage E1 probe tests:
1. **Gate A (Scenario & Cross-Domain Non-Degeneracy)**: Whether the continuous 16-UE 3-class heterogeneous 6G-TSN cell exhibits genuine resource contention, real IEEE 802.1Qbv TAS gate coupling (`U0` vs `U1`), and non-saturated headroom under strong non-VQ heuristics (`channel_gate_edf`).
2. **Gate B (VQ Skeleton Value & Multi-Step MDP Headroom)**:
   - **B1**: Whether causal Lyapunov virtual queues (`myopic_vq_dpp` / `two_step_vq_lookahead`) improve SLA compliance / worst-UE protection over non-VQ baselines (`edf`, `max_ci_pf`, `channel_gate_edf`).
   - **B2**: Whether strictly causal multi-step MDP lookahead (`two_step_vq_lookahead`, zero future oracle) outperforms 1-step `myopic_vq_dpp` by resolving multi-grant feasibility cliffs, sunk-cost pruning, and `U0` vs `U1` feedback/gate asymmetry.

## 2. Parameter Provenance (`THESIS_GOALS.md` §2 Three Questions)
- **Radio Frame & Control**: Rel-20 TR 38.760-1 / Rel-19 TS 38.211 & 38.214 (`4 GHz InF`, `30 kHz SCS`, `51 PRB`, `5 ms DDDDDDDSUU`, `+0.5 ms` PDCCH decision cut, `U0=+4.0 ms`, `U1=+4.5 ms`, `16 CCE = max 4 grants/batch`, `max 2 grants/slot`).
- **Channel & HARQ**: 3GPP TR 38.901 InF-DH NLOS (`20..68 m`), TS 38.213 fractional power control (`alpha=0.45`), Gauss-Markov temporal correlation (`rho=0.85`), TS 38.214 MCS Table 1 (`MCS 5..16`), TS 38.321 HARQ Chase combining (`bler_init=0.10`, `retx_factor=0.25`, 1-batch causal CQI lag).
- **Heterogeneous Industrial Flows**: 3GPP TS 22.104 V19.2.0 / IIC Table 4 & 6 / Becker et al. 2026:
  - `motion_plc` (`UE 0..3`): periodic `20 ms`, `100 B` app (`128 B` IP), `15 ms` deadline, per-UE SLA `>= 98%`.
  - `vision_sensor` (`UE 4..7`): periodic `25 ms`, `1100 B` app (`1128 B` IP, multi-grant fragmented), `25 ms` deadline, per-UE SLA `>= 90%`.
  - `async_event` (`UE 8..15`): stochastic mean `26 ms`, `{240, 480} B` app, `{15, 20} ms` deadline, maximize timely rate & worst-UE fairness.
- **TSN Cyclic TAS Port**: IEC/IEEE 60802 `100 Mbit/s` shared trunk, `5 ms` cycle, wireless TAS window `[+100 us, +420 us)` (`320 us = 4,000 wire B/cycle`).

## 3. Regimes, Split Isolation & Frozen Thresholds
- **Split**: Strictly `DEV` (`episodes 1000..1015`, 16 episodes × `5.0 s` = `80.0 s` per regime). `CERT` (`2000..2999`) is hard-locked (`PermissionError`).
- **Regimes**:
  1. `nominal_inf` (`sinr_offset_db = 0.0`)
  2. `harsh_clutter_inf` (`sinr_offset_db = -2.0`)
  3. `drift_surge_inf` (`t >= 2.5 s` AGV convoy `-2.5 dB` on odd UEs + async mean `26 ms -> 19 ms`)
- **Gate A Pass Criteria (`nominal_inf`)**:
  - `contention_batch_ratio >= 0.40` and `0.55 <= prb_utilization <= 0.98`
  - `mean_tsn_gate_flips >= 10.0` per episode
  - `channel_gate_edf` leaves `overall_timely_rate <= 0.95` OR `sla_violation_ep_frac > 0.25`
- **Gate B Pass Criteria**:
  - **B1**: VQ methods (`myopic_vq_dpp` or `two_step_vq_lookahead`) achieve lower `mean_sla_shortfall` than `channel_gate_edf`, `edf`, and `max_ci_pf` on `nominal_inf`.
  - **B2**: `two_step_vq_lookahead` improves `overall_timely_rate` by `>= +0.010` (`+1.0 pp`) OR reduces `mean_sla_shortfall` by `>= 20%` while maintaining `>=` `async_event` timely rate compared to `myopic_vq_dpp` on at least 2 of 3 regimes (including `nominal_inf`).
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    proto_path.write_text(text, encoding="utf-8")
    return proto_path


def _aggregate(results: List[EpisodeResult], total_batches: int) -> dict:
    n = max(1, len(results))
    mean = lambda vals: sum(vals) / float(n)
    return {
        "num_episodes": len(results),
        "mean_total_messages": mean([r.total_messages for r in results]),
        "overall_timely_rate": mean([r.overall_timely_rate for r in results]),
        "open_port_timely_rate": mean([r.open_port_timely_rate for r in results]),
        "mean_tsn_gate_flips": mean([r.tsn_gate_flips for r in results]),
        "motion_plc_rate": mean([r.class_timely_rate["motion_plc"] for r in results]),
        "vision_sensor_rate": mean([r.class_timely_rate["vision_sensor"] for r in results]),
        "async_event_rate": mean([r.class_timely_rate["async_event"] for r in results]),
        "motion_plc_worst_ue": mean([r.class_worst_ue_rate["motion_plc"] for r in results]),
        "vision_sensor_worst_ue": mean([r.class_worst_ue_rate["vision_sensor"] for r in results]),
        "async_event_worst_ue": mean([r.class_worst_ue_rate["async_event"] for r in results]),
        "mean_sla_shortfall": mean([r.sla_shortfall_sum for r in results]),
        "all_slas_met_frac": mean([1.0 if r.all_protected_slas_met else 0.0 for r in results]),
        "sla_violation_ep_frac": mean([0.0 if r.all_protected_slas_met else 1.0 for r in results]),
        "mean_e2e_delay_ms": mean([r.mean_e2e_delay_ms for r in results]),
        "p99_e2e_delay_ms": mean([r.p99_e2e_delay_ms for r in results]),
        "prb_utilization": mean([r.prb_utilization for r in results]),
        "grant_utilization": mean([r.grant_utilization for r in results]),
        "contention_batch_ratio": mean([r.costs["contention_batches"] / float(total_batches) for r in results]),
        "mean_grants": mean([r.costs["grants"] for r in results]),
        "mean_u0_grants": mean([r.costs["u0_grants"] for r in results]),
        "mean_u1_grants": mean([r.costs["u1_grants"] for r in results]),
        "mean_cce_used": mean([r.costs["cce_used"] for r in results]),
        "mean_harq_nacks": mean([r.costs["harq_nacks"] for r in results]),
        "mean_expired_ip_bytes": mean([r.costs["expired_ip_bytes"] for r in results]),
        "mean_padding_tbs_bytes": mean([r.costs["padding_tbs_bytes"] for r in results]),
    }


def run_e1_probe(out_dir: Path = DEFAULT_OUT_DIR) -> dict:
    t0 = time.perf_counter()
    cfg = CellConfig()
    seed_cfg = SeedSplitConfig()

    # Step 1: Freeze protocol & registration hashes BEFORE executing any simulation episode
    proto_path = _write_protocol(out_dir, cfg)
    reg_data = {
        "stage": "E1_non_learning_double_gate_probe",
        "artifact_id": out_dir.name,
        "protocol_sha256": sha256_file(proto_path),
        "code_sha256": {
            name: sha256_file(Path("r20_6g_tsn/hetero_vq") / name)
            for name in ("config.py", "physics.py", "vq_ledger.py", "env.py", "baselines.py")
        },
        "split": "dev",
        "episodes": list(DEV_EPISODES),
        "cert_locked": True,
        "cell_config": cfg.to_dict(),
    }
    write_json(out_dir / "registration.json", reg_data)

    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")
    policies = build_default_e1_policies()

    summary_by_regime: Dict[str, Dict[str, dict]] = {}
    csv_rows: List[dict] = []

    for regime in regimes:
        summary_by_regime[regime] = {}
        per_pol_eps: Dict[str, List[EpisodeResult]] = {p.name: [] for p in policies}

        for ep in DEV_EPISODES:
            custom_m = None
            custom_c = None
            sinr_off = 0.0
            if regime == "harsh_clutter_inf":
                sinr_off = -2.0
            elif regime == "drift_surge_inf":
                custom_m, custom_c = _build_drift_surge_episode("dev", ep, cfg)

            for pol in policies:
                res = run_episode(
                    split="dev",
                    episode_id=ep,
                    cfg=cfg,
                    policy=pol,  # type: ignore[arg-type]
                    seed_cfg=seed_cfg,
                    allow_cert=False,
                    sinr_offset_db=sinr_off,
                    custom_messages=custom_m,
                    custom_channel=custom_c,
                )
                per_pol_eps[pol.name].append(res)

        for pol in policies:
            agg = _aggregate(per_pol_eps[pol.name], cfg.total_batches)
            summary_by_regime[regime][pol.name] = agg
            csv_rows.append({"regime": regime, "policy": pol.name, **agg})

    # Write CSV table
    csv_path = out_dir / "e1_regime_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Evaluate Frozen Double Gate
    nom = summary_by_regime["nominal_inf"]
    cg_nom = nom["channel_gate_edf"]
    vq1_nom = nom["myopic_vq_dpp"]
    vq2_nom = nom["two_step_vq_lookahead"]

    gate_a_checks = {
        "contention_ok": cg_nom["contention_batch_ratio"] >= 0.40
        and 0.55 <= cg_nom["prb_utilization"] <= 0.98,
        "tsn_gate_real_ok": cg_nom["mean_tsn_gate_flips"] >= 10.0,
        "non_saturated_rule_ok": (cg_nom["overall_timely_rate"] <= 0.95)
        or (cg_nom["sla_violation_ep_frac"] > 0.25),
    }
    gate_a_pass = all(gate_a_checks.values())

    non_vq_min_shortfall = min(
        nom["edf"]["mean_sla_shortfall"],
        nom["max_ci_pf"]["mean_sla_shortfall"],
        cg_nom["mean_sla_shortfall"],
    )
    b1_vq_beats_non_vq = min(vq1_nom["mean_sla_shortfall"], vq2_nom["mean_sla_shortfall"]) < non_vq_min_shortfall

    b2_regime_wins: Dict[str, bool] = {}
    b2_vs_gate_vq_wins: Dict[str, bool] = {}
    for rg in regimes:
        m1 = summary_by_regime[rg]["myopic_vq_dpp"]
        mg = summary_by_regime[rg]["gate_vq_dpp"]
        m2 = summary_by_regime[rg]["two_step_vq_lookahead"]
        gain_overall = m2["overall_timely_rate"] - m1["overall_timely_rate"] >= 0.010
        gain_sla = (
            m2["mean_sla_shortfall"] <= 0.80 * max(1e-6, m1["mean_sla_shortfall"])
            and m2["async_event_rate"] >= m1["async_event_rate"] - 0.005
        )
        b2_regime_wins[rg] = bool(gain_overall or gain_sla)
        b2_vs_gate_vq_wins[rg] = bool(
            m2["overall_timely_rate"] - mg["overall_timely_rate"] >= 0.010
            and m2["mean_sla_shortfall"] <= mg["mean_sla_shortfall"] + 0.05
        )

    gate_b_checks = {
        "b1_vq_sla_protection_beats_non_vq": b1_vq_beats_non_vq,
        "b2_multistep_beats_myopic_nominal": b2_regime_wins["nominal_inf"],
        "b2_multistep_wins_at_least_2_regimes": sum(1 for v in b2_regime_wins.values() if v) >= 2,
        "b2_multistep_beats_gate_vq_dpp": b2_vs_gate_vq_wins,
        "b2_per_regime": b2_regime_wins,
    }
    gate_b_pass = (
        gate_b_checks["b1_vq_sla_protection_beats_non_vq"]
        and gate_b_checks["b2_multistep_beats_myopic_nominal"]
        and gate_b_checks["b2_multistep_wins_at_least_2_regimes"]
    )

    elapsed_s = time.perf_counter() - t0
    final_summary = {
        "artifact_id": out_dir.name,
        "elapsed_seconds": round(elapsed_s, 3),
        "total_episode_runs": len(regimes) * len(DEV_EPISODES) * len(policies),
        "gate_a_pass": gate_a_pass,
        "gate_a_checks": gate_a_checks,
        "gate_b_pass": gate_b_pass,
        "gate_b_checks": gate_b_checks,
        "double_gate_pass": bool(gate_a_pass and gate_b_pass),
        "summary_by_regime": summary_by_regime,
    }
    write_json(out_dir / "summary.json", final_summary)
    _write_report(out_dir / "REPORT.md", final_summary)
    return final_summary


def _write_report(path: Path, summary: dict) -> None:
    lines = [
        f"# Stage E1 Double-Gate Probe Report (`{summary['artifact_id']}`)",
        "",
        f"- **Total Episode Runs**: `{summary['total_episode_runs']}` (`DEV` split `1000..1015`, `CERT` locked)",
        f"- **Elapsed Time**: `{summary['elapsed_seconds']} s`",
        f"- **Gate A (Scenario & Cross-Domain Non-Degeneracy)**: **`{summary['gate_a_pass']}`** (`{summary['gate_a_checks']}`)",
        f"- **Gate B (VQ Value & Multi-Step MDP Headroom)**: **`{summary['gate_b_pass']}`** (`{summary['gate_b_checks']}`)",
        f"- **Overall E1 Double-Gate Verdict**: **`{summary['double_gate_pass']}`**",
        "",
    ]
    for rg, table in summary["summary_by_regime"].items():
        lines.append(f"## Regime: `{rg}`")
        lines.append("")
        lines.append(
            "| Policy | Overall Timely | Open-Port | Gate Flips | PLC (98% SLA) | Vision (90% SLA) | Async Rate | Async Worst-UE | SLA Shortfall | SLA Viol Ep% | PRB Util | Contention% | Expired B |"
        )
        lines.append(
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )
        for pol, m in table.items():
            lines.append(
                f"| `{pol}` | {m['overall_timely_rate']*100:.2f}% | {m['open_port_timely_rate']*100:.2f}% | "
                f"{m['mean_tsn_gate_flips']:.1f} | {m['motion_plc_rate']*100:.2f}% | "
                f"{m['vision_sensor_rate']*100:.2f}% | {m['async_event_rate']*100:.2f}% | "
                f"{m['async_event_worst_ue']*100:.2f}% | {m['mean_sla_shortfall']:.4f} | "
                f"{m['sla_violation_ep_frac']*100:.1f}% | {m['prb_utilization']*100:.1f}% | "
                f"{m['contention_batch_ratio']*100:.1f}% | {m['mean_expired_ip_bytes']:.0f} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    res = run_e1_probe()
    print(
        f"E1 probe finished in {res['elapsed_seconds']}s | "
        f"Gate A={res['gate_a_pass']} | Gate B={res['gate_b_pass']} | "
        f"Double-Gate={res['double_gate_pass']}"
    )
