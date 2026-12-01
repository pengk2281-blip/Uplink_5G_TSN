"""Pre-registered Stage E2 bounded VQ-RL & VQ-ablation pilot on hetero_vq.

Strictly trains `vq_rl` and `rl_no_vq` from scratch (zero teacher, zero rollout model) on
`train` split [0, 1000), evaluates frozen checkpoints once alongside all 6 non-learning baselines
on `dev` split [1000, 1016), and keeps `cert` split [2000, 3000) hard-locked.
"""
from __future__ import annotations

from dataclasses import asdict
import csv
from pathlib import Path
import time
from typing import Dict, List

from r20_6g_tsn.hetero_vq.baselines import build_default_e1_policies
from r20_6g_tsn.hetero_vq.config import CellConfig, SeedSplitConfig, sha256_file, write_json
from r20_6g_tsn.hetero_vq.env import EpisodeResult, run_episode
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES, _aggregate, _build_drift_surge_episode
from r20_6g_tsn.hetero_vq.vq_rl import (
    RLTrainConfig,
    lagrangian_episode_objective,
    num_policy_params,
    train_zero_teacher_cem_es,
)


DEFAULT_E2_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_e2_vqrl_pilot_v1_20261124")


def _write_e2_protocol(out_dir: Path, cfg: CellConfig, tcfg: RLTrainConfig) -> Path:
    path = out_dir / "PROTOCOL.md"
    text = f"""# Stage E2 Pre-Registered Bounded VQ-RL Pilot Protocol (`{out_dir.name}`)

## 1. Entry Basis & Method Responsibility (`THESIS_GOALS.md` §3–§4)
- **Entry Basis**: Stage E1 (`hetero_vq_e1_probe_v3_20261124`) passed both Gate A (`True`) and Gate B (`True`), demonstrating 9x SLA shortfall reduction from causal Lyapunov virtual queues and `+4.88` to `+5.34 pp` overall timely delivery headroom (`+13.0` to `+15.5 pp` on `async_event`) from multi-step causal planning over 1-step `myopic_vq_dpp`.
- **VQ-RL Responsibility**: Learn a compact (`{num_policy_params()}`-parameter) single-pass equivariant neural scheduler (`18 -> 10 -> 3`) strictly from `TRAIN` split interaction (`zero` teacher calls, `zero` transition/rollout simulator at inference time) that:
  1. Uses explicit causal Lyapunov virtual queues (`vq_sla_debt`, `vq_starvation`, `retry_debt`) to protect per-UE `motion_plc` (`98%`) and `vision_sensor` (`90%`) SLAs;
  2. Learns cross-domain `U0/U1` TSN gate routing, sunk-cost multi-grant pruning, and opportunistic fade deferral to surpass 1-step `myopic_vq_dpp` and `gate_vq_dpp`;
  3. Amortizes multi-step sequential decision quality into fast $O(N)$ single-pass inference (`>= 3x` faster than combinatorial `two_step_vq_lookahead`).

## 2. Strict Data Isolation & Matched Ablation Design
- **Training Split**: `train` (`episodes 0..999` only). Zero `dev` or `cert` access during training.
- **Evaluation Split**: `dev` (`episodes 1000..1015`, 3 regimes: `nominal_inf`, `harsh_clutter_inf`, `drift_surge_inf`).
- **Blind Confirmation Split**: `cert` (`episodes 2000..2999`) remains **hard-locked** (`PermissionError`).
- **Matched Ablation (`vq_rl` vs `rl_no_vq`)**: Identical neural architecture (`18 -> 10 -> 3`), seed (`{tcfg.seed}`), optimizer (`{tcfg.generations}` generations × `{tcfg.pop_size}` antithetic candidates × `{tcfg.episodes_per_gen}` episodes), and Lagrangian objective (`overall_timely_rate - {tcfg.sla_penalty_weight}*sla_shortfall + {tcfg.fair_bonus_weight}*async_worst_ue - {tcfg.prb_cost_weight}*prb_util`); `rl_no_vq` masks ONLY the two virtual-queue channels (`vq_sla_debt=0`, `vq_starvation=0`).

## 3. Pre-Registered Stage E2 Gates (Evaluated on Held-Out `DEV` `1000..1015`)
- **E2-G1 (VQ-RL Beats Non-Learning 1-Step VQ-DPP & Rules)**: `vq_rl` achieves higher Lagrangian objective AND `>= +1.0 pp` higher `overall_timely_rate` than `myopic_vq_dpp` on `>= 2` of `3` regimes while keeping `mean_sla_shortfall <= 0.45` on `nominal_inf` (far below `channel_gate_edf`'s `1.67`).
- **E2-G2 (VQ Guidance Ablation `vq_rl > rl_no_vq`)**: `vq_rl` achieves strictly higher Lagrangian objective AND lower `mean_sla_shortfall` than `rl_no_vq` across all 3 regimes.
- **E2-G3 (Online Inference Speedup vs Model-Based Rollout)**: `vq_rl` achieves `>= 3.0x` lower wall-clock time per batch than `two_step_vq_lookahead`.
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def run_e2_pilot(out_dir: Path = DEFAULT_E2_OUT_DIR) -> dict:
    t_start = time.perf_counter()
    cfg = CellConfig()
    tcfg = RLTrainConfig()
    seed_cfg = SeedSplitConfig()

    proto_path = _write_e2_protocol(out_dir, cfg, tcfg)
    reg = {
        "stage": "E2_bounded_vq_rl_pilot",
        "artifact_id": out_dir.name,
        "protocol_sha256": sha256_file(proto_path),
        "code_sha256": {
            name: sha256_file(Path("r20_6g_tsn/hetero_vq") / name)
            for name in ("config.py", "physics.py", "vq_ledger.py", "env.py", "baselines.py", "vq_rl.py")
        },
        "train_config": asdict(tcfg),
        "train_split": "train [0, 1000)",
        "eval_split": "dev [1000, 1016)",
        "cert_locked": True,
        "num_policy_params": num_policy_params(),
    }
    write_json(out_dir / "registration.json", reg)

    # 1. Train `rl_no_vq` and `vq_rl` strictly on `train` split
    t_tr0 = time.perf_counter()
    rl_no_vq_pol, hist_no_vq = train_zero_teacher_cem_es(
        use_vq=False, base_cfg=cfg, tcfg=tcfg, seed_cfg=seed_cfg
    )
    t_novq_s = time.perf_counter() - t_tr0

    t_tr1 = time.perf_counter()
    vq_rl_pol, hist_vq = train_zero_teacher_cem_es(
        use_vq=True, base_cfg=cfg, tcfg=tcfg, seed_cfg=seed_cfg
    )
    t_vq_s = time.perf_counter() - t_tr1

    write_json(
        out_dir / "checkpoints.json",
        {
            "vq_rl_theta": list(vq_rl_pol.theta),
            "rl_no_vq_theta": list(rl_no_vq_pol.theta),
            "train_seconds": {"vq_rl": round(t_vq_s, 3), "rl_no_vq": round(t_novq_s, 3)},
        },
    )
    write_json(
        out_dir / "learning_curves.json",
        {"vq_rl": hist_vq, "rl_no_vq": hist_no_vq},
    )

    # 2. Evaluate all 8 policies once on held-out `dev` [1000..1015] across 3 regimes
    base_pols = build_default_e1_policies()
    # Insert rl_no_vq and vq_rl right before two_step_vq_lookahead
    policies = base_pols[:-1] + [rl_no_vq_pol, vq_rl_pol, base_pols[-1]]
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")

    summary_by_regime: Dict[str, Dict[str, dict]] = {}
    csv_rows: List[dict] = []

    for regime in regimes:
        summary_by_regime[regime] = {}
        per_pol_eps: Dict[str, List[EpisodeResult]] = {p.name: [] for p in policies}  # type: ignore[attr-defined]
        per_pol_sec: Dict[str, float] = {p.name: 0.0 for p in policies}  # type: ignore[attr-defined]

        for ep in DEV_EPISODES:
            custom_m = None
            custom_c = None
            sinr_off = 0.0
            if regime == "harsh_clutter_inf":
                sinr_off = -2.0
            elif regime == "drift_surge_inf":
                custom_m, custom_c = _build_drift_surge_episode("dev", ep, cfg)

            for pol in policies:
                tp0 = time.perf_counter()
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
                per_pol_sec[pol.name] += time.perf_counter() - tp0  # type: ignore[attr-defined]
                per_pol_eps[pol.name].append(res)  # type: ignore[attr-defined]

        for pol in policies:
            pname = pol.name  # type: ignore[attr-defined]
            eps_list = per_pol_eps[pname]
            agg = _aggregate(eps_list, cfg.total_batches)
            agg["lagrangian_obj"] = sum(
                lagrangian_episode_objective(r, tcfg) for r in eps_list
            ) / float(len(eps_list))
            total_decisions = len(eps_list) * cfg.total_batches
            agg["ms_per_batch_sim_and_policy"] = (per_pol_sec[pname] * 1000.0) / float(total_decisions)
            summary_by_regime[regime][pname] = agg
            csv_rows.append({"regime": regime, "policy": pname, **agg})

    csv_path = out_dir / "e2_dev_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # 3. Measure pure policy-decision latency (excluding data-plane step) on 1 full episode
    pure_policy_us = _benchmark_pure_policy_latency_us(cfg, policies)

    # 4. Evaluate Pre-Registered E2 Gates
    g1_per_regime = {}
    g2_per_regime = {}
    for rg in regimes:
        tb = summary_by_regime[rg]
        vq_m = tb["vq_rl"]
        novq_m = tb["rl_no_vq"]
        myo_m = tb["myopic_vq_dpp"]
        g1_per_regime[rg] = bool(
            vq_m["lagrangian_obj"] > myo_m["lagrangian_obj"]
            and vq_m["overall_timely_rate"] - myo_m["overall_timely_rate"] >= 0.010
        )
        g2_per_regime[rg] = bool(
            vq_m["lagrangian_obj"] > novq_m["lagrangian_obj"]
            and vq_m["mean_sla_shortfall"] < novq_m["mean_sla_shortfall"]
        )

    g1_pass = (
        sum(1 for v in g1_per_regime.values() if v) >= 2
        and summary_by_regime["nominal_inf"]["vq_rl"]["mean_sla_shortfall"] <= 0.45
    )
    g2_pass = all(g2_per_regime.values())
    speedup_vs_lookahead = pure_policy_us["two_step_vq_lookahead"] / max(1e-6, pure_policy_us["vq_rl"])
    g3_pass = speedup_vs_lookahead >= 3.0

    elapsed_total = time.perf_counter() - t_start
    final = {
        "artifact_id": out_dir.name,
        "elapsed_seconds": round(elapsed_total, 3),
        "train_seconds": {"vq_rl": round(t_vq_s, 3), "rl_no_vq": round(t_novq_s, 3)},
        "pure_policy_decision_us_per_batch": pure_policy_us,
        "vq_rl_speedup_vs_two_step_lookahead": round(speedup_vs_lookahead, 2),
        "e2_g1_beats_myopic_vq_dpp": g1_pass,
        "e2_g1_per_regime": g1_per_regime,
        "e2_g2_vq_ablation_wins": g2_pass,
        "e2_g2_per_regime": g2_per_regime,
        "e2_g3_runtime_speedup_ok": g3_pass,
        "all_e2_gates_pass": bool(g1_pass and g2_pass and g3_pass),
        "summary_by_regime": summary_by_regime,
    }
    write_json(out_dir / "summary.json", final)
    _write_e2_report(out_dir / "REPORT.md", final)
    return final


def _benchmark_pure_policy_latency_us(cfg: CellConfig, policies: List[object]) -> Dict[str, float]:
    """Time `policy.select_grants(...)` directly on identical realistic mid-episode ledger snapshots."""
    from r20_6g_tsn.hetero_vq.config import DECISION_OFFSET_NS, PERIOD_NS
    from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel
    from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger

    ch = InFCorrelatedChannel("dev", 1000, cfg.num_ues, cfg.total_batches, cfg.channel)
    ledger = HeteroVQLedger(cfg)
    # Populate active queues across 10 UEs (periodic TSCAI + async SR + VQ debts)
    cut_ns = 105 * PERIOD_NS + DECISION_OFFSET_NS
    for u in range(8, 14):
        ledger.ues[u].observe_sr(cut_ns - 500_000, cut_ns - 1_000_000, 0)
        ledger.ues[u].vq_starvation = 0.75
    ledger.sync_all(cut_ns)
    ledger.ues[1].vq_sla_debt = 0.85
    ledger.ues[5].vq_sla_debt = 0.65

    out: Dict[str, float] = {}
    reps = 400
    for pol in policies:
        pol.reset(cfg)  # type: ignore[attr-defined]
        t0 = time.perf_counter()
        for k in range(reps):
            pol.select_grants(105 + (k % 10), cut_ns, ledger, ch, cfg)  # type: ignore[attr-defined]
        dt_us = ((time.perf_counter() - t0) * 1_000_000.0) / float(reps)
        out[pol.name] = round(dt_us, 2)  # type: ignore[attr-defined]
    return out


def _write_e2_report(path: Path, summary: dict) -> None:
    lines = [
        f"# Stage E2 Bounded VQ-RL & VQ-Ablation Pilot Report (`{summary['artifact_id']}`)",
        "",
        f"- **Total Wall-Clock Time**: `{summary['elapsed_seconds']} s` (Training: `vq_rl={summary['train_seconds']['vq_rl']}s`, `rl_no_vq={summary['train_seconds']['rl_no_vq']}s` strictly on `TRAIN` `[0, 1000)`)",
        f"- **Held-Out Evaluation**: `DEV` `[1000, 1016)` (`CERT` `[2000, 3000)` locked)",
        f"- **Gate E2-G1 (`vq_rl` > `myopic_vq_dpp` & SLA bounded)**: **`{summary['e2_g1_beats_myopic_vq_dpp']}`** (`{summary['e2_g1_per_regime']}`)",
        f"- **Gate E2-G2 (VQ Ablation `vq_rl` > `rl_no_vq`)**: **`{summary['e2_g2_vq_ablation_wins']}`** (`{summary['e2_g2_per_regime']}`)",
        f"- **Gate E2-G3 (Online Decision Speedup vs 2-Step Rollout)**: **`{summary['e2_g3_runtime_speedup_ok']}`** (`{summary['vq_rl_speedup_vs_two_step_lookahead']}x` faster; `vq_rl={summary['pure_policy_decision_us_per_batch']['vq_rl']} us/batch` vs `two_step_vq_lookahead={summary['pure_policy_decision_us_per_batch']['two_step_vq_lookahead']} us/batch`)",
        f"- **Overall Stage E2 Verdict**: **`{summary['all_e2_gates_pass']}`**",
        "",
    ]
    for rg, table in summary["summary_by_regime"].items():
        lines.append(f"## Held-Out `DEV` Regime: `{rg}`")
        lines.append("")
        lines.append(
            "| Policy | LagObj | Overall Timely | Gate Flips | PLC (98% SLA) | Vision (90% SLA) | Async Rate | Async Worst-UE | SLA Shortfall | PRB Util | Pure Decision (us) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for pol, m in table.items():
            us_val = summary["pure_policy_decision_us_per_batch"].get(pol, 0.0)
            lines.append(
                f"| `{pol}` | {m['lagrangian_obj']:.4f} | {m['overall_timely_rate']*100:.2f}% | "
                f"{m['mean_tsn_gate_flips']:.1f} | {m['motion_plc_rate']*100:.2f}% | "
                f"{m['vision_sensor_rate']*100:.2f}% | {m['async_event_rate']*100:.2f}% | "
                f"{m['async_event_worst_ue']*100:.2f}% | {m['mean_sla_shortfall']:.4f} | "
                f"{m['prb_utilization']*100:.1f}% | {us_val:.1f} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    res = run_e2_pilot()
    print(
        f"E2 pilot finished in {res['elapsed_seconds']}s | "
        f"G1={res['e2_g1_beats_myopic_vq_dpp']} | G2={res['e2_g2_vq_ablation_wins']} | "
        f"G3={res['e2_g3_runtime_speedup_ok']} ({res['vq_rl_speedup_vs_two_step_lookahead']}x) | "
        f"All={res['all_e2_gates_pass']}"
    )
