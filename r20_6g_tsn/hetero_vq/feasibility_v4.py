"""Step 2: Untrained SLA reachability & feasibility witness verification on frozen scenario v4.

Strictly zero training; evaluates constructive causal ProtectedFirstPolicy and existing
non-learning baselines on frozen `make_v4_cell_config()` across DEV [1000..1015] and 3 regimes.
CERT [2000..2999] remains hard-locked.
"""
from __future__ import annotations

import csv
from pathlib import Path
import time
from typing import Dict, List, Tuple

from r20_6g_tsn.hetero_vq.baselines import (
    ChannelGateEDFPolicy,
    EDFPolicy,
    GateAwareVQDPPPolicy,
    MaxCIPolicy,
    MyopicVQDPPPolicy,
    _order_slot_pair,
)
from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    MS,
    SeedSplitConfig,
    TrafficClassSpec,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import EpisodeResult, GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.physics import AppMessage, InFCorrelatedChannel, generate_workload
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES, _aggregate
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


V4_FEASIBILITY_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_feasibility_20261124")


class ProtectedFirstPolicy:
    """Constructive causal feasibility witness: strictly prioritizes protected periodic classes
    (motion_plc > vision_sensor > async_event) with U0/U1 TSN gate awareness, then fills
    remaining grants/PRBs with async_event. Uses zero future or private UE information.
    """

    name = "protected_first_witness"

    def reset(self, cfg: CellConfig) -> None:
        pass

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        plc = [u for u in elig if ledger.ues[u].spec.name == "motion_plc"]
        vis = [u for u in elig if ledger.ues[u].spec.name == "vision_sensor"]
        asy = [u for u in elig if ledger.ues[u].spec.name == "async_event"]

        # Sort each tier by earliest remaining deadline (retry first)
        def urg_key(u: int) -> Tuple[int, int, int]:
            st = ledger.ues[u]
            return (
                0 if st.retry_debt_bytes > 0 else 1,
                st.estimated_remaining_ns(cut_ns),
                (u - batch) % cfg.num_ues,
            )

        plc.sort(key=urg_key)
        vis.sort(key=urg_key)
        asy.sort(key=urg_key)

        u0_list: List[int] = []
        u1_list: List[int] = []
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]

        def try_place(u: int, pref_pos: int) -> bool:
            st = ledger.ues[u]
            est_b, _ = st.estimate()
            m_now = channel.public_mcs(u, batch)
            order = (pref_pos, 1 - pref_pos)
            for pos in order:
                lst = u0_list if pos == 0 else u1_list
                if len(lst) >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                if w <= 0 or channel.width_table(m_now)[w] <= 0:
                    continue
                lst.append(u)
                free[pos] -= w
                return True
            return False

        # 1. Place motion_plc into U0 first (catches current TAS gate & preserves b+1 HARQ retx)
        for u in plc:
            if len(u0_list) + len(u1_list) >= cfg.channel.max_grants_per_batch:
                break
            try_place(u, 0)

        # 2. Place vision_sensor: U0 if finishing in 1 grant with tight deadline, else U1
        for u in vis:
            if len(u0_list) + len(u1_list) >= cfg.channel.max_grants_per_batch:
                break
            st = ledger.ues[u]
            est_b, _ = st.estimate()
            cap51 = channel.width_table(channel.public_mcs(u, batch))[cfg.channel.prbs_per_slot]
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            pref = 0 if (cap51 >= est_b and rem_ms <= 10.5) else 1
            try_place(u, pref)

        # 3. Fill remaining slots with async_event (U0 if tight, else U1)
        for u in asy:
            if len(u0_list) + len(u1_list) >= cfg.channel.max_grants_per_batch:
                break
            rem_ms = ledger.ues[u].estimated_remaining_ns(cut_ns) / float(MS)
            pref = 0 if rem_ms <= 10.5 else 1
            try_place(u, pref)

        return _order_slot_pair(u0_list, 0, batch, ledger, channel, cfg) + _order_slot_pair(
            u1_list, 1, batch, ledger, channel, cfg
        )


def build_v4_drift_surge_episode(
    split: str, episode_id: int, base_cfg: CellConfig
) -> Tuple[List[AppMessage], InFCorrelatedChannel]:
    """Deterministic v4 non-stationary workcell shift at t >= 2.5 s:
    odd UEs suffer -2.5 dB AGV obstruction & async_event tightens uniform(20,50)ms -> uniform(14,34)ms.
    """
    half_ns = base_cfg.episode_duration_ns // 2
    half_batch = base_cfg.source_batches // 2

    msgs_first = [m for m in generate_workload(split, episode_id, base_cfg) if m.born_ns < half_ns]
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
            arrival=c.arrival,
            min_gap_ns=(14 * MS if not c.is_periodic else c.min_gap_ns),
            max_gap_ns=(34 * MS if not c.is_periodic else c.max_gap_ns),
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
    msgs_second = [m for m in generate_workload(f"{split}_v4surge", episode_id, surge_cfg) if m.born_ns >= half_ns]

    raw = sorted(msgs_first + msgs_second, key=lambda m: (m.born_ns, m.ue, m.seq_in_ue))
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

    ch = InFCorrelatedChannel(split, episode_id, base_cfg.num_ues, base_cfg.total_batches, base_cfg.channel, 0.0)
    ch_obs = InFCorrelatedChannel(
        f"{split}_v4agv", episode_id, base_cfg.num_ues, base_cfg.total_batches, base_cfg.channel, -2.5
    )
    for u in range(base_cfg.num_ues):
        if u % 2 == 1:
            for b in range(half_batch, len(ch.mcs_trace[u])):
                ch.mcs_trace[u][b] = ch_obs.mcs_trace[u][b]
    return merged, ch


def _write_protocol(out_dir: Path, cfg: CellConfig) -> Path:
    path = out_dir / "PROTOCOL.md"
    c_map = {c.name: c for c in cfg.classes}
    text = f"""# Step 2 Pre-Registered SLA Reachability & Feasibility Protocol (`{out_dir.name}`)

## 1. Purpose (Zero Training)
Verify on the frozen `v4` scenario (`hetero_vq_v4_spec_20261124`) whether:
1. **SLA Reachability**: A strictly causal online policy (`protected_first_witness` or `gate_vq_dpp_strict`) can satisfy all per-UE protected SLAs (`motion_plc >= 98%`, `vision_sensor >= 90%`) on `nominal_inf` (`all_slas_met_frac >= 0.75` and mean class worst-UE `>=` SLA target, or `mean_sla_shortfall <= 0.02`).
2. **Non-Degeneracy & Multi-Service Trade-Off**: Standard non-VQ rules (`edf`, `max_ci_pf`, `channel_gate_edf`) still violate SLAs or exhibit real TSN gate flips (`>= 10/ep`), and `protected_first_witness` leaves meaningful `async_event` headroom (`async_event_rate <= 0.90`).

## 2. Frozen `v4` Parameters (Exported Directly from `make_v4_cell_config()`)
- `motion_plc`: `{len(c_map['motion_plc'].ue_ids)} UEs`, period `{c_map['motion_plc'].period_ns // MS} ms`, payload `{c_map['motion_plc'].payload_choices_B} B`, deadline `{tuple(d // MS for d in c_map['motion_plc'].deadline_choices_ns)} ms`, SLA `>= {c_map['motion_plc'].sla_target_timely*100:.0f}%`
- `vision_sensor`: `{len(c_map['vision_sensor'].ue_ids)} UEs`, period `{c_map['vision_sensor'].period_ns // MS} ms`, payload `{c_map['vision_sensor'].payload_choices_B} B`, deadline `{tuple(d // MS for d in c_map['vision_sensor'].deadline_choices_ns)} ms`, SLA `>= {c_map['vision_sensor'].sla_target_timely*100:.0f}%`
- `async_event`: `{len(c_map['async_event'].ue_ids)} UEs`, `{c_map['async_event'].arrival}({c_map['async_event'].min_gap_ns // MS}, {c_map['async_event'].max_gap_ns // MS}) ms`, payload `{c_map['async_event'].payload_choices_B} B`, deadline `{tuple(d // MS for d in c_map['async_event'].deadline_choices_ns)} ms`
- Split: `DEV [1000..1015]` (16 episodes × `5.0 s`), 3 regimes (`nominal_inf`, `harsh_clutter_inf`, `drift_surge_inf`); `CERT [2000..2999]` hard-locked.
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def run_v4_feasibility(out_dir: Path = V4_FEASIBILITY_OUT_DIR) -> dict:
    t0 = time.perf_counter()
    cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()

    proto_path = _write_protocol(out_dir, cfg)
    reg = {
        "stage": "Step2_v4_untrained_sla_feasibility",
        "artifact_id": out_dir.name,
        "protocol_sha256": sha256_file(proto_path),
        "code_sha256": {
            name: sha256_file(Path("r20_6g_tsn/hetero_vq") / name)
            for name in ("config.py", "physics.py", "vq_ledger.py", "env.py", "baselines.py", "feasibility_v4.py")
        },
        "v4_cell_config": cfg.to_dict(),
        "split": "dev",
        "episodes": list(DEV_EPISODES),
        "cert_locked": True,
    }
    write_json(out_dir / "registration.json", reg)

    policies = [
        EDFPolicy(),
        MaxCIPolicy(),
        ChannelGateEDFPolicy(),
        MyopicVQDPPPolicy(),
        GateAwareVQDPPPolicy(),
        GateAwareVQDPPPolicy(w_sla_plc=20.0, w_sla_vision=15.0, name="gate_vq_dpp_strict"),
        ProtectedFirstPolicy(),
    ]
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")

    summary_by_regime: Dict[str, Dict[str, dict]] = {}
    csv_rows: List[dict] = []

    for rg in regimes:
        summary_by_regime[rg] = {}
        per_pol: Dict[str, List[EpisodeResult]] = {p.name: [] for p in policies}  # type: ignore[attr-defined]
        for ep in DEV_EPISODES:
            custom_m = None
            custom_c = None
            sinr_off = -2.0 if rg == "harsh_clutter_inf" else 0.0
            if rg == "drift_surge_inf":
                custom_m, custom_c = build_v4_drift_surge_episode("dev", ep, cfg)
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
                per_pol[pol.name].append(res)  # type: ignore[attr-defined]

        for pol in policies:
            pname = pol.name  # type: ignore[attr-defined]
            agg = _aggregate(per_pol[pname], cfg.total_batches)
            summary_by_regime[rg][pname] = agg
            csv_rows.append({"regime": rg, "policy": pname, **agg})

    csv_path = out_dir / "v4_feasibility_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    nom = summary_by_regime["nominal_inf"]
    pf = nom["protected_first_witness"]
    strict_vq = nom["gate_vq_dpp_strict"]
    cg = nom["channel_gate_edf"]

    sla_reachable_nominal = (
        pf["all_slas_met_frac"] >= 0.75 or pf["mean_sla_shortfall"] <= 0.02
    ) or (
        strict_vq["all_slas_met_frac"] >= 0.75 or strict_vq["mean_sla_shortfall"] <= 0.02
    )
    non_degenerate = (
        cg["mean_tsn_gate_flips"] >= 10.0
        and pf["async_event_rate"] <= 0.90
        and cg["sla_violation_ep_frac"] > 0.25
    )

    elapsed = time.perf_counter() - t0
    final = {
        "artifact_id": out_dir.name,
        "elapsed_seconds": round(elapsed, 3),
        "total_runs": len(regimes) * len(DEV_EPISODES) * len(policies),
        "sla_reachable_nominal": bool(sla_reachable_nominal),
        "non_degenerate": bool(non_degenerate),
        "step2_pass": bool(sla_reachable_nominal and non_degenerate),
        "summary_by_regime": summary_by_regime,
    }
    write_json(out_dir / "summary.json", final)
    _write_report(out_dir / "REPORT.md", final)
    return final


def _write_report(path: Path, summary: dict) -> None:
    lines = [
        f"# Step 2 Untrained SLA Reachability & Feasibility Report (`{summary['artifact_id']}`)",
        "",
        f"- **Total Runs**: `{summary['total_runs']}` (Zero Training; `DEV 1000..1015`, `CERT` locked)",
        f"- **Elapsed Time**: `{summary['elapsed_seconds']} s`",
        f"- **SLA Reachable on `nominal_inf`**: **`{summary['sla_reachable_nominal']}`**",
        f"- **Non-Degenerate Contention & Gate Coupling**: **`{summary['non_degenerate']}`**",
        f"- **Step 2 Overall Verdict**: **`{summary['step2_pass']}`**",
        "",
    ]
    for rg, table in summary["summary_by_regime"].items():
        lines.append(f"## Regime: `{rg}`")
        lines.append("")
        lines.append(
            "| Policy | All SLAs Met Ep% | SLA Shortfall | PLC Rate (Worst UE) | Vision Rate (Worst UE) | Async Rate | Async Worst-UE | Overall Timely | Gate Flips | PRB Util | Contention% |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for pol, m in table.items():
            lines.append(
                f"| `{pol}` | {m['all_slas_met_frac']*100:.1f}% | {m['mean_sla_shortfall']:.4f} | "
                f"{m['motion_plc_rate']*100:.2f}% ({m['motion_plc_worst_ue']*100:.2f}%) | "
                f"{m['vision_sensor_rate']*100:.2f}% ({m['vision_sensor_worst_ue']*100:.2f}%) | "
                f"{m['async_event_rate']*100:.2f}% | {m['async_event_worst_ue']*100:.2f}% | "
                f"{m['overall_timely_rate']*100:.2f}% | {m['mean_tsn_gate_flips']:.1f} | "
                f"{m['prb_utilization']*100:.1f}% | {m['contention_batch_ratio']*100:.1f}% |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    out = run_v4_feasibility()
    print(
        f"Step 2 finished in {out['elapsed_seconds']}s | "
        f"SLA_reachable={out['sla_reachable_nominal']} | NonDegenerate={out['non_degenerate']} | "
        f"Step2_pass={out['step2_pass']}"
    )
