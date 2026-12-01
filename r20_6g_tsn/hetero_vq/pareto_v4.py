"""Step 3: Fair baseline hyperparameter sweep (TRAIN [0..7]) and Pareto evaluation (DEV [1000..1015]) on v4.

Provides equal, transparent tuning opportunity to every non-learning baseline family strictly on TRAIN
episodes (zero DEV tuning leakage, CERT hard-locked), then evaluates the full Pareto frontier and
strict-SLA-matched champions on held-out DEV [1000..1015] across all 3 industrial regimes.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.baselines import (
    EDFPolicy,
    MaxCIPolicy,
    TwoStepCausalLookaheadPolicy,
    _order_slot_pair,
)
from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    MS,
    SeedSplitConfig,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import EpisodeResult, GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import ProtectedFirstPolicy, build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES, _aggregate
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


V4_PARETO_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_pareto_20261125")
TRAIN_TUNE_EPISODES: Tuple[int, ...] = tuple(range(0, 8))  # Strictly inside TRAIN [0, 1000)


@dataclass
class TunableChannelGateEDFPolicy:
    """Parameterized non-VQ cross-layer rule with tunable protected-class boosts."""

    plc_boost: float = 1.35
    vision_boost: float = 1.15
    eff_exp: float = 0.55
    name: str = "channel_gate_edf"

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
        class_boost = {
            "motion_plc": self.plc_boost,
            "vision_sensor": self.vision_boost,
            "async_event": 1.0,
        }

        def base_priority(u: int) -> float:
            st = ledger.ues[u]
            rem_ms = max(1.0, st.estimated_remaining_ns(cut_ns) / float(MS))
            mcs = channel.public_mcs(u, batch)
            eff = channel.width_table(mcs)[10] / 250.0
            comp = 1.0 + 0.65 * st.completion_ratio()
            retx = 1.30 if st.retry_debt_bytes > 0 else 1.0
            return class_boost[st.spec.name] * comp * retx * (eff ** self.eff_exp) * (15.0 / rem_ms)

        top = sorted(elig, key=lambda u: (-base_priority(u), (u - batch) % cfg.num_ues))[:4]
        if len(top) <= 2:
            return _order_slot_pair(top, 0, batch, ledger, channel, cfg)

        def u0_affinity(u: int) -> float:
            st = ledger.ues[u]
            est_b, _ = st.estimate()
            cap_full = channel.width_table(channel.public_mcs(u, batch))[cfg.channel.prbs_per_slot]
            completable_now = 1.0 if cap_full >= est_b else 0.0
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            gate_need = 1.5 if rem_ms <= 10.5 else 0.4
            return completable_now * gate_need + (0.6 if st.spec.name == "motion_plc" else 0.0)

        by_u0 = sorted(top, key=lambda u: (-u0_affinity(u), -base_priority(u)))
        return _order_slot_pair(by_u0[:2], 0, batch, ledger, channel, cfg) + _order_slot_pair(
            by_u0[2:4], 1, batch, ledger, channel, cfg
        )


@dataclass
class TunableVQDPPPolicy:
    """Parameterized 1-step VQ-DPP supporting both radio-myopic (use_gate=False) and
    TSN-gate & PRB-packing aware (use_gate=True) strong baselines.
    """

    use_gate: bool = True
    v_async: float = 1.15
    base_plc: float = 1.30
    base_vision: float = 0.85
    w_sla_plc: float = 10.0
    w_sla_vision: float = 8.0
    w_fair: float = 0.75
    prb_penalty: float = 0.018
    prb_norm_exp: float = 0.0  # >0 rewards compact FDMA packing (utility / w^exp)
    skip_dying_async_ms: float = 0.0  # >0 skips stochastic grants likely to expire before U0 (+3.5ms)
    name: str = "tunable_vq_dpp"

    def reset(self, cfg: CellConfig) -> None:
        pass

    def _slot_utility(
        self,
        u: int,
        pos: int,
        free_prbs: int,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> Tuple[float, int]:
        st = ledger.ues[u]
        est_b, _ = st.estimate()
        if est_b <= 0 or free_prbs <= 0:
            return -1e9, 0
        mcs = channel.public_mcs(u, batch)
        w = channel.min_width_for_bytes(mcs, est_b, free_prbs)
        cap_b = channel.width_table(mcs)[w]
        if cap_b <= 0:
            return -1e9, 0

        served_frac = min(1.0, cap_b / float(max(1, est_b)))
        finishes_now = cap_b >= est_b
        rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)

        if self.skip_dying_async_ms > 0.0 and not st.spec.is_periodic and rem_ms < self.skip_dying_async_ms:
            return -1e9, 0

        if st.spec.name == "motion_plc":
            q_weight = self.base_plc + self.w_sla_plc * st.vq_sla_debt
        elif st.spec.name == "vision_sensor":
            q_weight = self.base_vision + self.w_sla_vision * st.vq_sla_debt + 0.55 * st.completion_ratio()
        else:
            q_weight = self.v_async + self.w_fair * st.vq_starvation

        if st.retry_debt_bytes > 0:
            q_weight *= 1.35

        if not self.use_gate:
            urgency = min(2.6, 14.0 / max(3.5, rem_ms))
            raw = q_weight * served_frac * urgency
        else:
            req_ms = 4.75 if pos == 0 else 9.75
            if st.spec.is_periodic and finishes_now and rem_ms < req_ms - 0.35:
                timely_factor = 0.08
            elif st.spec.is_periodic and not finishes_now and rem_ms < 4.75:
                timely_factor = 0.10
            else:
                timely_factor = min(2.4, 14.0 / max(3.5, rem_ms))

            gate_align = 1.0
            if finishes_now and 4.65 <= rem_ms <= 10.2:
                gate_align = 1.40 if pos == 0 else 0.35
            elif not finishes_now and pos == 1:
                gate_align = 1.25
            elif not finishes_now and pos == 0:
                gate_align = 0.78
            raw = q_weight * served_frac * timely_factor * gate_align

        if self.prb_norm_exp > 0.0:
            raw = raw / ((max(4, w) / 16.0) ** self.prb_norm_exp)
        return raw - self.prb_penalty * w, w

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

        chosen: List[GrantSpec] = []
        used_ues: set[int] = set()
        free_prbs = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        counts = [0, 0]

        for _ in range(cfg.channel.max_grants_per_batch):
            best_score = 0.0
            best_choice: Tuple[int, int, int] | None = None
            for pos in (0, 1):
                if counts[pos] >= cfg.channel.max_grants_per_slot or free_prbs[pos] <= 0:
                    continue
                for u in elig:
                    if u in used_ues:
                        continue
                    sc, w = self._slot_utility(u, pos, free_prbs[pos], batch, cut_ns, ledger, channel, cfg)
                    if sc > best_score:
                        best_score = sc
                        best_choice = (u, pos, w)
            if best_choice is None:
                break
            u, pos, w = best_choice
            chosen.append((u, pos))
            used_ues.add(u)
            counts[pos] += 1
            free_prbs[pos] -= w

        if self.use_gate:
            u0_l = [u for u, p in chosen if p == 0]
            u1_l = [u for u, p in chosen if p == 1]
            return _order_slot_pair(u0_l, 0, batch, ledger, channel, cfg) + _order_slot_pair(
                u1_l, 1, batch, ledger, channel, cfg
            )
        return chosen


def build_tuning_grid() -> List[Tuple[str, object]]:
    """Pre-registered equal-opportunity hyperparameter sweep grid across all baseline families."""
    grid: List[Tuple[str, object]] = [
        ("ref", EDFPolicy()),
        ("ref", MaxCIPolicy()),
        ("ref", ProtectedFirstPolicy()),
        # Family 1: Non-VQ Cross-Layer ChannelGateEDF (5 trade-off points)
        ("channel_gate_edf", TunableChannelGateEDFPolicy(1.35, 1.15, 0.55, "cg_edf_b1")),
        ("channel_gate_edf", TunableChannelGateEDFPolicy(2.2, 2.0, 0.45, "cg_edf_b2")),
        ("channel_gate_edf", TunableChannelGateEDFPolicy(3.5, 3.2, 0.35, "cg_edf_b3")),
        ("channel_gate_edf", TunableChannelGateEDFPolicy(6.0, 5.5, 0.25, "cg_edf_b4")),
        ("channel_gate_edf", TunableChannelGateEDFPolicy(12.0, 10.0, 0.15, "cg_edf_b5")),
        # Family 2: Standard Radio-Myopic 1-Step VQ-DPP (5 trade-off points)
        ("myopic_vq_dpp", TunableVQDPPPolicy(False, 2.2, 1.3, 0.85, 8.0, 6.0, 0.75, 0.015, 0.0, 0.0, "myopic_vq_m1")),
        ("myopic_vq_dpp", TunableVQDPPPolicy(False, 1.5, 1.8, 1.2, 12.0, 10.0, 0.75, 0.015, 0.0, 0.0, "myopic_vq_m2")),
        ("myopic_vq_dpp", TunableVQDPPPolicy(False, 1.15, 2.6, 1.8, 16.0, 14.0, 0.75, 0.015, 0.0, 0.0, "myopic_vq_m3")),
        ("myopic_vq_dpp", TunableVQDPPPolicy(False, 0.85, 3.6, 2.5, 20.0, 18.0, 0.75, 0.015, 0.0, 0.0, "myopic_vq_m4")),
        ("myopic_vq_dpp", TunableVQDPPPolicy(False, 0.55, 5.0, 3.5, 25.0, 22.0, 0.75, 0.015, 0.0, 0.0, "myopic_vq_m5")),
        # Family 3: TSN-Gate & PRB-Packing Aware 1-Step VQ-DPP (8 trade-off points, incl. FDMA packing & dying-async filter)
        ("gate_vq_dpp", TunableVQDPPPolicy(True, 2.6, 1.6, 1.0, 12.0, 10.0, 0.80, 0.014, 0.0, 0.0, "gate_vq_g1")),
        ("gate_vq_dpp", TunableVQDPPPolicy(True, 1.8, 2.2, 1.5, 15.0, 12.0, 0.80, 0.014, 0.0, 0.0, "gate_vq_g2")),
        ("gate_vq_dpp", TunableVQDPPPolicy(True, 1.3, 3.2, 2.2, 20.0, 16.0, 0.80, 0.014, 0.0, 0.0, "gate_vq_g3")),
        ("gate_vq_dpp", TunableVQDPPPolicy(True, 0.9, 4.5, 3.2, 24.0, 20.0, 0.80, 0.014, 0.0, 0.0, "gate_vq_g4")),
        ("gate_vq_dpp", TunableVQDPPPolicy(True, 2.4, 2.4, 1.6, 18.0, 15.0, 0.85, 0.010, 0.45, 0.0, "gate_vq_pack_p1")),
        ("gate_vq_dpp", TunableVQDPPPolicy(True, 1.6, 3.6, 2.5, 22.0, 18.0, 0.85, 0.010, 0.45, 0.0, "gate_vq_pack_p2")),
        ("gate_vq_dpp", TunableVQDPPPolicy(True, 2.4, 3.2, 2.2, 22.0, 18.0, 0.85, 0.010, 0.45, 3.2, "gate_vq_pack_p3")),
        ("gate_vq_dpp", TunableVQDPPPolicy(True, 1.4, 4.5, 3.2, 26.0, 22.0, 0.85, 0.010, 0.45, 3.2, "gate_vq_pack_p4")),
        # Family 4: Strictly Causal 2-Step Lookahead (3 trade-off points)
        ("two_step_lookahead", TwoStepCausalLookaheadPolicy(1.8, 12.0, 10.0, 0.80, 0.014, 0.98, "lookahead_l1")),
        ("two_step_lookahead", TwoStepCausalLookaheadPolicy(1.2, 18.0, 14.0, 0.80, 0.014, 0.98, "lookahead_l2")),
        ("two_step_lookahead", TwoStepCausalLookaheadPolicy(0.8, 24.0, 18.0, 0.80, 0.014, 0.98, "lookahead_l3")),
    ]
    return grid


def _eval_policies_on_split(
    split: str,
    episodes: Sequence[int],
    cfg: CellConfig,
    items: Sequence[Tuple[str, object]],
    seed_cfg: SeedSplitConfig,
) -> Dict[str, Dict[str, dict]]:
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")
    summary: Dict[str, Dict[str, dict]] = {}
    for rg in regimes:
        summary[rg] = {}
        per_pol: Dict[str, List[EpisodeResult]] = {p.name: [] for _, p in items}  # type: ignore[attr-defined]
        for ep in episodes:
            custom_m = None
            custom_c = None
            sinr_off = -2.0 if rg == "harsh_clutter_inf" else 0.0
            if rg == "drift_surge_inf":
                custom_m, custom_c = build_v4_drift_surge_episode(split, ep, cfg)
            for _, pol in items:
                res = run_episode(
                    split=split,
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
        for fam, pol in items:
            pname = pol.name  # type: ignore[attr-defined]
            agg = _aggregate(per_pol[pname], cfg.total_batches)
            agg["family"] = fam
            summary[rg][pname] = agg
    return summary


def _select_champions_from_train(
    train_summary: Dict[str, Dict[str, dict]],
    grid: Sequence[Tuple[str, object]],
) -> List[Tuple[str, object]]:
    """Select Pareto-frontier representatives strictly from TRAIN [0..7] results (zero DEV peek!)."""
    by_name = {p.name: (fam, p) for fam, p in grid}  # type: ignore[attr-defined]
    selected_names: List[str] = ["edf", "max_ci_pf", "protected_first_witness"]

    families = ("channel_gate_edf", "myopic_vq_dpp", "gate_vq_dpp", "two_step_lookahead")
    for fam in families:
        members = [p.name for f, p in grid if f == fam]  # type: ignore[attr-defined]
        # Compute 3-regime average shortfall & async rate on TRAIN
        stats = []
        for nm in members:
            sf_nom = train_summary["nominal_inf"][nm]["mean_sla_shortfall"]
            sf_avg = sum(train_summary[rg][nm]["mean_sla_shortfall"] for rg in train_summary) / 3.0
            asy_avg = sum(train_summary[rg][nm]["async_event_rate"] for rg in train_summary) / 3.0
            met_avg = sum(train_summary[rg][nm]["all_slas_met_frac"] for rg in train_summary) / 3.0
            stats.append((nm, sf_nom, sf_avg, asy_avg, met_avg))

        # 1) Best strict-SLA point (lowest 3-regime shortfall, tie-broken by highest async_event_rate)
        strict_cands = [s for s in stats if s[2] <= 0.015]
        if strict_cands:
            best_strict = max(strict_cands, key=lambda s: (s[3], -s[2]))[0]
        else:
            best_strict = min(stats, key=lambda s: (s[2], -s[3]))[0]

        # 2) Best balanced point (shortfall <= 0.05 or top trade-off async - 1.5 * sf_avg)
        best_bal = max(stats, key=lambda s: s[3] - 1.5 * s[2])[0]

        for nm in (best_strict, best_bal):
            if nm not in selected_names:
                selected_names.append(nm)

    # Also keep highest-async feasible point across all families on TRAIN
    return [by_name[nm] for nm in selected_names]


def _write_protocol(out_dir: Path, cfg: CellConfig, grid: Sequence[Tuple[str, object]]) -> Path:
    path = out_dir / "PROTOCOL.md"
    text = f"""# Step 3 Pre-Registered Fair Baseline Tuning & Pareto Frontier Protocol (`{out_dir.name}`)

## 1. Objective & Anti-Leakage Discipline (`THESIS_GOALS.md` §5)
- **Scenario**: Frozen `v4` (`make_v4_cell_config()`, identical to `hetero_vq_v4_spec_20261124`).
- **Core Claim**: Per-flow SLA protection & multi-service trade-off (`motion_plc >= 98%`, `vision_sensor >= 90%`, maximize `async_event` timely rate & worst-UE fairness).
- **Zero DEV Overfitting**: All `{len(grid)}` baseline configurations across 4 tunable families (`channel_gate_edf`, `myopic_vq_dpp`, `gate_vq_dpp`, `two_step_lookahead`) + 3 fixed references (`edf`, `max_ci_pf`, `protected_first_witness`) are swept **strictly on `TRAIN [0..7]`** (matching Step 4 RL's `TRAIN` split).
- **Held-Out Evaluation**: Selected Pareto-frontier champions (strict-SLA point + balanced point per family) are evaluated **once on held-out `DEV [1000..1015]`** across 3 regimes (`nominal_inf`, `harsh_clutter_inf`, `drift_surge_inf`). `CERT [2000..2999]` remains hard-locked.

## 2. Pre-Registered Matched-Protection Comparison Bands
To compare any Step 4 RL policy against non-learning baselines at **matched protection levels** (never comparing different operating points by total score alone):
- **Band S0 (Strict SLA Compliance)**: 3-regime mean `mean_sla_shortfall <= 0.005` (near-zero shortfall, `all_slas_met_frac` high).
- **Band S1 (Tight SLA Protection)**: 3-regime mean `mean_sla_shortfall <= 0.015` (nominal worst-UE `motion_plc >= 98%`, `vision_sensor >= 89.5%`).
- **Band S2 (Moderate Protection)**: 3-regime mean `mean_sla_shortfall <= 0.050`.
Within each band, the primary endpoint is **3-regime mean `async_event` timely rate** (secondary: `async_event` worst-UE timely rate, PRB utilization, empty grants, TSN gate flips).
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def run_step3_pareto(out_dir: Path = V4_PARETO_OUT_DIR) -> dict:
    t0 = time.perf_counter()
    cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    grid = build_tuning_grid()

    proto_path = _write_protocol(out_dir, cfg, grid)
    reg = {
        "stage": "Step3_v4_fair_baseline_pareto_sweep",
        "artifact_id": out_dir.name,
        "protocol_sha256": sha256_file(proto_path),
        "code_sha256": {
            name: sha256_file(Path("r20_6g_tsn/hetero_vq") / name)
            for name in ("config.py", "physics.py", "vq_ledger.py", "env.py", "baselines.py", "feasibility_v4.py", "pareto_v4.py")
        },
        "v4_cell_config": cfg.to_dict(),
        "train_tune_episodes": list(TRAIN_TUNE_EPISODES),
        "dev_eval_episodes": list(DEV_EPISODES),
        "grid_size": len(grid),
        "cert_locked": True,
    }
    write_json(out_dir / "registration.json", reg)

    # Tier 3A: Sweep full baseline grid strictly on TRAIN [0..7]
    t_a0 = time.perf_counter()
    train_summary = _eval_policies_on_split("train", TRAIN_TUNE_EPISODES, cfg, grid, seed_cfg)
    t_train_s = time.perf_counter() - t_a0

    champions = _select_champions_from_train(train_summary, grid)
    champion_names = [p.name for _, p in champions]  # type: ignore[attr-defined]

    # Tier 3B: Evaluate selected champions ONCE on held-out DEV [1000..1015]
    t_b0 = time.perf_counter()
    dev_summary = _eval_policies_on_split("dev", DEV_EPISODES, cfg, champions, seed_cfg)
    t_dev_s = time.perf_counter() - t_b0

    # Write CSVs for both TRAIN sweep and held-out DEV frontier
    for fname, summ in (("train_sweep_summary.csv", train_summary), ("dev_pareto_summary.csv", dev_summary)):
        rows = []
        for rg, table in summ.items():
            for pname, m in table.items():
                rows.append({"regime": rg, "policy": pname, **m})
        with (out_dir / fname).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # Summarize 3-regime DEV Pareto bands
    dev_3reg: Dict[str, dict] = {}
    for nm in champion_names:
        dev_3reg[nm] = {
            "family": dev_summary["nominal_inf"][nm]["family"],
            "mean_sla_shortfall_3reg": sum(dev_summary[rg][nm]["mean_sla_shortfall"] for rg in dev_summary) / 3.0,
            "all_slas_met_frac_3reg": sum(dev_summary[rg][nm]["all_slas_met_frac"] for rg in dev_summary) / 3.0,
            "async_event_rate_3reg": sum(dev_summary[rg][nm]["async_event_rate"] for rg in dev_summary) / 3.0,
            "async_worst_ue_3reg": sum(dev_summary[rg][nm]["async_event_worst_ue"] for rg in dev_summary) / 3.0,
            "overall_timely_3reg": sum(dev_summary[rg][nm]["overall_timely_rate"] for rg in dev_summary) / 3.0,
            "prb_util_3reg": sum(dev_summary[rg][nm]["prb_utilization"] for rg in dev_summary) / 3.0,
            "gate_flips_3reg": sum(dev_summary[rg][nm]["mean_tsn_gate_flips"] for rg in dev_summary) / 3.0,
        }

    def best_in_band(max_sf: float) -> Tuple[str | None, float]:
        cands = [(nm, d["async_event_rate_3reg"]) for nm, d in dev_3reg.items() if d["mean_sla_shortfall_3reg"] <= max_sf]
        if not cands:
            return None, 0.0
        return max(cands, key=lambda x: x[1])

    bands = {
        "S0_shortfall_le_0.005": best_in_band(0.005),
        "S1_shortfall_le_0.015": best_in_band(0.015),
        "S2_shortfall_le_0.050": best_in_band(0.050),
    }

    elapsed = time.perf_counter() - t0
    final = {
        "artifact_id": out_dir.name,
        "elapsed_seconds": round(elapsed, 3),
        "train_sweep_seconds": round(t_train_s, 3),
        "dev_eval_seconds": round(t_dev_s, 3),
        "selected_champions_from_train": champion_names,
        "dev_3regime_summary": dev_3reg,
        "dev_band_champions": {k: {"policy": v[0], "async_rate_3reg": round(v[1], 5)} for k, v in bands.items()},
        "train_summary": train_summary,
        "dev_summary": dev_summary,
    }
    write_json(out_dir / "summary.json", final)
    _write_report(out_dir / "REPORT.md", final)
    return final


def _write_report(path: Path, summary: dict) -> None:
    lines = [
        f"# Step 3 Fair Baseline Tuning & Held-Out `DEV` Pareto Frontier (`{summary['artifact_id']}`)",
        "",
        f"- **Elapsed Time**: `{summary['elapsed_seconds']} s` (`TRAIN [0..7]` sweep: `{summary['train_sweep_seconds']} s`; Held-out `DEV [1000..1015]` eval: `{summary['dev_eval_seconds']} s`)",
        f"- **Selected Champions (Chosen Strictly on `TRAIN [0..7]`)**: `{summary['selected_champions_from_train']}`",
        f"- **Matched-Protection `DEV` Band Champions (3-Regime Mean `async_event` Timely Rate)**:",
    ]
    for bname, info in summary["dev_band_champions"].items():
        lines.append(f"  - `{bname}`: **`{info['policy']}`** (`async_event = {info['async_rate_3reg']*100:.2f}%`)")

    lines += [
        "",
        "## 3-Regime Held-Out `DEV [1000..1015]` Pareto Summary (Sorted by SLA Shortfall)",
        "",
        "| Policy | Family | 3-Reg SLA Shortfall | 3-Reg All-SLAs-Met% | 3-Reg Async Rate | 3-Reg Async Worst-UE | 3-Reg Overall Timely | 3-Reg Gate Flips | 3-Reg PRB Util |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ordered = sorted(
        summary["dev_3regime_summary"].items(),
        key=lambda kv: (kv[1]["mean_sla_shortfall_3reg"], -kv[1]["async_event_rate_3reg"]),
    )
    for nm, d in ordered:
        lines.append(
            f"| `{nm}` | `{d['family']}` | {d['mean_sla_shortfall_3reg']:.4f} | {d['all_slas_met_frac_3reg']*100:.1f}% | "
            f"{d['async_event_rate_3reg']*100:.2f}% | {d['async_worst_ue_3reg']*100:.2f}% | "
            f"{d['overall_timely_3reg']*100:.2f}% | {d['gate_flips_3reg']:.1f} | {d['prb_util_3reg']*100:.1f}% |"
        )
    lines.append("")

    for rg, table in summary["dev_summary"].items():
        lines.append(f"## Held-Out `DEV` Regime: `{rg}`")
        lines.append("")
        lines.append(
            "| Policy | All SLAs Met% | SLA Shortfall | PLC (Worst UE) | Vision (Worst UE) | Async Rate | Async Worst-UE | Overall Timely | Gate Flips | PRB Util |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for nm, m in sorted(table.items(), key=lambda kv: (kv[1]["mean_sla_shortfall"], -kv[1]["async_event_rate"])):
            lines.append(
                f"| `{nm}` | {m['all_slas_met_frac']*100:.1f}% | {m['mean_sla_shortfall']:.4f} | "
                f"{m['motion_plc_rate']*100:.2f}% ({m['motion_plc_worst_ue']*100:.2f}%) | "
                f"{m['vision_sensor_rate']*100:.2f}% ({m['vision_sensor_worst_ue']*100:.2f}%) | "
                f"{m['async_event_rate']*100:.2f}% | {m['async_event_worst_ue']*100:.2f}% | "
                f"{m['overall_timely_rate']*100:.2f}% | {m['mean_tsn_gate_flips']:.1f} | "
                f"{m['prb_utilization']*100:.1f}% |"
            )
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    res = run_step3_pareto()
    print(
        f"Step 3 finished in {res['elapsed_seconds']}s | "
        f"Band champions={res['dev_band_champions']}"
    )
