"""Steps 1 & 2 Pre-E4 Attribution & Diagnostic Suite (Zero RL Training, Zero CERT Access).

Step 1 (Equal-Opportunity TRAIN [0..7] Rule Retuning & Complete 2x2 Matrix):
  - Sweeps 3 non-learning baseline families strictly on TRAIN [0..7] across all 3 regimes:
      (a) Non-VQ protection-aligned rules (`channel_gate_edf` up to high protected boosts +
          channel-aware `protected_first_ch_edf`) to populate the `(Rule, No-VQ)` 2x2 cell cleanly.
      (b) Buffered `gate_vq_dpp` (18 aggressive-to-conservative configurations with kappa=1.28 Q_buf,
          low baseline / high Lyapunov gain, FDMA packing, dying-async filter, and hgate variants)
          so buffered rules receive equal tuning opportunity on TRAIN [0..7] (zero DEV peeking!).
      (c) Buffered `two_step_lookahead` (6 configurations with kappa=1.28 Q_buf).
  - Selects strict-protection champions strictly on TRAIN [0..7], then evaluates ONCE on held-out
    DEV [1000..1015] (3 in-dist + 4 OOD) with hierarchical (seed x episode) paired bootstrap CIs!

Step 2 (Read-Only Mechanistic Diagnostic of `ood_sla_tighten`):
  - Zero weight updates, zero new training (strictly honoring E3.3's final-dev-iteration contract).
  - Decomposes exact per-class (`motion_plc` vs `vision_sensor`) and per-UE (`UE 0..7`) failure
    rates, shortfall distributions, Q_buf trajectories, and baseline MLP risk-compensation effects
    under `ood_sla_tighten` (`PLC >= 99%, Vision >= 95%, -1.5 dB`) across all 10 seeds x 16 DEV eps.

CERT [2000..2999] remains HARD-LOCKED (`allow_cert=False`) throughout.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.baselines import TwoStepCausalLookaheadPolicy, _order_slot_pair
from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    MS,
    SeedSplitConfig,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.constrained_e2_v4 import _run_regime_episode
from r20_6g_tsn.hetero_vq.env import EpisodeResult, GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import ProtectedFirstPolicy
from r20_6g_tsn.hetero_vq.hlg_vq_rl import HierarchicalLyapunovVQPolicy
from r20_6g_tsn.hetero_vq.pareto_v4 import (
    TRAIN_TUNE_EPISODES,
    TunableChannelGateEDFPolicy,
    TunableVQDPPPolicy,
)
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES, _aggregate
from r20_6g_tsn.hetero_vq.stage_e3_1_v4 import _avg_multidim_3reg
from r20_6g_tsn.hetero_vq.stage_e3_3_controls_v4 import (
    CONTROLS_OUT_DIR,
    BufferedVQRuleWrapper,
)
from r20_6g_tsn.hetero_vq.stage_e3_3_v4 import E3_3_OUT_DIR, SAFETY_KAPPA
from r20_6g_tsn.hetero_vq.stage_e3_v4 import (
    E3_SEEDS_10,
    IN_DIST_REGIMES,
    OOD_REGIMES,
    make_ood_config_and_sinr,
)
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


FAIR_RULES_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_e3_3_fair_rules_20261125")


@dataclass
class ProtectedFirstChannelEDFPolicy:
    """Strictly causal non-VQ rule: prioritizes protected periodic UEs first, then schedules remaining
    capacity to async UEs via channel/deadline/packing-aware non-VQ scoring (zero VQ usage!).
    """

    eff_exp: float = 0.65
    skip_dying_async_ms: float = 0.0
    async_prb_norm_exp: float = 0.0
    vision_before_plc_slack_ms: float = 0.0
    name: str = "prot_first_ch_edf"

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

        prot: List[int] = []
        asyn: List[int] = []
        for u in elig:
            st = ledger.ues[u]
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            if st.spec.is_protected_sla:
                # Prune causally uncompletable periodic fragments
                est_b, _ = st.estimate()
                cap_51 = channel.width_table(channel.public_mcs(u, batch))[cfg.channel.prbs_per_slot]
                if rem_ms < 4.65 or (cap_51 < est_b and rem_ms < 9.65):
                    continue
                prot.append(u)
            else:
                if self.skip_dying_async_ms > 0.0 and rem_ms < self.skip_dying_async_ms:
                    continue
                asyn.append(u)

        def prot_key(u: int) -> Tuple[float, float, int]:
            st = ledger.ues[u]
            rem_ms = max(0.5, st.estimated_remaining_ns(cut_ns) / float(MS))
            is_plc = 0.0 if st.spec.name == "motion_plc" else 1.0
            if self.vision_before_plc_slack_ms > 0.0 and st.spec.name == "vision_sensor" and rem_ms <= self.vision_before_plc_slack_ms:
                is_plc = -0.5
            return (is_plc, rem_ms, (u - batch) % cfg.num_ues)

        def async_score(u: int) -> float:
            st = ledger.ues[u]
            est_b, _ = st.estimate()
            rem_ms = max(1.0, st.estimated_remaining_ns(cut_ns) / float(MS))
            mcs = channel.public_mcs(u, batch)
            w_min = channel.min_width_for_bytes(mcs, est_b, cfg.channel.prbs_per_slot)
            eff = channel.width_table(mcs)[10] / 250.0
            sc = (eff ** self.eff_exp) * (15.0 / rem_ms)
            if self.async_prb_norm_exp > 0.0:
                sc /= (max(4, w_min) / 16.0) ** self.async_prb_norm_exp
            return sc

        prot_sorted = sorted(prot, key=prot_key)
        asyn_sorted = sorted(asyn, key=lambda u: (-async_score(u), (u - batch) % cfg.num_ues))
        top = (prot_sorted + asyn_sorted)[: cfg.channel.max_grants_per_batch]
        if len(top) <= 2:
            return _order_slot_pair(top, 0, batch, ledger, channel, cfg)

        def u0_need(u: int) -> float:
            st = ledger.ues[u]
            est_b, _ = st.estimate()
            cap_51 = channel.width_table(channel.public_mcs(u, batch))[cfg.channel.prbs_per_slot]
            comp1 = 1.0 if cap_51 >= est_b else 0.0
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            if comp1 > 0.5 and 4.65 <= rem_ms <= 10.2:
                return 2.0 + (0.5 if st.spec.is_protected_sla else 0.0)
            return 0.5 if st.spec.name == "motion_plc" else 0.0

        by_u0 = sorted(top, key=lambda u: (-u0_need(u), 0 if ledger.ues[u].spec.is_protected_sla else 1))
        return _order_slot_pair(by_u0[:2], 0, batch, ledger, channel, cfg) + _order_slot_pair(
            by_u0[2:4], 1, batch, ledger, channel, cfg
        )


def build_equal_opportunity_rule_grid() -> List[Tuple[str, object]]:
    """Pre-registered wide equal-opportunity rule tuning grid for TRAIN [0..7]."""
    grid: List[Tuple[str, object]] = []

    # Family 1: Non-VQ protection-aligned rules (populates clean `(Rule, No-VQ)` 2x2 cell!)
    grid.extend([
        ("non_vq_rule", ProtectedFirstPolicy()),
        ("non_vq_rule", TunableChannelGateEDFPolicy(25.0, 22.0, 0.20, "cg_edf_h1")),
        ("non_vq_rule", TunableChannelGateEDFPolicy(60.0, 50.0, 0.25, "cg_edf_h2")),
        ("non_vq_rule", TunableChannelGateEDFPolicy(150.0, 120.0, 0.35, "cg_edf_h3")),
        ("non_vq_rule", TunableChannelGateEDFPolicy(350.0, 280.0, 0.45, "cg_edf_h4")),
        ("non_vq_rule", ProtectedFirstChannelEDFPolicy(0.65, 0.0, 0.0, 0.0, "pf_ch_edf_c1")),
        ("non_vq_rule", ProtectedFirstChannelEDFPolicy(0.85, 3.2, 0.0, 0.0, "pf_ch_edf_c2")),
        ("non_vq_rule", ProtectedFirstChannelEDFPolicy(0.85, 3.2, 0.45, 0.0, "pf_ch_edf_pack")),
        ("non_vq_rule", ProtectedFirstChannelEDFPolicy(0.65, 3.2, 0.25, 12.0, "pf_ch_edf_v12")),
    ])

    # Family 2: Buffered gate_vq_dpp (kappa=1.28) — includes aggressive low-base / high-w_sla points
    # deliberately designed to maximize async when Q_buf==0 while relying on Q_buf for 100% protection!
    buf_dpp_specs = [
        # (name, v_async, base_plc, base_vis, w_plc, w_vis, w_fair, prb_pen, prb_norm, skip_ms, hgate)
        ("bgvq_g3_h",      1.3, 3.2, 2.2, 20.0, 16.0, 0.80, 0.014, 0.00, 0.0, True),
        ("bgvq_g1_h",      2.6, 1.6, 1.0, 12.0, 10.0, 0.80, 0.014, 0.00, 0.0, True),
        ("bgvq_low1_h",    3.5, 0.6, 0.3, 30.0, 25.0, 0.80, 0.014, 0.00, 0.0, True),
        ("bgvq_low2_h",    5.0, 0.3, 0.15, 45.0, 40.0, 0.80, 0.014, 0.00, 0.0, True),
        ("bgvq_low3_h",    7.5, 0.15, 0.08, 65.0, 60.0, 0.80, 0.014, 0.00, 0.0, True),
        ("bgvq_low4_h",   10.0, 0.05, 0.05, 90.0, 85.0, 0.80, 0.014, 0.00, 0.0, True),
        ("bgvq_low2_raw",  5.0, 0.3, 0.15, 45.0, 40.0, 0.80, 0.014, 0.00, 0.0, False),
        ("bgvq_low3_raw",  7.5, 0.15, 0.08, 65.0, 60.0, 0.80, 0.014, 0.00, 0.0, False),
        ("bgvq_skip1_h",   3.5, 0.6, 0.3, 35.0, 30.0, 0.85, 0.012, 0.00, 3.2, True),
        ("bgvq_skip2_h",   6.0, 0.2, 0.1, 55.0, 50.0, 0.85, 0.012, 0.00, 3.2, True),
        ("bgvq_skip3_h",   8.5, 0.1, 0.05, 80.0, 75.0, 0.85, 0.012, 0.00, 3.2, True),
        ("bgvq_skip4_h",   6.0, 0.2, 0.1, 55.0, 50.0, 0.85, 0.012, 0.00, 4.5, True),
        ("bgvq_pack1_h",   4.0, 0.5, 0.25, 40.0, 35.0, 0.85, 0.010, 0.30, 3.2, True),
        ("bgvq_pack2_h",   6.5, 0.2, 0.1, 60.0, 55.0, 0.85, 0.010, 0.30, 3.2, True),
        ("bgvq_pack3_h",   6.5, 0.2, 0.1, 60.0, 55.0, 0.85, 0.010, 0.45, 3.2, True),
        ("bgvq_fair1_h",   5.0, 0.2, 0.1, 55.0, 50.0, 1.60, 0.012, 0.00, 3.2, True),
        ("bgvq_fair2_h",   7.0, 0.1, 0.05, 75.0, 70.0, 1.80, 0.012, 0.00, 3.2, True),
        ("bgvq_g4_h",      0.9, 4.5, 3.2, 24.0, 20.0, 0.80, 0.014, 0.00, 0.0, True),
    ]
    for nm, va, bp, bv, wp, wv, wf, pp, pn, sk, hg in buf_dpp_specs:
        inner = TunableVQDPPPolicy(True, va, bp, bv, wp, wv, wf, pp, pn, sk, nm)
        grid.append(("buffered_gate_vq", BufferedVQRuleWrapper(inner, nm, SAFETY_KAPPA, gate_starvation=hg)))

    # Family 3: Buffered 2-step causal lookahead (kappa=1.28)
    buf_la_specs = [
        ("bla_l1_h", 1.8, 12.0, 10.0, True),
        ("bla_l3_h", 0.8, 24.0, 18.0, True),
        ("bla_ag1_h", 3.2, 35.0, 30.0, True),
        ("bla_ag2_h", 5.0, 55.0, 48.0, True),
        ("bla_ag3_h", 7.0, 75.0, 65.0, True),
        ("bla_ag2_raw", 5.0, 55.0, 48.0, False),
    ]
    for nm, va, wp, wv, hg in buf_la_specs:
        inner = TwoStepCausalLookaheadPolicy(va, wp, wv, 0.80, 0.014, 0.98, nm)
        grid.append(("buffered_lookahead", BufferedVQRuleWrapper(inner, nm, SAFETY_KAPPA, gate_starvation=hg)))

    return grid


def hierarchical_paired_bootstrap(
    arm_a_seed_ep: Sequence[Sequence[float]],
    arm_b_seed_ep: Sequence[Sequence[float]],
    n_boot: int = 4000,
    seed: int = 20261125,
) -> dict:
    """Two-level hierarchical paired bootstrap resampling BOTH seeds (S) and paired episodes (E).

    `arm_a_seed_ep[s][e]` is metric of arm A for seed `s` on episode `e`.
    For a deterministic baseline B, pass `arm_b_seed_ep = [ep_vals_b] * S` so episode resampling
    is paired across A and B while seed resampling captures RL training variance!
    """
    n_seeds = len(arm_a_seed_ep)
    n_eps = len(arm_a_seed_ep[0])
    # Point estimate
    diff_mat = [
        [arm_a_seed_ep[s][e] - arm_b_seed_ep[s][e] for e in range(n_eps)]
        for s in range(n_seeds)
    ]
    obs_mean = sum(sum(row) for row in diff_mat) / float(n_seeds * n_eps)

    rng = random.Random(seed)
    boot_means: List[float] = []
    for _ in range(n_boot):
        s_idx = [rng.randrange(n_seeds) for _ in range(n_seeds)]
        e_idx = [rng.randrange(n_eps) for _ in range(n_eps)]
        tot = 0.0
        for s in s_idx:
            row = diff_mat[s]
            for e in e_idx:
                tot += row[e]
        boot_means.append(tot / float(n_seeds * n_eps))

    boot_means.sort()
    lo = boot_means[int(0.025 * n_boot)]
    hi = boot_means[int(0.975 * n_boot)]
    p_le0 = sum(1 for v in boot_means if v <= 0.0) / float(n_boot)
    p_ge0 = sum(1 for v in boot_means if v >= 0.0) / float(n_boot)
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    return {
        "n_seeds": n_seeds,
        "n_episodes": n_eps,
        "n_boot": n_boot,
        "mean_diff": round(obs_mean, 5),
        "ci95_low": round(lo, 5),
        "ci95_high": round(hi, 5),
        "boot_p_two_sided": round(p_two, 5),
    }


# Top-level picklable workers
def _eval_split_worker(args: Tuple[str, object, str, Tuple[int, ...], CellConfig, SeedSplitConfig]) -> Tuple[str, str, dict, Dict[str, List[dict]]]:
    fam, pol, split, ep_ids, cfg, seed_cfg = args
    by_rg: Dict[str, dict] = {}
    ep_details: Dict[str, List[dict]] = {}
    for rg in IN_DIST_REGIMES:
        eps: List[EpisodeResult] = [_run_regime_episode(split, ep, rg, cfg, pol, seed_cfg) for ep in ep_ids]  # type: ignore[arg-type]
        by_rg[rg] = _aggregate(eps, cfg.total_batches)
        ep_details[rg] = [
            {
                "ep": r.episode_id,
                "sf": r.sla_shortfall_sum,
                "met": 1.0 if r.all_protected_slas_met else 0.0,
                "async": r.class_timely_rate["async_event"],
                "wue": r.class_worst_ue_rate["async_event"],
                "overall": r.overall_timely_rate,
                "p99": r.p99_e2e_delay_ms,
                "prb": r.prb_utilization,
                "exp_kb": r.costs["expired_ip_bytes"] / 1024.0,
            }
            for r in eps
        ]
    return fam, pol.name, {"three_regime": _avg_multidim_3reg(by_rg), "by_regime": by_rg}, ep_details  # type: ignore[attr-defined]


def _eval_ood_worker(args: Tuple[str, object, CellConfig, SeedSplitConfig]) -> Tuple[str, dict]:
    _, pol, base_cfg, seed_cfg = args
    by_rg: Dict[str, dict] = {}
    for rg in OOD_REGIMES:
        ood_cfg, sinr_off = make_ood_config_and_sinr(rg, base_cfg)
        eps = [
            run_episode("dev", ep, ood_cfg, pol, seed_cfg=seed_cfg, allow_cert=False, sinr_offset_db=sinr_off)  # type: ignore[arg-type]
            for ep in DEV_EPISODES
        ]
        by_rg[rg] = _aggregate(eps, ood_cfg.total_batches)
    return pol.name, by_rg  # type: ignore[attr-defined]


def _eval_rl_ep_worker(args: Tuple[str, int, List[float], bool, float, CellConfig, SeedSplitConfig]) -> Tuple[str, int, List[dict]]:
    arm, sd, theta, use_vq, kappa, cfg, seed_cfg = args
    pol = HierarchicalLyapunovVQPolicy(
        theta, use_vq=use_vq, name=f"{arm}_s{sd}", ablation_mode=("full" if use_vq else "no_vq"), safety_kappa=kappa
    )
    ep_rows: List[dict] = []
    for rg in IN_DIST_REGIMES:
        for ep in DEV_EPISODES:
            r = _run_regime_episode("dev", ep, rg, cfg, pol, seed_cfg)  # type: ignore[arg-type]
            ep_rows.append({
                "rg": rg, "ep": ep,
                "sf": r.sla_shortfall_sum,
                "met": 1.0 if r.all_protected_slas_met else 0.0,
                "async": r.class_timely_rate["async_event"],
                "wue": r.class_worst_ue_rate["async_event"],
                "p99": r.p99_e2e_delay_ms,
                "exp_kb": r.costs["expired_ip_bytes"] / 1024.0,
            })
    return arm, sd, ep_rows


def _diag_tighten_worker(args: Tuple[str, int, object, CellConfig, SeedSplitConfig]) -> Tuple[str, int, dict]:
    arm, sd, pol, base_cfg, seed_cfg = args
    tight_cfg, sinr_off = make_ood_config_and_sinr("ood_sla_tighten", base_cfg)
    eps: List[EpisodeResult] = [
        run_episode("dev", ep, tight_cfg, pol, seed_cfg=seed_cfg, allow_cert=False, sinr_offset_db=sinr_off)  # type: ignore[arg-type]
        for ep in DEV_EPISODES
    ]
    n = float(len(eps))
    plc_fail_eps = 0
    vis_fail_eps = 0
    both_fail_eps = 0
    plc_sf_sum = 0.0
    vis_sf_sum = 0.0
    ue_rates = [0.0] * 8
    ue_fail_cnt = [0] * 8
    max_ue_shortfalls = []
    for r in eps:
        p_sf = sum(max(0.0, 0.99 - r.ue_timely_rate[u]) for u in range(0, 4))
        v_sf = sum(max(0.0, 0.95 - r.ue_timely_rate[u]) for u in range(4, 8))
        plc_sf_sum += p_sf
        vis_sf_sum += v_sf
        pf = p_sf > 1e-12
        vf = v_sf > 1e-12
        if pf:
            plc_fail_eps += 1
        if vf:
            vis_fail_eps += 1
        if pf and vf:
            both_fail_eps += 1
        mx_u = 0.0
        for u in range(8):
            ue_rates[u] += r.ue_timely_rate[u]
            tgt = 0.99 if u < 4 else 0.95
            if r.ue_timely_rate[u] + 1e-12 < tgt:
                ue_fail_cnt[u] += 1
                mx_u = max(mx_u, tgt - r.ue_timely_rate[u])
        max_ue_shortfalls.append(mx_u)
    return arm, sd, {
        "all_met_frac": sum(1.0 for r in eps if r.all_protected_slas_met) / n,
        "plc_all_met_frac": 1.0 - plc_fail_eps / n,
        "vis_all_met_frac": 1.0 - vis_fail_eps / n,
        "both_fail_frac": both_fail_eps / n,
        "mean_total_sf": sum(r.sla_shortfall_sum for r in eps) / n,
        "mean_plc_sf": plc_sf_sum / n,
        "mean_vis_sf": vis_sf_sum / n,
        "mean_max_single_ue_sf": sum(max_ue_shortfalls) / n,
        "mean_plc_rate": sum(r.class_timely_rate["motion_plc"] for r in eps) / n,
        "mean_vis_rate": sum(r.class_timely_rate["vision_sensor"] for r in eps) / n,
        "mean_plc_wue": sum(r.class_worst_ue_rate["motion_plc"] for r in eps) / n,
        "mean_vis_wue": sum(r.class_worst_ue_rate["vision_sensor"] for r in eps) / n,
        "mean_async_rate": sum(r.class_timely_rate["async_event"] for r in eps) / n,
        "per_ue_mean_rate": [round(x / n, 5) for x in ue_rates],
        "per_ue_fail_frac": [round(c / n, 4) for c in ue_fail_cnt],
    }


def run_step1_and_step2(out_dir: Path = FAIR_RULES_OUT_DIR, max_workers: int = 8) -> dict:
    t0 = time.perf_counter()
    cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    grid = build_equal_opportunity_rule_grid()

    out_dir.mkdir(parents=True, exist_ok=True)
    proto_path = out_dir / "PROTOCOL.md"
    proto_text = f"""# Steps 1 & 2 Protocol: Equal-Opportunity TRAIN Rule Retuning & Read-Only `ood_sla_tighten` Diagnostic (`{out_dir.name}`)

## 1. Zero RL Training & Zero CERT Access Contract
- **No new RL training**: Honors E3.3's pre-registered stopping rule (no further development training loops).
- **Blind Confirmation Split**: **`CERT [2000..2999]` remains HARD-LOCKED (`allow_cert=False`).**
- **Step 1 (Equal-Opportunity `TRAIN [0..7]` Retuning)**:
  - Sweeps `{len(grid)}` non-learning rule configurations across 3 families strictly on `TRAIN [0..7]` (3 regimes = 24 eps/rule):
    1. `non_vq_rule` (9 configs: `protected_first_witness`, high-boost `cg_edf_h1..h4`, channel/packing-aware `pf_ch_edf_*`) -> completes the `(Rule, No-VQ)` 2x2 cell at matched protection!
    2. `buffered_gate_vq` (18 configs with exact E3.3 `kappa=1.28` `Q_buf(t)`, including ultra-aggressive low-base / high-`w_sla` + dying-async skip + FDMA packing + `hgate`).
    3. `buffered_lookahead` (6 configs with exact `kappa=1.28` `Q_buf(t)`).
  - Strictly on `TRAIN [0..7]`, selects per family: (i) highest `Async` with `All-Met_train >= 90% & SF_train <= 0.005`, (ii) highest `Async + 0.20 * WUE` with `All-Met_train >= 90%`, and (iii) highest `Async` with `All-Met_train == 100%`.
  - Evaluates selected champions ONCE on held-out `DEV [1000..1015]` (3 in-dist + 4 OOD) and computes **hierarchical `(seed x episode)` paired bootstrap** (`B=4000`) against 10-seed `E3.3 cem_hlg_buf_vq_rl` and `cem_rl_no_vq_buf_train`.
- **Step 2 (Read-Only `ood_sla_tighten` Diagnostic)**:
  - Diagnoses exact per-class (`motion_plc` vs `vision_sensor`) and per-UE (`UE 0..7`) failure breakdown on `DEV [1000..1015]` across frozen 10-seed `E3.3`, 10-seed `no_vq_buf_train`, `E3.3` with `kappa=0` at inference (diagnostic counterfactual!), and `TRAIN`-selected buffered rules.
"""
    proto_path.write_text(proto_text, encoding="utf-8")
    write_json(out_dir / "registration.json", {
        "stage": "Stage_E3_3_Steps1_2_fair_rule_retuning_and_tighten_diag",
        "artifact_id": out_dir.name,
        "protocol_sha256": sha256_file(proto_path),
        "code_sha256": sha256_file(Path("r20_6g_tsn/hetero_vq/stage_e3_3_fair_rules_and_diag_v4.py")),
        "grid_size": len(grid),
        "train_episodes": list(TRAIN_TUNE_EPISODES),
        "dev_episodes": list(DEV_EPISODES),
        "cert_locked": True,
    })
    print(f"[Steps 1+2] Frozen protocol in {out_dir} | Grid size={len(grid)} rules on TRAIN [0..7]", flush=True)

    # 1A. Sweep full rule grid strictly on TRAIN [0..7]
    t_tr0 = time.perf_counter()
    train_res: Dict[str, dict] = {}
    fam_map: Dict[str, str] = {}
    pol_map: Dict[str, object] = {}
    for fam, pol in grid:
        fam_map[pol.name] = fam  # type: ignore[attr-defined]
        pol_map[pol.name] = pol  # type: ignore[attr-defined]

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        jobs = [(fam, pol, "train", TRAIN_TUNE_EPISODES, cfg, seed_cfg) for fam, pol in grid]
        for fam, nm, rec, _ in pool.map(_eval_split_worker, jobs):
            train_res[nm] = {"family": fam, **rec}
    t_tr_s = time.perf_counter() - t_tr0
    print(f"[Step 1A] TRAIN [0..7] sweep of {len(grid)} rules finished in {t_tr_s:.1f}s.", flush=True)

    # 1B. Strictly TRAIN-based champion selection per family (zero DEV peeking!)
    selected_names: List[str] = []
    selection_log: Dict[str, dict] = {}
    for fam in ("non_vq_rule", "buffered_gate_vq", "buffered_lookahead"):
        members = [nm for nm, f in fam_map.items() if f == fam]
        strict90 = [
            nm for nm in members
            if train_res[nm]["three_regime"]["all_slas_met_frac"] >= 0.90
            and train_res[nm]["three_regime"]["mean_sla_shortfall"] <= 0.005
        ]
        strict100 = [
            nm for nm in members
            if train_res[nm]["three_regime"]["all_slas_met_frac"] >= 0.999
            and train_res[nm]["three_regime"]["mean_sla_shortfall"] <= 1e-9
        ]
        best_90_async = (
            max(strict90, key=lambda nm: (train_res[nm]["three_regime"]["async_event_rate"], -train_res[nm]["three_regime"]["mean_sla_shortfall"]))
            if strict90 else min(members, key=lambda nm: train_res[nm]["three_regime"]["mean_sla_shortfall"])
        )
        best_90_bal = (
            max(strict90, key=lambda nm: train_res[nm]["three_regime"]["async_event_rate"] + 0.20 * train_res[nm]["three_regime"]["async_worst_ue"])
            if strict90 else best_90_async
        )
        best_100 = (
            max(strict100, key=lambda nm: train_res[nm]["three_regime"]["async_event_rate"])
            if strict100 else best_90_async
        )
        selection_log[fam] = {
            "n_candidates": len(members),
            "n_strict90_on_train": len(strict90),
            "n_strict100_on_train": len(strict100),
            "champ_strict90_async": best_90_async,
            "champ_strict90_balanced": best_90_bal,
            "champ_strict100_async": best_100,
        }
        for nm in (best_90_async, best_90_bal, best_100):
            if nm not in selected_names:
                selected_names.append(nm)
        print(
            f"  [TRAIN select] {fam:18s} -> 90%_async={best_90_async} "
            f"(TR Met={train_res[best_90_async]['three_regime']['all_slas_met_frac']*100:.1f}%, Asy={train_res[best_90_async]['three_regime']['async_event_rate']*100:.2f}%), "
            f"100%={best_100} (TR Asy={train_res[best_100]['three_regime']['async_event_rate']*100:.2f}%)",
            flush=True,
        )

    # 1C. Evaluate TRAIN-selected champions ONCE on held-out DEV [1000..1015] (in-dist + 4 OOD)
    t_dv0 = time.perf_counter()
    dev_rules: Dict[str, dict] = {}
    dev_rules_ep: Dict[str, List[dict]] = {}
    dev_rules_ood: Dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        ind_jobs = [(fam_map[nm], pol_map[nm], "dev", DEV_EPISODES, cfg, seed_cfg) for nm in selected_names]
        for fam, nm, rec, ep_det in pool.map(_eval_split_worker, ind_jobs):
            dev_rules[nm] = {"family": fam, **rec}
            flat_eps = []
            for rg in IN_DIST_REGIMES:
                for row in ep_det[rg]:
                    flat_eps.append({"rg": rg, **row})
            dev_rules_ep[nm] = flat_eps

        ood_jobs = [(fam_map[nm], pol_map[nm], cfg, seed_cfg) for nm in selected_names]
        for nm, by_rg in pool.map(_eval_ood_worker, ood_jobs):
            dev_rules_ood[nm] = by_rg
    t_dv_s = time.perf_counter() - t_dv0
    print(f"[Step 1C] Held-out DEV eval of {len(selected_names)} TRAIN-selected champions finished in {t_dv_s:.1f}s.", flush=True)
    for nm in selected_names:
        r3 = dev_rules[nm]["three_regime"]
        print(
            f"  DEV {nm:18s} ({fam_map[nm]:18s}) | SF={r3['mean_sla_shortfall']:.4f} AllMet={r3['all_slas_met_frac']*100:5.1f}% "
            f"Async={r3['async_event_rate']*100:5.2f}% WUE={r3['async_worst_ue']*100:5.2f}% "
            f"P99={r3['p99_e2e_delay_ms']:.2f}ms PRB={r3['prb_utilization']*100:4.1f}% Exp={r3['mean_expired_kb']:.1f}KB",
            flush=True,
        )

    # 1D. Collect exact per-episode (48 DEV eps x 10 seeds) arrays for frozen E3.3 & no_vq_buf_train
    # for two-level hierarchical (seed x episode) paired bootstrap!
    t_bt0 = time.perf_counter()
    e33_ckpts = json.loads((E3_3_OUT_DIR / "e3_3_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]["cem_hlg_buf_vq_rl"]
    nv_buf_ckpts = json.loads((CONTROLS_OUT_DIR / "novq_buf_train_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]

    rl_ep_jobs = (
        [("e3_3_buf", sd, e33_ckpts[str(sd)], True, SAFETY_KAPPA, cfg, seed_cfg) for sd in E3_SEEDS_10]
        + [("novq_buf_train", sd, nv_buf_ckpts[str(sd)], False, 0.0, cfg, seed_cfg) for sd in E3_SEEDS_10]
    )
    rl_ep_data: Dict[str, Dict[int, List[dict]]] = {"e3_3_buf": {}, "novq_buf_train": {}}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for arm, sd, rows in pool.map(_eval_rl_ep_worker, rl_ep_jobs):
            rl_ep_data[arm][sd] = rows

    def _mat(arm: str, key: str) -> List[List[float]]:
        return [[row[key] for row in rl_ep_data[arm][sd]] for sd in E3_SEEDS_10]

    def _rule_mat(nm: str, key: str) -> List[List[float]]:
        vals = [row[key] for row in dev_rules_ep[nm]]
        return [vals for _ in E3_SEEDS_10]

    best_buf_vq_rule = selection_log["buffered_gate_vq"]["champ_strict90_async"]
    best_non_vq_rule = selection_log["non_vq_rule"]["champ_strict90_async"]
    best_buf_la_rule = selection_log["buffered_lookahead"]["champ_strict90_async"]

    boot_stats = {
        "e33_vs_novq_buf_train_async": hierarchical_paired_bootstrap(_mat("e3_3_buf", "async"), _mat("novq_buf_train", "async")),
        "e33_vs_novq_buf_train_wue": hierarchical_paired_bootstrap(_mat("e3_3_buf", "wue"), _mat("novq_buf_train", "wue")),
        "e33_vs_novq_buf_train_met": hierarchical_paired_bootstrap(_mat("e3_3_buf", "met"), _mat("novq_buf_train", "met")),
        "e33_vs_novq_buf_train_p99": hierarchical_paired_bootstrap(_mat("e3_3_buf", "p99"), _mat("novq_buf_train", "p99")),
        f"e33_vs_{best_buf_vq_rule}_async": hierarchical_paired_bootstrap(_mat("e3_3_buf", "async"), _rule_mat(best_buf_vq_rule, "async")),
        f"e33_vs_{best_buf_vq_rule}_wue": hierarchical_paired_bootstrap(_mat("e3_3_buf", "wue"), _rule_mat(best_buf_vq_rule, "wue")),
        f"e33_vs_{best_buf_vq_rule}_met": hierarchical_paired_bootstrap(_mat("e3_3_buf", "met"), _rule_mat(best_buf_vq_rule, "met")),
        f"e33_vs_{best_buf_la_rule}_async": hierarchical_paired_bootstrap(_mat("e3_3_buf", "async"), _rule_mat(best_buf_la_rule, "async")),
        f"novq_buf_train_vs_{best_non_vq_rule}_async": hierarchical_paired_bootstrap(_mat("novq_buf_train", "async"), _rule_mat(best_non_vq_rule, "async")),
        # Complete 2x2 interaction: (RL+VQ - RL+noVQ) - (Rule+VQ - Rule+noVQ)
        "interaction_2x2_async": hierarchical_paired_bootstrap(
            [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(_mat("e3_3_buf", "async"), _mat("novq_buf_train", "async"))],
            [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(_rule_mat(best_buf_vq_rule, "async"), _rule_mat(best_non_vq_rule, "async"))],
        ),
    }
    print(f"[Step 1D] Hierarchical (seed x episode) bootstrap finished in {time.perf_counter()-t_bt0:.1f}s.", flush=True)

    # Step 2: Read-Only Mechanistic Diagnostic of `ood_sla_tighten` (zero training!)
    t_dg0 = time.perf_counter()
    diag_jobs: List[Tuple[str, int, object, CellConfig, SeedSplitConfig]] = []
    for sd in E3_SEEDS_10:
        diag_jobs.append(("e3_3_buf_k128", sd, HierarchicalLyapunovVQPolicy(e33_ckpts[str(sd)], True, f"e33_s{sd}", "full", safety_kappa=SAFETY_KAPPA), cfg, seed_cfg))
        # Read-only counterfactual: same frozen E3.3 weights, disable ONLY kappa buffer at eval (k=0)
        diag_jobs.append(("e3_3_frozen_k0_diag", sd, HierarchicalLyapunovVQPolicy(e33_ckpts[str(sd)], True, f"e33_k0_s{sd}", "full", safety_kappa=0.0), cfg, seed_cfg))
        diag_jobs.append(("novq_buf_train", sd, HierarchicalLyapunovVQPolicy(nv_buf_ckpts[str(sd)], False, f"nvb_s{sd}", "no_vq", safety_kappa=0.0), cfg, seed_cfg))
    for nm in (best_buf_vq_rule, best_non_vq_rule):
        diag_jobs.append((nm, -1, pol_map[nm], cfg, seed_cfg))

    diag_raw: Dict[str, List[dict]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for arm, _, drec in pool.map(_diag_tighten_worker, diag_jobs):
            diag_raw.setdefault(arm, []).append(drec)

    diag_summary: Dict[str, dict] = {}
    for arm, recs in diag_raw.items():
        n = float(len(recs))
        diag_summary[arm] = {
            k: round(sum(r[k] for r in recs) / n, 5)
            for k in (
                "all_met_frac", "plc_all_met_frac", "vis_all_met_frac", "both_fail_frac",
                "mean_total_sf", "mean_plc_sf", "mean_vis_sf", "mean_max_single_ue_sf",
                "mean_plc_rate", "mean_vis_rate", "mean_plc_wue", "mean_vis_wue", "mean_async_rate",
            )
        }
        diag_summary[arm]["per_ue_mean_rate"] = [
            round(sum(r["per_ue_mean_rate"][u] for r in recs) / n, 4) for u in range(8)
        ]
        diag_summary[arm]["per_ue_fail_frac"] = [
            round(sum(r["per_ue_fail_frac"][u] for r in recs) / n, 4) for u in range(8)
        ]
    t_dg_s = time.perf_counter() - t_dg0
    print(f"[Step 2] Read-only `ood_sla_tighten` diagnostic finished in {t_dg_s:.1f}s.", flush=True)

    # Save TRAIN sweep CSV
    tr_rows = []
    for nm, rec in train_res.items():
        row = {"policy": nm, "family": rec["family"]}
        row.update({k: round(v, 5) for k, v in rec["three_regime"].items()})
        tr_rows.append(row)
    with (out_dir / "train_rule_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tr_rows[0].keys()))
        w.writeheader()
        w.writerows(tr_rows)

    e33_ref = json.loads((E3_3_OUT_DIR / "summary.json").read_text(encoding="utf-8"))["arm_summary_3reg"]["cem_hlg_buf_vq_rl"]
    nvb_ref = json.loads((CONTROLS_OUT_DIR / "summary.json").read_text(encoding="utf-8"))["novq_buf_train_3reg"]

    summary = {
        "artifact_id": out_dir.name,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "train_sweep_seconds": round(t_tr_s, 3),
        "dev_eval_seconds": round(t_dv_s, 3),
        "tighten_diag_seconds": round(t_dg_s, 3),
        "cert_locked": True,
        "train_selection_log": selection_log,
        "selected_champions_dev_3reg": {nm: dev_rules[nm]["three_regime"] for nm in selected_names},
        "selected_champions_dev_ood": dev_rules_ood,
        "rl_refs_dev_3reg": {"cem_hlg_buf_vq_rl": e33_ref, "cem_rl_no_vq_buf_train": nvb_ref},
        "hierarchical_bootstrap_4000": boot_stats,
        "step2_ood_sla_tighten_diagnostic": diag_summary,
    }
    write_json(out_dir / "summary.json", summary)
    _write_report(out_dir / "REPORT.md", summary, fam_map)
    print(f"[Steps 1+2] ALL DONE in {summary['elapsed_seconds']}s | Report: {out_dir / 'REPORT.md'}", flush=True)
    return summary


def _write_report(path: Path, s: dict, fam_map: Dict[str, str]) -> None:
    sel = s["train_selection_log"]
    dev_r = s["selected_champions_dev_3reg"]
    dev_ood = s["selected_champions_dev_ood"]
    rl = s["rl_refs_dev_3reg"]
    bt = s["hierarchical_bootstrap_4000"]
    dg = s["step2_ood_sla_tighten_diagnostic"]

    b_nv_r = sel["non_vq_rule"]["champ_strict90_async"]
    b_vq_r = sel["buffered_gate_vq"]["champ_strict90_async"]
    b_la_r = sel["buffered_lookahead"]["champ_strict90_async"]

    lines = [
        f"# Steps 1 & 2 Report: Equal-Opportunity TRAIN Rule Retuning & Read-Only `ood_sla_tighten` Diagnostic (`{s['artifact_id']}`)",
        "",
        f"- **Elapsed Time**: `{s['elapsed_seconds']} s` (TRAIN sweep: `{s['train_sweep_seconds']} s`; DEV eval: `{s['dev_eval_seconds']} s`; Tighten diagnostic: `{s['tighten_diag_seconds']} s`)",
        "- **Zero RL Training & Zero DEV Rule Peeking**: All 33 non-learning rules swept strictly on `TRAIN [0..7]`, champions selected strictly on `TRAIN [0..7]`, evaluated once on held-out `DEV [1000..1015]`. **`CERT [2000..2999]` HARD-LOCKED (`allow_cert=False`)**.",
        "",
        "## 1. Step 1 — Held-Out `DEV [1000..1015]` Complete 2×2 Attribution & TRAIN-Selected Champions",
        "",
        "| Method | Family / 2×2 Role | SF | All-Met% | PLC% | Vision% | Async% | W-UE% | Overall% | P99 (ms) | Expired (KB) | PRB% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nm, r in dev_r.items():
        lines.append(
            f"| `{nm}` | `{fam_map[nm]}` (TRAIN-selected) | {r['mean_sla_shortfall']:.4f} | {r['all_slas_met_frac']*100:.1f}% | "
            f"{r['motion_plc_rate']*100:.2f}% | {r['vision_sensor_rate']*100:.2f}% | "
            f"{r['async_event_rate']*100:.2f}% | {r['async_worst_ue']*100:.2f}% | "
            f"{r['overall_timely_rate']*100:.2f}% | {r['p99_e2e_delay_ms']:.2f} | "
            f"{r['mean_expired_kb']:.1f} | {r['prb_utilization']*100:.1f}% |"
        )
    for nm, role in (("cem_rl_no_vq_buf_train", "(RL, No-VQ+BufTrain, 10s)"), ("cem_hlg_buf_vq_rl", "**(RL, HLG-VQ-Buf, 10s)**")):
        r = rl[nm]
        lines.append(
            f"| `{nm}` | {role} | {r['mean_sla_shortfall_mean']:.4f} | {r['all_slas_met_frac_mean']*100:.1f}% | "
            f"{r['motion_plc_rate_mean']*100:.2f}% | {r['vision_sensor_rate_mean']*100:.2f}% | "
            f"{r['async_event_rate_mean']*100:.2f}% | {r['async_worst_ue_mean']*100:.2f}% | "
            f"{r['overall_timely_rate_mean']*100:.2f}% | {r['p99_e2e_delay_ms_mean']:.2f} | "
            f"{r['mean_expired_kb_mean']:.1f} | {r['prb_utilization_mean']*100:.1f}% |"
        )

    lines += [
        "",
        "### Complete 2×2 Matrix (Strict Matched Protection on `DEV`, All `TRAIN`-Selected)",
        "",
        f"- **(Rule, No-VQ)** `{b_nv_r}`: `All-Met = {dev_r[b_nv_r]['all_slas_met_frac']*100:.1f}%`, `Async = {dev_r[b_nv_r]['async_event_rate']*100:.2f}%`, `W-UE = {dev_r[b_nv_r]['async_worst_ue']*100:.2f}%`",
        f"- **(Rule, Buf-VQ)** `{b_vq_r}`: `All-Met = {dev_r[b_vq_r]['all_slas_met_frac']*100:.1f}%`, `Async = {dev_r[b_vq_r]['async_event_rate']*100:.2f}%`, `W-UE = {dev_r[b_vq_r]['async_worst_ue']*100:.2f}%`",
        f"- **(RL, No-VQ+Buf)** `cem_rl_no_vq_buf_train`: `All-Met = {rl['cem_rl_no_vq_buf_train']['all_slas_met_frac_mean']*100:.1f}%`, `Async = {rl['cem_rl_no_vq_buf_train']['async_event_rate_mean']*100:.2f}%`, `W-UE = {rl['cem_rl_no_vq_buf_train']['async_worst_ue_mean']*100:.2f}%`",
        f"- **(RL, HLG-Buf-VQ)** `cem_hlg_buf_vq_rl`: `All-Met = {rl['cem_hlg_buf_vq_rl']['all_slas_met_frac_mean']*100:.1f}%`, `Async = {rl['cem_hlg_buf_vq_rl']['async_event_rate_mean']*100:.2f}%`, `W-UE = {rl['cem_hlg_buf_vq_rl']['async_worst_ue_mean']*100:.2f}%`",
        "",
        "### Two-Level Hierarchical `(Seed × Episode)` Paired Bootstrap (`B = 4000`, 10 Seeds × 48 `DEV` Episodes)",
        "",
        "| Comparison | Mean Diff | 95% Bootstrap CI | Two-Sided Boot p |",
        "|---|---:|---|---:|",
    ]
    for k, st in bt.items():
        is_pct = not k.endswith("_p99")
        sc = 100.0 if is_pct else 1.0
        unit = " pp" if is_pct else " ms"
        lines.append(
            f"| `{k}` | {st['mean_diff']*sc:+.3f}{unit} | [{st['ci95_low']*sc:+.3f}, {st['ci95_high']*sc:+.3f}]{unit} | {st['boot_p_two_sided']:.5f} |"
        )

    lines += [
        "",
        "### OOD Summary for `TRAIN`-Selected Champions (`DEV [1000..1015]`)",
        "",
        "| Policy | `ood_severe_fade` SF (Met) / Async | `ood_sla_tighten` SF (Met) / Async | `ood_sla_relax` SF (Met) / Async | `ood_async_storm_2x` SF (Met) / Async |",
        "|---|---:|---:|---:|---:|",
    ]
    for nm in (b_nv_r, b_vq_r, b_la_r):
        row = f"| `{nm}` |"
        for rg in OOD_REGIMES:
            d = dev_ood[nm][rg]
            row += f" {d['mean_sla_shortfall']:.4f} ({d['all_slas_met_frac']*100:.1f}%) / {d['async_event_rate']*100:.2f}% |"
        lines.append(row)

    lines += [
        "",
        "## 2. Step 2 — Read-Only Mechanistic Diagnostic of `ood_sla_tighten` (`PLC>=99%, Vis>=95%, -1.5 dB`)",
        "",
        "| Policy | All-Met% | PLC All-Met% | Vis All-Met% | Total SF | PLC SF | Vis SF | PLC Rate (W-UE) | Vis Rate (W-UE) | Async% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, d in dg.items():
        lines.append(
            f"| `{arm}` | {d['all_met_frac']*100:.1f}% | {d['plc_all_met_frac']*100:.1f}% | {d['vis_all_met_frac']*100:.1f}% | "
            f"{d['mean_total_sf']:.4f} | {d['mean_plc_sf']:.4f} | {d['mean_vis_sf']:.4f} | "
            f"{d['mean_plc_rate']*100:.2f}% ({d['mean_plc_wue']*100:.2f}%) | "
            f"{d['mean_vis_rate']*100:.2f}% ({d['mean_vis_wue']*100:.2f}%) | {d['mean_async_rate']*100:.2f}% |"
        )

    lines += [
        "",
        "### Per-UE Failure Fraction Under `ood_sla_tighten` (`UE 0..3 = PLC >= 99%`, `UE 4..7 = Vision >= 95%`)",
        "",
        "| Policy | UE0 | UE1 | UE2 | UE3 | UE4 | UE5 | UE6 | UE7 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, d in dg.items():
        ff = d["per_ue_fail_frac"]
        rt = d["per_ue_mean_rate"]
        cells = " | ".join(f"{ff[u]*100:.0f}% ({rt[u]*100:.1f}%)" for u in range(8))
        lines.append(f"| `{arm}` | {cells} |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Steps 1 & 2 Pre-E4 Fair Rule Retuning & Tighten Diagnostic")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()
    run_step1_and_step2(max_workers=args.max_workers)


if __name__ == "__main__":
    main()
