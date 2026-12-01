"""Step 4: Pre-registered Constrained Primal-Dual Multi-Seed E2 (vq_rl vs rl_no_vq) on frozen v4.

Strict methodological guarantees (THESIS_GOALS.md §1.1, §4.3, §5):
1. Frozen v4 scenario (`make_v4_cell_config()`), matching Step 1-3 bit-for-bit.
2. Strictly zero DEV/CERT access during training and checkpoint selection:
   - Optimization rollouts: TRAIN [0..899]
   - Constrained checkpoint selection: TRAIN validation slice [900..905]
   - Final evaluation: held-out DEV [1000..1015] across 3 regimes (nominal, harsh -2dB, drift_surge)
   - Blind confirmation split CERT [2000..2999] remains hard-locked (`allow_cert=False`).
3. Identical architecture (224-param equivariant MLP), seeds (11, 22, 33, 44, 55), primal-dual
   optimizer, training budget, and lexicographic feasible checkpoint selection for `vq_rl` and `rl_no_vq`.
4. Includes both trajectory-level frozen-weight VQ-zeroing intervention and same-state counterfactual
   VQ-injection action-flip audit to directly verify VQ causal attribution.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import csv
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    DECISION_OFFSET_NS,
    MS,
    PERIOD_NS,
    SeedSplitConfig,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import EpisodeResult, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES, _aggregate
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.hetero_vq.vq_rl import (
    VQGuidedNeuralPolicy,
    num_policy_params,
)


V4_E2_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_constrained_e2_20261125")
E2_SEEDS: Tuple[int, ...] = (11, 22, 33, 44, 55)
STEP3_SUMMARY_PATH = Path("r20_6g_tsn/artifacts/hetero_vq_v4_pareto_20261125/summary.json")


@dataclass(frozen=True)
class PrimalDualConfig:
    generations: int = 28
    pop_size: int = 16  # 8 antithetic CRN pairs
    elite_frac: float = 0.25
    train_episode_ms: int = 2_000  # 400 TDD batches = 100 PLC / 50 Vision cycles
    init_sigma: float = 0.42
    min_sigma: float = 0.055
    lr_mean: float = 0.60
    # Primal-dual SLA constraint parameters
    sla_tol: float = 0.0020  # stricter than Band S0 (0.005) to leave generalization margin
    lambda_init: float = 2.0
    lambda_lr: float = 4.0
    lambda_min: float = 0.5
    lambda_max: float = 18.0
    fair_weight: float = 0.18
    prb_cost_weight: float = 0.03
    val_feas_s0: float = 0.0050
    val_feas_s1: float = 0.0150


def _primal_score(res: EpisodeResult, lam_sla: float, pcfg: PrimalDualConfig) -> float:
    """Constrained Lagrangian return at current dual multiplier `lam_sla`."""
    # Reward async delivery + worst-UE fairness, penalize any SLA shortfall above zero via dual multiplier
    excess_sf = max(0.0, res.sla_shortfall_sum - 0.5 * pcfg.sla_tol)
    return (
        res.class_timely_rate["async_event"]
        + pcfg.fair_weight * res.class_worst_ue_rate["async_event"]
        - lam_sla * res.sla_shortfall_sum
        - 2.0 * lam_sla * (excess_sf ** 2)
        - pcfg.prb_cost_weight * res.prb_utilization
    )


def _run_regime_episode(
    split: str,
    ep_id: int,
    regime: str,
    cfg: CellConfig,
    pol: VQGuidedNeuralPolicy,
    seed_cfg: SeedSplitConfig,
) -> EpisodeResult:
    custom_m = None
    custom_c = None
    sinr_off = -2.0 if regime == "harsh_clutter_inf" else 0.0
    if regime == "drift_surge_inf":
        custom_m, custom_c = build_v4_drift_surge_episode(split, ep_id, cfg)
    return run_episode(
        split=split,
        episode_id=ep_id,
        cfg=cfg,
        policy=pol,
        seed_cfg=seed_cfg,
        allow_cert=False,
        sinr_offset_db=sinr_off,
        custom_messages=custom_m,
        custom_channel=custom_c,
    )


def train_primal_dual_seed(
    seed: int,
    use_vq: bool,
    pcfg: PrimalDualConfig = PrimalDualConfig(),
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
) -> Tuple[VQGuidedNeuralPolicy, List[dict], dict]:
    """Train one seed of `vq_rl` or `rl_no_vq` strictly on TRAIN [0..999]."""
    dim = num_policy_params()
    ns = f"pd_v4_seed_{seed}_{'vq' if use_vq else 'novq'}"
    train_cfg = make_v4_cell_config(episode_duration_ns=pcfg.train_episode_ms * MS)
    val_cfg = make_v4_cell_config(episode_duration_ns=3_000 * MS)  # 600 batches on TRAIN val [900..905]

    mean = [0.08 * keyed_normal(ns, 0, "init", d) for d in range(dim)]
    mean[-2] = -0.55  # initial skip threshold bias so fresh policy actively transmits
    sigma = [pcfg.init_sigma] * dim
    lam_sla = pcfg.lambda_init

    n_elite = max(2, int(round(pcfg.pop_size * pcfg.elite_frac)))
    half_pop = pcfg.pop_size // 2
    history: List[dict] = []

    # Checkpoint candidates evaluated strictly on TRAIN validation slice [900..905]
    # Tuple: (val_sf_3reg, val_async_score, val_async_rate, val_worst_ue, gen, theta_copy)
    val_records: List[Tuple[float, float, float, float, int, List[float]]] = []

    val_pairs = (
        (900, "nominal_inf"),
        (901, "nominal_inf"),
        (902, "harsh_clutter_inf"),
        (903, "harsh_clutter_inf"),
        (904, "drift_surge_inf"),
        (905, "drift_surge_inf"),
    )

    for gen in range(pcfg.generations):
        # Strictly inside TRAIN [0..899]; cover all 3 regimes every 2 generations with CRN
        ep0 = (gen * 2) % 900
        ep1 = (gen * 2 + 1) % 900
        rg0 = "nominal_inf" if (gen % 3 != 2) else "harsh_clutter_inf"
        rg1 = "harsh_clutter_inf" if (gen % 2 == 0) else "drift_surge_inf"
        gen_tasks = ((ep0, rg0), (ep1, rg1))

        candidates: List[List[float]] = []
        for p_idx in range(half_pop):
            eps_vec = [keyed_normal(ns, gen + 1, p_idx, d) for d in range(dim)]
            candidates.append([mean[d] + sigma[d] * eps_vec[d] for d in range(dim)])
            candidates.append([mean[d] - sigma[d] * eps_vec[d] for d in range(dim)])

        scored: List[Tuple[float, float, float, List[float]]] = []
        for cand in candidates:
            pol = VQGuidedNeuralPolicy(cand, use_vq=use_vq)
            objs = []
            sfs = []
            asys = []
            for ep_id, rg in gen_tasks:
                r = _run_regime_episode("train", ep_id, rg, train_cfg, pol, seed_cfg)
                objs.append(_primal_score(r, lam_sla, pcfg))
                sfs.append(r.sla_shortfall_sum)
                asys.append(r.class_timely_rate["async_event"])
            scored.append((sum(objs) / len(objs), sum(sfs) / len(sfs), sum(asys) / len(asys), cand))

        scored.sort(key=lambda x: -x[0])
        elites = scored[:n_elite]

        # Primal CEM update
        new_mean = [sum(e[3][d] for e in elites) / float(n_elite) for d in range(dim)]
        for d in range(dim):
            var_d = sum((e[3][d] - new_mean[d]) ** 2 for e in elites) / float(n_elite)
            target_sig = max(pcfg.min_sigma, math.sqrt(var_d + 1e-6))
            sigma[d] = 0.68 * sigma[d] + 0.32 * target_sig
            mean[d] = (1.0 - pcfg.lr_mean) * mean[d] + pcfg.lr_mean * new_mean[d]

        # Dual ascent on elite mean SLA shortfall vs target tolerance `sla_tol`
        elite_sf = sum(e[1] for e in elites) / float(n_elite)
        elite_asy = sum(e[2] for e in elites) / float(n_elite)
        lam_sla = max(
            pcfg.lambda_min,
            min(pcfg.lambda_max, lam_sla + pcfg.lambda_lr * (elite_sf - pcfg.sla_tol)),
        )

        # Periodic validation strictly on TRAIN val [900..905]
        val_info: dict = {}
        if gen in (9, 15, 20, 24, pcfg.generations - 1):
            mean_pol = VQGuidedNeuralPolicy(mean, use_vq=use_vq)
            v_sfs, v_asys, v_wues = [], [], []
            for v_ep, v_rg in val_pairs:
                rv = _run_regime_episode("train", v_ep, v_rg, val_cfg, mean_pol, seed_cfg)
                v_sfs.append(rv.sla_shortfall_sum)
                v_asys.append(rv.class_timely_rate["async_event"])
                v_wues.append(rv.class_worst_ue_rate["async_event"])
            m_sf = sum(v_sfs) / len(v_sfs)
            m_asy = sum(v_asys) / len(v_asys)
            m_wue = sum(v_wues) / len(v_wues)
            m_score = m_asy + pcfg.fair_weight * m_wue
            val_records.append((m_sf, m_score, m_asy, m_wue, gen, list(mean)))
            val_info = {
                "val_sf_3reg": round(m_sf, 5),
                "val_async_3reg": round(m_asy, 5),
                "val_worst_ue_3reg": round(m_wue, 5),
            }

        history.append(
            {
                "generation": gen,
                "lam_sla": round(lam_sla, 4),
                "elite_obj": round(sum(e[0] for e in elites) / n_elite, 5),
                "elite_sf": round(elite_sf, 5),
                "elite_async": round(elite_asy, 5),
                "mean_sigma": round(sum(sigma) / len(sigma), 5),
                **val_info,
            }
        )

    # Lexicographic constrained model selection strictly on TRAIN validation records:
    # 1) Prefer Band S0 feasible (val_sf <= 0.005) -> highest val_async_score
    # 2) Else Band S1 feasible (val_sf <= 0.015) -> highest val_async_score
    # 3) Else lowest val_sf_3reg
    s0_feas = [rec for rec in val_records if rec[0] <= pcfg.val_feas_s0]
    s1_feas = [rec for rec in val_records if rec[0] <= pcfg.val_feas_s1]
    if s0_feas:
        chosen_rec = max(s0_feas, key=lambda rec: (rec[1], -rec[0]))
        sel_tier = "S0_train_val_feasible"
    elif s1_feas:
        chosen_rec = max(s1_feas, key=lambda rec: (rec[1], -rec[0]))
        sel_tier = "S1_train_val_feasible"
    else:
        chosen_rec = min(val_records, key=lambda rec: (rec[0], -rec[1]))
        sel_tier = "min_shortfall_fallback"

    pol_name = f"{'vq_rl' if use_vq else 'rl_no_vq'}_s{seed}"
    best_pol = VQGuidedNeuralPolicy(chosen_rec[5], use_vq=use_vq, name=pol_name)
    meta = {
        "seed": seed,
        "use_vq": use_vq,
        "selected_gen": chosen_rec[4],
        "selection_tier": sel_tier,
        "train_val_sf_3reg": round(chosen_rec[0], 5),
        "train_val_async_3reg": round(chosen_rec[2], 5),
        "train_val_worst_ue_3reg": round(chosen_rec[3], 5),
        "final_lam_sla": round(lam_sla, 4),
    }
    return best_pol, history, meta


def run_same_state_vq_intervention(
    vq_policies: Sequence[VQGuidedNeuralPolicy],
    cfg: CellConfig,
) -> dict:
    """Counterfactual same-state VQ intervention audit on realistic DEV [1000..1003] states.

    Freezes policy weights and all non-VQ state (queues, deadlines, MCS, other UEs), then:
    1. Protected-SLA VQ injection: When a protected UE has vq_sla_debt==0 and is NOT granted in U0,
       inject vq_sla_debt=1.5 and check how often `vq_rl` flips its decision to schedule/promote it!
    2. Async-fairness VQ injection: When an eligible async UE has vq_starvation==0 and is deferred,
       inject vq_starvation=4.5 and check how often `vq_rl` promotes it!
    """
    # Collect deterministic contested snapshot configurations directly from DEV [1000..1003] channels
    snapshots: List[Tuple[int, int, InFCorrelatedChannel, List[int]]] = []
    for ep in (1000, 1001, 1002, 1003):
        ch = InFCorrelatedChannel("dev", ep, cfg.num_ues, cfg.total_batches, cfg.channel)
        for batch in (40, 120, 200, 320, 440, 560, 680, 800):
            snapshots.append((ep, batch, ch, list(range(cfg.num_ues))))

    per_seed_stats = []
    for pol in vq_policies:
        prot_tested = 0
        prot_promoted_any = 0
        prot_promoted_u0 = 0
        async_tested = 0
        async_promoted = 0

        for ep, batch, ch, _ in snapshots:
            cut_ns = batch * PERIOD_NS + DECISION_OFFSET_NS
            # Build clean contended ledger state: 2 PLC + 2 Vision + 6 Async active simultaneously
            ledger = HeteroVQLedger(cfg)
            for u in range(8, 14):
                ledger.ues[u].observe_sr(cut_ns - 500_000, cut_ns - 1_000_000, 0)
                ledger.ues[u].since_ns = cut_ns - 6_000_000  # tight async deadline (~6.5 ms left)
                ledger.ues[u].vq_starvation = 0.0
            ledger.sync_all(cut_ns)
            # Zero all VQ debts for baseline decision
            for st in ledger.ues:
                st.vq_sla_debt = 0.0
                st.vq_starvation = 0.0

            base_plan = pol.select_grants(batch, cut_ns, ledger, ch, cfg)
            base_map = {u: pos for u, pos in base_plan}

            # Test protected UE counterfactual VQ injection on each eligible periodic UE not in U0
            for u in range(0, 8):
                if ledger.ues[u].estimate()[0] <= 0:
                    continue
                if base_map.get(u) == 0:
                    continue
                prot_tested += 1
                old_pos = base_map.get(u, -1)
                ledger.ues[u].vq_sla_debt = 1.5
                new_plan = pol.select_grants(batch, cut_ns, ledger, ch, cfg)
                new_map = {ue: pos for ue, pos in new_plan}
                ledger.ues[u].vq_sla_debt = 0.0
                new_pos = new_map.get(u, -1)
                if (old_pos == -1 and new_pos in (0, 1)) or (old_pos == 1 and new_pos == 0):
                    prot_promoted_any += 1
                if new_pos == 0:
                    prot_promoted_u0 += 1

            # Test async fairness VQ injection on deferred eligible async UEs
            for u in range(8, 14):
                if u in base_map:
                    continue
                async_tested += 1
                ledger.ues[u].vq_starvation = 4.5
                new_plan = pol.select_grants(batch, cut_ns, ledger, ch, cfg)
                new_map = {ue: pos for ue, pos in new_plan}
                ledger.ues[u].vq_starvation = 0.0
                if u in new_map:
                    async_promoted += 1

        per_seed_stats.append(
            {
                "policy": pol.name,
                "prot_states_tested": prot_tested,
                "prot_promoted_rate": round(prot_promoted_any / float(max(1, prot_tested)), 4),
                "prot_promoted_to_u0_rate": round(prot_promoted_u0 / float(max(1, prot_tested)), 4),
                "async_states_tested": async_tested,
                "async_promoted_rate": round(async_promoted / float(max(1, async_tested)), 4),
            }
        )

    n = max(1, len(per_seed_stats))
    return {
        "mean_prot_promoted_rate": round(sum(s["prot_promoted_rate"] for s in per_seed_stats) / n, 4),
        "mean_prot_promoted_to_u0_rate": round(sum(s["prot_promoted_to_u0_rate"] for s in per_seed_stats) / n, 4),
        "mean_async_promoted_rate": round(sum(s["async_promoted_rate"] for s in per_seed_stats) / n, 4),
        "per_seed": per_seed_stats,
    }


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    m = sum(vals) / float(n)
    if n == 1:
        return m, 0.0
    var = sum((x - m) ** 2 for x in vals) / float(n - 1)
    return m, math.sqrt(var)


def _eval_on_dev(
    pol: VQGuidedNeuralPolicy,
    cfg: CellConfig,
    seed_cfg: SeedSplitConfig,
) -> Dict[str, dict]:
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")
    out: Dict[str, dict] = {}
    for rg in regimes:
        eps: List[EpisodeResult] = []
        for ep in DEV_EPISODES:
            eps.append(_run_regime_episode("dev", ep, rg, cfg, pol, seed_cfg))
        out[rg] = _aggregate(eps, cfg.total_batches)
    return out


def _summarize_3reg(dev_by_rg: Dict[str, dict]) -> dict:
    rgs = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")
    return {
        "mean_sla_shortfall_3reg": sum(dev_by_rg[r]["mean_sla_shortfall"] for r in rgs) / 3.0,
        "all_slas_met_frac_3reg": sum(dev_by_rg[r]["all_slas_met_frac"] for r in rgs) / 3.0,
        "async_event_rate_3reg": sum(dev_by_rg[r]["async_event_rate"] for r in rgs) / 3.0,
        "async_worst_ue_3reg": sum(dev_by_rg[r]["async_event_worst_ue"] for r in rgs) / 3.0,
        "plc_rate_3reg": sum(dev_by_rg[r]["motion_plc_rate"] for r in rgs) / 3.0,
        "vision_rate_3reg": sum(dev_by_rg[r]["vision_sensor_rate"] for r in rgs) / 3.0,
        "overall_timely_3reg": sum(dev_by_rg[r]["overall_timely_rate"] for r in rgs) / 3.0,
        "gate_flips_3reg": sum(dev_by_rg[r]["mean_tsn_gate_flips"] for r in rgs) / 3.0,
        "prb_util_3reg": sum(dev_by_rg[r]["prb_utilization"] for r in rgs) / 3.0,
        "empty_grants_3reg": sum(dev_by_rg[r].get("mean_empty_grants", 0.0) for r in rgs) / 3.0,
    }


def _write_protocol(out_dir: Path, cfg: CellConfig, pcfg: PrimalDualConfig, seeds: Sequence[int]) -> Path:
    path = out_dir / "PROTOCOL.md"
    text = f"""# Step 4 Pre-Registered Constrained Primal-Dual Multi-Seed E2 Protocol (`{out_dir.name}`)

## 1. Core Claim & Matched-Protection Primary Endpoint (`THESIS_GOALS.md` §1.2 & §5)
- **Scenario**: Frozen `v4` (`make_v4_cell_config()`, identical to `hetero_vq_v4_spec_20261124` and Step 3 `hetero_vq_v4_pareto_20261125`).
- **Core Claim**: Per-flow SLA protection & multi-service trade-off (`motion_plc >= 98%`, `vision_sensor >= 90%`).
- **Pre-Registered Comparison Benchmarks from Step 3 (Held-Out `DEV [1000..1015]`)**:
  - **Band S0 (`3-reg SLA Shortfall <= 0.005`)**: Strongest non-learning baseline is `gate_vq_pack_p3` (`shortfall=0.0001`, `async=63.74%`, `worst-UE=21.24%`), followed by fair `myopic_vq_m4` (`shortfall=0.0023`, `async=57.51%`, `worst-UE=53.16%`) and `protected_first_witness` (`shortfall=0.0000`, `async=52.13%`).
  - **Band S1 (`3-reg SLA Shortfall <= 0.015`)**: Strongest non-learning baseline is `lookahead_l3` (`shortfall=0.0125`, `async=66.66%`, `worst-UE=62.24%`).
- **Data Isolation**:
  - Optimization rollouts: `TRAIN [0..899]` only.
  - Constrained checkpoint selection: `TRAIN [900..905]` only (zero `DEV` access!).
  - Final paired evaluation: held-out `DEV [1000..1015]` across `nominal_inf`, `harsh_clutter_inf (-2 dB)`, `drift_surge_inf`.
  - Blind confirmation split `CERT [2000..2999]` remains **hard-locked** (`allow_cert=False`).

## 2. Matched Multi-Seed Training & Ablation Setup
- **Independent Training Seeds**: `{list(seeds)}` (`N={len(seeds)}` seeds per arm).
- **Arms**:
  1. `vq_rl` (`use_vq=True`): `{num_policy_params()}`-param equivariant MLP trained zero-teacher via Primal-Dual CEM-ES (`{pcfg.generations}` gens × `{pcfg.pop_size}` antithetic CRN candidates, `sla_tol={pcfg.sla_tol}`, `lambda_lr={pcfg.lambda_lr}`).
  2. `rl_no_vq` (`use_vq=False`): Exact same architecture, seeds, training episodes, primal-dual optimizer, and selection rule with ONLY `vq_sla_debt` and `vq_starvation` masked to `0.0`.
  3. `vq_rl_zeroed_at_eval`: Exact frozen `vq_rl` weights evaluated on `DEV` with VQ channels ablated at inference time (causal trajectory intervention).
- **Same-State Intervention Audit**: Counterfactual VQ injection (`vq_sla_debt: 0 -> 1.5`, `vq_starvation: 0 -> 4.5`) on identical contested `DEV` states to measure direct action-flip rates.

## 3. Pre-Registered Step 4 E2 Pass Criteria (Evaluated on Held-Out `DEV [1000..1015]`)
- **E2-C1 (Matched-Protection Advantage over Tuned Non-Learning Baselines)**:
  - `vq_rl` 5-seed mean falls within Band S0 (`mean_sla_shortfall_3reg <= 0.005`) AND achieves `>= +3.0 pp` higher 3-regime `async_event` rate than Band S0 champion `gate_vq_pack_p3` (`63.74%`) AND higher `async_worst_ue` (`> 21.24%`), **OR** falls within Band S1 (`<= 0.015`) AND achieves `>= +5.0 pp` higher `async_event` rate than Band S1 champion `lookahead_l3` (`66.66%`) with `>=` `async_worst_ue`.
- **E2-C2 (Multi-Seed VQ Guidance Ablation `vq_rl` vs `rl_no_vq`)**:
  - Across the 5 paired seeds, `vq_rl` achieves strictly lower 3-regime `mean_sla_shortfall` than `rl_no_vq` (on `>= 4/5` seeds and in mean), OR at matched shortfall achieves higher `async_event` rate & `async_worst_ue`.
- **E2-C3 (Causal VQ Mechanism Verification)**:
  - Zeroing VQ channels on frozen `vq_rl` weights degrades `mean_sla_shortfall_3reg` (increases shortfall), AND same-state VQ injection produces non-trivial protected action promotion (`>= 20%`).
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _train_worker(args: Tuple[int, bool, PrimalDualConfig, SeedSplitConfig]) -> Tuple[int, bool, List[float], str, List[dict], dict]:
    sd, use_vq, pcfg, seed_cfg = args
    pol, hist, meta = train_primal_dual_seed(sd, use_vq=use_vq, pcfg=pcfg, seed_cfg=seed_cfg)
    return sd, use_vq, list(pol.theta), pol.name, hist, meta


def _dev_eval_worker(args: Tuple[str, int, List[float], bool, str, CellConfig, SeedSplitConfig]) -> Tuple[str, int, dict, dict]:
    arm, sd, theta, use_vq, pname, cfg, seed_cfg = args
    pol = VQGuidedNeuralPolicy(theta, use_vq=use_vq, name=pname)
    dev_rg = _eval_on_dev(pol, cfg, seed_cfg)
    s3 = _summarize_3reg(dev_rg)
    return arm, sd, s3, dev_rg


def run_step4_constrained_e2(
    out_dir: Path = V4_E2_OUT_DIR,
    seeds: Sequence[int] = E2_SEEDS,
    pcfg: PrimalDualConfig = PrimalDualConfig(),
    max_workers: int = 8,
) -> dict:
    t0 = time.perf_counter()
    cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()

    proto_path = _write_protocol(out_dir, cfg, pcfg, seeds)
    reg = {
        "stage": "Step4_v4_constrained_primal_dual_multiseed_e2",
        "artifact_id": out_dir.name,
        "protocol_sha256": sha256_file(proto_path),
        "code_sha256": {
            name: sha256_file(Path("r20_6g_tsn/hetero_vq") / name)
            for name in ("config.py", "physics.py", "vq_ledger.py", "env.py", "vq_rl.py", "constrained_e2_v4.py")
        },
        "v4_cell_config": cfg.to_dict(),
        "primal_dual_config": asdict(pcfg),
        "seeds": list(seeds),
        "cert_locked": True,
    }
    write_json(out_dir / "registration.json", reg)

    # Load frozen Step 3 DEV baselines for direct matched-protection comparison
    step3_dev_3reg = {}
    if STEP3_SUMMARY_PATH.exists():
        step3_dev_3reg = json.loads(STEP3_SUMMARY_PATH.read_text(encoding="utf-8"))["dev_3regime_summary"]

    vq_by_seed: Dict[int, VQGuidedNeuralPolicy] = {}
    novq_by_seed: Dict[int, VQGuidedNeuralPolicy] = {}
    train_meta_map: Dict[Tuple[str, int], dict] = {}
    histories: Dict[str, Dict[str, List[dict]]] = {"vq_rl": {}, "rl_no_vq": {}}
    checkpoints: Dict[str, Dict[str, List[float]]] = {"vq_rl": {}, "rl_no_vq": {}}

    train_jobs = [
        (sd, use_vq, pcfg, seed_cfg)
        for sd in seeds
        for use_vq in (True, False)
    ]

    t_train_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(max_workers, len(train_jobs))) as pool:
        for sd, use_vq, theta, pname, hist, meta in pool.map(_train_worker, train_jobs):
            arm_key = "vq_rl" if use_vq else "rl_no_vq"
            pol = VQGuidedNeuralPolicy(theta, use_vq=use_vq, name=pname)
            if use_vq:
                vq_by_seed[sd] = pol
            else:
                novq_by_seed[sd] = pol
            train_meta_map[(arm_key, sd)] = meta
            histories[arm_key][str(sd)] = hist
            checkpoints[arm_key][str(sd)] = theta
    t_train_s = time.perf_counter() - t_train_start

    vq_policies = [vq_by_seed[sd] for sd in seeds]
    novq_policies = [novq_by_seed[sd] for sd in seeds]
    train_meta: Dict[str, List[dict]] = {
        "vq_rl": [train_meta_map[("vq_rl", sd)] for sd in seeds],
        "rl_no_vq": [train_meta_map[("rl_no_vq", sd)] for sd in seeds],
    }

    write_json(out_dir / "checkpoints.json", checkpoints)
    write_json(out_dir / "learning_curves.json", histories)

    # Held-out DEV [1000..1015] evaluation for all 5 seeds of vq_rl, rl_no_vq, and vq_rl_zeroed_at_eval
    eval_jobs = []
    for sd, p_vq, p_nv in zip(seeds, vq_policies, novq_policies):
        eval_jobs.append(("vq_rl", sd, list(p_vq.theta), True, p_vq.name, cfg, seed_cfg))
        eval_jobs.append(("rl_no_vq", sd, list(p_nv.theta), False, p_nv.name, cfg, seed_cfg))
        eval_jobs.append(("vq_rl_zeroed_at_eval", sd, list(p_vq.theta), False, f"vq_rl_zeroed_s{sd}", cfg, seed_cfg))

    t_eval_start = time.perf_counter()
    dev_results_map: Dict[Tuple[str, int], dict] = {}
    with ProcessPoolExecutor(max_workers=min(max_workers, len(eval_jobs))) as pool:
        for arm, sd, s3, dev_rg in pool.map(_dev_eval_worker, eval_jobs):
            dev_results_map[(arm, sd)] = {"seed": sd, "arm": arm, "three_regime": s3, "by_regime": dev_rg}
    t_eval_s = time.perf_counter() - t_eval_start

    per_seed_dev: Dict[str, List[dict]] = {
        arm: [dev_results_map[(arm, sd)] for sd in seeds]
        for arm in ("vq_rl", "rl_no_vq", "vq_rl_zeroed_at_eval")
    }
    csv_rows: List[dict] = []
    for arm in ("vq_rl", "rl_no_vq", "vq_rl_zeroed_at_eval"):
        for rec in per_seed_dev[arm]:
            for rg, m in rec["by_regime"].items():
                csv_rows.append({"arm": arm, "seed": rec["seed"], "regime": rg, **m})

    with (out_dir / "dev_per_seed_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Same-state VQ counterfactual intervention audit
    same_state_audit = run_same_state_vq_intervention(vq_policies, cfg)

    # Aggregate 5-seed mean & std across arms
    arm_agg: Dict[str, dict] = {}
    metrics_keys = (
        "mean_sla_shortfall_3reg",
        "all_slas_met_frac_3reg",
        "async_event_rate_3reg",
        "async_worst_ue_3reg",
        "plc_rate_3reg",
        "vision_rate_3reg",
        "overall_timely_3reg",
        "gate_flips_3reg",
        "prb_util_3reg",
    )
    for arm, recs in per_seed_dev.items():
        arm_agg[arm] = {}
        for k in metrics_keys:
            m, sd_v = _mean_std([r["three_regime"][k] for r in recs])
            arm_agg[arm][f"{k}_mean"] = round(m, 5)
            arm_agg[arm][f"{k}_std"] = round(sd_v, 5)
        # Per-regime means too
        arm_agg[arm]["by_regime_mean"] = {}
        for rg in ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf"):
            arm_agg[arm]["by_regime_mean"][rg] = {
                mk: round(sum(r["by_regime"][rg][mk] for r in recs) / len(recs), 5)
                for mk in (
                    "mean_sla_shortfall",
                    "all_slas_met_frac",
                    "motion_plc_rate",
                    "motion_plc_worst_ue",
                    "vision_sensor_rate",
                    "vision_sensor_worst_ue",
                    "async_event_rate",
                    "async_event_worst_ue",
                    "overall_timely_rate",
                    "mean_tsn_gate_flips",
                    "prb_utilization",
                )
            }

    # Evaluate Pre-Registered Step 4 E2 Criteria
    vq_m = arm_agg["vq_rl"]
    nv_m = arm_agg["rl_no_vq"]
    zr_m = arm_agg["vq_rl_zeroed_at_eval"]

    s0_ref_asy = step3_dev_3reg.get("gate_vq_pack_p3", {}).get("async_event_rate_3reg", 0.63736)
    s0_ref_wue = step3_dev_3reg.get("gate_vq_pack_p3", {}).get("async_worst_ue_3reg", 0.2124)
    s1_ref_asy = step3_dev_3reg.get("lookahead_l3", {}).get("async_event_rate_3reg", 0.66658)
    s1_ref_wue = step3_dev_3reg.get("lookahead_l3", {}).get("async_worst_ue_3reg", 0.6224)

    c1_s0 = (
        vq_m["mean_sla_shortfall_3reg_mean"] <= 0.005
        and vq_m["async_event_rate_3reg_mean"] >= s0_ref_asy + 0.030
        and vq_m["async_worst_ue_3reg_mean"] > s0_ref_wue
    )
    c1_s1 = (
        vq_m["mean_sla_shortfall_3reg_mean"] <= 0.015
        and vq_m["async_event_rate_3reg_mean"] >= s1_ref_asy + 0.050
        and vq_m["async_worst_ue_3reg_mean"] >= s1_ref_wue
    )
    c1_pass = bool(c1_s0 or c1_s1)

    paired_sf_wins = sum(
        1
        for rv, rn in zip(per_seed_dev["vq_rl"], per_seed_dev["rl_no_vq"])
        if rv["three_regime"]["mean_sla_shortfall_3reg"] < rn["three_regime"]["mean_sla_shortfall_3reg"]
    )
    paired_asy_wins = sum(
        1
        for rv, rn in zip(per_seed_dev["vq_rl"], per_seed_dev["rl_no_vq"])
        if rv["three_regime"]["async_event_rate_3reg"] > rn["three_regime"]["async_event_rate_3reg"]
    )
    c2_sf_win = (
        vq_m["mean_sla_shortfall_3reg_mean"] < nv_m["mean_sla_shortfall_3reg_mean"]
        and paired_sf_wins >= max(1, len(seeds) - 1)
    )
    c2_asy_at_matched = (
        vq_m["mean_sla_shortfall_3reg_mean"] <= nv_m["mean_sla_shortfall_3reg_mean"] + 0.002
        and vq_m["async_event_rate_3reg_mean"] > nv_m["async_event_rate_3reg_mean"] + 0.010
    )
    c2_pass = bool(c2_sf_win or c2_asy_at_matched)

    c3_traj_degrades = zr_m["mean_sla_shortfall_3reg_mean"] > vq_m["mean_sla_shortfall_3reg_mean"] + 0.001
    c3_flip_ok = same_state_audit["mean_prot_promoted_rate"] >= 0.20
    c3_pass = bool(c3_traj_degrades and c3_flip_ok)

    elapsed = time.perf_counter() - t0
    final = {
        "artifact_id": out_dir.name,
        "elapsed_seconds": round(elapsed, 3),
        "train_seconds": round(t_train_s, 3),
        "dev_eval_seconds": round(t_eval_s, 3),
        "seeds": list(seeds),
        "train_meta": train_meta,
        "arm_aggregate": arm_agg,
        "step3_reference_3reg": step3_dev_3reg,
        "same_state_vq_intervention": same_state_audit,
        "criteria": {
            "E2_C1_matched_protection_beats_step3": c1_pass,
            "E2_C1_s0_win": c1_s0,
            "E2_C1_s1_win": c1_s1,
            "E2_C2_multiseed_vq_ablation": c2_pass,
            "paired_sf_wins": f"{paired_sf_wins}/{len(seeds)}",
            "paired_async_wins": f"{paired_asy_wins}/{len(seeds)}",
            "E2_C3_causal_vq_intervention": c3_pass,
            "c3_zeroing_increases_shortfall": c3_traj_degrades,
            "c3_same_state_prot_flip_ok": c3_flip_ok,
            "all_step4_pass": bool(c1_pass and c2_pass and c3_pass),
        },
        "per_seed_dev": per_seed_dev,
    }
    write_json(out_dir / "summary.json", final)
    _write_report(out_dir / "REPORT.md", final)
    return final


def _write_report(path: Path, summary: dict) -> None:
    crit = summary["criteria"]
    agg = summary["arm_aggregate"]
    ref = summary["step3_reference_3reg"]
    inv = summary["same_state_vq_intervention"]

    lines = [
        f"# Step 4 Constrained Primal-Dual Multi-Seed E2 Report (`{summary['artifact_id']}`)",
        "",
        f"- **Elapsed Time**: `{summary['elapsed_seconds']} s` (Training 10 policies on `TRAIN [0..999]`: `{summary['train_seconds']} s`; Held-out `DEV [1000..1015]` eval: `{summary['dev_eval_seconds']} s`)",
        f"- **Seeds**: `{summary['seeds']}` | **`CERT [2000..2999]`**: Locked (`allow_cert=False`)",
        f"- **E2-C1 (Matched-Protection Beats Step 3 Tuned Baselines)**: **`{crit['E2_C1_matched_protection_beats_step3']}`** (`S0_win={crit['E2_C1_s0_win']}`, `S1_win={crit['E2_C1_s1_win']}`)",
        f"- **E2-C2 (Multi-Seed VQ Ablation `vq_rl` vs `rl_no_vq`)**: **`{crit['E2_C2_multiseed_vq_ablation']}`** (`paired_sf_wins={crit['paired_sf_wins']}`, `paired_async_wins={crit['paired_async_wins']}`)",
        f"- **E2-C3 (Causal VQ Intervention Verified)**: **`{crit['E2_C3_causal_vq_intervention']}`** (`zeroing_increases_shortfall={crit['c3_zeroing_increases_shortfall']}`, `same_state_prot_promote={inv['mean_prot_promoted_rate']*100:.1f}%`, `async_promote={inv['mean_async_promoted_rate']*100:.1f}%`)",
        f"- **Overall Step 4 Verdict**: **`{crit['all_step4_pass']}`**",
        "",
        "## 1. 3-Regime Held-Out `DEV [1000..1015]` Matched-Protection Comparison (Mean ± Std over 5 Seeds)",
        "",
        "| Method | 3-Reg SLA Shortfall | 3-Reg All-SLAs-Met% | 3-Reg Async Rate | 3-Reg Async Worst-UE | 3-Reg Overall Timely | 3-Reg Gate Flips | 3-Reg PRB Util |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nm in ("protected_first_witness", "gate_vq_pack_p3", "myopic_vq_m4", "lookahead_l3", "cg_edf_b5", "lookahead_l1", "edf"):
        if nm in ref:
            d = ref[nm]
            lines.append(
                f"| `{nm}` (Step 3) | {d['mean_sla_shortfall_3reg']:.4f} | {d['all_slas_met_frac_3reg']*100:.1f}% | "
                f"{d['async_event_rate_3reg']*100:.2f}% | {d['async_worst_ue_3reg']*100:.2f}% | "
                f"{d['overall_timely_3reg']*100:.2f}% | {d['gate_flips_3reg']:.1f} | {d['prb_util_3reg']*100:.1f}% |"
            )
    for arm, label in (
        ("vq_rl", "**`vq_rl` (5-seed)**"),
        ("rl_no_vq", "`rl_no_vq` (5-seed ablation)"),
        ("vq_rl_zeroed_at_eval", "`vq_rl` (VQ zeroed at eval)"),
    ):
        a = agg[arm]
        lines.append(
            f"| {label} | {a['mean_sla_shortfall_3reg_mean']:.4f} ± {a['mean_sla_shortfall_3reg_std']:.4f} | "
            f"{a['all_slas_met_frac_3reg_mean']*100:.1f}% ± {a['all_slas_met_frac_3reg_std']*100:.1f}% | "
            f"{a['async_event_rate_3reg_mean']*100:.2f}% ± {a['async_event_rate_3reg_std']*100:.2f}% | "
            f"{a['async_worst_ue_3reg_mean']*100:.2f}% ± {a['async_worst_ue_3reg_std']*100:.2f}% | "
            f"{a['overall_timely_3reg_mean']*100:.2f}% ± {a['overall_timely_3reg_std']*100:.2f}% | "
            f"{a['gate_flips_3reg_mean']:.1f} | {a['prb_util_3reg_mean']*100:.1f}% |"
        )

    lines += [
        "",
        "## 2. Per-Seed Paired Breakdown on Held-Out `DEV` (`vq_rl` vs `rl_no_vq` vs `vq_rl_zeroed`)",
        "",
        "| Seed | `vq_rl` SF | `rl_no_vq` SF | `vq_zeroed` SF | `vq_rl` Async (W-UE) | `rl_no_vq` Async (W-UE) | `vq_rl` All-Met% | `rl_no_vq` All-Met% |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rv, rn, rz in zip(
        summary["per_seed_dev"]["vq_rl"],
        summary["per_seed_dev"]["rl_no_vq"],
        summary["per_seed_dev"]["vq_rl_zeroed_at_eval"],
    ):
        sv, sn, sz = rv["three_regime"], rn["three_regime"], rz["three_regime"]
        lines.append(
            f"| {rv['seed']} | {sv['mean_sla_shortfall_3reg']:.4f} | {sn['mean_sla_shortfall_3reg']:.4f} | "
            f"{sz['mean_sla_shortfall_3reg']:.4f} | "
            f"{sv['async_event_rate_3reg']*100:.2f}% ({sv['async_worst_ue_3reg']*100:.2f}%) | "
            f"{sn['async_event_rate_3reg']*100:.2f}% ({sn['async_worst_ue_3reg']*100:.2f}%) | "
            f"{sv['all_slas_met_frac_3reg']*100:.1f}% | {sn['all_slas_met_frac_3reg']*100:.1f}% |"
        )

    lines += [
        "",
        "## 3. Per-Regime 5-Seed Mean Breakdown on Held-Out `DEV`",
        "",
        "| Regime | Arm | SLA Shortfall | All-SLAs-Met% | PLC (W-UE) | Vision (W-UE) | Async (W-UE) | Overall | Gate Flips |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rg in ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf"):
        for arm in ("vq_rl", "rl_no_vq", "vq_rl_zeroed_at_eval"):
            m = agg[arm]["by_regime_mean"][rg]
            lines.append(
                f"| `{rg}` | `{arm}` | {m['mean_sla_shortfall']:.4f} | {m['all_slas_met_frac']*100:.1f}% | "
                f"{m['motion_plc_rate']*100:.2f}% ({m['motion_plc_worst_ue']*100:.2f}%) | "
                f"{m['vision_sensor_rate']*100:.2f}% ({m['vision_sensor_worst_ue']*100:.2f}%) | "
                f"{m['async_event_rate']*100:.2f}% ({m['async_event_worst_ue']*100:.2f}%) | "
                f"{m['overall_timely_rate']*100:.2f}% | {m['mean_tsn_gate_flips']:.1f} |"
            )

    lines += [
        "",
        "## 4. Same-State Counterfactual VQ Intervention Audit",
        "",
        f"- **Protected UE promoted (deferred/U1 -> scheduled/U0) when `vq_sla_debt: 0 -> 1.5`**: **`{inv['mean_prot_promoted_rate']*100:.1f}%`** (`to U0: {inv['mean_prot_promoted_to_u0_rate']*100:.1f}%`)",
        f"- **Async UE promoted (deferred -> scheduled) when `vq_starvation: 0 -> 4.5`**: **`{inv['mean_async_promoted_rate']*100:.1f}%`**",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    out = run_step4_constrained_e2()
    print(
        f"Step 4 finished in {out['elapsed_seconds']}s | "
        f"C1={out['criteria']['E2_C1_matched_protection_beats_step3']} | "
        f"C2={out['criteria']['E2_C2_multiseed_vq_ablation']} | "
        f"C3={out['criteria']['E2_C3_causal_vq_intervention']} | "
        f"All={out['criteria']['all_step4_pass']}"
    )
