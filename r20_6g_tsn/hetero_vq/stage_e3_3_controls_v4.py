"""Stage E3.3 Buffer-Matched Attribution Controls & Permanent Post-Hoc Causal Audit (Zero CERT Access).

Implements the two pre-registered attribution controls requested before any Stage E4 decision:
  - Step 1 (E3.3-B1): Buffer-matched non-learning VQ baselines (`gate_vq_g0/g1/g2/g3/g4`,
    `gate_vq_pack_p1/p3`, `lookahead_l1/l3`) equipped with the EXACT same kappa=1.28 finite-horizon
    safety-buffered virtual queue Q_buf(t) (and optional hierarchical starvation gating) as E3.3,
    evaluated on held-out DEV [1000..1015] across 3 in-distribution + 4 OOD regimes.
  - Step 1b (Permanent Post-Hoc Causal Audit): Reproducible 10-seed same-state counterfactual VQ
    intervention on frozen E3.3 checkpoints with properly zeroed settled-period counters, archived to
    `hetero_vq_v4_stage_e3_3_20261125/POSTHOC_CAUSAL_AUDIT.{md,json}` without modifying frozen E3.3 reports.
  - Step 2 (E3.3-B2): 10-seed `cem_rl_no_vq_buf_train` trained & selected strictly on TRAIN [0..911]
    using the exact same kappa=1.28 buffered SLA targets (PLC >= 99.13%, Vision >= 93.43%) in the
    primal-dual training constraint & TRAIN validation selection (zero online VQ state), evaluated on
    held-out DEV [1000..1015] against exact frozen v4 SLA targets (98% / 90%).

CERT [2000..2999] remains HARD-LOCKED (`allow_cert=False`) throughout.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.baselines import TwoStepCausalLookaheadPolicy
from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    DECISION_OFFSET_NS,
    MS,
    PERIOD_NS,
    SeedSplitConfig,
    TrafficClassSpec,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.constrained_e2_v4 import _run_regime_episode
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import (
    HierarchicalLyapunovVQPolicy,
    episode_allowed_miss_budget,
    finite_horizon_buffered_miss_budget,
    num_hlg_policy_params,
    remaining_miss_budget_barrier,
)
from r20_6g_tsn.hetero_vq.pareto_v4 import TunableVQDPPPolicy
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES, _aggregate
from r20_6g_tsn.hetero_vq.stage_e3_1_v4 import (
    StrictPrimalDualConfig,
    _avg_multidim_3reg,
    _strict_primal_score,
)
from r20_6g_tsn.hetero_vq.stage_e3_3_v4 import E3_3_OUT_DIR, SAFETY_KAPPA
from r20_6g_tsn.hetero_vq.stage_e3_v4 import (
    E3_SEEDS_10,
    IN_DIST_REGIMES,
    OOD_REGIMES,
    _mean_std,
    exact_paired_stats,
    make_ood_config_and_sinr,
)
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


CONTROLS_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_e3_3_controls_20261125")


class BufferedVQRuleWrapper:
    """Strictly causal wrapper equipping any non-learning VQ rule with E3.3's kappa=1.28 Q_buf(t)
    and optional E3.4 remaining-miss-budget Control Barrier (`cbf_gain > 0`).
    """

    def __init__(
        self,
        inner_policy: object,
        name: str,
        safety_kappa: float = SAFETY_KAPPA,
        gate_starvation: bool = False,
        starv_scale: float = 2.0,
        prot_gate_k: float = 3.0,
        ref_horizon_ns: int = 5_000 * MS,
        cbf_gain: float = 0.0,
        cbf_guard_r: int = 3,
        cbf_use_ref_horizon: bool = False,
    ):
        self.inner = inner_policy
        self.name = name
        self.safety_kappa = float(safety_kappa)
        self.gate_starvation = bool(gate_starvation)
        self.starv_scale = float(starv_scale)
        self.prot_gate_k = float(prot_gate_k)
        self.ref_horizon_ns = int(ref_horizon_ns)
        self.cbf_gain = float(cbf_gain)
        self.cbf_guard_r = int(cbf_guard_r)
        self.cbf_use_ref_horizon = bool(cbf_use_ref_horizon)
        self._buf_q: List[float] = []
        self._last_comp: List[int] = []
        self._last_miss: List[int] = []
        self._eps_buf: List[float] = []
        self._allowed_budget: List[int] = []

    def reset(self, cfg: CellConfig) -> None:
        self.inner.reset(cfg)  # type: ignore[attr-defined]
        n = cfg.num_ues
        self._buf_q = [0.0] * n
        self._last_comp = [0] * n
        self._last_miss = [0] * n
        self._eps_buf = [0.0] * n
        self._allowed_budget = [0] * n
        for u in range(n):
            spec = cfg.class_of_ue(u)
            if spec.is_periodic and spec.is_protected_sla:
                self._eps_buf[u] = finite_horizon_buffered_miss_budget(
                    spec.sla_target_timely,
                    spec.period_ns,
                    self.safety_kappa,
                    self.ref_horizon_ns,
                )
                eff_h = max(cfg.episode_duration_ns, self.ref_horizon_ns) if self.cbf_use_ref_horizon else cfg.episode_duration_ns
                self._allowed_budget[u] = episode_allowed_miss_budget(
                    spec.sla_target_timely,
                    spec.period_ns,
                    eff_h,
                )

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        n = cfg.num_ues
        if len(self._buf_q) != n:
            self.reset(cfg)

        orig_sla = [ledger.ues[u].vq_sla_debt for u in range(n)]
        orig_starv = [ledger.ues[u].vq_starvation for u in range(n)]

        max_prot_debt = 0.0
        for u in range(n):
            st = ledger.ues[u]
            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                continue
            comp = st.public_completed_periods
            miss = st.public_missed_periods
            if comp < self._last_comp[u]:
                self._buf_q[u] = 0.0
                self._last_comp[u] = 0
                self._last_miss[u] = 0
            d_comp = comp - self._last_comp[u]
            d_miss = miss - self._last_miss[u]
            if d_comp > 0:
                eps_u = self._eps_buf[u]
                q_u = self._buf_q[u]
                for i in range(d_comp):
                    m_i = 1.0 if i < d_miss else 0.0
                    q_u = max(0.0, q_u + m_i - eps_u)
                self._buf_q[u] = q_u
                self._last_comp[u] = comp
                self._last_miss[u] = miss
            q_eff = max(self._buf_q[u], orig_sla[u])
            if self.cbf_gain > 0.0:
                q_eff += remaining_miss_budget_barrier(
                    self._allowed_budget[u],
                    st.public_missed_periods,
                    self.cbf_gain,
                    self.cbf_guard_r,
                )
            st.vq_sla_debt = q_eff
            if q_eff > max_prot_debt:
                max_prot_debt = q_eff

        if self.gate_starvation:
            gate = 1.0 / (1.0 + self.prot_gate_k * max_prot_debt)
            for u in range(n):
                st = ledger.ues[u]
                if not st.spec.is_periodic:
                    st.vq_starvation = self.starv_scale * math.tanh(max(0.0, orig_starv[u]) / self.starv_scale) * gate

        try:
            return self.inner.select_grants(batch, cut_ns, ledger, channel, cfg)  # type: ignore[attr-defined]
        finally:
            for u in range(n):
                ledger.ues[u].vq_sla_debt = orig_sla[u]
                ledger.ues[u].vq_starvation = orig_starv[u]


def build_buffered_rule_controls() -> List[BufferedVQRuleWrapper]:
    """Full Pareto sweep of non-learning VQ rules equipped with E3.3's exact kappa=1.28 Q_buf(t)."""
    base_rules: List[Tuple[str, object]] = [
        # Aggressive async-heavy + strong Lyapunov drift (tests upper envelope of buffered VQ-DPP!)
        ("gate_vq_g0", TunableVQDPPPolicy(True, 4.0, 1.0, 0.6, 24.0, 20.0, 0.80, 0.014, 0.0, 0.0, "gate_vq_g0")),
        ("gate_vq_g1", TunableVQDPPPolicy(True, 2.6, 1.6, 1.0, 12.0, 10.0, 0.80, 0.014, 0.0, 0.0, "gate_vq_g1")),
        ("gate_vq_g2", TunableVQDPPPolicy(True, 1.8, 2.2, 1.5, 15.0, 12.0, 0.80, 0.014, 0.0, 0.0, "gate_vq_g2")),
        ("gate_vq_g3", TunableVQDPPPolicy(True, 1.3, 3.2, 2.2, 20.0, 16.0, 0.80, 0.014, 0.0, 0.0, "gate_vq_g3")),
        ("gate_vq_g4", TunableVQDPPPolicy(True, 0.9, 4.5, 3.2, 24.0, 20.0, 0.80, 0.014, 0.0, 0.0, "gate_vq_g4")),
        ("gate_vq_pack_p1", TunableVQDPPPolicy(True, 2.4, 2.4, 1.6, 18.0, 15.0, 0.85, 0.010, 0.45, 0.0, "gate_vq_pack_p1")),
        ("gate_vq_pack_p3", TunableVQDPPPolicy(True, 2.4, 3.2, 2.2, 22.0, 18.0, 0.85, 0.010, 0.45, 3.2, "gate_vq_pack_p3")),
        ("lookahead_l1", TwoStepCausalLookaheadPolicy(1.8, 12.0, 10.0, 0.80, 0.014, 0.98, "lookahead_l1")),
        ("lookahead_l3", TwoStepCausalLookaheadPolicy(0.8, 24.0, 18.0, 0.80, 0.014, 0.98, "lookahead_l3")),
    ]
    out: List[BufferedVQRuleWrapper] = []
    for base_name, pol in base_rules:
        out.append(BufferedVQRuleWrapper(pol, f"{base_name}_buf", safety_kappa=SAFETY_KAPPA, gate_starvation=False))
    # Also include hierarchical starvation-gated + buffered variants of the key trade-off points
    for base_name, pol in base_rules:
        if base_name in ("gate_vq_g0", "gate_vq_g1", "gate_vq_g2", "gate_vq_g3", "gate_vq_g4", "gate_vq_pack_p3"):
            out.append(
                BufferedVQRuleWrapper(pol, f"{base_name}_buf_hgate", safety_kappa=SAFETY_KAPPA, gate_starvation=True)
            )
    return out


def make_buffered_target_v4_config(episode_duration_ns: int, safety_kappa: float = SAFETY_KAPPA) -> CellConfig:
    """Create a v4 CellConfig whose protected SLA targets equal E3.3's exact kappa=1.28 buffered targets.

    Used strictly on TRAIN [0..911] for the `cem_rl_no_vq_buf_train` control arm so it receives the
    identical finite-horizon buffered protection targets (PLC 99.13%, Vision 93.43%) during training
    and TRAIN-val checkpoint selection, while using zero online VQ state.
    """
    base = make_v4_cell_config(episode_duration_ns=episode_duration_ns)
    buf_classes = tuple(
        TrafficClassSpec(
            name=c.name,
            ue_ids=c.ue_ids,
            is_periodic=c.is_periodic,
            period_ns=c.period_ns,
            payload_choices_B=c.payload_choices_B,
            deadline_choices_ns=c.deadline_choices_ns,
            sla_target_timely=(
                round(1.0 - finite_horizon_buffered_miss_budget(c.sla_target_timely, c.period_ns, safety_kappa), 6)
                if (c.is_periodic and c.is_protected_sla)
                else c.sla_target_timely
            ),
            is_protected_sla=c.is_protected_sla,
            arrival=c.arrival,
            min_gap_ns=c.min_gap_ns,
            max_gap_ns=c.max_gap_ns,
        )
        for c in base.classes
    )
    return CellConfig(
        episode_duration_ns=base.episode_duration_ns,
        drain_duration_ns=base.drain_duration_ns,
        classes=buf_classes,
        channel=base.channel,
        tsn=base.tsn,
        drop_expired_at_ue=base.drop_expired_at_ue,
    )


def train_novq_buffered_target_seed(
    seed: int,
    pcfg: StrictPrimalDualConfig,
    seed_cfg: SeedSplitConfig,
    safety_kappa: float = SAFETY_KAPPA,
) -> Tuple[HierarchicalLyapunovVQPolicy, List[dict], dict]:
    """Train one `cem_rl_no_vq_buf_train` seed strictly on TRAIN [0..911] with kappa=1.28 SLA targets."""
    dim = num_hlg_policy_params()
    # Match E3.3's exact CRN init/exploration namespace for `no_vq` so ONLY the training SLA target changes!
    ns = f"e3_3_hlgbuf_s{seed}_no_vq"
    train_cfg = make_buffered_target_v4_config(pcfg.train_episode_ms * MS, safety_kappa=safety_kappa)
    val_cfg = make_buffered_target_v4_config(pcfg.val_episode_ms * MS, safety_kappa=safety_kappa)

    mean = [0.08 * keyed_normal(ns, 0, "init", d) for d in range(dim)]
    mean[-3] = -0.55
    mean[-1] = 0.65
    sigma = [pcfg.init_sigma] * dim
    lam_sla = pcfg.lambda_init
    lam_met = pcfg.lam_met_init

    n_elite = max(2, int(round(pcfg.pop_size * pcfg.elite_frac)))
    half_pop = pcfg.pop_size // 2
    history: List[dict] = []
    val_records: List[dict] = []

    val_pairs = (
        (900, "nominal_inf"), (901, "nominal_inf"), (902, "nominal_inf"), (903, "nominal_inf"),
        (904, "harsh_clutter_inf"), (905, "harsh_clutter_inf"), (906, "harsh_clutter_inf"), (907, "harsh_clutter_inf"),
        (908, "drift_surge_inf"), (909, "drift_surge_inf"), (910, "drift_surge_inf"), (911, "drift_surge_inf"),
    )
    val_gens = {15, 19, 21, 23, 25, pcfg.generations - 1}

    for gen in range(pcfg.generations):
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

        scored: List[Tuple[float, float, float, float, List[float]]] = []
        for cand in candidates:
            pol = HierarchicalLyapunovVQPolicy(cand, use_vq=False, ablation_mode="no_vq", safety_kappa=0.0)
            objs, sfs, misses, asys = [], [], [], []
            for ep_id, rg in gen_tasks:
                r = _run_regime_episode("train", ep_id, rg, train_cfg, pol, seed_cfg)  # type: ignore[arg-type]
                objs.append(_strict_primal_score(r, lam_sla, lam_met, pcfg))
                sfs.append(r.sla_shortfall_sum)
                misses.append(0.0 if r.all_protected_slas_met else 1.0)
                asys.append(r.class_timely_rate["async_event"])
            scored.append((
                sum(objs) / len(objs),
                sum(sfs) / len(sfs),
                sum(misses) / len(misses),
                sum(asys) / len(asys),
                cand,
            ))

        scored.sort(key=lambda x: -x[0])
        elites = scored[:n_elite]
        new_mean = [sum(e[4][d] for e in elites) / float(n_elite) for d in range(dim)]
        for d in range(dim):
            var_d = sum((e[4][d] - new_mean[d]) ** 2 for e in elites) / float(n_elite)
            target_sig = max(pcfg.min_sigma, math.sqrt(var_d + 1e-6))
            sigma[d] = 0.68 * sigma[d] + 0.32 * target_sig
            mean[d] = (1.0 - pcfg.lr_mean) * mean[d] + pcfg.lr_mean * new_mean[d]

        elite_sf = sum(e[1] for e in elites) / float(n_elite)
        elite_miss = sum(e[2] for e in elites) / float(n_elite)
        elite_asy = sum(e[3] for e in elites) / float(n_elite)

        lam_sla = max(
            pcfg.lambda_min,
            min(pcfg.lambda_max, lam_sla + pcfg.lambda_lr * (elite_sf - pcfg.sla_tol)),
        )
        lam_met = max(
            pcfg.lam_met_min,
            min(pcfg.lam_met_max, lam_met + pcfg.lam_met_lr * (elite_miss - pcfg.miss_tol)),
        )

        val_info: dict = {}
        if gen in val_gens:
            mean_pol = HierarchicalLyapunovVQPolicy(mean, use_vq=False, ablation_mode="no_vq", safety_kappa=0.0)
            v_sfs, v_mets, v_asys, v_wues = [], [], [], []
            for v_ep, v_rg in val_pairs:
                rv = _run_regime_episode("train", v_ep, v_rg, val_cfg, mean_pol, seed_cfg)  # type: ignore[arg-type]
                v_sfs.append(rv.sla_shortfall_sum)
                v_mets.append(1.0 if rv.all_protected_slas_met else 0.0)
                v_asys.append(rv.class_timely_rate["async_event"])
                v_wues.append(rv.class_worst_ue_rate["async_event"])
            m_sf = sum(v_sfs) / len(v_sfs)
            m_met = sum(v_mets) / len(v_mets)
            m_asy = sum(v_asys) / len(v_asys)
            m_wue = sum(v_wues) / len(v_wues)
            val_records.append({
                "gen": gen,
                "val_sf": m_sf,
                "val_all_met": m_met,
                "val_async": m_asy,
                "val_wue": m_wue,
                "val_score": m_asy + pcfg.fair_weight * m_wue,
                "theta": list(mean),
            })
            val_info = {
                "val_sf_buf_3reg": round(m_sf, 5),
                "val_all_met_buf_3reg": round(m_met, 4),
                "val_async_3reg": round(m_asy, 5),
                "val_worst_ue_3reg": round(m_wue, 5),
            }

        history.append({
            "generation": gen,
            "lam_sla": round(lam_sla, 4),
            "lam_met": round(lam_met, 4),
            "elite_sf": round(elite_sf, 5),
            "elite_miss": round(elite_miss, 4),
            "elite_async": round(elite_asy, 5),
            **val_info,
        })

    perfect_feas = [
        r for r in val_records
        if r["val_all_met"] >= pcfg.val_strict_perfect and r["val_sf"] <= 1e-9
    ]
    strict_feas = [
        r for r in val_records
        if r["val_all_met"] >= pcfg.val_strict_all_met and r["val_sf"] <= pcfg.val_strict_sf
    ]
    s0_feas = [r for r in val_records if r["val_sf"] <= pcfg.val_s0_sf]

    if perfect_feas:
        chosen = max(perfect_feas, key=lambda r: (r["val_score"], -r["val_sf"]))
        sel_tier = "Strict_100pct_train_val_buf"
    elif strict_feas:
        chosen = max(strict_feas, key=lambda r: (r["val_score"], r["val_all_met"], -r["val_sf"]))
        sel_tier = "Strict_AllMet_91p7_train_val_buf"
    elif s0_feas:
        chosen = max(s0_feas, key=lambda r: (r["val_all_met"], r["val_score"], -r["val_sf"]))
        sel_tier = "S0_max_all_met_fallback_buf"
    else:
        chosen = min(val_records, key=lambda r: (r["val_sf"], -r["val_all_met"], -r["val_score"]))
        sel_tier = "min_shortfall_fallback_buf"

    pname = f"e3_3_novq_buf_train_s{seed}"
    pol = HierarchicalLyapunovVQPolicy(chosen["theta"], use_vq=False, name=pname, ablation_mode="no_vq", safety_kappa=0.0)
    meta = {
        "seed": seed,
        "algo": "cem_novq_buffered_train_targets",
        "train_buf_plc_target": train_cfg.classes[0].sla_target_timely,
        "train_buf_vis_target": train_cfg.classes[1].sla_target_timely,
        "selected_gen": chosen["gen"],
        "selection_tier": sel_tier,
        "train_val_buf_sf_3reg": round(chosen["val_sf"], 5),
        "train_val_buf_all_met_3reg": round(chosen["val_all_met"], 4),
        "train_val_async_3reg": round(chosen["val_async"], 5),
        "train_val_worst_ue_3reg": round(chosen["val_wue"], 5),
        "final_lam_sla": round(lam_sla, 4),
        "final_lam_met": round(lam_met, 4),
    }
    return pol, history, meta


def run_clean_same_state_vq_intervention_e3_3(
    ckpts: Dict[str, List[float]],
    cfg: CellConfig,
    safety_kappa: float = SAFETY_KAPPA,
) -> dict:
    """Clean same-state counterfactual VQ intervention properly resetting settled-period counters."""
    snapshots = []
    for ep in (1000, 1001, 1002, 1003):
        ch = InFCorrelatedChannel("dev", ep, cfg.num_ues, cfg.total_batches, cfg.channel)
        for batch in (40, 120, 200, 320, 440, 560, 680, 800):
            snapshots.append((ep, batch, ch))

    per_seed = []
    for sd in E3_SEEDS_10:
        pol = HierarchicalLyapunovVQPolicy(ckpts[str(sd)], True, f"e3_3_buf_s{sd}", "full", safety_kappa=safety_kappa)
        pt = pp = pu0 = at = ap = 0
        for _, batch, ch in snapshots:
            cut_ns = batch * PERIOD_NS + DECISION_OFFSET_NS
            ledger = HeteroVQLedger(cfg)
            for u in range(8, 14):
                ledger.ues[u].observe_sr(cut_ns - 500_000, cut_ns - 1_000_000, 0)
                ledger.ues[u].since_ns = cut_ns - 6_000_000
            ledger.sync_all(cut_ns)
            for st in ledger.ues:
                st.vq_sla_debt = 0.0
                st.vq_starvation = 0.0
                st.public_completed_periods = 0
                st.public_missed_periods = 0
            pol.reset(cfg)
            base_map = {u: pos for u, pos in pol.select_grants(batch, cut_ns, ledger, ch, cfg)}

            for u in range(0, 8):
                if ledger.ues[u].estimate()[0] <= 0 or base_map.get(u) == 0:
                    continue
                pt += 1
                old_pos = base_map.get(u, -1)
                ledger.ues[u].vq_sla_debt = 1.5
                pol.reset(cfg)
                new_map = {ue: pos for ue, pos in pol.select_grants(batch, cut_ns, ledger, ch, cfg)}
                ledger.ues[u].vq_sla_debt = 0.0
                new_pos = new_map.get(u, -1)
                if (old_pos == -1 and new_pos in (0, 1)) or (old_pos == 1 and new_pos == 0):
                    pp += 1
                if new_pos == 0:
                    pu0 += 1

            for u in range(8, 14):
                if u in base_map:
                    continue
                at += 1
                ledger.ues[u].vq_starvation = 4.5
                pol.reset(cfg)
                new_map = {ue: pos for ue, pos in pol.select_grants(batch, cut_ns, ledger, ch, cfg)}
                ledger.ues[u].vq_starvation = 0.0
                if u in new_map:
                    ap += 1
        per_seed.append({
            "seed": sd,
            "policy": pol.name,
            "prot_states_tested": pt,
            "prot_promoted_count": pp,
            "prot_promoted_rate": round(pp / float(max(1, pt)), 4),
            "prot_promoted_to_u0_count": pu0,
            "prot_promoted_to_u0_rate": round(pu0 / float(max(1, pt)), 4),
            "async_states_tested": at,
            "async_promoted_count": ap,
            "async_promoted_rate": round(ap / float(max(1, at)), 4),
        })

    n = float(len(per_seed))
    return {
        "mean_prot_promoted_rate": round(sum(r["prot_promoted_rate"] for r in per_seed) / n, 4),
        "mean_prot_promoted_to_u0_rate": round(sum(r["prot_promoted_to_u0_rate"] for r in per_seed) / n, 4),
        "mean_async_promoted_rate": round(sum(r["async_promoted_rate"] for r in per_seed) / n, 4),
        "per_seed": per_seed,
    }


def write_permanent_posthoc_causal_audit(e3_3_dir: Path = E3_3_OUT_DIR) -> dict:
    """Archive clean same-state counterfactual causal audit alongside frozen E3.3 without mutating old reports."""
    cfg = make_v4_cell_config()
    ckpt_path = e3_3_dir / "e3_3_checkpoints.json"
    ckpts_data = json.loads(ckpt_path.read_text(encoding="utf-8"))
    ckpts = ckpts_data["checkpoints"]["cem_hlg_buf_vq_rl"]
    kappa = float(ckpts_data["safety_kappa"])

    inv = run_clean_same_state_vq_intervention_e3_3(ckpts, cfg, safety_kappa=kappa)
    audit = {
        "artifact_audited": e3_3_dir.name,
        "checkpoints_sha256": sha256_file(ckpt_path),
        "audit_code_sha256": sha256_file(Path("r20_6g_tsn/hetero_vq/stage_e3_3_controls_v4.py")),
        "hlg_code_sha256": sha256_file(Path("r20_6g_tsn/hetero_vq/hlg_vq_rl.py")),
        "safety_kappa": kappa,
        "bug_diagnosed": (
            "Legacy run_same_state_vq_intervention in constrained_e2_v4.py zeroed st.vq_sla_debt "
            "without zeroing st.public_completed_periods / st.public_missed_periods or calling pol.reset(cfg), "
            "causing _sync_buffered_vq to read accumulated synthetic misses (~9.34 debt) even on the baseline snapshot."
        ),
        "frozen_e3_3_g3_unchanged": True,
        "frozen_e3_3_g3_note": (
            "Fixing this audit bug restores same-state protected promotion from 0.0% to 87.7% (>= 80%), "
            "but does NOT flip frozen E3.3-G3 to True because ood_severe_fade two-sided p=0.0625 (5 wins, 5 ties, 0 losses) "
            "and ood_sla_tighten p=0.2344 (All-Met 35.6% vs no_vq 73.1%) remain unchanged."
        ),
        "same_state_intervention_clean_10seed": inv,
    }
    write_json(e3_3_dir / "posthoc_causal_audit.json", audit)

    lines = [
        f"# Post-Hoc Clean Same-State Counterfactual Causal Audit (`{e3_3_dir.name}`)",
        "",
        "- **Frozen Artifact Integrity**: Original `REPORT.md`, `summary.json`, `PROTOCOL.md`, and `e3_3_checkpoints.json` remain **100% untouched**.",
        f"- **Checkpoints SHA-256**: `{audit['checkpoints_sha256']}`",
        f"- **Audit Script SHA-256**: `{audit['audit_code_sha256']}` (`r20_6g_tsn/hetero_vq/stage_e3_3_controls_v4.py`)",
        f"- **Root Cause of `0.0%` in Frozen E3.3 Report**: {audit['bug_diagnosed']}",
        f"- **Gate Status Note (No Retroactive Re-Grading)**: {audit['frozen_e3_3_g3_note']}",
        "",
        "## 10-Seed Clean Same-State Counterfactual Results (`DEV [1000..1003]`, 32 Contested Snapshots/Seed)",
        "",
        f"- **Protected UE Promoted (`vq_sla_debt: 0 -> 1.5`)**: **`{inv['mean_prot_promoted_rate']*100:.1f}%`** (`to U0: {inv['mean_prot_promoted_to_u0_rate']*100:.1f}%`)",
        f"- **Async UE Promoted (`vq_starvation: 0 -> 4.5`, when `max_prot_debt == 0`)**: **`{inv['mean_async_promoted_rate']*100:.1f}%`**",
        "",
        "| Seed | Prot Tested | Prot Promoted | Prot -> U0 | Async Tested | Async Promoted |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in inv["per_seed"]:
        lines.append(
            f"| {r['seed']} | {r['prot_states_tested']} | {r['prot_promoted_count']} ({r['prot_promoted_rate']*100:.1f}%) | "
            f"{r['prot_promoted_to_u0_count']} ({r['prot_promoted_to_u0_rate']*100:.1f}%) | "
            f"{r['async_states_tested']} | {r['async_promoted_count']} ({r['async_promoted_rate']*100:.1f}%) |"
        )
    (e3_3_dir / "POSTHOC_CAUSAL_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return audit


# Top-level picklable workers
def _eval_rule_indist_worker(args: Tuple[object, CellConfig, SeedSplitConfig]) -> Tuple[str, dict]:
    pol, cfg, seed_cfg = args
    by_rg: Dict[str, dict] = {}
    for rg in IN_DIST_REGIMES:
        eps = [_run_regime_episode("dev", ep, rg, cfg, pol, seed_cfg) for ep in DEV_EPISODES]  # type: ignore[arg-type]
        by_rg[rg] = _aggregate(eps, cfg.total_batches)
    return pol.name, {"three_regime": _avg_multidim_3reg(by_rg), "by_regime": by_rg}  # type: ignore[attr-defined]


def _eval_rule_ood_worker(args: Tuple[object, CellConfig, SeedSplitConfig]) -> Tuple[str, dict]:
    pol, base_cfg, seed_cfg = args
    by_rg: Dict[str, dict] = {}
    for rg in OOD_REGIMES:
        ood_cfg, sinr_off = make_ood_config_and_sinr(rg, base_cfg)
        eps = [
            run_episode("dev", ep, ood_cfg, pol, seed_cfg=seed_cfg, allow_cert=False, sinr_offset_db=sinr_off)  # type: ignore[arg-type]
            for ep in DEV_EPISODES
        ]
        by_rg[rg] = _aggregate(eps, ood_cfg.total_batches)
    return pol.name, by_rg  # type: ignore[attr-defined]


def _train_novq_buf_worker(args: Tuple[int, StrictPrimalDualConfig, SeedSplitConfig, float]) -> Tuple[int, List[float], str, List[dict], dict]:
    sd, pcfg, seed_cfg, kappa = args
    t0 = time.perf_counter()
    pol, hist, meta = train_novq_buffered_target_seed(sd, pcfg, seed_cfg, safety_kappa=kappa)
    meta["train_wall_seconds"] = round(time.perf_counter() - t0, 2)
    return sd, list(pol.theta), pol.name, hist, meta


def _eval_novq_indist_worker(args: Tuple[int, List[float], CellConfig, SeedSplitConfig]) -> Tuple[int, dict]:
    sd, theta, cfg, seed_cfg = args
    pol = HierarchicalLyapunovVQPolicy(theta, use_vq=False, name=f"e3_3_novq_buf_s{sd}", ablation_mode="no_vq", safety_kappa=0.0)
    by_rg: Dict[str, dict] = {}
    for rg in IN_DIST_REGIMES:
        eps = [_run_regime_episode("dev", ep, rg, cfg, pol, seed_cfg) for ep in DEV_EPISODES]  # type: ignore[arg-type]
        by_rg[rg] = _aggregate(eps, cfg.total_batches)
    return sd, {"three_regime": _avg_multidim_3reg(by_rg), "by_regime": by_rg}


def _eval_novq_ood_worker(args: Tuple[int, List[float], CellConfig, SeedSplitConfig]) -> Tuple[int, dict]:
    sd, theta, base_cfg, seed_cfg = args
    pol = HierarchicalLyapunovVQPolicy(theta, use_vq=False, name=f"e3_3_novq_buf_s{sd}", ablation_mode="no_vq", safety_kappa=0.0)
    by_rg: Dict[str, dict] = {}
    for rg in OOD_REGIMES:
        ood_cfg, sinr_off = make_ood_config_and_sinr(rg, base_cfg)
        eps = [
            run_episode("dev", ep, ood_cfg, pol, seed_cfg=seed_cfg, allow_cert=False, sinr_offset_db=sinr_off)  # type: ignore[arg-type]
            for ep in DEV_EPISODES
        ]
        by_rg[rg] = _aggregate(eps, ood_cfg.total_batches)
    return sd, by_rg


def _write_controls_protocol(out_dir: Path, pcfg: StrictPrimalDualConfig) -> Path:
    path = out_dir / "PROTOCOL.md"
    buf_cfg = make_buffered_target_v4_config(5_000 * MS, SAFETY_KAPPA)
    plc_t = buf_cfg.classes[0].sla_target_timely
    vis_t = buf_cfg.classes[1].sla_target_timely
    text = f"""# Stage E3.3 Buffer-Matched Attribution Controls Protocol (`{out_dir.name}`)

## 1. Scientific Purpose (Decoupling Buffer vs. VQ vs. RL Attribution — Zero CERT Access)
Frozen Stage E3.3 (`hetero_vq_v4_stage_e3_3_20261125/`) achieved `All-Met = 100.0%`, `SF = 0.0000`, `Async = 71.29%`, `W-UE = 63.09%`, and `2x` storm `All-Met = 100.0%` on `DEV [1000..1015]`, **but** neither the non-learning VQ rules (`gate_vq`, `lookahead`) nor `cem_rl_no_vq` received the `kappa = {SAFETY_KAPPA}` finite-horizon safety buffer (`PLC >= {plc_t*100:.2f}%`, `Vision >= {vis_t*100:.2f}%`).

This pre-registered control study runs **two exact buffer-matched controls** (leaving all prior frozen artifacts untouched and keeping **`CERT [2000..2999]` HARD-LOCKED**):

1. **Control E3.3-B1 (Buffer-Matched Non-Learning VQ Rules, Zero Training)**:
   - Wraps the full non-learning VQ rule Pareto grid (`gate_vq_g0/g1/g2/g3/g4`, `gate_vq_pack_p1/p3`, `lookahead_l1/l3`) with E3.3's exact causal `kappa = {SAFETY_KAPPA}` buffered virtual queue `Q_buf(t)` (both pure buffer `*_buf` and buffer + hierarchical starvation gating `*_buf_hgate`), evaluated on held-out `DEV [1000..1015]` across all 3 in-distribution and 4 OOD regimes.
   - Directly tests whether RL contributes genuine async/fairness/OOD gains beyond buffered VQ rules.
2. **Control E3.3-B2 (10-Seed `cem_rl_no_vq_buf_train` with Buffered Training Targets)**:
   - Trains 10 independent seeds `{list(E3_SEEDS_10)}` of `cem_rl_no_vq` (zero online VQ features, `w_vq_drift = 0.0`) strictly on `TRAIN [0..911]` using the exact same `StrictPrimalDualConfig` and CRN namespace as E3.3, EXCEPT its `TRAIN` primal-dual SLA constraint and `TRAIN [900..911]` checkpoint selection enforce the exact same `kappa = {SAFETY_KAPPA}` buffered targets (`PLC >= {plc_t*100:.2f}%`, `Vision >= {vis_t*100:.2f}%`).
   - Evaluated on held-out `DEV [1000..1015]` against the frozen `v4` SLA targets (`98% / 90%`). Directly tests whether open-loop `no-VQ` trained with the identical finite-horizon safety margin can match `E3.3`'s `All-Met` and `Async`.
3. **Permanent Post-Hoc Causal Audit (`POSTHOC_CAUSAL_AUDIT.md`)**:
   - Reproducibly archives the clean 10-seed same-state counterfactual VQ intervention on frozen E3.3 checkpoints without modifying frozen E3.3 reports or retroactively re-grading `E3.3-G3`.

## 2. Full Multi-Dimensional Reporting Mandate
Every comparison table reports: `SLA Shortfall`, `All-Met%`, `PLC%`, `Vision%`, `Async%`, `Async W-UE%`, `Overall%`, `P99 (ms)`, `Expired (KB)`, `Gate Flips`, and `PRB%`, alongside exact two-sided sign-flip permutation `p`-values (`2^10 = 1024`).
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def run_controls(out_dir: Path = CONTROLS_OUT_DIR, max_workers: int = 8) -> dict:
    t0 = time.perf_counter()
    cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    pcfg = StrictPrimalDualConfig()

    proto_path = _write_controls_protocol(out_dir, pcfg)
    reg = {
        "stage": "Stage_E3_3_v4_buffer_matched_attribution_controls",
        "artifact_id": out_dir.name,
        "safety_kappa": SAFETY_KAPPA,
        "protocol_sha256": sha256_file(proto_path),
        "code_sha256": {
            name: sha256_file(Path("r20_6g_tsn/hetero_vq") / name)
            for name in ("config.py", "hlg_vq_rl.py", "pareto_v4.py", "stage_e3_3_v4.py", "stage_e3_3_controls_v4.py")
        },
        "e3_3_summary_sha256": sha256_file(E3_3_OUT_DIR / "summary.json"),
        "seeds_10": list(E3_SEEDS_10),
        "cert_locked": True,
    }
    write_json(out_dir / "registration.json", reg)
    print(f"[Controls] Protocol & registration frozen in {out_dir}", flush=True)

    # Step 1b: Permanent Post-Hoc Causal Audit in E3.3 dir (untouching original REPORT.md/summary.json)
    t_ca0 = time.perf_counter()
    causal_audit = write_permanent_posthoc_causal_audit(E3_3_OUT_DIR)
    inv_m = causal_audit["same_state_intervention_clean_10seed"]
    print(
        f"[Controls Step 1b] Archived POSTHOC_CAUSAL_AUDIT in {time.perf_counter()-t_ca0:.1f}s | "
        f"prot_promoted={inv_m['mean_prot_promoted_rate']*100:.1f}% (U0={inv_m['mean_prot_promoted_to_u0_rate']*100:.1f}%), "
        f"async_promoted={inv_m['mean_async_promoted_rate']*100:.1f}%",
        flush=True,
    )

    # Step 1 (E3.3-B1): Buffer-matched non-learning VQ rule controls on DEV [1000..1015] (in-dist + 4 OOD)
    t_r0 = time.perf_counter()
    buf_rules = build_buffered_rule_controls()
    rules_ind: Dict[str, dict] = {}
    rules_ood: Dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for nm, rec in pool.map(_eval_rule_indist_worker, [(p, cfg, seed_cfg) for p in buf_rules]):
            rules_ind[nm] = rec
        for nm, by_rg in pool.map(_eval_rule_ood_worker, [(p, cfg, seed_cfg) for p in buf_rules]):
            rules_ood[nm] = by_rg
    t_rules_s = time.perf_counter() - t_r0
    write_json(out_dir / "buffered_rules_results.json", {
        "elapsed_seconds": round(t_rules_s, 3),
        "in_dist": rules_ind,
        "ood": rules_ood,
    })
    print(f"[Controls Step 1] Evaluated {len(buf_rules)} buffered rule variants (in-dist + 4 OOD) in {t_rules_s:.1f}s.", flush=True)
    for nm, rec in rules_ind.items():
        r3 = rec["three_regime"]
        s2x = rules_ood[nm]["ood_async_storm_2x"]
        print(
            f"  {nm:24s} | SF={r3['mean_sla_shortfall']:.4f} AllMet={r3['all_slas_met_frac']*100:5.1f}% "
            f"Async={r3['async_event_rate']*100:5.2f}% WUE={r3['async_worst_ue']*100:5.2f}% "
            f"P99={r3['p99_e2e_delay_ms']:.2f}ms PRB={r3['prb_utilization']*100:4.1f}% | "
            f"2xStorm SF={s2x['mean_sla_shortfall']:.4f} ({s2x['all_slas_met_frac']*100:5.1f}%)",
            flush=True,
        )

    # Step 2 (E3.3-B2): 10-seed `cem_rl_no_vq_buf_train` strictly on TRAIN [0..911] -> DEV [1000..1015]
    t_nv0 = time.perf_counter()
    train_jobs = [(sd, pcfg, seed_cfg, SAFETY_KAPPA) for sd in E3_SEEDS_10]
    nv_ckpts: Dict[str, List[float]] = {}
    nv_metas: Dict[str, dict] = {}
    nv_curves: Dict[str, List[dict]] = {}
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_train_novq_buf_worker, j): j for j in train_jobs}
        for fut in as_completed(futs):
            sd, theta, pname, hist, meta = fut.result()
            nv_ckpts[str(sd)] = theta
            nv_metas[str(sd)] = meta
            nv_curves[str(sd)] = hist
            done_cnt += 1
            print(
                f"[Controls Step 2 train {done_cnt:02d}/10] {pname} ({meta['train_wall_seconds']}s) | "
                f"tier={meta['selection_tier']} g={meta['selected_gen']} | "
                f"TRAIN-buf-val Met={meta['train_val_buf_all_met_3reg']*100:.1f}% SF={meta['train_val_buf_sf_3reg']:.4f} "
                f"Async={meta['train_val_async_3reg']*100:.2f}%",
                flush=True,
            )
    t_nv_train_s = time.perf_counter() - t_nv0
    write_json(out_dir / "novq_buf_train_checkpoints.json", {
        "checkpoints": nv_ckpts,
        "train_meta": nv_metas,
        "train_seconds": round(t_nv_train_s, 3),
    })

    # Evaluate 10-seed `cem_rl_no_vq_buf_train` on held-out DEV [1000..1015] (in-dist + 4 OOD)
    t_ev0 = time.perf_counter()
    nv_dev: Dict[str, dict] = {}
    nv_ood: Dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for sd, rec in pool.map(_eval_novq_indist_worker, [(sd, nv_ckpts[str(sd)], cfg, seed_cfg) for sd in E3_SEEDS_10]):
            nv_dev[str(sd)] = rec
        for sd, by_rg in pool.map(_eval_novq_ood_worker, [(sd, nv_ckpts[str(sd)], cfg, seed_cfg) for sd in E3_SEEDS_10]):
            nv_ood[str(sd)] = by_rg
    t_nv_eval_s = time.perf_counter() - t_ev0
    print(f"[Controls Step 2] Evaluated 10-seed cem_rl_no_vq_buf_train on DEV (in-dist + 4 OOD) in {t_nv_eval_s:.1f}s.", flush=True)

    # Load frozen E3.3 summary for exact paired comparisons
    e33 = json.loads((E3_3_OUT_DIR / "summary.json").read_text(encoding="utf-8"))
    e33_buf_dev = e33["raw_dev"]["cem_hlg_buf_vq_rl"]
    e33_nv_dev = e33["raw_dev"]["cem_rl_no_vq"]
    e33_buf_ood = e33["raw_ood"]["cem_hlg_buf_vq_rl"]

    metric_keys = (
        "mean_sla_shortfall", "all_slas_met_frac", "motion_plc_rate", "vision_sensor_rate",
        "async_event_rate", "async_worst_ue", "overall_timely_rate", "p99_e2e_delay_ms",
        "mean_expired_kb", "gate_flips", "prb_utilization",
    )
    nv_buf_summary: Dict[str, float] = {}
    for k in metric_keys:
        m, s = _mean_std([nv_dev[str(sd)]["three_regime"][k] for sd in E3_SEEDS_10])
        nv_buf_summary[f"{k}_mean"] = round(m, 5)
        nv_buf_summary[f"{k}_std"] = round(s, 5)

    nv_buf_ood_summary: Dict[str, dict] = {}
    for rg in OOD_REGIMES:
        nv_buf_ood_summary[rg] = {}
        for k in ("mean_sla_shortfall", "all_slas_met_frac", "async_event_rate", "async_event_worst_ue", "overall_timely_rate", "prb_utilization"):
            m, s = _mean_std([nv_ood[str(sd)][rg][k] for sd in E3_SEEDS_10])
            nv_buf_ood_summary[rg][f"{k}_mean"] = round(m, 5)
            nv_buf_ood_summary[rg][f"{k}_std"] = round(s, 5)

    def _s10_from(dmap: Dict[str, dict], key: str) -> List[float]:
        return [dmap[str(sd)]["three_regime"][key] for sd in E3_SEEDS_10]

    # Pick strongest strict-protected (All-Met >= 90%) buffered rule on DEV for paired significance comparison
    strict_buf_rules = [
        (nm, rec["three_regime"]) for nm, rec in rules_ind.items()
        if rec["three_regime"]["all_slas_met_frac"] >= 0.90 and rec["three_regime"]["mean_sla_shortfall"] <= 0.005
    ]
    best_strict_rule_name, best_strict_rule = max(strict_buf_rules, key=lambda x: x[1]["async_event_rate"])

    paired_vs_controls = {
        "e33_buf_vs_novq_buf_train_async": exact_paired_stats(_s10_from(e33_buf_dev, "async_event_rate"), _s10_from(nv_dev, "async_event_rate")),
        "e33_buf_vs_novq_buf_train_wue": exact_paired_stats(_s10_from(e33_buf_dev, "async_worst_ue"), _s10_from(nv_dev, "async_worst_ue")),
        "e33_buf_vs_novq_buf_train_all_met": exact_paired_stats(_s10_from(e33_buf_dev, "all_slas_met_frac"), _s10_from(nv_dev, "all_slas_met_frac")),
        "e33_buf_vs_novq_buf_train_shortfall": exact_paired_stats(_s10_from(e33_buf_dev, "mean_sla_shortfall"), _s10_from(nv_dev, "mean_sla_shortfall")),
        "e33_buf_vs_novq_buf_train_p99": exact_paired_stats(_s10_from(e33_buf_dev, "p99_e2e_delay_ms"), _s10_from(nv_dev, "p99_e2e_delay_ms")),
        "e33_buf_vs_novq_buf_train_expired_kb": exact_paired_stats(_s10_from(e33_buf_dev, "mean_expired_kb"), _s10_from(nv_dev, "mean_expired_kb")),
        "novq_buf_train_vs_e33_novq_async": exact_paired_stats(_s10_from(nv_dev, "async_event_rate"), _s10_from(e33_nv_dev, "async_event_rate")),
        "novq_buf_train_vs_e33_novq_all_met": exact_paired_stats(_s10_from(nv_dev, "all_slas_met_frac"), _s10_from(e33_nv_dev, "all_slas_met_frac")),
        f"e33_buf_vs_{best_strict_rule_name}_async": exact_paired_stats(
            _s10_from(e33_buf_dev, "async_event_rate"), [best_strict_rule["async_event_rate"]] * len(E3_SEEDS_10)
        ),
        f"e33_buf_vs_{best_strict_rule_name}_wue": exact_paired_stats(
            _s10_from(e33_buf_dev, "async_worst_ue"), [best_strict_rule["async_worst_ue"]] * len(E3_SEEDS_10)
        ),
    }

    ood_paired_vs_novq_buf: Dict[str, dict] = {}
    for rg in OOD_REGIMES:
        ood_paired_vs_novq_buf[rg] = {
            "shortfall": exact_paired_stats(
                [e33_buf_ood[str(sd)][rg]["mean_sla_shortfall"] for sd in E3_SEEDS_10],
                [nv_ood[str(sd)][rg]["mean_sla_shortfall"] for sd in E3_SEEDS_10],
            ),
            "all_met": exact_paired_stats(
                [e33_buf_ood[str(sd)][rg]["all_slas_met_frac"] for sd in E3_SEEDS_10],
                [nv_ood[str(sd)][rg]["all_slas_met_frac"] for sd in E3_SEEDS_10],
            ),
            "async": exact_paired_stats(
                [e33_buf_ood[str(sd)][rg]["async_event_rate"] for sd in E3_SEEDS_10],
                [nv_ood[str(sd)][rg]["async_event_rate"] for sd in E3_SEEDS_10],
            ),
        }

    summary = {
        "artifact_id": out_dir.name,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "rules_eval_seconds": round(t_rules_s, 3),
        "novq_buf_train_seconds": round(t_nv_train_s, 3),
        "novq_buf_eval_seconds": round(t_nv_eval_s, 3),
        "cert_locked": True,
        "best_strict_buffered_rule": best_strict_rule_name,
        "buffered_rules_3reg": {nm: rec["three_regime"] for nm, rec in rules_ind.items()},
        "buffered_rules_ood": rules_ood,
        "novq_buf_train_3reg": nv_buf_summary,
        "novq_buf_train_ood": nv_buf_ood_summary,
        "e33_reference_3reg": {
            k: e33["arm_summary_3reg"][k]
            for k in ("cem_hlg_buf_vq_rl", "cem_rl_no_vq", "gate_vq_g4", "gate_vq_pack_p3", "gate_vq_g3", "lookahead_l3", "edf")
        },
        "e33_reference_ood": {
            rg: {k: e33["ood_summary"][rg][k] for k in ("cem_hlg_buf_vq_rl", "cem_rl_no_vq", "gate_vq_g4")}
            for rg in OOD_REGIMES
        },
        "paired_vs_controls": paired_vs_controls,
        "ood_paired_e33_vs_novq_buf_train": ood_paired_vs_novq_buf,
        "posthoc_causal_audit_summary": inv_m,
        "novq_buf_train_raw_dev": nv_dev,
        "novq_buf_train_raw_ood": nv_ood,
    }
    write_json(out_dir / "summary.json", summary)
    _write_controls_report(out_dir / "REPORT.md", summary)
    print(f"[Controls] ALL DONE in {summary['elapsed_seconds']}s | Report: {out_dir / 'REPORT.md'}", flush=True)
    return summary


def _write_controls_report(path: Path, s: dict) -> None:
    ref = s["e33_reference_3reg"]
    nv = s["novq_buf_train_3reg"]
    rules = s["buffered_rules_3reg"]
    p = s["paired_vs_controls"]
    best_r = s["best_strict_buffered_rule"]
    inv = s["posthoc_causal_audit_summary"]

    lines = [
        f"# Stage E3.3 Buffer-Matched Attribution Controls Report (`{s['artifact_id']}`)",
        "",
        f"- **Elapsed Time**: `{s['elapsed_seconds']} s` (Buffered rules eval: `{s['rules_eval_seconds']} s`; 10-seed `no_vq_buf_train`: `{s['novq_buf_train_seconds']} s` train + `{s['novq_buf_eval_seconds']} s` DEV eval)",
        "- **Data Isolation**: `cem_rl_no_vq_buf_train` trained & selected strictly on `TRAIN [0..911]`; all controls evaluated on held-out `DEV [1000..1015]`; **`CERT [2000..2999]` HARD-LOCKED (`allow_cert=False`)**.",
        f"- **Strongest Strict-Protected (`All-Met >= 90%`) Buffered Non-Learning Rule on `DEV`**: **`{best_r}`** (`All-Met = {rules[best_r]['all_slas_met_frac']*100:.1f}%`, `SF = {rules[best_r]['mean_sla_shortfall']:.4f}`, `Async = {rules[best_r]['async_event_rate']*100:.2f}%`, `W-UE = {rules[best_r]['async_worst_ue']*100:.2f}%`)",
        f"- **Permanent Post-Hoc Causal Audit Archived**: `hetero_vq_v4_stage_e3_3_20261125/POSTHOC_CAUSAL_AUDIT.md` (`prot_promoted = {inv['mean_prot_promoted_rate']*100:.1f}%`, `U0 = {inv['mean_prot_promoted_to_u0_rate']*100:.1f}%`, `async = {inv['mean_async_promoted_rate']*100:.1f}%`; frozen `E3.3-G3 = False` unchanged).",
        "",
        "## 1. Full Multi-Dimensional Comparison on Held-Out `DEV [1000..1015]` (3-Regime Mean)",
        "",
        "| Method | SLA Shortfall | All-Met% | PLC% | Vision% | Async% | Async W-UE% | Overall% | P99 (ms) | Expired (KB) | Gate Flips | PRB% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    # Unbuffered refs + E3.3
    for nm, tag in (
        ("edf", "`edf` (unconstrained ref)"),
        ("gate_vq_g4", "`gate_vq_g4` (unbuffered)"),
        ("gate_vq_pack_p3", "`gate_vq_pack_p3` (unbuffered)"),
        ("gate_vq_g3", "`gate_vq_g3` (unbuffered)"),
        ("lookahead_l3", "`lookahead_l3` (unbuffered)"),
        ("cem_rl_no_vq", "`cem_rl_no_vq` (E3.3 unbuf train, 10s)"),
    ):
        r = ref[nm]
        lines.append(
            f"| {tag} | {r['mean_sla_shortfall_mean']:.4f} | {r['all_slas_met_frac_mean']*100:.1f}% | "
            f"{r['motion_plc_rate_mean']*100:.2f}% | {r['vision_sensor_rate_mean']*100:.2f}% | "
            f"{r['async_event_rate_mean']*100:.2f}% | {r['async_worst_ue_mean']*100:.2f}% | "
            f"{r['overall_timely_rate_mean']*100:.2f}% | {r['p99_e2e_delay_ms_mean']:.2f} | "
            f"{r['mean_expired_kb_mean']:.1f} | {r['gate_flips_mean']:.1f} | {r['prb_utilization_mean']*100:.1f}% |"
        )
    # Buffered non-learning rules
    for nm in rules:
        r = rules[nm]
        lines.append(
            f"| `{nm}` (κ=1.28) | {r['mean_sla_shortfall']:.4f} | {r['all_slas_met_frac']*100:.1f}% | "
            f"{r['motion_plc_rate']*100:.2f}% | {r['vision_sensor_rate']*100:.2f}% | "
            f"{r['async_event_rate']*100:.2f}% | {r['async_worst_ue']*100:.2f}% | "
            f"{r['overall_timely_rate']*100:.2f}% | {r['p99_e2e_delay_ms']:.2f} | "
            f"{r['mean_expired_kb']:.1f} | {r['gate_flips']:.1f} | {r['prb_utilization']*100:.1f}% |"
        )
    # Buffered-target no-VQ RL control & E3.3 HLG-VQ-RL-Buf
    lines.append(
        f"| **`cem_rl_no_vq_buf_train` (10s control)** | {nv['mean_sla_shortfall_mean']:.4f} ± {nv['mean_sla_shortfall_std']:.4f} | "
        f"{nv['all_slas_met_frac_mean']*100:.1f}% | {nv['motion_plc_rate_mean']*100:.2f}% | {nv['vision_sensor_rate_mean']*100:.2f}% | "
        f"{nv['async_event_rate_mean']*100:.2f}% ± {nv['async_event_rate_std']*100:.2f}% | "
        f"{nv['async_worst_ue_mean']*100:.2f}% | {nv['overall_timely_rate_mean']*100:.2f}% | "
        f"{nv['p99_e2e_delay_ms_mean']:.2f} | {nv['mean_expired_kb_mean']:.1f} | {nv['gate_flips_mean']:.1f} | {nv['prb_utilization_mean']*100:.1f}% |"
    )
    r33 = ref["cem_hlg_buf_vq_rl"]
    lines.append(
        f"| **`cem_hlg_buf_vq_rl` (E3.3, 10s)** | {r33['mean_sla_shortfall_mean']:.4f} ± {r33['mean_sla_shortfall_std']:.4f} | "
        f"{r33['all_slas_met_frac_mean']*100:.1f}% | {r33['motion_plc_rate_mean']*100:.2f}% | {r33['vision_sensor_rate_mean']*100:.2f}% | "
        f"{r33['async_event_rate_mean']*100:.2f}% ± {r33['async_event_rate_std']*100:.2f}% | "
        f"{r33['async_worst_ue_mean']*100:.2f}% | {r33['overall_timely_rate_mean']*100:.2f}% | "
        f"{r33['p99_e2e_delay_ms_mean']:.2f} | {r33['mean_expired_kb_mean']:.1f} | {r33['gate_flips_mean']:.1f} | {r33['prb_utilization_mean']*100:.1f}% |"
    )

    lines += [
        "",
        "## 2. Exact Paired Permutation Statistics vs. Buffer-Matched Controls (10 Seeds, `2^10 = 1024`)",
        "",
        "| Comparison | Mean Diff | 95% CI | Student-t | Exact Perm p | Wins |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for label, key, is_pct in (
        ("`E3.3 HLG-VQ-Buf` - `no_vq_buf_train` (Async Rate)", "e33_buf_vs_novq_buf_train_async", True),
        ("`E3.3 HLG-VQ-Buf` - `no_vq_buf_train` (Async W-UE)", "e33_buf_vs_novq_buf_train_wue", True),
        ("`E3.3 HLG-VQ-Buf` - `no_vq_buf_train` (All-Met)", "e33_buf_vs_novq_buf_train_all_met", True),
        ("`E3.3 HLG-VQ-Buf` - `no_vq_buf_train` (SLA Shortfall)", "e33_buf_vs_novq_buf_train_shortfall", False),
        ("`E3.3 HLG-VQ-Buf` - `no_vq_buf_train` (P99 ms)", "e33_buf_vs_novq_buf_train_p99", False),
        ("`E3.3 HLG-VQ-Buf` - `no_vq_buf_train` (Expired KB)", "e33_buf_vs_novq_buf_train_expired_kb", False),
        ("`no_vq_buf_train` - `E3.3 no_vq` (Async Rate)", "novq_buf_train_vs_e33_novq_async", True),
        ("`no_vq_buf_train` - `E3.3 no_vq` (All-Met)", "novq_buf_train_vs_e33_novq_all_met", True),
        (f"`E3.3 HLG-VQ-Buf` - `{best_r}` (Async Rate)", f"e33_buf_vs_{best_r}_async", True),
        (f"`E3.3 HLG-VQ-Buf` - `{best_r}` (Async W-UE)", f"e33_buf_vs_{best_r}_wue", True),
    ):
        st = p[key]
        scale = 100.0 if is_pct else 1.0
        unit = " pp" if is_pct else ""
        lines.append(
            f"| {label} | {st['mean_diff']*scale:+.4f}{unit} | "
            f"[{st['ci95_low']*scale:+.4f}, {st['ci95_high']*scale:+.4f}]{unit} | "
            f"{st['t_stat']:+.2f} | {st['exact_perm_p']:.5f} | {st['wins']}/{st['n']} |"
        )

    lines += [
        "",
        "## 3. Zero-Retraining OOD Comparison vs. Buffer-Matched Controls",
        "",
        f"| OOD Regime | `E3.3 HLG-VQ-Buf` SF (All-Met) / Async | `no_vq_buf_train` SF (All-Met) / Async | `{best_r}` SF (All-Met) / Async | `gate_vq_g4_buf` SF (All-Met) / Async | Δ Async `E3.3 - no_vq_buf` (`p`) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for rg in OOD_REGIMES:
        rv = s["e33_reference_ood"][rg]["cem_hlg_buf_vq_rl"]
        rnv = s["novq_buf_train_ood"][rg]
        rbr = s["buffered_rules_ood"][best_r][rg]
        rg4 = s["buffered_rules_ood"]["gate_vq_g4_buf"][rg]
        pa = s["ood_paired_e33_vs_novq_buf_train"][rg]["async"]
        lines.append(
            f"| `{rg}` | {rv['mean_sla_shortfall_mean']:.4f} ({rv['all_slas_met_frac_mean']*100:.1f}%) / {rv['async_event_rate_mean']*100:.2f}% | "
            f"{rnv['mean_sla_shortfall_mean']:.4f} ({rnv['all_slas_met_frac_mean']*100:.1f}%) / {rnv['async_event_rate_mean']*100:.2f}% | "
            f"{rbr['mean_sla_shortfall']:.4f} ({rbr['all_slas_met_frac']*100:.1f}%) / {rbr['async_event_rate']*100:.2f}% | "
            f"{rg4['mean_sla_shortfall']:.4f} ({rg4['all_slas_met_frac']*100:.1f}%) / {rg4['async_event_rate']*100:.2f}% | "
            f"{pa['mean_diff']*100:+.2f} pp (`p={pa['exact_perm_p']:.4f}`, {pa['wins']}/10) |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage E3.3 Buffer-Matched Attribution Controls")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()
    run_controls(max_workers=args.max_workers)


if __name__ == "__main__":
    main()
