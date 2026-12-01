"""P1-2 Equal-Budget Linear Priority Index & Practical Hybrid CG+EDF Baselines ("Why RL?").

ZERO edits to any of the `83/83` frozen SHA-256 locked files (`v4`, `v4.5`, `v4.6`).
Implements three strong, non-strawman, equal-budget baselines answering the #1 reviewer question
("Could a tuned linear priority index over the same 18 features or a practical 3GPP Hybrid CG+EDF
scheduler match the 225-parameter neural RL policy?"):

  1. `LinearIndexOARCPolicy` (`40` params = `w_u0 (18) + b_u0 (1) + w_u1 (18) + b_u1 (1) + prb_w + w_vq`):
     - Uses the EXACT same 18 causal features (`extract_hlg_causal_features`), bounded utility
       `V_u(t) * tanh(dl / V_u(t))`, TSN-gate phase factor `g_pos`, `OARC-DynV`, `4.30 ms`
       feasibility, and `Lex-BBF` (`r=5`, `r=3`, and raw `r=-1`) as the neural MLP actor!
     - Trained in TWO ways strictly on `TRAIN [0..911]`:
       (a) `train_linear_index_cem`: Primal-Dual CEM-ES (`968` eps, exact match to `v4 CEM-ES`);
       (b) `train_linear_index_cppo`: `CPG-CPPO` (`960` eps, exact match to `v4.6 EC-CPPO`).
  2. `HybridCGStrictTunedEDFPolicy` (`10` params, CEM-ES `968` eps on `TRAIN [0..911]`):
     - Practical industrial 3GPP Configured-Grant Type-1 periodic priority (zero wasted grants on
       causally uncompletable periodic frames) + TSN-gate-aware Tuned EDF/MCS/Starvation dynamic
       grants for async flows (filters out doomed async frames and prioritizes `needs_u0` on U0).
  3. `HybridCGSlackAwareTunedEDFPolicy` (`14` params, CEM-ES `968` eps on `TRAIN [0..911]`):
     - Stronger practical slack-borrowing hybrid: periodic flows get hard CG priority when urgent
       (`needs_u0`, HARQ retx, `rem_ms <= tau_cg`, `Lex-BBF` critical, or link stress), otherwise
       compete via buffered VQ + urgency against Tuned Gate-Aware EDF async flows.
  4. Bit-exact Counterfactual Barrier Override Auditors for BOTH `LinearIndexOARCPolicy` and
     `HybridCGSlackAwareTunedEDFPolicy` (`assert plan_check == plan`).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math
import random
import time
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import CellConfig, MS, PERIOD_NS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.constrained_e2_v4 import _run_regime_episode
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import (
    causal_periodic_feasibility,
    finite_horizon_buffered_miss_budget,
    lex_cbf_tier_for_budget,
)
from r20_6g_tsn.hetero_vq.hlg_vq_rl import (
    _order_slot_pair,
    episode_allowed_miss_budget,
    extract_hlg_causal_features,
)
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import ExactFreedmanCausalCalibrator, OARCv3Config
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal, keyed_u01
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    _BU4PickStep,
    _sigmoid,
    _softmax,
    _softplus,
    order_slot_grants_general,
)
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_OARC_DYNV_R3_CFG, C5_STATIC_R5_CFG
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.hetero_vq.stage_e3_1_v4 import StrictPrimalDualConfig, _strict_primal_score
from r20_6g_tsn.hetero_vq.stage_e3_3_v4 import SAFETY_KAPPA
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_U1_DISCOUNT, E3_7_V_MAX
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.hetero_vq.vq_rl import INPUT_DIM
from r20_6g_tsn.std_rl.cmdp_rollout import CMDPTransition, critic16_forward, num_critic16_params
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import CPPOExactCreditR2Config
from r20_6g_tsn.std_rl.cppo_tuned_v46 import (
    _AdamWState,
    _AntiWindupPIDLagrangian,
    _RunningNorm,
    critic16_fused_huber_backward_add,
)
from r20_6g_tsn.std_rl.safe_rl_algos import VAL_PAIRS_12, _select_lex_val
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import V46_EC_CPPO_VQ_CFG


# ---------------------------------------------------------------------------
# 1. 40-Parameter Linear Priority Index Policy (Identical 18 Features + OARC-DynV Frontend)
# ---------------------------------------------------------------------------

LIN_IDX_PRB_OFF = 2 * (INPUT_DIM + 1)      # 38
LIN_IDX_VQ_OFF = 2 * (INPUT_DIM + 1) + 1   # 39
LIN_IDX_DIM = 2 * (INPUT_DIM + 1) + 2      # 40


def linear_actor_forward_ue(w: Sequence[float], feat: Sequence[float]) -> Tuple[float, float]:
    """Compute `(dl_u0, dl_u1)` linear priority indices over the exact 18 causal features."""
    s0 = w[INPUT_DIM]
    off1 = INPUT_DIM + 1
    s1 = w[off1 + INPUT_DIM]
    for i in range(INPUT_DIM):
        fi = feat[i]
        s0 += w[i] * fi
        s1 += w[off1 + i] * fi
    return s0, s1


def linear_actor_fused_ppo_step(
    w: Sequence[float],
    elig_feats: Sequence[Sequence[float]],
    picks: Sequence[_BU4PickStep],
    temperature: float,
    adv_n: float,
    clip_eps: float,
    inv_mb: float,
    entropy_coef: float,
    grads: List[float],
    v_max: float = E3_7_V_MAX,
) -> Tuple[float, int]:
    """Exact analytical fused forward + per-pick PPO-Clip + Schulman `k3` KL + backward for `40`-param linear index."""
    prb_raw = w[LIN_IDX_PRB_OFF]
    prb_w = 0.08 * _softplus(prb_raw)
    d_prb_w_d_raw = 0.08 * _sigmoid(prb_raw)
    w_vq = _softplus(w[LIN_IDX_VQ_OFF])
    d_wvq_d_raw = _sigmoid(w[LIN_IDX_VQ_OFF])

    n_elig = len(elig_feats)
    ue_dls = [linear_actor_forward_ue(w, f) for f in elig_feats]
    d_ue_dl = [[0.0, 0.0] for _ in range(n_elig)]
    d_prb_w = 0.0
    d_w_vq = 0.0
    inv_t = 1.0 / temperature
    inv_vmax = 1.0 / v_max
    w_ent = entropy_coef * inv_mb
    kl_k3_sum = 0.0
    n_picks = len(picks)
    any_grad = False

    for pk in picks:
        logits: List[float] = []
        t_vals: List[float] = []
        for u_idx, pos, scale, w_norm, q_g_pos in pk.options:
            diff = ue_dls[u_idx][pos]
            tv = math.tanh(diff * inv_vmax)
            t_vals.append(tv)
            sc = (v_max * tv) * scale - prb_w * w_norm + w_vq * q_g_pos
            logits.append(sc * inv_t)
        logits.append(0.0)
        probs = _softmax(logits)
        new_lp = math.log(max(1e-12, probs[pk.chosen_idx]))
        diff_lp = max(-8.0, min(8.0, new_lp - pk.old_log_prob))
        ratio = math.exp(diff_lp)
        kl_k3_sum += (ratio - 1.0) - diff_lp

        if (adv_n >= 0.0 and ratio <= 1.0 + clip_eps) or (adv_n < 0.0 and ratio >= 1.0 - clip_eps):
            w_lp = ratio * adv_n * inv_mb
        else:
            w_lp = 0.0
        if w_lp == 0.0 and w_ent == 0.0:
            continue
        any_grad = True
        ent_step = -sum(p * math.log(max(1e-12, p)) for p in probs)
        for j, (u_idx, pos, scale, w_norm, q_g_pos) in enumerate(pk.options):
            pj = probs[j]
            dlp_dz = (1.0 if j == pk.chosen_idx else 0.0) - pj
            dent_dz = -pj * (math.log(max(1e-12, pj)) + ent_step)
            d_obj_dsc = (w_lp * dlp_dz + w_ent * dent_dz) * inv_t
            d_base_ddiff = 1.0 - t_vals[j] * t_vals[j]
            d_ue_dl[u_idx][pos] += d_obj_dsc * scale * d_base_ddiff
            d_prb_w -= d_obj_dsc * w_norm
            if q_g_pos != 0.0:
                d_w_vq += d_obj_dsc * q_g_pos

    if not any_grad:
        return kl_k3_sum, n_picks

    grads[LIN_IDX_PRB_OFF] += d_prb_w * d_prb_w_d_raw
    grads[LIN_IDX_VQ_OFF] += d_w_vq * d_wvq_d_raw
    off1 = INPUT_DIM + 1
    for u_idx in range(n_elig):
        g0, g1 = d_ue_dl[u_idx]
        feat = elig_feats[u_idx]
        if g0 != 0.0:
            grads[INPUT_DIM] += g0
            for i in range(INPUT_DIM):
                grads[i] += g0 * feat[i]
        if g1 != 0.0:
            grads[off1 + INPUT_DIM] += g1
            for i in range(INPUT_DIM):
                grads[off1 + i] += g1 * feat[i]
    return kl_k3_sum, n_picks


def _count_next_tscai_generic(cut_ns: int, ledger: HeteroVQLedger, cfg: CellConfig) -> int:
    cut_next = cut_ns + PERIOD_NS
    cnt = 0
    for u in range(cfg.num_ues):
        st = ledger.ues[u]
        if not st.spec.is_periodic or st.phase_anchor_ns is None or cut_next < st.phase_anchor_ns + 400_000:
            continue
        k = (cut_next - 400_000 - st.phase_anchor_ns) // st.spec.period_ns
        rel_k = st.phase_anchor_ns + k * st.spec.period_ns
        if 0 <= rel_k < cfg.episode_duration_ns and cut_ns < rel_k + 400_000 <= cut_next:
            cnt += 1
    return cnt


class LinearIndexOARCPolicy:
    """Equal-feature (`18`-dim), equal-frontend (`OARC-DynV + Lex-BBF`) `40`-param Linear Priority Index."""

    def __init__(
        self,
        weights: Sequence[float],
        name: str = "linear_idx_oarc",
        oarc_cfg: OARCv3Config = C7_OARC_DYNV_R5_CFG,
    ):
        if len(weights) != LIN_IDX_DIM:
            raise ValueError(f"expected {LIN_IDX_DIM} weights, got {len(weights)}")
        self.weights: Tuple[float, ...] = tuple(float(x) for x in weights)
        self.name = name
        self.oarc_cfg = oarc_cfg
        self.v_max = float(oarc_cfg.v_max)
        self.u1_drift_discount = E3_7_U1_DISCOUNT
        self.prb_weight = 0.08 * _softplus(max(-10.0, min(10.0, self.weights[LIN_IDX_PRB_OFF])))
        self.vq_drift_weight = _softplus(max(-10.0, min(10.0, self.weights[LIN_IDX_VQ_OFF])))
        self.calibrator = ExactFreedmanCausalCalibrator(oarc_cfg)

    def reset(self, cfg: CellConfig) -> None:
        self.calibrator.reset(cfg)

    def _pure_select(
        self,
        q_rc: Sequence[float],
        v_t: float,
        r_hard_val: int,
        use_cbf: bool,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> Tuple[List[GrantSpec], bool]:
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return [], False
        oc = self.oarc_cfg
        next_tscai = _count_next_tscai_generic(cut_ns, ledger, cfg)
        g_scale = 4.0 / float(max(1, cfg.channel.max_grants_per_batch))
        n_elig_eff = max(1, int(round(len(elig) * g_scale)))
        next_tscai_eff = int(round(next_tscai * g_scale))
        max_prot_debt = max((q_rc[j] for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla), default=0.0)

        lex_tiers = [0] * cfg.num_ues
        if use_cbf and r_hard_val >= 0:
            for u in range(cfg.num_ues):
                st = ledger.ues[u]
                if st.spec.is_periodic and st.spec.is_protected_sla:
                    lex_tiers[u] = lex_cbf_tier_for_budget(self.calibrator._allowed_budget[u], st.public_missed_periods, r_hard_val)

        any_crit = False
        ue_info: Dict[int, Tuple[float, float, int, int, float, float, bool, int]] = {}
        for u in elig:
            st = ledger.ues[u]
            feat = extract_hlg_causal_features(
                u=u,
                elig_count=n_elig_eff,
                next_tscai_count=next_tscai_eff,
                max_prot_debt=max_prot_debt,
                batch=batch,
                cut_ns=cut_ns,
                ledger=ledger,
                channel=channel,
                cfg=cfg,
                use_vq=True,
                ablation_mode="full",
                starv_scale=2.0,
                prot_gate_k=3.0,
            )
            feat[15] = min(2.5, q_rc[u])
            dl0, dl1 = linear_actor_forward_ue(self.weights, feat)
            est_b, _ = st.estimate()
            m_now = channel.public_mcs(u, batch)
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            if oc.always_430ms and st.spec.is_periodic:
                uncomp, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
            else:
                uncomp = (feat[11] > 0.5) or (feat[13] > 0.5)
                needs_u0 = feat[12] > 0.5
            lyap_u0 = 0.0 if (self.vq_drift_weight <= 0.0 or uncomp or not st.spec.is_protected_sla) else self.vq_drift_weight * q_rc[u]
            ct = 0 if (uncomp or not st.spec.is_protected_sla) else lex_tiers[u]
            if ct > 0:
                any_crit = True
            ue_info[u] = (dl0, dl1, est_b, m_now, rem_ms, lyap_u0, needs_u0, ct)

        chosen: List[GrantSpec] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        inv_vt = 1.0 / v_t
        inv_prb = 1.0 / float(cfg.channel.prbs_per_slot)

        for _ in range(cfg.channel.max_grants_per_batch):
            best_key: Tuple = (0, 0, 0, 0, 0.0, 0, 0.0)
            best_pick: Optional[Tuple[int, int, int]] = None
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u in elig:
                    if u in used:
                        continue
                    dl0, dl1, est_b, m_now, rem_ms, lyap_u0, needs_u0, ct = ue_info[u]
                    w_prb = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w_prb]
                    if cap_b <= 0:
                        continue
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    fin = cap_b >= est_b
                    dl_u = dl0 if pos == 0 else dl1
                    if ledger.ues[u].spec.is_protected_sla and dl_u >= 0.0:
                        base_u = self.v_max * math.tanh(dl_u / self.v_max)
                    else:
                        base_u = v_t * math.tanh(dl_u * inv_vt)
                    gate_ok = not (pos == 1 and needs_u0)
                    g_pos = (1.0 if pos == 0 else (0.0 if needs_u0 else self.u1_drift_discount)) if fin else (1.0 if pos == 1 else 0.85)
                    sc = base_u * (0.35 + 0.65 * frac) - self.prb_weight * (w_prb * inv_prb) + lyap_u0 * g_pos
                    is_crit = 1 if (ct > 0 and gate_ok) else 0
                    if is_crit:
                        key: Tuple = (
                            1,
                            1 if (pos == 0 and needs_u0) else 0,
                            1 if ct == 3 else 0,
                            0,
                            -round(rem_ms, 2),
                            1 if ((pos == 0 and fin) or (pos == 1 and not fin)) else 0,
                            sc + 0.1 * ct,
                        )
                    else:
                        key = (0, 0, 0, 0, 0.0, 0, sc)
                    if key > best_key:
                        best_key = key
                        best_pick = (u, pos, w_prb)
            if best_pick is None:
                break
            u, pos, w_prb = best_pick
            chosen.append((u, pos))
            used.add(u)
            cnt[pos] += 1
            free[pos] -= w_prb

        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        plan = order_slot_grants_general(u0_l, 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            u1_l, 1, batch, ledger, channel, cfg
        )
        return plan, any_crit

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        q_rc, v_t, _, _, _ = self.calibrator.observe_and_update(ledger, cfg)
        plan, _ = self._pure_select(
            q_rc, v_t, self.oarc_cfg.r_min, self.oarc_cfg.r_min >= 0, batch, cut_ns, ledger, channel, cfg
        )
        self.calibrator.commit_observation(plan, ledger)
        return plan


class LinearCounterfactualAuditPolicy(LinearIndexOARCPolicy):
    """Bit-exact counterfactual barrier/DynV override auditor for `LinearIndexOARCPolicy`."""

    def __init__(self, weights: Sequence[float], name: str = "lin_audit", oarc_cfg: OARCv3Config = C7_OARC_DYNV_R5_CFG):
        super().__init__(weights=weights, name=name, oarc_cfg=oarc_cfg)
        self.stats: Dict[str, float] = {}

    def reset(self, cfg: CellConfig) -> None:
        super().reset(cfg)
        self.stats = {
            "non_empty_batches": 0.0,
            "total_grants": 0.0,
            "cbf_crit_active_batches": 0.0,
            "cbf_true_override_batches": 0.0,
            "cbf_ue_set_override_batches": 0.0,
            "cbf_unchanged_grants": 0.0,
            "dynv_active_batches": 0.0,
            "dynv_action_change_batches": 0.0,
            "v_t_sum": 0.0,
        }

    def select_grants(self, batch: int, cut_ns: int, ledger: HeteroVQLedger, channel: InFCorrelatedChannel, cfg: CellConfig) -> List[GrantSpec]:
        q_rc, v_t, _, _, _ = self.calibrator.observe_and_update(ledger, cfg)
        plan, any_crit = self._pure_select(q_rc, v_t, self.oarc_cfg.r_min, self.oarc_cfg.r_min >= 0, batch, cut_ns, ledger, channel, cfg)
        self.calibrator.commit_observation(plan, ledger)
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return plan
        plan_nocbf, _ = self._pure_select(q_rc, v_t, -1, False, batch, cut_ns, ledger, channel, cfg)
        plan_nodynv, _ = self._pure_select(q_rc, self.oarc_cfg.v_max, self.oarc_cfg.r_min, self.oarc_cfg.r_min >= 0, batch, cut_ns, ledger, channel, cfg)
        st = self.stats
        st["non_empty_batches"] += 1.0
        st["total_grants"] += float(len(plan))
        st["v_t_sum"] += v_t
        if v_t < self.oarc_cfg.v_max - 0.05:
            st["dynv_active_batches"] += 1.0
        if any_crit:
            st["cbf_crit_active_batches"] += 1.0
        set_act, set_nc, set_nd = set(plan), set(plan_nocbf), set(plan_nodynv)
        if set_act != set_nc:
            st["cbf_true_override_batches"] += 1.0
            if {u for u, _ in plan} != {u for u, _ in plan_nocbf}:
                st["cbf_ue_set_override_batches"] += 1.0
        st["cbf_unchanged_grants"] += float(len(set_act & set_nc))
        if set_act != set_nd:
            st["dynv_action_change_batches"] += 1.0
        return plan

    def summary_rates(self) -> dict:
        st = self.stats
        nb = max(1.0, st["non_empty_batches"])
        ng = max(1.0, st["total_grants"])
        return {
            "cbf_crit_active_frac": st["cbf_crit_active_batches"] / nb,
            "cbf_true_override_frac": st["cbf_true_override_batches"] / nb,
            "cbf_ue_set_override_frac": st["cbf_ue_set_override_batches"] / nb,
            "rl_unchanged_grant_frac": st["cbf_unchanged_grants"] / ng,
            "dynv_active_frac": st["dynv_active_batches"] / nb,
            "dynv_action_change_frac": st["dynv_action_change_batches"] / nb,
            "mean_v_t": st["v_t_sum"] / nb,
        }


# ---------------------------------------------------------------------------
# 2. Equal-Budget Linear Index Trainers: CEM-ES (`968` eps) & CPG-CPPO (`960` eps)
# ---------------------------------------------------------------------------

RAW_TRAIN_OARC_CFG = replace(C5_STATIC_R5_CFG, r_min=-1)


def _eval_generic_val_3reg(pol_factory: Callable[[], object], val_cfg: CellConfig, seed_cfg: SeedSplitConfig, fair_w: float = 0.25):
    pol = pol_factory()
    mets, sfs, asys, wues = [], [], [], []
    for ep, rg in VAL_PAIRS_12:
        cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
        if rg == "drift_surge_inf":
            cm, cc = build_v4_drift_surge_episode("train", ep, val_cfg)
        r = run_episode("train", ep, val_cfg, pol, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
        mets.append(1.0 if r.all_protected_slas_met else 0.0)
        sfs.append(r.sla_shortfall_sum)
        asys.append(r.class_timely_rate["async_event"])
        wues.append(r.class_worst_ue_rate["async_event"])
    n = float(len(mets))
    m_met, m_sf, m_asy, m_wue = sum(mets) / n, sum(sfs) / n, sum(asys) / n, sum(wues) / n
    return m_met, m_sf, m_asy, m_wue, m_asy + fair_w * m_wue


def train_linear_index_cem(
    seed: int,
    pcfg: StrictPrimalDualConfig = StrictPrimalDualConfig(),
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
) -> Tuple[List[float], dict]:
    """Train 1 seed of `40`-param `LinearIndexOARCPolicy` via Primal-Dual CEM-ES (`968` eps on `TRAIN [0..911]`)."""
    t0 = time.perf_counter()
    dim = LIN_IDX_DIM
    ns = f"p1_linidx_cem_s{seed}"
    train_cfg = make_v4_cell_config(episode_duration_ns=pcfg.train_episode_ms * MS)
    val_cfg = make_v4_cell_config(episode_duration_ns=pcfg.val_episode_ms * MS)

    mean = [0.08 * keyed_normal(ns, 0, "init", d) for d in range(dim)]
    mean[INPUT_DIM] = 0.30
    mean[2 * INPUT_DIM + 1] = 0.15
    mean[LIN_IDX_PRB_OFF] = 0.0
    mean[LIN_IDX_VQ_OFF] = 1.45
    sigma = [pcfg.init_sigma] * dim
    lam_sla = pcfg.lambda_init
    lam_met = pcfg.lam_met_init

    n_elite = max(2, int(round(pcfg.pop_size * pcfg.elite_frac)))
    half_pop = pcfg.pop_size // 2
    val_gens = {15, 19, 21, 23, 25, pcfg.generations - 1}
    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    train_eps = 0
    val_eps = 0

    for gen in range(pcfg.generations):
        ep0 = (gen * 2) % 900
        ep1 = (gen * 2 + 1) % 900
        rg0 = "nominal_inf" if (gen % 3 != 2) else "harsh_clutter_inf"
        rg1 = "harsh_clutter_inf" if (gen % 2 == 0) else "drift_surge_inf"
        gen_tasks = ((ep0, rg0), (ep1, rg1))

        cands: List[List[float]] = []
        for p_idx in range(half_pop):
            eps_vec = [keyed_normal(ns, gen + 1, p_idx, d) for d in range(dim)]
            cands.append([mean[d] + sigma[d] * eps_vec[d] for d in range(dim)])
            cands.append([mean[d] - sigma[d] * eps_vec[d] for d in range(dim)])

        scored: List[Tuple[float, float, float, float, List[float]]] = []
        for cand in cands:
            pol = LinearIndexOARCPolicy(cand, "cand", RAW_TRAIN_OARC_CFG)
            objs, sfs, misses, asys = [], [], [], []
            for ep_id, rg in gen_tasks:
                r = _run_regime_episode("train", ep_id, rg, train_cfg, pol, seed_cfg)  # type: ignore[arg-type]
                train_eps += 1
                objs.append(_strict_primal_score(r, lam_sla, lam_met, pcfg))
                sfs.append(r.sla_shortfall_sum)
                misses.append(0.0 if r.all_protected_slas_met else 1.0)
                asys.append(r.class_timely_rate["async_event"])
            scored.append((sum(objs) / len(objs), sum(sfs) / len(sfs), sum(misses) / len(misses), sum(asys) / len(asys), cand))

        scored.sort(key=lambda x: -x[0])
        elites = scored[:n_elite]
        new_mean = [sum(e[4][d] for e in elites) / float(n_elite) for d in range(dim)]
        for d in range(dim):
            var_d = sum((e[4][d] - new_mean[d]) ** 2 for e in elites) / float(n_elite)
            sigma[d] = 0.68 * sigma[d] + 0.32 * max(pcfg.min_sigma, math.sqrt(var_d + 1e-6))
            mean[d] = (1.0 - pcfg.lr_mean) * mean[d] + pcfg.lr_mean * new_mean[d]

        elite_sf = sum(e[1] for e in elites) / float(n_elite)
        elite_miss = sum(e[2] for e in elites) / float(n_elite)
        lam_sla = max(pcfg.lambda_min, min(pcfg.lambda_max, lam_sla + pcfg.lambda_lr * (elite_sf - pcfg.sla_tol)))
        lam_met = max(pcfg.lam_met_min, min(pcfg.lam_met_max, lam_met + pcfg.lam_met_lr * (elite_miss - pcfg.miss_tol)))

        if gen in val_gens:
            m_met, m_sf, m_asy, m_wue, obj = _eval_generic_val_3reg(
                lambda m=list(mean): LinearIndexOARCPolicy(m, "val_lin", RAW_TRAIN_OARC_CFG), val_cfg, seed_cfg, 0.25
            )
            val_eps += len(VAL_PAIRS_12)
            val_records.append((m_met, m_sf, m_asy, m_wue, obj, gen, list(mean)))

    tier, best = _select_lex_val(val_records)
    best_w = best[6]
    meta = {
        "seed": seed,
        "algo": f"linear_idx_cem_{train_eps + val_eps}ep",
        "params": dim,
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "total_episodes": train_eps + val_eps,
        "selection_tier": tier,
        "selected_iter": best[5],
        "train_val_all_met": round(best[0], 4),
        "train_val_sf": round(best[1], 6),
        "train_val_async": round(best[2], 5),
        "train_val_wue": round(best[3], 5),
        "learned_w_vq": round(_softplus(best_w[LIN_IDX_VQ_OFF]), 4),
        "learned_prb_w": round(0.08 * _softplus(best_w[LIN_IDX_PRB_OFF]), 5),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    return best_w, meta


class _LinearExactCreditCollector:
    """Exact `CPG-Credit` rollout collector for `40`-param `LinearIndexOARCPolicy`."""

    name = "p1_linear_exact_credit_collector"

    def __init__(
        self,
        weights: Sequence[float],
        temperature: float,
        rng_ns: str,
        rng_ep_tag: int,
        v_max: float = E3_7_V_MAX,
        safety_kappa: float = SAFETY_KAPPA,
        fair_boost: float = 0.70,
        miss_cost_weight: float = 1.40,
        pos_drift_weight: float = 0.08,
        q_level_weight: float = 0.015,
    ):
        self.weights = list(weights)
        self.temperature = float(temperature)
        self.rng_ns = rng_ns
        self.rng_ep_tag = int(rng_ep_tag)
        self.v_max = float(v_max)
        self.safety_kappa = float(safety_kappa)
        self.fair_boost = float(fair_boost)
        self.miss_cost_weight = float(miss_cost_weight)
        self.pos_drift_weight = float(pos_drift_weight)
        self.q_level_weight = float(q_level_weight)
        self.prb_w = 0.08 * _softplus(self.weights[LIN_IDX_PRB_OFF])
        self.w_vq = _softplus(self.weights[LIN_IDX_VQ_OFF])
        self.transitions: List[CMDPTransition] = []

        self._hooked_ledger_id = -1
        self._buf_q: List[float] = []
        self._prev_q_sq_sum = 0.0
        self._last_comp: List[int] = []
        self._last_miss: List[int] = []
        self._eps_buf: List[float] = []
        self._allowed_budget: List[int] = []
        self._async_timely_cnt: List[int] = []
        self._async_total_cnt: List[int] = []
        self._last_async_grant_t: List[int] = []
        self._prot_skip_hist: List[Deque[int]] = []
        self._unattributed_async_rew = 0.0

    def reset(self, cfg: CellConfig) -> None:
        self.transitions = []
        self._hooked_ledger_id = -1
        n = cfg.num_ues
        self._buf_q = [0.0] * n
        self._prev_q_sq_sum = 0.0
        self._last_comp = [0] * n
        self._last_miss = [0] * n
        self._eps_buf = [0.0] * n
        self._allowed_budget = [1] * n
        self._async_timely_cnt = [0] * n
        self._async_total_cnt = [0] * n
        self._last_async_grant_t = [-1] * n
        self._prot_skip_hist = [deque(maxlen=3) for _ in range(n)]
        self._unattributed_async_rew = 0.0
        for u in range(n):
            spec = cfg.class_of_ue(u)
            if spec.is_periodic and spec.is_protected_sla:
                self._eps_buf[u] = finite_horizon_buffered_miss_budget(spec.sla_target_timely, spec.period_ns, self.safety_kappa, 5_000 * MS)
                self._allowed_budget[u] = max(1, episode_allowed_miss_budget(spec.sla_target_timely, spec.period_ns, cfg.episode_duration_ns))

    def _attach_nwtt_observer(self, ledger: HeteroVQLedger, cfg: CellConfig) -> None:
        if id(ledger) == self._hooked_ledger_id:
            return
        self._hooked_ledger_id = id(ledger)
        async_ues = [u for u in range(cfg.num_ues) if not ledger.ues[u].spec.is_periodic]
        for u in async_ues:
            st = ledger.ues[u]
            orig_fn: Callable = st.observe_nwtt_egress

            def _make_wrapped(ue_id: int, st_ref, fn_ref):
                def _wrapped(seq_in_ue: int, num_packets: int, egress_end_ns: int, due_ns: int) -> None:
                    key = (ue_id, seq_in_ue)
                    prev_cnt = st_ref.msg_pkt_done_counts.get(key, 0)
                    fn_ref(seq_in_ue, num_packets, egress_end_ns, due_ns)
                    if prev_cnt + 1 >= num_packets:
                        self._async_total_cnt[ue_id] += 1
                        if egress_end_ns <= due_ns:
                            rates = [(self._async_timely_cnt[j] + 1.0) / float(self._async_total_cnt[j] + 1.5) for j in async_ues]
                            mean_r = sum(rates) / float(max(1, len(rates)))
                            u_r = (self._async_timely_cnt[ue_id] + 1.0) / float(self._async_total_cnt[ue_id] + 1.5)
                            lag = max(0.0, mean_r - u_r)
                            self._async_timely_cnt[ue_id] += 1
                            rew_val = 1.0 + self.fair_boost * (3.0 * lag + 0.20 * min(3.0, st_ref.vq_starvation))
                            t_grant = self._last_async_grant_t[ue_id]
                            if 0 <= t_grant < len(self.transitions):
                                self.transitions[t_grant].step_reward += rew_val
                            else:
                                self._unattributed_async_rew += rew_val
                return _wrapped

            st.observe_nwtt_egress = _make_wrapped(u, st, orig_fn)  # type: ignore[method-assign]

    def _sync_vq_and_attribute_cost(self, ledger: HeteroVQLedger, cfg: CellConfig) -> List[float]:
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                continue
            dc = st.public_completed_periods - self._last_comp[u]
            dm = st.public_missed_periods - self._last_miss[u]
            if dc > 0 or dm > 0:
                self._buf_q[u] = max(0.0, self._buf_q[u] + float(dm) - self._eps_buf[u] * float(dc))
                self._last_comp[u] = st.public_completed_periods
                self._last_miss[u] = st.public_missed_periods
                if dm > 0 and self.transitions:
                    mc = self.miss_cost_weight * (float(dm) / float(self._allowed_budget[u]))
                    hist = list(self._prot_skip_hist[u])
                    if hist:
                        raw_w = [0.50, 0.30, 0.20][: len(hist)]
                        w_sum = sum(raw_w)
                        for t_idx, w in zip(reversed(hist), raw_w):
                            if 0 <= t_idx < len(self.transitions):
                                self.transitions[t_idx].step_cost += mc * (w / w_sum)
                    else:
                        self.transitions[-1].step_cost += mc
                    self._prot_skip_hist[u].clear()
        cur_q_sq = 0.5 * sum(self._buf_q[u] * self._buf_q[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla)
        pos_drift = max(0.0, cur_q_sq - self._prev_q_sq_sum)
        self._prev_q_sq_sum = cur_q_sq
        drift_c = self.pos_drift_weight * pos_drift + self.q_level_weight * sum(
            self._buf_q[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla
        )
        if self.transitions and drift_c > 0.0:
            self.transitions[-1].step_cost += drift_c
        return self._buf_q

    def select_grants(self, batch: int, cut_ns: int, ledger: HeteroVQLedger, channel: InFCorrelatedChannel, cfg: CellConfig) -> List[GrantSpec]:
        self._attach_nwtt_observer(ledger, cfg)
        q_vec = self._sync_vq_and_attribute_cost(ledger, cfg)
        if self._unattributed_async_rew > 0.0 and self.transitions:
            self.transitions[-1].step_reward += self._unattributed_async_rew
            self._unattributed_async_rew = 0.0
        if batch > 0 and (batch % 100 == 0) and self.transitions:
            async_ues = [u for u in range(cfg.num_ues) if not ledger.ues[u].spec.is_periodic]
            rates = [self._async_timely_cnt[u] / float(self._async_total_cnt[u]) for u in async_ues if self._async_total_cnt[u] > 0]
            if rates:
                self.transitions[-1].step_reward += 0.60 * min(rates)

        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        next_tscai = _count_next_tscai_generic(cut_ns, ledger, cfg)
        n_elig = len(elig)
        plc_qs = [q_vec[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.name == "motion_plc"]
        vis_qs = [q_vec[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.name == "vision_sensor"]
        max_q = max(plc_qs + vis_qs, default=0.0)

        elig_feats: List[List[float]] = []
        ue_dls: List[Tuple[float, float]] = []
        ue_meta: List[Tuple[int, int, int, bool, bool, float]] = []
        for u in elig:
            f = extract_hlg_causal_features(u, n_elig, next_tscai, max_q, batch, cut_ns, ledger, channel, cfg, True, "full", 2.0, 3.0)
            f[15] = min(2.5, q_vec[u])
            elig_feats.append(f)
            ue_dls.append(linear_actor_forward_ue(self.weights, f))
            st = ledger.ues[u]
            est_b, _ = st.estimate()
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            if st.spec.is_periodic:
                uncomp, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
            else:
                uncomp = (f[11] > 0.5) or (f[13] > 0.5)
                needs_u0 = f[12] > 0.5
            ue_meta.append((u, est_b, channel.public_mcs(u, batch), uncomp, needs_u0, rem_ms))

        plc_e = [m for m in ue_meta if ledger.ues[m[0]].spec.name == "motion_plc"]
        vis_e = [m for m in ue_meta if ledger.ues[m[0]].spec.name == "vision_sensor"]
        asy_e = [m for m in ue_meta if ledger.ues[m[0]].spec.name == "async_event"]
        mcs_vals = [m[2] for m in ue_meta]
        plc_bud_rem = min(
            (max(0, self._allowed_budget[u] - ledger.ues[u].public_missed_periods) / float(self._allowed_budget[u])
             for u in range(cfg.num_ues) if ledger.ues[u].spec.name == "motion_plc"),
            default=1.0,
        )
        vis_bud_rem = min(
            (max(0, self._allowed_budget[u] - ledger.ues[u].public_missed_periods) / float(self._allowed_budget[u])
             for u in range(cfg.num_ues) if ledger.ues[u].spec.name == "vision_sensor"),
            default=1.0,
        )
        asy_starvs = [ledger.ues[u].vq_starvation for u in range(cfg.num_ues) if not ledger.ues[u].spec.is_periodic]
        critic_feat = [
            len(plc_e) / 4.0, len(vis_e) / 4.0, len(asy_e) / 8.0,
            (sum(mcs_vals) / float(n_elig) - 5.0) / 11.0, (min(mcs_vals) - 5.0) / 11.0,
            min(3.0, max(plc_qs, default=0.0)) / 3.0, min(3.0, max(vis_qs, default=0.0)) / 3.0,
            min(6.0, sum(plc_qs) + sum(vis_qs)) / 6.0, plc_bud_rem, vis_bud_rem,
            min(1.5, min((m[5] for m in plc_e), default=20.0) / 20.0),
            min(1.5, min((m[5] for m in vis_e), default=30.0) / 30.0),
            min(1.5, min((m[5] for m in asy_e), default=20.0) / 20.0),
            min(3.0, max(asy_starvs, default=0.0)) / 3.0, next_tscai / 4.0, batch / float(max(1, cfg.total_batches)),
        ]

        chosen: List[GrantSpec] = []
        used_idx: set[int] = set()
        granted_ues: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        picks: List[_BU4PickStep] = []
        inv_t = 1.0 / self.temperature
        inv_vmax = 1.0 / self.v_max
        prb_pen_step = 0.0
        wasted_pen_step = 0.0

        for step_k in range(cfg.channel.max_grants_per_batch):
            opts: List[Tuple[int, int, float, float, float]] = []
            logits: List[float] = []
            w_list: List[int] = []
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u_idx in range(n_elig):
                    if u_idx in used_idx:
                        continue
                    u, est_b, m_now, uncomp, needs_u0, _ = ue_meta[u_idx]
                    w_prb = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w_prb]
                    if cap_b <= 0:
                        continue
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    scale = 0.35 + 0.65 * frac
                    w_norm = w_prb / float(cfg.channel.prbs_per_slot)
                    fin = cap_b >= est_b
                    if ledger.ues[u].spec.is_protected_sla and not uncomp:
                        g_pos = (1.0 if pos == 0 else (0.0 if needs_u0 else E3_7_U1_DISCOUNT)) if fin else (1.0 if pos == 1 else 0.85)
                        q_g_pos = q_vec[u] * g_pos
                    else:
                        q_g_pos = 0.0
                    diff = ue_dls[u_idx][pos]
                    base_u = self.v_max * math.tanh(diff * inv_vmax)
                    sc = base_u * scale - self.prb_w * w_norm + self.w_vq * q_g_pos
                    opts.append((u_idx, pos, scale, w_norm, q_g_pos))
                    logits.append(sc * inv_t)
                    w_list.append(w_prb)
            if not opts:
                break
            logits.append(0.0)
            probs = _softmax(logits)
            u_rand = keyed_u01(self.rng_ns, self.rng_ep_tag, batch, step_k)
            cdf = 0.0
            chosen_idx = len(opts)
            for j, pj in enumerate(probs):
                cdf += pj
                if u_rand <= cdf:
                    chosen_idx = j
                    break
            picks.append(_BU4PickStep(options=opts, chosen_idx=chosen_idx, old_log_prob=math.log(max(1e-12, probs[chosen_idx]))))
            if chosen_idx == len(opts):
                break
            u_idx, pos, _, w_norm, _ = opts[chosen_idx]
            u, est_b, m_now, uncomp, needs_u0, rem_ms = ue_meta[u_idx]
            w_prb = w_list[chosen_idx]
            chosen.append((u, pos))
            used_idx.add(u_idx)
            granted_ues.add(u)
            cnt[pos] += 1
            free[pos] -= w_prb
            prb_pen_step += 0.012 * w_norm
            cap_b = channel.width_table(m_now)[w_prb]
            if ledger.ues[u].spec.is_periodic:
                if uncomp or (pos == 1 and needs_u0):
                    wasted_pen_step += 0.15
            else:
                if cap_b >= est_b and rem_ms < (4.65 if pos == 0 else 9.65):
                    wasted_pen_step += 0.15

        if picks:
            t_idx = len(self.transitions)
            self.transitions.append(
                CMDPTransition(batch=batch, elig_feats=elig_feats, critic_feat=critic_feat, picks=picks,
                               step_reward=-prb_pen_step - wasted_pen_step, step_cost=0.0)
            )
            for u in granted_ues:
                if not ledger.ues[u].spec.is_periodic:
                    self._last_async_grant_t[u] = t_idx
            for u, _, _, uncomp, _, _ in ue_meta:
                if ledger.ues[u].spec.is_periodic and ledger.ues[u].spec.is_protected_sla and not uncomp and u not in granted_ues:
                    self._prot_skip_hist[u].append(t_idx)

        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        return _order_slot_pair(u0_l, 0, batch, ledger, channel, cfg) + _order_slot_pair(u1_l, 1, batch, ledger, channel, cfg)


def train_linear_index_cppo(
    seed: int,
    cfg: CPPOExactCreditR2Config = V46_EC_CPPO_VQ_CFG,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
) -> Tuple[List[float], dict]:
    """Train 1 seed of `40`-param `LinearIndexOARCPolicy` via `CPG-CPPO` (`960` eps exact on `TRAIN [0..911]`)."""
    t0 = time.perf_counter()
    dim_a = LIN_IDX_DIM
    dim_c = num_critic16_params()
    ns = f"p1_linidx_cppo_s{seed}"

    w = [0.08 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
    w[INPUT_DIM] = 0.30
    w[2 * INPUT_DIM + 1] = 0.15
    w[LIN_IDX_PRB_OFF] = 0.0
    w[LIN_IDX_VQ_OFF] = 1.55
    phi_r = [0.05 * keyed_normal(ns, 0, "cr", d) for d in range(dim_c)]
    phi_c = [0.05 * keyed_normal(ns, 0, "cc", d) for d in range(dim_c)]

    opt_a = _AdamWState(dim_a, lr=cfg.actor_lr_init, weight_decay=0.0)
    opt_r = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    opt_c = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    pid = _AntiWindupPIDLagrangian(cfg.lam_init, cfg.kp, cfg.ki, cfg.kd, cfg.lam_min, cfg.lam_max, cfg.err_ema_beta, cfg.safe_integral_decay)
    norm_r = _RunningNorm(std_floor=1.0)
    norm_c = _RunningNorm(std_floor=0.20)

    train_cfg = make_v4_cell_config(episode_duration_ns=cfg.train_episode_ms * MS)
    val_cfg = make_v4_cell_config(episode_duration_ns=cfg.val_episode_ms * MS)
    val_start = max(8, int(0.35 * cfg.iterations))
    val_iters = {int(round(val_start + i * (cfg.iterations - 1 - val_start) / float(cfg.n_val_evals - 1))) for i in range(cfg.n_val_evals)}
    val_iters.add(cfg.iterations - 1)

    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    rng = random.Random(20261131 + seed * 997 + cfg.iterations)
    train_eps = 0
    val_eps = 0
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")

    for it in range(cfg.iterations):
        frac = it / float(max(1, cfg.iterations - 1))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * frac))
        temp = cfg.temp_final + (cfg.temp_init - cfg.temp_final) * cos_f
        opt_a.lr = cfg.actor_lr_final + (cfg.actor_lr_init - cfg.actor_lr_final) * cos_f

        rollout_items: List[Tuple[CMDPTransition, float, float, float, float]] = []
        ep_sfs, ep_mets, batch_ret_r, batch_ret_c = [], [], [], []
        for k in range(cfg.episodes_per_iter):
            ep_id = (seed * 67 + it * cfg.episodes_per_iter + k) % 900
            rg = regimes[k % 3]
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, train_cfg)
            coll = _LinearExactCreditCollector(w, temp, ns, it * 32 + k + 1, miss_cost_weight=cfg.miss_cost_weight,
                                               pos_drift_weight=cfg.pos_drift_weight, q_level_weight=cfg.q_level_weight)
            res = run_episode("train", ep_id, train_cfg, coll, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            train_eps += 1
            ep_sfs.append(res.sla_shortfall_sum)
            ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)
            trs = coll.transitions
            if not trs:
                continue
            trs[-1].step_reward += coll._unattributed_async_rew + 4.0 * res.class_timely_rate["async_event"] + 4.0 * cfg.fair_weight * res.class_worst_ue_rate["async_event"]
            trs[-1].step_cost += 6.0 * res.sla_shortfall_sum + 0.60 * (0.0 if res.all_protected_slas_met else 1.0)
            T = len(trs)
            vr = [norm_r.denormalize(critic16_forward(phi_r, tr.critic_feat)[1]) for tr in trs]
            vc = [norm_c.denormalize(critic16_forward(phi_c, tr.critic_feat)[1]) for tr in trs]
            adv_r, ret_r, adv_c, ret_c = [0.0] * T, [0.0] * T, [0.0] * T, [0.0] * T
            gr = gc = 0.0
            for t in range(T - 1, -1, -1):
                vr_nxt = 0.0 if t == T - 1 else vr[t + 1]
                vc_nxt = 0.0 if t == T - 1 else vc[t + 1]
                gr = (trs[t].step_reward + cfg.gamma * vr_nxt - vr[t]) + cfg.gamma * cfg.gae_lambda * gr
                gc = (trs[t].step_cost + cfg.gamma * vc_nxt - vc[t]) + cfg.gamma * cfg.gae_lambda * gc
                adv_r[t], ret_r[t] = gr, gr + vr[t]
                adv_c[t], ret_c[t] = gc, gc + vc[t]
            batch_ret_r.extend(ret_r)
            batch_ret_c.extend(ret_c)
            for t in range(T):
                rollout_items.append((trs[t], adv_r[t], ret_r[t], adv_c[t], ret_c[t]))

        if rollout_items:
            norm_r.update_batch(batch_ret_r)
            norm_c.update_batch(batch_ret_c)
            ar_vals = [x[1] for x in rollout_items]
            ac_vals = [x[3] for x in rollout_items]
            n_tot = float(len(rollout_items))
            mr = sum(ar_vals) / n_tot
            sr = math.sqrt(sum((v - mr) ** 2 for v in ar_vals) / n_tot + 1e-8)
            mc = sum(ac_vals) / n_tot
            sc_eff = max(math.sqrt(sum((v - mc) ** 2 for v in ac_vals) / n_tot + 1e-8), cfg.cost_adv_std_floor)
            lam_now = pid.lam
            inv_denom = 1.0 / (1.0 + lam_now)
            comb = [(((ar - mr) / sr) - lam_now * ((ac - mc) / sc_eff)) * inv_denom for ar, ac in zip(ar_vals, ac_vals)]
            mca = sum(comb) / n_tot
            sca = math.sqrt(sum((v - mca) ** 2 for v in comb) / n_tot + 1e-8)
            dataset = [(rollout_items[i][0], (comb[i] - mca) / sca, norm_r.normalize(rollout_items[i][2]), norm_c.normalize(rollout_items[i][4])) for i in range(len(rollout_items))]
            mb_size = max(48, len(dataset) // cfg.n_minibatches)
            kl_stop = False
            for _ in range(cfg.ppo_epochs):
                if kl_stop:
                    break
                rng.shuffle(dataset)
                for start in range(0, len(dataset), mb_size):
                    mb = dataset[start : start + mb_size]
                    if len(mb) < 24:
                        continue
                    inv_mb = 1.0 / float(len(mb))
                    g_a, g_r, g_c = [0.0] * dim_a, [0.0] * dim_c, [0.0] * dim_c
                    kl_sum, kl_cnt = 0.0, 0
                    for tr, adv_n, rr_norm, rc_norm in mb:
                        ks, kn = linear_actor_fused_ppo_step(w, tr.elig_feats, tr.picks, temp, adv_n, cfg.clip_eps, inv_mb, cfg.entropy_coef, g_a, v_max=E3_7_V_MAX)
                        kl_sum += ks
                        kl_cnt += kn
                        critic16_fused_huber_backward_add(phi_r, tr.critic_feat, rr_norm, inv_mb, cfg.huber_delta, g_r)
                        critic16_fused_huber_backward_add(phi_c, tr.critic_feat, rc_norm, inv_mb, cfg.huber_delta, g_c)
                    if (kl_sum / float(max(1, kl_cnt))) > cfg.target_kl_k3:
                        kl_stop = True
                        break
                    opt_a.step(w, g_a, ascent=True, clip_norm=1.2)
                    opt_r.step(phi_r, g_r, ascent=False, clip_norm=2.0)
                    opt_c.step(phi_c, g_c, ascent=False, clip_norm=2.0)

        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        mean_met = sum(ep_mets) / float(max(1, len(ep_mets)))
        pid.update((mean_sf - cfg.cost_tol) + cfg.miss_err_weight * (1.0 - mean_met), strictly_feasible=(mean_met >= 0.999 and mean_sf <= cfg.cost_tol))

        if it in val_iters:
            m_met, m_sf, m_asy, m_wue, obj = _eval_generic_val_3reg(
                lambda ww=list(w): LinearIndexOARCPolicy(ww, "val_lin_ppo", RAW_TRAIN_OARC_CFG), val_cfg, seed_cfg, cfg.fair_weight
            )
            val_eps += len(VAL_PAIRS_12)
            val_records.append((m_met, m_sf, m_asy, m_wue, obj, it, list(w)))

    tier, best = _select_lex_val(val_records)
    best_w = best[6]
    meta = {
        "seed": seed,
        "algo": f"linear_idx_cppo_{train_eps + val_eps}ep",
        "params": dim_a,
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "total_episodes": train_eps + val_eps,
        "selection_tier": tier,
        "selected_iter": best[5],
        "train_val_all_met": round(best[0], 4),
        "train_val_sf": round(best[1], 6),
        "train_val_async": round(best[2], 5),
        "train_val_wue": round(best[3], 5),
        "learned_w_vq": round(_softplus(best_w[LIN_IDX_VQ_OFF]), 4),
        "learned_prb_w": round(0.08 * _softplus(best_w[LIN_IDX_PRB_OFF]), 5),
        "final_pid_lam": round(pid.lam, 4),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    return best_w, meta


# ---------------------------------------------------------------------------
# 3. Practical Industrial Hybrid Baselines: Strict CG + Tuned EDF & Slack-Aware CG + Tuned EDF
# ---------------------------------------------------------------------------

HYBRID_STRICT_DIM = 10
HYBRID_SLACK_DIM = 14


def _score_async_gate_edf(
    params: Sequence[float],
    pos: int,
    rem_ms: float,
    m_now: int,
    m_bar: int,
    est_b: int,
    cap_b: int,
    w_prb: int,
    prbs_per_slot: int,
    starv_gated: float,
) -> float:
    """TSN-gate-aware Tuned EDF + Channel + Starvation index for async_event UEs (10 params).

    Never hard-drops async UEs (because `estimated_remaining_ns` is a lower-bound BSR estimate for
    mixed 15/20 ms deadlines); instead lets tunable weights softly handle U0/U1 gate urgency.
    """
    fin = cap_b >= est_b
    frac = min(1.0, cap_b / float(max(1, est_b)))
    needs_u0 = 1.0 if (fin and 4.65 <= rem_ms < 9.65) else 0.0
    urg_edf = 15.0 / max(4.5, rem_ms)
    mcs_n = (m_now - 5.0) / 11.0
    rel_fade = (m_now - m_bar) / 5.0
    w_norm = w_prb / float(prbs_per_slot)
    sz_norm = min(1.5, est_b / 500.0)
    u0_urg_term = 1.0 if (pos == 0 and needs_u0 > 0.5) else (-1.0 if (pos == 1 and needs_u0 > 0.5) else 0.0)
    u1_slack_term = 1.0 if (pos == 1 and rem_ms >= 9.65) else 0.0
    return (
        params[0]
        + params[1] * urg_edf
        + params[2] * mcs_n
        + params[3] * rel_fade
        + params[4] * starv_gated
        + params[5] * u0_urg_term
        + params[6] * u1_slack_term
        + params[7] * frac
        - _softplus(params[8]) * w_norm
        + params[9] * sz_norm
    )


class HybridCGStrictTunedEDFPolicy:
    """Practical 3GPP CG Type-1 (strict periodic priority) + TSN-Gate-Aware Tuned EDF (async)."""

    def __init__(self, params: Sequence[float], name: str = "hybrid_cg_strict_edf"):
        if len(params) != HYBRID_STRICT_DIM:
            raise ValueError(f"expected {HYBRID_STRICT_DIM} params, got {len(params)}")
        self.params: Tuple[float, ...] = tuple(float(x) for x in params)
        self.name = name

    def reset(self, cfg: CellConfig) -> None:
        pass

    def select_grants(self, batch: int, cut_ns: int, ledger: HeteroVQLedger, channel: InFCorrelatedChannel, cfg: CellConfig) -> List[GrantSpec]:
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []
        cg_prot: List[Tuple[int, int, float, int, bool, bool]] = []
        async_elig: List[int] = []
        for u in elig:
            st = ledger.ues[u]
            est_b, _ = st.estimate()
            if est_b <= 0:
                continue
            if st.spec.is_periodic and st.spec.is_protected_sla:
                uncomp, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
                if uncomp:
                    continue
                m_now = channel.public_mcs(u, batch)
                fin_full = channel.width_table(m_now)[cfg.channel.prbs_per_slot] >= est_b
                rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                is_plc = st.spec.name == "motion_plc"
                is_retx = st.retry_debt_bytes > 0
                prio = 0 if (needs_u0 or (is_plc and is_retx)) else (1 if is_plc else 2)
                cg_prot.append((prio, 0 if is_retx else 1, rem_ms, u, needs_u0, fin_full))
            else:
                async_elig.append(u)

        cg_prot.sort()
        chosen: List[GrantSpec] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]

        for _, _, _, u, needs_u0, fin_full in cg_prot:
            if len(chosen) >= cfg.channel.max_grants_per_batch:
                break
            est_b, _ = ledger.ues[u].estimate()
            m_now = channel.public_mcs(u, batch)
            prefs = (0,) if needs_u0 else ((0, 1) if fin_full else (1, 0))
            for pos in prefs:
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                w_prb = channel.min_width_for_bytes(m_now, est_b, free[pos])
                if w_prb > 0 and channel.width_table(m_now)[w_prb] > 0:
                    chosen.append((u, pos))
                    used.add(u)
                    cnt[pos] += 1
                    free[pos] -= w_prb
                    break

        # Residual grants: greedy TSN-gate-aware Tuned EDF + Channel + Starvation for async UEs
        while len(chosen) < cfg.channel.max_grants_per_batch:
            best_sc = 0.0
            best_pick: Optional[Tuple[int, int, int]] = None
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u in async_elig:
                    if u in used:
                        continue
                    st = ledger.ues[u]
                    est_b, _ = st.estimate()
                    m_now = channel.public_mcs(u, batch)
                    m_bar = channel.public_mean_mcs(u)
                    w_prb = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w_prb]
                    if cap_b <= 0:
                        continue
                    rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                    starv_g = math.tanh(max(0.0, st.vq_starvation) / 2.0)
                    sc = _score_async_gate_edf(self.params, pos, rem_ms, m_now, m_bar, est_b, cap_b, w_prb, cfg.channel.prbs_per_slot, starv_g)
                    if sc is not None and sc > best_sc:
                        best_sc = sc
                        best_pick = (u, pos, w_prb)
            if best_pick is None:
                break
            u, pos, w_prb = best_pick
            chosen.append((u, pos))
            used.add(u)
            cnt[pos] += 1
            free[pos] -= w_prb

        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        return order_slot_grants_general(u0_l, 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            u1_l, 1, batch, ledger, channel, cfg
        )


class HybridCGSlackAwareTunedEDFPolicy:
    """Practical Slack-Aware Hybrid CG + Gate-Aware EDF + Equal `OARC-DynV + Lex-BBF` Frontend (`14` params).

    Params `0..9`: `_score_async_gate_edf` weights.
    Params `10..13`:
      - `10`: PLC CG-preemption urgency threshold `tau_plc in [4.5, 16.0] ms` via sigmoid;
      - `11`: Vision CG-preemption urgency threshold `tau_vis in [9.5, 30.0] ms` via sigmoid;
      - `12`: Relaxed periodic base score `base_prot` (softplus);
      - `13`: Buffered VQ weight `w_vq_prot` (softplus).
    """

    def __init__(
        self,
        params: Sequence[float],
        name: str = "hybrid_cg_slack_edf",
        oarc_cfg: OARCv3Config = C7_OARC_DYNV_R5_CFG,
    ):
        if len(params) != HYBRID_SLACK_DIM:
            raise ValueError(f"expected {HYBRID_SLACK_DIM} params, got {len(params)}")
        self.params: Tuple[float, ...] = tuple(float(x) for x in params)
        self.name = name
        self.oarc_cfg = oarc_cfg
        self.tau_plc_ms = 4.5 + 11.5 * _sigmoid(self.params[10])
        self.tau_vis_ms = 9.5 + 20.5 * _sigmoid(self.params[11])
        self.base_prot = _softplus(self.params[12])
        self.w_vq_prot = _softplus(self.params[13])
        self.calibrator = ExactFreedmanCausalCalibrator(oarc_cfg)

    def reset(self, cfg: CellConfig) -> None:
        self.calibrator.reset(cfg)

    def _pure_select(
        self,
        q_rc: Sequence[float],
        v_t: float,
        r_hard_val: int,
        use_cbf: bool,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> Tuple[List[GrantSpec], bool]:
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return [], False
        max_q = max((q_rc[j] for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla), default=0.0)
        gate_starv = 1.0 / (1.0 + 3.0 * max_q)
        v_scale = v_t / max(1e-6, self.oarc_cfg.v_max)
        any_crit = False

        chosen: List[GrantSpec] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]

        for _ in range(cfg.channel.max_grants_per_batch):
            best_key: Tuple = (0, 0, 0, 0, 0.0, 0, 0.0)
            best_pick: Optional[Tuple[int, int, int]] = None
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u in elig:
                    if u in used:
                        continue
                    st = ledger.ues[u]
                    est_b, _ = st.estimate()
                    if est_b <= 0:
                        continue
                    m_now = channel.public_mcs(u, batch)
                    w_prb = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w_prb]
                    if cap_b <= 0:
                        continue
                    rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                    fin = cap_b >= est_b
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    if st.spec.is_periodic and st.spec.is_protected_sla:
                        uncomp, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
                        if uncomp or (pos == 1 and needs_u0):
                            continue
                        ct = lex_cbf_tier_for_budget(self.calibrator._allowed_budget[u], st.public_missed_periods, r_hard_val) if (use_cbf and r_hard_val >= 0) else 0
                        if ct > 0:
                            any_crit = True
                        is_plc = st.spec.name == "motion_plc"
                        cg_urg = needs_u0 or (st.retry_debt_bytes > 0) or (rem_ms <= (self.tau_plc_ms if is_plc else self.tau_vis_ms))
                        g_pos = (1.0 if pos == 0 else E3_7_U1_DISCOUNT) if fin else (1.0 if pos == 1 else 0.85)
                        sc = (self.base_prot + self.w_vq_prot * q_rc[u]) * g_pos * (0.35 + 0.65 * frac) - 0.05 * (w_prb / float(cfg.channel.prbs_per_slot))
                        if ct > 0:
                            key: Tuple = (2, 1 if (pos == 0 and needs_u0) else 0, 1 if ct == 3 else 0, 0, -round(rem_ms, 2),
                                          1 if ((pos == 0 and fin) or (pos == 1 and not fin)) else 0, sc + 0.1 * ct)
                        elif cg_urg:
                            key = (1, 1 if (pos == 0 and needs_u0) else 0, 1 if st.retry_debt_bytes > 0 else 0, 0, -round(rem_ms, 2),
                                   1 if ((pos == 0 and fin) or (pos == 1 and not fin)) else 0, sc)
                        else:
                            key = (0, 0, 0, 0, 0.0, 0, sc)
                    else:
                        m_bar = channel.public_mean_mcs(u)
                        starv_g = math.tanh(max(0.0, st.vq_starvation) / 2.0) * gate_starv
                        raw_sc = _score_async_gate_edf(self.params, pos, rem_ms, m_now, m_bar, est_b, cap_b, w_prb, cfg.channel.prbs_per_slot, starv_g)
                        if raw_sc is None:
                            continue
                        sc = v_scale * raw_sc
                        key = (0, 0, 0, 0, 0.0, 0, sc)
                    if key > best_key:
                        best_key = key
                        best_pick = (u, pos, w_prb)
            if best_pick is None:
                break
            u, pos, w_prb = best_pick
            chosen.append((u, pos))
            used.add(u)
            cnt[pos] += 1
            free[pos] -= w_prb

        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        plan = order_slot_grants_general(u0_l, 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            u1_l, 1, batch, ledger, channel, cfg
        )
        return plan, any_crit

    def select_grants(self, batch: int, cut_ns: int, ledger: HeteroVQLedger, channel: InFCorrelatedChannel, cfg: CellConfig) -> List[GrantSpec]:
        q_rc, v_t, _, _, _ = self.calibrator.observe_and_update(ledger, cfg)
        plan, _ = self._pure_select(q_rc, v_t, self.oarc_cfg.r_min, self.oarc_cfg.r_min >= 0, batch, cut_ns, ledger, channel, cfg)
        self.calibrator.commit_observation(plan, ledger)
        return plan


class HybridSlackCounterfactualAuditPolicy(HybridCGSlackAwareTunedEDFPolicy):
    """Bit-exact counterfactual barrier/DynV override auditor for `HybridCGSlackAwareTunedEDFPolicy`."""

    def __init__(self, params: Sequence[float], name: str = "hyb_audit", oarc_cfg: OARCv3Config = C7_OARC_DYNV_R5_CFG):
        super().__init__(params=params, name=name, oarc_cfg=oarc_cfg)
        self.stats: Dict[str, float] = {}

    def reset(self, cfg: CellConfig) -> None:
        super().reset(cfg)
        self.stats = {
            "non_empty_batches": 0.0, "total_grants": 0.0, "cbf_crit_active_batches": 0.0,
            "cbf_true_override_batches": 0.0, "cbf_ue_set_override_batches": 0.0,
            "cbf_unchanged_grants": 0.0, "dynv_active_batches": 0.0,
            "dynv_action_change_batches": 0.0, "v_t_sum": 0.0,
        }

    def select_grants(self, batch: int, cut_ns: int, ledger: HeteroVQLedger, channel: InFCorrelatedChannel, cfg: CellConfig) -> List[GrantSpec]:
        q_rc, v_t, _, _, _ = self.calibrator.observe_and_update(ledger, cfg)
        plan, any_crit = self._pure_select(q_rc, v_t, self.oarc_cfg.r_min, self.oarc_cfg.r_min >= 0, batch, cut_ns, ledger, channel, cfg)
        self.calibrator.commit_observation(plan, ledger)
        if not ledger.eligible_ues(batch, set()):
            return plan
        plan_nocbf, _ = self._pure_select(q_rc, v_t, -1, False, batch, cut_ns, ledger, channel, cfg)
        plan_nodynv, _ = self._pure_select(q_rc, self.oarc_cfg.v_max, self.oarc_cfg.r_min, self.oarc_cfg.r_min >= 0, batch, cut_ns, ledger, channel, cfg)
        st = self.stats
        st["non_empty_batches"] += 1.0
        st["total_grants"] += float(len(plan))
        st["v_t_sum"] += v_t
        if v_t < self.oarc_cfg.v_max - 0.05:
            st["dynv_active_batches"] += 1.0
        if any_crit:
            st["cbf_crit_active_batches"] += 1.0
        set_act, set_nc, set_nd = set(plan), set(plan_nocbf), set(plan_nodynv)
        if set_act != set_nc:
            st["cbf_true_override_batches"] += 1.0
            if {u for u, _ in plan} != {u for u, _ in plan_nocbf}:
                st["cbf_ue_set_override_batches"] += 1.0
        st["cbf_unchanged_grants"] += float(len(set_act & set_nc))
        if set_act != set_nd:
            st["dynv_action_change_batches"] += 1.0
        return plan

    def summary_rates(self) -> dict:
        st = self.stats
        nb = max(1.0, st["non_empty_batches"])
        ng = max(1.0, st["total_grants"])
        return {
            "cbf_crit_active_frac": st["cbf_crit_active_batches"] / nb,
            "cbf_true_override_frac": st["cbf_true_override_batches"] / nb,
            "cbf_ue_set_override_frac": st["cbf_ue_set_override_batches"] / nb,
            "rl_unchanged_grant_frac": st["cbf_unchanged_grants"] / ng,
            "dynv_active_frac": st["dynv_active_batches"] / nb,
            "dynv_action_change_frac": st["dynv_action_change_batches"] / nb,
            "mean_v_t": st["v_t_sum"] / nb,
        }


def train_hybrid_cg_edf_cem(
    seed: int,
    variant: str = "slack_aware",
    pcfg: StrictPrimalDualConfig = StrictPrimalDualConfig(),
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
) -> Tuple[List[float], dict]:
    """Train 1 seed of practical Hybrid CG + Tuned Gate-Aware EDF via CEM-ES (`968` eps on `TRAIN [0..911]`)."""
    if variant not in ("strict", "slack_aware"):
        raise ValueError(f"unknown variant={variant!r}")
    t0 = time.perf_counter()
    dim = HYBRID_STRICT_DIM if variant == "strict" else HYBRID_SLACK_DIM
    ns = f"p1_hybrid_{variant}_s{seed}"
    train_cfg = make_v4_cell_config(episode_duration_ns=pcfg.train_episode_ms * MS)
    val_cfg = make_v4_cell_config(episode_duration_ns=pcfg.val_episode_ms * MS)

    # Sensible domain-grounded initialization
    mean = [0.2, 0.8, 0.4, 0.2, 1.0, 1.0, 0.4, 0.8, -1.0, -0.1]
    if variant == "slack_aware":
        mean += [-0.5, -0.5, 0.5, 1.4]
    mean = [mean[d] + 0.15 * keyed_normal(ns, 0, "init", d) for d in range(dim)]
    sigma = [0.55] * dim
    lam_sla = pcfg.lambda_init
    lam_met = pcfg.lam_met_init

    def _make_pol(p: List[float]):
        if variant == "strict":
            return HybridCGStrictTunedEDFPolicy(p, "cand_hyb_strict")
        return HybridCGSlackAwareTunedEDFPolicy(p, "cand_hyb_slack", RAW_TRAIN_OARC_CFG)

    n_elite = max(2, int(round(pcfg.pop_size * pcfg.elite_frac)))
    half_pop = pcfg.pop_size // 2
    val_gens = {15, 19, 21, 23, 25, pcfg.generations - 1}
    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    train_eps = 0
    val_eps = 0

    for gen in range(pcfg.generations):
        ep0 = (gen * 2) % 900
        ep1 = (gen * 2 + 1) % 900
        rg0 = "nominal_inf" if (gen % 3 != 2) else "harsh_clutter_inf"
        rg1 = "harsh_clutter_inf" if (gen % 2 == 0) else "drift_surge_inf"
        gen_tasks = ((ep0, rg0), (ep1, rg1))

        cands: List[List[float]] = []
        for p_idx in range(half_pop):
            eps_vec = [keyed_normal(ns, gen + 1, p_idx, d) for d in range(dim)]
            cands.append([mean[d] + sigma[d] * eps_vec[d] for d in range(dim)])
            cands.append([mean[d] - sigma[d] * eps_vec[d] for d in range(dim)])

        scored: List[Tuple[float, float, float, float, List[float]]] = []
        for cand in cands:
            pol = _make_pol(cand)
            objs, sfs, misses, asys = [], [], [], []
            for ep_id, rg in gen_tasks:
                r = _run_regime_episode("train", ep_id, rg, train_cfg, pol, seed_cfg)  # type: ignore[arg-type]
                train_eps += 1
                objs.append(_strict_primal_score(r, lam_sla, lam_met, pcfg))
                sfs.append(r.sla_shortfall_sum)
                misses.append(0.0 if r.all_protected_slas_met else 1.0)
                asys.append(r.class_timely_rate["async_event"])
            scored.append((sum(objs) / len(objs), sum(sfs) / len(sfs), sum(misses) / len(misses), sum(asys) / len(asys), cand))

        scored.sort(key=lambda x: -x[0])
        elites = scored[:n_elite]
        new_mean = [sum(e[4][d] for e in elites) / float(n_elite) for d in range(dim)]
        for d in range(dim):
            var_d = sum((e[4][d] - new_mean[d]) ** 2 for e in elites) / float(n_elite)
            sigma[d] = 0.68 * sigma[d] + 0.32 * max(pcfg.min_sigma, math.sqrt(var_d + 1e-6))
            mean[d] = (1.0 - pcfg.lr_mean) * mean[d] + pcfg.lr_mean * new_mean[d]

        elite_sf = sum(e[1] for e in elites) / float(n_elite)
        elite_miss = sum(e[2] for e in elites) / float(n_elite)
        lam_sla = max(pcfg.lambda_min, min(pcfg.lambda_max, lam_sla + pcfg.lambda_lr * (elite_sf - pcfg.sla_tol)))
        lam_met = max(pcfg.lam_met_min, min(pcfg.lam_met_max, lam_met + pcfg.lam_met_lr * (elite_miss - pcfg.miss_tol)))

        if gen in val_gens:
            m_met, m_sf, m_asy, m_wue, obj = _eval_generic_val_3reg(
                lambda m=list(mean): _make_pol(m), val_cfg, seed_cfg, 0.25
            )
            val_eps += len(VAL_PAIRS_12)
            val_records.append((m_met, m_sf, m_asy, m_wue, obj, gen, list(mean)))

    tier, best = _select_lex_val(val_records)
    best_p = best[6]
    meta = {
        "seed": seed,
        "algo": f"hybrid_cg_{variant}_edf_{train_eps + val_eps}ep",
        "variant": variant,
        "params": dim,
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "total_episodes": train_eps + val_eps,
        "selection_tier": tier,
        "selected_iter": best[5],
        "train_val_all_met": round(best[0], 4),
        "train_val_sf": round(best[1], 6),
        "train_val_async": round(best[2], 5),
        "train_val_wue": round(best[3], 5),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    return best_p, meta
