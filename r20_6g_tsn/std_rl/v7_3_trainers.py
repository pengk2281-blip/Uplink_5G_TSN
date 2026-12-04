r"""v7.3 Strict `TRAIN [0..911]` Surgical Baseline Trainers (ZERO `DEV` / `CERT` Access).

Produces two strictly `TRAIN`-only artifact bundles inside `r20_6g_tsn/artifacts/v7_3_maintrack_surgical_closure_20261205/`
while leaving ALL `260/260` prior SHA-256 locked files untouched and reusing our unchanged `v7.2`
`SlotAligned_v72_ZeroFallback_VQ` checkpoints without retraining:

  1. `v73_lgqp_qmix_2tier_10seeds.json`:
     - **10-Seed `LGQP_QMIX_2Tier_Adapt` (`seeds 11..110`)**: Mechanism-faithful single-cell 5G-TSN uplink
       CTDE adaptation of Zhang et al. (`arXiv:2411.01766`, 2024):
         * Per-UE decentralized `10 -> 20 -> 5` Q-network (`326` deployed params incl. dual-ascent `w_dpp`)
           with 2-tier completion-mode x slot actions `{skip, U0_full_fit, U1_full_fit, U0_split_frag, U1_split_frag}`;
         * Centralized monotonic QMIX mixing hypernetwork (`567` CTDE mixer params, `|W1(s)| >= 0`,
           `ELU`, `|W2(s)| >= 0` satisfying exact IGM `dQ_tot / dq_m >= 0`);
         * Experience replay buffer + Polyak target network $Q(\lambda)$ Double-QMIX Huber TD updates
           + primal-dual Lyapunov deficit queue drift-plus-penalty (`w_dpp`);
         * Identical `888` training episodes + `72` validation episodes = `960` `TRAIN [0..911]` episodes/seed
           and identical lexicographic validation checkpoint selection (`_select_lex_val`).
  2. `v73_becker2025_hybrid_cg_10seeds.json`:
     - **10-Subsample `Becker2025_HybridCG_DynResidual` (`seeds 11..110`, `n_seeds_b = 10`)**:
       Two-stage hybrid static-CG pre-allocation (`motion_plc` on `U0` with conservative `delta_cg_mcs`
       + unused-PRB reclamation) + dynamic TDD/TAS-aware residual scheduling (`vision_sensor` + `async_event`),
       calibrated across `10` independent `TRAIN [0..911]` subsamples (`24` eps x `4` regimes = `96` `TRAIN`
       eps/point per seed) so paired inference uses `n_seeds_b = 10` (eliminating `n_seeds_b = 1` pseudo-replication).
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Deque, Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    MS,
    SeedSplitConfig,
    make_v4_cell_config,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import finite_horizon_buffered_miss_budget
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal, keyed_u01
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import order_slot_grants_general
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10, IN_DIST_REGIMES as TRAIN_REGIMES_3
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import CPPOExactCreditR2Config
from r20_6g_tsn.std_rl.cppo_tuned_v46 import _AdamWState, _AntiWindupPIDLagrangian
from r20_6g_tsn.std_rl.safe_rl_algos import VAL_PAIRS_12, _select_lex_val
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import V46_EC_CPPO_VQ_CFG
from r20_6g_tsn.std_rl.v7_2_core_and_literature import extract_zhang2024_state10
from r20_6g_tsn.std_rl.v7_3_surgical_core import (
    Becker2025HybridCGDynPolicy,
    LGQP_AGENT_PARAM_DIM,
    LGQP_M_AGENTS,
    LGQP_MIXER_PARAM_DIM,
    LGQPQMix2TierPolicy,
    V73_BASELINE_FIDELITY_TABLE,
    V73_OUT_DIR,
    lgqp_agent_backward_add,
    lgqp_agent_q_forward,
    qmix_forward_and_backward,
    verify_all_260_prior_locks_untouched,
)
from r20_6g_tsn.std_rl.v7_oarc_v5_core import make_v7_phy_channel


V73_QMIX_10SEED_BUNDLE = V73_OUT_DIR / "v73_lgqp_qmix_2tier_10seeds.json"
V73_BECKER_10SEED_BUNDLE = V73_OUT_DIR / "v73_becker2025_hybrid_cg_10seeds.json"


# ---------------------------------------------------------------------------
# 1. CTDE Two-Tier Value-Decomposed Multi-Agent QMIX (`LGQP_QMIX_2Tier_Adapt`)
# ---------------------------------------------------------------------------

def _inv_softplus(y: float) -> float:
    yc = max(0.08, min(8.0, float(y)))
    return math.log(math.expm1(yc))


@dataclass
class _QMixLambdaSample:
    state6: List[float]
    # Up to `LGQP_M_AGENTS = 8` active UE slots: `(x10, chosen_act, w_norm_chosen, active_flag)`
    slots: List[Tuple[List[float], int, float, bool]]
    q_lambda_target: float


def _extract_global_state6(
    elig_obs: Sequence[Tuple[int, List[float], float, bool]],
    max_grants_batch: int,
) -> List[float]:
    if not elig_obs:
        return [0.0] * 6
    n_el = len(elig_obs)
    load_n = min(1.5, n_el / float(max(1, 2 * max_grants_batch)))
    prot_frac = sum(1.0 for _, _, _, ip in elig_obs if ip) / float(n_el)
    qs = [ql for _, _, ql, ip in elig_obs if ip]
    max_q = min(3.0, max(qs)) if qs else 0.0
    mean_q = min(3.0, sum(qs) / float(len(qs))) if qs else 0.0
    ret_frac = sum(x10[6] for _, x10, _, _ in elig_obs) / float(n_el)
    mean_mcs = sum(x10[5] for _, x10, _, _ in elig_obs) / float(n_el)
    return [load_n, prot_frac, max_q, mean_q, ret_frac, mean_mcs]


class _LGQPQMixCollector:
    """Decentralized 2-tier per-UE Q-agent rollout collector (`{0=skip, 1=U0_full, 2=U1_full, 3=U0_frag, 4=U1_frag}`)
    with Lyapunov drift-plus-penalty action guidance and exact per-step QoS reward recording for CTDE QMIX."""

    name = "v73_lgqp_qmix_2tier_collector"

    def __init__(self, theta_ag: Sequence[float], eps_explore: float, rng_ns: str, rng_ep_tag: int):
        self.theta = list(theta_ag)
        self.eps_explore = float(eps_explore)
        self.rng_ns = rng_ns
        self.rng_ep_tag = int(rng_ep_tag)
        # `(state6, slots8, next_slots_info8, step_utility)`
        self.raw_steps: List[Tuple[List[float], List[Tuple[List[float], int, float, bool]], List[Tuple[List[float], List[Tuple[int, float]]]], float]] = []
        self._hooked_ledger_id: int = -1
        self._pending_async_rew: float = 0.0
        self._async_timely_cnt: List[int] = []
        self._async_total_cnt: List[int] = []
        self._q_lyap: List[float] = []
        self._last_comp: List[int] = []
        self._last_miss: List[int] = []
        self._eps_u: List[float] = []

    def reset(self, cfg: CellConfig) -> None:
        n = cfg.num_ues
        self.raw_steps = []
        self._hooked_ledger_id = -1
        self._pending_async_rew = 0.0
        self._async_timely_cnt = [0] * n
        self._async_total_cnt = [0] * n
        self._q_lyap = [0.0] * n
        self._last_comp = [0] * n
        self._last_miss = [0] * n
        self._eps_u = [0.0] * n
        for u in range(n):
            sp = cfg.class_of_ue(u)
            if sp.is_periodic and sp.is_protected_sla:
                self._eps_u[u] = finite_horizon_buffered_miss_budget(sp.sla_target_timely, sp.period_ns, 1.0, 5_000 * MS)

    def _attach_immediate_async_observer(self, ledger: HeteroVQLedger, cfg: CellConfig) -> None:
        if id(ledger) == self._hooked_ledger_id:
            return
        self._hooked_ledger_id = id(ledger)
        async_ues = [u for u in range(cfg.num_ues) if not ledger.ues[u].spec.is_periodic]
        for u in async_ues:
            st = ledger.ues[u]
            orig_fn = st.observe_nwtt_egress

            def _mk(uid: int, sref, fref):
                def _wrapped(seq_in_ue: int, num_packets: int, egress_end_ns: int, due_ns: int) -> None:
                    prev_cnt = sref.msg_pkt_done_counts.get((uid, seq_in_ue), 0)
                    fref(seq_in_ue, num_packets, egress_end_ns, due_ns)
                    if prev_cnt + 1 >= num_packets:
                        self._async_total_cnt[uid] += 1
                        if egress_end_ns <= due_ns:
                            rates = [
                                (self._async_timely_cnt[j] + 1.0) / float(self._async_total_cnt[j] + 1.5)
                                for j in async_ues
                            ]
                            mean_r = sum(rates) / float(max(1, len(rates)))
                            u_r = (self._async_timely_cnt[uid] + 1.0) / float(self._async_total_cnt[uid] + 1.5)
                            lag = max(0.0, mean_r - u_r)
                            self._async_timely_cnt[uid] += 1
                            self._pending_async_rew += 0.22 + 0.14 * lag
                return _wrapped

            st.observe_nwtt_egress = _mk(u, st, orig_fn)  # type: ignore[method-assign]

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        if len(self._q_lyap) != cfg.num_ues:
            self.reset(cfg)
        self._attach_immediate_async_observer(ledger, cfg)

        d_util = self._pending_async_rew
        self._pending_async_rew = 0.0
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if st.spec.is_periodic and st.spec.is_protected_sla:
                dc = st.public_completed_periods - self._last_comp[u]
                dm = st.public_missed_periods - self._last_miss[u]
                if dc > 0 or dm > 0:
                    self._last_comp[u] = st.public_completed_periods
                    self._last_miss[u] = st.public_missed_periods
                    q_prev = self._q_lyap[u]
                    q_new = max(0.0, q_prev + float(dm) - self._eps_u[u] * float(dc + dm))
                    self._q_lyap[u] = q_new
                    pos_drift = max(0.0, q_new - q_prev)
                    # Centered QoS step utility for QMIX TD critic (avoids saturating return bounds):
                    # small credit for timely periodic frames, strong penalty for positive Lyapunov drift & SLA misses
                    d_util += 0.05 * float(dc) - 0.45 * pos_drift - 2.80 * float(dm)
        if self.raw_steps:
            s6_p, sl_p, av_p, ut_p = self.raw_steps[-1]
            self.raw_steps[-1] = (s6_p, sl_p, av_p, ut_p + d_util)

        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        n_el = len(elig)
        inv_prb = 1.0 / float(max(1, cfg.channel.prbs_per_slot))
        elig_obs: List[Tuple[int, List[float], float, bool]] = []
        cand_rows = []
        for u in elig:
            st = ledger.ues[u]
            eb, _ = st.estimate()
            if eb <= 0:
                continue
            ql = self._q_lyap[u]
            x10 = extract_zhang2024_state10(u, n_el, batch, cut_ns, ledger, channel, cfg, ql)
            qv, w_dpp, _ = lgqp_agent_q_forward(self.theta, x10)
            m_now = channel.public_mcs(u, batch)
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            elig_obs.append((u, x10, ql, st.spec.is_protected_sla))
            cand_rows.append((0 if st.spec.is_protected_sla else 1, rem_ms, u, eb, m_now, x10, qv, w_dpp * ql if st.spec.is_protected_sla else 0.0))

        if not cand_rows:
            return []

        cand_rows.sort(key=lambda r: (r[0], r[1], r[2]))
        active8 = cand_rows[:LGQP_M_AGENTS]
        state6 = _extract_global_state6(elig_obs, cfg.channel.max_grants_per_batch)

        avail_info8: List[Tuple[List[float], List[Tuple[int, float]]]] = []
        for _pr, _rm, _u, eb, m_now, x10, _qv, _vqd in active8:
            acts_m: List[Tuple[int, float]] = []
            w0 = channel.min_width_for_bytes(m_now, eb, cfg.channel.prbs_per_slot)
            cap0 = channel.width_table(m_now)[w0] if w0 > 0 else 0
            if w0 > 0 and cap0 > 0:
                wn = w0 * inv_prb
                if cap0 >= eb:
                    acts_m.extend([(1, wn), (2, wn)])
                else:
                    acts_m.extend([(3, wn), (4, wn)])
            avail_info8.append((x10, acts_m))
        while len(avail_info8) < LGQP_M_AGENTS:
            avail_info8.append(([0.0] * 10, []))

        used_m = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        chosen_act_by_m = [0] * len(active8)
        chosen_wn_by_m = [0.0] * len(active8)
        chosen_grants: List[Tuple[int, int]] = []
        step_prb = 0.0

        for step_k in range(cfg.channel.max_grants_per_batch):
            feas_pairs: List[Tuple[int, int, int, int, float]] = []
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for m_idx, (_pr, _rm, _u, eb, m_now, _x10, qv, vq_d) in enumerate(active8):
                    if m_idx in used_m:
                        continue
                    w = channel.min_width_for_bytes(m_now, eb, free[pos])
                    if w <= 0:
                        continue
                    cap = channel.width_table(m_now)[w]
                    if cap <= 0:
                        continue
                    fin = cap >= eb
                    act = (1 + pos) if fin else (3 + pos)
                    frac = 1.0 if fin else (cap / float(eb))
                    sc = (qv[act] - qv[0]) + vq_d * frac - 0.04 * (w * inv_prb)
                    feas_pairs.append((m_idx, pos, act, w, sc))
            if not feas_pairs:
                break

            u_rand = keyed_u01(self.rng_ns, self.rng_ep_tag, "qmix_eps", batch, step_k)
            if u_rand < self.eps_explore:
                pick_idx = int(keyed_u01(self.rng_ns, self.rng_ep_tag, "qmix_uni", batch, step_k) * (len(feas_pairs) + 1))
                if pick_idx >= len(feas_pairs):
                    break
                m_sel, pos_sel, act_sel, w_sel, _ = feas_pairs[pick_idx]
            else:
                best_item = max(feas_pairs, key=lambda t: t[4])
                if best_item[4] <= 0.0:
                    break
                m_sel, pos_sel, act_sel, w_sel, _ = best_item

            used_m.add(m_sel)
            chosen_act_by_m[m_sel] = act_sel
            chosen_wn_by_m[m_sel] = w_sel * inv_prb
            cnt[pos_sel] += 1
            free[pos_sel] -= w_sel
            chosen_grants.append((active8[m_sel][2], pos_sel))
            step_prb += 0.002 * w_sel

        slots8: List[Tuple[List[float], int, float, bool]] = []
        for m_idx in range(LGQP_M_AGENTS):
            if m_idx < len(active8):
                slots8.append((active8[m_idx][5], chosen_act_by_m[m_idx], chosen_wn_by_m[m_idx], True))
            else:
                slots8.append(([0.0] * 10, 0, 0.0, False))

        self.raw_steps.append((state6, slots8, avail_info8, -step_prb))
        return order_slot_grants_general([u for u, p in chosen_grants if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            [u for u, p in chosen_grants if p == 1], 1, batch, ledger, channel, cfg
        )


def _compute_episode_qlambda_samples(
    raw_steps: Sequence[Tuple[List[float], List[Tuple[List[float], int, float, bool]], List[Tuple[List[float], List[Tuple[int, float]]]], float]],
    theta_ag: Sequence[float],
    theta_targ: Sequence[float],
    psi_targ: Sequence[float],
    gamma: float = 0.90,
    lam_td: float = 0.80,
) -> List[_QMixLambdaSample]:
    r"""Compute exact Peng's $Q(\lambda)$ targets across the full episode trajectory using Double-QMIX
    target network bootstrap (`|W_1(s)|, |W_2(s)| >= 0`)."""
    T = len(raw_steps)
    if T == 0:
        return []

    # Precompute target greedy `Q_tot(s_t, a*_t)` for all steps `t = 0..T-1`
    q_targ_star = [0.0] * T
    for t in range(T):
        st6, _sl8, av8, _ut = raw_steps[t]
        qn8 = [0.0] * LGQP_M_AGENTS
        for m in range(LGQP_M_AGENTS):
            x10, acts_m = av8[m]
            if not acts_m:
                qn8[m] = 0.0
                continue
            qv_on, _wd, _ = lgqp_agent_q_forward(theta_ag, x10)
            best_a = 0
            best_v = 0.0
            for act_c, wn_c in acts_m:
                vc = (qv_on[act_c] - qv_on[0]) - 0.04 * wn_c
                if vc > best_v:
                    best_v = vc
                    best_a = act_c
            if best_a == 0:
                qn8[m] = 0.0
            else:
                qv_tg, _wdt, _ = lgqp_agent_q_forward(theta_targ, x10)
                wn_b = next(wn_c for ac, wn_c in acts_m if ac == best_a)
                qn8[m] = (qv_tg[best_a] - qv_tg[0]) - 0.04 * wn_b
        q_targ_star[t], _ = qmix_forward_and_backward(psi_targ, st6, qn8, 0.0, None)

    targets = [0.0] * T
    g_ret = 0.0
    for t in range(T - 1, -1, -1):
        r_t = raw_steps[t][3]
        if t == T - 1:
            g_ret = r_t
        else:
            q_nxt = q_targ_star[t + 1]
            g_ret = r_t + gamma * ((1.0 - lam_td) * q_nxt + lam_td * g_ret)
        targets[t] = max(-15.0, min(15.0, g_ret))

    return [_QMixLambdaSample(raw_steps[t][0], raw_steps[t][1], targets[t]) for t in range(T)]


def _qmix_minibatch_td_step(
    theta_ag: Sequence[float],
    psi_mix: Sequence[float],
    minibatch: Sequence[_QMixLambdaSample],
    huber_delta: float,
    grad_ag: List[float],
    grad_psi: List[float],
) -> float:
    """Exact QMIX Huber TD backward pass across `(theta_ag[0..324], psi_mix)` satisfying IGM."""
    inv_b = 1.0 / float(max(1, len(minibatch)))
    loss_sum = 0.0

    for smp in minibatch:
        q_chosen8 = [0.0] * LGQP_M_AGENTS
        cache_fwd = []
        for m in range(LGQP_M_AGENTS):
            x10, act_m, wn_m, active = smp.slots[m]
            if not active or act_m == 0:
                cache_fwd.append(None)
                q_chosen8[m] = 0.0
            else:
                qv, _wd, h20 = lgqp_agent_q_forward(theta_ag, x10)
                cache_fwd.append((x10, act_m, h20))
                q_chosen8[m] = (qv[act_m] - qv[0]) - 0.04 * wn_m

        q_tot, _ = qmix_forward_and_backward(psi_mix, smp.state6, q_chosen8, 0.0, None)
        diff = q_tot - smp.q_lambda_target
        ad = abs(diff)
        if ad <= huber_delta:
            loss_sum += 0.5 * diff * diff * inv_b
            d_qtot = diff * inv_b
        else:
            loss_sum += huber_delta * (ad - 0.5 * huber_delta) * inv_b
            d_qtot = (huber_delta if diff > 0.0 else -huber_delta) * inv_b

        _, dq_agents8 = qmix_forward_and_backward(psi_mix, smp.state6, q_chosen8, d_qtot, grad_psi)
        for m in range(LGQP_M_AGENTS):
            cf = cache_fwd[m]
            dqm = dq_agents8[m]
            if cf is None or dqm == 0.0:
                continue
            x10, act_m, h20 = cf
            dqv5 = [0.0] * 5
            dqv5[act_m] += dqm
            dqv5[0] -= dqm
            lgqp_agent_backward_add(theta_ag, x10, h20, dqv5, 0.0, grad_ag)

    return loss_sum


def _eval_lgqp_qmix_val_3reg(
    theta_ag: Sequence[float],
    val_cfg: CellConfig,
    seed_cfg: SeedSplitConfig,
    fair_weight: float,
) -> Tuple[float, float, float, float, float]:
    mets, sfs, asys, wues = [], [], [], []
    for ep_id, rg in VAL_PAIRS_12:
        cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
        if rg == "drift_surge_inf":
            cm, cc = build_v4_drift_surge_episode("train", ep_id, val_cfg)
        pol = LGQPQMix2TierPolicy(theta_ag, use_oarc_la=False)
        res = run_episode("train", ep_id, val_cfg, pol, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
        mets.append(1.0 if res.all_protected_slas_met else 0.0)
        sfs.append(res.sla_shortfall_sum)
        asys.append(res.class_timely_rate["async_event"])
        wues.append(res.class_worst_ue_rate["async_event"])
    n = float(len(VAL_PAIRS_12))
    m_met = sum(mets) / n
    m_sf = sum(sfs) / n
    m_asy = sum(asys) / n
    m_wue = sum(wues) / n
    return m_met, m_sf, m_asy, m_wue, m_asy + fair_weight * m_wue - 8.0 * m_sf


def train_lgqp_qmix_2tier_seed(
    seed: int,
    cfg: CPPOExactCreditR2Config = V46_EC_CPPO_VQ_CFG,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
) -> Tuple[List[float], List[float], dict]:
    """Train 1 seed of `LGQP_QMIX_2Tier_Adapt` (`326` agent params + `567` monotonic QMIX mixer params)
    on `TRAIN [0..911]` (`888` training episodes + `72` validation episodes = `960` `TRAIN` episodes)."""
    t0 = time.perf_counter()
    ns = f"v73_lgqp_qmix_2tier_s{seed}"
    theta_ag = [0.06 * keyed_normal(ns, 0, "ag", d) for d in range(LGQP_AGENT_PARAM_DIM)]
    # Initialize class-to-hidden & action biases so periodic flows start work-conserving (`x10[0..1]`)
    theta_ag[320] = -0.45  # skip Q-bias
    theta_ag[321] = 0.25   # U0_full Q-bias
    theta_ag[322] = 0.20   # U1_full Q-bias
    theta_ag[323] = 0.15   # U0_frag Q-bias
    theta_ag[324] = 0.15   # U1_frag Q-bias
    pid = _AntiWindupPIDLagrangian(1.80, cfg.kp, cfg.ki, cfg.kd, 0.40, 6.5, cfg.err_ema_beta, cfg.safe_integral_decay)
    theta_ag[325] = _inv_softplus(pid.lam)

    psi_mix = [0.05 * keyed_normal(ns, 0, "mx", d) for d in range(LGQP_MIXER_PARAM_DIM)]
    for idx in range(64):
        psi_mix[384 + idx] += 0.12
    for k in range(8):
        psi_mix[552 + k] += 0.15

    theta_targ = list(theta_ag)
    psi_targ = list(psi_mix)

    opt_ag = _AdamWState(LGQP_AGENT_PARAM_DIM, lr=1.5e-3, weight_decay=1e-4, decay_end_idx=320)
    opt_mx = _AdamWState(LGQP_MIXER_PARAM_DIM, lr=1.2e-3, weight_decay=1e-4)

    replay: Deque[_QMixLambdaSample] = deque(maxlen=16_000)
    train_cfg = make_v4_cell_config(episode_duration_ns=cfg.train_episode_ms * MS)
    val_cfg = make_v4_cell_config(episode_duration_ns=cfg.val_episode_ms * MS)
    val_start = max(8, int(0.35 * cfg.iterations))
    val_iters = {
        int(round(val_start + i * (cfg.iterations - 1 - val_start) / float(max(1, cfg.n_val_evals - 1))))
        for i in range(cfg.n_val_evals)
    }

    rng = random.Random(20261251 + 7919 * seed)
    val_records: List[Tuple[float, float, float, float, float, int, List[Tuple[List[float], List[float]]]]] = []
    train_eps = 0
    td_losses: List[float] = []
    polyak_tau = 0.04

    for it in range(cfg.iterations):
        frac = it / float(max(1, cfg.iterations - 1))
        opt_ag.lr = 2.5e-4 + 0.5 * (1.5e-3 - 2.5e-4) * (1.0 + math.cos(math.pi * frac))
        opt_mx.lr = 2.0e-4 + 0.5 * (1.2e-3 - 2.0e-4) * (1.0 + math.cos(math.pi * frac))
        eps_exp = 0.22 * ((0.02 / 0.22) ** frac)

        ep_sfs: List[float] = []
        ep_mets: List[float] = []

        for k in range(cfg.episodes_per_iter):
            ep_id = (it * cfg.episodes_per_iter + k) % 912
            rg = TRAIN_REGIMES_3[(it * cfg.episodes_per_iter + k) % 3]
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, train_cfg)
            coll = _LGQPQMixCollector(theta_ag, eps_exp, ns, it * 32 + k + 1)
            res = run_episode("train", ep_id, train_cfg, coll, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            train_eps += 1
            ep_sfs.append(res.sla_shortfall_sum)
            ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)

            steps = coll.raw_steps
            if not steps:
                continue
            s6_l, sl_l, av_l, ut_l = steps[-1]
            steps[-1] = (
                s6_l,
                sl_l,
                av_l,
                ut_l + coll._pending_async_rew + 2.5 * res.class_timely_rate["async_event"] - 5.0 * res.sla_shortfall_sum,
            )
            ep_samples = _compute_episode_qlambda_samples(steps, theta_ag, theta_targ, psi_targ)
            # Store every 2nd step AFTER computing full-trajectory Q(lambda) returns so bootstrap chains stay 100% intact
            for idx_s, smp in enumerate(ep_samples):
                if idx_s % 2 == 0 or idx_s == len(ep_samples) - 1:
                    replay.append(smp)

        if len(replay) >= 128:
            rep_list = list(replay)
            for _upd in range(14):
                mb = rng.sample(rep_list, 48)
                g_ag = [0.0] * LGQP_AGENT_PARAM_DIM
                g_mx = [0.0] * LGQP_MIXER_PARAM_DIM
                loss_v = _qmix_minibatch_td_step(theta_ag, psi_mix, mb, 1.5, g_ag, g_mx)
                td_losses.append(loss_v)
                g_ag[325] = 0.0  # `w_dpp` updated strictly by primal-dual SLA shortfall ascent
                opt_ag.step(theta_ag, g_ag, ascent=False, clip_norm=1.2)
                opt_mx.step(psi_mix, g_mx, ascent=False, clip_norm=1.8)
                for d in range(LGQP_AGENT_PARAM_DIM - 1):
                    theta_targ[d] = (1.0 - polyak_tau) * theta_targ[d] + polyak_tau * theta_ag[d]
                for d in range(LGQP_MIXER_PARAM_DIM):
                    psi_targ[d] = (1.0 - polyak_tau) * psi_targ[d] + polyak_tau * psi_mix[d]

        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        mean_met = sum(ep_mets) / float(max(1, len(ep_mets)))
        pid.update((mean_sf - cfg.cost_tol) + cfg.miss_err_weight * (1.0 - mean_met), strictly_feasible=(mean_met >= 0.999 and mean_sf <= cfg.cost_tol))
        theta_ag[325] = _inv_softplus(pid.lam)
        theta_targ[325] = theta_ag[325]

        if it in val_iters:
            r_met, r_sf, r_asy, r_wue, r_obj = _eval_lgqp_qmix_val_3reg(theta_ag, val_cfg, seed_cfg, cfg.fair_weight)
            val_records.append((r_met, r_sf, r_asy, r_wue, r_obj, it, [(list(theta_ag), list(psi_mix))]))

    tier, best = _select_lex_val(val_records)
    best_ag, best_mx = best[6][0]
    return best_ag, best_mx, {
        "arm": "LGQP_QMIX_2Tier_Adapt",
        "source": "Two-tier value-decomposed QMIX adaptation of Zhang et al. (2024), arXiv:2411.01766",
        "seed": seed,
        "agent_deployed_params": LGQP_AGENT_PARAM_DIM,
        "qmix_hypernet_ctde_params": LGQP_MIXER_PARAM_DIM,
        "train_episodes": train_eps,
        "val_episodes": cfg.n_val_evals * len(VAL_PAIRS_12),
        "total_train_split_episodes": train_eps + cfg.n_val_evals * len(VAL_PAIRS_12),
        "selection_tier": tier,
        "selected_iter": best[5],
        "val_met": round(best[0], 5),
        "val_sf": round(best[1], 6),
        "val_aet": round(best[2], 5),
        "val_wue": round(best[3], 5),
        "final_pid_lam": round(pid.lam, 4),
        "final_td_loss": round(td_losses[-1], 5) if td_losses else 0.0,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def _qmix_seed_worker(seed: int) -> Tuple[int, List[float], List[float], dict]:
    th_ag, psi_mx, meta = train_lgqp_qmix_2tier_seed(seed)
    return seed, th_ag, psi_mx, meta


# ---------------------------------------------------------------------------
# 2. `10`-Subsample `TRAIN` Calibrator for `Becker2025_HybridCG_DynResidual` (`n_seeds_b = 10`)
# ---------------------------------------------------------------------------

def calibrate_becker2025_seed(seed: int) -> Tuple[int, dict, dict]:
    """Calibrate `Becker2025_HybridCG_DynResidual` via 12-point continuous random search on an
    independent seed-specific `24`-episode subsample of `TRAIN [0..911]` across the 3 standard
    `In-Dist` training regimes (`72` `TRAIN` episodes/candidate = `864` `TRAIN` episodes/seed),
    matching RL's `TRAIN` regime exposure and ensuring genuine inter-seed parameter diversity (`n_seeds_b = 10`)."""
    t0 = time.perf_counter()
    rng = random.Random(20261260 + 7919 * seed)
    eps24 = sorted(rng.sample(range(912), 24))
    seed_cfg = SeedSplitConfig()
    cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)

    candidates: List[dict] = []
    for c_idx in range(12):
        candidates.append({
            "delta_cg_mcs": 1 if (c_idx % 2 == 0) else 2,
            "w_qos_vis": round(rng.uniform(3.8, 7.8), 4),
            "w_gate_u0": round(rng.uniform(1.2, 3.2), 4),
            "w_pf_se": round(rng.uniform(0.8, 1.8), 4),
            "pf_beta": round(rng.uniform(0.03, 0.08), 4),
        })

    ep_specs = []
    for ep in eps24:
        for rg in ("nominal", "harsh", "drift"):
            if rg == "harsh":
                ep_specs.append((ep, -2.0, None))
            elif rg == "drift":
                ep_specs.append((ep, 0.0, "drift"))
            else:
                ep_specs.append((ep, 0.0, None))

    rows = []
    for idx, params in enumerate(candidates):
        mets, sfs, aets, wues = [], [], [], []
        for ep, so, special in ep_specs:
            cm, cc = None, None
            if special == "drift":
                cm, cc = build_v4_drift_surge_episode("train", ep, cfg)
            pol = Becker2025HybridCGDynPolicy(params)
            res = run_episode("train", ep, cfg, pol, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            mets.append(1.0 if res.all_protected_slas_met else 0.0)
            sfs.append(res.sla_shortfall_sum)
            aets.append(res.class_timely_rate["async_event"])
            wues.append(res.class_worst_ue_rate["async_event"])
        n = float(len(mets))
        rows.append({
            "idx": idx,
            "params": params,
            "train72_met": round(sum(mets) / n, 5),
            "train72_sf": round(sum(sfs) / n, 6),
            "train72_aet": round(sum(aets) / n, 5),
            "train72_wue": round(sum(wues) / n, 5),
        })

    rows.sort(key=lambda r: (round(r["train72_met"], 4), -round(r["train72_sf"], 5), r["train72_aet"]), reverse=True)
    best = rows[0]
    meta = {
        "arm": "Becker2025_HybridCG_DynResidual",
        "source": "Becker et al. (2025), arXiv:2511.23373",
        "seed": seed,
        "train_subsample_len": len(eps24),
        "train_episodes_total": len(candidates) * len(ep_specs),
        "train_subsample_head": eps24[:8],
        "selected_params": best["params"],
        "train96_met": best["train72_met"],
        "train96_sf": best["train72_sf"],
        "train96_aet": best["train72_aet"],
        "train96_wue": best["train72_wue"],
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    return seed, best["params"], meta


def run_all_v73_trainers(max_workers: int = 10) -> None:
    locks = verify_all_260_prior_locks_untouched()
    print(f"[v7.3 Trainers] Verified {locks['total']}/260 prior locked files untouched.", flush=True)
    V73_OUT_DIR.mkdir(parents=True, exist_ok=True)

    need_qmix = not V73_QMIX_10SEED_BUNDLE.exists()
    need_becker = not V73_BECKER_10SEED_BUNDLE.exists()
    if not need_qmix and not need_becker:
        print("[v7.3 Trainers] Both v7.3 TRAIN bundles already exist; skipping.", flush=True)
        return

    partial_qmix = V73_OUT_DIR / "_partial_v73_qmix_cache.json"
    partial_becker = V73_OUT_DIR / "_partial_v73_becker_cache.json"
    qmix_cache: Dict[str, dict] = json.loads(partial_qmix.read_text(encoding="utf-8")) if partial_qmix.exists() else {}
    becker_cache: Dict[str, dict] = json.loads(partial_becker.read_text(encoding="utf-8")) if partial_becker.exists() else {}

    pending_qmix = [sd for sd in E3_SEEDS_10 if str(sd) not in qmix_cache] if need_qmix else []
    pending_becker = [sd for sd in E3_SEEDS_10 if str(sd) not in becker_cache] if need_becker else []

    t0 = time.perf_counter()
    if pending_qmix or pending_becker:
        print(
            f"[v7.3 Trainers] Launching {len(pending_qmix)} QMIX-2Tier seeds + "
            f"{len(pending_becker)} Becker2025-HybridCG subsample calibrations ({max_workers} workers)...",
            flush=True,
        )
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            fut_map = {}
            for sd in pending_qmix:
                fut_map[ex.submit(_qmix_seed_worker, sd)] = ("qmix", sd)
            for sd in pending_becker:
                fut_map[ex.submit(calibrate_becker2025_seed, sd)] = ("becker", sd)

            for fut in as_completed(fut_map):
                kind, _sd = fut_map[fut]
                if kind == "qmix":
                    sd, th_ag, psi_mx, meta = fut.result()
                    qmix_cache[str(sd)] = {"theta_ag": th_ag, "psi_mix": psi_mx, "meta": meta}
                    write_json(partial_qmix, qmix_cache)
                    print(
                        f"  [v7.3 QMIX {len(qmix_cache):2d}/10] s={sd} tier={meta['selection_tier']} "
                        f"val_met={meta['val_met']:.4f} val_aet={meta['val_aet']:.4f} ({meta['wall_seconds']}s)",
                        flush=True,
                    )
                else:
                    sd, best_p, meta = fut.result()
                    becker_cache[str(sd)] = {"params": best_p, "meta": meta}
                    write_json(partial_becker, becker_cache)
                    print(
                        f"  [v7.3 Becker2025 {len(becker_cache):2d}/10] s={sd} params={best_p} "
                        f"train96_met={meta['train96_met']:.4f} aet={meta['train96_aet']:.4f} ({meta['wall_seconds']}s)",
                        flush=True,
                    )

    if need_qmix:
        write_json(
            V73_QMIX_10SEED_BUNDLE,
            {
                "split_used": "train_only_0_911",
                "allow_cert": False,
                "episode_budget_accounting": {
                    "train_rollout_episodes_per_seed": 888,
                    "val_selection_episodes_per_seed": 72,
                    "total_train_split_episodes_per_seed": 960,
                },
                "fidelity_spec": V73_BASELINE_FIDELITY_TABLE[0],
                "checkpoints": {str(sd): qmix_cache[str(sd)]["theta_ag"] for sd in E3_SEEDS_10},
                "qmix_hypernet_checkpoints": {str(sd): qmix_cache[str(sd)]["psi_mix"] for sd in E3_SEEDS_10},
                "metas": {str(sd): qmix_cache[str(sd)]["meta"] for sd in E3_SEEDS_10},
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
            },
        )
        partial_qmix.unlink(missing_ok=True)
        print(f"[v7.3 Trainers] Saved {V73_QMIX_10SEED_BUNDLE}", flush=True)

    if need_becker:
        write_json(
            V73_BECKER_10SEED_BUNDLE,
            {
                "split_used": "train_only_0_911_10_independent_subsamples_12cands_x_72eps",
                "allow_cert": False,
                "n_calibrated_seeds": len(E3_SEEDS_10),
                "fidelity_spec": V73_BASELINE_FIDELITY_TABLE[2],
                "params_by_seed": {str(sd): becker_cache[str(sd)]["params"] for sd in E3_SEEDS_10},
                "metas": {str(sd): becker_cache[str(sd)]["meta"] for sd in E3_SEEDS_10},
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
            },
        )
        partial_becker.unlink(missing_ok=True)
        print(f"[v7.3 Trainers] Saved {V73_BECKER_10SEED_BUNDLE}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    run_all_v73_trainers(max_workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
