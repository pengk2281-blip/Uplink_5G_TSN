"""Stage C2 Controlled Safe-RL Capacity, Budget & Optimizer Study (Closes Red-Team D1).

Directly tests the reviewer hypothesis: "Did PPO-Lagrangian lose to CEM-ES by 5.75 pp in Stage E5-1
only because of tiny 225-param capacity, short 50-iter training budget, or PPO clipping?"

Implements three clean, exact-analytical-gradient Safe-RL variants trained strictly on TRAIN:
1. `ppo_bu4_3x_budget`: Exact same 225-param BU4-HLG architecture trained with **3x budget (150 iters, 900 train eps)**!
2. `ppo_bu4_wide_h24`: **2.4x wider neural policy (`HIDDEN_DIM = 24`, 533 parameters)** with exact analytical backprop
   and **2x training budget (100 iters, 600 train eps)**!
3. `rcpo_bu4_dual`: Distinct gradient Safe-RL algorithm — **Reward-Constrained Policy Optimization (RCPO)**
   (Tessler et al., ICLR 2019: unclipped normalized-advantage policy gradient + slower two-timescale dual ascent)
   with **2x budget (100 iters, 600 train eps)**!

Zero edits to any locked E4 / E4.1 / E5 / C1 files.
"""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import CellConfig, MS, PERIOD_NS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import (
    DEFAULT_LEX_R_HARD,
    lex_cbf_tier_for_budget,
)
from r20_6g_tsn.hetero_vq.hlg_vq_rl import (
    episode_allowed_miss_budget,
    extract_hlg_causal_features,
    finite_horizon_buffered_miss_budget,
)
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal, keyed_u01
from r20_6g_tsn.hetero_vq.ppo_lagrangian import (
    _AdamState,
    _sigmoid,
    _softmax,
    _softplus,
    critic_backward_add,
    critic_forward,
    num_critic_params,
)
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    SCIPPOConfig,
    _BU4PickStep,
    _BU4Transition,
    _SCI_PPORolloutCollector,
    bu4_actor_batch_backward_add,
    evaluate_bu4_batch_logprob,
    order_slot_grants_general,
    train_sci_ppo_seed,
)
from r20_6g_tsn.hetero_vq.stage_e3_1_v4 import StrictPrimalDualConfig
from r20_6g_tsn.hetero_vq.stage_e3_3_v4 import SAFETY_KAPPA
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_U1_DISCOUNT, E3_7_V_MAX
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.hetero_vq.vq_rl import INPUT_DIM, OUTPUT_DIM


WIDE_HIDDEN_DIM = 24


def num_wide_bu4_params(h_dim: int = WIDE_HIDDEN_DIM) -> int:
    """Equivariant MLP (18 -> h_dim -> 3) + prb_w + vq_w = 22*h_dim + 5 (533 params for h_dim=24)."""
    return h_dim * INPUT_DIM + h_dim + OUTPUT_DIM * h_dim + OUTPUT_DIM + 2


def wide_actor_forward_ue(theta: Sequence[float], feat: Sequence[float], h_dim: int = WIDE_HIDDEN_DIM) -> Tuple[List[float], List[float]]:
    b1_off = h_dim * INPUT_DIM
    w2_off = b1_off + h_dim
    b2_off = w2_off + OUTPUT_DIM * h_dim
    hid = [0.0] * h_dim
    for h in range(h_dim):
        s = theta[b1_off + h]
        row_off = h * INPUT_DIM
        for i in range(INPUT_DIM):
            s += theta[row_off + i] * feat[i]
        hid[h] = math.tanh(s)
    out = [0.0] * OUTPUT_DIM
    for o in range(OUTPUT_DIM):
        s = theta[b2_off + o]
        row2 = w2_off + o * h_dim
        for h in range(h_dim):
            s += theta[row2 + h] * hid[h]
        out[o] = s
    return hid, out


def evaluate_wide_bu4_batch_logprob(
    theta: Sequence[float],
    elig_feats: Sequence[Sequence[float]],
    picks: Sequence[_BU4PickStep],
    temperature: float,
    h_dim: int = WIDE_HIDDEN_DIM,
    v_max: float = E3_7_V_MAX,
) -> Tuple[float, float]:
    n_p = num_wide_bu4_params(h_dim)
    prb_w = 0.08 * _softplus(theta[n_p - 2])
    w_vq = _softplus(theta[n_p - 1])
    ue_outs = [wide_actor_forward_ue(theta, f, h_dim)[1] for f in elig_feats]
    total_lp = 0.0
    total_ent = 0.0
    inv_t = 1.0 / temperature
    inv_vmax = 1.0 / v_max
    for pk in picks:
        logits = []
        for u_idx, pos, scale, w_norm, q_g_pos in pk.options:
            l0, l1, lskip = ue_outs[u_idx]
            diff = (l0 if pos == 0 else l1) - lskip
            base_u = v_max * math.tanh(diff * inv_vmax)
            logits.append((base_u * scale - prb_w * w_norm + w_vq * q_g_pos) * inv_t)
        logits.append(0.0)
        probs = _softmax(logits)
        total_lp += math.log(max(1e-12, probs[pk.chosen_idx]))
        for p in probs:
            if p > 1e-12:
                total_ent -= p * math.log(p)
    return total_lp, total_ent


def wide_bu4_actor_batch_backward_add(
    theta: Sequence[float],
    elig_feats: Sequence[Sequence[float]],
    picks: Sequence[_BU4PickStep],
    temperature: float,
    weight_lp: float,
    weight_ent: float,
    grads: List[float],
    h_dim: int = WIDE_HIDDEN_DIM,
    v_max: float = E3_7_V_MAX,
) -> None:
    n_p = num_wide_bu4_params(h_dim)
    prb_raw = theta[n_p - 2]
    vq_raw = theta[n_p - 1]
    prb_w = 0.08 * _softplus(prb_raw)
    w_vq = _softplus(vq_raw)
    d_prb_w_d_raw = 0.08 * _sigmoid(prb_raw)
    d_wvq_d_raw = _sigmoid(vq_raw)

    n_elig = len(elig_feats)
    ue_hids = []
    ue_outs = []
    for f in elig_feats:
        h, o = wide_actor_forward_ue(theta, f, h_dim)
        ue_hids.append(h)
        ue_outs.append(o)

    d_ue_out = [[0.0, 0.0, 0.0] for _ in range(n_elig)]
    d_prb_w = 0.0
    d_w_vq = 0.0
    inv_t = 1.0 / temperature
    inv_vmax = 1.0 / v_max

    for pk in picks:
        logits = []
        t_vals = []
        for u_idx, pos, scale, w_norm, q_g_pos in pk.options:
            l0, l1, lskip = ue_outs[u_idx]
            diff = (l0 if pos == 0 else l1) - lskip
            tv = math.tanh(diff * inv_vmax)
            t_vals.append(tv)
            logits.append((v_max * tv * scale - prb_w * w_norm + w_vq * q_g_pos) * inv_t)
        logits.append(0.0)
        probs = _softmax(logits)
        ent_step = -sum(p * math.log(max(1e-12, p)) for p in probs)
        for j, (u_idx, pos, scale, w_norm, q_g_pos) in enumerate(pk.options):
            pj = probs[j]
            dlp_dz = (1.0 if j == pk.chosen_idx else 0.0) - pj
            dent_dz = -pj * (math.log(max(1e-12, pj)) + ent_step)
            d_obj_dsc = (weight_lp * dlp_dz + weight_ent * dent_dz) * inv_t
            d_base_ddiff = 1.0 - t_vals[j] * t_vals[j]
            d_ue_out[u_idx][pos] += d_obj_dsc * scale * d_base_ddiff
            d_ue_out[u_idx][2] -= d_obj_dsc * scale * d_base_ddiff
            d_prb_w -= d_obj_dsc * w_norm
            if q_g_pos != 0.0:
                d_w_vq += d_obj_dsc * q_g_pos

    grads[n_p - 2] += d_prb_w * d_prb_w_d_raw
    grads[n_p - 1] += d_w_vq * d_wvq_d_raw

    b1_off = h_dim * INPUT_DIM
    w2_off = b1_off + h_dim
    b2_off = w2_off + OUTPUT_DIM * h_dim
    for u_idx in range(n_elig):
        do = d_ue_out[u_idx]
        if do[0] == 0.0 and do[1] == 0.0 and do[2] == 0.0:
            continue
        hid = ue_hids[u_idx]
        feat = elig_feats[u_idx]
        d_hid = [0.0] * h_dim
        for o in range(OUTPUT_DIM):
            g_o = do[o]
            if g_o == 0.0:
                continue
            grads[b2_off + o] += g_o
            row2 = w2_off + o * h_dim
            for h in range(h_dim):
                grads[row2 + h] += g_o * hid[h]
                d_hid[h] += g_o * theta[row2 + h]
        for h in range(h_dim):
            dh = d_hid[h] * (1.0 - hid[h] * hid[h])
            grads[b1_off + h] += dh
            row_off = h * INPUT_DIM
            for i in range(INPUT_DIM):
                grads[row_off + i] += dh * feat[i]


class WideBU4HLGPolicy:
    """Deployable deterministic Wide-MLP (`H=24`, 533 params) BU4-HLG + optional EDF-Lex-CBF policy."""

    def __init__(
        self,
        theta: Sequence[float],
        name: str = "ppo_bu4_wide_h24",
        h_dim: int = WIDE_HIDDEN_DIM,
        lex_r_hard: int = DEFAULT_LEX_R_HARD,
        v_max: float = E3_7_V_MAX,
        safety_kappa: float = SAFETY_KAPPA,
    ):
        self.theta = list(theta)
        self.name = name
        self.h_dim = int(h_dim)
        self.lex_r_hard = int(lex_r_hard)
        self.v_max = float(v_max)
        self.safety_kappa = float(safety_kappa)
        n_p = num_wide_bu4_params(h_dim)
        self.prb_weight = 0.08 * _softplus(self.theta[n_p - 2])
        self.vq_drift_weight = _softplus(self.theta[n_p - 1])
        self._buf_q: List[float] = []
        self._last_comp: List[int] = []
        self._last_miss: List[int] = []
        self._eps_buf: List[float] = []
        self._allowed_budget: List[int] = []

    def reset(self, cfg: CellConfig) -> None:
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
                    spec.sla_target_timely, spec.period_ns, self.safety_kappa, 5_000 * MS
                )
                self._allowed_budget[u] = episode_allowed_miss_budget(
                    spec.sla_target_timely, spec.period_ns, cfg.episode_duration_ns
                )

    def _sync_q(self, ledger: HeteroVQLedger, cfg: CellConfig) -> List[float]:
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
        return self._buf_q

    def _count_next_tscai(self, cut_ns: int, ledger: HeteroVQLedger, cfg: CellConfig) -> int:
        cut_next = cut_ns + PERIOD_NS
        cnt = 0
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if not st.spec.is_periodic or st.phase_anchor_ns is None:
                continue
            if cut_next < st.phase_anchor_ns + 400_000:
                continue
            k = (cut_next - 400_000 - st.phase_anchor_ns) // st.spec.period_ns
            rel_k = st.phase_anchor_ns + k * st.spec.period_ns
            if 0 <= rel_k < cfg.episode_duration_ns and cut_ns < rel_k + 400_000 <= cut_next:
                cnt += 1
        return cnt

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        q_buf = self._sync_q(ledger, cfg)
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []
        next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
        n_elig = len(elig)
        max_q = max((q_buf[j] for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla), default=0.0)
        lex_tiers = [0] * cfg.num_ues
        if self.lex_r_hard >= 0:
            for u in range(cfg.num_ues):
                st = ledger.ues[u]
                if st.spec.is_periodic and st.spec.is_protected_sla:
                    lex_tiers[u] = lex_cbf_tier_for_budget(self._allowed_budget[u], st.public_missed_periods, self.lex_r_hard)

        ue_info = {}
        for u in elig:
            st = ledger.ues[u]
            feat = extract_hlg_causal_features(
                u=u, elig_count=n_elig, next_tscai_count=next_tscai, max_prot_debt=max_q,
                batch=batch, cut_ns=cut_ns, ledger=ledger, channel=channel, cfg=cfg,
                use_vq=True, ablation_mode="full", starv_scale=2.0, prot_gate_k=3.0,
            )
            feat[15] = min(2.5, q_buf[u])
            l0, l1, lskip = wide_actor_forward_ue(self.theta, feat, self.h_dim)[1]
            est_b, _ = st.estimate()
            m_now = channel.public_mcs(u, batch)
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            uncomp = (feat[11] > 0.5) or (feat[13] > 0.5)
            needs_u0 = feat[12] > 0.5
            lyap_u0 = 0.0 if (uncomp or not st.spec.is_protected_sla) else self.vq_drift_weight * q_buf[u]
            ct = 0 if (uncomp or not st.spec.is_protected_sla) else lex_tiers[u]
            ue_info[u] = (l0, l1, lskip, est_b, m_now, rem_ms, lyap_u0, needs_u0, ct)

        chosen: List[GrantSpec] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        inv_vm = 1.0 / self.v_max
        inv_prb = 1.0 / float(cfg.channel.prbs_per_slot)
        for _ in range(cfg.channel.max_grants_per_batch):
            best_key: Tuple = (0, 0, 0, 0.0, 0, 0.0)
            best_pick: Optional[Tuple[int, int, int]] = None
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u in elig:
                    if u in used:
                        continue
                    l0, l1, lskip, est_b, m_now, rem_ms, lyap_u0, needs_u0, ct = ue_info[u]
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    fin = cap_b >= est_b
                    base_u = self.v_max * math.tanh(((l0 if pos == 0 else l1) - lskip) * inv_vm)
                    gate_ok = not (pos == 1 and needs_u0)
                    g_pos = (1.0 if pos == 0 else (0.0 if needs_u0 else E3_7_U1_DISCOUNT)) if fin else (1.0 if pos == 1 else 0.85)
                    sc = base_u * (0.35 + 0.65 * frac) - self.prb_weight * (w * inv_prb) + lyap_u0 * g_pos
                    if ct > 0 and gate_ok:
                        key: Tuple = (
                            1,
                            1 if (pos == 0 and needs_u0) else 0,
                            1 if ct == 3 else 0,
                            -round(rem_ms, 2),
                            1 if ((pos == 0 and fin) or (pos == 1 and not fin)) else 0,
                            sc + 0.1 * ct,
                        )
                    else:
                        key = (0, 0, 0, 0.0, 0, sc)
                    if key > best_key:
                        best_key = key
                        best_pick = (u, pos, w)
            if best_pick is None:
                break
            u, pos, w = best_pick
            chosen.append((u, pos))
            used.add(u)
            cnt[pos] += 1
            free[pos] -= w

        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        return order_slot_grants_general(u0_l, 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            u1_l, 1, batch, ledger, channel, cfg
        )


class _WidePPORolloutCollector(_SCI_PPORolloutCollector):
    def __init__(self, theta: Sequence[float], h_dim: int, temperature: float, rng_ns: str, rng_ep_tag: int, lam_sla: float):
        super().__init__(theta=theta, use_bu4_hlg=True, temperature=temperature, rng_ns=rng_ns, rng_ep_tag=rng_ep_tag, lam_sla=lam_sla)
        self.h_dim = int(h_dim)
        n_p = num_wide_bu4_params(h_dim)
        self.prb_w = 0.08 * _softplus(self.theta[n_p - 2])
        self.w_vq = _softplus(self.theta[n_p - 1])

    def select_grants(self, batch: int, cut_ns: int, ledger: HeteroVQLedger, channel: InFCorrelatedChannel, cfg: CellConfig) -> List[GrantSpec]:
        q_vec = self._sync_buf_q(ledger, cfg)
        cur_misses = sum(st.public_missed_periods for st in ledger.ues if st.spec.is_protected_sla)
        cur_q_sum = sum(q_vec[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla)
        delta_misses = cur_misses - self._prev_misses
        self._prev_misses = cur_misses
        if self.transitions:
            self.transitions[-1].step_sla_cost += float(delta_misses) + 0.05 * cur_q_sum
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []
        next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
        n_elig = len(elig)
        max_q = max((q_vec[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla), default=0.0)
        elig_feats, ue_outs, ue_meta = [], [], []
        for u in elig:
            f = extract_hlg_causal_features(
                u=u, elig_count=n_elig, next_tscai_count=next_tscai, max_prot_debt=max_q,
                batch=batch, cut_ns=cut_ns, ledger=ledger, channel=channel, cfg=cfg,
                use_vq=True, ablation_mode="full", starv_scale=2.0, prot_gate_k=3.0,
            )
            f[15] = min(2.5, q_vec[u])
            elig_feats.append(f)
            ue_outs.append(wide_actor_forward_ue(self.theta, f, self.h_dim)[1])
            est_b, _ = ledger.ues[u].estimate()
            ue_meta.append((u, est_b, channel.public_mcs(u, batch), (f[11] > 0.5) or (f[13] > 0.5), f[12] > 0.5))

        n_plc_e = sum(1 for u in elig if ledger.ues[u].spec.name == "motion_plc")
        n_vis_e = sum(1 for u in elig if ledger.ues[u].spec.name == "vision_sensor")
        n_asy_e = sum(1 for u in elig if ledger.ues[u].spec.name == "async_event")
        mean_mcs = sum(m for _, _, m, _, _ in ue_meta) / float(n_elig)
        global_feat = [n_elig / 10.0, n_plc_e / 4.0, n_vis_e / 4.0, n_asy_e / 8.0, (mean_mcs - 5.0) / 11.0, min(3.0, cur_q_sum) / 3.0, next_tscai / 4.0, 1.0]

        chosen: List[GrantSpec] = []
        used_idx: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        picks: List[_BU4PickStep] = []
        inv_t = 1.0 / self.temperature
        inv_vmax = 1.0 / self.v_max
        step_rew = 0.0
        for step_k in range(cfg.channel.max_grants_per_batch):
            opts, logits, w_list = [], [], []
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u_idx in range(n_elig):
                    if u_idx in used_idx:
                        continue
                    u, est_b, m_now, uncomp, needs_u0 = ue_meta[u_idx]
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    scale = 0.35 + 0.65 * frac
                    w_norm = w / 51.0
                    fin = cap_b >= est_b
                    if ledger.ues[u].spec.is_protected_sla and not uncomp:
                        g_pos = (1.0 if pos == 0 else (0.0 if needs_u0 else E3_7_U1_DISCOUNT)) if fin else (1.0 if pos == 1 else 0.85)
                        q_g_pos = q_vec[u] * g_pos
                    else:
                        q_g_pos = 0.0
                    l0, l1, lskip = ue_outs[u_idx]
                    base_u = self.v_max * math.tanh(((l0 if pos == 0 else l1) - lskip) * inv_vmax)
                    opts.append((u_idx, pos, scale, w_norm, q_g_pos))
                    logits.append((base_u * scale - self.prb_w * w_norm + self.w_vq * q_g_pos) * inv_t)
                    w_list.append(w)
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
            u, est_b, m_now, _, _ = ue_meta[u_idx]
            w = w_list[chosen_idx]
            chosen.append((u, pos))
            used_idx.add(u_idx)
            cnt[pos] += 1
            free[pos] -= w
            st = ledger.ues[u]
            cap_b = channel.width_table(m_now)[w]
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            req_ms = 4.65 if pos == 0 else 9.65
            if st.spec.is_periodic:
                q_boost = 0.70 + 1.60 * min(3.0, q_vec[u])
                if cap_b >= est_b and rem_ms >= req_ms:
                    step_rew += 0.35 + 0.18 * self.lam_sla * q_boost
                elif cap_b < est_b and rem_ms >= 9.65:
                    step_rew += (0.28 + 0.16 * self.lam_sla * q_boost) * (0.45 + 0.55 * (cap_b / float(max(1, est_b))))
                else:
                    step_rew -= 0.28
            else:
                if cap_b >= est_b and rem_ms + 5.0 >= req_ms:
                    step_rew += 0.48 * (1.0 + 0.25 * min(3.0, st.vq_starvation))
            step_rew -= 0.015 * w_norm

        if picks:
            self.transitions.append(_BU4Transition(batch=batch, elig_feats=elig_feats, global_feat=global_feat, picks=picks, step_reward=step_rew, step_sla_cost=0.0))
        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        return order_slot_grants_general(u0_l, 0, batch, ledger, channel, cfg) + order_slot_grants_general(u1_l, 1, batch, ledger, channel, cfg)


def train_ppo_bu4_3x_budget_seed(seed: int) -> Tuple[List[float], dict]:
    """Train exact 225-param BU4-HLG via PPO-Lagrangian with 3x training budget (150 iters = 900 rollouts)."""
    cfg_3x = replace(SCIPPOConfig(), iterations=150)
    best_th, _, meta = train_sci_ppo_seed(seed=seed, use_bu4_hlg=True, pcfg=cfg_3x)
    return best_th, meta


def train_ppo_bu4_wide_h24_seed(seed: int, iterations: int = 100, h_dim: int = WIDE_HIDDEN_DIM) -> Tuple[List[float], dict]:
    """Train 2.4x wider (H=24, 533 params) BU4-HLG via exact-gradient Clipped PPO-Lagrangian (2x budget)."""
    pcfg = replace(SCIPPOConfig(), iterations=iterations, actor_lr=0.010)
    seed_cfg = SeedSplitConfig()
    n_p = num_wide_bu4_params(h_dim)
    scale = math.sqrt(2.0 / float(INPUT_DIM + h_dim))
    theta = [scale * keyed_normal("c2_wide_init", seed, "a", i) for i in range(n_p)]
    theta[n_p - 2] = 0.0
    theta[n_p - 1] = 1.6
    phi = [0.12 * keyed_normal("c2_wide_init", seed, "c", i) for i in range(num_critic_params())]
    opt_a = _AdamState(n_p, pcfg.actor_lr)
    opt_c = _AdamState(num_critic_params(), pcfg.critic_lr)
    lam = pcfg.lambda_init
    cfg_tr = make_v4_cell_config(episode_duration_ns=pcfg.train_episode_ms * MS)
    cfg_val = make_v4_cell_config(episode_duration_ns=pcfg.val_episode_ms * MS)
    val_eps = (48, 49, 50, 51, 52, 53)
    best_theta = list(theta)
    best_score = -1e9
    total_eps = 0

    for it in range(pcfg.iterations):
        frac = it / float(max(1, pcfg.iterations - 1))
        temp = pcfg.temperature_init * (1.0 - frac) + pcfg.temperature_final * frac
        batch_trans: List[_BU4Transition] = []
        batch_advs: List[float] = []
        batch_rets: List[float] = []
        sfs: List[float] = []
        for k in range(pcfg.episodes_per_iter):
            ep_id = (seed * 7 + it * pcfg.episodes_per_iter + k) % 48
            rg_idx = k % 3
            col = _WidePPORolloutCollector(theta, h_dim, temp, f"c2w_{seed}_{it}", ep_id * 10 + rg_idx, lam)
            cm, cc, so = None, None, (-2.0 if rg_idx == 1 else 0.0)
            if rg_idx == 2:
                cm, cc = build_v4_drift_surge_episode("train", ep_id, cfg_tr)
            res = run_episode("train", ep_id, cfg_tr, col, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            total_eps += 1
            sfs.append(res.sla_shortfall_sum)
            tr = col.transitions
            if not tr:
                continue
            miss_pen = 0.0 if res.all_protected_slas_met else 1.0
            tr[-1].step_reward += (
                4.0 * res.class_timely_rate["async_event"]
                + 4.0 * pcfg.fair_weight * res.class_worst_ue_rate["async_event"]
                - 3.5 * lam * res.sla_shortfall_sum
                - 0.35 * lam * miss_pen
            )
            vals = [critic_forward(phi, t.global_feat)[1] for t in tr]
            advs = [0.0] * len(tr)
            gae = 0.0
            for idx in range(len(tr) - 1, -1, -1):
                r_t = tr[idx].step_reward - 0.60 * lam * tr[idx].step_sla_cost
                v_next = vals[idx + 1] if idx + 1 < len(tr) else 0.0
                delta = r_t + pcfg.gamma * v_next - vals[idx]
                gae = delta + pcfg.gamma * pcfg.gae_lambda * gae
                advs[idx] = gae
            rets = [advs[idx] + vals[idx] for idx in range(len(tr))]
            batch_trans.extend(tr)
            batch_advs.extend(advs)
            batch_rets.extend(rets)

        if not batch_trans:
            continue
        m_a = sum(batch_advs) / len(batch_advs)
        s_a = math.sqrt(sum((a - m_a) ** 2 for a in batch_advs) / len(batch_advs) + 1e-8)
        norm_advs = [(a - m_a) / s_a for a in batch_advs]
        inv_n = 1.0 / len(batch_trans)
        for _ in range(pcfg.ppo_epochs):
            ga = [0.0] * n_p
            gc = [0.0] * num_critic_params()
            for tr, adv, ret in zip(batch_trans, norm_advs, batch_rets):
                old_lp = sum(pk.old_log_prob for pk in tr.picks)
                new_lp, _ = evaluate_wide_bu4_batch_logprob(theta, tr.elig_feats, tr.picks, temp, h_dim)
                ratio = math.exp(max(-8.0, min(8.0, new_lp - old_lp)))
                clipped = (adv > 0.0 and ratio > 1.0 + pcfg.clip_eps) or (adv < 0.0 and ratio < 1.0 - pcfg.clip_eps)
                w_lp = 0.0 if clipped else (ratio * adv * inv_n)
                wide_bu4_actor_batch_backward_add(theta, tr.elig_feats, tr.picks, temp, w_lp, pcfg.entropy_coef * inv_n, ga, h_dim)
                _, v_pred = critic_forward(phi, tr.global_feat)
                critic_backward_add(phi, tr.global_feat, 2.0 * (v_pred - ret) * inv_n, gc)
            opt_a.step(theta, ga, ascent=True, clip_norm=1.5)
            opt_c.step(phi, gc, ascent=False, clip_norm=2.0)

        lam = max(pcfg.lambda_min, min(pcfg.lambda_max, lam + pcfg.lambda_lr * (sum(sfs) / len(sfs) - pcfg.sla_tol)))
        if (it + 1) % 20 == 0 or it == pcfg.iterations - 1:
            pol_v = WideBU4HLGPolicy(theta, "val", h_dim, lex_r_hard=-1)
            v_sf, v_asy, v_wue = [], [], []
            for ep in val_eps:
                r0 = run_episode("train", ep, cfg_val, pol_v, seed_cfg, False)
                r1 = run_episode("train", ep, cfg_val, pol_v, seed_cfg, False, sinr_offset_db=-2.0)
                total_eps += 2
                for r in (r0, r1):
                    v_sf.append(r.sla_shortfall_sum)
                    v_asy.append(r.class_timely_rate["async_event"])
                    v_wue.append(r.class_worst_ue_rate["async_event"])
            score = (sum(v_asy) / len(v_asy) + pcfg.fair_weight * sum(v_wue) / len(v_wue)) - 60.0 * (sum(v_sf) / len(v_sf))
            if score > best_score:
                best_score = score
                best_theta = list(theta)

    return best_theta, {"seed": seed, "params": n_p, "iterations": pcfg.iterations, "total_episodes": total_eps, "best_val_score": round(best_score, 4)}


def train_rcpo_bu4_dual_seed(seed: int, iterations: int = 100) -> Tuple[List[float], dict]:
    """Distinct Safe-RL Algorithm: Reward-Constrained Policy Optimization (RCPO, Tessler et al. ICLR 2019).

    Uses unclipped single-epoch normalized-advantage policy gradient with two-timescale dual penalty ascent
    on the exact same 225-param BU4-HLG policy and 2x budget (100 iters = 600 train rollouts).
    """
    pcfg = replace(SCIPPOConfig(), iterations=iterations, actor_lr=0.012, lambda_lr=1.5)
    seed_cfg = SeedSplitConfig()
    n_p = 225
    theta = [0.14 * keyed_normal("c2_rcpo_init", seed, "a", i) for i in range(n_p)]
    theta[223] = 0.0
    theta[224] = 1.6
    phi = [0.12 * keyed_normal("c2_rcpo_init", seed, "c", i) for i in range(num_critic_params())]
    opt_a = _AdamState(n_p, pcfg.actor_lr)
    opt_c = _AdamState(num_critic_params(), pcfg.critic_lr)
    lam = 2.0
    cfg_tr = make_v4_cell_config(episode_duration_ns=pcfg.train_episode_ms * MS)
    cfg_val = make_v4_cell_config(episode_duration_ns=pcfg.val_episode_ms * MS)
    val_eps = (48, 49, 50, 51, 52, 53)
    best_theta = list(theta)
    best_score = -1e9
    total_eps = 0

    for it in range(pcfg.iterations):
        frac = it / float(max(1, pcfg.iterations - 1))
        temp = pcfg.temperature_init * (1.0 - frac) + pcfg.temperature_final * frac
        batch_trans: List[_BU4Transition] = []
        batch_advs: List[float] = []
        batch_rets: List[float] = []
        sfs: List[float] = []
        for k in range(pcfg.episodes_per_iter):
            ep_id = (seed * 11 + it * pcfg.episodes_per_iter + k) % 48
            rg_idx = k % 3
            col = _SCI_PPORolloutCollector(theta, True, temp, f"c2r_{seed}_{it}", ep_id * 10 + rg_idx, lam)
            cm, cc, so = None, None, (-2.0 if rg_idx == 1 else 0.0)
            if rg_idx == 2:
                cm, cc = build_v4_drift_surge_episode("train", ep_id, cfg_tr)
            res = run_episode("train", ep_id, cfg_tr, col, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            total_eps += 1
            sfs.append(res.sla_shortfall_sum)
            tr = col.transitions
            if not tr:
                continue
            miss_pen = 0.0 if res.all_protected_slas_met else 1.0
            tr[-1].step_reward += (
                4.0 * res.class_timely_rate["async_event"]
                + 4.0 * pcfg.fair_weight * res.class_worst_ue_rate["async_event"]
                - 3.5 * lam * res.sla_shortfall_sum
                - 0.35 * lam * miss_pen
            )
            vals = [critic_forward(phi, t.global_feat)[1] for t in tr]
            advs = [0.0] * len(tr)
            gae = 0.0
            for idx in range(len(tr) - 1, -1, -1):
                r_t = tr[idx].step_reward - 0.60 * lam * tr[idx].step_sla_cost
                v_next = vals[idx + 1] if idx + 1 < len(tr) else 0.0
                delta = r_t + pcfg.gamma * v_next - vals[idx]
                gae = delta + pcfg.gamma * pcfg.gae_lambda * gae
                advs[idx] = gae
            rets = [advs[idx] + vals[idx] for idx in range(len(tr))]
            batch_trans.extend(tr)
            batch_advs.extend(advs)
            batch_rets.extend(rets)

        if not batch_trans:
            continue
        m_a = sum(batch_advs) / len(batch_advs)
        s_a = math.sqrt(sum((a - m_a) ** 2 for a in batch_advs) / len(batch_advs) + 1e-8)
        norm_advs = [(a - m_a) / s_a for a in batch_advs]
        inv_n = 1.0 / len(batch_trans)
        # Single-epoch unclipped RCPO policy gradient + multi-epoch critic fit
        ga = [0.0] * n_p
        for tr, adv in zip(batch_trans, norm_advs):
            bu4_actor_batch_backward_add(theta, tr.elig_feats, tr.picks, temp, adv * inv_n, pcfg.entropy_coef * inv_n, ga, use_lyap_drift=True)
        opt_a.step(theta, ga, ascent=True, clip_norm=1.5)
        for _ in range(3):
            gc = [0.0] * num_critic_params()
            for tr, ret in zip(batch_trans, batch_rets):
                _, v_pred = critic_forward(phi, tr.global_feat)
                critic_backward_add(phi, tr.global_feat, 2.0 * (v_pred - ret) * inv_n, gc)
            opt_c.step(phi, gc, ascent=False, clip_norm=2.0)

        # Slower two-timescale dual update (RCPO)
        lam = max(0.2, min(20.0, lam + pcfg.lambda_lr * (sum(sfs) / len(sfs) - pcfg.sla_tol)))
        if (it + 1) % 20 == 0 or it == pcfg.iterations - 1:
            from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import make_e3_7_policy

            pol_v = make_e3_7_policy(theta, True, "val", "full", lex_r_hard=-1)
            v_sf, v_asy, v_wue = [], [], []
            for ep in val_eps:
                r0 = run_episode("train", ep, cfg_val, pol_v, seed_cfg, False)
                r1 = run_episode("train", ep, cfg_val, pol_v, seed_cfg, False, sinr_offset_db=-2.0)
                total_eps += 2
                for r in (r0, r1):
                    v_sf.append(r.sla_shortfall_sum)
                    v_asy.append(r.class_timely_rate["async_event"])
                    v_wue.append(r.class_worst_ue_rate["async_event"])
            score = (sum(v_asy) / len(v_asy) + pcfg.fair_weight * sum(v_wue) / len(v_wue)) - 60.0 * (sum(v_sf) / len(v_sf))
            if score > best_score:
                best_score = score
                best_theta = list(theta)

    return best_theta, {"seed": seed, "params": n_p, "iterations": pcfg.iterations, "total_episodes": total_eps, "best_val_score": round(best_score, 4)}
