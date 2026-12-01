"""True Causal CMDP Rollout Collector & 16-Dim Dual-Critic Primitives for `StdRL-v1`.

Zero modifications to any frozen `v4` file (`env.py`, `vq_ledger.py`, etc.).
Hooks per-episode `ledger.ues[u].observe_nwtt_egress` in memory during training ONLY to observe
the exact causal NW-TT timely completions of `async_event` messages (pure reward `r_t`, zero
Lagrange-multiplier contamination, zero periodic grant bribe, zero dead-frame `+5 ms` bug) and
exact protected-UE periodic misses + buffered VQ Lyapunov drift (pure cost `c_t`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import CellConfig, MS, PERIOD_NS
from r20_6g_tsn.hetero_vq.env import GrantSpec
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import (
    causal_periodic_feasibility,
    finite_horizon_buffered_miss_budget,
)
from r20_6g_tsn.hetero_vq.hlg_vq_rl import (
    HIDDEN_DIM,
    INPUT_DIM,
    OUTPUT_DIM,
    _order_slot_pair,
    episode_allowed_miss_budget,
    extract_hlg_causal_features,
    num_hlg_policy_params,
)
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_u01
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    _BU4PickStep,
    _sigmoid,
    _softmax,
    _softplus,
    actor_forward_ue,
)
from r20_6g_tsn.hetero_vq.stage_e3_3_v4 import SAFETY_KAPPA
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_U1_DISCOUNT, E3_7_V_MAX
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


CRITIC16_IN = 16
CRITIC16_HID = 24


def num_critic16_params() -> int:
    return CRITIC16_HID * CRITIC16_IN + CRITIC16_HID + CRITIC16_HID + 1


def critic16_forward(phi: Sequence[float], feat: Sequence[float]) -> Tuple[List[float], float]:
    b1_off = CRITIC16_HID * CRITIC16_IN
    w2_off = b1_off + CRITIC16_HID
    b2_off = w2_off + CRITIC16_HID
    hid = [0.0] * CRITIC16_HID
    for h in range(CRITIC16_HID):
        s = phi[b1_off + h]
        row = h * CRITIC16_IN
        for i in range(CRITIC16_IN):
            s += phi[row + i] * feat[i]
        hid[h] = math.tanh(s)
    v = phi[b2_off]
    for h in range(CRITIC16_HID):
        v += phi[w2_off + h] * hid[h]
    return hid, v


def critic16_backward_add(phi: Sequence[float], feat: Sequence[float], d_v: float, grads: List[float]) -> None:
    hid, _ = critic16_forward(phi, feat)
    b1_off = CRITIC16_HID * CRITIC16_IN
    w2_off = b1_off + CRITIC16_HID
    b2_off = w2_off + CRITIC16_HID
    grads[b2_off] += d_v
    for h in range(CRITIC16_HID):
        grads[w2_off + h] += d_v * hid[h]
        dh = d_v * phi[w2_off + h] * (1.0 - hid[h] * hid[h])
        grads[b1_off + h] += dh
        row = h * CRITIC16_IN
        for i in range(CRITIC16_IN):
            grads[row + i] += dh * feat[i]


def evaluate_bu4_per_pick_logprobs(
    theta: Sequence[float],
    elig_feats: Sequence[Sequence[float]],
    picks: Sequence[_BU4PickStep],
    temperature: float,
    v_max: float = E3_7_V_MAX,
) -> Tuple[List[float], List[float]]:
    """Return per-pick `(log_probs, entropies)` for fine-grained per-pick PPO-Clip / V-trace."""
    prb_w = 0.08 * _softplus(theta[223])
    w_vq = _softplus(theta[224])
    ue_outs = [actor_forward_ue(theta, f)[1] for f in elig_feats]
    inv_t = 1.0 / temperature
    inv_vmax = 1.0 / v_max
    lps: List[float] = []
    ents: List[float] = []
    for pk in picks:
        logits: List[float] = []
        for u_idx, pos, scale, w_norm, q_g_pos in pk.options:
            l0, l1, lskip = ue_outs[u_idx]
            diff = (l0 if pos == 0 else l1) - lskip
            base_u = v_max * math.tanh(diff * inv_vmax)
            sc = base_u * scale - prb_w * w_norm + w_vq * q_g_pos
            logits.append(sc * inv_t)
        logits.append(0.0)
        probs = _softmax(logits)
        lps.append(math.log(max(1e-12, probs[pk.chosen_idx])))
        ents.append(-sum(p * math.log(max(1e-12, p)) for p in probs))
    return lps, ents


def bu4_actor_per_pick_backward_add(
    theta: Sequence[float],
    elig_feats: Sequence[Sequence[float]],
    picks: Sequence[_BU4PickStep],
    temperature: float,
    pick_weight_lps: Sequence[float],
    weight_ent: float,
    grads: List[float],
    v_max: float = E3_7_V_MAX,
) -> None:
    """Exact analytical backprop with per-pick clipped PPO / V-trace weights `pick_weight_lps[k]`."""
    prb_raw = theta[223]
    prb_w = 0.08 * _softplus(prb_raw)
    d_prb_w_d_raw = 0.08 * _sigmoid(prb_raw)
    w_vq = _softplus(theta[224])
    d_wvq_d_raw = _sigmoid(theta[224])

    n_elig = len(elig_feats)
    ue_hids: List[List[float]] = []
    ue_outs: List[List[float]] = []
    for f in elig_feats:
        h, o = actor_forward_ue(theta, f)
        ue_hids.append(h)
        ue_outs.append(o)

    d_ue_out = [[0.0, 0.0, 0.0] for _ in range(n_elig)]
    d_prb_w = 0.0
    d_w_vq = 0.0
    inv_t = 1.0 / temperature
    inv_vmax = 1.0 / v_max

    for k_idx, pk in enumerate(picks):
        w_lp = pick_weight_lps[k_idx]
        if w_lp == 0.0 and weight_ent == 0.0:
            continue
        logits: List[float] = []
        t_vals: List[float] = []
        for u_idx, pos, scale, w_norm, q_g_pos in pk.options:
            l0, l1, lskip = ue_outs[u_idx]
            diff = (l0 if pos == 0 else l1) - lskip
            tv = math.tanh(diff * inv_vmax)
            t_vals.append(tv)
            sc = (v_max * tv) * scale - prb_w * w_norm + w_vq * q_g_pos
            logits.append(sc * inv_t)
        logits.append(0.0)
        probs = _softmax(logits)
        ent_step = -sum(p * math.log(max(1e-12, p)) for p in probs)

        for j, (u_idx, pos, scale, w_norm, q_g_pos) in enumerate(pk.options):
            pj = probs[j]
            dlp_dz = (1.0 if j == pk.chosen_idx else 0.0) - pj
            dent_dz = -pj * (math.log(max(1e-12, pj)) + ent_step)
            d_obj_dsc = (w_lp * dlp_dz + weight_ent * dent_dz) * inv_t
            d_base_ddiff = 1.0 - t_vals[j] * t_vals[j]

            d_ue_out[u_idx][pos] += d_obj_dsc * scale * d_base_ddiff
            d_ue_out[u_idx][2] -= d_obj_dsc * scale * d_base_ddiff
            d_prb_w -= d_obj_dsc * w_norm
            if q_g_pos != 0.0:
                d_w_vq += d_obj_dsc * q_g_pos

    grads[223] += d_prb_w * d_prb_w_d_raw
    grads[224] += d_w_vq * d_wvq_d_raw

    b1_off = HIDDEN_DIM * INPUT_DIM
    w2_off = b1_off + HIDDEN_DIM
    b2_off = w2_off + OUTPUT_DIM * HIDDEN_DIM

    for u_idx in range(n_elig):
        do = d_ue_out[u_idx]
        if do[0] == 0.0 and do[1] == 0.0 and do[2] == 0.0:
            continue
        hid = ue_hids[u_idx]
        feat = elig_feats[u_idx]
        d_hid = [0.0] * HIDDEN_DIM
        for o in range(OUTPUT_DIM):
            g_o = do[o]
            if g_o == 0.0:
                continue
            grads[b2_off + o] += g_o
            row2_off = w2_off + o * HIDDEN_DIM
            for h in range(HIDDEN_DIM):
                grads[row2_off + h] += g_o * hid[h]
                d_hid[h] += g_o * theta[row2_off + h]
        for h in range(HIDDEN_DIM):
            dh = d_hid[h] * (1.0 - hid[h] * hid[h])
            grads[b1_off + h] += dh
            row_off = h * INPUT_DIM
            for i in range(INPUT_DIM):
                grads[row_off + i] += dh * feat[i]


@dataclass
class CMDPTransition:
    batch: int
    elig_feats: List[List[float]]
    critic_feat: List[float]
    picks: List[_BU4PickStep]
    step_reward: float
    step_cost: float


class TrueCausalCMDPCollector:
    """Strictly causal stochastic rollout collector with EXACT decoupled CMDP `(step_reward, step_cost)`.

    Fixes all 3 bugs of `_SCI_PPORolloutCollector`:
      1. ZERO `lam_sla` contamination inside `step_reward` (pure reward vs pure cost decoupled);
      2. ZERO periodic grant bribe and ZERO dead-frame `+5.0 ms` bug;
      3. Installs an in-memory observer on `ledger.ues[u].observe_nwtt_egress` (ZERO edits to `vq_ledger.py`
         or `env.py`) to record exact NW-TT timely `async_event` completions with per-UE worst-UE fairness
         weighting into `step_reward`, and exact budget-normalized protected misses + buffered VQ Lyapunov
         drift into `step_cost`!
    """

    name = "std_rl_true_cmdp_collector"

    def __init__(
        self,
        theta: Sequence[float],
        temperature: float,
        rng_ns: str,
        rng_ep_tag: int,
        use_vq: bool = True,
        v_max: float = E3_7_V_MAX,
        safety_kappa: float = SAFETY_KAPPA,
        fair_boost: float = 0.65,
    ):
        self.theta = list(theta)
        self.temperature = float(temperature)
        self.rng_ns = rng_ns
        self.rng_ep_tag = int(rng_ep_tag)
        self.use_vq = bool(use_vq)
        self.v_max = float(v_max)
        self.safety_kappa = float(safety_kappa) if use_vq else 0.0
        self.fair_boost = float(fair_boost)
        self.prb_w = 0.08 * _softplus(self.theta[223])
        self.w_vq = _softplus(self.theta[224]) if use_vq else 0.0
        self.transitions: List[CMDPTransition] = []

        self._hooked_ledger_id: int = -1
        self._buf_q: List[float] = []
        self._prev_q_sq_sum: float = 0.0
        self._last_comp: List[int] = []
        self._last_miss: List[int] = []
        self._eps_buf: List[float] = []
        self._allowed_budget: List[int] = []
        self._pending_async_reward: float = 0.0
        self._async_timely_cnt: List[int] = []
        self._async_total_cnt: List[int] = []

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
        self._pending_async_reward = 0.0
        self._async_timely_cnt = [0] * n
        self._async_total_cnt = [0] * n
        for u in range(n):
            spec = cfg.class_of_ue(u)
            if spec.is_periodic and spec.is_protected_sla:
                self._eps_buf[u] = finite_horizon_buffered_miss_budget(
                    spec.sla_target_timely, spec.period_ns, self.safety_kappa, 5_000 * MS
                )
                self._allowed_budget[u] = max(
                    1, episode_allowed_miss_budget(spec.sla_target_timely, spec.period_ns, cfg.episode_duration_ns)
                )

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
                            # Fairness weight: boost lagging async UEs (aligned with async_worst_ue!)
                            rates = [
                                (self._async_timely_cnt[j] + 1.0) / float(self._async_total_cnt[j] + 1.5)
                                for j in async_ues
                            ]
                            mean_r = sum(rates) / float(max(1, len(rates)))
                            u_r = (self._async_timely_cnt[ue_id] + 1.0) / float(self._async_total_cnt[ue_id] + 1.5)
                            lag = max(0.0, mean_r - u_r)
                            self._async_timely_cnt[ue_id] += 1
                            self._pending_async_reward += 1.0 + self.fair_boost * (3.0 * lag + 0.20 * min(3.0, st_ref.vq_starvation))
                return _wrapped

            st.observe_nwtt_egress = _make_wrapped(u, st, orig_fn)  # type: ignore[method-assign]

    def _sync_vq_and_cost(self, ledger: HeteroVQLedger, cfg: CellConfig) -> Tuple[List[float], float]:
        miss_cost = 0.0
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
                if dm > 0:
                    # Exact budget-normalized miss cost: 1 PLC miss = 1/B_plc, 1 Vis miss = 1/B_vis
                    miss_cost += float(dm) / float(self._allowed_budget[u])
        cur_q_sq = 0.5 * sum(
            self._buf_q[u] * self._buf_q[u]
            for u in range(cfg.num_ues)
            if ledger.ues[u].spec.is_protected_sla
        )
        pos_drift = max(0.0, cur_q_sq - self._prev_q_sq_sum)
        self._prev_q_sq_sum = cur_q_sq
        # Smooth Lyapunov quadratic drift cost + exact discrete miss cost
        step_c = 1.40 * miss_cost + 0.08 * pos_drift + 0.015 * sum(
            self._buf_q[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla
        )
        return self._buf_q, step_c

    def _count_next_tscai(self, cut_ns: int, ledger: HeteroVQLedger, cfg: CellConfig) -> int:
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

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        self._attach_nwtt_observer(ledger, cfg)
        q_vec, settled_cost = self._sync_vq_and_cost(ledger, cfg)
        settled_async_rew = self._pending_async_reward
        self._pending_async_reward = 0.0

        # Attribute newly settled NW-TT rewards & SLA costs to the preceding decision transition
        if self.transitions:
            self.transitions[-1].step_reward += settled_async_rew
            self.transitions[-1].step_cost += settled_cost

        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
        n_elig = len(elig)
        plc_qs = [q_vec[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.name == "motion_plc"]
        vis_qs = [q_vec[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.name == "vision_sensor"]
        max_q = max(plc_qs + vis_qs, default=0.0)

        elig_feats: List[List[float]] = []
        ue_outs: List[List[float]] = []
        ue_meta: List[Tuple[int, int, int, bool, bool, float]] = []
        for u in elig:
            f = extract_hlg_causal_features(
                u=u,
                elig_count=n_elig,
                next_tscai_count=next_tscai,
                max_prot_debt=(max_q if self.use_vq else 0.0),
                batch=batch,
                cut_ns=cut_ns,
                ledger=ledger,
                channel=channel,
                cfg=cfg,
                use_vq=self.use_vq,
                ablation_mode=("full" if self.use_vq else "no_vq"),
                starv_scale=2.0,
                prot_gate_k=(3.0 if self.use_vq else 0.0),
            )
            if self.use_vq:
                f[15] = min(2.5, q_vec[u])
            else:
                f[15] = 0.0
            elig_feats.append(f)
            ue_outs.append(actor_forward_ue(self.theta, f)[1])
            st = ledger.ues[u]
            est_b, _ = st.estimate()
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            if st.spec.is_periodic:
                uncomp, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
            else:
                uncomp = (f[11] > 0.5) or (f[13] > 0.5)
                needs_u0 = f[12] > 0.5
            ue_meta.append((u, est_b, channel.public_mcs(u, batch), uncomp, needs_u0, rem_ms))

        # Rich 16-dimensional strictly causal state summary for decoupled Reward & Cost Critics
        plc_e = [m for m in ue_meta if ledger.ues[m[0]].spec.name == "motion_plc"]
        vis_e = [m for m in ue_meta if ledger.ues[m[0]].spec.name == "vision_sensor"]
        asy_e = [m for m in ue_meta if ledger.ues[m[0]].spec.name == "async_event"]
        mcs_vals = [m[2] for m in ue_meta]
        min_plc_rem = min((m[5] for m in plc_e), default=20.0) / 20.0
        min_vis_rem = min((m[5] for m in vis_e), default=30.0) / 30.0
        min_asy_rem = min((m[5] for m in asy_e), default=20.0) / 20.0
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
            len(plc_e) / 4.0,
            len(vis_e) / 4.0,
            len(asy_e) / 8.0,
            (sum(mcs_vals) / float(n_elig) - 5.0) / 11.0,
            (min(mcs_vals) - 5.0) / 11.0,
            min(3.0, max(plc_qs, default=0.0)) / 3.0,
            min(3.0, max(vis_qs, default=0.0)) / 3.0,
            min(6.0, sum(plc_qs) + sum(vis_qs)) / 6.0,
            plc_bud_rem,
            vis_bud_rem,
            min(1.5, min_plc_rem),
            min(1.5, min_vis_rem),
            min(1.5, min_asy_rem),
            min(3.0, max(asy_starvs, default=0.0)) / 3.0,
            next_tscai / 4.0,
            batch / float(max(1, cfg.total_batches)),
        ]

        chosen: List[GrantSpec] = []
        used_idx: set[int] = set()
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
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    scale = 0.35 + 0.65 * frac
                    w_norm = w / float(cfg.channel.prbs_per_slot)
                    finishes_now = cap_b >= est_b
                    if self.use_vq and ledger.ues[u].spec.is_protected_sla and not uncomp:
                        if finishes_now:
                            g_pos = 1.0 if pos == 0 else (0.0 if needs_u0 else E3_7_U1_DISCOUNT)
                        else:
                            g_pos = 1.0 if pos == 1 else 0.85
                        q_g_pos = q_vec[u] * g_pos
                    else:
                        q_g_pos = 0.0
                    l0, l1, lskip = ue_outs[u_idx]
                    diff = (l0 if pos == 0 else l1) - lskip
                    base_u = self.v_max * math.tanh(diff * inv_vmax)
                    sc = base_u * scale - self.prb_w * w_norm + self.w_vq * q_g_pos
                    opts.append((u_idx, pos, scale, w_norm, q_g_pos))
                    logits.append(sc * inv_t)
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
            lp = math.log(max(1e-12, probs[chosen_idx]))
            picks.append(_BU4PickStep(options=opts, chosen_idx=chosen_idx, old_log_prob=lp))
            if chosen_idx == len(opts):
                break
            u_idx, pos, _, w_norm, _ = opts[chosen_idx]
            u, est_b, m_now, uncomp, needs_u0, rem_ms = ue_meta[u_idx]
            w = w_list[chosen_idx]
            chosen.append((u, pos))
            used_idx.add(u_idx)
            cnt[pos] += 1
            free[pos] -= w

            # Pure physical efficiency penalty ONLY (ZERO periodic grant bribe, ZERO dead-frame reward!)
            prb_pen_step += 0.012 * w_norm
            cap_b = channel.width_table(m_now)[w]
            if ledger.ues[u].spec.is_periodic:
                if uncomp or (pos == 1 and needs_u0):
                    wasted_pen_step += 0.15
            else:
                req_ms = 4.65 if pos == 0 else 9.65
                if cap_b >= est_b and rem_ms < req_ms:
                    wasted_pen_step += 0.15

        if picks:
            self.transitions.append(
                CMDPTransition(
                    batch=batch,
                    elig_feats=elig_feats,
                    critic_feat=critic_feat,
                    picks=picks,
                    step_reward=-prb_pen_step - wasted_pen_step,
                    step_cost=0.0,
                )
            )

        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        return _order_slot_pair(u0_l, 0, batch, ledger, channel, cfg) + _order_slot_pair(
            u1_l, 1, batch, ledger, channel, cfg
        )
