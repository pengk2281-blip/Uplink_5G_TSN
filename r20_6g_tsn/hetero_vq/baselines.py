"""Matched strictly-causal baselines, 1-step VQ-DPP, and 2-step causal lookahead probe."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import CellConfig, DECISION_OFFSET_NS, MS, PERIOD_NS
from r20_6g_tsn.hetero_vq.env import GrantSpec
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


def _order_slot_pair(
    pair: List[int],
    pos: int,
    batch: int,
    ledger: HeteroVQLedger,
    channel: InFCorrelatedChannel,
    cfg: CellConfig,
) -> List[GrantSpec]:
    """Order up to 2 UEs within a single slot so smaller completable packet isn't starved of PRBs."""
    if len(pair) <= 1:
        return [(u, pos) for u in pair]
    u0, u1 = pair[0], pair[1]
    w0 = channel.min_width_for_bytes(
        channel.public_mcs(u0, batch), ledger.ues[u0].estimate()[0], cfg.channel.prbs_per_slot
    )
    w1 = channel.min_width_for_bytes(
        channel.public_mcs[u1] if False else channel.public_mcs(u1, batch),
        ledger.ues[u1].estimate()[0],
        cfg.channel.prbs_per_slot,
    )
    # If total desired width exceeds 51 PRBs and the second UE needs a small grant (<= 22 PRBs)
    # while the first wants almost the whole slot (> 35 PRBs), size the compact UE first so BOTH transmit.
    if w0 + w1 > cfg.channel.prbs_per_slot and w1 <= 22 and w0 > 35:
        return [(u1, pos), (u0, pos)]
    return [(u0, pos), (u1, pos)]


class EDFPolicy:
    """Standard Earliest-Deadline-First baseline (channel-blind, TSN-gate-blind, VQ-blind)."""

    name = "edf"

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
        ranked = sorted(
            elig,
            key=lambda u: (
                ledger.ues[u].estimated_remaining_ns(cut_ns),
                0 if ledger.ues[u].retry_debt_bytes > 0 else 1,
                (u - batch) % cfg.num_ues,
            ),
        )
        u0_list = ranked[:2]
        u1_list = ranked[2:4]
        return _order_slot_pair(u0_list, 0, batch, ledger, channel, cfg) + _order_slot_pair(
            u1_list, 1, batch, ledger, channel, cfg
        )


class MaxCIPolicy:
    """Channel-opportunistic / Proportional-Fair baseline (SLA-blind, TSN-gate-blind)."""

    name = "max_ci_pf"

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

        def score(u: int) -> float:
            st = ledger.ues[u]
            mcs = channel.public_mcs(u, batch)
            b_per_prb = channel.width_table(mcs)[10] / 10.0
            wait_ms = 0.0 if st.since_ns is None else max(0.0, (cut_ns - st.since_ns) / float(MS))
            return b_per_prb * (1.0 + 0.06 * wait_ms)

        ranked = sorted(elig, key=lambda u: (-score(u), (u - batch) % cfg.num_ues))
        u0_list = ranked[:2]
        u1_list = ranked[2:4]
        return _order_slot_pair(u0_list, 0, batch, ledger, channel, cfg) + _order_slot_pair(
            u1_list, 1, batch, ledger, channel, cfg
        )


class ChannelGateEDFPolicy:
    """Strong non-VQ cross-layer rule: combines urgency, MCS efficiency, fragment ratio, and U0/U1 TSN gate."""

    name = "channel_gate_edf"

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

        class_boost = {"motion_plc": 1.35, "vision_sensor": 1.15, "async_event": 1.0}

        def base_priority(u: int) -> float:
            st = ledger.ues[u]
            rem_ms = max(1.0, st.estimated_remaining_ns(cut_ns) / float(MS))
            mcs = channel.public_mcs(u, batch)
            eff = channel.width_table(mcs)[10] / 250.0  # ~0.45 .. 1.70
            comp = 1.0 + 0.65 * st.completion_ratio()
            retx = 1.30 if st.retry_debt_bytes > 0 else 1.0
            return class_boost[st.spec.name] * comp * retx * (eff ** 0.55) * (15.0 / rem_ms)

        top = sorted(elig, key=lambda u: (-base_priority(u), (u - batch) % cfg.num_ues))[:4]
        if len(top) <= 2:
            return _order_slot_pair(top, 0, batch, ledger, channel, cfg)

        # Assign UEs that can finish in 1 slot and have tight TSN gate slack to U0;
        # assign multi-grant first-fragment UEs to U1.
        def u0_affinity(u: int) -> float:
            st = ledger.ues[u]
            est_b, _ = st.estimate()
            cap_full = channel.width_table(channel.public_mcs(u, batch))[cfg.channel.prbs_per_slot]
            completable_now = 1.0 if cap_full >= est_b else 0.0
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            gate_need = 1.5 if rem_ms <= 10.5 else 0.4
            return completable_now * gate_need + (0.6 if st.spec.name == "motion_plc" else 0.0)

        by_u0 = sorted(top, key=lambda u: (-u0_affinity(u), -base_priority(u)))
        u0_list = by_u0[:2]
        u1_list = by_u0[2:4]
        return _order_slot_pair(u0_list, 0, batch, ledger, channel, cfg) + _order_slot_pair(
            u1_list, 1, batch, ledger, channel, cfg
        )


@dataclass
class MyopicVQDPPPolicy:
    """Standard 1-step wireless Lyapunov Drift-Plus-Penalty scheduler (radio-myopic VQ-DPP).

    Uses causal VQ states (vq_sla_debt, retry_debt, vq_starvation), 1-step public MCS efficiency,
    and radio deadline urgency, without multi-step TSN gate phase or 2-batch fragment lookahead.
    """

    v_async: float = 1.15
    w_sla_plc: float = 7.5
    w_sla_vision: float = 5.5
    w_fair: float = 0.75
    prb_penalty: float = 0.018
    name: str = "myopic_vq_dpp"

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
        rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
        urgency = min(2.6, 14.0 / max(3.5, rem_ms))

        if st.spec.name == "motion_plc":
            q_weight = 1.30 + self.w_sla_plc * st.vq_sla_debt
        elif st.spec.name == "vision_sensor":
            q_weight = 0.85 + self.w_sla_vision * st.vq_sla_debt + 0.40 * st.completion_ratio()
        else:
            q_weight = self.v_async + self.w_fair * st.vq_starvation

        if st.retry_debt_bytes > 0:
            q_weight *= 1.35

        util = q_weight * served_frac * urgency - self.prb_penalty * w
        return util, w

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

        return chosen


@dataclass
class GateAwareVQDPPPolicy(MyopicVQDPPPolicy):
    """Cross-domain TSN-gate-aware 1-step VQ-DPP heuristic (aligns U0/U1 with TAS window)."""

    name: str = "gate_vq_dpp"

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
        req_ms = 4.75 if pos == 0 else 9.75

        if st.spec.is_periodic and finishes_now and rem_ms < req_ms - 0.35:
            timely_factor = 0.08
        elif st.spec.is_periodic and not finishes_now and rem_ms < 4.75:
            timely_factor = 0.10
        else:
            timely_factor = min(2.4, 14.0 / max(3.5, rem_ms))

        if st.spec.name == "motion_plc":
            q_weight = 1.30 + self.w_sla_plc * st.vq_sla_debt
        elif st.spec.name == "vision_sensor":
            q_weight = 0.85 + self.w_sla_vision * st.vq_sla_debt + 0.55 * st.completion_ratio()
        else:
            q_weight = self.v_async + self.w_fair * st.vq_starvation

        if st.retry_debt_bytes > 0:
            q_weight *= 1.35

        gate_align = 1.0
        if finishes_now and 4.65 <= rem_ms <= 10.2:
            gate_align = 1.35 if pos == 0 else 0.35
        elif not finishes_now and pos == 1:
            gate_align = 1.12

        return q_weight * served_frac * timely_factor * gate_align - self.prb_penalty * w, w


@dataclass
class TwoStepCausalLookaheadPolicy:
    """Strictly causal 2-batch MDP rollout over VQ state, TSCAI schedule, Markov MCS, HARQ, and TSN gate.

    Uses ZERO future arrival/channel/CRC oracle: only public ledger, public TSCAI periodic grid,
    public_mcs(b), public_mean_mcs, and known AR(1) rho / BLER / TSN gate schedule.
    Evaluates contended joint rollout R_b(A_b) + gamma * V_{b+1}(s_hat_{b+1}(A_b)).
    """

    v_async: float = 1.15
    w_sla_plc: float = 9.5
    w_sla_vision: float = 7.2
    w_fair: float = 0.75
    prb_shadow_price: float = 0.016
    gamma: float = 0.98
    name: str = "two_step_vq_lookahead"

    def reset(self, cfg: CellConfig) -> None:
        self._myopic_helper = GateAwareVQDPPPolicy(
            v_async=self.v_async,
            w_sla_plc=self.w_sla_plc,
            w_sla_vision=self.w_sla_vision,
            w_fair=self.w_fair,
            prb_penalty=self.prb_shadow_price,
        )

    def _ue_weight(self, u: int, ledger: HeteroVQLedger, extra_comp: float = 0.0) -> float:
        st = ledger.ues[u]
        comp = min(0.99, st.completion_ratio() + extra_comp)
        if st.spec.name == "motion_plc":
            w = 1.35 + self.w_sla_plc * (st.vq_sla_debt + 0.04)
        elif st.spec.name == "vision_sensor":
            w = 0.90 + self.w_sla_vision * st.vq_sla_debt + 0.60 * comp
        else:
            w = self.v_async + self.w_fair * st.vq_starvation
        if st.retry_debt_bytes > 0:
            w *= 1.35
        return w

    def _expected_next_mcs(self, u: int, batch: int, channel: InFCorrelatedChannel, cfg: CellConfig) -> int:
        rho = cfg.channel.temporal_rho
        m_now = channel.public_mcs(u, batch)
        m_bar = channel.public_mean_mcs(u)
        pred = int(round(rho * m_now + (1.0 - rho) * m_bar))
        return max(cfg.channel.min_mcs, min(cfg.channel.max_mcs, pred))

    def _causal_survival_prob(self, u: int, rem_ms_nominal: float, req_ms: float, ledger: HeteroVQLedger) -> float:
        """Causal probability that completing at +req_ms meets deadline given public deadline distribution."""
        st = ledger.ues[u]
        if st.spec.is_periodic:
            return 1.0 if rem_ms_nominal >= req_ms else 0.0
        # Stochastic class: average survival across public deadline_choices_ns (e.g. 15ms and 20ms)
        base_d_ms = st.nominal_deadline_ns / float(MS)
        surv = 0.0
        for d_ns in st.spec.deadline_choices_ns:
            eff_rem = rem_ms_nominal + (d_ns / float(MS) - base_d_ms)
            if eff_rem >= req_ms:
                surv += 1.0
            elif eff_rem >= req_ms - 2.0:
                surv += 0.35  # sub-5ms SR arrival phase margin
        return max(0.12, surv / float(len(st.spec.deadline_choices_ns)))

    def _is_action_feasible(
        self,
        u: int,
        pos: int,
        free_prbs: int,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> bool:
        """Check multi-step causal completion feasibility (prunes sunk-cost uncompletable periodic grants)."""
        st = ledger.ues[u]
        est_b, _ = st.estimate()
        if est_b <= 0 or free_prbs <= 0:
            return False
        if not st.spec.is_periodic:
            # Never hard-lockout stochastic UEs; weight smoothly via _causal_survival_prob
            return True
        m_now = channel.public_mcs(u, batch)
        w = channel.min_width_for_bytes(m_now, est_b, free_prbs)
        cap_b = channel.width_table(m_now)[w]
        rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)

        if cap_b >= est_b:
            req_ms = 4.65 if pos == 0 else 9.65
            return rem_ms >= req_ms

        # Partial fragment: remaining bytes MUST be completable in batch + 1 (or b+2) before deadline!
        rem_after = est_b - cap_b
        m_next = self._expected_next_mcs(u, batch, channel, cfg)
        cap_next = channel.width_table(m_next)[cfg.channel.prbs_per_slot]
        if rem_after <= cap_next:
            return rem_ms >= 9.65
        return rem_ms >= 14.65 and rem_after <= 2 * cap_next

    def _evaluate_joint_plan(
        self,
        plan: Sequence[GrantSpec],
        elig: Sequence[int],
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> float:
        """Compute R_b(plan) + gamma * V_{b+1}(contended causal post-decision state at b+1)."""
        free0 = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt0 = [0, 0]
        sched0: Dict[int, Tuple[int, int, int]] = {}  # u -> (pos, w, cap_b)

        r_now = 0.0
        for u, pos in plan:
            if len(sched0) >= cfg.channel.max_grants_per_batch:
                break
            if u in sched0 or pos not in (0, 1):
                continue
            if cnt0[pos] >= cfg.channel.max_grants_per_slot or free0[pos] <= 0:
                continue
            est_b, _ = ledger.ues[u].estimate()
            if est_b <= 0:
                continue
            m_now = channel.public_mcs(u, batch)
            w = channel.min_width_for_bytes(m_now, est_b, free0[pos])
            if w <= 0:
                continue
            cap_b = channel.width_table(m_now)[w]
            if cap_b <= 0:
                continue

            cnt0[pos] += 1
            free0[pos] -= w
            sched0[u] = (pos, w, cap_b)

            st = ledger.ues[u]
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            weight = self._ue_weight(u, ledger)
            p_ack = 1.0 - (
                cfg.channel.bler_init * cfg.channel.bler_retx_factor
                if st.retry_debt_bytes > 0
                else cfg.channel.bler_init
            )

            r_now -= self.prb_shadow_price * w
            if cap_b >= est_b:
                req_ms = 4.68 if pos == 0 else 9.68
                p_surv = self._causal_survival_prob(u, rem_ms, req_ms, ledger)
                r_now += weight * p_ack * p_surv

        # Build causal post-decision state at batch + 1 (cut_next = cut_ns + 5.0 ms)
        # Tuple: (u, rem_bytes_1, rem_ms_1, weight_1, m_next, prob_scale)
        pool_next: List[Tuple[int, int, float, float, int, float]] = []

        for u in elig:
            st = ledger.ues[u]
            est_b, _ = st.estimate()
            rem_ms_1 = st.estimated_remaining_ns(cut_ns) / float(MS) - 5.0
            if st.spec.is_periodic and rem_ms_1 < 4.65:
                # Periodic contract cycle cannot finish even in U0(b+1)
                continue
            if not st.spec.is_periodic and rem_ms_1 < -1.0:
                continue
            m_next = self._expected_next_mcs(u, batch, channel, cfg)
            p_ack0 = 1.0 - (
                cfg.channel.bler_init * cfg.channel.bler_retx_factor
                if st.retry_debt_bytes > 0
                else cfg.channel.bler_init
            )

            if u not in sched0:
                pool_next.append((u, est_b, rem_ms_1, self._ue_weight(u, ledger), m_next, 1.0))
            else:
                pos, _, cap_b = sched0[u]
                if cap_b < est_b:
                    # Remaining Fragment 2 (if Fragment 1 ACKed)
                    rem_after = est_b - cap_b
                    extra_c = cap_b / float(max(1, st.nominal_msg_ip_bytes))
                    pool_next.append(
                        (u, rem_after, rem_ms_1, self._ue_weight(u, ledger, extra_c), m_next, p_ack0)
                    )
                elif pos == 0 and (1.0 - p_ack0) > 1e-6:
                    # U0 NACK is causally visible at b+1 and can be retransmitted in U0(b+1)!
                    # (U1 NACK is still in-flight at b+1, so U1 gets NO b+1 retx!)
                    pool_next.append(
                        (u, est_b, rem_ms_1, self._ue_weight(u, ledger) * 1.25, m_next, 1.0 - p_ack0)
                    )

        # Add known public TSCAI periodic arrivals occurring between cut_ns and cut_ns + 5.0 ms
        cut_next = cut_ns + PERIOD_NS
        scheduled_or_pooled = {item[0] for item in pool_next}
        for u in range(cfg.num_ues):
            if u in scheduled_or_pooled:
                continue
            st = ledger.ues[u]
            if not st.spec.is_periodic or st.phase_anchor_ns is None:
                continue
            # Check if a periodic release rel_k satisfies cut_ns < rel_k + 400us <= cut_next and rel_k < horizon
            period = st.spec.period_ns
            if cut_next < st.phase_anchor_ns + 400_000:
                continue
            k = (cut_next - 400_000 - st.phase_anchor_ns) // period
            rel_k = st.phase_anchor_ns + k * period
            if 0 <= rel_k < cfg.episode_duration_ns and cut_ns < rel_k + 400_000 <= cut_next:
                rem_ms_new = (rel_k + st.nominal_deadline_ns - cut_next) / float(MS)
                m_next = self._expected_next_mcs(u, batch, channel, cfg)
                pool_next.append(
                    (u, st.nominal_msg_ip_bytes, rem_ms_new, self._ue_weight(u, ledger), m_next, 1.0)
                )

        # Simulate contended greedy allocation in batch + 1 (max 2 grants U0, max 2 grants U1)
        free1 = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt1 = [0, 0]
        used1: set[int] = set()
        v_next = 0.0
        p_ack1 = 1.0 - cfg.channel.bler_init

        for _ in range(cfg.channel.max_grants_per_batch):
            best_sc = 0.0
            best_pick: Tuple[int, int, int, float] | None = None
            for idx_p, (u, rem_b, rem_ms_1, w_prio, m_nx, p_sc) in enumerate(pool_next):
                if idx_p in used1:
                    continue
                for pos1 in (0, 1):
                    if cnt1[pos1] >= cfg.channel.max_grants_per_slot or free1[pos1] <= 0:
                        continue
                    w1 = channel.min_width_for_bytes(m_nx, rem_b, free1[pos1])
                    cap1 = channel.width_table(m_nx)[w1]
                    if cap1 <= 0:
                        continue
                    if cap1 >= rem_b:
                        req1 = 4.68 if pos1 == 0 else 9.68
                        p_s1 = self._causal_survival_prob(u, rem_ms_1, req1, ledger)
                        if p_s1 <= 0.0:
                            continue
                        val = p_sc * (w_prio * p_ack1 * p_s1 - self.prb_shadow_price * w1)
                    else:
                        # Still needs batch + 2 U0 (rem_ms_1 >= 9.68)
                        p_s2 = self._causal_survival_prob(u, rem_ms_1, 9.68, ledger)
                        if p_s2 <= 0.0:
                            continue
                        prog = cap1 / float(max(1, rem_b))
                        val = p_sc * (0.82 * w_prio * prog * p_ack1 * p_s2 - self.prb_shadow_price * w1)
                    # urgency tie-breaker in b+1
                    urg_adj = val * (1.0 + 2.5 / max(4.0, rem_ms_1))
                    if urg_adj > best_sc:
                        best_sc = urg_adj
                        best_pick = (idx_p, pos1, w1, val)
            if best_pick is None:
                break
            idx_p, pos1, w1, val = best_pick
            used1.add(idx_p)
            cnt1[pos1] += 1
            free1[pos1] -= w1
            v_next += val

        # Residual survival value for slack items not yet served in b+1, discounted by b+2 congestion
        overflow_items = [
            (u, rem_b, rem_ms_1, w_prio, m_nx, p_sc)
            for idx_p, (u, rem_b, rem_ms_1, w_prio, m_nx, p_sc) in enumerate(pool_next)
            if idx_p not in used1
        ]
        cong_disc = min(1.0, 2.8 / float(max(1, len(overflow_items))))
        for u, rem_b, rem_ms_1, w_prio, m_nx, p_sc in overflow_items:
            rem_ms_2 = rem_ms_1 - 5.0
            cap_nx = channel.width_table(m_nx)[cfg.channel.prbs_per_slot]
            needed_batches = 1 if rem_b <= cap_nx else 2
            min_req_2 = 4.68 if needed_batches == 1 else 9.68
            p_s2 = self._causal_survival_prob(u, rem_ms_2, min_req_2, ledger)
            if p_s2 > 0.0:
                w_est = min(102, channel.min_width_for_bytes(m_nx, rem_b, cfg.channel.prbs_per_slot))
                v_next += 0.55 * cong_disc * p_sc * max(
                    0.0, w_prio * p_ack1 * p_s2 - self.prb_shadow_price * w_est
                )

        return r_now + self.gamma * v_next

    def _build_greedy_plan(
        self,
        elig: Sequence[int],
        mode: str,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        chosen: List[GrantSpec] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]

        for _ in range(cfg.channel.max_grants_per_batch):
            best_sc = -1e9
            best_item: Tuple[int, int, int] | None = None
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u in elig:
                    if u in used:
                        continue
                    if not self._is_action_feasible(u, pos, free[pos], batch, cut_ns, ledger, channel, cfg):
                        continue
                    st = ledger.ues[u]
                    est_b, _ = st.estimate()
                    m_now = channel.public_mcs(u, batch)
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    finishes = cap_b >= est_b
                    rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                    weight = self._ue_weight(u, ledger)

                    p_surv_g = self._causal_survival_prob(
                        u, rem_ms, (4.68 if pos == 0 else 9.68) if finishes else 9.68, ledger
                    )
                    sc = (
                        weight
                        * p_surv_g
                        * min(1.0, cap_b / float(max(1, est_b)))
                        * (14.0 / max(4.0, rem_ms))
                    )
                    sc -= self.prb_shadow_price * w

                    if finishes and rem_ms <= 10.2:
                        sc *= 1.45 if pos == 0 else 0.30
                    elif not finishes:
                        # Multi-grant Fragment 1: boost right before 2-batch cliff (9.7..15.2 ms) in U1!
                        if 9.65 <= rem_ms <= 15.2:
                            sc *= 1.55 if mode == "cliff" else 1.25
                        if pos == 1:
                            sc *= 1.18
                        elif rem_ms > 15.0:
                            sc *= 0.82

                    if mode == "harq_u0" and st.spec.name == "motion_plc" and pos == 0 and rem_ms <= 15.2:
                        sc *= 1.40
                    elif mode == "preclear" and not st.spec.is_periodic and finishes:
                        sc *= 1.30
                    elif (
                        mode == "fade_defer"
                        and st.vq_sla_debt <= 1e-6
                        and rem_ms >= 18.5
                        and m_now < channel.public_mean_mcs(u) - 1
                    ):
                        sc *= 0.45

                    if sc > best_sc:
                        best_sc = sc
                        best_item = (u, pos, w)
            if best_item is None or best_sc <= -0.2:
                break
            u, pos, w = best_item
            chosen.append((u, pos))
            used.add(u)
            cnt[pos] += 1
            free[pos] -= w

        # Intra-slot compact-first ordering within U0 and U1
        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        return _order_slot_pair(u0_l, 0, batch, ledger, channel, cfg) + _order_slot_pair(
            u1_l, 1, batch, ledger, channel, cfg
        )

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

        if not hasattr(self, "_myopic_helper"):
            self.reset(cfg)

        candidates: List[List[GrantSpec]] = [
            self._myopic_helper.select_grants(batch, cut_ns, ledger, channel, cfg)
        ]
        for mode in ("feasi", "cliff", "harq_u0", "preclear", "fade_defer"):
            plan = self._build_greedy_plan(elig, mode, batch, cut_ns, ledger, channel, cfg)
            if plan not in candidates:
                candidates.append(plan)

        # Also test swapping U0 <-> U1 roles on the feasible plan
        base_p = candidates[1] if len(candidates) > 1 else candidates[0]
        if len(base_p) >= 2:
            swapped = [(u, 1 - p) for u, p in base_p]
            if swapped not in candidates:
                candidates.append(swapped)

        best_val = -1e18
        best_plan = candidates[0]
        for plan in candidates:
            val = self._evaluate_joint_plan(plan, elig, batch, cut_ns, ledger, channel, cfg)
            if val > best_val:
                best_val = val
                best_plan = plan

        return best_plan


def build_default_e1_policies() -> List[object]:
    return [
        EDFPolicy(),
        MaxCIPolicy(),
        ChannelGateEDFPolicy(),
        MyopicVQDPPPolicy(),
        GateAwareVQDPPPolicy(),
        TwoStepCausalLookaheadPolicy(),
    ]
