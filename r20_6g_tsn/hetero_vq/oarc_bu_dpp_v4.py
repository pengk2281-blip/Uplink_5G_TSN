"""Stage C1 Algorithmic Innovation: Online Adaptive Risk-Calibrated Bounded-Utility Lyapunov-CBF (OARC-BU-DPP).

Standalone algorithmic module leaving ALL 11 Stage E4 and 13 Stage E4.1 SHA-256 locked files untouched.

Implements the three mathematically coupled online calibration components of Theorems 1-3:
1. Causal Online Discounted Link-Hazard & Feedback-RTT Estimator (`CausalRiskCalibrator`):
   Tracks strictly causal settled HARQ ACKs/NACKs (EWMA forgetting factor lambda_b), Empirical-Bernstein
   link failure UCB, causal observed HARQ feedback turnaround `obs_fb_rtt_ms`, and per-UE Online
   Conformal Risk Control state `theta_crc[u]` updated solely from settled `public_completed_periods`
   and `public_missed_periods` (`pub_ns < cut_ns`).
2. Unified Risk-Calibrated Lyapunov-DPP Modulation:
   - Adaptive finite-horizon safety buffer `kappa_u(t) = kappa_0 + rho_u(t)` driving `Q_u^rc(t)`
   - Dynamic bounded-utility envelope `V(t) = max(V_min, V_max / (1 + gamma_v * rho_bar(t)))`
     (strictly contracting Theorem 2's dominance threshold `Q_dom(t)` online with ZERO retraining!)
3. Predictive Remaining-Horizon Control Barrier (`Predictive-EDF-Lex-CBF`):
   Computes dynamic barrier margin `r_hard_u(t) in [r_min, B_u]` via Theorem 3's remaining-horizon
   Freedman/Empirical-Bernstein tail envelope, seamlessly collapsing to static `r_min = 2` on nominal
   traffic while expanding proactively under high-BLER, RTT-delay, or mid-episode non-stationary shocks.

Symmetric Fairness:
- `OARCBUHLGPolicy` equips frozen `E3.7` `bu4_hlg_buf_vq_rl` OR `bu4_rl_no_vq_buf_train` checkpoints
  with `OARC` (ZERO retraining!) and supports exact component ablations (`enable_dyn_v`,
  `enable_adapt_kappa`, `enable_pred_cbf`).
- `OARCRuleWrapper` equips the frozen `TRAIN`-selected non-learning rule `edflex_gvq_g1_h` with the
  EXACT SAME `CausalRiskCalibrator` so RL+VQ+OARC vs Rule+OARC is 100% symmetric.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import CellConfig, MS, PERIOD_NS, TrafficClassSpec, US, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import GrantSpec
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import (
    BoundedUtilityHLGLexCBFPolicy,
    DEFAULT_LEX_R_HARD,
    causal_periodic_feasibility,
    lex_cbf_tier_for_budget,
)
from r20_6g_tsn.hetero_vq.hlg_vq_rl import (
    episode_allowed_miss_budget,
    extract_hlg_causal_features,
    finite_horizon_buffered_miss_budget,
)
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_u01
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    ScalableEDFLexRuleAdapter,
    order_slot_grants_general,
)
from r20_6g_tsn.hetero_vq.stage_e3_3_v4 import SAFETY_KAPPA
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_U1_DISCOUNT, E3_7_V_MAX
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


@dataclass(frozen=True)
class OARCConfig:
    """Principled hyperparameters of Online Adaptive Risk Calibration (Theorems 1-3)."""

    # Discounted link-hazard estimator (prior b0=0.10, weight=40, lambda_b=0.992 -> W_eff ~ 125 TBs)
    # 99th-percentile nominal excursion is ~0.148 -> bler_deadband=0.048 keeps nominal false alarms <1%
    lambda_b: float = 0.992
    prior_b0: float = 0.10
    prior_weight: float = 40.0
    bler_deadband: float = 0.048
    fb_rtt_thresh_ms: float = 2.5  # nominal ACK turnaround is <= 1.0 ms; >2.5 ms detects delayed HARQ RTT
    # Online Conformal Risk Control (Theorem 1)
    eta_crc: float = 0.35
    theta_max: float = 2.5
    theta_deadband: float = 0.70  # ignore <= 2 normal sampling misses; activates only on genuine risk excess
    # Risk-to-control coupling (Theorem 2: Dynamic V(t) & Adaptive Buffer kappa_u(t))
    c_crc: float = 1.20
    c_bler: float = 30.0
    c_fb: float = 3.0
    gamma_v: float = 0.85
    v_max: float = E3_7_V_MAX
    v_min: float = 1.0
    kappa_0: float = SAFETY_KAPPA
    # Predictive Control Barrier (Theorem 3: Freedman / Bernstein remaining-horizon tail)
    r_min: int = DEFAULT_LEX_R_HARD
    z_tail: float = 1.645  # 95% one-sided Freedman/Bernstein tail factor (delta_risk = 0.05)
    # Component ablation switches (for Stage C1 mechanistic ablation)
    enable_dyn_v: bool = True
    enable_adapt_kappa: bool = True
    enable_pred_cbf: bool = True


class CausalRiskCalibrator:
    """Strictly causal online estimator for Theorems 1-3 (`pub_ns < cut_ns`, zero future leakage)."""

    def __init__(self, ocfg: OARCConfig = OARCConfig()):
        self.ocfg = ocfg
        self.n_ues: int = 0
        self.ep_dur_ns: int = 5_000 * MS
        # Discounted cell-wide HARQ link statistics
        self._ewma_nack: float = ocfg.prior_b0 * ocfg.prior_weight
        self._ewma_tb: float = ocfg.prior_weight
        self._prev_issued: List[int] = []
        self._prev_inflight_cnt: List[int] = []
        self._prev_retry_pending: List[int] = []
        self._retx_granted_prev: List[int] = []
        self._obs_fb_rtt_ms: float = 1.0
        # Per-UE Online Conformal Risk Control & Risk-Calibrated VQ state
        self.theta_crc: List[float] = []
        self.q_rc: List[float] = []
        self._last_comp: List[int] = []
        self._last_miss: List[int] = []
        self._allowed_budget: List[int] = []
        self._total_cycles: List[int] = []
        self._eps_nom: List[float] = []
        self._sigma_ref: List[float] = []
        # Diagnostics for transparency
        self.trace_v_t: List[float] = []
        self.trace_b_hat: List[float] = []
        self.trace_r_hard_plc_max: List[int] = []

    def reset(self, cfg: CellConfig) -> None:
        oc = self.ocfg
        n = cfg.num_ues
        self.n_ues = n
        self.ep_dur_ns = cfg.episode_duration_ns
        self._ewma_nack = oc.prior_b0 * oc.prior_weight
        self._ewma_tb = oc.prior_weight
        self._prev_issued = [0] * n
        self._prev_inflight_cnt = [0] * n
        self._prev_retry_pending = [0] * n
        self._retx_granted_prev = [0] * n
        self._obs_fb_rtt_ms = 1.0
        self.theta_crc = [0.0] * n
        self.q_rc = [0.0] * n
        self._last_comp = [0] * n
        self._last_miss = [0] * n
        self._allowed_budget = [0] * n
        self._total_cycles = [0] * n
        self._eps_nom = [0.0] * n
        self._sigma_ref = [0.0] * n
        self.trace_v_t = []
        self.trace_b_hat = []
        self.trace_r_hard_plc_max = []
        for u in range(n):
            spec = cfg.class_of_ue(u)
            if spec.is_periodic and spec.is_protected_sla:
                tau = spec.sla_target_timely
                self._eps_nom[u] = max(0.0, 1.0 - tau)
                self._total_cycles[u] = max(1, cfg.episode_duration_ns // spec.period_ns)
                self._allowed_budget[u] = episode_allowed_miss_budget(tau, spec.period_ns, cfg.episode_duration_ns)
                n_ref = max(1, (5_000 * MS) // spec.period_ns)
                self._sigma_ref[u] = math.sqrt(tau * (1.0 - tau) / float(n_ref))

    def observe_and_update(
        self,
        ledger: HeteroVQLedger,
        cfg: CellConfig,
    ) -> Tuple[List[float], float, List[int], float]:
        """Causally update HARQ hazard, feedback RTT, CRC dual state, Q_rc, V(t), and r_hard_u(t).

        Returns `(q_rc_vec, v_t, r_hard_vec, b_hat)`.
        """
        if self.n_ues != cfg.num_ues:
            self.reset(cfg)
        oc = self.ocfg

        # 1. Exact causal tracking of newly settled HARQ TBs, NACKs, and public ACK RTT
        settled_tbs = 0
        settled_nacks = 0
        for u in range(self.n_ues):
            st = ledger.ues[u]
            prev_done = self._prev_issued[u] - self._prev_inflight_cnt[u]
            cur_done = st.issued - len(st.inflight)
            d_tb = max(0, cur_done - prev_done)
            settled_tbs += d_tb
            expected_ret = max(0, self._prev_retry_pending[u] - self._retx_granted_prev[u])
            d_nack = max(0, st.retry_pending_count - expected_ret)
            settled_nacks += min(d_tb, d_nack)
            # Causal observed HARQ feedback turnaround from settled public BSR/ACK timestamps
            if st.bsr_public_ns > st.bsr_sample_ns >= 0:
                rtt_ms = (st.bsr_public_ns - st.bsr_sample_ns) / float(MS)
                if rtt_ms > self._obs_fb_rtt_ms:
                    self._obs_fb_rtt_ms = rtt_ms

        if settled_tbs > 0:
            decay = oc.lambda_b ** settled_tbs
            self._ewma_tb = decay * self._ewma_tb + float(settled_tbs)
            self._ewma_nack = decay * self._ewma_nack + float(settled_nacks)

        b_hat = self._ewma_nack / max(1e-9, self._ewma_tb)
        excess_bler = max(0.0, b_hat - oc.prior_b0 - oc.bler_deadband)
        excess_fb = 1.0 if self._obs_fb_rtt_ms > oc.fb_rtt_thresh_ms else 0.0

        # Empirical-Bernstein link UCB for Theorem 3
        n_eff = max(10.0, self._ewma_tb)
        ln_inv_d = math.log(20.0)  # delta_b = 0.05
        b_ucb = min(
            0.50,
            b_hat + math.sqrt(2.0 * max(1e-4, b_hat * (1.0 - b_hat)) * ln_inv_d / n_eff) + (2.0 * ln_inv_d) / (3.0 * n_eff),
        )

        # 2. Per-UE Online Conformal Risk Control (Theorem 1) & Adaptive Buffer Q_rc (Theorem 2)
        max_rho = 0.0
        r_hard_vec = [0] * self.n_ues
        for u in range(self.n_ues):
            st = ledger.ues[u]
            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                continue
            dc = st.public_completed_periods - self._last_comp[u]
            dm = st.public_missed_periods - self._last_miss[u]
            if dc > 0 or dm > 0:
                # Theorem 1 online conformal gradient step
                self.theta_crc[u] = max(
                    0.0,
                    min(oc.theta_max, self.theta_crc[u] + oc.eta_crc * (float(dm) - self._eps_nom[u] * float(dc))),
                )
            crc_excess = max(0.0, self.theta_crc[u] - oc.theta_deadband)
            rho_u = oc.c_crc * crc_excess + oc.c_bler * excess_bler + oc.c_fb * excess_fb
            if rho_u > max_rho:
                max_rho = rho_u

            # Adaptive buffered virtual queue update
            kappa_u = (oc.kappa_0 + rho_u) if oc.enable_adapt_kappa else oc.kappa_0
            tau = st.spec.sla_target_timely
            tau_buf = min(0.9985, tau + kappa_u * self._sigma_ref[u])
            eps_buf = max(0.0015, 1.0 - tau_buf)
            if dc > 0 or dm > 0:
                self.q_rc[u] = max(0.0, self.q_rc[u] + float(dm) - eps_buf * float(dc))
                self._last_comp[u] = st.public_completed_periods
                self._last_miss[u] = st.public_missed_periods

            # 3. Predictive Remaining-Horizon Control Barrier margin (Theorem 3)
            B_u = self._allowed_budget[u]
            if not oc.enable_pred_cbf:
                r_hard_vec[u] = oc.r_min
            else:
                n_rem = max(0, self._total_cycles[u] - st.public_completed_periods)
                # Tight-deadline periodic flows (<= 20 ms -> <= 3 HARQ attempts) face acute deferral/U1-RTT risk
                tight_dl = st.nominal_deadline_ns <= 20 * MS
                h_link = 0.0
                if excess_fb > 0.5:
                    h_link = b_ucb if tight_dl else 0.15 * b_ucb
                elif excess_bler > 0.0:
                    # Elevated BLER: tight-deadline flows cannot tolerate 1-batch deferral or U1 2-batch RTT;
                    # multi-slot Vision frames also face compounded fade+BLER risk and need earlier barrier entry
                    h_link = (1.20 * (b_ucb * b_ucb) + 0.18 * excess_bler) if tight_dl else (0.60 * (b_ucb * b_ucb) + 0.10 * excess_bler)
                h_crc = 0.0
                if crc_excess > 0.0 and st.public_completed_periods >= 10:
                    emp_rate = st.public_missed_periods / float(max(1, st.public_completed_periods))
                    h_crc = max(0.0, emp_rate - 0.65 * self._eps_nom[u])
                h_tot = min(0.35, max(h_link, h_crc))
                if h_tot <= 1e-6 or n_rem <= 0:
                    r_pred = oc.r_min
                else:
                    mu = float(n_rem) * h_tot
                    sig = math.sqrt(max(0.0, float(n_rem) * h_tot * (1.0 - h_tot)))
                    r_pred = int(math.ceil(mu + oc.z_tail * sig))
                r_hard_vec[u] = min(B_u, max(oc.r_min, r_pred))

        # Dynamic bounded-utility envelope V(t) (Theorem 2)
        if oc.enable_dyn_v:
            v_t = max(oc.v_min, oc.v_max / (1.0 + oc.gamma_v * max_rho))
        else:
            v_t = oc.v_max

        self.trace_v_t.append(v_t)
        self.trace_b_hat.append(b_hat)
        plc_rh = [r_hard_vec[u] for u in range(self.n_ues) if ledger.ues[u].spec.name == "motion_plc"]
        self.trace_r_hard_plc_max.append(max(plc_rh) if plc_rh else oc.r_min)
        return self.q_rc, v_t, r_hard_vec, b_hat

    def commit_observation(self, chosen: Sequence[GrantSpec], ledger: HeteroVQLedger) -> None:
        """Record pre-commit snapshot so next batch computes exact settled TBs & NACKs causally."""
        chosen_ues = {u for u, _ in chosen}
        for u in range(self.n_ues):
            st = ledger.ues[u]
            will_grant = u in chosen_ues
            # Note: `commit_grant` in env.py runs AFTER select_grants returns!
            # So `st.issued` and `len(st.inflight)` will each increment by 1 if `will_grant`,
            # leaving `issued - len(inflight)` unchanged at the end of batch t.
            # And if `will_grant` and `st.retry_debt_bytes > 0` and `st.retry_pending_count > 0`,
            # `commit_grant` will decrement `st.retry_pending_count` by 1.
            self._prev_issued[u] = st.issued + (1 if will_grant else 0)
            self._prev_inflight_cnt[u] = len(st.inflight) + (1 if will_grant else 0)
            self._prev_retry_pending[u] = st.retry_pending_count
            self._retx_granted_prev[u] = 1 if (will_grant and st.retry_debt_bytes > 0 and st.retry_pending_count > 0) else 0


class OARCBUHLGPolicy(BoundedUtilityHLGLexCBFPolicy):
    """OARC-BU-DPP Policy: Equips frozen `E3.7` 225-param checkpoints with Online Adaptive Risk Calibration.

    Zero retraining! Supports both full VQ-RL (`use_vq=True`) and matched `no_vq + OARC` (`use_vq=False,
    allow_lex_cbf_when_novq=True`), as well as exact component ablations via `OARCConfig`.
    """

    def __init__(
        self,
        theta: Sequence[float],
        use_vq: bool = True,
        name: str = "oarc_bu_dpp",
        ablation_mode: str = "full",
        oarc_cfg: OARCConfig = OARCConfig(),
        allow_lex_cbf_when_novq: bool = False,
    ):
        super().__init__(
            theta=theta,
            use_vq=use_vq,
            name=name,
            ablation_mode=ablation_mode,
            safety_kappa=oarc_cfg.kappa_0,
            v_max=oarc_cfg.v_max,
            lex_r_hard=oarc_cfg.r_min,
            u1_drift_discount=E3_7_U1_DISCOUNT,
            allow_lex_cbf_when_novq=allow_lex_cbf_when_novq,
            use_edf_lex=True,
            use_vq_urg=False,
        )
        self.oarc_cfg = oarc_cfg
        self.calibrator = CausalRiskCalibrator(oarc_cfg)

    def reset(self, cfg: CellConfig) -> None:
        super().reset(cfg)
        self.calibrator.reset(cfg)

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        q_rc, v_t, r_hard_vec, _ = self.calibrator.observe_and_update(ledger, cfg)
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            self.calibrator.commit_observation([], ledger)
            return []

        next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
        n_elig = len(elig)
        g_scale = 4.0 / float(max(1, cfg.channel.max_grants_per_batch))
        n_elig_eff = max(1, int(round(n_elig * g_scale)))
        next_tscai_eff = int(round(next_tscai * g_scale))

        use_cbf = self.ablation_mode != "no_vq" or self.allow_lex_cbf_when_novq
        max_prot_debt = 0.0 if self.ablation_mode == "no_vq" else max(
            (q_rc[j] for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla),
            default=0.0,
        )

        # Dynamic per-UE barrier tiers from Theorem 3's `r_hard_vec[u]`
        lex_tiers = [0] * cfg.num_ues
        if use_cbf:
            for u in range(cfg.num_ues):
                st = ledger.ues[u]
                if st.spec.is_periodic and st.spec.is_protected_sla:
                    lex_tiers[u] = lex_cbf_tier_for_budget(
                        self.calibrator._allowed_budget[u],
                        st.public_missed_periods,
                        r_hard_vec[u],
                    )

        link_stress = (self.calibrator._ewma_nack / max(1e-9, self.calibrator._ewma_tb) > self.oarc_cfg.prior_b0 + self.oarc_cfg.bler_deadband) or (
            self.calibrator._obs_fb_rtt_ms > self.oarc_cfg.fb_rtt_thresh_ms
        )
        fb_delayed = self.calibrator._obs_fb_rtt_ms > self.oarc_cfg.fb_rtt_thresh_ms

        ue_info: Dict[int, Tuple[float, float, float, int, int, float, float, bool, int]] = {}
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
                use_vq=self.use_vq,
                ablation_mode=self.ablation_mode,
                starv_scale=self.starv_scale,
                prot_gate_k=self.prot_gate_k,
            )
            if self.ablation_mode != "no_vq":
                feat[15] = min(2.5, q_rc[u])
            l_u0, l_u1, l_skip = self._forward_ue(feat)
            est_b, _ = st.estimate()
            m_now = channel.public_mcs(u, batch)
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            # Preserve exact E3.7 feasibility features under nominal link health; relax 4.65->4.30 ms
            # under detected link stress (elevated BLER or delayed HARQ RTT) so completable Batch-2
            # Attempt-3 periodic HARQ retries in [4.30, 4.65) ms are not falsely dropped!
            if link_stress and st.spec.is_periodic:
                uncompletable, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
            else:
                uncompletable = (feat[11] > 0.5) or (feat[13] > 0.5)
                needs_u0 = feat[12] > 0.5
            lyap_u0 = 0.0 if (self.vq_drift_weight <= 0.0 or uncompletable or not st.spec.is_protected_sla) else self.vq_drift_weight * q_rc[u]
            ct = 0 if (uncompletable or not st.spec.is_protected_sla) else lex_tiers[u]
            ue_info[u] = (l_u0, l_u1, l_skip, est_b, m_now, rem_ms, lyap_u0, needs_u0, ct)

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
                    l_u0, l_u1, l_skip, est_b, m_now, rem_ms, lyap_u0, needs_u0, ct = ue_info[u]
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    finishes_now = cap_b >= est_b
                    raw_l = l_u0 if pos == 0 else l_u1
                    # Theorem 2: Dynamic bounded RL utility. Applying V(t) to all Async utilities and
                    # negative protected logits preserves exact Q_dom(t) = (2V(t)+beta_prb)/(w_vq*g)
                    # while never suppressing positive protected-flow RL preference against low-PRB Async.
                    dl_u = raw_l - l_skip
                    if ledger.ues[u].spec.is_protected_sla and dl_u >= 0.0:
                        base_u = self.v_max * math.tanh(dl_u / self.v_max)
                    else:
                        base_u = v_t * math.tanh(dl_u * inv_vt)
                    gate_ok = not (pos == 1 and needs_u0)
                    if finishes_now:
                        g_pos = 1.0 if pos == 0 else (0.0 if needs_u0 else self.u1_drift_discount)
                    else:
                        g_pos = 1.0 if pos == 1 else 0.85
                    lb = lyap_u0 * g_pos
                    sc = base_u * (0.35 + 0.65 * frac) - self.prb_weight * (w * inv_prb) + lb
                    is_crit = 1 if (ct > 0 and gate_ok) else 0
                    if is_crit:
                        crit_u0_emerg = 1 if (pos == 0 and needs_u0) else 0
                        cliff_emerg = 1 if ct == 3 else 0
                        # Under elevated BLER / delayed HARQ RTT, U0 halves HARQ RTT (5 ms vs 10 ms)
                        # for compact tight-deadline flows (<=20 ms, single-slot) without preempting cliff-emergency UEs.
                        tight_harq_u0 = 1 if (link_stress and pos == 0 and finishes_now and ledger.ues[u].nominal_deadline_ns <= 20 * MS) else 0
                        edf_urg = -round(rem_ms, 2)
                        slot_pref = 1 if ((pos == 0 and finishes_now) or (pos == 1 and not finishes_now)) else 0
                        key: Tuple = (1, crit_u0_emerg, cliff_emerg, tight_harq_u0, edf_urg, slot_pref, sc + 0.1 * ct)
                    else:
                        key = (0, 0, 0, 0, 0.0, 0, sc)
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
        plan = order_slot_grants_general(u0_l, 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            u1_l, 1, batch, ledger, channel, cfg
        )
        self.calibrator.commit_observation(plan, ledger)
        return plan


class OARCRuleAdapter(ScalableEDFLexRuleAdapter):
    """100% Symmetric `OARC` wrapper for non-learning VQ-DPP rule (`edflex_gvq_g1_h + OARC`)."""

    def __init__(self, name: str = "oarc_edflex_rule", oarc_cfg: OARCConfig = OARCConfig()):
        super().__init__(name=name, safety_kappa=oarc_cfg.kappa_0, lex_r_hard=oarc_cfg.r_min)
        self.oarc_cfg = oarc_cfg
        self.calibrator = CausalRiskCalibrator(oarc_cfg)

    def reset(self, cfg: CellConfig) -> None:
        super().reset(cfg)
        self.calibrator.reset(cfg)

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        q_rc, v_t, r_hard_vec, _ = self.calibrator.observe_and_update(ledger, cfg)
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            self.calibrator.commit_observation([], ledger)
            return []
        max_q = max((q_rc[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla), default=0.0)
        gate_starv = 1.0 / (1.0 + 3.0 * max_q)
        # Scale rule's async utility identically by V(t) / V_max (Theorem 2 symmetry!)
        v_scale = v_t / self.oarc_cfg.v_max

        link_stress = (self.calibrator._ewma_nack / max(1e-9, self.calibrator._ewma_tb) > self.oarc_cfg.prior_b0 + self.oarc_cfg.bler_deadband) or (
            self.calibrator._obs_fb_rtt_ms > self.oarc_cfg.fb_rtt_thresh_ms
        )
        chosen: List[GrantSpec] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]

        for _ in range(cfg.channel.max_grants_per_batch):
            best_key: Tuple = (0, 0, 0, 0, 0.0, 0, -1e9)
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
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                    fin = cap_b >= est_b
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    uncomp, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
                    if st.spec.is_protected_sla:
                        if uncomp or (pos == 1 and needs_u0):
                            continue
                        base = self.base_plc if st.spec.name == "motion_plc" else self.base_vis
                        wq = self.w_plc if st.spec.name == "motion_plc" else self.w_vis
                        g_pos = (1.0 if pos == 0 else 0.75) if fin else (1.0 if pos == 1 else 0.85)
                        sc = (base + wq * q_rc[u]) * g_pos * (0.45 + 0.55 * frac) - self.prb_pen * w
                        ct = lex_cbf_tier_for_budget(self.calibrator._allowed_budget[u], st.public_missed_periods, r_hard_vec[u])
                        if ct > 0:
                            tight_harq_u0 = 1 if (link_stress and pos == 0 and fin and st.nominal_deadline_ns <= 20 * MS) else 0
                            key: Tuple = (
                                1,
                                1 if (pos == 0 and needs_u0) else 0,
                                1 if ct == 3 else 0,
                                tight_harq_u0,
                                -round(rem_ms, 2),
                                1 if ((pos == 0 and fin) or (pos == 1 and not fin)) else 0,
                                sc + 0.1 * ct,
                            )
                        else:
                            key = (0, 0, 0, 0, 0.0, 0, sc)
                    else:
                        if rem_ms < (4.65 if pos == 0 else 9.65) and fin:
                            continue
                        starv = 2.0 * math.tanh(st.vq_starvation / 2.0) * gate_starv
                        urg = max(0.5, min(2.0, 15.0 / max(5.0, rem_ms)))
                        sc = (self.v_async * v_scale) * (1.0 + self.w_fair * starv) * urg * (0.35 + 0.65 * frac) - self.prb_pen * w
                        key = (0, 0, 0, 0, 0.0, 0, sc)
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
        plan = order_slot_grants_general(u0_l, 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            u1_l, 1, batch, ledger, channel, cfg
        )
        self.calibrator.commit_observation(plan, ledger)
        return plan


# ---------------------------------------------------------------------------
# Non-Stationary Mid-Episode Regime Shift Generators (Strictly Exogenous!)
# ---------------------------------------------------------------------------

class NonStationaryBLERChannel(InFCorrelatedChannel):
    """Exogenous non-stationary wireless interference shock: BLER jumps at `shock_batch` (e.g. t = 2.5 s)."""

    def __init__(
        self,
        split: str,
        episode_id: int,
        num_ues: int,
        total_batches: int,
        cfg,
        bler_before: float = 0.10,
        bler_after: float = 0.25,
        shock_batch: int = 500,
        sinr_drop_after_db: float = 0.0,
    ):
        self.bler_before = float(bler_before)
        self.bler_after = float(bler_after)
        self.shock_batch = int(shock_batch)
        self.sinr_drop_after_db = float(sinr_drop_after_db)
        super().__init__(split, episode_id, num_ues, total_batches, cfg, 0.0)
        if sinr_drop_after_db != 0.0:
            shifted = InFCorrelatedChannel(f"{split}_nsdrop", episode_id, num_ues, total_batches, cfg, sinr_drop_after_db)
            for u in range(num_ues):
                for b in range(self.shock_batch, len(self.mcs_trace[u])):
                    self.mcs_trace[u][b] = shifted.mcs_trace[u][b]

    def decode_succeeds(self, ue: int, batch: int, pos: int, attempt: int) -> bool:
        b_cur = self.bler_before if batch < self.shock_batch else self.bler_after
        if b_cur <= 0.0:
            return True
        pub_m = self.public_mcs(ue, batch)
        act_m = self.actual_mcs(ue, batch)
        mismatch_mult = 1.6 if act_m < pub_m else (0.85 if act_m > pub_m else 1.0)
        base_bler = min(0.55, b_cur * mismatch_mult)
        bler = base_bler if attempt <= 1 else base_bler * (self.cfg.bler_retx_factor ** (attempt - 1))
        u = keyed_u01(self.ns_tag, self.episode_id, "crc", batch, pos, ue, attempt)
        return u >= bler


def build_nonstationary_scenario(
    ns_name: str, split: str, episode_id: int
) -> Tuple[CellConfig, Optional[list], InFCorrelatedChannel]:
    """Construct exogenous non-stationary mid-episode industrial shifts (t >= 2.5 s)."""
    from r20_6g_tsn.hetero_vq.physics import AppMessage, generate_workload

    base = make_v4_cell_config()
    half_ns = base.episode_duration_ns // 2
    half_batch = base.source_batches // 2

    if ns_name == "ns_bler_shock_25pct":
        ch = NonStationaryBLERChannel(split, episode_id, base.num_ues, base.total_batches, base.channel, 0.10, 0.25, half_batch, 0.0)
        return base, None, ch

    if ns_name == "ns_bler_fade_combo":
        ch = NonStationaryBLERChannel(split, episode_id, base.num_ues, base.total_batches, base.channel, 0.10, 0.22, half_batch, -2.5)
        return base, None, ch

    if ns_name == "ns_fade_storm_combo":
        msgs_first = [m for m in generate_workload(split, episode_id, base) if m.born_ns < half_ns]
        storm_classes = tuple(
            TrafficClassSpec(
                c.name, c.ue_ids, c.is_periodic,
                (20 * MS if not c.is_periodic else c.period_ns),
                c.payload_choices_B, c.deadline_choices_ns, c.sla_target_timely, c.is_protected_sla,
                c.arrival,
                (10 * MS if not c.is_periodic else c.min_gap_ns),
                (30 * MS if not c.is_periodic else c.max_gap_ns),
            )
            for c in base.classes
        )
        storm_cfg = CellConfig(base.episode_duration_ns, base.drain_duration_ns, storm_classes, base.channel, base.tsn, True)
        msgs_second = [m for m in generate_workload(f"{split}_nsstorm", episode_id, storm_cfg) if m.born_ns >= half_ns]
        raw = sorted(msgs_first + msgs_second, key=lambda m: (m.born_ns, m.ue, m.seq_in_ue))
        seq_cnt = [0] * base.num_ues
        merged = []
        for mid, m in enumerate(raw):
            sq = seq_cnt[m.ue]
            seq_cnt[m.ue] += 1
            merged.append(AppMessage(mid, m.ue, m.class_name, sq, m.born_ns, m.due_ns, m.app_bytes))
        ch = NonStationaryBLERChannel(split, episode_id, base.num_ues, base.total_batches, base.channel, 0.10, 0.18, half_batch, -3.0)
        return base, merged, ch

    raise ValueError(f"unknown ns_name={ns_name!r}")
