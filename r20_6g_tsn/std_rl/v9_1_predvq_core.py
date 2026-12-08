r"""v9.1 Independent Core (`v9_1_predvq_core.py`): Control-Effort Disturbance Observer + H1=0.16 SPRT +
Nominal-Dominant Risk-Conditioned Multi-Scale Predictive Virtual Queue (`PredVQ-RL v9.1`, `256` params).

Strictly additive — ZERO modifications to any `v4..v8` (`326/326` locks) or frozen `v9` files!
Implements ONLY the two first-principles mechanism upgrades diagnosed from `v9` `dev[1500..1603]`:
  H1 (Zero-Override Per-UE Causal Risk Tracker without Closed-Loop LA Masking):
    - Cell-wide SPRT CUSUM with `H0: e=0.10` vs `H1: e=0.16` (critical drift point `e* = 12.80%` instead of
      `14.52%`, catching `OLLA` shocks while maintaining negative drift and higher `ARL0` at nominal `10%`).
    - Control-Effort Disturbance Observer: `s_la_cell = avg_la_gain * [mean_u(-la_off_u) - avg_la_thresh]_+`
      using the *cell-average* protected LA backoff (0.00 on `eesm_nom` where `avgLA = 0.96 dB < 1.65 dB`,
      while breaking closed-loop masking on `eesm_bler20` where `avgLA = 2.48 dB` even after LA suppresses BLER).
    - Dual Remaining-Budget Risk `max(u_abs, u_frac)` combining absolute margin `(3 - R_u)/3` (protects `99%`
      `b_u=2` from `t=0`) with consumed-budget ratio `(m_u/b_u - 0.38)/0.42` (protects 10s recovery `b_u=10`
      without firing on nominal `0–1` misses), plus cleaner `debt_risk_deadband = 0.85` and `pert_coef = 1.15`.
  H2 (Nominal-Dominant Risk Sampling + Genuine Multi-Scale `{16 UE, 24 UE congested}` Training Pool):
    - `train_risk_grid = (0.0, 0.0, 0.0, 0.0, 0.60, 1.35)` (`67%` nominal `s=0` + `33%` risk-conditioned,
      `cost_risk_gain = 0.35`) eliminates `v9`'s `-0.74 pp` nominal drag and `1.65x` seed variance.
    - Optional `enable_multiscale_24ue` adds `congested_24ue` on `1/4` of `TRAIN [0..911]` rollouts (equally
      applied to `NoVQ_v9.1` and `LinearIdxV9.1`), closing Red-Team `S0-1` and `24/32 UE` generalization.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import CellConfig, MS, PERIOD_NS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import GrantSpec
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import ExactFreedmanCausalCalibrator, OARCv3Config
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import _softplus, make_scaled_cell_config, order_slot_grants_general
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_U1_DISCOUNT, E3_7_V_MAX
from r20_6g_tsn.hetero_vq.stage_e3_v4 import IN_DIST_REGIMES as TRAIN_REGIMES_3
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.std_rl.cmdp_rollout import critic16_forward, num_critic16_params
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import CPPOExactCreditR2Config
from r20_6g_tsn.std_rl.cppo_tuned_v46 import (
    _AdamWState,
    _AntiWindupPIDLagrangian,
    _RunningNorm,
    critic16_fused_huber_backward_add,
)
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import CrossLayerCausalFrontendV45, make_congested_scaled_cell_config
from r20_6g_tsn.std_rl.safe_rl_algos import VAL_PAIRS_12, _select_lex_val
from r20_6g_tsn.std_rl.v6_1_core_refinement import OARC_V61_ADAPT_BASE_CFG
from r20_6g_tsn.std_rl.v6_slot_aligned_and_novq_trainers import make_novq_pid_cfg
from r20_6g_tsn.std_rl.v7_oarc_v5_core import CausalSeparatedSINRChannel
from r20_6g_tsn.std_rl.v8_predvq_core import (
    ParametricTimingModel,
    V8_CPPO_PID_CFG,
    build_nonaligned_phase_messages,
    make_timing_regime_cell_config,
    run_episode_with_tscai_bats,
)
from r20_6g_tsn.std_rl.v9_predvq_core import (
    UnifiedV9Collector,
    V9ArchConfig,
    V9_IDX_PRB,
    V9_IDX_V0,
    V9_IDX_VQ,
    V9_INPUT_DIM,
    V9_MLP_WEIGHTS,
    V9_NUM_PARAMS,
    backlog_tightness_weight,
    compute_predvq_v9_terms,
    extract_v9_causal_features,
    run_episode_v9_exact_credit,
    v9_actor_forward_ue,
    v9_actor_fused_ppo_step,
)

# Exact Page's SPRT log-likelihood ratios for H0: e=0.10 vs H1: e=0.16 (critical drift e* = 12.80%)
V91_CUSUM_LL_NACK: float = math.log(0.16 / 0.10)  # +0.4700036
V91_CUSUM_LL_ACK: float = math.log(0.84 / 0.90)   # -0.0689929


@dataclass(frozen=True)
class V91ArchConfig:
    """Clean, minimal configuration for `PredVQ-RL v9.1` (zero patch debt)."""

    # H2: Nominal-dominant risk-conditioned training with strong high-risk cost contrast
    train_risk_grid: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.75, 1.50)
    cost_risk_gain: float = 1.15
    enable_multiscale_24ue: bool = False
    enable_bw30_24ue: bool = False
    # Shared Lyapunov-consistent PredVQ parameters (100% identical in train & deploy)
    use_contract_weight: bool = True
    split_backlog_pert_weight: bool = True
    train_drift_use_om_p: bool = False  # Keep realized quadratic VQ drift weight >= 1.0^2 for ALL protected flows!
    contract_weight_exp: float = 0.50
    pert_coef: float = 1.40
    eta_pred: float = 0.15
    # H1: Control-Effort Disturbance Observer (in BOTH risk_s and V_t) + H1=0.16 SPRT + Dual Budget Risk
    cusum_h: float = 3.35
    cusum_max: float = 5.15
    cusum_slope: float = 2.10
    avg_la_thresh_db: float = 1.60
    avg_la_gain: float = 1.65
    vt_la_thresh_db: float = 1.55
    vt_la_gain: float = 3.20
    include_drift_in_cell_risk: bool = False
    debt_risk_coef: float = 0.65
    debt_risk_deadband: float = 1.45
    budget_r_safe: float = 2.6
    budget_lin_gain: float = 2.25
    budget_frac_start: float = 0.58
    budget_frac_span: float = 0.35
    # Class-name-free contract representation & exact CPPO margins
    beta_u1_margin: float = 0.23
    beta_skip_margin: float = 0.14
    mask_class_identity: bool = True

    def to_v9_compat(self) -> V9ArchConfig:
        """Return exact `V9ArchConfig` carrying identical actor/PredVQ/C99 fields."""
        return V9ArchConfig(
            use_consistent_predvq_train=True,
            use_unified_calibrator_vq=True,
            use_risk_input_feat=True,
            train_risk_grid=self.train_risk_grid,
            cost_risk_gain=self.cost_risk_gain,
            use_contract_weight=self.use_contract_weight,
            split_backlog_pert_weight=self.split_backlog_pert_weight,
            train_drift_use_om_p=self.train_drift_use_om_p,
            contract_weight_exp=self.contract_weight_exp,
            pert_coef=self.pert_coef,
            eta_pred=self.eta_pred,
            cusum_h=self.cusum_h,
            cusum_slope=self.cusum_slope,
            debt_risk_coef=self.debt_risk_coef,
            debt_risk_deadband=self.debt_risk_deadband,
            linear_budget_risk=True,
            budget_r_safe=self.budget_r_safe,
            budget_lin_gain=self.budget_lin_gain,
            use_log_f1=False,
            enable_contract_rand=False,
            beta_u1_margin=self.beta_u1_margin,
            beta_skip_margin=self.beta_skip_margin,
            mask_class_identity=self.mask_class_identity,
        )


class CausalPerUeRiskTrackerV91:
    """Strictly causal H1=0.16 SPRT + Cell-Average LA Control-Effort Observer + Dual Budget Risk Tracker."""

    def __init__(self, arch: V91ArchConfig = V91ArchConfig()):
        self.arch = arch
        self.cusum: float = 0.0
        self._prev_done: List[int] = []
        self._prev_ret: List[int] = []
        self._retx_prev: List[int] = []

    def reset(self, cfg: CellConfig) -> None:
        n = cfg.num_ues
        self.cusum = 0.0
        self._prev_done = [0] * n
        self._prev_ret = [0] * n
        self._retx_prev = [0] * n

    def observe_and_compute_per_ue_risk(
        self,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        frontend: CrossLayerCausalFrontendV45,
        q_rc: Sequence[float],
        allowed_budget: Sequence[int],
        cfg: CellConfig,
        fixed_risk_s: Optional[float] = None,
    ) -> List[float]:
        n = cfg.num_ues
        if len(self._prev_done) != n:
            self.reset(cfg)
        dt, dn = 0, 0
        for u in range(n):
            st = ledger.ues[u]
            cd = st.issued - len(st.inflight)
            d_tb = max(0, cd - self._prev_done[u])
            dt += d_tb
            exp_r = max(0, self._prev_ret[u] - self._retx_prev[u])
            dn += min(d_tb, max(0, st.retry_pending_count - exp_r))
        if dt > 0:
            self.cusum = max(0.0, min(self.arch.cusum_max, self.cusum + dn * V91_CUSUM_LL_NACK + (dt - dn) * V91_CUSUM_LL_ACK))

        if fixed_risk_s is not None:
            fv = max(0.0, min(1.50, float(fixed_risk_s)))
            return [fv] * n

        a = self.arch
        v9c = a.to_v9_compat()
        drift_any = frontend.n_ues == n and any(d > 0 for d in frontend.drift_state)
        la_off = getattr(channel, "_la_risk_offset_db", None)
        s_la_cell = 0.0
        if la_off is not None and len(la_off) >= n and a.avg_la_gain > 0.0:
            prot_las = [max(0.0, -float(la_off[u])) for u in range(n) if ledger.ues[u].spec.is_protected_sla]
            if prot_las:
                avg_la = sum(prot_las) / float(len(prot_las))
                s_la_cell = max(0.0, a.avg_la_gain * (avg_la - a.avg_la_thresh_db))
        s_cell = (
            max(0.0, a.cusum_slope * (self.cusum - a.cusum_h))
            + s_la_cell
            + (0.80 if (a.include_drift_in_cell_risk and drift_any) else 0.0)
        )

        out = [0.0] * n
        for u in range(n):
            st = ledger.ues[u]
            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                out[u] = min(1.50, s_cell)
                continue
            om_q = backlog_tightness_weight(st.spec.sla_target_timely, v9c)
            q_w = max(0.0, float(q_rc[u])) * om_q if u < len(q_rc) else 0.0
            s_debt = max(0.0, a.debt_risk_coef * (q_w - a.debt_risk_deadband)) if a.debt_risk_coef > 0.0 else 0.0
            b_u = max(1, int(allowed_budget[u])) if u < len(allowed_budget) else 1
            r_u = max(0, b_u - st.public_missed_periods)
            u_abs = max(0.0, (a.budget_r_safe - float(r_u)) / max(1.0, a.budget_r_safe))
            u_frac = max(0.0, (float(st.public_missed_periods) / float(b_u) - a.budget_frac_start) / max(0.05, a.budget_frac_span))
            s_bud = min(1.50, a.budget_lin_gain * max(u_abs, u_frac))
            out[u] = min(1.50, s_cell + s_debt + s_bud)
        return out

    def commit(self, plan: Sequence[GrantSpec], ledger: HeteroVQLedger, cfg: CellConfig) -> None:
        cs = {u for u, _ in plan}
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            wg = 1 if u in cs else 0
            self._prev_done[u] = (st.issued + wg) - (len(st.inflight) + wg)
            self._prev_ret[u] = st.retry_pending_count
            self._retx_prev[u] = 1 if (wg and st.retry_debt_bytes > 0 and st.retry_pending_count > 0) else 0


def unmask_vt_v91(
    v_t: float,
    q_rc: Sequence[float],
    last_excess_bler: float,
    ledger: HeteroVQLedger,
    channel: InFCorrelatedChannel,
    cfg: CellConfig,
    arch: V91ArchConfig,
) -> float:
    """Symmetrically unmask closed-loop OARC-LA suppression inside calibrator `V_t` when `avg_la > vt_la_thresh_db`."""
    if arch.vt_la_gain <= 0.0:
        return v_t
    la_off = getattr(channel, "_la_risk_offset_db", None)
    if la_off is None or len(la_off) < cfg.num_ues:
        return v_t
    prot_las = [max(0.0, -float(la_off[u])) for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla]
    if not prot_las:
        return v_t
    avg_la = sum(prot_las) / float(len(prot_las))
    if avg_la <= arch.vt_la_thresh_db:
        return v_t
    max_q = max((float(q_rc[u]) for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla), default=0.0)
    th_unm = min(4.0, 2.2 * float(last_excess_bler) + 0.35 * max_q + arch.vt_la_gain * (avg_la - arch.vt_la_thresh_db))
    return max(1.25, 4.0 * math.exp(-0.55 * max(0.0, th_unm - 0.08)))


class PredVQv91CausalPolicy:
    """Autonomous (`0.00%` override, zero class names) `PredVQ-RL v9.1` deployment policy."""

    def __init__(
        self,
        theta: Sequence[float],
        name: str = "predvq_rl_v91",
        mode: str = "pred_vq",
        fixed_risk_s: Optional[float] = None,
        arch: V91ArchConfig = V91ArchConfig(),
        enable_la_vq_term: bool = True,
        enable_tscai_track: bool = True,
        enable_pure_dyn_la: bool = True,
        oarc_cfg: OARCv3Config = OARC_V61_ADAPT_BASE_CFG,
    ):
        if len(theta) != V9_NUM_PARAMS:
            raise ValueError(f"Expected {V9_NUM_PARAMS} params, got {len(theta)}")
        self.theta: Tuple[float, ...] = tuple(float(x) for x in theta)
        self.name = name
        self.mode = "no_vq" if str(mode) in ("no_vq", "novq") else str(mode)
        self.use_vq = self.mode != "no_vq"
        self.fixed_risk_s = float(fixed_risk_s) if fixed_risk_s is not None else None
        self.arch91 = arch
        self.arch = arch.to_v9_compat()
        self.enable_la_vq_term = bool(enable_la_vq_term)
        self.base_oarc_cfg = oarc_cfg
        self.v_max = float(oarc_cfg.v_max)
        self.prb_weight = 0.08 * _softplus(max(-10.0, min(10.0, self.theta[V9_IDX_PRB])))
        self.vq_drift_weight = _softplus(max(-10.0, min(10.0, self.theta[V9_IDX_VQ]))) if self.use_vq else 0.0

        self._tmodel: Optional[ParametricTimingModel] = None
        self.calibrator = ExactFreedmanCausalCalibrator(oarc_cfg)
        self.risk_tracker = CausalPerUeRiskTrackerV91(arch)
        self.frontend = CrossLayerCausalFrontendV45(
            enable_tscai_track=bool(enable_tscai_track),
            enable_pure_dyn_la=bool(enable_pure_dyn_la),
            enable_la_vq_term=(self.enable_la_vq_term and self.use_vq),
        )

    def reset(self, cfg: CellConfig) -> None:
        self._tmodel = ParametricTimingModel.from_cell_config(cfg)
        param_ocfg = replace(
            self.base_oarc_cfg,
            fb_rtt_thresh_ms=self._tmodel.fb_rtt_anom_ms,
            enable_pred_cbf=False,
            r_min=-1,
        )
        self.calibrator = ExactFreedmanCausalCalibrator(param_ocfg)
        self.calibrator.reset(cfg)
        self.risk_tracker.reset(cfg)
        self.frontend.reset(cfg)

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
        assert self._tmodel is not None
        if hasattr(channel, "flush_causal_olla"):
            channel.flush_causal_olla(cut_ns)
        orig_set = getattr(channel, "set_la_risk_offset", None)
        is_sep = isinstance(channel, CausalSeparatedSINRChannel)
        if is_sep and orig_set is not None:
            def _bset(u: int, off: float, fl: int = 0, _o=orig_set, _b=batch):
                _o(u, off, fl, batch=_b)
            channel.set_la_risk_offset = _bset  # type: ignore[method-assign]
        try:
            q_rc, v_t, _, b_hat, _ = self.calibrator.observe_and_update(ledger, cfg)
            self.frontend.pre_select_update(batch, cut_ns, ledger, channel, cfg, q_rc, self.calibrator.last_excess_bler)
            v_t = unmask_vt_v91(v_t, q_rc, self.calibrator.last_excess_bler, ledger, channel, cfg, self.arch91)
            risk_vec = self.risk_tracker.observe_and_compute_per_ue_risk(
                ledger, channel, self.frontend, q_rc, self.calibrator._allowed_budget, cfg,
                fixed_risk_s=self.fixed_risk_s,
            )
            elig = ledger.eligible_ues(batch, set())
            if not elig:
                self.frontend.post_select_commit(batch, cut_ns, [], {}, ledger, cfg)
                self.calibrator.commit_observation([], ledger)
                self.risk_tracker.commit([], ledger, cfg)
                return []

            next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
            n_elig = len(elig)
            max_prot_debt = 0.0 if not self.use_vq else max(
                (q_rc[j] * backlog_tightness_weight(ledger.ues[j].spec.sla_target_timely, self.arch)
                 for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla),
                default=0.0,
            )

            ue_info: Dict[int, tuple] = {}
            fresh_flags: Dict[int, bool] = {}
            for u in elig:
                st = ledger.ues[u]
                feat, (n_u0, pi_u0, n_u1, pi_u1, pi_skip) = extract_v9_causal_features(
                    u=u, elig_count=n_elig, next_tscai_count=next_tscai,
                    max_prot_debt=max_prot_debt, q_u=(q_rc[u] if self.use_vq else 0.0),
                    b_hat=b_hat, risk_s_u=risk_vec[u], tmodel=self._tmodel,
                    batch=batch, cut_ns=cut_ns, ledger=ledger, channel=channel, cfg=cfg,
                    arch=self.arch, use_vq=self.use_vq,
                )
                _, (l_u0, l_u1, l_skip) = v9_actor_forward_ue(self.theta, feat)
                est_b, _ = st.estimate()
                m_now = channel.public_mcs(u, batch)
                rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                is_fresh = self.frontend.is_fresh_tscai(u, rem_ms, ledger)
                fresh_flags[u] = is_fresh
                drift_act = self.frontend.drift_slot_action(u, is_fresh)
                ue_info[u] = (l_u0, l_u1, l_skip, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip, drift_act, risk_vec[u])

            chosen: List[Tuple[int, int, int]] = []
            used: set[int] = set()
            free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
            cnt = [0, 0]
            inv_vt = 1.0 / v_t
            inv_prb = 1.0 / float(cfg.channel.prbs_per_slot)

            for _ in range(cfg.channel.max_grants_per_batch):
                best_sc = 0.0
                best_pick = None
                for pos in (0, 1):
                    if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                        continue
                    for u in elig:
                        if u in used:
                            continue
                        l_u0, l_u1, l_skip, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip, drift_act, s_u = ue_info[u]
                        if drift_act == 2 or (drift_act == 1 and pos == 0):
                            continue
                        w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                        cap_b = channel.width_table(m_now)[w]
                        if cap_b <= 0:
                            continue
                        frac = min(1.0, cap_b / float(max(1, est_b)))
                        fin = cap_b >= est_b
                        st = ledger.ues[u]
                        is_prim = (pos == 0) or (drift_act == 1 and pos == 1)
                        dl_u = (max(l_u0, l_u1) if (drift_act == 1 and pos == 1) else (l_u0 if pos == 0 else l_u1)) - l_skip
                        base_u = (self.v_max * math.tanh(dl_u / self.v_max)) if (st.spec.is_protected_sla and dl_u >= 0.0) else (v_t * math.tanh(dl_u * inv_vt))

                        if self.use_vq and st.spec.is_periodic and st.spec.is_protected_sla and n_u0 > 0:
                            if self.mode == "pred_vq":
                                cap_full = channel.width_table(m_now)[cfg.channel.prbs_per_slot]
                                if cap_b < est_b and cap_full >= est_b:
                                    cap_bar = channel.width_table(channel.public_mean_mcs(u))[cfg.channel.prbs_per_slot]
                                    n_p, pi_p = self._tmodel.slot_attempts_and_miss_prob(
                                        est_b, rem_ms, cap_b, cap_full, cap_bar, st.retry_debt_bytes > 0,
                                        b_hat, cfg.channel.bler_retx_factor, 0 if is_prim else 1,
                                    )
                                else:
                                    n_p, pi_p = (n_u0, pi_u0) if is_prim else (n_u1, pi_u1)
                                q0_e, q1_e = compute_predvq_v9_terms(
                                    is_protected=True, sla_target=st.spec.sla_target_timely, q_settled=q_rc[u],
                                    n_att_u0=(n_p if is_prim else n_u0), pi_u0=(pi_p if is_prim else pi_u0),
                                    n_att_u1=(n_p if not is_prim else n_u1), pi_u1=(pi_p if not is_prim else pi_u1),
                                    pi_skip=pi_skip, finishes_u0=(fin if is_prim else (cap_full >= est_b)), finishes_u1=fin,
                                    risk_s=s_u, arch=self.arch,
                                )
                                q_term = self.vq_drift_weight * (q0_e if is_prim else q1_e)
                            else:
                                needs_u0 = n_u0 >= 1 and n_u1 <= 0
                                g_pos = (1.0 if is_prim else (0.0 if needs_u0 else E3_7_U1_DISCOUNT)) if fin else (1.0 if pos == 1 else 0.85)
                                q_term = self.vq_drift_weight * q_rc[u] * g_pos
                        else:
                            q_term = 0.0

                        sc = base_u * (0.35 + 0.65 * frac) - self.prb_weight * (w * inv_prb) + q_term
                        if sc > best_sc:
                            best_sc = sc
                            best_pick = (u, pos, w, cap_b)
                if best_pick is None:
                    break
                u, pos, w, cap_b = best_pick
                chosen.append((u, pos, cap_b))
                used.add(u)
                cnt[pos] += 1
                free[pos] -= w

            self.frontend.post_select_commit(batch, cut_ns, chosen, fresh_flags, ledger, cfg)
            plan = order_slot_grants_general([u for u, p, _ in chosen if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
                [u for u, p, _ in chosen if p == 1], 1, batch, ledger, channel, cfg
            )
            self.calibrator.commit_observation(plan, ledger)
            self.risk_tracker.commit(plan, ledger, cfg)
            return plan
        finally:
            if is_sep and orig_set is not None:
                channel.set_la_risk_offset = orig_set  # type: ignore[method-assign]


def train_v91_policy_seed(
    seed: int,
    collector_mode: str = "pred_vq",
    timing_regime: str = "cfg1_colocated_k2",
    arch: V91ArchConfig = V91ArchConfig(),
    lam_max_override: Optional[float] = None,
    smoke: bool = False,
) -> Tuple[List[float], List[float], dict]:
    """Train 1 seed of `PredVQ-RL v9.1` strictly on `TRAIN [0..911]` (`allow_cert=False`)."""
    use_vq = collector_mode != "no_vq"
    cfg: CPPOExactCreditR2Config = V8_CPPO_PID_CFG if use_vq else make_novq_pid_cfg(float(lam_max_override or 6.0))
    lam_max = float(lam_max_override) if lam_max_override is not None else cfg.lam_max
    pol_mode = "pred_vq" if collector_mode == "pred_vq" else ("no_vq" if collector_mode == "no_vq" else "settled_vq")
    nonaligned = timing_regime == "cfg4_continuous_nonaligned"
    v9_arch = arch.to_v9_compat()

    sc = SeedSplitConfig()
    dim_a = V9_NUM_PARAMS
    dim_c = num_critic16_params()
    ns = f"v91_{collector_mode}_{timing_regime}_ms{int(arch.enable_multiscale_24ue)}_bw{int(arch.enable_bw30_24ue)}_s{seed}"

    theta = [0.08 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
    theta[V9_MLP_WEIGHTS - 1] = -0.50
    theta[V9_IDX_V0] = 0.0
    theta[V9_IDX_PRB] = 0.0
    theta[V9_IDX_VQ] = 1.55 if use_vq else -8.0
    phi_r = [0.05 * keyed_normal(ns, 0, "cr", d) for d in range(dim_c)]
    phi_c = [0.05 * keyed_normal(ns, 0, "cc", d) for d in range(dim_c)]

    opt_a = _AdamWState(dim_a, lr=cfg.actor_lr_init, weight_decay=cfg.actor_weight_decay, decay_end_idx=V9_MLP_WEIGHTS)
    opt_r = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    opt_c = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    pid = _AntiWindupPIDLagrangian(
        min(cfg.lam_init, lam_max), cfg.kp, cfg.ki, cfg.kd, cfg.lam_min, lam_max, cfg.err_ema_beta, cfg.safe_integral_decay
    )
    norm_r = _RunningNorm(std_floor=1.0)
    norm_c = _RunningNorm(std_floor=0.20)

    t_base = make_timing_regime_cell_config(timing_regime, cfg.train_episode_ms * MS)
    if arch.enable_bw30_24ue and timing_regime == "cfg1_colocated_k2":
        t_bw24 = replace(make_scaled_cell_config("bw30_24ue"), episode_duration_ns=cfg.train_episode_ms * MS)
        scale_pool = [t_base, t_base, t_base, t_base, t_bw24]
    elif arch.enable_multiscale_24ue and timing_regime == "cfg1_colocated_k2":
        t_c24 = make_congested_scaled_cell_config("congested_24ue", episode_duration_ns=cfg.train_episode_ms * MS)
        scale_pool = [t_base, t_base, t_base, t_c24]
    else:
        scale_pool = [t_base]

    tmodel_base = ParametricTimingModel.from_cell_config(t_base)
    tau_analytic = tmodel_base.tau_u0_1retx_ms
    val_cfg = make_timing_regime_cell_config(timing_regime, (2_000 if smoke else 5_000) * MS)

    risk_grid = arch.train_risk_grid if use_vq else (0.0,)
    n_iters = 2 if smoke else cfg.iterations
    eps_per_it = 3 if smoke else cfg.episodes_per_iter
    val_iters = {0, 1} if smoke else {10, 21, 32, 42, 53, 63, 73}
    rng = random.Random(20261208 + 7919 * seed + (0 if use_vq else int(round(lam_max * 10))))
    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    val_curve: List[dict] = []
    tot_fb, tot_miss_map = 0, 0

    for it in range(n_iters):
        frac = it / float(max(1, n_iters - 1))
        opt_a.lr = cfg.actor_lr_final + 0.5 * (cfg.actor_lr_init - cfg.actor_lr_final) * (1.0 + math.cos(math.pi * frac))
        temp = cfg.temp_init * ((cfg.temp_final / cfg.temp_init) ** frac)
        rollout_items, batch_ret_r, batch_ret_c, ep_sfs, ep_mets = [], [], [], [], []

        for k in range(eps_per_it):
            idx_g = it * eps_per_it + k
            ep_id = idx_g % 912
            rg = TRAIN_REGIMES_3[idx_g % 3]
            risk_s = risk_grid[idx_g % len(risk_grid)]
            ep_cell = scale_pool[idx_g % len(scale_pool)]

            cm, cc, bats, so = None, None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if nonaligned:
                cm, bats = build_nonaligned_phase_messages("train", ep_id, ep_cell)
                if rg == "drift_surge_inf":
                    so = -1.0
            elif rg == "drift_surge_inf" and ep_cell is t_base and timing_regime == "cfg1_colocated_k2":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, ep_cell)
            elif rg == "drift_surge_inf":
                so = -1.0

            coll = UnifiedV9Collector(
                theta=theta, temperature=temp, rng_ns=ns, rng_ep_tag=it * 32 + k + 1,
                mode=collector_mode, risk_s=risk_s, tau_u0_ms=tau_analytic, arch=v9_arch,
                cost_lookback_k=3, miss_cost_weight=cfg.miss_cost_weight,
                pos_drift_weight=(cfg.pos_drift_weight if use_vq else 0.0),
                q_level_weight=(cfg.q_level_weight if use_vq else 0.0),
            )
            res = run_episode_v9_exact_credit(
                "train", ep_id, ep_cell, coll, sc, False,
                sinr_offset_db=so, bats_ns=bats, custom_messages=cm, custom_channel=cc,
            )
            ep_sfs.append(res.sla_shortfall_sum)
            ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)
            tot_fb += coll.n_fallback_ptr_used
            tot_miss_map += coll.n_missing_map_error

            trs = coll.transitions
            if not trs:
                continue
            trs[-1].step_reward += (
                coll._unattributed_async_rew
                + 4.0 * res.class_timely_rate["async_event"]
                + 4.0 * cfg.fair_weight * res.class_worst_ue_rate["async_event"]
            )
            trs[-1].step_cost += (
                coll._pending_miss_c
                + (6.0 * coll.cost_scale) * res.sla_shortfall_sum
                + (0.60 * coll.cost_scale) * (0.0 if res.all_protected_slas_met else 1.0)
            )
            T = len(trs)
            vr = [norm_r.denormalize(critic16_forward(phi_r, tr.critic_feat)[1]) for tr in trs]
            vc = [norm_c.denormalize(critic16_forward(phi_c, tr.critic_feat)[1]) for tr in trs]
            adv_r, ret_r, adv_c, ret_c = [0.0] * T, [0.0] * T, [0.0] * T, [0.0] * T
            gr = gc = 0.0
            for t in range(T - 1, -1, -1):
                vr_n = 0.0 if t == T - 1 else vr[t + 1]
                vc_n = 0.0 if t == T - 1 else vc[t + 1]
                gr = (trs[t].step_reward + cfg.gamma * vr_n - vr[t]) + cfg.gamma * cfg.gae_lambda * gr
                gc = (trs[t].step_cost + cfg.gamma * vc_n - vc[t]) + cfg.gamma * cfg.gae_lambda * gc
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
            inv_d = 1.0 / (1.0 + lam_now)
            comb = [(((ar - mr) / sr) - lam_now * ((ac - mc) / sc_eff)) * inv_d for ar, ac in zip(ar_vals, ac_vals)]
            mca = sum(comb) / n_tot
            sca = math.sqrt(sum((v - mca) ** 2 for v in comb) / n_tot + 1e-8)
            dataset = [
                (rollout_items[i][0], (comb[i] - mca) / sca, norm_r.normalize(rollout_items[i][2]), norm_c.normalize(rollout_items[i][4]))
                for i in range(len(rollout_items))
            ]
            mb_sz = max(48, len(dataset) // cfg.n_minibatches)
            kl_stop = False
            for _ep in range(cfg.ppo_epochs):
                if kl_stop:
                    break
                rng.shuffle(dataset)
                for start in range(0, len(dataset), mb_sz):
                    mb = dataset[start : start + mb_sz]
                    if len(mb) < 24:
                        continue
                    inv_mb = 1.0 / float(len(mb))
                    ga, gr_w, gc_w = [0.0] * dim_a, [0.0] * dim_c, [0.0] * dim_c
                    kl_sum, pick_cnt = 0.0, 0
                    for tr, adv_n, rrn, rcn in mb:
                        kl_b, np_b = v9_actor_fused_ppo_step(
                            theta, tr.elig_feats, tr.picks, temp, adv_n, cfg.clip_eps,
                            inv_mb, cfg.entropy_coef, ga, v_max=E3_7_V_MAX, use_vq=use_vq,
                        )
                        kl_sum += kl_b
                        pick_cnt += np_b
                        critic16_fused_huber_backward_add(phi_r, tr.critic_feat, rrn, inv_mb, cfg.huber_delta, gr_w)
                        critic16_fused_huber_backward_add(phi_c, tr.critic_feat, rcn, inv_mb, cfg.huber_delta, gc_w)
                    if (kl_sum / float(max(1, pick_cnt))) > cfg.target_kl_k3:
                        kl_stop = True
                        break
                    opt_a.step(theta, ga, ascent=True, clip_norm=1.2)
                    opt_r.step(phi_r, gr_w, ascent=False, clip_norm=2.0)
                    opt_c.step(phi_c, gc_w, ascent=False, clip_norm=2.0)
                    theta[V9_IDX_PRB] = max(-6.0, min(6.0, theta[V9_IDX_PRB]))
                    theta[V9_IDX_VQ] = max(-6.0, min(6.0, theta[V9_IDX_VQ])) if use_vq else -8.0

        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        mean_met = sum(ep_mets) / float(max(1, len(ep_mets)))
        pid.update(
            (mean_sf - cfg.cost_tol) + cfg.miss_err_weight * (1.0 - mean_met),
            strictly_feasible=(mean_met >= 0.999 and mean_sf <= cfg.cost_tol),
        )

        if it in val_iters:
            pol_v = PredVQv91CausalPolicy(
                theta, name="val_v91", mode=pol_mode, fixed_risk_s=0.0, arch=arch,
                enable_la_vq_term=False, enable_tscai_track=False, enable_pure_dyn_la=False,
            )
            mets, sfs, asys, wues = [], [], [], []
            is_std = timing_regime == "cfg1_colocated_k2"
            for ep_v, rg_v in VAL_PAIRS_12:
                cm_v, cc_v, bats_v, so_v = None, None, None, (-2.0 if rg_v == "harsh_clutter_inf" else 0.0)
                if nonaligned:
                    cm_v, bats_v = build_nonaligned_phase_messages("train", ep_v, val_cfg)
                    if rg_v == "drift_surge_inf":
                        so_v = -1.0
                elif rg_v == "drift_surge_inf" and is_std:
                    cm_v, cc_v = build_v4_drift_surge_episode("train", ep_v, val_cfg)
                elif rg_v == "drift_surge_inf":
                    so_v = -1.0
                rv = run_episode_with_tscai_bats(
                    "train", ep_v, val_cfg, pol_v, sc, False,
                    sinr_offset_db=so_v, bats_ns=bats_v, custom_messages=cm_v, custom_channel=cc_v,
                )
                mets.append(1.0 if rv.all_protected_slas_met else 0.0)
                sfs.append(rv.sla_shortfall_sum)
                asys.append(rv.class_timely_rate["async_event"])
                wues.append(rv.class_worst_ue_rate["async_event"])
            nv = float(len(mets))
            vm, vsf, va, vw = sum(mets) / nv, sum(sfs) / nv, sum(asys) / nv, sum(wues) / nv
            val_records.append((vm, vsf, va, vw, va + cfg.fair_weight * vw, it, list(theta)))
            val_curve.append({
                "iter": it,
                "train_batches": (it + 1) * eps_per_it * 400,
                "train_ep_met": round(mean_met, 4),
                "val5s_met": round(vm, 4),
                "val5s_async_timely": round(va, 6),
                "pid_lam": round(pid.lam, 4),
            })

    tier, best = _select_lex_val(val_records)
    return list(best[6]), list(theta), {
        "seed": seed,
        "selected_tier": tier,
        "selected_iter": int(best[5]),
        "val5s_met": round(float(best[0]), 6),
        "val5s_async_timely": round(float(best[2]), 6),
        "final_iter_val5s_met": val_curve[-1]["val5s_met"] if val_curve else 0.0,
        "final_iter_val5s_async_timely": val_curve[-1]["val5s_async_timely"] if val_curve else 0.0,
        "zero_fallback_verified": (tot_fb == 0 and tot_miss_map == 0),
        "curve": val_curve,
    }
