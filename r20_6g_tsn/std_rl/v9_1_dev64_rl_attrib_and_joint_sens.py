r"""v9.1 Non-Blind DEV64 Optimizer-Matched RL Attribution, Single-Factor Cross-Batch Credit Ablation,
16-Constant Simultaneous Random Perturbation, & Bounded-Logit Preemption Audit.

Strictly additive & non-blind (`TRAIN = train[0..911]`, `DEV64 = dev[1016..1079]`, `allow_cert=False`):
  - ZERO modifications to any of the `381/381` SHA-256 locked files (`v4..v9.1-dev64-diag`);
  - ZERO access to any `cert` slice (`allow_cert=False` enforced throughout).

Answers four specific peer-review mechanistic questions on `DEV64 [1016..1079]` (`N = 64`, `10` seeds):
  1. **Unconfounded Nonlinear Representation Gain (`Linear-46 CPPO-PID` vs. `PredVQ-RL MLP-255 CPPO-PID`)**:
     Trains the exact `46`-parameter `LinearIdxV91Policy` linear actor (`dl0 = w0^T x + b0`, `dl1 = w1^T x + b1`,
     `w_prb`, `w_vq`) using the **identical GAE + PPO-Clip + PID-Lagrangian optimizer, identical 21-D features,
     identical risk-conditioned `PredVQ`, identical cross-batch survival credit, and identical `355.2k`-batch
     10-seed budget** on `TRAIN [0..911]`, eliminating the CEM-ES vs. CPPO-PID optimizer confounder (`M1`).
  2. **Single-Factor Cross-Batch Credit Assignment Ablation (`PredVQ-MLP-255 Immediate-Credit`)**:
     Keeps the exact `21 -> 10 -> 3` (`255`-active-weight) MLP, 21-D survival features, risk-conditioned `PredVQ`,
     and CPPO-PID optimizer (`355.2k` batches x 10 seeds on `TRAIN [0..911]`), replacing ONLY cross-batch
     parent-grant AET & `K=3` skip-lookback periodic miss attribution with immediate single-step reward/miss
     credit (`ImmediateCredit_Shaped`), plus an unshaped variant (`ImmediateCredit_Unshaped`, removing `U1/skip`
     survival-margin shaping as well) to complete the orthogonal bridge from `Lyap-CPPO-PID` to `PredVQ-RL`.
  3. **Simultaneous Joint Random Multi-Constant Perturbation (`16` Draws from `U[0.80, 1.20]^16`, Zero Retrain)**:
     Perturbs ALL 16 fixed deployment constants simultaneously in 16 independent random directions within `[-20%, +20%]`
     across all 10 frozen `PredVQ-RL` seeds on `DEV64`, testing multi-constant interaction effects and reporting
     exact per-metric positive-margin counts (`x/16`) without aggregating distinct metrics.
  4. **Empirical Bounded-Logit Preemption Verification (`Eq. 10` `\Delta\ell_{u,U_0} >= 0` Audit)**:
     Measures across all 10 frozen `PredVQ-RL` seeds on `DEV64` (Nominal, `InF-BLER20`, and `Tight 99/95`) how
     frequently urgent protected completing-`U_0` evaluations satisfy `\Delta\ell_{u,U_0} >= 0` and empirically
     preempt competing AET candidates when `\hat{Q}_u + 1.40 \omega_{p,u} s_u >= 2.42`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import CellConfig, MS, PERIOD_NS, SeedSplitConfig, make_v4_cell_config, sha256_file
from r20_6g_tsn.hetero_vq.env import GrantSpec
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3Config
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal, keyed_u01
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    _BU4PickStep,
    _sigmoid,
    _softmax,
    _softplus,
    order_slot_grants_general,
)
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import _run_c8_regime_eps, make_pure_sla_tighten_cfg
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_U1_DISCOUNT, E3_7_V_MAX
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10 as SEEDS_10, IN_DIST_REGIMES as TRAIN_REGIMES_3
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.std_rl.cmdp_rollout import CMDPTransition, critic16_forward, num_critic16_params
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import CPPOExactCreditR2Config
from r20_6g_tsn.std_rl.cppo_tuned_v46 import (
    _AdamWState,
    _AntiWindupPIDLagrangian,
    _RunningNorm,
    critic16_fused_huber_backward_add,
)
from r20_6g_tsn.std_rl.safe_rl_algos import VAL_PAIRS_12, _select_lex_val
from r20_6g_tsn.std_rl.v5_1_unified_dev64_study import clustered_mean_ci95
from r20_6g_tsn.std_rl.v6_1_core_refinement import OARC_V61_ADAPT_BASE_CFG
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import make_indep_eesm_cfg_and_channel
from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import paired_dual_stats_v75
from r20_6g_tsn.std_rl.v8_cert18_core_and_study import _run_episode_indep_eesm_v8
from r20_6g_tsn.std_rl.v8_predvq_core import (
    ParametricTimingModel,
    V8_CPPO_PID_CFG,
    extract_v8_scale_invariant_critic_feat,
    make_timing_regime_cell_config,
    run_episode_with_tscai_bats,
)
from r20_6g_tsn.std_rl.v9_1_baselines_and_c99 import LinearIdxV91Policy, PredVQv91NativeC99Policy
from r20_6g_tsn.std_rl.v9_1_dev104_study import V91_FROZEN_ARCH, V91_STAGE2_BUNDLE
from r20_6g_tsn.std_rl.v9_1_dev64_oat_and_cpp_mech_diag import (
    ALL_16_DEPLOYMENT_CONSTANTS,
    DIAG_LOCK_PATH,
    DIAG_SUMMARY_PATH,
    verify_all_379_prior_locks_untouched,
)
from r20_6g_tsn.std_rl.v7_oarc_v5_core import CausalSeparatedSINRChannel
from r20_6g_tsn.std_rl.v9_1_predvq_core import PredVQv91CausalPolicy, V91ArchConfig, unmask_vt_v91
from r20_6g_tsn.std_rl.v9_1_redteam_fortification import DEV64_EPS, FORT_SUMMARY_PATH, SHIFT_4
from r20_6g_tsn.std_rl.v9_baselines_and_c99 import (
    LIN_V9_DIM,
    LIN_V9_PRB_OFF,
    LIN_V9_VQ_OFF,
    compile_v9_c99_kernel,
    linear_v9_forward_ue,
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
    contract_tightness_weight,
    extract_v9_causal_features,
    run_episode_v9_exact_credit,
    v9_actor_forward_ue,
    v9_actor_fused_ppo_step,
)

RL_ATTRIB_DIR = ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_dev64_rl_attrib_joint_sens_20261209"
RL_ATTRIB_WEIGHTS_PATH = RL_ATTRIB_DIR / "v9_1_dev64_rl_attrib_10seeds.json"
RL_ATTRIB_SUMMARY_PATH = RL_ATTRIB_DIR / "summary_v9_1_dev64_rl_attrib_joint_sens.json"
RL_ATTRIB_LOCK_PATH = RL_ATTRIB_DIR / "V9_1_DEV64_RL_ATTRIB_SHA256_LOCK.json"


def verify_all_381_prior_locks_untouched() -> Dict[str, int]:
    """Verify all `379/379` pre-diag locks PLUS `2/2` DEV64 OAT/C++17 diag locks = `381/381` untouched."""
    prior379 = verify_all_379_prior_locks_untouched()
    assert prior379["total_all_prior"] == 379
    diag_doc = json.loads((ROOT / DIAG_LOCK_PATH).read_text(encoding="utf-8"))
    diag_files = diag_doc["files"]
    assert len(diag_files) == 2
    for rel_p, exp_h in diag_files.items():
        cur_h = sha256_file(ROOT / rel_p)
        if cur_h != exp_h:
            raise AssertionError(f"SHA-256 mismatch on locked DEV64 diag file {rel_p}: expected {exp_h}, got {cur_h}")
    out = dict(prior379)
    out["v9_1_dev64_oat_cpp_diag"] = len(diag_files)
    out["total_all_prior"] = 379 + len(diag_files)
    assert out["total_all_prior"] == 381
    return out


# ---------------------------------------------------------------------------
# 1. Exact Analytical PPO-Clip Backpropagation for `46`-Param `LinearIdxV91Policy`
# ---------------------------------------------------------------------------

def linear46_actor_fused_ppo_step(
    weights: Sequence[float],
    elig_feats: Sequence[Sequence[float]],
    picks: Sequence[_BU4PickStep],
    temperature: float,
    adv_n: float,
    clip_eps: float,
    inv_mb: float,
    entropy_coef: float,
    grads: List[float],
    v_max: float = E3_7_V_MAX,
    use_vq: bool = True,
) -> Tuple[float, int]:
    """Exact fused forward + Plackett-Luce PPO-Clip + Schulman `k3` KL + backward pass for `46`-param linear actor."""
    n_elig = len(elig_feats)
    if n_elig == 0 or not picks:
        return 0.0, 0

    raw_prb = max(-10.0, min(10.0, float(weights[LIN_V9_PRB_OFF])))
    raw_vq = max(-10.0, min(10.0, float(weights[LIN_V9_VQ_OFF])))
    prb_w = 0.08 * _softplus(raw_prb)
    w_vq = _softplus(raw_vq) if use_vq else 0.0
    d_prb_w_d_raw = (0.08 * _sigmoid(raw_prb)) if (-10.0 < float(weights[LIN_V9_PRB_OFF]) < 10.0) else 0.0
    d_wvq_d_raw = _sigmoid(raw_vq) if (use_vq and -10.0 < float(weights[LIN_V9_VQ_OFF]) < 10.0) else 0.0

    ue_dls: List[Tuple[float, float]] = [linear_v9_forward_ue(weights, f) for f in elig_feats]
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
            dl0, dl1 = ue_dls[u_idx]
            diff = dl0 if pos == 0 else dl1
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
            if use_vq and q_g_pos != 0.0:
                d_w_vq += d_obj_dsc * q_g_pos

    if not any_grad:
        return kl_k3_sum, n_picks

    grads[LIN_V9_PRB_OFF] += d_prb_w * d_prb_w_d_raw
    if use_vq:
        grads[LIN_V9_VQ_OFF] += d_w_vq * d_wvq_d_raw

    off1 = V9_INPUT_DIM + 1  # 22
    for u_idx in range(n_elig):
        g0, g1 = d_ue_dl[u_idx]
        if g0 == 0.0 and g1 == 0.0:
            continue
        feat = elig_feats[u_idx]
        if g0 != 0.0:
            grads[V9_INPUT_DIM] += g0
            for i in range(V9_INPUT_DIM):
                grads[i] += g0 * feat[i]
        if g1 != 0.0:
            grads[off1 + V9_INPUT_DIM] += g1
            for i in range(V9_INPUT_DIM):
                grads[off1 + i] += g1 * feat[i]

    return kl_k3_sum, n_picks


# ---------------------------------------------------------------------------
# 2. Controlled Single-Factor Collector (`ConfigurableAttribV9Collector`)
# ---------------------------------------------------------------------------

class ConfigurableAttribV9Collector(UnifiedV9Collector):
    """Identical `PredVQ` + `21-D` survival features collector supporting single-factor switches:
      - `actor_kind in ("mlp255", "linear46")`
      - `enable_cross_batch_credit: bool` (`True` = parent-grant AET + `K=3` skip-lookback miss credit;
        `False` = immediate step AET egress reward + immediate step periodic miss cost)
      - `enable_survival_shaping: bool` (`True` = `wasted_pen` + `beta_u1/idle_u0/beta_skip`; `False` = none)
    """

    def __init__(
        self,
        theta: Sequence[float],
        temperature: float,
        rng_ns: str,
        rng_ep_tag: int,
        actor_kind: str = "mlp255",
        enable_cross_batch_credit: bool = True,
        enable_survival_shaping: bool = True,
        risk_s: float = 0.0,
        tau_u0_ms: float = 14.60,
        arch: V9ArchConfig = V9ArchConfig(),
        miss_cost_weight: float = 1.40,
        pos_drift_weight: float = 0.050,
        q_level_weight: float = 0.008,
        fair_boost: float = 0.70,
        oarc_cfg: OARCv3Config = OARC_V61_ADAPT_BASE_CFG,
    ):
        assert actor_kind in ("mlp255", "linear46")
        self.actor_kind = actor_kind
        self.enable_cross_batch_credit = bool(enable_cross_batch_credit)
        self.enable_survival_shaping = bool(enable_survival_shaping)
        dummy_theta = list(theta) if actor_kind == "mlp255" else ([0.0] * V9_NUM_PARAMS)
        if actor_kind == "linear46":
            assert len(theta) == LIN_V9_DIM
            dummy_theta[V9_IDX_PRB] = float(theta[LIN_V9_PRB_OFF])
            dummy_theta[V9_IDX_VQ] = float(theta[LIN_V9_VQ_OFF])
        eff_arch = arch if self.enable_survival_shaping else replace(arch, beta_u1_margin=0.0, beta_skip_margin=0.0)
        super().__init__(
            theta=dummy_theta,
            temperature=temperature,
            rng_ns=rng_ns,
            rng_ep_tag=rng_ep_tag,
            mode="pred_vq",
            risk_s=risk_s,
            tau_u0_ms=tau_u0_ms,
            arch=eff_arch,
            cost_lookback_k=3,
            miss_cost_weight=miss_cost_weight,
            pos_drift_weight=pos_drift_weight,
            q_level_weight=q_level_weight,
            fair_boost=fair_boost,
            oarc_cfg=oarc_cfg,
        )
        self.raw_actor_params = list(theta)

    def _attach_nwtt_observer(self, ledger: HeteroVQLedger, cfg: CellConfig) -> None:
        if self.enable_cross_batch_credit:
            super()._attach_nwtt_observer(ledger, cfg)
            return
        if id(ledger) == self._hooked_ledger_id:
            return
        self._hooked_ledger_id = id(ledger)
        async_ues = [u for u in range(cfg.num_ues) if not ledger.ues[u].spec.is_periodic]
        for u in async_ues:
            st = ledger.ues[u]
            orig_fn: Callable = st.observe_nwtt_egress

            def _make_imm_wrapped(ue_id: int, st_ref, fn_ref):
                def _wrapped(seq_in_ue: int, num_packets: int, egress_end_ns: int, due_ns: int) -> None:
                    key = (ue_id, seq_in_ue)
                    prev_cnt = st_ref.msg_pkt_done_counts.get(key, 0)
                    fn_ref(seq_in_ue, num_packets, egress_end_ns, due_ns)
                    if prev_cnt + 1 >= num_packets:
                        self._async_total_cnt[ue_id] += 1
                        self.msg_grant_bytes.pop(key, None)
                        if egress_end_ns <= due_ns:
                            rates = [
                                (self._async_timely_cnt[j] + 1.0) / float(self._async_total_cnt[j] + 1.5)
                                for j in async_ues
                            ]
                            mean_r = sum(rates) / float(max(1, len(rates)))
                            u_r = (self._async_timely_cnt[ue_id] + 1.0) / float(self._async_total_cnt[ue_id] + 1.5)
                            lag = max(0.0, mean_r - u_r)
                            self._async_timely_cnt[ue_id] += 1
                            rew_val = 1.0 + self.fair_boost * (3.0 * lag + 0.20 * min(3.0, st_ref.vq_starvation))
                            if self.transitions:
                                self.transitions[-1].step_reward += rew_val
                            else:
                                self._unattributed_async_rew += rew_val
                return _wrapped

            st.observe_nwtt_egress = _make_imm_wrapped(u, st, orig_fn)  # type: ignore[method-assign]

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        assert self._tmodel is not None
        self._attach_nwtt_observer(ledger, cfg)
        q_rc, _v_t, _, b_hat, _ = self.calibrator.observe_and_update(ledger, cfg)

        if self._pending_miss_c > 0.0 and self.transitions:
            self.transitions[0].step_cost += self._pending_miss_c
            self._pending_miss_c = 0.0
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                continue
            dm = st.public_missed_periods - self._last_miss[u]
            if dm > 0:
                self._last_miss[u] = st.public_missed_periods
                mc = self.miss_cost_weight * (float(dm) / float(self._allowed_budget[u]))
                if not self.transitions:
                    self._pending_miss_c += mc
                elif not self.enable_cross_batch_credit:
                    self.transitions[-1].step_cost += mc
                else:
                    n_tr = len(self.transitions)
                    k_dl = max(self.cost_lookback_k, int(math.ceil(st.nominal_deadline_ns / float(PERIOD_NS))) + 1)
                    hist = [t_i for t_i in self._prot_skip_hist[u] if (n_tr - k_dl) <= t_i < n_tr]
                    if hist:
                        raw_w = [0.50, 0.30, 0.20][: len(hist)]
                        w_sum = sum(raw_w)
                        for t_idx, w in zip(reversed(hist), raw_w):
                            self.transitions[t_idx].step_cost += mc * (w / w_sum)
                    else:
                        lo2 = max(0, n_tr - 2)
                        w2 = float(max(1, n_tr - lo2))
                        for j in range(lo2, n_tr):
                            self.transitions[j].step_cost += mc / w2
                self._prot_skip_hist[u].clear()

        if self.use_vq:
            n_prot = max(1, sum(1 for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla))
            scale_8 = 8.0 / float(n_prot)

            def _drift_w(sla_t: float) -> float:
                if self.arch.train_drift_use_om_p:
                    return contract_tightness_weight(sla_t, self.arch.use_contract_weight, self.arch.contract_weight_exp)
                return backlog_tightness_weight(sla_t, self.arch)

            cur_q_sq = 0.5 * scale_8 * sum(
                (q_rc[u] * _drift_w(ledger.ues[u].spec.sla_target_timely)) ** 2
                for u in range(cfg.num_ues)
                if ledger.ues[u].spec.is_protected_sla
            )
            pos_drift = max(0.0, cur_q_sq - self._prev_q_sq_sum)
            self._prev_q_sq_sum = cur_q_sq
            drift_c = self.pos_drift_weight * pos_drift + self.q_level_weight * scale_8 * sum(
                q_rc[u] * _drift_w(ledger.ues[u].spec.sla_target_timely)
                for u in range(cfg.num_ues)
                if ledger.ues[u].spec.is_protected_sla
            )
            if self.transitions and drift_c > 0.0:
                self.transitions[-1].step_cost += drift_c

        elig = ledger.eligible_ues(batch, set())
        if not elig:
            self.calibrator.commit_observation([], ledger)
            return []

        next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
        n_elig = len(elig)
        max_q = max(
            (
                q_rc[u] * backlog_tightness_weight(ledger.ues[u].spec.sla_target_timely, self.arch)
                for u in range(cfg.num_ues)
                if ledger.ues[u].spec.is_protected_sla
            ),
            default=0.0,
        )

        elig_feats: List[List[float]] = []
        ue_outs: List[List[float]] = []
        ue_meta: List[Tuple[int, int, int, float, int, float, int, float, float]] = []
        critic_meta: List[Tuple[int, int, float, bool]] = []
        eff_train_s = self.risk_s if self.arch.use_consistent_predvq_train else 0.0

        for u in elig:
            st = ledger.ues[u]
            feat, (n_u0, pi_u0, n_u1, pi_u1, pi_skip) = extract_v9_causal_features(
                u=u,
                elig_count=n_elig,
                next_tscai_count=next_tscai,
                max_prot_debt=max_q,
                q_u=q_rc[u],
                b_hat=b_hat,
                risk_s_u=eff_train_s,
                tmodel=self._tmodel,
                batch=batch,
                cut_ns=cut_ns,
                ledger=ledger,
                channel=channel,
                cfg=cfg,
                arch=self.arch,
                use_vq=True,
            )
            elig_feats.append(feat)
            if self.actor_kind == "mlp255":
                ue_outs.append(v9_actor_forward_ue(self.raw_actor_params, feat)[1])
            else:
                dl0, dl1 = linear_v9_forward_ue(self.raw_actor_params, feat)
                ue_outs.append([dl0, dl1, 0.0])
            est_b, _ = st.estimate()
            m_now = channel.public_mcs(u, batch)
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            ue_meta.append((u, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip))
            critic_meta.append((u, m_now, rem_ms, st.spec.is_periodic))

        critic_feat = extract_v8_scale_invariant_critic_feat(
            critic_meta, q_rc, self._allowed_budget, next_tscai, eff_train_s, batch, ledger, cfg
        )

        chosen: List[Tuple[int, int]] = []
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
                    u, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip = ue_meta[u_idx]
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    scale = 0.35 + 0.65 * frac
                    w_norm = w / float(cfg.channel.prbs_per_slot)
                    fin = cap_b >= est_b
                    st = ledger.ues[u]

                    if st.spec.is_periodic and st.spec.is_protected_sla and n_u0 > 0:
                        cap_full = channel.width_table(m_now)[cfg.channel.prbs_per_slot]
                        if cap_b < est_b and cap_full >= est_b:
                            cap_bar = channel.width_table(channel.public_mean_mcs(u))[cfg.channel.prbs_per_slot]
                            n_p, pi_p = self._tmodel.slot_attempts_and_miss_prob(
                                est_b, rem_ms, cap_b, cap_full, cap_bar, st.retry_debt_bytes > 0,
                                b_hat, cfg.channel.bler_retx_factor, pos,
                            )
                        else:
                            n_p, pi_p = (n_u0, pi_u0) if pos == 0 else (n_u1, pi_u1)
                        q_u0_eff, q_u1_eff = compute_predvq_v9_terms(
                            is_protected=True,
                            sla_target=st.spec.sla_target_timely,
                            q_settled=q_rc[u],
                            n_att_u0=(n_p if pos == 0 else n_u0),
                            pi_u0=(pi_p if pos == 0 else pi_u0),
                            n_att_u1=(n_p if pos == 1 else n_u1),
                            pi_u1=(pi_p if pos == 1 else pi_u1),
                            pi_skip=pi_skip,
                            finishes_u0=(fin if pos == 0 else (cap_full >= est_b)),
                            finishes_u1=fin,
                            risk_s=eff_train_s,
                            arch=self.arch,
                        )
                        q_g_pos = q_u0_eff if pos == 0 else q_u1_eff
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
            picks.append(_BU4PickStep(options=opts, chosen_idx=chosen_idx, old_log_prob=math.log(max(1e-12, probs[chosen_idx]))))
            if chosen_idx == len(opts):
                break
            u_idx, pos, _, w_norm, _ = opts[chosen_idx]
            u, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, _ = ue_meta[u_idx]
            w = w_list[chosen_idx]
            chosen.append((u, pos))
            used_idx.add(u_idx)
            cnt[pos] += 1
            free[pos] -= w

            prb_pen_step += 0.012 * w_norm
            if self.enable_survival_shaping:
                cap_chosen = channel.width_table(m_now)[w]
                if ledger.ues[u].spec.is_periodic:
                    if n_u0 <= 0 or (pos == 1 and n_u0 >= 1 and n_u1 <= 0):
                        wasted_pen_step += 0.15
                else:
                    req_asy_ms = (self._tmodel.deliv_u0_ms + 0.35) if pos == 0 else (self._tmodel.deliv_u1_ms + 0.05)
                    if cap_chosen >= est_b and rem_ms < req_asy_ms:
                        wasted_pen_step += 0.15

        if picks:
            t_idx = len(self.transitions)
            tr = CMDPTransition(
                batch=batch,
                elig_feats=elig_feats,
                critic_feat=critic_feat,
                picks=picks,
                step_reward=-prb_pen_step - wasted_pen_step,
                step_cost=0.0,
            )
            beta_u1 = self.arch.beta_u1_margin
            beta_skip = self.arch.beta_skip_margin
            if self.enable_survival_shaping and beta_u1 > 0.0:
                meta_by_u = {m[0]: m for m in ue_meta}
                u0_urg = 0
                for u2, p2 in chosen:
                    if p2 != 0:
                        continue
                    st2 = ledger.ues[u2]
                    _, _, _, _, n0_2, pi0_2, _, pi1_2, _ = meta_by_u[u2]
                    if st2.spec.is_periodic and st2.spec.is_protected_sla:
                        eps2 = max(0.005, 1.0 - st2.spec.sla_target_timely)
                        if n0_2 > 0 and (pi1_2 - pi0_2) >= 0.35 * eps2:
                            u0_urg += 1
                for u, p in chosen:
                    if p != 1:
                        continue
                    st = ledger.ues[u]
                    _, eb, m_u, _, n_u0, pi_u0, _, pi_u1, _ = meta_by_u[u]
                    pen_applied = False
                    if st.spec.is_periodic and st.spec.is_protected_sla:
                        eps_u = max(0.005, 1.0 - st.spec.sla_target_timely)
                        if n_u0 > 0 and u0_urg < cfg.channel.max_grants_per_slot and (pi_u1 - pi_u0) >= 0.35 * eps_u:
                            tr.step_reward -= beta_u1
                            pen_applied = True
                    if not pen_applied and n_u0 > 0 and cnt[0] < cfg.channel.max_grants_per_slot:
                        w_need = channel.min_width_for_bytes(m_u, eb, cfg.channel.prbs_per_slot)
                        if w_need <= free[0]:
                            tr.step_reward -= 0.14
                if beta_skip > 0.0 and u0_urg < cfg.channel.max_grants_per_slot:
                    chosen_u = {u for u, _ in chosen}
                    skipped_crit = 0
                    for u_m, _, _, _, n_u0_m, pi_u0_m, _, _, pi_sk_m in ue_meta:
                        if u_m in chosen_u or n_u0_m <= 0:
                            continue
                        st_m = ledger.ues[u_m]
                        if st_m.spec.is_periodic and st_m.spec.is_protected_sla:
                            eps_m = max(0.005, 1.0 - st_m.spec.sla_target_timely)
                            if (pi_sk_m - pi_u0_m) >= 0.35 * eps_m:
                                skipped_crit += 1
                    if skipped_crit > 0:
                        tr.step_reward -= beta_skip * float(min(skipped_crit, cfg.channel.max_grants_per_slot - u0_urg))

            if self.enable_cross_batch_credit:
                chosen_u_set = {u for u, _ in chosen}
                for u_m, _, _, _, n_u0_m, _, _, _, _ in ue_meta:
                    if u_m not in chosen_u_set and n_u0_m > 0:
                        st_m = ledger.ues[u_m]
                        if st_m.spec.is_periodic and st_m.spec.is_protected_sla:
                            self._prot_skip_hist[u_m].append(t_idx)

            self.transitions.append(tr)

        plan = order_slot_grants_general([u for u, p in chosen if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            [u for u, p in chosen if p == 1], 1, batch, ledger, channel, cfg
        )
        self.calibrator.commit_observation(plan, ledger)
        return plan


# ---------------------------------------------------------------------------
# 3. Equal-Budget `355.2k`-Batch CPPO-PID Trainer (`TRAIN [0..911]`, `allow_cert=False`)
# ---------------------------------------------------------------------------

def train_attrib_cppo_seed(
    seed: int,
    variant: str,
    arch: V91ArchConfig = V91_FROZEN_ARCH,
    smoke: bool = False,
) -> Tuple[List[float], List[float], dict]:
    """Train 1 seed of an attribution variant strictly on `TRAIN [0..911]` (`allow_cert=False`):
      - `linear46_cppo`: 46-param Linear actor + PredVQ + cross-batch survival credit + CPPO-PID
      - `mlp255_imm_shaped`: 255-param MLP + PredVQ + immediate step credit (keeps U1/skip shaping) + CPPO-PID
      - `mlp255_imm_unshaped`: 255-param MLP + PredVQ + immediate step credit (no U1/skip shaping) + CPPO-PID
    """
    assert variant in ("linear46_cppo", "mlp255_imm_shaped", "mlp255_imm_unshaped")
    is_lin = variant == "linear46_cppo"
    actor_kind = "linear46" if is_lin else "mlp255"
    en_xb = variant == "linear46_cppo"
    en_sh = variant != "mlp255_imm_unshaped"

    cfg: CPPOExactCreditR2Config = V8_CPPO_PID_CFG
    lam_max = cfg.lam_max
    v9_arch = arch.to_v9_compat()
    sc = SeedSplitConfig()
    dim_a = LIN_V9_DIM if is_lin else V9_NUM_PARAMS
    decay_end = LIN_V9_PRB_OFF if is_lin else V9_MLP_WEIGHTS
    idx_prb = LIN_V9_PRB_OFF if is_lin else V9_IDX_PRB
    idx_vq = LIN_V9_VQ_OFF if is_lin else V9_IDX_VQ
    dim_c = num_critic16_params()
    ns = f"v91_attrib_{variant}_s{seed}"

    theta = [0.08 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
    if is_lin:
        theta[V9_INPUT_DIM] = 0.50
        theta[2 * V9_INPUT_DIM + 1] = 0.50
    else:
        theta[V9_MLP_WEIGHTS - 1] = -0.50
        theta[V9_IDX_V0] = 0.0
    theta[idx_prb] = 0.0
    theta[idx_vq] = 1.55

    phi_r = [0.05 * keyed_normal(ns, 0, "cr", d) for d in range(dim_c)]
    phi_c = [0.05 * keyed_normal(ns, 0, "cc", d) for d in range(dim_c)]

    opt_a = _AdamWState(dim_a, lr=cfg.actor_lr_init, weight_decay=cfg.actor_weight_decay, decay_end_idx=decay_end)
    opt_r = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    opt_c = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    pid = _AntiWindupPIDLagrangian(
        min(cfg.lam_init, lam_max), cfg.kp, cfg.ki, cfg.kd, cfg.lam_min, lam_max, cfg.err_ema_beta, cfg.safe_integral_decay
    )
    norm_r = _RunningNorm(std_floor=1.0)
    norm_c = _RunningNorm(std_floor=0.20)

    t_base = make_timing_regime_cell_config("cfg1_colocated_k2", cfg.train_episode_ms * MS)
    tmodel_base = ParametricTimingModel.from_cell_config(t_base)
    tau_analytic = tmodel_base.tau_u0_1retx_ms
    val_cfg = make_timing_regime_cell_config("cfg1_colocated_k2", (2_000 if smoke else 5_000) * MS)

    risk_grid = arch.train_risk_grid
    n_iters = 2 if smoke else cfg.iterations
    eps_per_it = 3 if smoke else cfg.episodes_per_iter
    val_iters = {0, 1} if smoke else {10, 21, 32, 42, 53, 63, 73}
    rng = random.Random(20261209 + 7919 * seed + (101 if is_lin else (202 if en_sh else 303)))
    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    val_curve: List[dict] = []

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
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, t_base)

            coll = ConfigurableAttribV9Collector(
                theta=theta,
                temperature=temp,
                rng_ns=ns,
                rng_ep_tag=it * 32 + k + 1,
                actor_kind=actor_kind,
                enable_cross_batch_credit=en_xb,
                enable_survival_shaping=en_sh,
                risk_s=risk_s,
                tau_u0_ms=tau_analytic,
                arch=v9_arch,
                miss_cost_weight=cfg.miss_cost_weight,
                pos_drift_weight=cfg.pos_drift_weight,
                q_level_weight=cfg.q_level_weight,
            )
            res = run_episode_v9_exact_credit(
                "train", ep_id, t_base, coll, sc, False,
                sinr_offset_db=so, bats_ns=None, custom_messages=cm, custom_channel=cc,
            )
            ep_sfs.append(res.sla_shortfall_sum)
            ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)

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
                        if is_lin:
                            kl_b, np_b = linear46_actor_fused_ppo_step(
                                theta, tr.elig_feats, tr.picks, temp, adv_n, cfg.clip_eps,
                                inv_mb, cfg.entropy_coef, ga, v_max=E3_7_V_MAX, use_vq=True,
                            )
                        else:
                            kl_b, np_b = v9_actor_fused_ppo_step(
                                theta, tr.elig_feats, tr.picks, temp, adv_n, cfg.clip_eps,
                                inv_mb, cfg.entropy_coef, ga, v_max=E3_7_V_MAX, use_vq=True,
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
                    theta[idx_prb] = max(-6.0, min(6.0, theta[idx_prb]))
                    theta[idx_vq] = max(-6.0, min(6.0, theta[idx_vq]))

        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        mean_met = sum(ep_mets) / float(max(1, len(ep_mets)))
        pid.update(
            (mean_sf - cfg.cost_tol) + cfg.miss_err_weight * (1.0 - mean_met),
            strictly_feasible=(mean_met >= 0.999 and mean_sf <= cfg.cost_tol),
        )

        if it in val_iters:
            if is_lin:
                pol_v = LinearIdxV91Policy(theta, name="val_lin46", fixed_risk_s=0.0, arch=arch)
                pol_v.frontend.enable_la_vq_term = False
                pol_v.frontend.enable_tscai_track = False
                pol_v.frontend.enable_pure_dyn_la = False
            else:
                pol_v = PredVQv91CausalPolicy(
                    theta, name="val_mlp", mode="pred_vq", fixed_risk_s=0.0, arch=arch,
                    enable_la_vq_term=False, enable_tscai_track=False, enable_pure_dyn_la=False,
                )
            mets, sfs, asys, wues = [], [], [], []
            for ep_v, rg_v in VAL_PAIRS_12:
                cm_v, cc_v, so_v = None, None, (-2.0 if rg_v == "harsh_clutter_inf" else 0.0)
                if rg_v == "drift_surge_inf":
                    cm_v, cc_v = build_v4_drift_surge_episode("train", ep_v, val_cfg)
                rv = run_episode_with_tscai_bats(
                    "train", ep_v, val_cfg, pol_v, sc, False,
                    sinr_offset_db=so_v, bats_ns=None, custom_messages=cm_v, custom_channel=cc_v,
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
        "variant": variant,
        "selected_tier": tier,
        "selected_iter": int(best[5]),
        "val5s_met": round(float(best[0]), 6),
        "val5s_async_timely": round(float(best[2]), 6),
        "final_iter_val5s_met": val_curve[-1]["val5s_met"] if val_curve else 0.0,
        "final_iter_val5s_async_timely": val_curve[-1]["val5s_async_timely"] if val_curve else 0.0,
        "curve": val_curve,
    }


def _train_worker(args: Tuple[int, str, bool]) -> Tuple[str, int, List[float], List[float], dict]:
    seed, variant, smoke = args
    tb, tf, meta = train_attrib_cppo_seed(seed=seed, variant=variant, arch=V91_FROZEN_ARCH, smoke=smoke)
    return variant, seed, tb, tf, meta


# ---------------------------------------------------------------------------
# 4. 16-Draw Simultaneous Joint Random Multi-Constant Perturbation (`U[0.80, 1.20]^16`)
# ---------------------------------------------------------------------------

def build_joint_random_16_archs(
    n_draws: int = 16,
    rng_seed: int = 20261210,
) -> Dict[str, Tuple[Dict[str, float], V91ArchConfig]]:
    """Draw `n_draws` independent 16-D random vectors from `U[0.80, 1.20]^16`, perturbing all 16 constants at once."""
    rng = random.Random(rng_seed)
    base = V91_FROZEN_ARCH
    out: Dict[str, Tuple[Dict[str, float], V91ArchConfig]] = {}
    for d in range(n_draws):
        mults: Dict[str, float] = {}
        updates: Dict[str, float] = {}
        for cname, _cgroup in ALL_16_DEPLOYMENT_CONSTANTS:
            m = rng.uniform(0.80, 1.20)
            base_v = float(getattr(base, cname))
            new_v = round(base_v * m, 4)
            if cname == "budget_frac_start" and new_v > 0.85:
                new_v = 0.85
            mults[cname] = round(new_v / base_v, 4)
            updates[cname] = new_v
        arm_k = f"JointRand20_d{d:02d}"
        out[arm_k] = (mults, replace(base, **updates))
    return out


# ---------------------------------------------------------------------------
# 5. DEV64 Evaluation Worker & Bounded-Logit Preemption (`\Delta\ell_{u,U_0} >= 0`) Auditor
# ---------------------------------------------------------------------------

def _eval_attrib_or_joint_worker(args: tuple) -> tuple:
    arm_nm, seed, pol_kind, theta, arch, split_nm, eps = args
    assert split_nm in ("dev", "train") and max(eps) < 2000, "Strictly non-blind dev/train only!"
    sc = SeedSplitConfig()
    if pol_kind == "linear46":
        pol = LinearIdxV91Policy(theta, name=f"{arm_nm}_s{seed}", fixed_risk_s=None, arch=arch)
    else:
        pol = PredVQv91NativeC99Policy(
            theta,
            name=f"{arm_nm}_s{seed}",
            mode="pred_vq",
            fixed_risk_s=None,
            arch=arch,
            enable_la_vq_term=True,
        )

    base_cfg = make_v4_cell_config()
    nom_m, nom_a, nom_w = [], [], []
    for rg in TRAIN_REGIMES_3:
        _, rows = _run_c8_regime_eps(rg, pol, split_nm, eps, False, base_cfg, sc)
        for rw in rows:
            nom_m.append(float(rw["met"]))
            nom_a.append(float(rw["async"]))
            nom_w.append(float(rw["wue"]))

    sh_m: Dict[str, List[float]] = {}
    for rg in SHIFT_4:
        _, rows = _run_c8_regime_eps(rg, pol, split_nm, eps, False, base_cfg, sc)
        sh_m[rg] = [float(rw["met"]) for rw in rows]

    enom_a, eb20_m, eb20_a = [], [], []
    for ep in eps:
        ce, che = make_indep_eesm_cfg_and_channel("eesm_nom", split_nm, ep)
        r = _run_episode_indep_eesm_v8(split_nm, ep, ce, pol, sc, che, False)
        enom_a.append(float(r.class_timely_rate["async_event"]))

        ce2, che2 = make_indep_eesm_cfg_and_channel("eesm_bler20", split_nm, ep)
        r2 = _run_episode_indep_eesm_v8(split_nm, ep, ce2, pol, sc, che2, False)
        eb20_m.append(1.0 if r2.all_protected_slas_met else 0.0)
        eb20_a.append(float(r2.class_timely_rate["async_event"]))

    return arm_nm, seed, {
        "nom_m": nom_m,
        "nom_a": nom_a,
        "nom_w": nom_w,
        "b20": sh_m["imp_high_bler_20pct"],
        "oll": sh_m["phy_olla_inspired_shock"],
        "r10": sh_m["ns_bler_recover_28pct_10s"],
        "tight": sh_m["ood_sla_tighten_pure"],
        "enom_a": enom_a,
        "eb20_m": eb20_m,
        "eb20_a": eb20_a,
    }


def _extract_seed_ep_matrices(by_seed: Dict[int, dict], n_ep: int) -> Dict[str, List[List[float]]]:
    seeds = sorted(by_seed.keys())

    def _mat_3x(key: str) -> List[List[float]]:
        return [
            [(by_seed[s][key][i] + by_seed[s][key][i + n_ep] + by_seed[s][key][i + 2 * n_ep]) / 3.0 for i in range(n_ep)]
            for s in seeds
        ]

    m_s3 = [
        [(by_seed[s]["b20"][i] + by_seed[s]["oll"][i] + by_seed[s]["r10"][i]) / 3.0 for i in range(n_ep)]
        for s in seeds
    ]
    return {
        "nom_sla": _mat_3x("nom_m"),
        "nom_async": _mat_3x("nom_a"),
        "nom_wue": _mat_3x("nom_w"),
        "stress3_sla": m_s3,
        "tighten_sla": [by_seed[s]["tight"] for s in seeds],
        "eesm_nom_async": [by_seed[s]["enom_a"] for s in seeds],
        "eesm_bler20_sla": [by_seed[s]["eb20_m"] for s in seeds],
        "eesm_bler20_async": [by_seed[s]["eb20_a"] for s in seeds],
    }


def _agg_matrices(mats: Dict[str, List[List[float]]]) -> dict:
    return {
        "nom_sla": clustered_mean_ci95(mats["nom_sla"], seed=901),
        "nom_async": clustered_mean_ci95(mats["nom_async"], seed=902),
        "nom_wue": clustered_mean_ci95(mats["nom_wue"], seed=903),
        "stress3_sla": clustered_mean_ci95(mats["stress3_sla"], seed=904),
        "tighten_sla": clustered_mean_ci95(mats["tighten_sla"], seed=908),
        "eesm_nom_async": clustered_mean_ci95(mats["eesm_nom_async"], seed=909),
        "eesm_bler20_sla": clustered_mean_ci95(mats["eesm_bler20_sla"], seed=910),
        "eesm_bler20_async": clustered_mean_ci95(mats["eesm_bler20_async"], seed=911),
    }


class _PreemptionAuditPolicy(PredVQv91CausalPolicy):
    """Read-only instrumentation wrapper counting `\Delta\ell_{u,U_0} >= 0` & empirical AET preemption on `DEV64`."""

    def __init__(self, theta: Sequence[float], arch: V91ArchConfig = V91_FROZEN_ARCH):
        super().__init__(theta=theta, name="preempt_audit", mode="pred_vq", fixed_risk_s=None, arch=arch)
        self.total_comp_u0 = 0
        self.dl_nonneg_all = 0
        self.q_pos_cnt = 0
        self.dl_nonneg_q_pos = 0
        self.above_th242_cnt = 0
        self.dl_nonneg_above_th242 = 0
        self.above_th242_with_aet_cnt = 0
        self.above_th242_preempts_aet_cnt = 0
        self.min_dl_above_th242 = 999.0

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
            max_prot_debt = max(
                (q_rc[j] * backlog_tightness_weight(ledger.ues[j].spec.sla_target_timely, self.arch)
                 for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla),
                default=0.0,
            )
            th_emp_seed = (self.v_max + self.prb_weight) / max(1e-6, self.vq_drift_weight)
            inv_vt = 1.0 / v_t
            inv_prb = 1.0 / float(cfg.channel.prbs_per_slot)

            ue_info: Dict[int, tuple] = {}
            fresh_flags: Dict[int, bool] = {}
            max_aet_sc: Optional[float] = None
            prot_evals: List[Tuple[float, float, float, float, float]] = []

            for u in elig:
                st = ledger.ues[u]
                feat, (n_u0, pi_u0, n_u1, pi_u1, pi_skip) = extract_v9_causal_features(
                    u=u, elig_count=n_elig, next_tscai_count=next_tscai,
                    max_prot_debt=max_prot_debt, q_u=q_rc[u],
                    b_hat=b_hat, risk_s_u=risk_vec[u], tmodel=self._tmodel,
                    batch=batch, cut_ns=cut_ns, ledger=ledger, channel=channel, cfg=cfg,
                    arch=self.arch, use_vq=True,
                )
                _, (l_u0, l_u1, l_skip) = v9_actor_forward_ue(self.theta, feat)
                est_b, _ = st.estimate()
                m_now = channel.public_mcs(u, batch)
                rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                is_fresh = self.frontend.is_fresh_tscai(u, rem_ms, ledger)
                fresh_flags[u] = is_fresh
                drift_act = self.frontend.drift_slot_action(u, is_fresh)
                ue_info[u] = (l_u0, l_u1, l_skip, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip, drift_act, risk_vec[u])

                w_full = channel.min_width_for_bytes(m_now, est_b, cfg.channel.prbs_per_slot)
                cap_full = channel.width_table(m_now)[w_full]
                if cap_full > 0:
                    frac_f = min(1.0, cap_full / float(max(1, est_b)))
                    if not st.spec.is_periodic:
                        for pos_a in (0, 1):
                            if drift_act == 2 or (drift_act == 1 and pos_a == 0):
                                continue
                            dl_a = (max(l_u0, l_u1) if (drift_act == 1 and pos_a == 1) else (l_u0 if pos_a == 0 else l_u1)) - l_skip
                            sc_a = (v_t * math.tanh(dl_a * inv_vt)) * (0.35 + 0.65 * frac_f) - self.prb_weight * (w_full * inv_prb)
                            if max_aet_sc is None or sc_a > max_aet_sc:
                                max_aet_sc = sc_a
                    elif st.spec.is_protected_sla and drift_act != 2 and n_u0 > 0 and cap_full >= est_b:
                        dl_p = (max(l_u0, l_u1) if drift_act == 1 else l_u0) - l_skip
                        om_q = backlog_tightness_weight(st.spec.sla_target_timely, self.arch)
                        om_p = contract_tightness_weight(st.spec.sla_target_timely, self.arch.use_contract_weight, self.arch.contract_weight_exp)
                        q_hat = om_q * max(0.0, float(q_rc[u]))
                        q_eff_lb = q_hat + self.arch.pert_coef * om_p * float(risk_vec[u])
                        base_u = (self.v_max * math.tanh(dl_p / self.v_max)) if dl_p >= 0.0 else (v_t * math.tanh(dl_p * inv_vt))
                        q0_e, _ = compute_predvq_v9_terms(
                            is_protected=True, sla_target=st.spec.sla_target_timely, q_settled=q_rc[u],
                            n_att_u0=n_u0, pi_u0=pi_u0, n_att_u1=n_u1, pi_u1=pi_u1, pi_skip=pi_skip,
                            finishes_u0=True, finishes_u1=True, risk_s=risk_vec[u], arch=self.arch,
                        )
                        sc_u0 = base_u - self.prb_weight * (w_full * inv_prb) + self.vq_drift_weight * q0_e
                        prot_evals.append((dl_p, q_hat, q_eff_lb, th_emp_seed, sc_u0))

            for dl_u0, q_hat, q_eff_lb, th_s, sc_u0 in prot_evals:
                self.total_comp_u0 += 1
                if dl_u0 >= 0.0:
                    self.dl_nonneg_all += 1
                if q_hat > 1e-9:
                    self.q_pos_cnt += 1
                    if dl_u0 >= 0.0:
                        self.dl_nonneg_q_pos += 1
                if q_eff_lb >= th_s:
                    self.above_th242_cnt += 1
                    if dl_u0 < self.min_dl_above_th242:
                        self.min_dl_above_th242 = dl_u0
                    if dl_u0 >= 0.0:
                        self.dl_nonneg_above_th242 += 1
                    if max_aet_sc is not None:
                        self.above_th242_with_aet_cnt += 1
                        if sc_u0 > max_aet_sc:
                            self.above_th242_preempts_aet_cnt += 1

            chosen: List[Tuple[int, int, int]] = []
            used: set[int] = set()
            free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
            cnt = [0, 0]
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
                        if st.spec.is_periodic and st.spec.is_protected_sla and n_u0 > 0:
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


def _audit_preempt_seed_worker(args: Tuple[int, Sequence[float], str, Sequence[int]]) -> dict:
    seed, theta, split_nm, eps = args
    assert split_nm in ("dev", "train") and max(eps) < 2000
    sc = SeedSplitConfig()
    base_cfg = make_v4_cell_config()
    pol = _PreemptionAuditPolicy(theta, arch=V91_FROZEN_ARCH)
    for rg in ("nominal_inf", "imp_high_bler_20pct", "ood_sla_tighten_pure"):
        _run_c8_regime_eps(rg, pol, split_nm, eps, False, base_cfg, sc)
    return {
        "seed": seed,
        "total_comp_u0": pol.total_comp_u0,
        "dl_nonneg_all": pol.dl_nonneg_all,
        "q_pos_cnt": pol.q_pos_cnt,
        "dl_nonneg_q_pos": pol.dl_nonneg_q_pos,
        "above_th242_cnt": pol.above_th242_cnt,
        "dl_nonneg_above_th242": pol.dl_nonneg_above_th242,
        "above_th242_with_aet_cnt": pol.above_th242_with_aet_cnt,
        "above_th242_preempts_aet_cnt": pol.above_th242_preempts_aet_cnt,
        "min_dl_above_th242": pol.min_dl_above_th242,
    }


# ---------------------------------------------------------------------------
# 6. Full Orchestrator & SHA-256 Manifest Writer (`381 + 3 = 384` Locks)
# ---------------------------------------------------------------------------

def run_dev64_rl_attrib_and_joint_sens(workers: int = 56, smoke: bool = False) -> dict:
    t0 = time.perf_counter()
    prior381 = verify_all_381_prior_locks_untouched()
    assert prior381["total_all_prior"] == 381
    compile_v9_c99_kernel()

    split_nm = "train" if smoke else "dev"
    eps: Tuple[int, ...] = (0,) if smoke else DEV64_EPS
    seeds: Tuple[int, ...] = tuple(SEEDS_10[:2]) if smoke else tuple(SEEDS_10)
    n_joint_draws = 1 if smoke else 16

    s2_doc = json.loads((ROOT / V91_STAGE2_BUNDLE).read_text(encoding="utf-8"))
    b91 = s2_doc["checkpoints_best_val"]["predvq_v9_1"]
    b_lin_cem = s2_doc["linear_v9_1_46p_checkpoints"]

    # Step 1: Train 3 controlled 10-seed attribution arms on TRAIN [0..911] (`allow_cert=False`)
    variants = ("linear46_cppo", "mlp255_imm_shaped", "mlp255_imm_unshaped")
    train_tasks = [(int(sd), var, smoke) for var in variants for sd in seeds]
    best_ckpts: Dict[str, Dict[str, List[float]]] = {v: {} for v in variants}
    final_ckpts: Dict[str, Dict[str, List[float]]] = {v: {} for v in variants}
    train_metas: Dict[str, Dict[str, dict]] = {v: {} for v in variants}

    with ProcessPoolExecutor(max_workers=min(workers, len(train_tasks))) as ex:
        futs = [ex.submit(_train_worker, tk) for tk in train_tasks]
        for f in as_completed(futs):
            var, sd, tb, tf, meta = f.result()
            best_ckpts[var][str(sd)] = tb
            final_ckpts[var][str(sd)] = tf
            train_metas[var][str(sd)] = meta

    # Step 2: Evaluate reference `PredVQ_v9_1_Adapt`, `LinearIdxV91_46p (CEM)`, all 6 new trained checkpoints
    # (`BestVal` & `FinalIter` x 3 variants), and `16` simultaneous 16-constant random perturbations on `DEV64`
    joint_archs = build_joint_random_16_archs(n_draws=n_joint_draws, rng_seed=20261210)
    eval_tasks: List[tuple] = []
    for sd in seeds:
        eval_tasks.append(("PredVQ_v9_1_Adapt", int(sd), "c99", b91[str(sd)], V91_FROZEN_ARCH, split_nm, eps))
        eval_tasks.append(("Linear46_CEM", int(sd), "linear46", b_lin_cem[str(sd)], V91_FROZEN_ARCH, split_nm, eps))
        eval_tasks.append(("Linear46_CPPO_BestVal", int(sd), "linear46", best_ckpts["linear46_cppo"][str(sd)], V91_FROZEN_ARCH, split_nm, eps))
        eval_tasks.append(("Linear46_CPPO_FinalIter", int(sd), "linear46", final_ckpts["linear46_cppo"][str(sd)], V91_FROZEN_ARCH, split_nm, eps))
        eval_tasks.append(("MLP255_ImmShaped_BestVal", int(sd), "c99", best_ckpts["mlp255_imm_shaped"][str(sd)], V91_FROZEN_ARCH, split_nm, eps))
        eval_tasks.append(("MLP255_ImmShaped_FinalIter", int(sd), "c99", final_ckpts["mlp255_imm_shaped"][str(sd)], V91_FROZEN_ARCH, split_nm, eps))
        eval_tasks.append(("MLP255_ImmUnshaped_BestVal", int(sd), "c99", best_ckpts["mlp255_imm_unshaped"][str(sd)], V91_FROZEN_ARCH, split_nm, eps))
        eval_tasks.append(("MLP255_ImmUnshaped_FinalIter", int(sd), "c99", final_ckpts["mlp255_imm_unshaped"][str(sd)], V91_FROZEN_ARCH, split_nm, eps))
        for j_key, (_mults, j_arch) in joint_archs.items():
            eval_tasks.append((j_key, int(sd), "c99", b91[str(sd)], j_arch, split_nm, eps))

    raw_by_arm: Dict[str, Dict[int, dict]] = {}
    with ProcessPoolExecutor(max_workers=min(workers, len(eval_tasks))) as ex:
        futs2 = [ex.submit(_eval_attrib_or_joint_worker, tk) for tk in eval_tasks]
        for f in as_completed(futs2):
            arm_nm, sd, payload = f.result()
            raw_by_arm.setdefault(arm_nm, {})[sd] = payload

    # Step 3: Empirical Bounded-Logit Preemption Audit across frozen `PredVQ_v9_1_Adapt` seeds
    preempt_tasks = [(int(sd), b91[str(sd)], split_nm, eps) for sd in seeds]
    preempt_rows: List[dict] = []
    with ProcessPoolExecutor(max_workers=min(workers, len(preempt_tasks))) as ex:
        for f in as_completed([ex.submit(_audit_preempt_seed_worker, tk) for tk in preempt_tasks]):
            preempt_rows.append(f.result())

    tot_c0 = sum(r["total_comp_u0"] for r in preempt_rows)
    tot_nn_all = sum(r["dl_nonneg_all"] for r in preempt_rows)
    tot_qp = sum(r["q_pos_cnt"] for r in preempt_rows)
    tot_nn_qp = sum(r["dl_nonneg_q_pos"] for r in preempt_rows)
    tot_th = sum(r["above_th242_cnt"] for r in preempt_rows)
    tot_nn_th = sum(r["dl_nonneg_above_th242"] for r in preempt_rows)
    tot_th_aet = sum(r["above_th242_with_aet_cnt"] for r in preempt_rows)
    tot_pre_aet = sum(r["above_th242_preempts_aet_cnt"] for r in preempt_rows)
    min_dl_th = min((r["min_dl_above_th242"] for r in preempt_rows if r["above_th242_cnt"] > 0), default=0.0)
    preemption_audit = {
        "total_completing_u0_evals": tot_c0,
        "dl_nonneg_overall_pct": round(100.0 * tot_nn_all / float(max(1, tot_c0)), 2),
        "q_pos_evals": tot_qp,
        "dl_nonneg_when_q_pos_pct": round(100.0 * tot_nn_qp / float(max(1, tot_qp)), 2),
        "above_emp_thresh_evals": tot_th,
        "dl_nonneg_above_emp_thresh_pct": round(100.0 * tot_nn_th / float(max(1, tot_th)), 2),
        "above_emp_thresh_with_competing_aet_evals": tot_th_aet,
        "empirical_aet_preemption_rate_pct": round(100.0 * tot_pre_aet / float(max(1, tot_th_aet)), 2),
        "min_dl_u0_above_emp_thresh": round(float(min_dl_th), 4),
    }

    mats_by_arm = {k: _extract_seed_ep_matrices(v, len(eps)) for k, v in raw_by_arm.items()}
    agg_by_arm = {k: _agg_matrices(m) for k, m in mats_by_arm.items()}

    # Paired head-to-head statistics vs `PredVQ_v9_1_Adapt`
    attrib_arms = (
        "Linear46_CEM",
        "Linear46_CPPO_BestVal",
        "Linear46_CPPO_FinalIter",
        "MLP255_ImmShaped_BestVal",
        "MLP255_ImmShaped_FinalIter",
        "MLP255_ImmUnshaped_BestVal",
        "MLP255_ImmUnshaped_FinalIter",
    )
    metric_keys = ("nom_sla", "nom_async", "nom_wue", "stress3_sla", "tighten_sla", "eesm_nom_async", "eesm_bler20_sla")
    paired_vs_v91: Dict[str, dict] = {}
    for ak in attrib_arms:
        paired_vs_v91[ak] = {}
        for mk in metric_keys:
            st_p = paired_dual_stats_v75(mats_by_arm["PredVQ_v9_1_Adapt"][mk], mats_by_arm[ak][mk], n_boot=(500 if smoke else 10000))
            paired_vs_v91[ak][mk] = {
                "v91_mean_pct": round(agg_by_arm["PredVQ_v9_1_Adapt"][mk]["mean"] * 100.0, 2),
                "arm_mean_pct": round(agg_by_arm[ak][mk]["mean"] * 100.0, 2),
                "mean_diff_pp": round(float(st_p["mean_diff"]) * 100.0, 2),
                "ci95_pp": [round(float(st_p["ci95_low"]) * 100.0, 2), round(float(st_p["ci95_high"]) * 100.0, 2)],
                "p_boot": float(st_p["boot_p_raw"]),
                "w_t_l": st_p["episode_w_t_l"],
                "sign_p": float(st_p["exact_sign_p"]),
            }

    # Joint 16-constant simultaneous random perturbation aggregation
    base_agg = agg_by_arm["PredVQ_v9_1_Adapt"]
    j_keys = sorted(joint_archs.keys())
    joint_metrics = ("nom_sla", "nom_async", "stress3_sla", "tighten_sla", "eesm_nom_async", "eesm_bler20_sla")
    joint_max_abs_pp: Dict[str, float] = {}
    joint_mean_abs_pp: Dict[str, float] = {}
    joint_min_pct: Dict[str, float] = {}
    joint_max_pct: Dict[str, float] = {}
    for mk in joint_metrics:
        b_pct = base_agg[mk]["mean"] * 100.0
        vals = [agg_by_arm[jk][mk]["mean"] * 100.0 for jk in j_keys]
        adiffs = [abs(v - b_pct) for v in vals]
        joint_max_abs_pp[f"max_abs_{mk}_delta_pp"] = round(max(adiffs), 2)
        joint_mean_abs_pp[f"mean_abs_{mk}_delta_pp"] = round(sum(adiffs) / float(len(adiffs)), 2)
        joint_min_pct[mk] = round(min(vals), 2)
        joint_max_pct[mk] = round(max(vals), 2)

    fort_doc = json.loads((ROOT / FORT_SUMMARY_PATH).read_text(encoding="utf-8"))
    diag_doc = json.loads((ROOT / DIAG_SUMMARY_PATH).read_text(encoding="utf-8"))
    comp_refs: Dict[str, Dict[str, float]] = {
        "vs_Linear46_CEM": {mk: agg_by_arm["Linear46_CEM"][mk]["mean"] * 100.0 for mk in joint_metrics},
        "vs_Linear46_CPPO_BestVal": {mk: agg_by_arm["Linear46_CPPO_BestVal"][mk]["mean"] * 100.0 for mk in joint_metrics},
        "vs_Linear46_CPPO_FinalIter": {mk: agg_by_arm["Linear46_CPPO_FinalIter"][mk]["mean"] * 100.0 for mk in joint_metrics},
    }
    if not smoke:
        comp_refs["vs_NoVQ_lam6_Raw"] = {mk: fort_doc["arms"]["NoVQ_lam6_Raw"][mk]["mean"] * 100.0 for mk in joint_metrics}
        comp_refs["vs_PredVQ_v8_Adapt"] = {mk: fort_doc["arms"]["PredVQ_v8_Adapt"][mk]["mean"] * 100.0 for mk in joint_metrics}
        comp_refs["vs_Lyap_CPPO_PID_BestVal"] = {mk: diag_doc["lyap_cppo_pid_dev64_full"]["BestVal"][mk]["mean"] * 100.0 for mk in joint_metrics}
        comp_refs["vs_Lyap_CPPO_PID_FinalIter"] = {mk: diag_doc["lyap_cppo_pid_dev64_full"]["FinalIter"][mk]["mean"] * 100.0 for mk in joint_metrics}

    joint_comp_margins: Dict[str, dict] = {}
    for ck, cref in comp_refs.items():
        pos_cnt: Dict[str, int] = {}
        worst_m: Dict[str, float] = {}
        base_m: Dict[str, float] = {}
        for mk in joint_metrics:
            b_v = base_agg[mk]["mean"] * 100.0
            c_v = cref[mk]
            margins = [agg_by_arm[jk][mk]["mean"] * 100.0 - c_v for jk in j_keys]
            base_m[mk] = round(b_v - c_v, 2)
            worst_m[mk] = round(min(margins), 2)
            pos_cnt[mk] = sum(1 for m in margins if m > 0.0)
        joint_comp_margins[ck] = {
            "base_v91_minus_comp_pp": base_m,
            "worst_joint16_v91_minus_comp_pp": worst_m,
            f"n_joint{len(j_keys)}_positive_margins": pos_cnt,
        }

    summary = {
        "version": "v9_1_dev64_rl_attrib_joint_sens_20261209",
        "slice": f"{split_nm}[{eps[0]}..{eps[-1]}]",
        "n_episodes": len(eps),
        "n_seeds": len(seeds),
        "allow_cert": False,
        "prior_locks_verified": 381,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "rl_attribution_arms_dev64": {
            ak: agg_by_arm[ak]
            for ak in ("PredVQ_v9_1_Adapt", *attrib_arms)
        },
        "paired_vs_predvq_v9_1_adapt_dev64": paired_vs_v91,
        "training_convergence_summary": {
            var: {
                "strict_100pct_val_seeds": f"{sum(1 for m in train_metas[var].values() if m['val5s_met'] >= 0.9999)}/{len(seeds)}",
                "mean_best_val5s_met": round(sum(m["val5s_met"] for m in train_metas[var].values()) / float(len(seeds)), 4),
                "mean_best_val5s_async": round(sum(m["val5s_async_timely"] for m in train_metas[var].values()) / float(len(seeds)), 4),
                "mean_final_val5s_met": round(sum(m["final_iter_val5s_met"] for m in train_metas[var].values()) / float(len(seeds)), 4),
                "mean_final_val5s_async": round(sum(m["final_iter_val5s_async_timely"] for m in train_metas[var].values()) / float(len(seeds)), 4),
            }
            for var in variants
        },
        "joint_16const_random_20pct_perturbation": {
            "n_constants_simultaneously_perturbed": 16,
            "n_random_draws": len(j_keys),
            "rng_seed": 20261210,
            "distribution": "Independent Uniform[0.80, 1.20]^16 across all 16 fixed deployment constants simultaneously",
            "max_abs_deltas_pp": joint_max_abs_pp,
            "mean_abs_deltas_pp": joint_mean_abs_pp,
            "min_pct_across_draws": joint_min_pct,
            "max_pct_across_draws": joint_max_pct,
            "same_slice_comparator_margins_pp": joint_comp_margins,
            "draws": {
                jk: {
                    "multipliers": joint_archs[jk][0],
                    "metrics_pct": {mk: round(agg_by_arm[jk][mk]["mean"] * 100.0, 2) for mk in joint_metrics},
                }
                for jk in j_keys
            },
        },
        "bounded_logit_preemption_empirical_audit_dev64": preemption_audit,
    }

    if smoke:
        print(f"SMOKE V9.1 RL ATTRIB & JOINT SENS: PASS | preempt={preemption_audit}")
        return summary

    RL_ATTRIB_DIR.mkdir(parents=True, exist_ok=True)
    weights_doc = {
        "version": "v9_1_dev64_rl_attrib_joint_sens_20261209",
        "train_split": "train[0..911]",
        "allow_cert": False,
        "batches_per_seed": 355200,
        "seeds": list(seeds),
        "checkpoints_best_val": best_ckpts,
        "checkpoints_final_iter": final_ckpts,
        "train_metadata": train_metas,
    }
    RL_ATTRIB_WEIGHTS_PATH.write_text(json.dumps(weights_doc, indent=2) + "\n", encoding="utf-8")
    RL_ATTRIB_SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    assert verify_all_381_prior_locks_untouched()["total_all_prior"] == 381
    lock_files = {
        "r20_6g_tsn/std_rl/v9_1_dev64_rl_attrib_and_joint_sens.py": sha256_file(Path(__file__).resolve()),
        "r20_6g_tsn/artifacts/v9_1_dev64_rl_attrib_joint_sens_20261209/v9_1_dev64_rl_attrib_10seeds.json": sha256_file(RL_ATTRIB_WEIGHTS_PATH),
        "r20_6g_tsn/artifacts/v9_1_dev64_rl_attrib_joint_sens_20261209/summary_v9_1_dev64_rl_attrib_joint_sens.json": sha256_file(RL_ATTRIB_SUMMARY_PATH),
    }
    RL_ATTRIB_LOCK_PATH.write_text(
        json.dumps(
            {
                "version": "v9_1_dev64_rl_attrib_joint_sens_20261209",
                "prior_locks_verified": 381,
                "attrib_locks": len(lock_files),
                "total_locks": 381 + len(lock_files),
                "files": lock_files,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"V9.1 DEV64 RL ATTRIB & JOINT 16-CONST SENS COMPLETE | "
        f"vs_Lin46_CPPO={json.dumps(paired_vs_v91['Linear46_CPPO_BestVal'])} | "
        f"vs_MLP_ImmShaped={json.dumps(paired_vs_v91['MLP255_ImmShaped_BestVal'])} | "
        f"joint16_max={json.dumps(joint_max_abs_pp)} | preempt={json.dumps(preemption_audit)}"
    )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=56)
    ap.add_argument("--smoke", action="store_true")
    ns = ap.parse_args()
    run_dev64_rl_attrib_and_joint_sens(workers=ns.workers, smoke=ns.smoke)
