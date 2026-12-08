r"""Peer-Reviewed Centralized Constrained-RL External Baseline (`Lyap-CPPO-PID`, `293` params).

Implements a fair, equal-shell, equal-budget centralized Lyapunov-guided PID-Lagrangian PPO baseline
anchored in two peer-reviewed foundations:
  - Bi et al., *IEEE Trans. Wireless Commun.*, 2021 (`bi2020lydroo`): centralized Lyapunov virtual-queue
    drift-plus-penalty (DPP) guided deep RL resource allocation;
  - Stooke et al., *Proc. ICML*, 2020 (`stooke2020pid`): standard PID-Lagrangian Constrained PPO (with
    Schulman et al. GAE + PPO-Clip).

Fairness & Scientific Isolation Contract (`0.00%` runtime override, zero class names):
  1. Identical Environment, Plackett-Luce Menu, & Cross-Layer Shell:
     - Shares the exact centralized Plackett-Luce dual-slot grant menu (`U_0, U_1` + `stop`, greedy
       `argmax` online, `0.00%` hard runtime override), strict causal cutoff (`t_pub < t_cut`),
       causal TSCAI phase-drift slot gating (`drift_act`), cross-layer VQ-coupled SINR backoff
       (`CrossLayerCausalFrontendV45`), and settled Freedman-buffered virtual queue `Q_u(b)` + `V_t`
       (`ExactFreedmanCausalCalibrator`).
  2. Higher-Capacity `14 -> 16 -> 3` Actor (`293` active params vs. `PredVQ-RL`'s `255` active params):
     - Consumes a 14-D scale-invariant, class-name-free state of raw wireless, public contract,
       congestion, and settled Lyapunov backlog features.
     - Omits `PredVQ-RL`'s multi-TB HARQ-802.1Qbv survival model (`pi_u0, pi_u1, pi_skip`, TAS cliff
       indicators), 1-step survival-weighted `PredVQ` (`g_{u,p}`, `eta_pred`), and 4-observer risk `s_u(b)`.
     - Uses classic slot-symmetric settled Lyapunov DPP backlog priority `w_vq * Q_u(b) * min(1, C/B)`
       on physically non-expired periodic packets (`rem_ms >= deliv_u0_ms`), leaving slot differentiation
       between `U_0` and `U_1` entirely to the learned `(l_u0, l_u1, l_skip)` neural logits.
  3. Standard Immediate Single-Step CMDP Credit & Equal `355.2k`-Batch 10-Seed Training Budget:
     - Trains strictly on `TRAIN [0..911]` (`allow_cert=False`, `74` iters x `12` eps x `400` batches
       = `355.2k` batches/seed across `E3_SEEDS_10`), with immediate per-batch NW-TT timely AET reward
       minus PRB penalty and immediate per-batch periodic SLA miss + settled quadratic Lyapunov drift cost
       (without `PredVQ-RL`'s cross-batch TB-byte parent-grant map or survival-margin shaping).
  4. Strict Zero-Modification Guarantee:
     - ZERO edits to any of the `370/370` locked repository files; generates unlocked C++17 derivative
       `indep_nr_tsn_stack_sim_v9_1_ext.cpp` verified at `0/288` cross-language grant parity across 6 arms.
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    MS,
    PERIOD_NS,
    SeedSplitConfig,
    make_v4_cell_config,
    sha256_file,
)
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import episode_allowed_miss_budget
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import ExactFreedmanCausalCalibrator, OARCv3Config
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal, keyed_u01
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    _BU4PickStep,
    _sigmoid,
    _softmax,
    _softplus,
    order_slot_grants_general,
)
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import make_pure_sla_tighten_cfg
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_V_MAX
from r20_6g_tsn.hetero_vq.stage_e3_v4 import IN_DIST_REGIMES as TRAIN_REGIMES_3
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.std_rl.cmdp_rollout import CMDPTransition, critic16_forward, num_critic16_params
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import CPPOExactCreditR2Config
from r20_6g_tsn.std_rl.cppo_tuned_v46 import (
    _AdamWState,
    _AntiWindupPIDLagrangian,
    _RunningNorm,
    critic16_fused_huber_backward_add,
)
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import CrossLayerCausalFrontendV45
from r20_6g_tsn.std_rl.safe_rl_algos import VAL_PAIRS_12, _select_lex_val
from r20_6g_tsn.std_rl.v6_1_core_refinement import OARC_V61_ADAPT_BASE_CFG
from r20_6g_tsn.std_rl.v7_oarc_v5_core import CausalSeparatedSINRChannel, OARCv5DualAdaptiveCalibrator
from r20_6g_tsn.std_rl.v8_predvq_core import (
    ParametricTimingModel,
    V8_CPPO_PID_CFG,
    build_nonaligned_phase_messages,
    extract_v8_scale_invariant_critic_feat,
    make_timing_regime_cell_config,
    run_episode_with_tscai_bats,
)
from r20_6g_tsn.std_rl.v9_1_predvq_core import PredVQv91CausalPolicy, V91ArchConfig
from r20_6g_tsn.std_rl.v9_predvq_core import V9_NUM_PARAMS, backlog_tightness_weight

# ---------------------------------------------------------------------------
# 1. `293`-Parameter Centralized `14 -> 16 -> 3` Actor + 2 Softplus Scalars
# ---------------------------------------------------------------------------

LYAP_INPUT_DIM: int = 14
LYAP_HIDDEN_DIM: int = 16
LYAP_OUTPUT_DIM: int = 3
LYAP_MLP_WEIGHTS: int = (
    LYAP_HIDDEN_DIM * LYAP_INPUT_DIM
    + LYAP_HIDDEN_DIM
    + LYAP_OUTPUT_DIM * LYAP_HIDDEN_DIM
    + LYAP_OUTPUT_DIM
)  # 224 + 16 + 48 + 3 = 291
LYAP_IDX_PRB: int = 291
LYAP_IDX_VQ: int = 292
LYAP_CPPO_NUM_PARAMS: int = 293

CKERN_DIR = Path(__file__).resolve().parent / "c_kernel"
CPP_V91_LOCKED_SRC = CKERN_DIR / "indep_nr_tsn_stack_sim_v9_1.cpp"
CPP_V91_LOCKED_SHA256 = "36856044c53b8a656150001edaba347754fce2da2be73986024b9609069a5c4a"
CPP_V91_EXT_SRC = CKERN_DIR / "indep_nr_tsn_stack_sim_v9_1_ext.cpp"
CPP_V91_EXT_EXE = CKERN_DIR / (
    "indep_nr_tsn_stack_sim_v9_1_ext.exe" if platform.system() == "Windows" else "indep_nr_tsn_stack_sim_v9_1_ext"
)


def lyap_cppo_actor_forward_ue(theta: Sequence[float], feat: Sequence[float]) -> Tuple[List[float], List[float]]:
    """Single-UE forward pass for `14 -> 16 -> 3` equivariant `tanh` MLP."""
    b1_off = LYAP_HIDDEN_DIM * LYAP_INPUT_DIM  # 224
    w2_off = b1_off + LYAP_HIDDEN_DIM          # 240
    b2_off = w2_off + LYAP_OUTPUT_DIM * LYAP_HIDDEN_DIM  # 288
    hid = [0.0] * LYAP_HIDDEN_DIM
    for h in range(LYAP_HIDDEN_DIM):
        row = h * LYAP_INPUT_DIM
        s = theta[b1_off + h]
        for i in range(LYAP_INPUT_DIM):
            s += theta[row + i] * feat[i]
        hid[h] = math.tanh(s)
    out = [0.0] * LYAP_OUTPUT_DIM
    for o in range(LYAP_OUTPUT_DIM):
        row2 = w2_off + o * LYAP_HIDDEN_DIM
        s2 = theta[b2_off + o]
        for h in range(LYAP_HIDDEN_DIM):
            s2 += theta[row2 + h] * hid[h]
        out[o] = s2
    return hid, out


def lyap_cppo_fused_ppo_step(
    theta: Sequence[float],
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
    """Exact analytical PPO-Clip + entropy backpropagation for `293`-param Plackett-Luce actor."""
    n_elig = len(elig_feats)
    if n_elig == 0 or not picks:
        return 0.0, 0

    raw_prb = max(-10.0, min(10.0, float(theta[LYAP_IDX_PRB])))
    raw_vq = max(-10.0, min(10.0, float(theta[LYAP_IDX_VQ])))
    prb_w = 0.08 * _softplus(raw_prb)
    w_vq = _softplus(raw_vq) if use_vq else 0.0
    d_prb_w_d_raw = (0.08 * _sigmoid(raw_prb)) if (-10.0 < float(theta[LYAP_IDX_PRB]) < 10.0) else 0.0
    d_wvq_d_raw = _sigmoid(raw_vq) if (use_vq and -10.0 < float(theta[LYAP_IDX_VQ]) < 10.0) else 0.0

    ue_hids: List[List[float]] = []
    ue_outs: List[List[float]] = []
    for f in elig_feats:
        h, o = lyap_cppo_actor_forward_ue(theta, f)
        ue_hids.append(h)
        ue_outs.append(o)

    d_ue_out = [[0.0, 0.0, 0.0] for _ in range(n_elig)]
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
            l0, l1, lskip = ue_outs[u_idx]
            diff = (l0 if pos == 0 else l1) - lskip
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
            d_ue_out[u_idx][pos] += d_obj_dsc * scale * d_base_ddiff
            d_ue_out[u_idx][2] -= d_obj_dsc * scale * d_base_ddiff
            d_prb_w -= d_obj_dsc * w_norm
            if use_vq and q_g_pos != 0.0:
                d_w_vq += d_obj_dsc * q_g_pos

    if not any_grad:
        return kl_k3_sum, n_picks

    grads[LYAP_IDX_PRB] += d_prb_w * d_prb_w_d_raw
    if use_vq:
        grads[LYAP_IDX_VQ] += d_w_vq * d_wvq_d_raw

    b1_off = LYAP_HIDDEN_DIM * LYAP_INPUT_DIM
    w2_off = b1_off + LYAP_HIDDEN_DIM
    b2_off = w2_off + LYAP_OUTPUT_DIM * LYAP_HIDDEN_DIM

    for u_idx in range(n_elig):
        do = d_ue_out[u_idx]
        if do[0] == 0.0 and do[1] == 0.0 and do[2] == 0.0:
            continue
        hid = ue_hids[u_idx]
        feat = elig_feats[u_idx]
        d_hid = [0.0] * LYAP_HIDDEN_DIM
        for o in range(LYAP_OUTPUT_DIM):
            g_o = do[o]
            if g_o == 0.0:
                continue
            grads[b2_off + o] += g_o
            row2_off = w2_off + o * LYAP_HIDDEN_DIM
            for h in range(LYAP_HIDDEN_DIM):
                grads[row2_off + h] += g_o * hid[h]
                d_hid[h] += g_o * theta[row2_off + h]
        for h in range(LYAP_HIDDEN_DIM):
            dh = d_hid[h] * (1.0 - hid[h] * hid[h])
            grads[b1_off + h] += dh
            row_off = h * LYAP_INPUT_DIM
            for i in range(LYAP_INPUT_DIM):
                grads[row_off + i] += dh * feat[i]

    return kl_k3_sum, n_picks


# ---------------------------------------------------------------------------
# 2. 14-D Scale-Invariant, Class-Name-Free Raw Wireless + Settled-VQ Features
# ---------------------------------------------------------------------------

def extract_lyap_cppo_14d_features(
    u: int,
    elig_count: int,
    next_tscai_count: int,
    max_raw_q: float,
    q_u: float,
    tmodel: ParametricTimingModel,
    batch: int,
    cut_ns: int,
    ledger: HeteroVQLedger,
    channel: InFCorrelatedChannel,
    cfg: CellConfig,
    use_vq: bool = True,
) -> List[float]:
    """Extract 14-D public contract + wireless + settled-VQ features (zero HARQ-TAS survival model)."""
    st = ledger.ues[u]
    est_b, _ = st.estimate()
    rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
    m_now = channel.public_mcs(u, batch)
    m_bar = channel.public_mean_mcs(u)
    cap_full = channel.width_table(m_now)[cfg.channel.prbs_per_slot]
    is_retx = st.retry_debt_bytes > 0

    is_prot = 1.0 if (st.spec.is_periodic and st.spec.is_protected_sla) else 0.0
    eps_c = max(0.004, 1.0 - st.spec.sla_target_timely) if is_prot > 0.5 else 1.0
    f1 = min(1.5, 0.02 / eps_c) if is_prot > 0.5 else 0.0
    is_asy = 0.0 if st.spec.is_periodic else 1.0

    completable_1slot = 1.0 if cap_full >= est_b else 0.0
    rel_fade = (m_now - m_bar) / 5.0
    vq_lvl = min(2.5, max(0.0, float(q_u))) if use_vq else 0.0
    if not use_vq or st.spec.is_periodic:
        vq_fair = 0.0
    else:
        vq_fair = math.tanh(max(0.0, st.vq_starvation) / 2.0) / (1.0 + 3.0 * max(0.0, float(max_raw_q)))

    g_batch = float(max(1, cfg.channel.max_grants_per_batch))
    cong_feat = 0.5 * min(2.0, elig_count / (2.0 * g_batch)) + 0.5 * min(2.0, next_tscai_count / g_batch)
    ref_hor_ms = max(5.0, 4.0 * tmodel.period_ms)

    return [
        is_prot,
        f1,
        is_asy,
        min(1.5, est_b / 1000.0),
        max(-0.5, min(1.5, rem_ms / ref_hor_ms)),
        (m_now - 5.0) / 11.0,
        rel_fade,
        completable_1slot,
        min(1.5, cap_full / float(max(1, est_b))),
        st.completion_ratio(),
        1.0 if is_retx else 0.0,
        vq_lvl,
        vq_fair,
        cong_feat,
    ]


# ---------------------------------------------------------------------------
# 3. Standard Immediate Single-Step CMDP Collector (`LyapCPPOPIDImmediateCollector`)
# ---------------------------------------------------------------------------

class LyapCPPOPIDImmediateCollector:
    """Standard single-step CMDP rollout collector with settled Lyapunov VQ DPP scoring."""

    def __init__(
        self,
        theta: Sequence[float],
        temperature: float,
        rng_ns: str,
        rng_ep_tag: int,
        use_vq: bool = True,
        miss_cost_weight: float = 1.40,
        pos_drift_weight: float = 0.050,
        q_level_weight: float = 0.008,
        fair_boost: float = 0.70,
        oarc_cfg: OARCv3Config = OARC_V61_ADAPT_BASE_CFG,
    ):
        self.theta = list(theta)
        self.temperature = float(temperature)
        self.rng_ns = rng_ns
        self.rng_ep_tag = int(rng_ep_tag)
        self.use_vq = bool(use_vq)
        self.name = "lyap_cppo_pid_collector"
        self.miss_cost_weight = float(miss_cost_weight)
        self.pos_drift_weight = float(pos_drift_weight)
        self.q_level_weight = float(q_level_weight)
        self.fair_boost = float(fair_boost)
        self.base_oarc_cfg = oarc_cfg
        self.v_max = float(oarc_cfg.v_max)
        self.prb_w = 0.08 * _softplus(max(-10.0, min(10.0, self.theta[LYAP_IDX_PRB])))
        self.w_vq = _softplus(max(-10.0, min(10.0, self.theta[LYAP_IDX_VQ]))) if self.use_vq else 0.0

        self.transitions: List[CMDPTransition] = []
        self._hooked_ledger_id = -1
        self._tmodel: Optional[ParametricTimingModel] = None
        self.calibrator = ExactFreedmanCausalCalibrator(oarc_cfg)
        self._prev_q_sq_sum = 0.0
        self._last_miss: List[int] = []
        self._allowed_budget: List[int] = []
        self._async_timely_cnt: List[int] = []
        self._async_total_cnt: List[int] = []
        self._unattributed_async_rew = 0.0
        self._pending_miss_c = 0.0

    def reset(self, cfg: CellConfig) -> None:
        self.transitions = []
        self._hooked_ledger_id = -1
        self._tmodel = ParametricTimingModel.from_cell_config(cfg)
        param_ocfg = replace(
            self.base_oarc_cfg,
            fb_rtt_thresh_ms=self._tmodel.fb_rtt_anom_ms,
            enable_pred_cbf=False,
            r_min=-1,
        )
        self.calibrator = ExactFreedmanCausalCalibrator(param_ocfg)
        self.calibrator.reset(cfg)
        n = cfg.num_ues
        self._prev_q_sq_sum = 0.0
        self._last_miss = [0] * n
        self._allowed_budget = [1] * n
        self._async_timely_cnt = [0] * n
        self._async_total_cnt = [0] * n
        self._unattributed_async_rew = 0.0
        self._pending_miss_c = 0.0
        for u in range(n):
            sp = cfg.class_of_ue(u)
            if sp.is_periodic and sp.is_protected_sla:
                self._allowed_budget[u] = max(
                    1, episode_allowed_miss_budget(sp.sla_target_timely, sp.period_ns, cfg.episode_duration_ns)
                )

    def _attach_immediate_nwtt_observer(self, ledger: HeteroVQLedger, cfg: CellConfig) -> None:
        """Immediate single-step reward attribution on NW-TT egress in the current batch."""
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

            st.observe_nwtt_egress = _make_wrapped(u, st, orig_fn)  # type: ignore[method-assign]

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
        self._attach_immediate_nwtt_observer(ledger, cfg)
        q_rc, _v_t, _, _b_hat, _ = self.calibrator.observe_and_update(ledger, cfg)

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
                if self.transitions:
                    self.transitions[-1].step_cost += mc
                else:
                    self._pending_miss_c += mc

        if self.use_vq:
            n_prot = max(1, sum(1 for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla))
            scale_8 = 8.0 / float(n_prot)
            cur_q_sq = 0.5 * scale_8 * sum(
                q_rc[u] * q_rc[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla
            )
            pos_drift = max(0.0, cur_q_sq - self._prev_q_sq_sum)
            self._prev_q_sq_sum = cur_q_sq
            drift_c = self.pos_drift_weight * pos_drift + self.q_level_weight * scale_8 * sum(
                q_rc[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla
            )
            if self.transitions and drift_c > 0.0:
                self.transitions[-1].step_cost += drift_c

        elig = ledger.eligible_ues(batch, set())
        if not elig:
            self.calibrator.commit_observation([], ledger)
            return []

        next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
        n_elig = len(elig)
        max_raw_q = max(
            (q_rc[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla),
            default=0.0,
        )

        elig_feats: List[List[float]] = []
        ue_outs: List[List[float]] = []
        ue_meta: List[Tuple[int, int, int, float]] = []
        critic_meta: List[Tuple[int, int, float, bool]] = []

        for u in elig:
            st = ledger.ues[u]
            feat = extract_lyap_cppo_14d_features(
                u=u,
                elig_count=n_elig,
                next_tscai_count=next_tscai,
                max_raw_q=(max_raw_q if self.use_vq else 0.0),
                q_u=(q_rc[u] if self.use_vq else 0.0),
                tmodel=self._tmodel,
                batch=batch,
                cut_ns=cut_ns,
                ledger=ledger,
                channel=channel,
                cfg=cfg,
                use_vq=self.use_vq,
            )
            elig_feats.append(feat)
            ue_outs.append(lyap_cppo_actor_forward_ue(self.theta, feat)[1])
            est_b, _ = st.estimate()
            m_now = channel.public_mcs(u, batch)
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            ue_meta.append((u, est_b, m_now, rem_ms))
            critic_meta.append((u, m_now, rem_ms, st.spec.is_periodic))

        critic_feat = extract_v8_scale_invariant_critic_feat(
            critic_meta, q_rc, self._allowed_budget, next_tscai, 0.0, batch, ledger, cfg
        )

        chosen: List[Tuple[int, int]] = []
        used_idx: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        picks: List[_BU4PickStep] = []
        inv_t = 1.0 / self.temperature
        inv_vmax = 1.0 / self.v_max
        prb_pen_step = 0.0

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
                    u, est_b, m_now, rem_ms = ue_meta[u_idx]
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    scale = 0.35 + 0.65 * frac
                    w_norm = w / float(cfg.channel.prbs_per_slot)
                    st = ledger.ues[u]
                    if self.use_vq and st.spec.is_periodic and st.spec.is_protected_sla and rem_ms >= self._tmodel.deliv_u0_ms:
                        q_g_pos = max(0.0, float(q_rc[u])) * frac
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
            u, _, _, _ = ue_meta[u_idx]
            w = w_list[chosen_idx]
            chosen.append((u, pos))
            used_idx.add(u_idx)
            cnt[pos] += 1
            free[pos] -= w
            prb_pen_step += 0.012 * w_norm

        if picks:
            self.transitions.append(
                CMDPTransition(
                    batch=batch,
                    elig_feats=elig_feats,
                    critic_feat=critic_feat,
                    picks=picks,
                    step_reward=-prb_pen_step,
                    step_cost=0.0,
                )
            )

        plan = order_slot_grants_general([u for u, p in chosen if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            [u for u, p in chosen if p == 1], 1, batch, ledger, channel, cfg
        )
        self.calibrator.commit_observation(plan, ledger)
        return plan


# ---------------------------------------------------------------------------
# 4. Autonomous Online Deployment Policy (`LyapCPPOPIDCausalPolicy`, `0.00%` Override)
# ---------------------------------------------------------------------------

class LyapCPPOPIDCausalPolicy:
    """Autonomous (`0.00%` runtime override, zero class names) `Lyap-CPPO-PID` deployment policy."""

    def __init__(
        self,
        theta: Sequence[float],
        name: str = "lyap_cppo_pid",
        use_vq: bool = True,
        enable_la_vq_term: bool = True,
        enable_tscai_track: bool = True,
        enable_pure_dyn_la: bool = True,
        oarc_cfg: OARCv3Config = OARC_V61_ADAPT_BASE_CFG,
    ):
        if len(theta) != LYAP_CPPO_NUM_PARAMS:
            raise ValueError(f"Expected {LYAP_CPPO_NUM_PARAMS} params, got {len(theta)}")
        self.theta: Tuple[float, ...] = tuple(float(x) for x in theta)
        self.name = name
        self.use_vq = bool(use_vq)
        self.enable_la_vq_term = bool(enable_la_vq_term)
        self.base_oarc_cfg = oarc_cfg
        self.v_max = float(oarc_cfg.v_max)
        self.prb_weight = 0.08 * _softplus(max(-10.0, min(10.0, self.theta[LYAP_IDX_PRB])))
        self.vq_drift_weight = _softplus(max(-10.0, min(10.0, self.theta[LYAP_IDX_VQ]))) if self.use_vq else 0.0

        self._tmodel: Optional[ParametricTimingModel] = None
        self.calibrator = ExactFreedmanCausalCalibrator(oarc_cfg)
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
            q_rc, v_t, _, _b_hat, _ = self.calibrator.observe_and_update(ledger, cfg)
            self.frontend.pre_select_update(batch, cut_ns, ledger, channel, cfg, q_rc, self.calibrator.last_excess_bler)
            elig = ledger.eligible_ues(batch, set())
            if not elig:
                self.frontend.post_select_commit(batch, cut_ns, [], {}, ledger, cfg)
                self.calibrator.commit_observation([], ledger)
                return []

            next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
            n_elig = len(elig)
            max_raw_q = 0.0 if not self.use_vq else max(
                (q_rc[j] for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla),
                default=0.0,
            )

            ue_info: Dict[int, Tuple[float, float, float, int, int, float, int]] = {}
            fresh_flags: Dict[int, bool] = {}
            for u in elig:
                st = ledger.ues[u]
                feat = extract_lyap_cppo_14d_features(
                    u=u,
                    elig_count=n_elig,
                    next_tscai_count=next_tscai,
                    max_raw_q=max_raw_q,
                    q_u=(q_rc[u] if self.use_vq else 0.0),
                    tmodel=self._tmodel,
                    batch=batch,
                    cut_ns=cut_ns,
                    ledger=ledger,
                    channel=channel,
                    cfg=cfg,
                    use_vq=self.use_vq,
                )
                _, (l_u0, l_u1, l_skip) = lyap_cppo_actor_forward_ue(self.theta, feat)
                est_b, _ = st.estimate()
                m_now = channel.public_mcs(u, batch)
                rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                is_fresh = self.frontend.is_fresh_tscai(u, rem_ms, ledger)
                fresh_flags[u] = is_fresh
                drift_act = self.frontend.drift_slot_action(u, is_fresh)
                ue_info[u] = (l_u0, l_u1, l_skip, est_b, m_now, rem_ms, drift_act)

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
                        l_u0, l_u1, l_skip, est_b, m_now, rem_ms, drift_act = ue_info[u]
                        if drift_act == 2 or (drift_act == 1 and pos == 0):
                            continue
                        w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                        cap_b = channel.width_table(m_now)[w]
                        if cap_b <= 0:
                            continue
                        frac = min(1.0, cap_b / float(max(1, est_b)))
                        st = ledger.ues[u]
                        dl_u = (max(l_u0, l_u1) if (drift_act == 1 and pos == 1) else (l_u0 if pos == 0 else l_u1)) - l_skip
                        is_prot_per = st.spec.is_periodic and st.spec.is_protected_sla
                        base_u = (self.v_max * math.tanh(dl_u / self.v_max)) if (is_prot_per and dl_u >= 0.0) else (v_t * math.tanh(dl_u * inv_vt))
                        if self.use_vq and is_prot_per and rem_ms >= self._tmodel.deliv_u0_ms:
                            q_term = self.vq_drift_weight * max(0.0, float(q_rc[u])) * frac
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
            return plan
        finally:
            if is_sep and orig_set is not None:
                channel.set_la_risk_offset = orig_set  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# 5. Equal-Budget `355.2k`-Batch CPPO-PID Trainer (`train_lyap_cppo_pid_seed`)
# ---------------------------------------------------------------------------

def train_lyap_cppo_pid_seed(
    seed: int,
    timing_regime: str = "cfg1_colocated_k2",
    smoke: bool = False,
) -> Tuple[List[float], List[float], dict]:
    """Train 1 seed of centralized `Lyap-CPPO-PID` strictly on `TRAIN [0..911]` (`allow_cert=False`)."""
    cfg: CPPOExactCreditR2Config = V8_CPPO_PID_CFG
    nonaligned = timing_regime == "cfg4_continuous_nonaligned"
    sc = SeedSplitConfig()
    dim_a = LYAP_CPPO_NUM_PARAMS
    dim_c = num_critic16_params()
    ns = f"ext_lyap_cppo_pid_{timing_regime}_s{seed}"

    theta = [0.08 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
    theta[LYAP_MLP_WEIGHTS - 1] = -0.50
    theta[LYAP_IDX_PRB] = 0.0
    theta[LYAP_IDX_VQ] = 1.55
    phi_r = [0.05 * keyed_normal(ns, 0, "cr", d) for d in range(dim_c)]
    phi_c = [0.05 * keyed_normal(ns, 0, "cc", d) for d in range(dim_c)]

    opt_a = _AdamWState(dim_a, lr=cfg.actor_lr_init, weight_decay=cfg.actor_weight_decay, decay_end_idx=LYAP_MLP_WEIGHTS)
    opt_r = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    opt_c = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    pid = _AntiWindupPIDLagrangian(
        min(cfg.lam_init, cfg.lam_max),
        cfg.kp,
        cfg.ki,
        cfg.kd,
        cfg.lam_min,
        cfg.lam_max,
        cfg.err_ema_beta,
        cfg.safe_integral_decay,
    )
    norm_r = _RunningNorm(std_floor=1.0)
    norm_c = _RunningNorm(std_floor=0.20)

    t_base = make_timing_regime_cell_config(timing_regime, cfg.train_episode_ms * MS)
    val_cfg = make_timing_regime_cell_config(timing_regime, (2_000 if smoke else 5_000) * MS)

    n_iters = 2 if smoke else cfg.iterations
    eps_per_it = 3 if smoke else cfg.episodes_per_iter
    val_iters = {0, 1} if smoke else {10, 21, 32, 42, 53, 63, 73}
    rng = random.Random(20261209 + 7919 * seed)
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

            cm, cc, bats, so = None, None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if nonaligned:
                cm, bats = build_nonaligned_phase_messages("train", ep_id, t_base)
                if rg == "drift_surge_inf":
                    so = -1.0
            elif rg == "drift_surge_inf" and timing_regime == "cfg1_colocated_k2":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, t_base)
            elif rg == "drift_surge_inf":
                so = -1.0

            coll = LyapCPPOPIDImmediateCollector(
                theta=theta,
                temperature=temp,
                rng_ns=ns,
                rng_ep_tag=it * 32 + k + 1,
                use_vq=True,
                miss_cost_weight=cfg.miss_cost_weight,
                pos_drift_weight=cfg.pos_drift_weight,
                q_level_weight=cfg.q_level_weight,
            )
            res = run_episode_with_tscai_bats(
                "train",
                ep_id,
                t_base,
                coll,
                sc,
                False,
                sinr_offset_db=so,
                bats_ns=bats,
                custom_messages=cm,
                custom_channel=cc,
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
                + 6.0 * res.sla_shortfall_sum
                + 0.60 * (0.0 if res.all_protected_slas_met else 1.0)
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
                        kl_b, np_b = lyap_cppo_fused_ppo_step(
                            theta,
                            tr.elig_feats,
                            tr.picks,
                            temp,
                            adv_n,
                            cfg.clip_eps,
                            inv_mb,
                            cfg.entropy_coef,
                            ga,
                            v_max=E3_7_V_MAX,
                            use_vq=True,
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
                    theta[LYAP_IDX_PRB] = max(-6.0, min(6.0, theta[LYAP_IDX_PRB]))
                    theta[LYAP_IDX_VQ] = max(-6.0, min(6.0, theta[LYAP_IDX_VQ]))

        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        mean_met = sum(ep_mets) / float(max(1, len(ep_mets)))
        pid.update(
            (mean_sf - cfg.cost_tol) + cfg.miss_err_weight * (1.0 - mean_met),
            strictly_feasible=(mean_met >= 0.999 and mean_sf <= cfg.cost_tol),
        )

        if it in val_iters:
            pol_v = LyapCPPOPIDCausalPolicy(
                theta,
                name="val_lyap_cppo_pid",
                use_vq=True,
                enable_la_vq_term=False,
                enable_tscai_track=False,
                enable_pure_dyn_la=False,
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
                    "train",
                    ep_v,
                    val_cfg,
                    pol_v,
                    sc,
                    False,
                    sinr_offset_db=so_v,
                    bats_ns=bats_v,
                    custom_messages=cm_v,
                    custom_channel=cc_v,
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
        "curve": val_curve,
    }


# ---------------------------------------------------------------------------
# 6. Unlocked C++17 Kernel Extension Generator & `0/288` 6-Arm Parity Verifier
# ---------------------------------------------------------------------------

_CPP_LYAP_14D_BLOCK = """    /* 6.85 Peer-Reviewed Centralized `Lyap-CPPO-PID` (`lyap_cppo_pid_14d`, `293p`, `14 -> 16 -> 3` + `w_prb`, `w_vq`) */
    if (ps.kind == "lyap_cppo_pid_14d") {
        const auto &th = ps.theta;
        if (th.size() < 293) return {};
        const bool use_vq = ps.use_vq && (ps.mode_code != 2);
        const double prb_w = 0.08 * softplus_225(th[291]);
        const double vq_w = use_vq ? softplus_225(th[292]) : 0.0;
        const double g_batch = (double)std::max(1, bc.max_grants_batch);
        const double cong_feat = 0.5 * std::min(2.0, (double)n_elig / (2.0 * g_batch)) + 0.5 * std::min(2.0, (double)bc.next_tscai / g_batch);
        const double ref_hor_ms = std::max(5.0, 4.0 * bc.period_ms);

        struct Lyap14Item {
            int32_t u, eb, m_now, drift_act;
            bool is_per, is_prot;
            double rem_ms, q_rc, l_u0, l_u1, l_skip;
        };
        std::vector<Lyap14Item> items;
        items.reserve(n_elig);

        for (const auto &e : bc.elig) {
            double rem_ms = (double)e.rem_ns / 1000000.0;
            int32_t m_now = std::clamp(e.m_now, 0, 20);
            int32_t cap_full = bc.wtab[m_now][bc.prbs_per_slot];
            bool is_retx = (e.retry_debt_bytes > 0);
            double is_prot_f = (e.is_per && e.is_prot) ? 1.0 : 0.0;
            double eps_c = (is_prot_f > 0.5) ? std::max(0.004, 1.0 - e.sla_target) : 1.0;
            double f1 = (is_prot_f > 0.5) ? std::min(1.5, 0.02 / eps_c) : 0.0;
            double is_asy_f = e.is_per ? 0.0 : 1.0;
            double comp_1s = (cap_full >= e.est_b) ? 1.0 : 0.0;
            double rel_fade = (double)(e.m_now - e.m_bar) / 5.0;
            double comp_ratio = std::min(0.99, (double)e.acked_since_empty / (double)std::max(1, e.nom_ip_b));
            double vq_lvl = use_vq ? std::min(2.5, std::max(0.0, e.q_rc)) : 0.0;
            double vq_fair = (!use_vq || e.is_per) ? 0.0 : (std::tanh(std::max(0.0, e.vq_starvation) / 2.0) / (1.0 + 3.0 * std::max(0.0, bc.max_prot_debt)));

            std::array<double, 14> feat = {
                is_prot_f, f1, is_asy_f,
                std::min(1.5, (double)e.est_b / 1000.0),
                std::clamp(rem_ms / ref_hor_ms, -0.5, 1.5),
                (double)(e.m_now - 5) / 11.0,
                rel_fade, comp_1s,
                std::min(1.5, (double)cap_full / (double)std::max(1, e.est_b)),
                comp_ratio, is_retx ? 1.0 : 0.0,
                vq_lvl, vq_fair, cong_feat
            };

            std::array<double, 16> hid{};
            for (int32_t h = 0; h < 16; ++h) {
                double s = th[224 + h];
                for (int32_t j = 0; j < 14; ++j) s += th[h * 14 + j] * feat[j];
                hid[h] = std::tanh(s);
            }
            double l_u0 = th[288], l_u1 = th[289], l_skip = th[290];
            for (int32_t h = 0; h < 16; ++h) {
                l_u0 += th[240 + h] * hid[h];
                l_u1 += th[256 + h] * hid[h];
                l_skip += th[272 + h] * hid[h];
            }
            items.push_back({e.ue_id, e.est_b, m_now, e.drift_act, e.is_per, e.is_prot, rem_ms, e.q_rc, l_u0, l_u1, l_skip});
        }

        std::vector<bool> used(items.size(), false);
        int32_t free_p[2] = {bc.prbs_per_slot, bc.prbs_per_slot}, cnt_p[2] = {0, 0};
        std::vector<std::pair<int32_t, int32_t>> raw_chosen;
        const double inv_vt = 1.0 / bc.v_t;

        while ((int32_t)raw_chosen.size() < bc.max_grants_batch) {
            double best_sc = 0.0;
            int32_t bi = -1, bp = -1, bw = 0;
            for (int32_t pos = 0; pos < 2; ++pos) {
                if (cnt_p[pos] >= bc.max_grants_slot || free_p[pos] <= 0) continue;
                for (size_t i = 0; i < items.size(); ++i) {
                    if (used[i]) continue;
                    const auto &it = items[i];
                    if (it.drift_act == 2 || (it.drift_act == 1 && pos == 0)) continue;
                    int32_t w = wtab_min_width(bc.wtab[it.m_now].data(), it.eb, free_p[pos]);
                    int32_t cap = bc.wtab[it.m_now][w];
                    if (cap <= 0) continue;
                    double frac = std::min(1.0, (double)cap / (double)std::max(1, it.eb));
                    double dl_raw = (it.drift_act == 1 && pos == 1) ? std::max(it.l_u0, it.l_u1) : ((pos == 0) ? it.l_u0 : it.l_u1);
                    double dl_u = dl_raw - it.l_skip;
                    double base_u = (it.is_per && it.is_prot && dl_u >= 0.0) ? (4.0 * std::tanh(dl_u / 4.0)) : (bc.v_t * std::tanh(dl_u * inv_vt));
                    double q_term = (use_vq && it.is_per && it.is_prot && it.rem_ms >= bc.deliv_u0_ms) ? (vq_w * std::max(0.0, it.q_rc) * frac) : 0.0;
                    double sc = base_u * (0.35 + 0.65 * frac) - prb_w * ((double)w * inv_prb) + q_term;
                    if (sc > best_sc) { best_sc = sc; bi = (int32_t)i; bp = pos; bw = w; }
                }
            }
            if (bi < 0) break;
            used[bi] = true; cnt_p[bp] += 1; free_p[bp] -= bw;
            raw_chosen.push_back({items[bi].u, bp});
        }
        return order_slots_from_snap(raw_chosen, bc);
    }

"""


def ensure_v91_ext_cpp_source(out_src: Path = CPP_V91_EXT_SRC) -> Path:
    """Deterministically materialize unlocked `indep_nr_tsn_stack_sim_v9_1_ext.cpp` without touching locked v9.1 C++17."""
    cur_sha = sha256_file(CPP_V91_LOCKED_SRC)
    if cur_sha != CPP_V91_LOCKED_SHA256:
        raise RuntimeError(f"Locked {CPP_V91_LOCKED_SRC} SHA-256 mismatch: expected {CPP_V91_LOCKED_SHA256}, got {cur_sha}")
    raw_bytes = CPP_V91_LOCKED_SRC.read_bytes()
    lf = "\r\n" if b"\r\n" in raw_bytes[:512] else "\n"
    txt = raw_bytes.decode("utf-8").replace("\r\n", "\n")

    anchor = '    /* 6.9 `v9` Policies: `predvq_v9_mlp` (`256p`), `linear_idx_v9` (`46p`), `hard_plc_predvq_v9` (`256p`) */\n'
    if anchor not in txt:
        raise RuntimeError("Anchor `6.9 v9 Policies` not found in locked C++17 source!")
    lat_old = 'const bool want_lat = (ps.kind == "causal_exact_1batch_bnb" || ps.kind == "predvq_v9_1_mlp" || ps.kind == "predvq_v9_mlp" || ps.kind == "predvq_v8_mlp");'
    lat_new = 'const bool want_lat = (ps.kind == "causal_exact_1batch_bnb" || ps.kind == "predvq_v9_1_mlp" || ps.kind == "predvq_v9_mlp" || ps.kind == "predvq_v8_mlp" || ps.kind == "lyap_cppo_pid_14d");'
    if lat_old not in txt:
        raise RuntimeError("Latency anchor `want_lat` not found in locked C++17 source!")

    ext_txt = txt.replace(anchor, _CPP_LYAP_14D_BLOCK + anchor, 1).replace(lat_old, lat_new, 1)
    if lf != "\n":
        ext_txt = ext_txt.replace("\n", lf)
    out_bytes = ext_txt.encode("utf-8")
    if not out_src.exists() or out_src.read_bytes() != out_bytes:
        out_src.write_bytes(out_bytes)
    return out_src


def compile_v91_ext_cpp_stack(out_exe: Path = CPP_V91_EXT_EXE, force: bool = False) -> Dict[str, str]:
    from r20_6g_tsn.std_rl.v7_3_surgical_core import IS_WINDOWS, MINGW_BIN_DIR, MINGW_REL_LINK_PREFIXES, _is_binary_fresh

    ext_src = ensure_v91_ext_cpp_source()
    out_exe.parent.mkdir(parents=True, exist_ok=True)
    if not force and _is_binary_fresh(out_exe, (ext_src,)):
        return {"platform": platform.system(), "cpp17_ext_exe": out_exe.as_posix()}
    root_dir = Path(__file__).resolve().parents[2]
    src_rel = ext_src.resolve().relative_to(root_dir).as_posix()
    out_rel = out_exe.resolve().relative_to(root_dir).as_posix() if out_exe.resolve().is_relative_to(root_dir) else out_exe.as_posix()
    if IS_WINDOWS:
        gpp_bin = str(MINGW_BIN_DIR / "g++.exe")
        b_flags: List[str] = []
        for pref in MINGW_REL_LINK_PREFIXES:
            b_flags.extend(["-B", pref])
        cmd = [gpp_bin, "-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-static", *b_flags, "-o", out_rel, src_rel]
    else:
        gpp_bin = os.environ.get("CXX") or shutil.which("g++") or "g++"
        cmd = [gpp_bin, "-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-o", out_rel, src_rel, "-lm"]
    r_p = subprocess.run(cmd, cwd=str(root_dir), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    if r_p.returncode != 0:
        raise RuntimeError(f"v9.1_ext C++17 stack build failed:\nSTDOUT: {r_p.stdout}\nSTDERR: {r_p.stderr}")
    return {"platform": platform.system(), "cpp17_ext_exe": out_rel}


def run_standalone_cpp17_stack_v91_ext(
    policy_specs: Sequence[dict],
    out_json_path: Path,
    ep_start: int = 1016,
    ep_count: int = 64,
    regime: str = "all",
    sync_episodes_path: Optional[Path] = None,
    exe_path: Path = CPP_V91_EXT_EXE,
) -> dict:
    compile_v91_ext_cpp_stack(out_exe=exe_path)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    pol_in = out_json_path.with_name(out_json_path.stem + "_policies_in.json")
    pol_in.write_text(json.dumps(list(policy_specs)), encoding="utf-8")
    cmd = [
        str(exe_path.resolve()),
        "--policies",
        str(pol_in.resolve()),
        "--out",
        str(out_json_path.resolve()),
        "--ep-start",
        str(int(ep_start)),
        "--ep-count",
        str(int(ep_count)),
        "--regime",
        str(regime),
    ]
    if sync_episodes_path is not None:
        cmd.extend(["--sync-episodes", str(sync_episodes_path.resolve())])
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1200)
    pol_in.unlink(missing_ok=True)
    if r.returncode != 0:
        raise RuntimeError(f"v9.1_ext C++17 simulator failed ({r.returncode}):\nSTDOUT: {r.stdout}\nSTDERR: {r.stderr}")
    return json.loads(out_json_path.read_text(encoding="utf-8"))


def make_cpp_lyap_cppo_spec(theta: Sequence[float], seed: int, arm: str = "Lyap_CPPO_PID") -> dict:
    return {
        "arm": arm,
        "seed": int(seed),
        "kind": "lyap_cppo_pid_14d",
        "mode_code": 1,
        "mask_class_id": 1,
        "use_vq": True,
        "use_oarc_la": True,
        "r_min": -1,
        "r_stress": -1,
        "fixed_risk_s": 0.0,
        "eta_pred": 0.0,
        "theta": [float(x) for x in theta],
    }


def verify_cross_language_grant_parity_v91_ext(
    v91_arms_and_py_policies: Sequence[Tuple[dict, object]],
    lyap_spec_and_py_policy: Tuple[dict, LyapCPPOPIDCausalPolicy],
    tmp_dir: Path,
    arch: V91ArchConfig = V91ArchConfig(),
    split_nm: str = "train",
    ep_id: int = 0,
    n_snapshots: int = 48,
) -> dict:
    """Verify `0/288` per-batch grant mismatches (`6` arms x `48` snapshots) between Python and `indep_nr_tsn_stack_sim_v9_1_ext`."""
    compile_v91_ext_cpp_stack()
    sc = SeedSplitConfig()
    v9c = arch.to_v9_compat()
    base_16 = make_v4_cell_config(episode_duration_ns=3_000 * MS)
    cfg_16_b20 = replace(base_16, channel=replace(base_16.channel, bler_init=0.20, min_mcs=5))
    cfg_16_tight = make_pure_sla_tighten_cfg(base_16)

    snaps_v9: List[dict] = []
    snaps_raw: List[dict] = []
    all_pairs = list(v91_arms_and_py_policies) + [lyap_spec_and_py_policy]
    py_expected: Dict[str, List[List[List[int]]]] = {sp["arm"]: [] for sp, _ in all_pairs}

    ref_th = [0.05 * math.sin(i + 1) for i in range(V9_NUM_PARAMS)]
    ref_th[254], ref_th[255] = 0.0, 1.45
    per_cfg_cap = max(4, n_snapshots // 3)

    for cfg in (base_16, cfg_16_b20, cfg_16_tight):
        ref_pol = PredVQv91CausalPolicy(ref_th, "ref_v91_ext_snap", arch=arch)
        orig_sel = ref_pol.select_grants
        snap_here = 0

        def _probe_sel(b, c_ns, led, ch, c_obj, _orig=orig_sel):
            nonlocal snap_here
            if snap_here < per_cfg_cap and b >= 6 and (b % 9 == 0):
                cal_tmp = OARCv5DualAdaptiveCalibrator(OARC_V61_ADAPT_BASE_CFG, r_stress=5)
                cal_tmp.reset(c_obj)
                q_rc, v_t, r_h, b_hat, l_stress = cal_tmp.observe_and_update(led, c_obj)
                exc_b = cal_tmp.last_excess_bler
                base_s = 1.35 if c_obj.channel.bler_init >= 0.15 else 0.00
                ue_risk_vec = [
                    min(1.50, base_s + (0.75 if (led.ues[u].spec.is_protected_sla and led.ues[u].spec.sla_target_timely >= 0.985) else 0.0))
                    for u in range(c_obj.num_ues)
                ]
                cut_next = c_ns + PERIOD_NS
                nx = 0
                for u in range(c_obj.num_ues):
                    st_u = led.ues[u]
                    if st_u.spec.is_periodic and st_u.phase_anchor_ns is not None and cut_next >= st_u.phase_anchor_ns + 400_000:
                        kc = (cut_next - 400_000 - st_u.phase_anchor_ns) // st_u.spec.period_ns
                        rk = st_u.phase_anchor_ns + kc * st_u.spec.period_ns
                        if 0 <= rk < c_obj.episode_duration_ns and c_ns < rk + 400_000 <= cut_next:
                            nx += 1
                elig_ids = led.eligible_ues(b, set())
                if len(elig_ids) >= 2:
                    max_q_v9 = max(
                        (q_rc[j] * backlog_tightness_weight(led.ues[j].spec.sla_target_timely, v9c)
                         for j in range(c_obj.num_ues) if led.ues[j].spec.is_protected_sla),
                        default=0.0,
                    )
                    max_q_raw = max(
                        (q_rc[j] for j in range(c_obj.num_ues) if led.ues[j].spec.is_protected_sla),
                        default=0.0,
                    )
                    stride = c_obj.channel.prbs_per_slot + 1
                    wf: List[int] = []
                    for m in range(21):
                        wt = ch.width_table(m)
                        wf.extend(int(wt[p]) for p in range(stride))
                    cls_map = {"motion_plc": 0, "vision_sensor": 1, "async_event": 2}
                    elig_objs: List[dict] = []
                    for u in elig_ids:
                        st = led.ues[u]
                        eb, _ = st.estimate()
                        elig_objs.append({
                            "ue_id": int(u),
                            "cls_code": cls_map[st.spec.name],
                            "is_per": bool(st.spec.is_periodic),
                            "is_prot": bool(st.spec.is_protected_sla),
                            "nom_dl_ns": int(st.nominal_deadline_ns),
                            "nom_ip_b": int(st.nominal_msg_ip_bytes),
                            "sla_target": float(st.spec.sla_target_timely),
                            "est_b": int(eb),
                            "rem_ns": int(st.estimated_remaining_ns(c_ns)),
                            "m_now": int(ch.public_mcs(u, b)),
                            "m_bar": int(ch.public_mean_mcs(u)),
                            "acked_since_empty": int(st.acked_bytes_since_empty),
                            "retry_debt_bytes": int(st.retry_debt_bytes),
                            "pub_comp": int(st.public_completed_periods),
                            "pub_miss": int(st.public_missed_periods),
                            "allowed_bud": int(cal_tmp._allowed_budget[u]),
                            "r_hard": int(r_h[u]),
                            "drift_act": 0,
                            "q_rc": float(q_rc[u]),
                            "q_lyap": float(q_rc[u]),
                            "vq_starvation": float(st.vq_starvation),
                            "ema_rate": 40.0,
                            "risk_s": float(ue_risk_vec[u]),
                        })
                    base_snap = {
                        "batch": int(b),
                        "num_ues": int(c_obj.num_ues),
                        "prbs_per_slot": int(c_obj.channel.prbs_per_slot),
                        "max_grants_slot": int(c_obj.channel.max_grants_per_slot),
                        "max_grants_batch": int(c_obj.channel.max_grants_per_batch),
                        "min_mcs": int(c_obj.channel.min_mcs),
                        "max_mcs": int(c_obj.channel.max_mcs),
                        "temporal_rho": float(c_obj.channel.temporal_rho),
                        "next_tscai": int(nx),
                        "v_t": float(v_t),
                        "b_hat": float(b_hat),
                        "last_excess_bler": float(exc_b),
                        "risk_s": float(base_s),
                        "max_prot_debt": float(max_q_v9),
                        "link_stress": 1 if l_stress else 0,
                        "wtab_flat": wf,
                        "elig": elig_objs,
                    }
                    snaps_v9.append(base_snap)
                    raw_snap = dict(base_snap)
                    raw_snap["max_prot_debt"] = float(max_q_raw)
                    snaps_raw.append(raw_snap)

                    for sp, py_pol in all_pairs:
                        py_pol.reset(c_obj)
                        if hasattr(py_pol, "calibrator"):
                            def _mock_obs(_l, _c, _q=list(q_rc), _vt=v_t, _rh=list(r_h), _bh=b_hat, _ls=l_stress):
                                return list(_q), float(_vt), list(_rh), float(_bh), bool(_ls)
                            py_pol.calibrator.observe_and_update = _mock_obs
                            py_pol.calibrator.last_excess_bler = float(exc_b)
                            py_pol.calibrator._allowed_budget = list(cal_tmp._allowed_budget)
                        if hasattr(py_pol, "frontend"):
                            py_pol.frontend.enable_pure_dyn_la = False
                            py_pol.frontend.drift_state = [0] * c_obj.num_ues
                        if hasattr(py_pol, "risk_tracker"):
                            def _mock_rk(_l, _ch, _fe, _q, _ab, _c, fixed_risk_s=None, _rv=list(ue_risk_vec)):
                                return [float(fixed_risk_s)] * len(_rv) if fixed_risk_s is not None else list(_rv)
                            py_pol.risk_tracker.observe_and_compute_per_ue_risk = _mock_rk
                        if hasattr(py_pol, "cusum_tracker"):
                            py_pol.cusum_tracker.override_risk_s = float(base_s)
                        g_py = py_pol.select_grants(b, c_ns, led, ch, c_obj)
                        py_expected[sp["arm"]].append([[int(u_g), int(p_g)] for u_g, p_g in g_py])
                    snap_here += 1
            return _orig(b, c_ns, led, ch, c_obj)

        ref_pol.select_grants = _probe_sel  # type: ignore[method-assign]
        run_episode(split_nm, ep_id, cfg, ref_pol, sc, allow_cert=False)

    tmp_dir.mkdir(parents=True, exist_ok=True)
    in_v9 = tmp_dir / "v91_ext_parity_v9_in.json"
    out_v9 = tmp_dir / "v91_ext_parity_v9_out.json"
    in_v9.write_text(json.dumps({"policies": [sp for sp, _ in v91_arms_and_py_policies], "snapshots": snaps_v9}), encoding="utf-8")
    r_v9 = subprocess.run([str(CPP_V91_EXT_EXE.resolve()), "--verify-parity", str(in_v9.resolve()), str(out_v9.resolve())], capture_output=True, text=True, timeout=120)
    if r_v9.returncode != 0:
        raise RuntimeError(f"C++17 v9.1_ext --verify-parity (v9 arms) failed: {r_v9.stderr}")

    in_ly = tmp_dir / "v91_ext_parity_lyap_in.json"
    out_ly = tmp_dir / "v91_ext_parity_lyap_out.json"
    in_ly.write_text(json.dumps({"policies": [lyap_spec_and_py_policy[0]], "snapshots": snaps_raw}), encoding="utf-8")
    r_ly = subprocess.run([str(CPP_V91_EXT_EXE.resolve()), "--verify-parity", str(in_ly.resolve()), str(out_ly.resolve())], capture_output=True, text=True, timeout=120)
    if r_ly.returncode != 0:
        raise RuntimeError(f"C++17 v9.1_ext --verify-parity (lyap arm) failed: {r_ly.stderr}")

    cpp_out = dict(json.loads(out_v9.read_text(encoding="utf-8"))["decisions"])
    cpp_out.update(json.loads(out_ly.read_text(encoding="utf-8"))["decisions"])

    per_arm: Dict[str, dict] = {}
    tot_mis = 0
    tot_checks = 0
    for sp, _ in all_pairs:
        arm = sp["arm"]
        exp_l = py_expected[arm]
        got_l = cpp_out[arm]
        mis = sum(1 for a, b in zip(exp_l, got_l) if a != b)
        tot_mis += mis
        tot_checks += len(exp_l)
        per_arm[arm] = {
            "n_snapshots": len(exp_l),
            "mismatches": mis,
            "exact_match_rate": (len(exp_l) - mis) / float(max(1, len(exp_l))),
        }
    if tot_mis != 0:
        raise AssertionError(f"Cross-language grant parity mismatch in v9.1_ext: {per_arm}")
    return {
        "n_snapshots": len(snaps_v9),
        "n_arms_tested": len(per_arm),
        "total_snapshot_checks": tot_checks,
        "total_mismatches": tot_mis,
        "per_arm": per_arm,
    }
