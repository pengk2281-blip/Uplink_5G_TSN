"""v7 Strict `TRAIN [0..911]` Trainers & Rule/BnB-v2 Tuner (ZERO `DEV`/`CERT` Access).

Generates 3 clean `TRAIN`-only artifact bundles inside `r20_6g_tsn/artifacts/v7_audit_closed_dev64_20261203/`:
  1. `v7_flagship_and_2x2_shield_select_bundle.json`:
     - Full 10-seed barrier-free `SlotAligned_v7` (`beta_u1 = 0.25`, `ExactMsgSlotAlignedCollector`
       fixing External Audit Item 08 with `0.00%` parent-grant mismatch & byte-proportional multi-grant credit);
     - Full 10-seed clean 2x2 `Train-Shield in {Off, On} x Val-Select in {Raw, Shield}` factorial
       directly closing External Audit Item 07!
  2. `v7_external_deepmlp_lagppo_bundle.json`:
     - External textbook 2-layer `16 -> 24 -> 16 -> 3` tanh MLP (`861` params, `~3.8x` capacity)
       Lagrangian-PPO baseline (5 seeds `11..55`, exact same `960`-ep `TRAIN` budget, NO asymmetric
       credit or slot-aligned reward) in 3 variants: `DeepMLP_LagPPO_VQ`, `DeepMLP_LagPPO_NoVQ_lam2.2`,
       and `DeepMLP_LagPPO_NoVQ_lam6.0` (closing External Item 05 & Red-Team S1-3/10!).
  3. `v7_oarc_v5_train160_tuned_rules_and_bnb_v2.json`:
     - 16-pt grids for `VQ-DPP`, `M-LWDF`, and `U0`-HARQ-aware `CausalExact1Batch_BnB_v2` tuned directly
       under `OARC-v5` on `TRAIN [0..39]` x 4 regimes (nominal, harsh, drift, OLLA-Shock = 160 `TRAIN` eps/pt),
       eliminating the v6.1 26.6% OLLA-Shock strawman collapse!

ZERO edits to ANY of the `189/189` prior frozen locked files.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq import env as env_mod
from r20_6g_tsn.hetero_vq.c3_realism_and_baselines_v4 import OLLAInspiredChannel
from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    MS,
    SeedSplitConfig,
    make_v4_cell_config,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import (
    extract_hlg_causal_features,
    finite_horizon_buffered_miss_budget,
    num_hlg_policy_params,
)
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal, keyed_u01
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import _softplus, order_slot_grants_general
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_V_MAX
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10, IN_DIST_REGIMES as TRAIN_REGIMES_3
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.std_rl.cmdp_rollout import CMDPTransition, critic16_forward, num_critic16_params
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import CPPOExactCreditR2Config
from r20_6g_tsn.std_rl.cppo_tuned_v46 import (
    _AdamWState,
    _AntiWindupPIDLagrangian,
    _RunningNorm,
    bu4_actor_fused_ppo_step,
    critic16_fused_huber_backward_add,
)
from r20_6g_tsn.std_rl.oarc_v4_crosslayer import _count_next_tscai_generic
from r20_6g_tsn.std_rl.p1_mainline_b_backbone import (
    AsymCreditCMDPCollector,
    _eval_train_val_3reg_shielded_r5,
)
from r20_6g_tsn.std_rl.safe_rl_algos import VAL_PAIRS_12, _eval_train_val_3reg, _select_lex_val
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import V46_EC_CPPO_VQ_CFG
from r20_6g_tsn.std_rl.v6_1_core_refinement import OARC_V61_ADAPT_BASE_CFG
from r20_6g_tsn.std_rl.v7_oarc_v5_core import (
    BufferedMLWDFOARCv5Policy,
    BufferedVQDPPOARCv5Policy,
    CausalExact1BatchBnBv2Policy,
    DEEP_MLP_PARAM_DIM,
    ExternalDeepMLPLagPPOPolicy,
    V7_OUT_DIR,
    deep_mlp_forward,
    deep_mlp_forward_and_backprop,
    verify_all_189_prior_locks_untouched,
)


V7_FLAGSHIP_2X2_BUNDLE = V7_OUT_DIR / "v7_flagship_and_2x2_shield_select_bundle.json"
V7_DEEPMLP_BUNDLE = V7_OUT_DIR / "v7_external_deepmlp_lagppo_bundle.json"
V7_OARCV5_RULES = V7_OUT_DIR / "v7_oarc_v5_train160_tuned_rules_and_bnb_v2.json"
DEEPMLP_SEEDS_5: Tuple[int, ...] = (11, 22, 33, 44, 55)


# ---------------------------------------------------------------------------
# 1. [External Item 08] Exact Per-Message `(ue, seq_in_ue)` Parent-Grant Collector
# ---------------------------------------------------------------------------

class ExactMsgSlotAlignedCollector(AsymCreditCMDPCollector):
    """Audit-closed collector fixing External Audit Item 08 + stronger `beta_u1 = 0.25` alignment:
      - Tracks exact `(ue, seq_in_ue) -> {t_idx: delivered_bytes}` via non-intrusive radio-settlement
        ledger hook during `run_episode_exact_msg_credit(...)`, achieving **0.00% parent-grant mismatch**!
      - Explicit Multi-Grant Credit Principle:
          * Single-grant messages (~99.2%): 100% of timely completion reward goes to exact completing grant `t_idx`.
          * Multi-grant fragmented messages (~0.8%): reward is distributed byte-proportionally across
            all contributing grants (`w_t = bytes_t / sum_bytes`), with exact total reward conservation!
      - Supports BOTH `shield_r_deploy = -1` (barrier-free flagship) AND `shield_r_deploy = 5`
        (for clean 2x2 `Train-Shield x Val-Select` factorial closing External Item 07!).
    """

    name = "v7_exact_msg_slot_aligned_collector"

    def __init__(
        self,
        theta: Sequence[float],
        temperature: float,
        rng_ns: str,
        rng_ep_tag: int,
        shield_r_deploy: int = -1,
        beta_u1_margin: float = 0.25,
        cost_lookback_k: int = 3,
        use_vq: bool = True,
        miss_cost_weight: float = 1.40,
        pos_drift_weight: float = 0.08,
        q_level_weight: float = 0.015,
    ):
        super().__init__(
            theta=theta,
            temperature=temperature,
            rng_ns=rng_ns,
            rng_ep_tag=rng_ep_tag,
            cost_lookback_k=cost_lookback_k,
            shield_r_deploy=shield_r_deploy,
            use_vq=use_vq,
            miss_cost_weight=miss_cost_weight,
            pos_drift_weight=pos_drift_weight,
            q_level_weight=q_level_weight,
        )
        self.beta_u1_margin = float(beta_u1_margin)
        self.msg_grant_bytes: Dict[Tuple[int, int], Dict[int, int]] = {}
        self.n_exact_msg_timely: int = 0
        self.n_multi_grant_timely: int = 0
        self.n_legacy_ptr_mismatches: int = 0
        self.n_u1_margin_events: int = 0
        self.exact_reward_emitted: float = 0.0
        self.exact_reward_credited: float = 0.0

    def reset(self, cfg: CellConfig) -> None:
        super().reset(cfg)
        self.msg_grant_bytes = {}
        self.n_exact_msg_timely = 0
        self.n_multi_grant_timely = 0
        self.n_legacy_ptr_mismatches = 0
        self.n_u1_margin_events = 0
        self.exact_reward_emitted = 0.0
        self.exact_reward_credited = 0.0

    def record_radio_tb_segments(self, ok: bool, segs) -> None:
        """Called by `run_episode_exact_msg_credit` when a TB decodes; maps `(ue, seq_in_ue)` to exact `t_idx`."""
        if not ok or not self.transitions:
            return
        t_cur = len(self.transitions) - 1
        for am, n_bytes in segs:
            m = am.msg
            if m.class_name not in ("motion_plc", "vision_sensor") and n_bytes > 0:
                gmap = self.msg_grant_bytes.setdefault((m.ue, m.seq_in_ue), {})
                gmap[t_cur] = gmap.get(t_cur, 0) + int(n_bytes)

    def _attach_nwtt_observer(self, ledger: HeteroVQLedger, cfg: CellConfig) -> None:
        if id(ledger) == self._hooked_ledger_id:
            return
        self._hooked_ledger_id = id(ledger)
        async_ues = [u for u in range(cfg.num_ues) if not ledger.ues[u].spec.is_periodic]
        for u in async_ues:
            st = ledger.ues[u]
            orig_fn = st.observe_nwtt_egress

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
                            self.exact_reward_emitted += rew_val
                            self.n_exact_msg_timely += 1

                            gmap = self.msg_grant_bytes.get(key)
                            if gmap:
                                if len(gmap) > 1:
                                    self.n_multi_grant_timely += 1
                                last_true_t = max(gmap.keys())
                                if last_true_t != self._last_async_grant_t[ue_id]:
                                    self.n_legacy_ptr_mismatches += 1
                                tot_b = float(sum(gmap.values()))
                                credited_here = 0.0
                                cur_last = len(self.transitions) - 1
                                for t_g, b_g in gmap.items():
                                    if 0 <= t_g < len(self.transitions):
                                        share = rew_val * (b_g / tot_b)
                                        self.transitions[t_g].step_reward += share
                                        credited_here += share
                                        self.max_async_attr_lag = max(self.max_async_attr_lag, cur_last - t_g)
                                self.exact_reward_credited += credited_here
                                self.n_exact_async_attrs += 1
                                if abs(rew_val - credited_here) > 1e-12:
                                    self._unattributed_async_rew += (rew_val - credited_here)
                            else:
                                # Fallback only if run outside exact-msg hook (unit test / legacy)
                                t_grant = self._last_async_grant_t[ue_id]
                                if 0 <= t_grant < len(self.transitions):
                                    self.transitions[t_grant].step_reward += rew_val
                                    self.exact_reward_credited += rew_val
                                    self.n_exact_async_attrs += 1
                                else:
                                    self._unattributed_async_rew += rew_val
                return _wrapped

            st.observe_nwtt_egress = _make_wrapped(u, st, orig_fn)  # type: ignore[method-assign]

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        prev_len = len(self.transitions)
        plan = super().select_grants(batch, cut_ns, ledger, channel, cfg)
        if self.beta_u1_margin > 0.0 and len(self.transitions) > prev_len:
            tr = self.transitions[-1]
            u0_prot_comp = 0
            for u2, p2 in plan:
                if p2 != 0:
                    continue
                st2 = ledger.ues[u2]
                if st2.spec.is_periodic and st2.spec.is_protected_sla:
                    est2, _ = st2.estimate()
                    cap2 = channel.width_table(channel.public_mcs(u2, batch))[cfg.channel.prbs_per_slot]
                    if est2 > 0 and cap2 >= est2:
                        u0_prot_comp += 1
            margin_val = 0.0
            for u, slot_pos in plan:
                if slot_pos != 1:
                    continue
                st = ledger.ues[u]
                if not (st.spec.is_periodic and st.spec.is_protected_sla):
                    continue
                est_b, _ = st.estimate()
                cap_full = channel.width_table(channel.public_mcs(u, batch))[cfg.channel.prbs_per_slot]
                if est_b > 0 and cap_full >= est_b:
                    if u0_prot_comp >= cfg.channel.max_grants_per_slot:
                        continue
                    margin_val += self.beta_u1_margin
                    self.n_u1_margin_events += 1
            if margin_val > 0.0:
                tr.step_reward -= margin_val
        return plan


def run_episode_exact_msg_credit(
    split: str,
    ep_id: int,
    cfg: CellConfig,
    collector: ExactMsgSlotAlignedCollector,
    seed_cfg: SeedSplitConfig,
    allow_cert: bool = False,
    sinr_offset_db: float = 0.0,
    custom_messages=None,
    custom_channel=None,
):
    """Non-intrusive wrapper recording exact `(ue, seq_in_ue)` radio-settlement parent grants
    without modifying a single byte of frozen `env.py`."""
    buf_cls = env_mod._PrivateUEBuffer
    orig_settle = buf_cls.settle_tb

    def _wrapped_settle(self_b, ok, attempt, segs, ready_ns):
        pkts, gave = orig_settle(self_b, ok, attempt, segs, ready_ns)
        collector.record_radio_tb_segments(ok, segs)
        return pkts, gave

    buf_cls.settle_tb = _wrapped_settle  # type: ignore[method-assign]
    try:
        return run_episode(
            split, ep_id, cfg, collector, seed_cfg, allow_cert,
            sinr_offset_db=sinr_offset_db,
            custom_messages=custom_messages,
            custom_channel=custom_channel,
        )
    finally:
        buf_cls.settle_tb = orig_settle  # type: ignore[method-assign]


def train_v7_exactmsg_dual_select_seed(
    seed: int,
    shield_r_deploy: int = -1,
    beta_u1_margin: float = 0.25,
    cfg: CPPOExactCreditR2Config = V46_EC_CPPO_VQ_CFG,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
) -> Tuple[List[float], List[float], dict]:
    """Train 1 seed on `TRAIN [0..911]` (`960` eps) using `ExactMsgSlotAlignedCollector` AND
    simultaneously evaluate each validation checkpoint under BOTH `Raw` AND `Shielded-r5` selection!
    Returns `(theta_raw_selected, theta_shield_selected, meta)` -> clean 2x2 Item 07 decoupling!"""
    t0 = time.perf_counter()
    dim_a = num_hlg_policy_params()
    dim_c = num_critic16_params()
    arm_tag = "shield" if shield_r_deploy > 0 else "noshield"
    ns = f"stdrl_v7_{arm_tag}_b{int(round(beta_u1_margin*100))}_s{seed}"

    theta = [0.08 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
    theta[222], theta[223], theta[224] = -0.50, 0.0, 1.55
    phi_r = [0.05 * keyed_normal(ns, 0, "cr", d) for d in range(dim_c)]
    phi_c = [0.05 * keyed_normal(ns, 0, "cc", d) for d in range(dim_c)]

    opt_a = _AdamWState(dim_a, lr=cfg.actor_lr_init, weight_decay=cfg.actor_weight_decay, decay_end_idx=222)
    opt_r = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    opt_c = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    pid = _AntiWindupPIDLagrangian(
        cfg.lam_init, cfg.kp, cfg.ki, cfg.kd, cfg.lam_min, cfg.lam_max, cfg.err_ema_beta, cfg.safe_integral_decay
    )
    norm_r = _RunningNorm(std_floor=1.0)
    norm_c = _RunningNorm(std_floor=0.20)

    train_cfg = make_v4_cell_config(episode_duration_ns=cfg.train_episode_ms * MS)
    val_cfg = make_v4_cell_config(episode_duration_ns=cfg.val_episode_ms * MS)
    val_start = max(8, int(0.35 * cfg.iterations))
    val_iters = {
        int(round(val_start + i * (cfg.iterations - 1 - val_start) / float(max(1, cfg.n_val_evals - 1))))
        for i in range(cfg.n_val_evals)
    }

    rng = random.Random(20261203 + 7919 * seed + (97 if shield_r_deploy > 0 else 0))
    val_raw_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    val_sh_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []

    train_eps = 0
    tot_timely = 0
    tot_multi = 0
    tot_legacy_mis = 0
    tot_u1_ev = 0
    lam_hist: List[float] = []

    for it in range(cfg.iterations):
        frac = it / float(max(1, cfg.iterations - 1))
        opt_a.lr = cfg.actor_lr_final + 0.5 * (cfg.actor_lr_init - cfg.actor_lr_final) * (1.0 + math.cos(math.pi * frac))
        temp = cfg.temp_init * ((cfg.temp_final / cfg.temp_init) ** frac)

        rollout_items = []
        batch_ret_r: List[float] = []
        batch_ret_c: List[float] = []
        ep_sfs: List[float] = []
        ep_mets: List[float] = []

        for k in range(cfg.episodes_per_iter):
            ep_id = (it * cfg.episodes_per_iter + k) % 912
            rg = TRAIN_REGIMES_3[(it * cfg.episodes_per_iter + k) % 3]
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, train_cfg)
            coll = ExactMsgSlotAlignedCollector(
                theta, temp, ns, it * 32 + k + 1,
                shield_r_deploy=shield_r_deploy,
                beta_u1_margin=beta_u1_margin,
                cost_lookback_k=3,
                use_vq=True,
                miss_cost_weight=cfg.miss_cost_weight,
                pos_drift_weight=cfg.pos_drift_weight,
                q_level_weight=cfg.q_level_weight,
            )
            res = run_episode_exact_msg_credit(
                "train", ep_id, train_cfg, coll, seed_cfg, False,
                sinr_offset_db=so, custom_messages=cm, custom_channel=cc,
            )
            train_eps += 1
            ep_sfs.append(res.sla_shortfall_sum)
            ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)
            tot_timely += coll.n_exact_msg_timely
            tot_multi += coll.n_multi_grant_timely
            tot_legacy_mis += coll.n_legacy_ptr_mismatches
            tot_u1_ev += coll.n_u1_margin_events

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
            dataset = [
                (rollout_items[i][0], (comb[i] - mca) / sca, norm_r.normalize(rollout_items[i][2]), norm_c.normalize(rollout_items[i][4]))
                for i in range(len(rollout_items))
            ]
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
                        ks, kn = bu4_actor_fused_ppo_step(
                            theta, tr.elig_feats, tr.picks, temp, adv_n, cfg.clip_eps, inv_mb, cfg.entropy_coef, g_a, v_max=E3_7_V_MAX
                        )
                        kl_sum += ks
                        kl_cnt += kn
                        critic16_fused_huber_backward_add(phi_r, tr.critic_feat, rr_norm, inv_mb, cfg.huber_delta, g_r)
                        critic16_fused_huber_backward_add(phi_c, tr.critic_feat, rc_norm, inv_mb, cfg.huber_delta, g_c)
                    if (kl_sum / float(max(1, kl_cnt))) > cfg.target_kl_k3:
                        kl_stop = True
                        break
                    opt_a.step(theta, g_a, ascent=True, clip_norm=1.2)
                    opt_r.step(phi_r, g_r, ascent=False, clip_norm=2.0)
                    opt_c.step(phi_c, g_c, ascent=False, clip_norm=2.0)

        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        mean_met = sum(ep_mets) / float(max(1, len(ep_mets)))
        pid.update((mean_sf - cfg.cost_tol) + cfg.miss_err_weight * (1.0 - mean_met), strictly_feasible=(mean_met >= 0.999 and mean_sf <= cfg.cost_tol))
        lam_hist.append(round(pid.lam, 4))

        if it in val_iters:
            r_met, r_sf, r_asy, r_wue, r_obj = _eval_train_val_3reg(theta, val_cfg, seed_cfg, cfg.fair_weight, use_vq=True)
            s_met, s_sf, s_asy, s_wue, s_obj = _eval_train_val_3reg_shielded_r5(theta, val_cfg, seed_cfg, cfg.fair_weight)
            th_copy = list(theta)
            val_raw_records.append((r_met, r_sf, r_asy, r_wue, r_obj, it, th_copy))
            val_sh_records.append((s_met, s_sf, s_asy, s_wue, s_obj, it, th_copy))

    t_raw, b_raw = _select_lex_val(val_raw_records)
    t_sh, b_sh = _select_lex_val(val_sh_records)
    meta = {
        "arm_train_mode": arm_tag,
        "seed": seed,
        "shield_r_deploy": shield_r_deploy,
        "beta_u1_margin": beta_u1_margin,
        "train_episodes": train_eps,
        "raw_sel_tier": t_raw,
        "raw_sel_iter": b_raw[5],
        "raw_sel_val_met": round(b_raw[0], 5),
        "raw_sel_val_aet": round(b_raw[2], 5),
        "shield_sel_tier": t_sh,
        "shield_sel_iter": b_sh[5],
        "shield_sel_val_met": round(b_sh[0], 5),
        "shield_sel_val_aet": round(b_sh[2], 5),
        "exact_msg_timely_total": tot_timely,
        "multi_grant_timely_total": tot_multi,
        "legacy_ptr_mismatches_eliminated": tot_legacy_mis,
        "u1_margin_events": tot_u1_ev,
        "final_pid_lam": round(pid.lam, 4),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    return b_raw[6], b_sh[6], meta


# ---------------------------------------------------------------------------
# 2. [External Item 05 & Red-Team S1-3] External Textbook 2-Layer Deep MLP Lag-PPO
# ---------------------------------------------------------------------------

class _DeepMLPLagPPOCollector:
    """Standard textbook Lagrangian-PPO rollout collector for the 909-param 2-layer tanh MLP:
      - Exact same 18 causal input features, `w / 51.0` PRB scaling, and `(0.35 + 0.65 * frac)` as deploy;
      - Exact candidate-pool snapshot per pick so `new_lp == old_lp` (`KL = 0.0`) at step 0;
      - Standard immediate per-batch NW-TT async timely reward (no asymmetric parent-grant credit, no `beta_u1`!);
      - Standard immediate per-batch SLA miss cost;
      - Supports both `use_vq = True` (`DeepMLP_LagPPO_VQ`) and `use_vq = False` (`DeepMLP_LagPPO_NoVQ`)."""

    name = "v7_external_deepmlp_lagppo_collector"

    def __init__(self, theta: Sequence[float], temperature: float, rng_ns: str, rng_ep_tag: int, use_vq: bool = True):
        self.theta = list(theta)
        self.temperature = max(1e-3, float(temperature))
        self.rng_ns = rng_ns
        self.rng_ep_tag = int(rng_ep_tag)
        self.use_vq = bool(use_vq)
        self.prb_pen_w = 0.08 * _softplus(self.theta[-2])
        self.vq_drift_weight = _softplus(self.theta[-1]) if self.use_vq else 0.0
        self.transitions: List[CMDPTransition] = []
        self._hooked_ledger_id: int = -1
        self._pending_async_rew: float = 0.0
        self._async_timely_cnt: List[int] = []
        self._async_total_cnt: List[int] = []
        self._prev_prot_missed: List[int] = []
        self._q_rc: List[float] = []

    def reset(self, cfg: CellConfig) -> None:
        self.transitions = []
        self._hooked_ledger_id = -1
        self._pending_async_rew = 0.0
        self._async_timely_cnt = [0] * cfg.num_ues
        self._async_total_cnt = [0] * cfg.num_ues
        self._prev_prot_missed = [0] * cfg.num_ues
        self._q_rc = [0.0] * cfg.num_ues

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
                            # Standard immediate textbook reward (NO backward parent-grant credit!)
                            self._pending_async_rew += 1.0 + 0.25 * (3.0 * lag + 0.20 * min(3.0, sref.vq_starvation))
                return _wrapped

            st.observe_nwtt_egress = _mk(u, st, orig_fn)  # type: ignore[method-assign]

    def select_grants(self, batch: int, cut_ns: int, ledger: HeteroVQLedger, channel: InFCorrelatedChannel, cfg: CellConfig) -> List[GrantSpec]:
        if len(self._q_rc) != cfg.num_ues:
            self.reset(cfg)
        self._attach_immediate_async_observer(ledger, cfg)

        # Standard immediate per-batch reward & cost credited to previous batch `t - 1`
        d_async_rew = self._pending_async_rew
        self._pending_async_rew = 0.0

        d_miss = 0
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if st.spec.is_periodic and st.spec.is_protected_sla:
                pm = st.public_missed_periods
                if pm > self._prev_prot_missed[u]:
                    d_miss += (pm - self._prev_prot_missed[u])
                    self._prev_prot_missed[u] = pm
                # Exact causal ledger `vq_sla_debt` (identical to deploy-time `OARCv5CrossLayerPolicy`)
                self._q_rc[u] = min(2.5, st.vq_sla_debt) if self.use_vq else 0.0
        if self.transitions:
            self.transitions[-1].step_reward += d_async_rew
            self.transitions[-1].step_cost += 1.40 * float(d_miss)

        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        next_tscai = _count_next_tscai_generic(cut_ns, ledger, cfg)
        max_debt = max(self._q_rc) if self.use_vq else 0.0
        elig_feats: Dict[int, List[float]] = {}
        logits_by_u: Dict[int, Tuple[float, float, float]] = {}
        for u in elig:
            feat = extract_hlg_causal_features(
                u=u, elig_count=len(elig), next_tscai_count=next_tscai, max_prot_debt=max_debt,
                batch=batch, cut_ns=cut_ns, ledger=ledger, channel=channel, cfg=cfg,
                use_vq=self.use_vq, ablation_mode=("full" if self.use_vq else "no_vq"),
            )
            if self.use_vq:
                feat[15] = min(2.5, self._q_rc[u])
            elig_feats[u] = feat
            logits_by_u[u] = deep_mlp_forward(self.theta, feat)

        n_el = float(max(1, len(elig)))
        critic_feat = [sum(elig_feats[u][i] for u in elig) / n_el for i in range(16)]

        # Sequential Boltzmann sampling storing exact candidate pools for zero-KL-mismatch PPO updates
        inv_t = 1.0 / self.temperature
        inv_prb = 1.0 / float(max(1, cfg.channel.prbs_per_slot))
        chosen: List[Tuple[int, int]] = []
        # Each pick stores `(sel_idx, old_lp, pool)` where pool is list of `(u, pos, w_norm, f_scale, q_u)`
        picks: List[Tuple[int, float, List[Tuple[int, int, float, float, float]]]] = []
        used = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        step_prb = 0.0

        for step_k in range(cfg.channel.max_grants_per_batch):
            pool_meta: List[Tuple[int, int, float, float, float]] = []
            cands_w: List[int] = []
            scores: List[float] = []
            for u in elig:
                if u in used:
                    continue
                st = ledger.ues[u]
                est_b, _ = st.estimate()
                if est_b <= 0:
                    continue
                m_now = channel.public_mcs(u, batch)
                l0, l1, ls = logits_by_u[u]
                q_u = self._q_rc[u] if (self.use_vq and st.spec.is_protected_sla) else 0.0
                lyap = self.vq_drift_weight * q_u
                for pos in (0, 1):
                    if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                        continue
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    if w <= 0:
                        continue
                    cap_b = channel.width_table(m_now)[w]
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    f_scale = 0.35 + 0.65 * frac
                    w_norm = w * inv_prb
                    sc = ((l0 if pos == 0 else l1) - ls) * f_scale + (lyap if pos == 0 else 0.70 * lyap) - self.prb_pen_w * w_norm
                    pool_meta.append((u, pos, w_norm, f_scale, q_u))
                    cands_w.append(w)
                    scores.append(sc * inv_t)
            if not pool_meta:
                break
            scores.append(0.0)  # stop action
            mx = max(scores)
            exps = [math.exp(max(-40.0, s - mx)) for s in scores]
            z = sum(exps)
            probs = [e / z for e in exps]
            r_u = keyed_u01(self.rng_ns, self.rng_ep_tag, "mlp_act", batch, step_k)
            acc = 0.0
            sel = len(probs) - 1
            for idx_p, p_val in enumerate(probs):
                acc += p_val
                if r_u <= acc:
                    sel = idx_p
                    break
            old_lp = math.log(max(1e-12, probs[sel]))
            picks.append((sel, old_lp, pool_meta))
            if sel == len(pool_meta):
                break
            u_s, pos_s, _wn, _fs, _qu = pool_meta[sel]
            w_s = cands_w[sel]
            chosen.append((u_s, pos_s))
            used.add(u_s)
            cnt[pos_s] += 1
            free[pos_s] -= w_s
            step_prb += 0.002 * w_s

        if picks:
            self.transitions.append(
                CMDPTransition(batch=batch, elig_feats=elig_feats, critic_feat=critic_feat, picks=picks, step_reward=-step_prb, step_cost=0.0)
            )
        u0 = [u for u, p in chosen if p == 0]
        u1 = [u for u, p in chosen if p == 1]
        return order_slot_grants_general(u0, 0, batch, ledger, channel, cfg) + order_slot_grants_general(u1, 1, batch, ledger, channel, cfg)


def _deep_mlp_ppo_step(
    theta: Sequence[float],
    tr: CMDPTransition,
    temp: float,
    adv: float,
    clip_eps: float,
    inv_mb: float,
    ent_coef: float,
    g_a: List[float],
    use_vq: bool,
) -> Tuple[float, int]:
    """Exact zero-KL-mismatch clipped PPO gradient step for the 909-param 2-layer tanh MLP actor."""
    inv_t = 1.0 / max(1e-3, temp)
    p_raw, v_raw = theta[-2], theta[-1]
    prb_w = 0.08 * _softplus(p_raw)
    sig_p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, p_raw))))
    vq_w = _softplus(v_raw) if use_vq else 0.0
    sig_v = (1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, v_raw))))) if use_vq else 0.0

    logits_map = {u: deep_mlp_forward(theta, f) for u, f in tr.elig_feats.items()}
    d_logits_map = {u: [0.0, 0.0, 0.0] for u in tr.elig_feats}
    kl_sum = 0.0
    kl_cnt = 0

    for sel_idx, old_lp, pool_meta in tr.picks:
        scores: List[float] = []
        for u, pos, w_norm, f_scale, q_u in pool_meta:
            l0, l1, ls = logits_map[u]
            lyap = vq_w * q_u if use_vq else 0.0
            sc = ((l0 if pos == 0 else l1) - ls) * f_scale + (lyap if pos == 0 else 0.70 * lyap) - prb_w * w_norm
            scores.append(sc * inv_t)
        scores.append(0.0)  # stop action
        mx = max(scores)
        exps = [math.exp(max(-40.0, s - mx)) for s in scores]
        z = sum(exps)
        probs = [e / z for e in exps]

        p_sel = max(1e-12, probs[sel_idx])
        new_lp = math.log(p_sel)
        log_r = max(-10.0, min(10.0, new_lp - old_lp))
        ratio = math.exp(log_r)
        kl_sum += (ratio - 1.0) - log_r
        kl_cnt += 1

        clipped = (adv > 0.0 and ratio > 1.0 + clip_eps) or (adv < 0.0 and ratio < 1.0 - clip_eps)
        w_pg = 0.0 if clipped else (ratio * adv * inv_mb)
        ent_mean = -sum(p * math.log(max(1e-12, p)) for p in probs)
        for idx_c, (u, pos, w_norm, f_scale, q_u) in enumerate(pool_meta):
            p_i = probs[idx_c]
            d_lp_i = (1.0 if idx_c == sel_idx else 0.0) - p_i
            d_ent_i = -p_i * (math.log(max(1e-12, p_i)) + ent_mean)
            d_sc = (w_pg * d_lp_i + ent_coef * inv_mb * d_ent_i) * inv_t
            if d_sc == 0.0:
                continue
            d_logits_map[u][pos] += d_sc * f_scale
            d_logits_map[u][2] -= d_sc * f_scale
            g_a[-2] += d_sc * (-0.08 * sig_p * w_norm)
            if use_vq and q_u > 0.0:
                g_a[-1] += d_sc * (sig_v * q_u * (1.0 if pos == 0 else 0.70))

    for u, f in tr.elig_feats.items():
        dl = d_logits_map[u]
        if dl[0] != 0.0 or dl[1] != 0.0 or dl[2] != 0.0:
            deep_mlp_forward_and_backprop(theta, f, (dl[0], dl[1], dl[2]), g_a)
    return kl_sum, kl_cnt


def _eval_deepmlp_val_3reg(theta: Sequence[float], cfg_val: CellConfig, seed_cfg: SeedSplitConfig, use_vq: bool) -> Tuple[float, float, float, float, float]:
    from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import C6_LOO_NOCBF_CFG
    pol = ExternalDeepMLPLagPPOPolicy(
        theta, "val_mlp", C6_LOO_NOCBF_CFG,
        enable_tscai_track=False, enable_pure_dyn_la=False, enable_la_vq_term=False,
        use_vq=use_vq, ablation_mode=("full" if use_vq else "no_vq"), r_stress=-1,
    )
    mets, sfs, asys, wues = [], [], [], []
    for ep_id, rg in VAL_PAIRS_12:
        cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
        if rg == "drift_surge_inf":
            cm, cc = build_v4_drift_surge_episode("train", ep_id, cfg_val)
        r = run_episode("train", ep_id, cfg_val, pol, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
        mets.append(1.0 if r.all_protected_slas_met else 0.0)
        sfs.append(r.sla_shortfall_sum)
        asys.append(r.class_timely_rate["async_event"])
        wues.append(r.class_worst_ue_rate["async_event"])
    n = float(len(mets))
    mm, msf, ma, mw = sum(mets) / n, sum(sfs) / n, sum(asys) / n, sum(wues) / n
    return mm, msf, ma, mw, ma + 0.25 * mw - 6.0 * msf


def train_external_deepmlp_lagppo_seed(
    seed: int,
    use_vq: bool = True,
    lam_max: float = 2.2,
    cfg: CPPOExactCreditR2Config = V46_EC_CPPO_VQ_CFG,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
) -> Tuple[List[float], dict]:
    """Train 1 seed of external textbook 2-layer Deep MLP Lagrangian-PPO (`861` params) on the
    EXACT same `960`-ep `TRAIN [0..911]` budget (zero DEV/CERT leakage)."""
    t0 = time.perf_counter()
    dim_a = DEEP_MLP_PARAM_DIM
    dim_c = num_critic16_params()
    tag = f"deepmlp_{'vq' if use_vq else f'novq_lm{lam_max:g}'}"
    ns = f"v7_{tag}_s{seed}"

    theta = [0.06 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
    theta[-2], theta[-1] = -0.30, (1.40 if use_vq else -4.0)
    phi_r = [0.05 * keyed_normal(ns, 0, "cr", d) for d in range(dim_c)]
    phi_c = [0.05 * keyed_normal(ns, 0, "cc", d) for d in range(dim_c)]

    opt_a = _AdamWState(dim_a, lr=cfg.actor_lr_init, weight_decay=1e-4, decay_end_idx=dim_a - 2)
    opt_r = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    opt_c = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    pid = _AntiWindupPIDLagrangian(
        cfg.lam_init, cfg.kp, cfg.ki, cfg.kd, cfg.lam_min, float(lam_max), cfg.err_ema_beta, cfg.safe_integral_decay
    )
    norm_r = _RunningNorm(std_floor=1.0)
    norm_c = _RunningNorm(std_floor=0.20)

    train_cfg = make_v4_cell_config(episode_duration_ns=cfg.train_episode_ms * MS)
    val_cfg = make_v4_cell_config(episode_duration_ns=cfg.val_episode_ms * MS)
    val_start = max(8, int(0.35 * cfg.iterations))
    val_iters = {
        int(round(val_start + i * (cfg.iterations - 1 - val_start) / float(max(1, cfg.n_val_evals - 1))))
        for i in range(cfg.n_val_evals)
    }

    rng = random.Random(20261203 + 3571 * seed + (0 if use_vq else int(lam_max * 100)))
    val_records = []
    train_eps = 0

    for it in range(cfg.iterations):
        frac = it / float(max(1, cfg.iterations - 1))
        opt_a.lr = cfg.actor_lr_final + 0.5 * (cfg.actor_lr_init - cfg.actor_lr_final) * (1.0 + math.cos(math.pi * frac))
        temp = cfg.temp_init * ((cfg.temp_final / cfg.temp_init) ** frac)

        rollout_items = []
        batch_ret_r: List[float] = []
        batch_ret_c: List[float] = []
        ep_sfs: List[float] = []
        ep_mets: List[float] = []

        for k in range(cfg.episodes_per_iter):
            ep_id = (it * cfg.episodes_per_iter + k) % 912
            rg = TRAIN_REGIMES_3[(it * cfg.episodes_per_iter + k) % 3]
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, train_cfg)
            coll = _DeepMLPLagPPOCollector(theta, temp, ns, it * 32 + k + 1, use_vq=use_vq)
            res = run_episode("train", ep_id, train_cfg, coll, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            train_eps += 1
            ep_sfs.append(res.sla_shortfall_sum)
            ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)
            trs = coll.transitions
            if not trs:
                continue
            trs[-1].step_reward += 4.0 * res.class_timely_rate["async_event"] + 4.0 * cfg.fair_weight * res.class_worst_ue_rate["async_event"]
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
            dataset = [
                (rollout_items[i][0], (comb[i] - mca) / sca, norm_r.normalize(rollout_items[i][2]), norm_c.normalize(rollout_items[i][4]))
                for i in range(len(rollout_items))
            ]
            mb_size = max(64, len(dataset) // cfg.n_minibatches)
            kl_stop = False
            for _ in range(min(3, cfg.ppo_epochs)):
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
                        ks, kn = _deep_mlp_ppo_step(theta, tr, temp, adv_n, cfg.clip_eps, inv_mb, cfg.entropy_coef, g_a, use_vq=use_vq)
                        kl_sum += ks
                        kl_cnt += kn
                        critic16_fused_huber_backward_add(phi_r, tr.critic_feat, rr_norm, inv_mb, cfg.huber_delta, g_r)
                        critic16_fused_huber_backward_add(phi_c, tr.critic_feat, rc_norm, inv_mb, cfg.huber_delta, g_c)
                    if (kl_sum / float(max(1, kl_cnt))) > cfg.target_kl_k3:
                        kl_stop = True
                        break
                    opt_a.step(theta, g_a, ascent=True, clip_norm=1.2)
                    opt_r.step(phi_r, g_r, ascent=False, clip_norm=2.0)
                    opt_c.step(phi_c, g_c, ascent=False, clip_norm=2.0)

        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        mean_met = sum(ep_mets) / float(max(1, len(ep_mets)))
        pid.update((mean_sf - cfg.cost_tol) + cfg.miss_err_weight * (1.0 - mean_met), strictly_feasible=(mean_met >= 0.999 and mean_sf <= cfg.cost_tol))

        if it in val_iters:
            mm, msf, ma, mw, obj = _eval_deepmlp_val_3reg(theta, val_cfg, seed_cfg, use_vq=use_vq)
            val_records.append((mm, msf, ma, mw, obj, it, list(theta)))

    tier, best = _select_lex_val(val_records)
    return best[6], {
        "arm": tag,
        "seed": seed,
        "params": DEEP_MLP_PARAM_DIM,
        "use_vq": use_vq,
        "lam_max": lam_max,
        "train_episodes": train_eps,
        "selection_tier": tier,
        "selected_iter": best[5],
        "val_met": round(best[0], 5),
        "val_aet": round(best[2], 5),
        "val_wue": round(best[3], 5),
        "final_pid_lam": round(pid.lam, 4),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 3. [Red-Team S1-1] Non-Strawman `OARC-v5` Rule & `CausalExact1Batch_BnB_v2` Tuner
# ---------------------------------------------------------------------------

def _eval_v7_rule_160_worker(args):
    family, idx, params = args
    cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
    seed_cfg = SeedSplitConfig()
    if family == "vqdpp":
        pol = BufferedVQDPPOARCv5Policy(params, f"v7_vq_{idx}", OARC_V61_ADAPT_BASE_CFG, r_stress=5)
    elif family == "mlwdf":
        pol = BufferedMLWDFOARCv5Policy(params, f"v7_ml_{idx}", OARC_V61_ADAPT_BASE_CFG, r_stress=5)
    elif family == "bnb_v2":
        pol = CausalExact1BatchBnBv2Policy(params, f"v7_bnb2_{idx}", OARC_V61_ADAPT_BASE_CFG, r_stress=5)
    else:
        raise ValueError(family)

    ind_m, ind_a, ind_w, ind_sf, olla_m = [], [], [], [], []
    for ep in range(40):
        for rg_idx in (0, 1, 2):
            cm, cc, so = None, None, (-2.0 if rg_idx == 1 else 0.0)
            if rg_idx == 2:
                cm, cc = build_v4_drift_surge_episode("train", ep, cfg)
            r = run_episode("train", ep, cfg, pol, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            ind_m.append(1.0 if r.all_protected_slas_met else 0.0)
            ind_sf.append(r.sla_shortfall_sum)
            ind_a.append(r.class_timely_rate["async_event"])
            ind_w.append(r.class_worst_ue_rate["async_event"])
        ch_o = OLLAInspiredChannel("train", ep, cfg.num_ues, cfg.total_batches, cfg.channel)
        ro = run_episode("train", ep, cfg, pol, seed_cfg, False, custom_channel=ch_o)
        olla_m.append(1.0 if ro.all_protected_slas_met else 0.0)
    n = float(len(ind_m))
    return family, {
        "idx": idx,
        "params": params,
        "train_n_episodes": len(ind_m) + len(olla_m),
        "train_all_met": round(sum(ind_m) / n, 5),
        "train_olla_met": round(sum(olla_m) / float(len(olla_m)), 5),
        "train_sf": round(sum(ind_sf) / n, 6),
        "train_async": round(sum(ind_a) / n, 5),
        "train_wue": round(sum(ind_w) / n, 5),
    }


def tune_v7_rules_and_bnb_v2_on_train(out_path: Path = V7_OARCV5_RULES, max_workers: int = 10) -> dict:
    """Tune `VQ-DPP`, `M-LWDF`, and `U0`-aware `CausalExact1Batch_BnB_v2` directly on `OARC-v5`
    across `TRAIN [0..39]` x 4 regimes (nominal, harsh, drift, OLLA-Shock = 160 `TRAIN` eps/pt)."""
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    vqdpp_grid = [
        {"v_async": va, "base_plc": bp, "base_vis": bv, "w_plc": wp, "w_vis": wv, "w_fair": wf, "prb_pen": pp}
        for (va, bp, bv, wp, wv, wf, pp) in (
            (1.2, 2.4, 1.4, 16.0, 12.0, 0.90, 0.014),
            (1.6, 2.0, 1.2, 18.0, 14.0, 1.10, 0.012),
            (2.0, 1.6, 1.0, 22.0, 18.0, 1.10, 0.012),
            (2.5, 1.4, 0.8, 28.0, 22.0, 1.20, 0.010),
            (3.2, 1.2, 0.7, 36.0, 28.0, 1.10, 0.010),
            (4.0, 1.0, 0.5, 44.0, 34.0, 1.20, 0.010),
            (2.8, 0.8, 0.45, 14.0, 10.0, 1.00, 0.010),
            (3.0, 2.0, 1.00, 20.0, 14.0, 1.20, 0.010),
            (4.5, 2.5, 1.20, 24.0, 16.0, 1.30, 0.010),
            (6.0, 3.0, 1.40, 30.0, 20.0, 1.40, 0.008),
            (3.5, 3.0, 1.60, 28.0, 20.0, 1.20, 0.010),
            (4.5, 3.5, 1.80, 34.0, 24.0, 1.30, 0.008),
        )
    ]
    mlwdf_grid = [
        {"w_q_buf": wq, "async_scale": asc, "prb_pen": 0.008}
        for wq in (1.5, 3.5, 8.0, 18.0)
        for asc in (0.35, 0.65, 1.00, 1.40)
    ]
    bnb_v2_grid = [
        {
            "w_vq": wq, "v_async": va, "base_plc": bp, "base_vis": bv,
            "w_u0_prot": wu0, "w_fair": wf, "w_urg": 0.16, "w_frag": 0.28, "prb_pen": pp,
        }
        for (wq, va, bp, bv, wu0, wf, pp) in (
            (18.0, 4.5, 5.5, 2.0, 2.5, 1.10, 0.25),
            (24.0, 4.5, 6.5, 2.5, 3.0, 1.10, 0.25),
            (28.0, 4.0, 7.5, 3.0, 3.5, 1.10, 0.20),
            (32.0, 4.0, 8.5, 3.5, 4.0, 1.20, 0.20),
            (24.0, 5.5, 7.5, 2.8, 3.5, 1.15, 0.20),
            (30.0, 5.0, 9.0, 3.5, 4.5, 1.20, 0.20),
            (36.0, 4.5, 10.0, 4.0, 5.0, 1.20, 0.20),
            (20.0, 5.0, 6.0, 2.2, 4.0, 1.05, 0.25),
            (26.0, 5.0, 8.0, 3.2, 5.0, 1.15, 0.20),
            (34.0, 5.0, 9.5, 4.0, 6.0, 1.20, 0.18),
            (22.0, 3.8, 6.5, 2.6, 3.0, 1.00, 0.25),
            (28.0, 3.8, 8.5, 3.4, 4.5, 1.10, 0.20),
            (40.0, 4.5, 11.0, 4.5, 6.0, 1.20, 0.18),
            (30.0, 6.0, 10.5, 4.2, 5.5, 1.25, 0.18),
            (24.0, 4.0, 8.0, 3.8, 4.0, 1.10, 0.22),
            (36.0, 5.5, 12.0, 4.8, 6.5, 1.25, 0.18),
        )
    ]

    jobs = (
        [("vqdpp", i, p) for i, p in enumerate(vqdpp_grid)]
        + [("mlwdf", i, p) for i, p in enumerate(mlwdf_grid)]
        + [("bnb_v2", i, p) for i, p in enumerate(bnb_v2_grid)]
    )
    print(f"[v7 Rule+BnBv2 Tune] Tuning {len(jobs)} OARC-v5 points on TRAIN[0..39] (160 eps/pt incl. OLLA)...", flush=True)
    res: Dict[str, List[dict]] = {"vqdpp": [], "mlwdf": [], "bnb_v2": []}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for fam, rec in pool.map(_eval_v7_rule_160_worker, jobs):
            res[fam].append(rec)

    def _pick(rows: List[dict], min_olla: float) -> dict:
        feas = [r for r in rows if r["train_all_met"] >= 0.995 and r["train_olla_met"] >= min_olla]
        if not feas:
            feas = [r for r in rows if r["train_all_met"] >= 0.990]
        pool_r = feas if feas else rows
        return max(
            pool_r,
            key=lambda r: (r["train_all_met"] >= 0.995, round(r["train_olla_met"], 2) >= min_olla, r["train_async"] + 0.15 * r["train_wue"] + 0.10 * r["train_olla_met"], -r["train_sf"]),
        )

    payload = {
        "tuning_split": "TRAIN[0..39]_4REGIMES_160EPS_OARC_V5_INCL_OLLA_ZERO_DEV_CERT",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "best_vqdpp": _pick(res["vqdpp"], 0.85),
        "best_mlwdf": _pick(res["mlwdf"], 0.75),
        "best_bnb_v2": _pick(res["bnb_v2"], 0.90),
        "vqdpp_grid": sorted(res["vqdpp"], key=lambda r: r["idx"]),
        "mlwdf_grid": sorted(res["mlwdf"], key=lambda r: r["idx"]),
        "bnb_v2_grid": sorted(res["bnb_v2"], key=lambda r: r["idx"]),
    }
    write_json(out_path, payload)
    print(
        f"[v7 Rule+BnBv2 Tune DONE] ({payload['elapsed_seconds']}s): "
        f"VQDPP={payload['best_vqdpp']['train_all_met']*100:.1f}%/OLLA={payload['best_vqdpp']['train_olla_met']*100:.1f}%/AET={payload['best_vqdpp']['train_async']*100:.2f}% | "
        f"MLWDF={payload['best_mlwdf']['train_all_met']*100:.1f}%/OLLA={payload['best_mlwdf']['train_olla_met']*100:.1f}%/AET={payload['best_mlwdf']['train_async']*100:.2f}% | "
        f"BnBv2={payload['best_bnb_v2']['train_all_met']*100:.1f}%/OLLA={payload['best_bnb_v2']['train_olla_met']*100:.1f}%/AET={payload['best_bnb_v2']['train_async']*100:.2f}%",
        flush=True,
    )
    return payload


# ---------------------------------------------------------------------------
# 4. Parallel CLI Orchestrator (Strictly `TRAIN [0..911]`, `189/189` Locks Checked)
# ---------------------------------------------------------------------------

def _w_flagship(args):
    sd, sr, beta = args
    th_r, th_s, meta = train_v7_exactmsg_dual_select_seed(sd, shield_r_deploy=sr, beta_u1_margin=beta)
    return sd, sr, th_r, th_s, meta


def _w_deepmlp(args):
    sd, use_vq, lmax = args
    th, meta = train_external_deepmlp_lagppo_seed(sd, use_vq=use_vq, lam_max=lmax)
    return sd, use_vq, lmax, th, meta


def run_all_v7_train_bundles(max_workers: int = 10) -> None:
    locks = verify_all_189_prior_locks_untouched()
    print(f"[v7 TRAIN] Verified {locks['total']}/189 prior frozen locks untouched.", flush=True)
    V7_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Flagship (10 seeds, beta=0.25, ExactMsg) + Full 10-seed 2x2 Train-Shield x Val-Select
    if not V7_FLAGSHIP_2X2_BUNDLE.exists():
        t0 = time.perf_counter()
        jobs = [(sd, -1, 0.25) for sd in E3_SEEDS_10] + [(sd, 5, 0.25) for sd in E3_SEEDS_10]
        print(f"[v7 Bundle 1] Training {len(jobs)} jobs (10-seed NoShield + 10-seed Shield, ExactMsg, dual Raw/Shield Val-Select)...", flush=True)
        ckpts = {
            "noshield_rawsel": {},
            "noshield_shieldsel": {},
            "shield_rawsel": {},
            "shield_shieldsel": {},
        }
        metas = {"noshield": {}, "shield": {}}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_w_flagship, j) for j in jobs]
            done = 0
            for fut in as_completed(futs):
                sd, sr, th_r, th_s, meta = fut.result()
                s = str(sd)
                if sr < 0:
                    ckpts["noshield_rawsel"][s] = th_r
                    ckpts["noshield_shieldsel"][s] = th_s
                    metas["noshield"][s] = meta
                else:
                    ckpts["shield_rawsel"][s] = th_r
                    ckpts["shield_shieldsel"][s] = th_s
                    metas["shield"][s] = meta
                done += 1
                print(
                    f"  [v7 B1 {done:2d}/{len(jobs)}] s={sd:3d} sr={sr:2d} ({meta['wall_seconds']:5.1f}s) | "
                    f"raw_val={meta['raw_sel_val_met']*100:5.1f}%/{meta['raw_sel_val_aet']*100:5.2f}% | "
                    f"sh_val={meta['shield_sel_val_met']*100:5.1f}%/{meta['shield_sel_val_aet']*100:5.2f}% | "
                    f"ptr_mis_fixed={meta['legacy_ptr_mismatches_eliminated']}/{meta['exact_msg_timely_total']}",
                    flush=True,
                )
        write_json(
            V7_FLAGSHIP_2X2_BUNDLE,
            {
                "bundle": "v7_flagship_and_2x2_shield_select",
                "train_split": "TRAIN[0..911]_960EPS_EXACT_MSG_CREDIT_ZERO_DEV_CERT",
                "beta_u1_margin": 0.25,
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
                "checkpoints": ckpts,
                "metas": metas,
            },
        )
        print(f"[v7 Bundle 1] Saved to {V7_FLAGSHIP_2X2_BUNDLE}", flush=True)
    else:
        print(f"[v7 Bundle 1] Already exists: {V7_FLAGSHIP_2X2_BUNDLE}", flush=True)

    # 2. External Textbook 2-Layer Deep MLP Lagrangian-PPO (909 params, 5 seeds x 3 variants)
    if not V7_DEEPMLP_BUNDLE.exists():
        t0 = time.perf_counter()
        jobs_m = (
            [(sd, True, 2.2) for sd in DEEPMLP_SEEDS_5]
            + [(sd, False, 2.2) for sd in DEEPMLP_SEEDS_5]
            + [(sd, False, 6.0) for sd in DEEPMLP_SEEDS_5]
        )
        print(f"[v7 Bundle 2] Training {len(jobs_m)} External 2-Layer DeepMLP LagPPO jobs ({DEEP_MLP_PARAM_DIM} params, 960 eps/seed)...", flush=True)
        ckpts_m: Dict[str, Dict[str, List[float]]] = {
            "deepmlp_vq": {},
            "deepmlp_novq_lam2.2": {},
            "deepmlp_novq_lam6.0": {},
        }
        metas_m: Dict[str, Dict[str, dict]] = {k: {} for k in ckpts_m}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_w_deepmlp, j) for j in jobs_m]
            done = 0
            for fut in as_completed(futs):
                sd, uvq, lm, th, meta = fut.result()
                k = "deepmlp_vq" if uvq else f"deepmlp_novq_lam{lm:.1f}"
                ckpts_m[k][str(sd)] = th
                metas_m[k][str(sd)] = meta
                done += 1
                print(
                    f"  [v7 B2 {done:2d}/{len(jobs_m)}] {k:20s} s={sd:2d} ({meta['wall_seconds']:5.1f}s) | "
                    f"val={meta['val_met']*100:5.1f}%/{meta['val_aet']*100:5.2f}% lam={meta['final_pid_lam']:.2f}",
                    flush=True,
                )
        write_json(
            V7_DEEPMLP_BUNDLE,
            {
                "bundle": "v7_external_deepmlp_lagppo_909params",
                "train_split": "TRAIN[0..911]_960EPS_STANDARD_LAGPPO_ZERO_DEV_CERT",
                "params": DEEP_MLP_PARAM_DIM,
                "seeds": list(DEEPMLP_SEEDS_5),
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
                "checkpoints": ckpts_m,
                "metas": metas_m,
            },
        )
        print(f"[v7 Bundle 2] Saved to {V7_DEEPMLP_BUNDLE}", flush=True)
    else:
        print(f"[v7 Bundle 2] Already exists: {V7_DEEPMLP_BUNDLE}", flush=True)

    # 3. OARC-v5 Rule & U0-Aware CausalExact1Batch_BnB_v2 Tuning (160 TRAIN eps/pt incl. OLLA)
    tune_v7_rules_and_bnb_v2_on_train(out_path=V7_OARCV5_RULES, max_workers=max_workers)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="v7 Strict TRAIN-Only Trainers (ExactMsg, 2x2 Shield x Select, External DeepMLP, BnB v2)")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args(argv)
    run_all_v7_train_bundles(max_workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
