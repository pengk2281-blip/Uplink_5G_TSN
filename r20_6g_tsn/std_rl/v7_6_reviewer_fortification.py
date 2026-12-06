r"""v7.6 Reviewer Fortification Suite (`310/310` Prior Locks Untouched, Zero `CERT` Access).

Resolves all scientific, attribution, hyperparameter-sensitivity, and statistical provenance critiques
from the three independent IEEE ICC/GLOBECOM Red-Team reviews strictly on `TRAIN [0..911] -> DEV64 [1016..1079]`
plus read-only extraction from locked `v7.5` `CERT17` artifacts (`zero` new `CERT` rollouts):

  1. **Pillar 1 — Cross-Timing Parametric Formula Transfer (`kappa_U1 = 2 -> 3` Batches on `DEV64`)**:
     - Under Open-RAN / split-MAC feedback delay `Delta_fb = 5.50 ms` (`kappa_U0 = 2, kappa_U1 = 3` batches),
       Proposition 1 predicts `tau_U0(kappa_U1=3) = 19.60 ms` and shifted plateau `(19.50, 24.50] ms`
       with zero free parameters.
     - 10-seed sweep over `tau_U0 in {14.6, 19.6, 22.0, 25.0} ms` tests whether the baseline `14.6 ms`
       constant fails under shifted timing while Eq. (5)'s `19.6 ms` prediction lands on the new plateau.
  2. **Pillar 2 — Deadline-Slack Gate vs. Static Class-ID Credit (`DEV64`, 10 Seeds)**:
     - Tests the reviewer alternative hypothesis ("is `tau_U0` merely a static `CPT->U0, PVI->U1` class rule?")
       in a mixed-deadline workcell (`CPT {15, 20} ms`, `PVI {15 ms visual servoing, 30 ms inspection}`),
       comparing `HARQSlack_14.6ms` vs. `StaticClassCredit_CPT_Only` vs. `Unconditional_U1_AllProt`.
  3. **Pillar 3 — Secondary Hyperparameter Sensitivity (`beta_U1`, `K`, `fair_weight` on `DEV64`, 10 Seeds)**:
     - One-factor perturbations `beta_U1 in {0.15, 0.25, 0.40}`, `K in {2, 3, 4}`, `fair_weight in {0.15, 0.25, 0.35}`
       confirming robustness of hyperparameters fixed on `TRAIN/DEV`.
  4. **Pillar 4 — Read-Only `CERT17` Cluster-Valid Clopper-Pearson, Per-Packet SLA, & Secondary CIs**:
     - Extracts exact per-packet CPT/PVI timely rates under `InF-BLER20` (`99.56% / 95.93%` Backstop,
       `99.19% / 96.53%` Raw), cluster-valid Clopper-Pearson bounds (`0/64 -> 94.40%` two-sided / `95.43%`
       one-sided; `0/192 -> 98.10%` two-sided), W-UE / 3-Stress paired CIs, and 9-arm x 11-regime ledger.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    DECISION_OFFSET_NS,
    DECODE_FORWARD_NS,
    InFChannelConfig,
    MS,
    PERIOD_NS,
    SLOT_NS,
    SLOT_OFFSETS_NS,
    SeedSplitConfig,
    TSNGateConfig,
    TrafficClassSpec,
    US,
    V4_CLASSES,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import C6_LOO_NOCBF_CFG
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_V_MAX
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10, IN_DIST_REGIMES as TRAIN_REGIMES_3
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.std_rl.cmdp_rollout import critic16_forward, num_critic16_params
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import CPPOExactCreditR2Config
from r20_6g_tsn.std_rl.cppo_tuned_v46 import (
    _AdamWState,
    _AntiWindupPIDLagrangian,
    _RunningNorm,
    bu4_actor_fused_ppo_step,
    critic16_fused_huber_backward_add,
)
from r20_6g_tsn.std_rl.run_p1_1_2_study import P1_DEV64_EPISODES
from r20_6g_tsn.std_rl.safe_rl_algos import _eval_train_val_3reg, _select_lex_val
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import V46_EC_CPPO_VQ_CFG
from r20_6g_tsn.std_rl.v5_1_unified_dev64_study import clustered_mean_ci95
from r20_6g_tsn.std_rl.v6_1_core_refinement import OARC_V61_ADAPT_BASE_CFG
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import ZeroFallbackExactMsgCollector, run_episode_zero_fallback_credit
from r20_6g_tsn.std_rl.v7_3_surgical_core import OARCv73Native225Policy
from r20_6g_tsn.std_rl.v7_4_core_and_baselines import HARQSlackExactMsgCollector, HARQ_SLACK_TAU_U0_MS
from r20_6g_tsn.std_rl.v7_4_trainers_and_study import V74_RL_PARETO_BUNDLE
from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import (
    V75_DETAILS_PATH,
    V75_LOCK_PATH,
    V75_SUMMARY_PATH,
    paired_dual_stats_v75,
    verify_all_301_prior_locks_untouched,
)


V76_OUT_DIR = Path("r20_6g_tsn/artifacts/v7_6_reviewer_fortification_20261206")
V76_SUMMARY_PATH = V76_OUT_DIR / "summary_v7_6_fortification.json"
V76_REPORT_PATH = V76_OUT_DIR / "REPORT_V7_6_REVIEWER_FORTIFICATION.md"
V76_LOCK_PATH = V76_OUT_DIR / "V76_FORTIFICATION_SHA256_LOCK.json"

SHIFTED_TAU_SWEEP_4_MS: Tuple[float, ...] = (14.6, 19.6, 22.0, 25.0)


def verify_all_310_prior_locks_untouched() -> Dict[str, int]:
    """Verify all `301` `v4..v7.4` locks PLUS all `9` `v7.5` locks (`310/310` total)."""
    prior = verify_all_301_prior_locks_untouched()
    v75_doc = json.loads(V75_LOCK_PATH.read_text(encoding="utf-8"))
    v75_files = v75_doc["files"]
    for rel_p, exp_h in v75_files.items():
        cur_h = sha256_file(Path(rel_p))
        if cur_h != exp_h:
            raise RuntimeError(f"v7.5 SHA-256 lock mismatch on {rel_p}: expected {exp_h}, got {cur_h}")
    out = dict(prior)
    out["v7_5"] = len(v75_files)
    out["total"] = prior["total"] + len(v75_files)
    if out["total"] != 310:
        raise RuntimeError(f"Expected 310 prior SHA-256 locks, got {out['total']}: {out}")
    return out


def clopper_pearson_zero_failure_lb(n_trials: int, alpha: float = 0.05, two_sided: bool = True) -> float:
    """Exact Clopper-Pearson lower confidence bound when `k = n_trials` successes out of `n_trials`."""
    if n_trials <= 0:
        raise ValueError("n_trials must be positive")
    tail = (alpha / 2.0) if two_sided else alpha
    return float(tail ** (1.0 / float(n_trials)))


def compute_generalized_harq_slack_timing(
    feedback_delay_ns: int = DECODE_FORWARD_NS,
    period_ns: int = PERIOD_NS,
    cut_offset_ns: int = DECISION_OFFSET_NS,
    slot_u0_ns: int = SLOT_OFFSETS_NS[0],
    slot_u1_ns: int = SLOT_OFFSETS_NS[1],
    slot_dur_ns: int = SLOT_NS,
    nwtt_decode_ns: int = DECODE_FORWARD_NS,
    tsn_cfg: TSNGateConfig = TSNGateConfig(),
    wire_bytes: int = 166,
) -> Dict[str, object]:
    """Generalized closed-form `tau_U0` timing formula separating radio HARQ feedback delay from NW-TT bridge decode."""
    fb_u0_rel = slot_u0_ns + slot_dur_ns + feedback_delay_ns
    fb_u1_rel = slot_u1_ns + slot_dur_ns + feedback_delay_ns
    kappa_u0 = int((fb_u0_rel - cut_offset_ns) // period_ns) + 1
    kappa_u1 = int((fb_u1_rel - cut_offset_ns) // period_ns) + 1

    retx_nwtt_ready_rel = kappa_u1 * period_ns + slot_u0_ns + slot_dur_ns + nwtt_decode_ns
    wire_ser_ns = int(math.ceil(8.0 * wire_bytes * 1e9 / float(tsn_cfg.bps)))
    gate_close_ns = tsn_cfg.window_open_offset_ns + tsn_cfg.window_duration_ns

    cyc = int(retx_nwtt_ready_rel // period_ns)
    if (retx_nwtt_ready_rel % period_ns) + wire_ser_ns > gate_close_ns:
        cyc += 1
    earliest_start_ns = max(retx_nwtt_ready_rel, cyc * period_ns + tsn_cfg.window_open_offset_ns)
    gate_open_base_ms = (cyc * period_ns + tsn_cfg.window_open_offset_ns - cut_offset_ns) / float(MS)
    uncongested_ms = (earliest_start_ns + wire_ser_ns - cut_offset_ns) / float(MS)
    gate_close_ms = (cyc * period_ns + gate_close_ns - cut_offset_ns) / float(MS)
    return {
        "feedback_delay_ms": round(feedback_delay_ns / float(MS), 3),
        "kappa_u0_batches": kappa_u0,
        "kappa_u1_batches": kappa_u1,
        "tau_u0_gate_open_ms": round(gate_open_base_ms, 3),
        "tau_u0_uncongested_ms": round(uncongested_ms, 4),
        "tau_u0_gate_close_ms": round(gate_close_ms, 3),
    }


def make_split_mac_kappa3_cell_config(episode_duration_ns: int = 5_000 * MS) -> CellConfig:
    """Shifted HARQ RTT cell (`Delta_fb = 5.50 ms` -> `kappa_U0 = 2, kappa_U1 = 3` batches;
    Eq. (5) predicts `tau_U0 = 19.60 ms` and shifted plateau `(19.50, 24.50] ms`)."""
    classes = (
        TrafficClassSpec(
            name="motion_plc",
            ue_ids=(0, 1, 2, 3),
            is_periodic=True,
            period_ns=20 * MS,
            payload_choices_B=(100,),
            deadline_choices_ns=(20 * MS,),  # rem at cut = 19.50 ms < 19.60 ms -> requires U0 for 1-retry safety!
            sla_target_timely=0.98,
            is_protected_sla=True,
        ),
        V4_CLASSES[1],  # PVI: 40 ms period, 30 ms deadline -> rem in {29.50, 24.50, 19.50, 14.50} ms
        TrafficClassSpec(
            name="async_event",
            ue_ids=(8, 9, 10, 11, 12, 13, 14, 15),
            is_periodic=False,
            period_ns=35 * MS,
            payload_choices_B=(200, 400),
            deadline_choices_ns=(20 * MS, 25 * MS),
            sla_target_timely=0.0,
            is_protected_sla=False,
            arrival="uniform",
            min_gap_ns=20 * MS,
            max_gap_ns=50 * MS,
        ),
    )
    return CellConfig(
        episode_duration_ns=episode_duration_ns,
        drain_duration_ns=100 * MS,
        classes=classes,
        channel=replace(InFChannelConfig(), feedback_delay_ns=5_500 * US),
        tsn=TSNGateConfig(),
        drop_expired_at_ue=True,
    )


def make_mixed_deadline_intraclass_cell_config(episode_duration_ns: int = 5_000 * MS) -> CellConfig:
    """Workcell with intra-class deadline heterogeneity on standard `5 ms` `DDDDDDDSUU` (`kappa_U1 = 2`):
      - UEs 0,1: tight CPT (20 ms period, 15 ms deadline -> rem=14.5 ms < 14.6 ms, needs U0)
      - UEs 2,3: relaxed CPT (25 ms period, 20 ms deadline -> rem=19.5 ms > 14.6 ms on batch 0, U1 safe)
      - UEs 4,5: fast visual-servoing ROI (`vision_sensor`, 30 ms period, 320 B, 15 ms deadline, SLA 0.94 -> rem=14.5 ms < 14.6 ms, needs U0!)
      - UEs 6,7: standard inspection PVI (`vision_sensor`, 40 ms period, 1000 B, 30 ms deadline, SLA 0.90 -> rem=29.5 ms > 14.6 ms)
      - UEs 8..15: standard AET (`{200, 400} B`, `{15, 20} ms` deadlines).
    Directly tests `HARQSlack (14.6 ms)` vs. `StaticClassCredit (CPT->U0, PVI->U1)`."""
    classes = (
        TrafficClassSpec(
            name="motion_plc",
            ue_ids=(0, 1),
            is_periodic=True,
            period_ns=20 * MS,
            payload_choices_B=(100,),
            deadline_choices_ns=(15 * MS,),
            sla_target_timely=0.98,
            is_protected_sla=True,
        ),
        TrafficClassSpec(
            name="motion_plc",
            ue_ids=(2, 3),
            is_periodic=True,
            period_ns=25 * MS,
            payload_choices_B=(100,),
            deadline_choices_ns=(20 * MS,),
            sla_target_timely=0.98,
            is_protected_sla=True,
        ),
        TrafficClassSpec(
            name="vision_sensor",
            ue_ids=(4, 5),
            is_periodic=True,
            period_ns=30 * MS,
            payload_choices_B=(320,),
            deadline_choices_ns=(15 * MS,),
            sla_target_timely=0.94,
            is_protected_sla=True,
        ),
        TrafficClassSpec(
            name="vision_sensor",
            ue_ids=(6, 7),
            is_periodic=True,
            period_ns=40 * MS,
            payload_choices_B=(1000,),
            deadline_choices_ns=(30 * MS,),
            sla_target_timely=0.90,
            is_protected_sla=True,
        ),
        V4_CLASSES[2],
    )
    return CellConfig(
        episode_duration_ns=episode_duration_ns,
        drain_duration_ns=100 * MS,
        classes=classes,
        channel=InFChannelConfig(),
        tsn=TSNGateConfig(),
        drop_expired_at_ue=True,
    )


class StaticClassRuleCreditCollector(ZeroFallbackExactMsgCollector):
    """Alternative-hypothesis collector: penalizes `U1` strictly by static class name (`motion_plc` only),
    ignoring instantaneous remaining deadline `tau_rem` (`Review A #4` / `Review B #1` control)."""

    name = "v76_static_class_rule_credit_collector"

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        prev_len = len(self.transitions)
        plan = ZeroFallbackExactMsgCollector.__bases__[0].__bases__[0].select_grants(
            self, batch, cut_ns, ledger, channel, cfg
        )
        if self.beta_u1_margin > 0.0 and len(self.transitions) > prev_len:
            tr = self.transitions[-1]
            u0_plc = sum(1 for u2, p2 in plan if p2 == 0 and ledger.ues[u2].spec.name == "motion_plc")
            margin_val = 0.0
            for u, slot_pos in plan:
                if slot_pos == 1 and ledger.ues[u].spec.name == "motion_plc":
                    if u0_plc < cfg.channel.max_grants_per_slot:
                        margin_val += self.beta_u1_margin
                        self.n_u1_margin_events += 1
            if margin_val > 0.0:
                tr.step_reward -= margin_val
        return plan


def _train_and_eval_dev64_worker(args: Tuple[str, str, int, dict, bool]) -> Tuple[str, int, dict]:
    """Unified deterministic `TRAIN [0..911] -> DEV64 [1016..1079]` worker (`allow_cert=False`)."""
    group_nm, arm_nm, seed, params, smoke = args
    t0 = time.perf_counter()
    base_cfg: CPPOExactCreditR2Config = V46_EC_CPPO_VQ_CFG
    fair_w = float(params.get("fair_weight", base_cfg.fair_weight))
    cfg = replace(base_cfg, fair_weight=fair_w)
    beta_u1 = float(params.get("beta_u1_margin", 0.25))
    lookback_k = int(params.get("cost_lookback_k", 3))
    tau_ms = float(params.get("tau_u0_ms", HARQ_SLACK_TAU_U0_MS))
    coll_kind = str(params.get("collector_kind", "harq_slack"))
    cell_kind = str(params.get("cell_kind", "standard_v4"))

    sc = SeedSplitConfig()
    dim_a = num_hlg_policy_params()
    dim_c = num_critic16_params()
    ns = f"stdrl_v74_harqslack_harq_vq_s{seed}"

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

    def _mk_cell(dur_ms: int) -> CellConfig:
        if cell_kind == "split_mac_kappa3":
            return make_split_mac_kappa3_cell_config(dur_ms * MS)
        if cell_kind == "mixed_deadline_intraclass":
            return make_mixed_deadline_intraclass_cell_config(dur_ms * MS)
        return make_v4_cell_config(dur_ms * MS)

    train_cfg = _mk_cell(cfg.train_episode_ms)
    val_cfg = _mk_cell(2_000 if smoke else 5_000)
    n_iters = 2 if smoke else cfg.iterations
    eps_per_it = 3 if smoke else cfg.episodes_per_iter
    val_iters = {0, 1} if smoke else {10, 21, 32, 42, 53, 63, 73}

    rng = random.Random(20261205 + 7919 * seed)
    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    tot_fb = 0
    tot_miss_map = 0

    for it in range(n_iters):
        frac = it / float(max(1, n_iters - 1))
        opt_a.lr = cfg.actor_lr_final + 0.5 * (cfg.actor_lr_init - cfg.actor_lr_final) * (1.0 + math.cos(math.pi * frac))
        temp = cfg.temp_init * ((cfg.temp_final / cfg.temp_init) ** frac)
        rollout_items = []
        batch_ret_r: List[float] = []
        batch_ret_c: List[float] = []
        ep_sfs: List[float] = []
        ep_mets: List[float] = []

        for k in range(eps_per_it):
            ep_id = (it * eps_per_it + k) % 912
            rg = TRAIN_REGIMES_3[(it * eps_per_it + k) % 3]
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf" and cell_kind == "standard_v4":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, train_cfg)
            elif rg == "drift_surge_inf":
                so = -1.0

            common_kw = dict(
                shield_r_deploy=-1,
                beta_u1_margin=beta_u1,
                cost_lookback_k=lookback_k,
                use_vq=True,
                miss_cost_weight=cfg.miss_cost_weight,
                pos_drift_weight=cfg.pos_drift_weight,
                q_level_weight=cfg.q_level_weight,
                assert_zero_fallback=True,
            )
            if coll_kind == "static_class_plc":
                coll = StaticClassRuleCreditCollector(theta, temp, ns, it * 32 + k + 1, **common_kw)
            elif coll_kind == "unconditional_u1":
                coll = ZeroFallbackExactMsgCollector(theta, temp, ns, it * 32 + k + 1, **common_kw)
            else:
                coll = HARQSlackExactMsgCollector(theta, temp, ns, it * 32 + k + 1, tau_u0_ms=tau_ms, **common_kw)

            res = run_episode_zero_fallback_credit(
                "train", ep_id, train_cfg, coll, sc, False,
                sinr_offset_db=so, custom_messages=cm, custom_channel=cc,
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

        if it in val_iters:
            r_met, r_sf, r_asy, r_wue, r_obj = _eval_train_val_3reg(theta, val_cfg, sc, cfg.fair_weight, use_vq=True)
            val_records.append((r_met, r_sf, r_asy, r_wue, r_obj, it, list(theta)))

    if tot_fb != 0 or tot_miss_map != 0:
        raise AssertionError(f"Non-zero fallback/missing map in {arm_nm} seed={seed}")

    _, best = _select_lex_val(val_records)
    best_th = best[6]

    # Evaluate on `DEV64 [1016..1079]` (`allow_cert=False` strictly!)
    dev_eps = P1_DEV64_EPISODES[:4] if smoke else P1_DEV64_EPISODES
    eval_cfg = _mk_cell(2_000 if smoke else 5_000)
    bler_cfg = replace(eval_cfg, channel=replace(eval_cfg.channel, bler_init=0.20, min_mcs=5))
    pol_raw = OARCv73Native225Policy(best_th, f"{arm_nm}_Raw", C6_LOO_NOCBF_CFG, True, True, True, "none", False, r_stress=-1)
    pol_bk = OARCv73Native225Policy(best_th, f"{arm_nm}_Bk", OARC_V61_ADAPT_BASE_CFG, True, True, True, "none", False, r_stress=5)

    nom_raw_met, nom_raw_asy, nom_raw_wue = [], [], []
    nom_bk_met, nom_bk_asy = [], []
    b20_raw_met, b20_bk_met = [], []
    for ep in dev_eps:
        rr = run_episode("dev", ep, eval_cfg, pol_raw, sc, False)
        nom_raw_met.append(1.0 if rr.all_protected_slas_met else 0.0)
        nom_raw_asy.append(float(rr.class_timely_rate["async_event"]))
        nom_raw_wue.append(float(rr.class_worst_ue_rate["async_event"]))

        rb = run_episode("dev", ep, eval_cfg, pol_bk, sc, False)
        nom_bk_met.append(1.0 if rb.all_protected_slas_met else 0.0)
        nom_bk_asy.append(float(rb.class_timely_rate["async_event"]))

        sr_res = run_episode("dev", ep, bler_cfg, pol_raw, sc, False)
        b20_raw_met.append(1.0 if sr_res.all_protected_slas_met else 0.0)

        sb_res = run_episode("dev", ep, bler_cfg, pol_bk, sc, False)
        b20_bk_met.append(1.0 if sb_res.all_protected_slas_met else 0.0)

    return f"{group_nm}::{arm_nm}", seed, {
        "weights_sha256": json.dumps([round(v, 8) for v in best_th]),
        "nom_raw_met": nom_raw_met,
        "nom_raw_asy": nom_raw_asy,
        "nom_raw_wue": nom_raw_wue,
        "nom_bk_met": nom_bk_met,
        "nom_bk_asy": nom_bk_asy,
        "b20_raw_met": b20_raw_met,
        "b20_bk_met": b20_bk_met,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def extract_cert17_readonly_diagnostics() -> dict:
    """Read-only statistical & per-packet audit from locked `v7.5` `CERT17` JSON files (`0` new `CERT` rollouts)."""
    s75 = json.loads(V75_SUMMARY_PATH.read_text(encoding="utf-8"))
    d75 = json.loads(V75_DETAILS_PATH.read_text(encoding="utf-8"))
    pa = s75["panel_a_cert17_16ue"]
    sh = d75["shift_by_seed"]

    def _mean_shift_field(arm: str, reg: str, field: str) -> float:
        vals = [float(v[reg][field]) for v in sh[arm].values()]
        return sum(vals) / float(len(vals))

    pkt_rates = {}
    for arm in ("HARQSlack_225p_VQ_Backstop", "HARQSlack_225p_VQ_Raw", "FixedPLCPrio_LearnedRes", "LinearIdx_CEM_40p_Backstop"):
        pkt_rates[arm] = {
            "inf_bler20_cpt_pkt_timely_pct": round(_mean_shift_field(arm, "imp_high_bler_20pct", "motion_plc_rate") * 100.0, 2),
            "inf_bler20_pvi_pkt_timely_pct": round(_mean_shift_field(arm, "imp_high_bler_20pct", "vision_sensor_rate") * 100.0, 2),
            "olla_shock_cpt_pkt_timely_pct": round(_mean_shift_field(arm, "phy_olla_inspired_shock", "motion_plc_rate") * 100.0, 2),
            "olla_shock_pvi_pkt_timely_pct": round(_mean_shift_field(arm, "phy_olla_inspired_shock", "vision_sensor_rate") * 100.0, 2),
        }

    cp_bounds = {
        "n64_independent_episodes_two_sided_95_lb_pct": round(clopper_pearson_zero_failure_lb(64, 0.05, True) * 100.0, 2),
        "n64_independent_episodes_one_sided_95_lb_pct": round(clopper_pearson_zero_failure_lb(64, 0.05, False) * 100.0, 2),
        "n192_episode_subregimes_two_sided_95_lb_pct": round(clopper_pearson_zero_failure_lb(192, 0.05, True) * 100.0, 2),
        "n192_episode_subregimes_one_sided_95_lb_pct": round(clopper_pearson_zero_failure_lb(192, 0.05, False) * 100.0, 2),
        "note": (
            "1,920 rollouts = 10 seeds x 64 episodes x 3 sub-regimes share the 64 underlying episode realizations "
            "across seeds and therefore are NOT 1,920 independent Bernoulli trials; cluster-valid exact 95% "
            "Clopper-Pearson lower bounds are 94.40% (N=64 episodes) and 98.10% (192 episode-subregimes)."
        ),
    }

    gen11 = s75["panel_c_cert17_generalization_11regimes"]
    arms_in_gen11 = list(next(iter(gen11.values())).keys())
    max_other_sla_lead_pp = -999.0
    for reg_nm, rmap in gen11.items():
        bk_sla = float(rmap["HARQSlack_225p_VQ_Backstop"]["sla"]["mean"]) * 100.0
        for a_nm, am in rmap.items():
            if a_nm in ("HARQSlack_225p_VQ_Backstop", "HARQSlack_225p_VQ_Raw"):
                continue
            diff = float(am["sla"]["mean"]) * 100.0 - bk_sla
            if diff > max_other_sla_lead_pp:
                max_other_sla_lead_pp = diff

    return {
        "per_packet_protected_rates_under_stress": pkt_rates,
        "cluster_valid_clopper_pearson_bounds": cp_bounds,
        "wue_tradeoff_summary_pct": {
            "HARQSlack_225p_VQ_Raw": round(pa["HARQSlack_225p_VQ_Raw"]["async_wue"]["mean"] * 100.0, 2),
            "HARQSlack_225p_VQ_Backstop": round(pa["HARQSlack_225p_VQ_Backstop"]["async_wue"]["mean"] * 100.0, 2),
            "Shield_v72_Strict10_Raw": round(pa["Shield_v72_Strict10_Raw"]["async_wue"]["mean"] * 100.0, 2),
            "FixedPLCPrio_LearnedRes": round(pa["FixedPLCPrio_LearnedRes"]["async_wue"]["mean"] * 100.0, 2),
            "SlotAligned_v72_VQ_Raw": round(pa["SlotAligned_v72_VQ_Raw"]["async_wue"]["mean"] * 100.0, 2),
        },
        "gen11_evaluated_arms": arms_in_gen11,
        "gen11_n_evaluated_arms": len(arms_in_gen11),
        "gen11_max_competing_sla_lead_over_backstop_pp": round(max_other_sla_lead_pp, 2),
    }


def _agg_arm_seeds(seed_map: Dict[int, dict]) -> dict:
    seeds = sorted(seed_map.keys())
    m_raw = [seed_map[s]["nom_raw_met"] for s in seeds]
    a_raw = [seed_map[s]["nom_raw_asy"] for s in seeds]
    w_raw = [seed_map[s]["nom_raw_wue"] for s in seeds]
    m_bk = [seed_map[s]["nom_bk_met"] for s in seeds]
    a_bk = [seed_map[s]["nom_bk_asy"] for s in seeds]
    b_raw = [seed_map[s]["b20_raw_met"] for s in seeds]
    b_bk = [seed_map[s]["b20_bk_met"] for s in seeds]
    return {
        "n_seeds": len(seeds),
        "nom_raw_sla": clustered_mean_ci95(m_raw),
        "nom_raw_async": clustered_mean_ci95(a_raw),
        "nom_raw_wue": clustered_mean_ci95(w_raw),
        "nom_backstop_sla": clustered_mean_ci95(m_bk),
        "nom_backstop_async": clustered_mean_ci95(a_bk),
        "bler20_raw_sla": clustered_mean_ci95(b_raw),
        "bler20_backstop_sla": clustered_mean_ci95(b_bk),
    }


def run_v76_fortification_suite(smoke: bool = False, max_workers: int = 0) -> dict:
    t0 = time.perf_counter()
    locks = verify_all_310_prior_locks_untouched()
    seeds = E3_SEEDS_10[:2] if smoke else E3_SEEDS_10

    tasks: List[Tuple[str, str, int, dict, bool]] = []
    # Pillar 1: Shifted HARQ Feedback Timing (`kappa_U1 = 3`, Eq. 5 predicts `tau_U0 = 19.60 ms`, plateau `(19.5, 24.5] ms`)
    for tau_v in SHIFTED_TAU_SWEEP_4_MS:
        for s in seeds:
            tasks.append((
                "pillar1_kappa3_transfer",
                f"kappa3_tau{tau_v:.1f}",
                s,
                {"cell_kind": "split_mac_kappa3", "collector_kind": "harq_slack", "tau_u0_ms": tau_v},
                smoke,
            ))

    # Pillar 2: Heterogeneous Intra-Class Deadlines (`HARQSlack_14.6ms` vs `StaticClassCredit_CPT_Only` vs `Unconditional_U1`)
    for cname, ckind in (
        ("HARQSlack_14.6ms", "harq_slack"),
        ("StaticClassCredit_CPT_Only", "static_class_plc"),
        ("Unconditional_U1_AllProt", "unconditional_u1"),
    ):
        for s in seeds:
            tasks.append((
                "pillar2_intraclass_deadlines",
                cname,
                s,
                {"cell_kind": "mixed_deadline_intraclass", "collector_kind": ckind, "tau_u0_ms": 14.6},
                smoke,
            ))

    # Pillar 3: Secondary Hyperparameter Sensitivity (`beta_U1`, `K`, `fair_weight`) on standard `5 ms` cell
    hyper_cfgs = [
        ("nominal_b0.25_K3_fw0.25", {"beta_u1_margin": 0.25, "cost_lookback_k": 3, "fair_weight": 0.25}),
        ("beta_u1_0.15", {"beta_u1_margin": 0.15, "cost_lookback_k": 3, "fair_weight": 0.25}),
        ("beta_u1_0.40", {"beta_u1_margin": 0.40, "cost_lookback_k": 3, "fair_weight": 0.25}),
        ("lookback_K2", {"beta_u1_margin": 0.25, "cost_lookback_k": 2, "fair_weight": 0.25}),
        ("lookback_K4", {"beta_u1_margin": 0.25, "cost_lookback_k": 4, "fair_weight": 0.25}),
        ("fair_w_0.15", {"beta_u1_margin": 0.25, "cost_lookback_k": 3, "fair_weight": 0.15}),
        ("fair_w_0.35", {"beta_u1_margin": 0.25, "cost_lookback_k": 3, "fair_weight": 0.35}),
    ]
    for hname, hdict in hyper_cfgs:
        pdict = {"cell_kind": "standard_v4", "collector_kind": "harq_slack", "tau_u0_ms": 14.6}
        pdict.update(hdict)
        for s in seeds:
            tasks.append(("pillar3_hyper_sens", hname, s, pdict, smoke))

    workers = max_workers if max_workers > 0 else max(1, min(len(tasks), (os.cpu_count() or 4)))
    raw_by_group_arm: Dict[str, Dict[int, dict]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_train_and_eval_dev64_worker, t) for t in tasks]
        for fut in as_completed(futs):
            ga_key, s, res_d = fut.result()
            raw_by_group_arm.setdefault(ga_key, {})[s] = res_d

    # Check bit-identity on shifted plateau `(19.5, 24.5] ms`: `kappa3_tau19.6` vs `kappa3_tau22.0`
    p1_196 = raw_by_group_arm["pillar1_kappa3_transfer::kappa3_tau19.6"]
    p1_220 = raw_by_group_arm["pillar1_kappa3_transfer::kappa3_tau22.0"]
    shifted_plateau_bit_identical = all(p1_196[s]["weights_sha256"] == p1_220[s]["weights_sha256"] for s in seeds)

    p1_summary = {
        "timing_derivation_kappa2_colocated": compute_generalized_harq_slack_timing(DECODE_FORWARD_NS),
        "timing_derivation_kappa3_split_mac": compute_generalized_harq_slack_timing(5_500 * US),
        "shifted_plateau_19p6_vs_22p0_bit_identical": shifted_plateau_bit_identical,
        "arms": {
            f"tau{tv:.1f}": _agg_arm_seeds(raw_by_group_arm[f"pillar1_kappa3_transfer::kappa3_tau{tv:.1f}"])
            for tv in SHIFTED_TAU_SWEEP_4_MS
        },
        "paired_19p6_vs_old14p6_nom_raw_sla": paired_dual_stats_v75(
            [p1_196[s]["nom_raw_met"] for s in seeds],
            [raw_by_group_arm["pillar1_kappa3_transfer::kappa3_tau14.6"][s]["nom_raw_met"] for s in seeds],
        ),
        "paired_19p6_vs_old14p6_bler20_raw_sla": paired_dual_stats_v75(
            [p1_196[s]["b20_raw_met"] for s in seeds],
            [raw_by_group_arm["pillar1_kappa3_transfer::kappa3_tau14.6"][s]["b20_raw_met"] for s in seeds],
        ),
    }

    p2_harq = raw_by_group_arm["pillar2_intraclass_deadlines::HARQSlack_14.6ms"]
    p2_cls = raw_by_group_arm["pillar2_intraclass_deadlines::StaticClassCredit_CPT_Only"]
    p2_unc = raw_by_group_arm["pillar2_intraclass_deadlines::Unconditional_U1_AllProt"]
    p2_summary = {
        "arms": {
            "HARQSlack_14.6ms": _agg_arm_seeds(p2_harq),
            "StaticClassCredit_CPT_Only": _agg_arm_seeds(p2_cls),
            "Unconditional_U1_AllProt": _agg_arm_seeds(p2_unc),
        },
        "paired_harq_vs_static_class_nom_raw_sla": paired_dual_stats_v75(
            [p2_harq[s]["nom_raw_met"] for s in seeds],
            [p2_cls[s]["nom_raw_met"] for s in seeds],
        ),
        "paired_harq_vs_static_class_bler20_raw_sla": paired_dual_stats_v75(
            [p2_harq[s]["b20_raw_met"] for s in seeds],
            [p2_cls[s]["b20_raw_met"] for s in seeds],
        ),
        "paired_harq_vs_static_class_nom_raw_async": paired_dual_stats_v75(
            [p2_harq[s]["nom_raw_asy"] for s in seeds],
            [p2_cls[s]["nom_raw_asy"] for s in seeds],
        ),
        "paired_harq_vs_uncond_u1_nom_raw_async": paired_dual_stats_v75(
            [p2_harq[s]["nom_raw_asy"] for s in seeds],
            [p2_unc[s]["nom_raw_asy"] for s in seeds],
        ),
    }

    p3_summary = {
        hname: _agg_arm_seeds(raw_by_group_arm[f"pillar3_hyper_sens::{hname}"])
        for hname, _ in hyper_cfgs
    }

    p4_cert17_diag = extract_cert17_readonly_diagnostics()

    summary = {
        "study": "v7_6_reviewer_fortification",
        "smoke_mode": smoke,
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "prior_locks_verified": locks,
        "zero_cert_episodes_simulated": True,
        "evaluation_slice_for_new_runs": "dev[1016..1079]" if not smoke else "dev[1016..1019]",
        "pillar1_cross_timing_kappa3_transfer_dev64": p1_summary,
        "pillar2_deadline_slack_vs_static_class_dev64": p2_summary,
        "pillar3_secondary_hyperparameter_sensitivity_dev64": p3_summary,
        "pillar4_cert17_readonly_diagnostics": p4_cert17_diag,
    }

    if not smoke:
        write_json(V76_SUMMARY_PATH, summary)
        rep_lines = [
            "# `v7.6` Reviewer Fortification Report (`TRAIN -> DEV64` + Read-Only `CERT17` Diagnostics)",
            "",
            f"- **Completed UTC**: `{summary['utc_completed']}` · **Prior SHA-256 Locks Verified**: `{locks['total']}/310` · **New `CERT` Rollouts**: `0`",
            "",
            "## 1. Cross-Timing Parametric Formula Transfer (`kappa_U1 = 2 -> 3` Batches, `DEV64`)",
            f"- Co-located DU (`Delta_fb = 0.50 ms`, `kappa_U1 = 2`): `tau_U0 = 14.60 ms`, plateau `(14.50, 19.50] ms`.",
            f"- Split-MAC / Midhaul (`Delta_fb = 5.50 ms`, `kappa_U1 = 3`): Eq. (5) predicts **`tau_U0 = 19.60 ms`**, shifted plateau `(19.50, 24.50] ms` (`tau=19.6` vs `tau=22.0` bit-identical: `{shifted_plateau_bit_identical}`).",
            "",
            "| `tau_U0` (ms) | Role under `kappa_U1 = 3` | `DEV64` Raw SLA (%) | `DEV64` Raw Async (%) | `InF-BLER20` Raw SLA (%) | `InF-BLER20` Backstop SLA (%) |",
            "|---|---|---|---|---|---|",
        ]
        roles = {
            14.6: "Old `kappa_U1=2` constant (under-threshold)",
            19.6: "**Eq. (5) closed-form prediction**",
            22.0: "Shifted plateau interior `(19.5, 24.5]`",
            25.0: "Over-threshold (`> 24.5 ms`)",
        }
        for tv in SHIFTED_TAU_SWEEP_4_MS:
            ad = p1_summary["arms"][f"tau{tv:.1f}"]
            rep_lines.append(
                f"| `{tv:.1f}` | {roles[tv]} | `{ad['nom_raw_sla']['mean']*100:.2f}%` | `{ad['nom_raw_async']['mean']*100:.2f}%` | "
                f"`{ad['bler20_raw_sla']['mean']*100:.2f}%` | `{ad['bler20_backstop_sla']['mean']*100:.2f}%` |"
            )
        rep_lines.extend([
            "",
            "## 2. Heterogeneous Intra-Class Deadlines: `HARQSlack` vs. `StaticClassCredit` (`DEV64`)",
            "| Collector Variant | `DEV64` Raw SLA (%) | `DEV64` Raw Async (%) | `InF-BLER20` Raw SLA (%) | `InF-BLER20` Backstop SLA (%) |",
            "|---|---|---|---|---|",
        ])
        for anm, ad in p2_summary["arms"].items():
            rep_lines.append(
                f"| `{anm}` | `{ad['nom_raw_sla']['mean']*100:.2f}%` | `{ad['nom_raw_async']['mean']*100:.2f}%` | "
                f"`{ad['bler20_raw_sla']['mean']*100:.2f}%` | `{ad['bler20_backstop_sla']['mean']*100:.2f}%` |"
            )
        rep_lines.extend([
            "",
            "## 3. Secondary Hyperparameter Sensitivity (`DEV64`, 10 Seeds)",
            "| Config | `DEV64` Raw SLA (%) | `DEV64` Raw Async (%) | `DEV64` Raw W-UE (%) | `InF-BLER20` Raw SLA (%) |",
            "|---|---|---|---|---|",
        ])
        for hname, ad in p3_summary.items():
            rep_lines.append(
                f"| `{hname}` | `{ad['nom_raw_sla']['mean']*100:.2f}%` | `{ad['nom_raw_async']['mean']*100:.2f}%` | "
                f"`{ad['nom_raw_wue']['mean']*100:.2f}%` | `{ad['bler20_raw_sla']['mean']*100:.2f}%` |"
            )
        V76_REPORT_PATH.write_text("\n".join(rep_lines) + "\n", encoding="utf-8")

        lock_files = {
            "r20_6g_tsn/std_rl/v7_6_reviewer_fortification.py": sha256_file(Path("r20_6g_tsn/std_rl/v7_6_reviewer_fortification.py")),
            V76_SUMMARY_PATH.as_posix(): sha256_file(V76_SUMMARY_PATH),
            V76_REPORT_PATH.as_posix(): sha256_file(V76_REPORT_PATH),
        }
        write_json(V76_LOCK_PATH, {"phase": "v7_6_reviewer_fortification", "files": lock_files})

    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    res = run_v76_fortification_suite(smoke=args.smoke, max_workers=args.workers)
    print(f"V7.6 FORTIFICATION COMPLETE | smoke={args.smoke} | wall={res['wall_seconds']}s")


if __name__ == "__main__":
    main()
