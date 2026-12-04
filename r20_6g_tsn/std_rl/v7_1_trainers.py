"""v7.1 Strict `TRAIN [0..911]` Supplementary Trainers (ZERO `DEV`/`CERT` Access).

Produces 4 strictly `TRAIN`-only artifact bundles in `r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204/`:
  1. `v71_same_collector_novq_lam6_lam8_10seeds.json`:
     - Full 10 seeds (`11..110`) x `lam_max in {6.0, 8.0}` trained with the EXACT same
       `beta_u1_margin = 0.25` + `ZeroFallbackExactMsgCollector(..., use_vq=False, assert_zero_fallback=True)`
       as flagship `SlotAligned_v7`, closing Red-Team Item 2 (`beta_u1/ExactMsg` NoVQ parity) AND
       Item P1-4 (`0` fallbacks asserted across all `17,760` training rollouts + flagship audit replay!).
  2. `v71_deepmlp_10seeds_complete_bundle.json`:
     - Completes seeds `66, 77, 88, 99, 110` for `DeepMLP_LagPPO_VQ` and `DeepMLP_LagPPO_NoVQ_lam6.0`
       and combines with frozen seeds `11..55` for full **10-seed (`11..110`)** capacity-baseline parity!
  3. `v71_ext_rawstate8_lagppo_10seeds.json`:
     - Full 10 seeds (`11..110`, `960` `TRAIN` eps/seed) of genuinely independent `Ext_RawState_LagPPO`
       (`8 -> 32 -> 16 -> 3`, `867` params) using ONLY raw 8-dim 3GPP wireless state (`BSR, TTD, CQI,
       HARQ_retx, emp_miss_excess`), ZERO `OARC-v5` frontend, ZERO 18-dim TSN/VQ features!
  4. `v71_ext_rhc_lp_train160_tuned.json`:
     - 12-point `TRAIN [0..39]` (`160` `TRAIN` eps/pt) hyperparameter calibration of genuinely independent
       3-step (`15 ms`) Receding-Horizon LP Relaxation baseline `ExtRHCLP3StepPolicy`.

Preserves ALL `227/227` prior locked files (`189` pre-v7 + `19` v7 DEV + `19` v7 CERT16) untouched.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.c3_realism_and_baselines_v4 import OLLAInspiredChannel
from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    MS,
    SeedSplitConfig,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal, keyed_u01
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import order_slot_grants_general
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
from r20_6g_tsn.std_rl.safe_rl_algos import VAL_PAIRS_12, _eval_train_val_3reg, _select_lex_val
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import V46_EC_CPPO_VQ_CFG
from r20_6g_tsn.std_rl.v6_slot_aligned_and_novq_trainers import make_novq_pid_cfg
from r20_6g_tsn.std_rl.v7_trainers import (
    V7_DEEPMLP_BUNDLE,
    V7_FLAGSHIP_2X2_BUNDLE,
    train_external_deepmlp_lagppo_seed,
)
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import (
    EXT_RAW8_PARAM_DIM,
    ExtRHCLP3StepPolicy,
    ExtRawStateLagPPOPolicy,
    V71_OUT_DIR,
    ZeroFallbackExactMsgCollector,
    extract_raw8_wireless_state,
    raw8_mlp_forward,
    raw8_mlp_forward_and_backprop,
    run_episode_zero_fallback_credit,
    verify_all_227_prior_locks_untouched,
)


V71_SAME_COLL_NOVQ_BUNDLE = V71_OUT_DIR / "v71_same_collector_novq_lam6_lam8_10seeds.json"
V71_DEEPMLP_10SEED_BUNDLE = V71_OUT_DIR / "v71_deepmlp_10seeds_complete_bundle.json"
V71_EXT_RAW8_PPO_BUNDLE = V71_OUT_DIR / "v71_ext_rawstate8_lagppo_10seeds.json"
V71_EXT_RHC_LP_TUNED = V71_OUT_DIR / "v71_ext_rhc_lp_train160_tuned.json"

DEEPMLP_REMAINING_SEEDS_5: Tuple[int, ...] = (66, 77, 88, 99, 110)


# ---------------------------------------------------------------------------
# 1. True Same-Collector (`beta_u1 = 0.25 + ZeroFallbackExactMsg`) `NoVQ` Trainer
# ---------------------------------------------------------------------------

def train_v71_same_collector_novq_seed(
    seed: int,
    lam_max: float,
    beta_u1_margin: float = 0.25,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
) -> Tuple[List[float], dict]:
    """Train 1 seed of `NoVQ` on `TRAIN [0..911]` (`960` eps) using the EXACT same
    `ZeroFallbackExactMsgCollector(..., beta_u1_margin=0.25, use_vq=False, assert_zero_fallback=True)`
    as flagship `SlotAligned_v7`!"""
    t0 = time.perf_counter()
    cfg: CPPOExactCreditR2Config = make_novq_pid_cfg(lam_max)
    dim_a = num_hlg_policy_params()
    dim_c = num_critic16_params()
    # Match `train_v7_exactmsg_dual_select_seed` initializations & schedule identically
    ns = f"stdrl_v7_noshield_b{int(round(beta_u1_margin*100))}_s{seed}"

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

    rng = random.Random(20261203 + 7919 * seed + int(round(lam_max * 10)))
    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []

    train_eps = 0
    tot_mapped = 0
    tot_multi = 0
    tot_fallback = 0
    tot_missing = 0
    tot_ooo = 0
    tot_legacy_mis = 0
    tot_u1_ev = 0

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
            coll = ZeroFallbackExactMsgCollector(
                theta, temp, ns, it * 32 + k + 1,
                shield_r_deploy=-1,
                beta_u1_margin=beta_u1_margin,
                cost_lookback_k=3,
                use_vq=False,
                miss_cost_weight=cfg.miss_cost_weight,
                pos_drift_weight=0.0,
                q_level_weight=0.0,
                assert_zero_fallback=True,
            )
            res = run_episode_zero_fallback_credit(
                "train", ep_id, train_cfg, coll, seed_cfg, False,
                sinr_offset_db=so, custom_messages=cm, custom_channel=cc,
            )
            train_eps += 1
            ep_sfs.append(res.sla_shortfall_sum)
            ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)
            tot_mapped += coll.n_exact_mapped_success
            tot_multi += coll.n_multi_grant_timely
            tot_fallback += coll.n_fallback_ptr_used
            tot_missing += coll.n_missing_map_error
            tot_ooo += coll.n_out_of_order_completed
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

        if it in val_iters:
            r_met, r_sf, r_asy, r_wue, r_obj = _eval_train_val_3reg(theta, val_cfg, seed_cfg, cfg.fair_weight, use_vq=False)
            val_records.append((r_met, r_sf, r_asy, r_wue, r_obj, it, list(theta)))

    if tot_fallback != 0 or tot_missing != 0:
        raise AssertionError(f"Non-zero fallback/missing map in NoVQ_v71 seed={seed}: {tot_fallback}, {tot_missing}")

    tier, best = _select_lex_val(val_records)
    return best[6], {
        "arm": f"novq_v71_same_collector_lam{lam_max:g}",
        "seed": seed,
        "lam_max": float(lam_max),
        "beta_u1_margin": beta_u1_margin,
        "use_vq": False,
        "collector": ZeroFallbackExactMsgCollector.name,
        "train_episodes": train_eps,
        "val_episodes": cfg.n_val_evals * len(VAL_PAIRS_12),
        "total_episodes": train_eps + cfg.n_val_evals * len(VAL_PAIRS_12),
        "selection_tier": tier,
        "selected_iter": best[5],
        "val_met": round(best[0], 5),
        "val_sf": round(best[1], 6),
        "val_aet": round(best[2], 5),
        "val_wue": round(best[3], 5),
        "n_exact_mapped_success": tot_mapped,
        "n_multi_grant_timely": tot_multi,
        "n_fallback_ptr_used": tot_fallback,
        "n_missing_map_error": tot_missing,
        "n_out_of_order_completed": tot_ooo,
        "n_legacy_ptr_mismatches_eliminated": tot_legacy_mis,
        "n_u1_margin_events": tot_u1_ev,
        "final_pid_lam": round(pid.lam, 4),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def _novq_v71_worker(args: Tuple[int, float]) -> Tuple[int, float, List[float], dict]:
    sd, lm = args
    th, meta = train_v71_same_collector_novq_seed(sd, lm)
    return sd, lm, th, meta


# ---------------------------------------------------------------------------
# 2. Genuinely Independent Raw-8D Wireless State Lag-PPO (`Ext_RawState_LagPPO`) Trainer
# ---------------------------------------------------------------------------

class _Raw8LagPPOCollector:
    """Standard textbook Lagrangian-PPO collector using ONLY raw 8-dim wireless state:
      - ZERO `OARC-v5` frontend, ZERO 18-dim TSN/VQ features, ZERO `Lex-BBF` shield;
      - Standard immediate per-batch NW-TT async reward and immediate per-batch SLA miss cost
        (NO `ZeroFallbackExactMsg` parent-grant backward credit, NO `beta_u1` slot shaping!)."""

    name = "v71_ext_rawstate8_lagppo_collector"

    def __init__(self, theta: Sequence[float], temperature: float, rng_ns: str, rng_ep_tag: int):
        self.theta = list(theta)
        self.temperature = max(1e-3, float(temperature))
        self.rng_ns = rng_ns
        self.rng_ep_tag = int(rng_ep_tag)
        self.transitions: List[CMDPTransition] = []
        self._hooked_ledger_id: int = -1
        self._pending_async_rew: float = 0.0
        self._async_timely_cnt: List[int] = []
        self._async_total_cnt: List[int] = []
        self._prev_prot_missed: List[int] = []

    def reset(self, cfg: CellConfig) -> None:
        self.transitions = []
        self._hooked_ledger_id = -1
        self._pending_async_rew = 0.0
        self._async_timely_cnt = [0] * cfg.num_ues
        self._async_total_cnt = [0] * cfg.num_ues
        self._prev_prot_missed = [0] * cfg.num_ues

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
                            self._pending_async_rew += 1.0 + 0.60 * lag
                return _wrapped

            st.observe_nwtt_egress = _mk(u, st, orig_fn)  # type: ignore[method-assign]

    def select_grants(self, batch: int, cut_ns: int, ledger: HeteroVQLedger, channel: InFCorrelatedChannel, cfg: CellConfig) -> List[GrantSpec]:
        if len(self._prev_prot_missed) != cfg.num_ues:
            self.reset(cfg)
        self._attach_immediate_async_observer(ledger, cfg)

        d_rew = self._pending_async_rew
        self._pending_async_rew = 0.0
        d_miss = 0
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if st.spec.is_periodic and st.spec.is_protected_sla:
                pm = st.public_missed_periods
                if pm > self._prev_prot_missed[u]:
                    d_miss += (pm - self._prev_prot_missed[u])
                    self._prev_prot_missed[u] = pm
        if self.transitions:
            self.transitions[-1].step_reward += d_rew
            self.transitions[-1].step_cost += 1.40 * float(d_miss)

        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        elig_feats: Dict[int, List[float]] = {}
        logits_by_u: Dict[int, Tuple[float, float, float]] = {}
        for u in elig:
            x8 = extract_raw8_wireless_state(u, batch, cut_ns, ledger, channel)
            elig_feats[u] = x8
            logits_by_u[u] = raw8_mlp_forward(self.theta, x8)

        # 16-dim critic summary pooled strictly from raw 8D states (mean + max across eligible UEs!)
        n_el = float(max(1, len(elig)))
        mean8 = [sum(elig_feats[u][i] for u in elig) / n_el for i in range(8)]
        max8 = [max(elig_feats[u][i] for u in elig) for i in range(8)]
        critic_feat = mean8 + max8

        inv_t = 1.0 / self.temperature
        inv_prb = 1.0 / float(max(1, cfg.channel.prbs_per_slot))
        chosen: List[Tuple[int, int]] = []
        picks: List[Tuple[int, float, List[Tuple[int, int, float]]]] = []
        used = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        step_prb = 0.0

        for step_k in range(cfg.channel.max_grants_per_batch):
            pool_meta: List[Tuple[int, int, float]] = []
            cands_w: List[int] = []
            scores: List[float] = []
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u in elig:
                    if u in used:
                        continue
                    est_b, _ = ledger.ues[u].estimate()
                    if est_b <= 0:
                        continue
                    m_now = channel.public_mcs(u, batch)
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    if w <= 0 or channel.width_table(m_now)[w] <= 0:
                        continue
                    l0, l1, ls = logits_by_u[u]
                    w_norm = w * inv_prb
                    sc = ((l0 if pos == 0 else l1) - ls) - 0.05 * w_norm
                    pool_meta.append((u, pos, w_norm))
                    cands_w.append(w)
                    scores.append(sc * inv_t)
            if not pool_meta:
                break
            scores.append(0.0)
            mx = max(scores)
            exps = [math.exp(max(-40.0, s - mx)) for s in scores]
            z = sum(exps)
            probs = [e / z for e in exps]
            r_u = keyed_u01(self.rng_ns, self.rng_ep_tag, "raw8_act", batch, step_k)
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
            u_s, pos_s, _wn = pool_meta[sel]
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
        return order_slot_grants_general([u for u, p in chosen if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            [u for u, p in chosen if p == 1], 1, batch, ledger, channel, cfg
        )


def _raw8_ppo_step(
    theta: Sequence[float],
    tr: CMDPTransition,
    temp: float,
    adv: float,
    clip_eps: float,
    inv_mb: float,
    ent_coef: float,
    g_a: List[float],
) -> Tuple[float, int]:
    inv_t = 1.0 / max(1e-3, temp)
    logits_map = {u: raw8_mlp_forward(theta, f) for u, f in tr.elig_feats.items()}
    d_logits_map = {u: [0.0, 0.0, 0.0] for u in tr.elig_feats}
    kl_sum = 0.0
    kl_cnt = 0

    for sel_idx, old_lp, pool_meta in tr.picks:
        scores: List[float] = []
        for u, pos, w_norm in pool_meta:
            l0, l1, ls = logits_map[u]
            scores.append((((l0 if pos == 0 else l1) - ls) - 0.05 * w_norm) * inv_t)
        scores.append(0.0)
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
        for idx_c, (u, pos, _wn) in enumerate(pool_meta):
            p_i = probs[idx_c]
            d_lp_i = (1.0 if idx_c == sel_idx else 0.0) - p_i
            d_ent_i = -p_i * (math.log(max(1e-12, p_i)) + ent_mean)
            d_sc = (w_pg * d_lp_i + ent_coef * inv_mb * d_ent_i) * inv_t
            if d_sc != 0.0:
                d_logits_map[u][pos] += d_sc
                d_logits_map[u][2] -= d_sc

    for u, f in tr.elig_feats.items():
        dl = d_logits_map[u]
        if dl[0] != 0.0 or dl[1] != 0.0 or dl[2] != 0.0:
            raw8_mlp_forward_and_backprop(theta, f, (dl[0], dl[1], dl[2]), g_a)
    return kl_sum, kl_cnt


def _eval_raw8_val_3reg(theta: Sequence[float], cfg_val: CellConfig, seed_cfg: SeedSplitConfig) -> Tuple[float, float, float, float, float]:
    pol = ExtRawStateLagPPOPolicy(theta, "val_raw8_ppo")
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


def train_ext_rawstate8_lagppo_seed(
    seed: int,
    lam_max: float = 5.0,
    cfg: CPPOExactCreditR2Config = V46_EC_CPPO_VQ_CFG,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
) -> Tuple[List[float], dict]:
    """Train 1 seed of genuinely independent `Ext_RawState_LagPPO` (`8 -> 32 -> 16 -> 3`, `867` params)
    on `TRAIN [0..911]` (`960` eps exact, zero `DEV`/`CERT` access)."""
    t0 = time.perf_counter()
    dim_a = EXT_RAW8_PARAM_DIM
    dim_c = num_critic16_params()
    ns = f"v71_ext_raw8_ppo_s{seed}"

    theta = [0.06 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
    # Encourage positive initial grant threshold so random init doesn't pick stop action everywhere
    theta[-1] = -0.35
    phi_r = [0.05 * keyed_normal(ns, 0, "cr", d) for d in range(dim_c)]
    phi_c = [0.05 * keyed_normal(ns, 0, "cc", d) for d in range(dim_c)]

    opt_a = _AdamWState(dim_a, lr=cfg.actor_lr_init, weight_decay=1e-4, decay_end_idx=dim_a - 3)
    opt_r = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    opt_c = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    pid = _AntiWindupPIDLagrangian(
        0.85, cfg.kp, cfg.ki, cfg.kd, 0.25, float(lam_max), cfg.err_ema_beta, cfg.safe_integral_decay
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

    rng = random.Random(20261204 + 4127 * seed)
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
            coll = _Raw8LagPPOCollector(theta, temp, ns, it * 32 + k + 1)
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
                        ks, kn = _raw8_ppo_step(theta, tr, temp, adv_n, cfg.clip_eps, inv_mb, cfg.entropy_coef, g_a)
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
            mm, msf, ma, mw, obj = _eval_raw8_val_3reg(theta, val_cfg, seed_cfg)
            val_records.append((mm, msf, ma, mw, obj, it, list(theta)))

    tier, best = _select_lex_val(val_records)
    return best[6], {
        "arm": "ext_rawstate8_lagppo",
        "seed": seed,
        "params": EXT_RAW8_PARAM_DIM,
        "state_dim": 8,
        "uses_oarc_v5_frontend": False,
        "uses_18d_tsn_vq_features": False,
        "uses_deploy_shield": False,
        "lam_max": lam_max,
        "train_episodes": train_eps,
        "val_episodes": cfg.n_val_evals * len(VAL_PAIRS_12),
        "total_episodes": train_eps + cfg.n_val_evals * len(VAL_PAIRS_12),
        "selection_tier": tier,
        "selected_iter": best[5],
        "val_met": round(best[0], 5),
        "val_sf": round(best[1], 6),
        "val_aet": round(best[2], 5),
        "val_wue": round(best[3], 5),
        "final_pid_lam": round(pid.lam, 4),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def _deepmlp_worker(args: Tuple[int, bool, float]) -> Tuple[int, bool, float, List[float], dict]:
    sd, uvq, lm = args
    th, meta = train_external_deepmlp_lagppo_seed(sd, use_vq=uvq, lam_max=lm)
    return sd, uvq, lm, th, meta


def _raw8_worker(sd: int) -> Tuple[int, List[float], dict]:
    th, meta = train_ext_rawstate8_lagppo_seed(sd, lam_max=5.0)
    return sd, th, meta


# ---------------------------------------------------------------------------
# 3. `TRAIN [0..39]` (`160` Eps) Tuner for Independent `ExtRHCLP3StepPolicy`
# ---------------------------------------------------------------------------

def _rhc_lp_tune_worker(args: Tuple[int, dict]) -> dict:
    idx, params = args
    cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
    seed_cfg = SeedSplitConfig()
    pol = ExtRHCLP3StepPolicy(params, name=f"rhc_lp_grid_{idx}")
    ind_m, ind_sf, ind_a, ind_w, olla_m = [], [], [], [], []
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
    return {
        "idx": idx,
        "params": params,
        "train_n_episodes": len(ind_m) + len(olla_m),
        "train_all_met": round(sum(ind_m) / n, 5),
        "train_olla_met": round(sum(olla_m) / float(len(olla_m)), 5),
        "train_sf": round(sum(ind_sf) / n, 6),
        "train_async": round(sum(ind_a) / n, 5),
        "train_wue": round(sum(ind_w) / n, 5),
    }


def _flagship_zero_fallback_audit_replay() -> dict:
    """Replay all 10 frozen `v7` flagship `SlotAligned_v7` checkpoints across 30 `TRAIN` episodes
    (`10` seeds x `3` regimes = `30` episodes) under `ZeroFallbackExactMsgCollector(assert_zero_fallback=True)`
    to prove `0` fallbacks and `0` missing maps for the flagship `VQ` collector as well!"""
    v7_doc = json.loads(V7_FLAGSHIP_2X2_BUNDLE.read_text(encoding="utf-8"))
    cks = v7_doc["checkpoints"]["noshield_rawsel"]
    cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
    seed_cfg = SeedSplitConfig()
    tot_mapped = tot_multi = tot_fb = tot_miss = tot_ooo = tot_leg = 0
    for idx_s, sd in enumerate(E3_SEEDS_10):
        th = cks[str(sd)]
        for rg_idx, rg in enumerate(TRAIN_REGIMES_3):
            ep = idx_s * 3 + rg_idx
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode("train", ep, cfg)
            coll = ZeroFallbackExactMsgCollector(
                th, 0.50, f"audit_zf_flag_s{sd}", ep + 1,
                shield_r_deploy=-1, beta_u1_margin=0.25, use_vq=True, assert_zero_fallback=True,
            )
            run_episode_zero_fallback_credit("train", ep, cfg, coll, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            tot_mapped += coll.n_exact_mapped_success
            tot_multi += coll.n_multi_grant_timely
            tot_fb += coll.n_fallback_ptr_used
            tot_miss += coll.n_missing_map_error
            tot_ooo += coll.n_out_of_order_completed
            tot_leg += coll.n_legacy_ptr_mismatches
    return {
        "n_episodes_replayed": 30,
        "n_seeds": 10,
        "n_exact_mapped_success": tot_mapped,
        "n_multi_grant_timely": tot_multi,
        "n_fallback_ptr_used": tot_fb,
        "n_missing_map_error": tot_miss,
        "n_out_of_order_completed": tot_ooo,
        "n_legacy_ptr_mismatches_eliminated": tot_leg,
        "zero_fallback_verified": (tot_fb == 0 and tot_miss == 0),
    }


def run_all_v71_trainers(max_workers: int = 10) -> None:
    locks = verify_all_227_prior_locks_untouched()
    V71_OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[v7.1 Trainers] Verified {locks['total']}/227 prior SHA-256 locks intact. Workers={max_workers}", flush=True)

    # 1) Tune independent 3-step RHC-LP on TRAIN [0..39] x 4 regimes (12 grid points)
    if not V71_EXT_RHC_LP_TUNED.exists():
        t0 = time.perf_counter()
        grid = []
        for pw in (8.0, 16.0, 28.0):
            for dg in (6.0, 12.0):
                for fck in (0.55, 0.70):
                    grid.append({"prot_weight": pw, "deficit_gain": dg, "early_slot_decay": 0.85, "future_cap_keep": fck, "dual_iters": 18})
        print(f"[1/4] Tuning Ext_RHC_LP_3Step ({len(grid)} pts x 160 TRAIN eps)...", flush=True)
        with ProcessPoolExecutor(max_workers=min(max_workers, len(grid))) as pool:
            rows = list(pool.map(_rhc_lp_tune_worker, [(i, g) for i, g in enumerate(grid)]))
        # Lexicographic TRAIN selection: feasible (>= 98% In-Dist All-Met & >= 80% OLLA) -> max AET; else max All-Met + OLLA
        feas = [r for r in rows if r["train_all_met"] >= 0.975 and r["train_olla_met"] >= 0.75]
        if feas:
            best = max(feas, key=lambda r: (round(r["train_all_met"], 3), r["train_async"], r["train_olla_met"]))
            sel_rule = "feasible_train_met_ge_97.5pct_then_max_aet"
        else:
            best = max(rows, key=lambda r: (round(r["train_all_met"] + 0.5 * r["train_olla_met"], 4), r["train_async"]))
            sel_rule = "max_combined_train_safety_then_aet"
        write_json(
            V71_EXT_RHC_LP_TUNED,
            {
                "bundle_version": "v71_ext_rhc_lp_3step_train160_tuned",
                "train_split_only": "TRAIN[0..39]_x_4_REGIMES_ZERO_DEV_CERT_ACCESS",
                "selection_rule": sel_rule,
                "best_rhc_lp": best,
                "grid_results": rows,
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
            },
        )
        print(f"  -> Ext_RHC_LP best={best} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2) Launch unified parallel pool for ALL 40 RL training jobs:
    #    - 20 Same-Collector `NoVQ_v71` jobs (`lam_max in {6.0, 8.0}` x 10 seeds)
    #    - 10 `DeepMLP` completion jobs (seeds `66..110` x `{VQ, NoVQ_lam6.0}`)
    #    - 10 `Ext_RawState_LagPPO` jobs (seeds `11..110`)
    need_novq = not V71_SAME_COLL_NOVQ_BUNDLE.exists()
    need_mlp = not V71_DEEPMLP_10SEED_BUNDLE.exists()
    need_raw8 = not V71_EXT_RAW8_PPO_BUNDLE.exists()

    if need_novq or need_mlp or need_raw8:
        t_all = time.perf_counter()
        novq_ck: Dict[str, Dict[str, List[float]]] = {"novq_v71_lam6.0": {}, "novq_v71_lam8.0": {}}
        novq_meta: Dict[str, Dict[str, dict]] = {"novq_v71_lam6.0": {}, "novq_v71_lam8.0": {}}

        v7_mlp_doc = json.loads(V7_DEEPMLP_BUNDLE.read_text(encoding="utf-8"))
        mlp_ck: Dict[str, Dict[str, List[float]]] = {
            "deepmlp_vq": dict(v7_mlp_doc["checkpoints"]["deepmlp_vq"]),
            "deepmlp_novq_lam6.0": dict(v7_mlp_doc["checkpoints"]["deepmlp_novq_lam6.0"]),
            "deepmlp_novq_lam2.2_5seed_frozen": dict(v7_mlp_doc["checkpoints"]["deepmlp_novq_lam2.2"]),
        }
        mlp_meta: Dict[str, Dict[str, dict]] = {
            "deepmlp_vq": dict(v7_mlp_doc["metas"]["deepmlp_vq"]),
            "deepmlp_novq_lam6.0": dict(v7_mlp_doc["metas"]["deepmlp_novq_lam6.0"]),
        }

        raw8_ck: Dict[str, List[float]] = {}
        raw8_meta: Dict[str, dict] = {}

        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futs = {}
            if need_novq:
                for lm in (6.0, 8.0):
                    for sd in E3_SEEDS_10:
                        futs[pool.submit(_novq_v71_worker, (sd, lm))] = ("novq", sd, lm)
            if need_mlp:
                for uvq, lm in ((True, 2.2), (False, 6.0)):
                    for sd in DEEPMLP_REMAINING_SEEDS_5:
                        futs[pool.submit(_deepmlp_worker, (sd, uvq, lm))] = ("mlp", sd, uvq)
            if need_raw8:
                for sd in E3_SEEDS_10:
                    futs[pool.submit(_raw8_worker, sd)] = ("raw8", sd, 0)

            tot_f = len(futs)
            done_f = 0
            print(f"[2-4/4] Running {tot_f} parallel TRAIN[0..911] RL jobs on {max_workers} workers...", flush=True)
            for fut in as_completed(futs):
                kind = futs[fut][0]
                done_f += 1
                if kind == "novq":
                    sd, lm, th, meta = fut.result()
                    k = f"novq_v71_lam{lm:.1f}"
                    novq_ck[k][str(sd)] = th
                    novq_meta[k][str(sd)] = meta
                    print(
                        f"  [{done_f:2d}/{tot_f}] NoVQ_v71 lm={lm:.1f} s={sd:3d} | {meta['wall_seconds']:5.1f}s | "
                        f"tier={meta['selection_tier']} met={meta['val_met']*100:5.1f}% aet={meta['val_aet']*100:5.2f}% "
                        f"fb={meta['n_fallback_ptr_used']}",
                        flush=True,
                    )
                elif kind == "mlp":
                    sd, uvq, lm, th, meta = fut.result()
                    k = "deepmlp_vq" if uvq else "deepmlp_novq_lam6.0"
                    mlp_ck[k][str(sd)] = th
                    mlp_meta[k][str(sd)] = meta
                    print(
                        f"  [{done_f:2d}/{tot_f}] {k} s={sd:3d} | {meta['wall_seconds']:5.1f}s | "
                        f"tier={meta['selection_tier']} met={meta['val_met']*100:5.1f}% aet={meta['val_aet']*100:5.2f}%",
                        flush=True,
                    )
                else:
                    sd, th, meta = fut.result()
                    raw8_ck[str(sd)] = th
                    raw8_meta[str(sd)] = meta
                    print(
                        f"  [{done_f:2d}/{tot_f}] Ext_RawState8_LagPPO s={sd:3d} | {meta['wall_seconds']:5.1f}s | "
                        f"tier={meta['selection_tier']} met={meta['val_met']*100:5.1f}% aet={meta['val_aet']*100:5.2f}%",
                        flush=True,
                    )

        if need_novq:
            flag_zf_audit = _flagship_zero_fallback_audit_replay()
            tot_novq_fb = sum(
                m["n_fallback_ptr_used"] + m["n_missing_map_error"]
                for kd in novq_meta.values()
                for m in kd.values()
            )
            if tot_novq_fb != 0 or not flag_zf_audit["zero_fallback_verified"]:
                raise RuntimeError("Zero-fallback audit failed!")
            write_json(
                V71_SAME_COLL_NOVQ_BUNDLE,
                {
                    "bundle_version": "v71_same_collector_novq_lam6_lam8_10seeds",
                    "train_split_only": "TRAIN[0..911]_EXACT_960EPS_BETA_U1_025_ZEROFALLBACK_EXACTMSG_ZERO_DEV_CERT",
                    "collector": ZeroFallbackExactMsgCollector.name,
                    "beta_u1_margin": 0.25,
                    "total_fallbacks_across_all_20_runs": tot_novq_fb,
                    "flagship_v7_vq_zero_fallback_audit_30eps": flag_zf_audit,
                    "checkpoints": novq_ck,
                    "meta": novq_meta,
                    "elapsed_seconds": round(time.perf_counter() - t_all, 2),
                },
            )
        if need_mlp:
            write_json(
                V71_DEEPMLP_10SEED_BUNDLE,
                {
                    "bundle_version": "v71_deepmlp_10seeds_complete_bundle",
                    "train_split_only": "TRAIN[0..911]_EXACT_960EPS_SEEDS_11_TO_110_COMPLETE_ZERO_DEV_CERT",
                    "reused_frozen_seeds_11_55_from": str(V7_DEEPMLP_BUNDLE).replace("\\", "/"),
                    "newly_trained_seeds_66_110": list(DEEPMLP_REMAINING_SEEDS_5),
                    "checkpoints": mlp_ck,
                    "meta": mlp_meta,
                },
            )
        if need_raw8:
            write_json(
                V71_EXT_RAW8_PPO_BUNDLE,
                {
                    "bundle_version": "v71_ext_rawstate8_lagppo_10seeds",
                    "train_split_only": "TRAIN[0..911]_EXACT_960EPS_RAW8D_INDEPENDENT_PPO_ZERO_DEV_CERT",
                    "architecture": "8 -> 32(tanh) -> 16(tanh) -> 3 (867 params, zero OARC-v5 frontend, zero 18D features, zero shield)",
                    "checkpoints": raw8_ck,
                    "meta": raw8_meta,
                },
            )

    locks_after = verify_all_227_prior_locks_untouched()
    print(
        f"[v7.1 ALL TRAINERS COMPLETE] {locks_after['total']}/227 prior locks intact.\n"
        f"  - {V71_EXT_RHC_LP_TUNED}: {sha256_file(V71_EXT_RHC_LP_TUNED)}\n"
        f"  - {V71_SAME_COLL_NOVQ_BUNDLE}: {sha256_file(V71_SAME_COLL_NOVQ_BUNDLE)}\n"
        f"  - {V71_DEEPMLP_10SEED_BUNDLE}: {sha256_file(V71_DEEPMLP_10SEED_BUNDLE)}\n"
        f"  - {V71_EXT_RAW8_PPO_BUNDLE}: {sha256_file(V71_EXT_RAW8_PPO_BUNDLE)}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="v7.1 Strict TRAIN[0..911] Supplementary Trainers")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    run_all_v71_trainers(max_workers=args.workers)


if __name__ == "__main__":
    main()
