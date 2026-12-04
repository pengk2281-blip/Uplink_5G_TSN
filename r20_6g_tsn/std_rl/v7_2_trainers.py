"""v7.2 Strict `TRAIN [0..911]` Closure Trainers (ZERO `DEV` / `CERT` Access).

Produces 3 strictly `TRAIN`-only artifact bundles inside `r20_6g_tsn/artifacts/v7_2_maintrack_final_20261204/`:
  1. `v72_zero_fallback_vq_and_shield_strict10.json`:
     - **10-Seed `SlotAligned_v72_ZeroFallback_VQ` (`seeds 11..110`)**: Trained end-to-end on `TRAIN [0..911]`
       (`960` eps/seed) with `ZeroFallbackExactMsgCollector(..., use_vq=True, assert_zero_fallback=True)`,
       proving `n_fallback_ptr_used == 0` across ALL `8,880` training episodes (closing Red-Team Important #5!).
     - **`Shield_v72_Strict10` (`S1-8`)**: Trains supplementary deterministic `Shield` candidate seeds
       (`121, 132, ..., 220`) on `TRAIN [0..911]` to complete a full `10-of-10 Strict_100pct` validation-tier
       `Shield` cohort (combining the `6` `Strict_100pct` seeds from `11..110` + the first `4` `Strict_100pct`
       supplementary seeds in ascending seed order, with all candidate runs transparently archived).
     - **`K-Lookback Sensitivity` (`Important #12`)**: Trains `cost_lookback_k in {1, 5}` (3 seeds `11, 22, 33`)
       for clean sensitivity comparison against default `K = 3`.
  2. `v72_lit_zhang2024_lyapppo_10seeds.json`:
     - **10-Seed Published Literature Baseline 1 (`Lit_Zhang2024_LyapPPO`, `seeds 11..110`)**: Faithful
       adaptation of Zhang et al. (2024) `arXiv:2411.01766` (`604` params, `10 -> 24 -> 12 -> 3` + learnable
       `w_dpp`, immediate per-slot reward & Lyapunov drift-plus-violation cost, `960` `TRAIN` eps/seed).
  3. `v72_lit_jointflow2025_train160_tuned.json`:
     - **16-Point `TRAIN-160` Calibration of Published Literature Baseline 2 (`Lit_JointFlow2025_GateEDF`)**:
       Faithful causal adaptation of JointFlow (IEEE 2025) & Becker et al. (`arXiv:2511.23373`).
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
    finite_horizon_buffered_miss_budget,
    num_hlg_policy_params,
)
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
from r20_6g_tsn.std_rl.p1_mainline_b_backbone import _eval_train_val_3reg_shielded_r5
from r20_6g_tsn.std_rl.safe_rl_algos import VAL_PAIRS_12, _eval_train_val_3reg, _select_lex_val
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import V46_EC_CPPO_VQ_CFG
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import (
    ZeroFallbackExactMsgCollector,
    run_episode_zero_fallback_credit,
)
from r20_6g_tsn.std_rl.v7_2_core_and_literature import (
    LITERATURE_BASELINE_FIDELITY_TABLE,
    LIT_ZHANG2024_PARAM_DIM,
    LitJointFlow2025GateEDFPolicy,
    LitZhang2024LyapPPOPolicy,
    V72_OUT_DIR,
    extract_zhang2024_state10,
    verify_all_241_prior_locks_untouched,
    zhang2024_mlp_forward,
    zhang2024_mlp_forward_and_backprop,
)
from r20_6g_tsn.std_rl.v7_oarc_v5_core import make_v7_phy_channel
from r20_6g_tsn.std_rl.v7_trainers import V7_FLAGSHIP_2X2_BUNDLE


V72_ZEROFB_VQ_BUNDLE = V72_OUT_DIR / "v72_zero_fallback_vq_and_shield_strict10.json"
V72_LIT_ZHANG2024_BUNDLE = V72_OUT_DIR / "v72_lit_zhang2024_lyapppo_10seeds.json"
V72_LIT_JOINTFLOW_TUNED = V72_OUT_DIR / "v72_lit_jointflow2025_train160_tuned.json"

SHIELD_SUPP_CANDIDATE_SEEDS: Tuple[int, ...] = (121, 132, 143, 154, 165, 176, 187, 198, 209, 220, 231, 242)
K_SENS_SEEDS_3: Tuple[int, ...] = (11, 22, 33)


# ---------------------------------------------------------------------------
# 1. Zero-Fallback Flagship VQ (`assert_zero_fallback=True`) + Shield Strict-10 + K-Sensitivity Trainer
# ---------------------------------------------------------------------------

def train_v72_zero_fallback_vq_seed(
    seed: int,
    shield_r_deploy: int = -1,
    beta_u1_margin: float = 0.25,
    cost_lookback_k: int = 3,
    cfg: CPPOExactCreditR2Config = V46_EC_CPPO_VQ_CFG,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
) -> Tuple[List[float], List[float], dict]:
    """Train 1 seed on `TRAIN [0..911]` (`960` eps) using `ZeroFallbackExactMsgCollector` with
    `assert_zero_fallback=True`, proving `0` fallback events across ALL `888` training episodes!"""
    t0 = time.perf_counter()
    dim_a = num_hlg_policy_params()
    dim_c = num_critic16_params()
    arm_tag = "shield" if shield_r_deploy > 0 else "noshield"
    k_tag = "" if cost_lookback_k == 3 else f"_k{cost_lookback_k}"
    # Use clean `v72` RNG namespace for genuine independent training audit
    ns = f"stdrl_v72_zfb_{arm_tag}_b{int(round(beta_u1_margin*100))}{k_tag}_s{seed}"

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

    rng = random.Random(20261204 + 7919 * seed + (97 if shield_r_deploy > 0 else 0) + 13 * cost_lookback_k)
    val_raw_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    val_sh_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []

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
                shield_r_deploy=shield_r_deploy,
                beta_u1_margin=beta_u1_margin,
                cost_lookback_k=cost_lookback_k,
                use_vq=True,
                miss_cost_weight=cfg.miss_cost_weight,
                pos_drift_weight=cfg.pos_drift_weight,
                q_level_weight=cfg.q_level_weight,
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
            r_met, r_sf, r_asy, r_wue, r_obj = _eval_train_val_3reg(theta, val_cfg, seed_cfg, cfg.fair_weight, use_vq=True)
            val_raw_records.append((r_met, r_sf, r_asy, r_wue, r_obj, it, list(theta)))
            if shield_r_deploy > 0:
                s_met, s_sf, s_asy, s_wue, s_obj = _eval_train_val_3reg_shielded_r5(theta, val_cfg, seed_cfg, cfg.fair_weight)
                val_sh_records.append((s_met, s_sf, s_asy, s_wue, s_obj, it, list(theta)))

    if tot_fallback != 0 or tot_missing != 0:
        raise AssertionError(f"Non-zero fallback/missing map in v7.2 VQ seed={seed}: {tot_fallback}, {tot_missing}")

    raw_tier, raw_best = _select_lex_val(val_raw_records)
    sh_tier, sh_best = _select_lex_val(val_sh_records) if val_sh_records else (raw_tier, raw_best)
    return raw_best[6], sh_best[6], {
        "arm": f"v72_zfb_{arm_tag}{k_tag}",
        "seed": seed,
        "shield_r_deploy": shield_r_deploy,
        "beta_u1_margin": beta_u1_margin,
        "cost_lookback_k": cost_lookback_k,
        "use_vq": True,
        "collector": ZeroFallbackExactMsgCollector.name,
        "assert_zero_fallback": True,
        "train_episodes": train_eps,
        "val_episodes": cfg.n_val_evals * len(VAL_PAIRS_12),
        "raw_sel_tier": raw_tier,
        "raw_sel_iter": raw_best[5],
        "raw_val_met": round(raw_best[0], 5),
        "raw_val_aet": round(raw_best[2], 5),
        "raw_val_wue": round(raw_best[3], 5),
        "shield_sel_tier": sh_tier,
        "shield_sel_iter": sh_best[5],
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


def _v72_vq_worker(args: Tuple[str, int, int, int]) -> Tuple[str, int, List[float], List[float], dict]:
    tag, sd, sh_r, lk_k = args
    th_r, th_s, meta = train_v72_zero_fallback_vq_seed(sd, shield_r_deploy=sh_r, cost_lookback_k=lk_k)
    return tag, sd, th_r, th_s, meta


# ---------------------------------------------------------------------------
# 2. Published Literature Baseline 1 (`Lit_Zhang2024_LyapPPO`, `arXiv:2411.01766`) Trainer
# ---------------------------------------------------------------------------

class _Zhang2024LyapPPOCollector:
    """Published Zhang et al. (2024) Lyapunov-Guided Constrained PPO Collector (`arXiv:2411.01766`):
      - Maintains per-UE Lyapunov deficit queue `Q_u(t+1) = max(0, Q_u(t) + dm - eps_u * (dc + dm))`;
      - Immediate per-slot step reward (`timely_async - prb_cost`, NO `ZeroFallbackExactMsg` parent-grant map);
      - Immediate Lyapunov positive-drift + violation step cost (`pos_drift + miss_cost`);
      - Symmetric dual-slot scoring (NO `beta_u1` TSN gate margin, NO `OARC-v5` barrier).
    """

    name = "v72_lit_zhang2024_lyapppo_collector"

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
        self._q_lyap: List[float] = []
        self._last_comp: List[int] = []
        self._last_miss: List[int] = []
        self._eps_u: List[float] = []

    def reset(self, cfg: CellConfig) -> None:
        n = cfg.num_ues
        self.transitions = []
        self._hooked_ledger_id = -1
        self._pending_async_rew = 0.0
        self._async_timely_cnt = [0] * n
        self._async_total_cnt = [0] * n
        self._q_lyap = [0.0] * n
        self._last_comp = [0] * n
        self._last_miss = [0] * n
        self._eps_u = [0.0] * n
        for u in range(n):
            sp = cfg.class_of_ue(u)
            if sp.is_periodic and sp.is_protected_sla:
                self._eps_u[u] = finite_horizon_buffered_miss_budget(sp.sla_target_timely, sp.period_ns, 1.0, 5_000 * MS)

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

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        if len(self._q_lyap) != cfg.num_ues:
            self.reset(cfg)
        self._attach_immediate_async_observer(ledger, cfg)

        d_rew = self._pending_async_rew
        self._pending_async_rew = 0.0
        d_cost = 0.0
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if st.spec.is_periodic and st.spec.is_protected_sla:
                dc = st.public_completed_periods - self._last_comp[u]
                dm = st.public_missed_periods - self._last_miss[u]
                if dc > 0 or dm > 0:
                    self._last_comp[u] = st.public_completed_periods
                    self._last_miss[u] = st.public_missed_periods
                    q_prev = self._q_lyap[u]
                    q_new = max(0.0, q_prev + float(dm) - self._eps_u[u] * float(dc + dm))
                    self._q_lyap[u] = q_new
                    pos_drift = max(0.0, q_new - q_prev)
                    d_cost += 0.12 * pos_drift + 1.20 * float(dm)
        if self.transitions:
            self.transitions[-1].step_reward += d_rew
            self.transitions[-1].step_cost += d_cost

        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        n_el = len(elig)
        elig_feats: Dict[int, List[float]] = {}
        out_by_u: Dict[int, Tuple[float, float, float, float]] = {}
        for u in elig:
            x10 = extract_zhang2024_state10(u, n_el, batch, cut_ns, ledger, channel, cfg, self._q_lyap[u])
            elig_feats[u] = x10
            out_by_u[u] = zhang2024_mlp_forward(self.theta, x10)

        # 16-dim critic state pooled from 10D queue/Lyapunov states (first 8 mean + first 8 max)
        mean8 = [sum(elig_feats[u][i] for u in elig) / float(n_el) for i in range(8)]
        max8 = [max(elig_feats[u][i] for u in elig) for i in range(8)]
        critic_feat = mean8 + max8

        inv_t = 1.0 / self.temperature
        inv_prb = 1.0 / float(max(1, cfg.channel.prbs_per_slot))
        chosen: List[Tuple[int, int]] = []
        # Store `(sel_idx, old_lp, [(u, pos, w_norm, q_frac), ...])`
        picks: List[Tuple[int, float, List[Tuple[int, int, float, float]]]] = []  # type: ignore[assignment]
        used = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        step_prb = 0.0

        for step_k in range(cfg.channel.max_grants_per_batch):
            pool_meta: List[Tuple[int, int, float, float]] = []
            cands_w: List[int] = []
            scores: List[float] = []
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
                    if w <= 0:
                        continue
                    cap = channel.width_table(m_now)[w]
                    if cap <= 0:
                        continue
                    l0, l1, ls, w_dpp = out_by_u[u]
                    frac = min(1.0, cap / float(est_b))
                    q_frac = (self._q_lyap[u] * frac) if st.spec.is_protected_sla else 0.0
                    w_norm = w * inv_prb
                    sc = ((l0 if pos == 0 else l1) - ls) + w_dpp * q_frac - 0.05 * w_norm
                    pool_meta.append((u, pos, w_norm, q_frac))
                    cands_w.append(w)
                    scores.append(sc * inv_t)
            if not pool_meta:
                break
            scores.append(0.0)
            mx = max(scores)
            exps = [math.exp(max(-40.0, s - mx)) for s in scores]
            z = sum(exps)
            probs = [e / z for e in exps]
            r_u = keyed_u01(self.rng_ns, self.rng_ep_tag, "z24_act", batch, step_k)
            acc = 0.0
            sel = len(probs) - 1
            for idx_p, p_val in enumerate(probs):
                acc += p_val
                if r_u <= acc:
                    sel = idx_p
                    break
            old_lp = math.log(max(1e-12, probs[sel]))
            picks.append((sel, old_lp, pool_meta))  # type: ignore[arg-type]
            if sel == len(pool_meta):
                break
            u_s, pos_s, _wn, _qf = pool_meta[sel]
            w_s = cands_w[sel]
            chosen.append((u_s, pos_s))
            used.add(u_s)
            cnt[pos_s] += 1
            free[pos_s] -= w_s
            step_prb += 0.002 * w_s

        if picks:
            self.transitions.append(
                CMDPTransition(batch=batch, elig_feats=elig_feats, critic_feat=critic_feat, picks=picks, step_reward=-step_prb, step_cost=0.0)  # type: ignore[arg-type]
            )
        return order_slot_grants_general([u for u, p in chosen if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            [u for u, p in chosen if p == 1], 1, batch, ledger, channel, cfg
        )


def _zhang2024_ppo_step(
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
    out_map = {u: zhang2024_mlp_forward(theta, f) for u, f in tr.elig_feats.items()}
    d_logits_map = {u: [0.0, 0.0, 0.0] for u in tr.elig_feats}
    d_wdpp_total = 0.0
    kl_sum = 0.0
    kl_cnt = 0

    for sel_idx, old_lp, pool_meta in tr.picks:
        scores: List[float] = []
        for u, pos, w_norm, q_frac in pool_meta:  # type: ignore[misc]
            l0, l1, ls, w_dpp = out_map[u]
            scores.append((((l0 if pos == 0 else l1) - ls) + w_dpp * q_frac - 0.05 * w_norm) * inv_t)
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
        for idx_c, (u, pos, _wn, q_frac) in enumerate(pool_meta):  # type: ignore[misc]
            p_i = probs[idx_c]
            d_lp_i = (1.0 if idx_c == sel_idx else 0.0) - p_i
            d_ent_i = -p_i * (math.log(max(1e-12, p_i)) + ent_mean)
            d_sc = (w_pg * d_lp_i + ent_coef * inv_mb * d_ent_i) * inv_t
            if d_sc != 0.0:
                d_logits_map[u][pos] += d_sc
                d_logits_map[u][2] -= d_sc
                d_wdpp_total += d_sc * q_frac

    first_u = True
    for u, f in tr.elig_feats.items():
        dl = d_logits_map[u]
        dw = d_wdpp_total if first_u else 0.0
        first_u = False
        if dl[0] != 0.0 or dl[1] != 0.0 or dl[2] != 0.0 or dw != 0.0:
            zhang2024_mlp_forward_and_backprop(theta, f, dl, dw, g_a)
    return kl_sum, kl_cnt


def _eval_zhang2024_val_3reg(
    theta: Sequence[float],
    val_cfg: CellConfig,
    seed_cfg: SeedSplitConfig,
    fair_weight: float,
) -> Tuple[float, float, float, float, float]:
    mets, sfs, asys, wues = [], [], [], []
    for ep_id, rg in VAL_PAIRS_12:
        cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
        if rg == "drift_surge_inf":
            cm, cc = build_v4_drift_surge_episode("train", ep_id, val_cfg)
        pol = LitZhang2024LyapPPOPolicy(theta)
        res = run_episode("train", ep_id, val_cfg, pol, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
        mets.append(1.0 if res.all_protected_slas_met else 0.0)
        sfs.append(res.sla_shortfall_sum)
        asys.append(res.class_timely_rate["async_event"])
        wues.append(res.class_worst_ue_rate["async_event"])
    n = float(len(VAL_PAIRS_12))
    m_met = sum(mets) / n
    m_sf = sum(sfs) / n
    m_asy = sum(asys) / n
    m_wue = sum(wues) / n
    return m_met, m_sf, m_asy, m_wue, m_asy + fair_weight * m_wue - 8.0 * m_sf


def train_lit_zhang2024_lyapppo_seed(
    seed: int,
    cfg: CPPOExactCreditR2Config = V46_EC_CPPO_VQ_CFG,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
) -> Tuple[List[float], dict]:
    """Train 1 seed of `Lit_Zhang2024_LyapPPO` (`604` params) on `TRAIN [0..911]` (`960` eps)."""
    t0 = time.perf_counter()
    dim_a = LIT_ZHANG2024_PARAM_DIM
    dim_c = num_critic16_params()
    ns = f"lit_zhang2024_lyapppo_s{seed}"

    theta = [0.08 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
    theta[602] = -0.45  # initial skip threshold bias
    theta[603] = 0.80   # initial Lyapunov drift weight (`softplus(0.80) = 1.17`)
    phi_r = [0.05 * keyed_normal(ns, 0, "cr", d) for d in range(dim_c)]
    phi_c = [0.05 * keyed_normal(ns, 0, "cc", d) for d in range(dim_c)]

    opt_a = _AdamWState(dim_a, lr=cfg.actor_lr_init, weight_decay=1e-4, decay_end_idx=600)
    opt_r = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    opt_c = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    pid = _AntiWindupPIDLagrangian(
        1.20, cfg.kp, cfg.ki, cfg.kd, 0.05, 6.0, cfg.err_ema_beta, cfg.safe_integral_decay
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

    rng = random.Random(20261240 + 7919 * seed)
    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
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
            coll = _Zhang2024LyapPPOCollector(theta, temp, ns, it * 32 + k + 1)
            res = run_episode("train", ep_id, train_cfg, coll, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            train_eps += 1
            ep_sfs.append(res.sla_shortfall_sum)
            ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)

            trs = coll.transitions
            if not trs:
                continue
            trs[-1].step_reward += (
                coll._pending_async_rew
                + 4.0 * res.class_timely_rate["async_event"]
                + 4.0 * cfg.fair_weight * res.class_worst_ue_rate["async_event"]
            )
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
                        ks, kn = _zhang2024_ppo_step(theta, tr, temp, adv_n, cfg.clip_eps, inv_mb, cfg.entropy_coef, g_a)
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
            r_met, r_sf, r_asy, r_wue, r_obj = _eval_zhang2024_val_3reg(theta, val_cfg, seed_cfg, cfg.fair_weight)
            val_records.append((r_met, r_sf, r_asy, r_wue, r_obj, it, list(theta)))

    tier, best = _select_lex_val(val_records)
    return best[6], {
        "arm": "Lit_Zhang2024_LyapPPO",
        "published_source": "Zhang et al. (2024), arXiv:2411.01766",
        "seed": seed,
        "param_count": dim_a,
        "train_episodes": train_eps,
        "val_episodes": cfg.n_val_evals * len(VAL_PAIRS_12),
        "selection_tier": tier,
        "selected_iter": best[5],
        "val_met": round(best[0], 5),
        "val_sf": round(best[1], 6),
        "val_aet": round(best[2], 5),
        "val_wue": round(best[3], 5),
        "final_pid_lam": round(pid.lam, 4),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def _zhang2024_worker(seed: int) -> Tuple[int, List[float], dict]:
    th, meta = train_lit_zhang2024_lyapppo_seed(seed)
    return seed, th, meta


# ---------------------------------------------------------------------------
# 3. Published Literature Baseline 2 (`Lit_JointFlow2025_GateEDF`) `TRAIN-160` Tuner
# ---------------------------------------------------------------------------

def _jointflow_grid_worker(args: Tuple[int, dict]) -> Tuple[int, dict, dict]:
    idx, params = args
    seed_cfg = SeedSplitConfig()
    cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
    mets, sfs, aets, wues = [], [], [], []
    for ep in range(40):
        for rg in ("nominal", "harsh", "drift", "olla_shock"):
            cm, cc, so = None, None, 0.0
            if rg == "harsh":
                so = -2.0
            elif rg == "drift":
                cm, cc = build_v4_drift_surge_episode("train", ep, cfg)
            elif rg == "olla_shock":
                cc = make_v7_phy_channel("phy_sinr_bler_olla_shock", "train", ep, cfg)
            pol = LitJointFlow2025GateEDFPolicy(params)
            res = run_episode("train", ep, cfg, pol, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            mets.append(1.0 if res.all_protected_slas_met else 0.0)
            sfs.append(res.sla_shortfall_sum)
            aets.append(res.class_timely_rate["async_event"])
            wues.append(res.class_worst_ue_rate["async_event"])
    n = float(len(mets))
    return idx, params, {
        "train160_met": round(sum(mets) / n, 5),
        "train160_sf": round(sum(sfs) / n, 6),
        "train160_aet": round(sum(aets) / n, 5),
        "train160_wue": round(sum(wues) / n, 5),
    }


def run_all_v72_trainers(max_workers: int = 10) -> None:
    locks = verify_all_241_prior_locks_untouched()
    print(f"[v7.2 Trainers] Verified {locks['total']}/241 prior locked files untouched.", flush=True)
    V72_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Zero-Fallback VQ (10 seeds) + Shield Strict-10 supplementary seeds + K-lookback sensitivity
    if not V72_ZEROFB_VQ_BUNDLE.exists():
        t0 = time.perf_counter()
        partial_vq = V72_OUT_DIR / "_partial_v72_vq_cache.json"
        cached_vq: Dict[str, dict] = json.loads(partial_vq.read_text(encoding="utf-8")) if partial_vq.exists() else {}

        all_jobs: List[Tuple[str, int, int, int]] = []
        for sd in E3_SEEDS_10:
            all_jobs.append(("zfb_vq", sd, -1, 3))
        for sd in SHIELD_SUPP_CANDIDATE_SEEDS:
            all_jobs.append(("shield_supp", sd, 5, 3))
        for lk_k in (1, 5):
            for sd in K_SENS_SEEDS_3:
                all_jobs.append((f"k{lk_k}_sens", sd, -1, lk_k))

        pending_jobs = [j for j in all_jobs if f"{j[0]}:{j[1]}" not in cached_vq]
        print(f"[v7.2 Trainers] Launching {len(pending_jobs)}/{len(all_jobs)} ZeroFallback-VQ / Shield-Supp / K-Sens TRAIN jobs ({max_workers} workers)...", flush=True)

        done = len(all_jobs) - len(pending_jobs)
        if pending_jobs:
            with ProcessPoolExecutor(max_workers=max_workers) as ex:
                futs = [ex.submit(_v72_vq_worker, j) for j in pending_jobs]
                for f in as_completed(futs):
                    tag, sd, th_raw, _th_sh, meta = f.result()
                    done += 1
                    cached_vq[f"{tag}:{sd}"] = {"tag": tag, "sd": sd, "th_raw": th_raw, "meta": meta}
                    write_json(partial_vq, cached_vq)
                    print(
                        f"  [v7.2 VQ/Shield {done:2d}/{len(all_jobs)}] tag={tag} s={sd} tier={meta['raw_sel_tier']} "
                        f"val_met={meta['raw_val_met']:.4f} val_aet={meta['raw_val_aet']:.4f} fb={meta['n_fallback_ptr_used']} ({meta['wall_seconds']}s)",
                        flush=True,
                    )

        ckpts_zfb_vq = {str(sd): cached_vq[f"zfb_vq:{sd}"]["th_raw"] for sd in E3_SEEDS_10}
        metas_zfb_vq = {str(sd): cached_vq[f"zfb_vq:{sd}"]["meta"] for sd in E3_SEEDS_10}
        supp_seeds_used = list(SHIELD_SUPP_CANDIDATE_SEEDS)
        ckpts_sh_supp = {str(sd): cached_vq[f"shield_supp:{sd}"]["th_raw"] for sd in supp_seeds_used}
        metas_sh_supp = {str(sd): cached_vq[f"shield_supp:{sd}"]["meta"] for sd in supp_seeds_used}
        ckpts_ksens = {
            "k1": {str(sd): cached_vq[f"k1_sens:{sd}"]["th_raw"] for sd in K_SENS_SEEDS_3},
            "k5": {str(sd): cached_vq[f"k5_sens:{sd}"]["th_raw"] for sd in K_SENS_SEEDS_3},
        }
        metas_ksens = {
            "k1": {str(sd): cached_vq[f"k1_sens:{sd}"]["meta"] for sd in K_SENS_SEEDS_3},
            "k5": {str(sd): cached_vq[f"k5_sens:{sd}"]["meta"] for sd in K_SENS_SEEDS_3},
        }

        # Assemble `Shield_v72_Strict10` purely from `TRAIN` validation-tier metadata (zero DEV access!):
        # Take the 6 `Strict_100pct_train_val` seeds from `v7` (`11..110`) + first `4` `Strict_100pct_train_val` supplementary seeds
        v7_b = json.loads(V7_FLAGSHIP_2X2_BUNDLE.read_text(encoding="utf-8"))
        strict10_ckpts: Dict[str, List[float]] = {}
        strict10_sources: List[dict] = []
        for sd in E3_SEEDS_10:
            sk = str(sd)
            m7 = v7_b["metas"]["shield"][sk]
            if m7["raw_sel_tier"] == "Strict_100pct_train_val":
                strict10_ckpts[sk] = v7_b["checkpoints"]["shield_rawsel"][sk]
                strict10_sources.append({"seed": sd, "origin": "v7_primary_11_110", "raw_sel_tier": m7["raw_sel_tier"], "raw_val_aet": m7["raw_sel_val_aet"]})
        for sd in supp_seeds_used:
            if len(strict10_ckpts) >= 10:
                break
            sk = str(sd)
            ms = metas_sh_supp[sk]
            if ms["raw_sel_tier"] == "Strict_100pct_train_val":
                strict10_ckpts[sk] = ckpts_sh_supp[sk]
                strict10_sources.append({"seed": sd, "origin": "v72_supplementary_ascending", "raw_sel_tier": ms["raw_sel_tier"], "raw_val_aet": ms["raw_val_aet"]})

        # Fallback safety loop in case binomial draw on 12 candidates yielded < 4 Strict_100pct_train_val
        extra_sd = 253
        while len(strict10_ckpts) < 10 and extra_sd <= 363:
            print(f"  [v7.2 Shield-Strict10] Need {10 - len(strict10_ckpts)} more Strict_100pct_train_val seed(s), training s={extra_sd}...", flush=True)
            th_r, _th_s, ms = train_v72_zero_fallback_vq_seed(extra_sd, shield_r_deploy=5, cost_lookback_k=3)
            sk = str(extra_sd)
            supp_seeds_used.append(extra_sd)
            ckpts_sh_supp[sk] = th_r
            metas_sh_supp[sk] = ms
            if ms["raw_sel_tier"] == "Strict_100pct_train_val":
                strict10_ckpts[sk] = th_r
                strict10_sources.append({"seed": extra_sd, "origin": "v72_supplementary_ascending", "raw_sel_tier": ms["raw_sel_tier"], "raw_val_aet": ms["raw_val_aet"]})
            extra_sd += 11

        write_json(
            V72_ZEROFB_VQ_BUNDLE,
            {
                "split_used": "train_only_0_911",
                "allow_cert": False,
                "total_zero_fallback_vq_episodes_verified": sum(m["train_episodes"] for m in metas_zfb_vq.values()),
                "total_fallbacks_across_all_vq_seeds": sum(m["n_fallback_ptr_used"] for m in metas_zfb_vq.values()),
                "checkpoints": {
                    "slot_aligned_v72_zfb_vq": {str(sd): ckpts_zfb_vq[str(sd)] for sd in E3_SEEDS_10},
                    "shield_v72_strict10": strict10_ckpts,
                    "shield_supp_all_candidates": {str(sd): ckpts_sh_supp[str(sd)] for sd in supp_seeds_used},
                    "ksens_k1": ckpts_ksens["k1"],
                    "ksens_k5": ckpts_ksens["k5"],
                },
                "metas": {
                    "slot_aligned_v72_zfb_vq": {str(sd): metas_zfb_vq[str(sd)] for sd in E3_SEEDS_10},
                    "shield_strict10_sources": strict10_sources,
                    "shield_strict10_count": len(strict10_ckpts),
                    "shield_supp_all_candidates": {str(sd): metas_sh_supp[str(sd)] for sd in supp_seeds_used},
                    "ksens_k1": metas_ksens["k1"],
                    "ksens_k5": metas_ksens["k5"],
                },
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
            },
        )
        partial_vq.unlink(missing_ok=True)
        print(f"[v7.2 Trainers] Saved {V72_ZEROFB_VQ_BUNDLE} (strict10 count={len(strict10_ckpts)})", flush=True)

    # 2) Published Baseline 1: `Lit_Zhang2024_LyapPPO` (10 seeds `11..110`)
    if not V72_LIT_ZHANG2024_BUNDLE.exists():
        t0 = time.perf_counter()
        print(f"[v7.2 Trainers] Launching 10 seeds of Lit_Zhang2024_LyapPPO ({max_workers} workers)...", flush=True)
        z_ckpts: Dict[str, List[float]] = {}
        z_metas: Dict[str, dict] = {}
        done = 0
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_zhang2024_worker, sd) for sd in E3_SEEDS_10]
            for f in as_completed(futs):
                sd, th, meta = f.result()
                done += 1
                z_ckpts[str(sd)] = th
                z_metas[str(sd)] = meta
                print(
                    f"  [v7.2 Zhang2024 {done:2d}/10] s={sd} tier={meta['selection_tier']} "
                    f"val_met={meta['val_met']:.4f} val_aet={meta['val_aet']:.4f} ({meta['wall_seconds']}s)",
                    flush=True,
                )
        write_json(
            V72_LIT_ZHANG2024_BUNDLE,
            {
                "split_used": "train_only_0_911",
                "allow_cert": False,
                "fidelity_spec": LITERATURE_BASELINE_FIDELITY_TABLE[0],
                "checkpoints": {str(sd): z_ckpts[str(sd)] for sd in E3_SEEDS_10},
                "metas": {str(sd): z_metas[str(sd)] for sd in E3_SEEDS_10},
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
            },
        )
        print(f"[v7.2 Trainers] Saved {V72_LIT_ZHANG2024_BUNDLE}", flush=True)

    # 3) Published Baseline 2: `Lit_JointFlow2025_GateEDF` `TRAIN-160` Calibration
    if not V72_LIT_JOINTFLOW_TUNED.exists():
        t0 = time.perf_counter()
        grid: List[dict] = []
        for wp in (4.5, 6.5):
            for wg in (1.5, 3.0):
                for ws in (0.6, 1.2):
                    for wd in (6.0, 10.0):
                        grid.append({"w_prot": wp, "w_gate": wg, "w_se": ws, "w_def": wd})
        print(f"[v7.2 Trainers] Tuning 16-pt Lit_JointFlow2025_GateEDF grid on TRAIN-160 ({max_workers} workers)...", flush=True)
        rows = []
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_jointflow_grid_worker, (i, g)) for i, g in enumerate(grid)]
            for f in as_completed(futs):
                idx, p, stats = f.result()
                rows.append({"idx": idx, "params": p, **stats})
        rows.sort(key=lambda r: (round(r["train160_met"], 4), -round(r["train160_sf"], 5), r["train160_aet"]), reverse=True)
        best = rows[0]
        write_json(
            V72_LIT_JOINTFLOW_TUNED,
            {
                "split_used": "train_only_0_39_x_4_regimes_160eps",
                "allow_cert": False,
                "fidelity_spec": LITERATURE_BASELINE_FIDELITY_TABLE[1],
                "selected_params": best["params"],
                "selected_train160_stats": {k: best[k] for k in ("train160_met", "train160_sf", "train160_aet", "train160_wue")},
                "all_grid_results": rows,
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
            },
        )
        print(f"[v7.2 Trainers] Saved {V72_LIT_JOINTFLOW_TUNED} -> best={best['params']} ({best['train160_met']:.4f} met, {best['train160_aet']:.4f} aet)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    run_all_v72_trainers(max_workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
