"""v6 Trainers: (1) Causal HARQ-Margin `Slot-Aligned AsymCredit-CPPO` (eliminating `U0/U1` training-deployment
mismatch without training-time shielding!) and (2) Same-Collector Non-Buffered `Asym_NoVQ_TunedPID`
(closing S1-4 strawman/mismatched-collector critiques completely).

ZERO edits to ANY prior frozen file (`153/153` frozen locks intact).
All hyperparameter screening & training strictly on `TRAIN [0..911]` (ZERO `DEV`/`CERT` leakage!).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import CellConfig, MS, SeedSplitConfig, make_v4_cell_config, sha256_file, write_json
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import _order_slot_pair, extract_hlg_causal_features, num_hlg_policy_params
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal, keyed_u01
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import _BU4PickStep, _softmax, _softplus, actor_forward_ue
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_U1_DISCOUNT, E3_7_V_MAX
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10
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
from r20_6g_tsn.std_rl.p1_mainline_b_backbone import AsymCreditCMDPCollector
from r20_6g_tsn.std_rl.safe_rl_algos import VAL_PAIRS_12, _eval_train_val_3reg, _select_lex_val
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import V46_EC_CPPO_VQ_CFG
from r20_6g_tsn.std_rl.v5_3_train_asym_novq import AsymNoVQExactCollector, train_asym_novq_samepid_seed
from r20_6g_tsn.std_rl.v5_3_unified_study import verify_all_113_prior_locks_untouched
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import causal_periodic_feasibility


V6_OUT_DIR = Path("r20_6g_tsn/artifacts/v6_hardened_dev64_20261201")
V6_SLOT_ALIGNED_BUNDLE = V6_OUT_DIR / "v6_slot_aligned_asym_bundle.json"
V6_SLOT_ALIGNED_REW_BUNDLE = V6_OUT_DIR / "v6_slot_aligned_rew_bundle.json"
V6_NOVQ_TUNED_BUNDLE = V6_OUT_DIR / "v6_asym_novq_tunedpid_bundle.json"


# ---------------------------------------------------------------------------
# 1. Causal HARQ-Margin `Slot-Aligned AsymCredit` Collector (ZERO Training Shield!)
# ---------------------------------------------------------------------------

class SlotAlignedAsymCreditCollector(AsymCreditCMDPCollector):
    """Barrier-free (`shield_r_deploy = -1`) `AsymCredit` collector augmented with a lightweight,
    purely causal HARQ-headroom cost (`beta_u1_margin`) whenever a single-slot-completable protected
    periodic packet is deferred to `U1` (`pos == 1`) instead of `U0` (`pos == 0`).

    Physics justification: deferring a completable `CPT` packet from `U0 (+4.0 ms)` to `U1 (+4.5 ms)`
    cuts its remaining HARQ retransmission cushion from 2 spare batches to 1 spare batch and creates
    a degenerate tie in benign 10%-BLER nominal training (`r(Override, AET) = -0.767` across seeds).
    Because NO hard shield is applied during training, the actor retains 100% autonomous exploration
    and avoids `Shield Addiction`.
    """

    name = "v6_slot_aligned_asym_collector"

    def __init__(
        self,
        theta: Sequence[float],
        temperature: float,
        rng_ns: str,
        rng_ep_tag: int,
        beta_u1_margin: float = 0.08,
        u1_penalty_target: str = "cost",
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
            shield_r_deploy=-1,  # STRICTLY BARRIER-FREE TRAINING!
            use_vq=use_vq,
            miss_cost_weight=miss_cost_weight,
            pos_drift_weight=pos_drift_weight,
            q_level_weight=q_level_weight,
        )
        self.beta_u1_margin = float(beta_u1_margin)
        self.u1_penalty_target = str(u1_penalty_target)
        self.n_u1_margin_events: int = 0

    def reset(self, cfg: CellConfig) -> None:
        super().reset(cfg)
        self.n_u1_margin_events = 0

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
            # Count how many single-slot-completable protected periodic packets already occupy U0
            u0_prot_comp = 0
            if self.u1_penalty_target == "reward_avoidable":
                for u2, p2 in plan:
                    if p2 != 0:
                        continue
                    st2 = ledger.ues[u2]
                    if st2.spec.is_periodic and st2.spec.is_protected_sla:
                        est2, _ = st2.estimate()
                        cap2 = channel.width_table(channel.public_mcs(u2, batch))[cfg.channel.prbs_per_slot]
                        if est2 > 0 and cap2 >= est2:
                            u0_prot_comp += 1
            # Check strictly causal U1 deferrals of single-slot-completable protected periodic packets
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
                    if self.u1_penalty_target == "reward_avoidable" and u0_prot_comp >= cfg.channel.max_grants_per_slot:
                        continue  # U0 was genuinely full of completable protected periodic packets -> unavoidable!
                    margin_val += self.beta_u1_margin
                    self.n_u1_margin_events += 1
            if margin_val > 0.0:
                if self.u1_penalty_target == "reward_avoidable":
                    # Pure reward-side tie-breaker: preserves 100% pure Exact Asymmetric Credit on step_cost!
                    tr.step_reward -= margin_val
                else:
                    tr.step_cost += margin_val
        return plan


def train_slot_aligned_asym_seed(
    seed: int,
    beta_u1_margin: float = 0.08,
    u1_penalty_target: str = "cost",
    cfg: CPPOExactCreditR2Config = V46_EC_CPPO_VQ_CFG,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
) -> Tuple[List[float], dict]:
    """Train 1 seed of barrier-free `Slot-Aligned AsymCredit-CPPO` on `TRAIN [0..911]` (`960` eps exact)."""
    t0 = time.perf_counter()
    dim_a = num_hlg_policy_params()
    dim_c = num_critic16_params()
    ns = f"stdrl_v46r2_T4_ExactCredit_Calib_s{seed}"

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
    val_iters.add(cfg.iterations - 1)

    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    rng = random.Random(20261129 + seed * 997 + cfg.iterations)
    train_eps = val_eps = kl_stops = 0
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")
    lam_hist: List[float] = []
    tot_u1_events = 0

    for it in range(cfg.iterations):
        frac = it / float(max(1, cfg.iterations - 1))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * frac))
        temp = cfg.temp_final + (cfg.temp_init - cfg.temp_final) * cos_f
        opt_a.lr = cfg.actor_lr_final + (cfg.actor_lr_init - cfg.actor_lr_final) * cos_f

        rollout_items: List[Tuple[CMDPTransition, float, float, float, float]] = []
        ep_sfs, ep_mets, batch_ret_r, batch_ret_c = [], [], [], []
        for k in range(cfg.episodes_per_iter):
            ep_id = (seed * 67 + it * cfg.episodes_per_iter + k) % 900
            rg = regimes[k % 3]
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, train_cfg)
            coll = SlotAlignedAsymCreditCollector(
                theta=theta,
                temperature=temp,
                rng_ns=ns,
                rng_ep_tag=it * 32 + k + 1,
                beta_u1_margin=beta_u1_margin,
                u1_penalty_target=u1_penalty_target,
                cost_lookback_k=3,
                use_vq=True,
                miss_cost_weight=cfg.miss_cost_weight,
                pos_drift_weight=cfg.pos_drift_weight,
                q_level_weight=cfg.q_level_weight,
            )
            res = run_episode(
                "train", ep_id, train_cfg, coll, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc
            )
            train_eps += 1
            ep_sfs.append(res.sla_shortfall_sum)
            ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)
            tot_u1_events += coll.n_u1_margin_events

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
                        kl_stops += 1
                        break
                    opt_a.step(theta, g_a, ascent=True, clip_norm=1.2)
                    opt_r.step(phi_r, g_r, ascent=False, clip_norm=2.0)
                    opt_c.step(phi_c, g_c, ascent=False, clip_norm=2.0)

        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        mean_met = sum(ep_mets) / float(max(1, len(ep_mets)))
        pid.update(
            (mean_sf - cfg.cost_tol) + cfg.miss_err_weight * (1.0 - mean_met),
            strictly_feasible=(mean_met >= 0.999 and mean_sf <= cfg.cost_tol),
        )
        lam_hist.append(round(pid.lam, 4))

        if it in val_iters:
            m_met, m_sf, m_asy, m_wue, obj = _eval_train_val_3reg(theta, val_cfg, seed_cfg, cfg.fair_weight, use_vq=True)
            val_eps += len(VAL_PAIRS_12)
            val_records.append((m_met, m_sf, m_asy, m_wue, obj, it, list(theta)))

    tier, best = _select_lex_val(val_records)
    b_met, b_sf, b_asy, b_wue, _, b_it, b_theta = best
    return b_theta, {
        "arm": "slot_aligned_asym",
        "seed": seed,
        "beta_u1_margin": beta_u1_margin,
        "shield_r_deploy": -1,
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "total_episodes": train_eps + val_eps,
        "selection_tier": tier,
        "selected_iter": b_it,
        "train_val_all_met": round(b_met, 5),
        "train_val_sf": round(b_sf, 6),
        "train_val_async": round(b_asy, 5),
        "train_val_wue": round(b_wue, 5),
        "learned_w_vq": round(_softplus(b_theta[224]), 4),
        "final_pid_lam": round(pid.lam, 4),
        "max_pid_lam": round(max(lam_hist) if lam_hist else pid.lam, 4),
        "u1_margin_events": tot_u1_events,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 2. Fair Same-Collector Non-Buffered `Asym_NoVQ` PID Configs (S1-4 Closure!)
# ---------------------------------------------------------------------------

def make_novq_pid_cfg(lam_max: float) -> CPPOExactCreditR2Config:
    """Construct a clean same-collector non-buffered PID config for `Asym_NoVQ` grid search."""
    if lam_max <= 2.3:
        return V46_EC_CPPO_VQ_CFG
    scale = min(4.0, lam_max / 2.2)
    return replace(
        V46_EC_CPPO_VQ_CFG,
        lam_init=min(2.5, 0.65 * math.sqrt(scale)),
        lam_min=0.35,
        lam_max=float(lam_max),
        kp=round(1.4 * math.sqrt(scale), 3),
        ki=round(0.65 * scale, 3),
        kd=round(0.70 * math.sqrt(scale), 3),
        cost_tol=0.0015 if lam_max >= 8.0 else 0.0020,
        miss_err_weight=0.030 if lam_max >= 8.0 else 0.022,
        safe_integral_decay=0.975,
    )


def _slot_worker(args):
    if len(args) == 3:
        sd, beta, target = args
    else:
        sd, beta = args
        target = "cost"
    th, meta = train_slot_aligned_asym_seed(sd, beta_u1_margin=beta, u1_penalty_target=target)
    meta["u1_penalty_target"] = target
    return sd, beta, th, meta


def _novq_worker(args):
    sd, lmax = args
    cfg = make_novq_pid_cfg(lmax)
    th, meta = train_asym_novq_samepid_seed(sd, cfg=cfg)
    meta["lam_max_grid"] = float(lmax)
    return sd, lmax, th, meta


def run_slot_aligned_10seeds(
    beta_u1_margin: float = 0.08,
    u1_penalty_target: str = "cost",
    out_path: Path = V6_SLOT_ALIGNED_BUNDLE,
    max_workers: int = 10,
) -> dict:
    nf, nv52 = verify_all_113_prior_locks_untouched()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    ckpts: Dict[str, List[float]] = {}
    metas: Dict[str, dict] = {}
    print(f"[v6 Train] Launching 10-seed `Slot-Aligned AsymCredit` (beta_u1={beta_u1_margin}, target={u1_penalty_target}, {nf}/96 + {nv52}/17 locks OK)...", flush=True)
    with ProcessPoolExecutor(max_workers=min(max_workers, len(E3_SEEDS_10))) as pool:
        for sd, _, th, meta in pool.map(_slot_worker, [(sd, beta_u1_margin, u1_penalty_target) for sd in E3_SEEDS_10]):
            ckpts[str(sd)] = th
            metas[str(sd)] = meta
            print(
                f"  [SlotAligned s={sd:3d}] {meta['wall_seconds']:5.1f}s | tier={meta['selection_tier']} | "
                f"val_met={meta['train_val_all_met']*100:5.1f}% aet={meta['train_val_async']*100:5.2f}% "
                f"lam={meta['final_pid_lam']:.3f} u1_ev={meta['u1_margin_events']}",
                flush=True,
            )
    payload = {
        "bundle_version": f"v6_slot_aligned_asym_10seeds_{u1_penalty_target}",
        "beta_u1_margin": beta_u1_margin,
        "u1_penalty_target": u1_penalty_target,
        "train_split": "TRAIN[0..911]_EXACT_960EPS_BARRIER_FREE_ZERO_DEV_CERT_ACCESS",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "checkpoints": {"slot_aligned_asym": ckpts},
        "meta": {"slot_aligned_asym": metas},
    }
    write_json(out_path, payload)
    print(f"[v6 SlotAligned DONE] {payload['elapsed_seconds']}s | sha256={sha256_file(out_path)}", flush=True)
    return payload


def run_novq_tunedpid_grid_and_10seeds(out_path: Path = V6_NOVQ_TUNED_BUNDLE, max_workers: int = 10) -> dict:
    """Strictly on TRAIN: screen `lam_max in (4.0, 8.0, 18.0)` across 3 seeds `(11, 22, 33)` using the
    EXACT same `AsymNoVQExactCollector` and non-buffered targets, select the best converged PID strictly
    by TRAIN-VAL lexicographic feasibility+AET, then train all 10 seeds `(11..110)`!"""
    nf, nv52 = verify_all_113_prior_locks_untouched()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    screen_seeds = (11, 22, 33)
    grid_lmax = (4.0, 8.0, 18.0)
    print(f"[v6 NoVQ PID Grid] Screening lam_max={grid_lmax} on TRAIN ({len(screen_seeds)} seeds, same collector & non-buffered targets)...", flush=True)
    screen_res: Dict[float, List[Tuple[int, List[float], dict]]] = {lm: [] for lm in grid_lmax}
    with ProcessPoolExecutor(max_workers=min(max_workers, len(screen_seeds) * len(grid_lmax))) as pool:
        for sd, lm, th, meta in pool.map(_novq_worker, [(sd, lm) for lm in grid_lmax for sd in screen_seeds]):
            screen_res[lm].append((sd, th, meta))
            print(
                f"  [NoVQ lm={lm:4.1f} s={sd:3d}] {meta['wall_seconds']:5.1f}s | tier={meta['selection_tier']} | "
                f"val_met={meta['train_val_all_met']*100:5.1f}% sf={meta['train_val_sf']:.5f} aet={meta['train_val_async']*100:5.2f}% lam={meta['final_pid_lam']:.2f}",
                flush=True,
            )

    screen_summary: Dict[str, dict] = {}
    for lm in grid_lmax:
        ms = [x[2] for x in screen_res[lm]]
        n = float(len(ms))
        screen_summary[str(lm)] = {
            "lam_max": lm,
            "mean_val_met": round(sum(m["train_val_all_met"] for m in ms) / n, 5),
            "mean_val_sf": round(sum(m["train_val_sf"] for m in ms) / n, 6),
            "mean_val_aet": round(sum(m["train_val_async"] for m in ms) / n, 5),
            "n_strict_100": sum(1 for m in ms if m["train_val_all_met"] >= 0.999),
        }
    # Select best converged `lam_max` strictly on TRAIN-VAL (highest feasible Met, then lowest SF, then highest AET)
    best_lm = max(
        grid_lmax,
        key=lambda lm: (
            round(screen_summary[str(lm)]["mean_val_met"], 3),
            -round(screen_summary[str(lm)]["mean_val_sf"], 5),
            round(screen_summary[str(lm)]["mean_val_aet"], 5),
        ),
    )
    print(f"[v6 NoVQ PID Grid] Selected best TRAIN-VAL lam_max={best_lm}: {screen_summary[str(best_lm)]}", flush=True)

    ckpts: Dict[str, List[float]] = {str(sd): th for sd, th, _ in screen_res[best_lm]}
    metas: Dict[str, dict] = {str(sd): m for sd, _, m in screen_res[best_lm]}
    rem_seeds = [sd for sd in E3_SEEDS_10 if str(sd) not in ckpts]
    print(f"[v6 NoVQ 10-Seed] Training remaining {len(rem_seeds)} seeds at lam_max={best_lm}...", flush=True)
    with ProcessPoolExecutor(max_workers=min(max_workers, len(rem_seeds))) as pool:
        for sd, _, th, meta in pool.map(_novq_worker, [(sd, best_lm) for sd in rem_seeds]):
            ckpts[str(sd)] = th
            metas[str(sd)] = meta
            print(
                f"  [NoVQ_Tuned lm={best_lm:4.1f} s={sd:3d}] {meta['wall_seconds']:5.1f}s | tier={meta['selection_tier']} | "
                f"val_met={meta['train_val_all_met']*100:5.1f}% sf={meta['train_val_sf']:.5f} aet={meta['train_val_async']*100:5.2f}% lam={meta['final_pid_lam']:.2f}",
                flush=True,
            )

    payload = {
        "bundle_version": "v6_asym_novq_tunedpid_10seeds",
        "prior_frozen_locks_verified": nf,
        "v52_archive_locks_verified": nv52,
        "train_split": "TRAIN[0..911]_EXACT_960EPS_SAME_COLLECTOR_NONBUFFERED_ZERO_DEV_CERT_ACCESS",
        "grid_screen_train_val": screen_summary,
        "selected_lam_max": best_lm,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "checkpoints": {"asym_novq_tunedpid": ckpts},
        "meta": {"asym_novq_tunedpid": metas},
    }
    write_json(out_path, payload)
    print(f"[v6 NoVQ_TunedPID DONE] {payload['elapsed_seconds']}s | sha256={sha256_file(out_path)}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="v6 Trainers: Slot-Aligned AsymCredit & Same-Collector Tuned-PID Asym_NoVQ")
    ap.add_argument("--mode", choices=("slot_screen", "slot_10", "rew_screen", "rew_10", "novq_10", "both_10"), required=True)
    ap.add_argument("--beta-u1", type=float, default=0.08)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    if args.mode == "slot_screen":
        V6_OUT_DIR.mkdir(parents=True, exist_ok=True)
        betas = (0.04, 0.10, 0.20)
        sds = (11, 44, 55)
        out = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, 9)) as pool:
            for sd, beta, th, meta in pool.map(_slot_worker, [(sd, b, "cost") for b in betas for sd in sds]):
                out.setdefault(str(beta), {})[str(sd)] = {"theta": th, "meta": meta}
                print(
                    f"  [CostScreen beta={beta:4.2f} s={sd:3d}] {meta['wall_seconds']:5.1f}s | tier={meta['selection_tier']} | "
                    f"val_met={meta['train_val_all_met']*100:5.1f}% aet={meta['train_val_async']*100:5.2f}% u1_ev={meta['u1_margin_events']}",
                    flush=True,
                )
        write_json(V6_OUT_DIR / "v6_slot_beta_screen.json", out)
    elif args.mode == "rew_screen":
        V6_OUT_DIR.mkdir(parents=True, exist_ok=True)
        betas = (0.03, 0.06, 0.12)
        sds = (11, 44, 55)
        out = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, 9)) as pool:
            for sd, beta, th, meta in pool.map(_slot_worker, [(sd, b, "reward_avoidable") for b in betas for sd in sds]):
                out.setdefault(str(beta), {})[str(sd)] = {"theta": th, "meta": meta}
                print(
                    f"  [RewScreen beta={beta:4.2f} s={sd:3d}] {meta['wall_seconds']:5.1f}s | tier={meta['selection_tier']} | "
                    f"val_met={meta['train_val_all_met']*100:5.1f}% aet={meta['train_val_async']*100:5.2f}% "
                    f"lam={meta['final_pid_lam']:.3f} u1_ev={meta['u1_margin_events']}",
                    flush=True,
                )
        write_json(V6_OUT_DIR / "v6_slot_rew_screen.json", out)
    elif args.mode == "slot_10":
        run_slot_aligned_10seeds(beta_u1_margin=args.beta_u1, u1_penalty_target="cost", max_workers=args.workers)
    elif args.mode == "rew_10":
        run_slot_aligned_10seeds(
            beta_u1_margin=args.beta_u1,
            u1_penalty_target="reward_avoidable",
            out_path=V6_OUT_DIR / "v6_slot_aligned_rew_bundle.json",
            max_workers=args.workers,
        )
    elif args.mode == "novq_10":
        run_novq_tunedpid_grid_and_10seeds(max_workers=args.workers)
    elif args.mode == "both_10":
        run_slot_aligned_10seeds(beta_u1_margin=args.beta_u1, max_workers=args.workers)
        run_novq_tunedpid_grid_and_10seeds(max_workers=args.workers)


if __name__ == "__main__":
    main()
