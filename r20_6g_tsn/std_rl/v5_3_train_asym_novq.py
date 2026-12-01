"""v5.3 Zero-Confound Matched-PID `Asym_NoVQ_SamePID` Trainer (10 Seeds, `TRAIN [0..911]`, Exact `960` Eps).

Closes the PID hyperparameter confounding discovered between `v4.6` `V46_VQ` (`lam_max=2.2`, non-buffered targets)
and `V46_NoVQ` (`lam_max=18.0`, buffered targets):
  - Reuses the EXACT `AsymCredit` trainer (`p1_mainline_b_backbone.py`), EXACT `V46_EC_CPPO_VQ_CFG` PID
    hyperparameters (`lam_init=0.65, lam_min=0.25, lam_max=2.2, cost_tol=0.0030, miss_err_weight=0.016,
    kp=1.4, ki=0.65, kd=0.70, safe_integral_decay=0.965, cost_adv_std_floor=0.18`), EXACT `make_v4_cell_config`
    training/validation targets, EXACT `10` seeds `(11..110)`, EXACT initial weights & rollout RNG namespace
    (`stdrl_v46r2_T4_ExactCredit_Calib_s{seed}`), and EXACT `960`-episode budget (`74*12=888` train + `6*12=72` val).
  - Differs EXCLUSIVELY in switching VQ completely OFF (`use_vq=False`, `ablation_mode="no_vq"`, `_buf_q == 0`
    in actor, critic, and step_cost — ZERO hidden VQ leakage while retaining 100% of pure periodic miss costs
    `miss_cost_weight=1.40` over `Uniform K=3` + terminal `6.0 * sla_shortfall_sum + 0.60 * miss_ind`).

ZERO edits to ANY of the `96/96` prior frozen SHA-256 locks or `17/17` `v5.2` DEV locks.
ZERO `DEV` or `CERT` access during training.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import CellConfig, MS, SeedSplitConfig, make_v4_cell_config, sha256_file, write_json
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.hetero_vq.physics import keyed_normal
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import _softplus
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_V_MAX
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
from r20_6g_tsn.std_rl.v5_oarc_v4_dev64_study import verify_all_96_frozen_locks_untouched


V53_OUT_DIR = Path("r20_6g_tsn/artifacts/v5_3_hardened_dev64_20261201")
V53_ASYM_NOVQ_BUNDLE = V53_OUT_DIR / "v53_asym_novq_samepid_bundle.json"


class AsymNoVQExactCollector(AsymCreditCMDPCollector):
    """Strictly zero-VQ `AsymCredit` rollout collector (`use_vq=False`, `_buf_q == 0` everywhere).

    Guarantees ZERO virtual-queue state leakage into actor features, critic features, or Lyapunov
    drift costs, while preserving 100% of `Exact grant_batch` async rewards and `Uniform K=3`
    periodic miss costs (`miss_cost_weight / B_u`).
    """

    name = "v53_asym_novq_samepid_collector"

    def __init__(
        self,
        theta: Sequence[float],
        temperature: float,
        rng_ns: str,
        rng_ep_tag: int,
        cost_lookback_k: int = 3,
        miss_cost_weight: float = 1.40,
    ):
        super().__init__(
            theta=theta,
            temperature=temperature,
            rng_ns=rng_ns,
            rng_ep_tag=rng_ep_tag,
            cost_lookback_k=cost_lookback_k,
            shield_r_deploy=-1,
            use_vq=False,
            v_max=E3_7_V_MAX,
            safety_kappa=0.0,
            fair_boost=0.70,
            miss_cost_weight=miss_cost_weight,
            pos_drift_weight=0.0,
            q_level_weight=0.0,
        )

    def _sync_vq_and_attribute_cost(self, ledger: HeteroVQLedger, cfg: CellConfig) -> List[float]:
        miss_c_tot = self._pending_miss_c
        self._pending_miss_c = 0.0
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                continue
            dc = st.public_completed_periods - self._last_comp[u]
            dm = st.public_missed_periods - self._last_miss[u]
            if dc > 0 or dm > 0:
                self._last_comp[u] = st.public_completed_periods
                self._last_miss[u] = st.public_missed_periods
                if dm > 0:
                    miss_c_tot += self.miss_cost_weight * (float(dm) / float(self._allowed_budget[u]))
                    self.n_window_miss_events += 1
        if miss_c_tot > 0.0:
            self._distribute_miss_cost_k(miss_c_tot)
        # Strictly zero VQ state (no actor/critic/cost VQ leak)
        return self._buf_q


def train_asym_novq_samepid_seed(
    seed: int,
    cfg: CPPOExactCreditR2Config = V46_EC_CPPO_VQ_CFG,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
) -> Tuple[List[float], dict]:
    """Train 1 seed of strictly matched-PID `Asym_NoVQ_SamePID` on `TRAIN [0..911]` (`960` eps exact)."""
    t0 = time.perf_counter()
    dim_a = num_hlg_policy_params()
    dim_c = num_critic16_params()
    # Exact same initial weights & rollout RNG namespace as `AsymCredit_CPPO` (`p1_b1`)!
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

    # Identical non-buffered training/validation configs as `AsymCredit_CPPO`!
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
    tot_async_attrs = tot_miss_events = 0
    max_async_lag = max_cost_lag = 0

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
            coll = AsymNoVQExactCollector(
                theta=theta,
                temperature=temp,
                rng_ns=ns,
                rng_ep_tag=it * 32 + k + 1,
                cost_lookback_k=3,
                miss_cost_weight=cfg.miss_cost_weight,
            )
            res = run_episode(
                "train", ep_id, train_cfg, coll, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc
            )
            train_eps += 1
            ep_sfs.append(res.sla_shortfall_sum)
            ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)
            tot_async_attrs += coll.n_exact_async_attrs
            tot_miss_events += coll.n_window_miss_events
            max_async_lag = max(max_async_lag, coll.max_async_attr_lag)
            max_cost_lag = max(max_cost_lag, coll.max_cost_attr_lag)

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
            m_met, m_sf, m_asy, m_wue, obj = _eval_train_val_3reg(theta, val_cfg, seed_cfg, cfg.fair_weight, use_vq=False)
            val_eps += len(VAL_PAIRS_12)
            val_records.append((m_met, m_sf, m_asy, m_wue, obj, it, list(theta)))

    tier, best = _select_lex_val(val_records)
    b_met, b_sf, b_asy, b_wue, _, b_it, b_theta = best
    return b_theta, {
        "arm": "asym_novq_samepid",
        "seed": seed,
        "use_vq": False,
        "pid_cfg_matches_asym_exact": True,
        "lam_init": cfg.lam_init,
        "lam_min": cfg.lam_min,
        "lam_max": cfg.lam_max,
        "cost_tol": cfg.cost_tol,
        "kp": cfg.kp,
        "ki": cfg.ki,
        "kd": cfg.kd,
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "total_episodes": train_eps + val_eps,
        "selection_tier": tier,
        "selected_iter": b_it,
        "train_val_all_met": round(b_met, 5),
        "train_val_sf": round(b_sf, 6),
        "train_val_async": round(b_asy, 5),
        "train_val_wue": round(b_wue, 5),
        "learned_prb_w": round(0.08 * _softplus(b_theta[223]), 5),
        "mlp_w_norm": round(math.sqrt(sum(v * v for v in b_theta[:222])), 4),
        "final_pid_lam": round(pid.lam, 4),
        "max_pid_lam": round(max(lam_hist) if lam_hist else pid.lam, 4),
        "kl_early_stops": kl_stops,
        "exact_async_attrs": tot_async_attrs,
        "window_miss_events": tot_miss_events,
        "max_async_attr_lag": max_async_lag,
        "max_cost_attr_lag": max_cost_lag,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def _train_worker(sd: int):
    th, meta = train_asym_novq_samepid_seed(sd, V46_EC_CPPO_VQ_CFG)
    return sd, th, meta


def train_all_10_seeds(out_path: Path = V53_ASYM_NOVQ_BUNDLE, max_workers: int = 10) -> dict:
    """Train all 10 seeds of zero-confound matched-PID `Asym_NoVQ_SamePID` strictly on `TRAIN`."""
    n_locks = verify_all_96_frozen_locks_untouched()
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    ckpts: Dict[str, List[float]] = {}
    metas: Dict[str, dict] = {}
    print(
        f"[v5.3 Train] Launching 10-seed matched-PID `Asym_NoVQ_SamePID` on TRAIN [0..911] "
        f"(960 eps/seed, lam_max={V46_EC_CPPO_VQ_CFG.lam_max}, {n_locks}/96 locks verified)...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=min(max_workers, len(E3_SEEDS_10))) as pool:
        for sd, th, meta in pool.map(_train_worker, E3_SEEDS_10):
            ckpts[str(sd)] = th
            metas[str(sd)] = meta
            print(
                f"  [seed {sd:3d}] {meta['wall_seconds']:6.1f}s | tier={meta['selection_tier']} | "
                f"val_met={meta['train_val_all_met']*100:5.1f}% sf={meta['train_val_sf']:.5f} "
                f"aet={meta['train_val_async']*100:5.2f}% lam={meta['final_pid_lam']:.3f} (max={meta['max_pid_lam']:.3f})",
                flush=True,
            )
    payload = {
        "bundle_version": "v5.3_asym_novq_samepid_10seeds",
        "prior_frozen_locks_verified": n_locks,
        "train_split": "TRAIN[0..911]_EXACT_960EPS_ZERO_DEV_CERT_ACCESS",
        "matched_reference_arm": "p1_b1_asym_credit (V46_EC_CPPO_VQ_CFG, lam_max=2.2, non-buffered targets)",
        "ablation_diff": "ONLY use_vq=False (_buf_q=0 in actor, critic, and cost; w_vq=0; ablation_mode='no_vq')",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "checkpoints": {"asym_novq_samepid": ckpts},
        "meta": {"asym_novq_samepid": metas},
    }
    write_json(out_path, payload)
    print(f"[v5.3 Train DONE] {payload['elapsed_seconds']}s | sha256={sha256_file(out_path)}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Train 10-seed matched-PID Asym_NoVQ_SamePID on TRAIN")
    ap.add_argument("--out", type=Path, default=V53_ASYM_NOVQ_BUNDLE)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    train_all_10_seeds(out_path=args.out, max_workers=args.workers)


if __name__ == "__main__":
    main()
