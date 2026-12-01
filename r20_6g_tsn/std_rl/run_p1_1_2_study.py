"""P1-1 & P1-2 Complete Study Runner (`TRAIN [0..911]` Training -> Untouched `DEV [1016..1079]` `N = 64` Eval).

ZERO `CERT` access (`allow_cert = False` strictly enforced)!
ZERO modifications to any of the `83/83` frozen SHA-256 locked files (`v4`, `v4.5`, `v4.6`).

Phases (supports incremental resume via cached JSONs per phase):
  1. `--train`:
     - P1-1a: `Naive_LongGAE` 3-point `(gamma, gae_lambda)` tuning grid on `3` seeds (`11, 22, 33`)
              strictly on `TRAIN [0..911]`, selecting winner strictly on `TRAIN [900..911]` val;
     - P1-1b: Complete `10` seeds (`11..101`) for `Naive_Matched`, `Naive_LongGAE` (best), `UnifBack_3`,
              and `Learned_RD` (strictly `960` eps, exact same `V46_EC_CPPO_VQ_CFG` trainer as `v4.6`);
     - P1-2:  Complete `10` seeds (`11..101`) for `LinearIdx_CEM` (`968` eps), `LinearIdx_CPPO` (`960` eps),
              `Hybrid_CG_Strict_EDF` (`968` eps), and `Hybrid_CG_SlackAware_EDF` (`968` eps).
  2. `--eval`:
     - Evaluates ALL P1-1 & P1-2 arms + frozen references (`CPG_Credit` `v4.6`, `CPPO_v45`, `CEM_MLP` `v4`,
       `CG_Type1_PF`) on completely untouched `DEV [1016..1079]` (`N = 64`) across:
         (a) `r = 5` Safe Default (`OARC_DynV_r5`: In-Dist + `3-Stress` + `Tighten`);
         (b) `r = 3` Efficiency (`OARC_DynV_r3`: In-Dist + `3-Stress` + `Tighten`);
         (c) Raw Barrier-Free `No-BBF` (`r_min = -1, DynV = False`: In-Dist);
     - Runs bit-exact Counterfactual Barrier Override Audit on `DEV [1016..1047]` (`N = 32`, `5` seeds `11..55`)
       across `nominal_inf`, `imp_high_bler_20pct`, `ood_sla_tighten_pure`;
     - Runs `TRAIN` credit-alignment audit (conservation error + action–reward Pearson `r`) across
       `Naive`, `UnifBack_3`, `Learned_RD`, and `CPG_Credit`;
     - Computes clustered paired bootstrap (`4,000` resamples), Holm-Bonferroni FWER (`<= 0.05`),
       evaluates pre-registered `Gate_P1_1` and `Gate_P1_2`, and writes `REPORT_P1_1_2.md`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config, write_json
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CGType1PFBaseline, CounterfactualAuditPolicy
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3CleanPolicy
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import make_impairment_cfg_and_channel
from r20_6g_tsn.hetero_vq.c3_realism_and_baselines_v4 import make_pure_sla_tighten_cfg
from r20_6g_tsn.hetero_vq.stage_c4_pareto_and_power_v4 import (
    _agg_arms,
    _agg_shifts,
    _cluster_ind_by_ep,
)
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import (
    C5_OARC_DYNV_R3_CFG,
    C5_STATIC_R5_CFG,
    C5_STRESS_3,
)
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import (
    _apply_holm_inplace,
    clustered_paired_bootstrap_es,
)
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import (
    C8_SHIFTS,
    _c8_main_worker,
    compute_miss_consequence_breakdown,
)
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10
from r20_6g_tsn.hetero_vq.verify_v4_final_freeze import _check_protocol_hashes
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import ExactCreditCMDPCollector
from r20_6g_tsn.std_rl.p1_credit_baselines import (
    DelayedCreditCMDPCollector,
    redistribute_causal_window_rd,
    train_p1_delayed_credit_cppo,
)
from r20_6g_tsn.std_rl.p1_linear_and_hybrid import (
    HybridCGSlackAwareTunedEDFPolicy,
    HybridCGStrictTunedEDFPolicy,
    HybridSlackCounterfactualAuditPolicy,
    LinearCounterfactualAuditPolicy,
    LinearIndexOARCPolicy,
    RAW_TRAIN_OARC_CFG,
    train_hybrid_cg_edf_cem,
    train_linear_index_cem,
    train_linear_index_cppo,
)
from r20_6g_tsn.std_rl.stage_v45_stdrl_successor import V45_SEEDS_5, V45_TRAINED_BUNDLE
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import (
    V46_EC_CPPO_VQ_CFG,
    V46_OUT_DIR,
    V46_TRAINED_BUNDLE,
    verify_all_74_prior_locks_untouched,
)


P1_OUT_DIR = Path("r20_6g_tsn/artifacts/p1_credit_and_index_20261129")
P1_TRAIN_BUNDLE = P1_OUT_DIR / "p1_1_2_trained_bundle.json"
P1_EVAL_CACHE = P1_OUT_DIR / "p1_1_2_dev64_eval.json"

# Completely untouched 64-episode DEV slice (disjoint from DEV [1000..1015] and CERT [2000..2999]!)
P1_DEV64_EPISODES: Tuple[int, ...] = tuple(range(1016, 1080))
P1_CF32_EPISODES: Tuple[int, ...] = tuple(range(1016, 1048))
P1_GRID_SEEDS_3: Tuple[int, ...] = (11, 22, 33)

# Long-horizon GAE tuning candidates for `Naive_LongGAE` (selected strictly on TRAIN [900..911])
LONG_GAE_GRID: Dict[str, Tuple[float, float]] = {
    "g985_l970": (0.985, 0.970),
    "g990_l985": (0.990, 0.985),
    "g995_l990": (0.995, 0.990),
}

NO_BBF_RAW_CFG = replace(C5_STATIC_R5_CFG, r_min=-1, enable_dyn_v=False)


def verify_all_83_prior_locks_untouched() -> int:
    """Verify ALL `83/83` frozen SHA-256 locks (`63 v4 + 8 v4.5 + 3 audit + 9 v4.6`) are intact."""
    v4_n, v45_n, aud_n = verify_all_74_prior_locks_untouched()
    v46_n = _check_protocol_hashes(V46_OUT_DIR / "PROTOCOL.md")
    tot = v4_n + v45_n + aud_n + v46_n
    if tot != 83:
        raise RuntimeError(f"Expected 83 prior frozen locks, got {tot}")
    return tot


# ---------------------------------------------------------------------------
# 1. Parallel Training Workers (Strictly `TRAIN [0..911]`, Zero DEV/CERT Leakage)
# ---------------------------------------------------------------------------

def _train_job_worker(args):
    fam, sd, extra = args
    if fam == "naive_matched":
        w, meta = train_p1_delayed_credit_cppo(seed=sd, credit_mode="naive", cfg=V46_EC_CPPO_VQ_CFG, tag="matched")
    elif fam.startswith("longgae_"):
        gamma_v, gae_v = extra
        cfg_g = replace(V46_EC_CPPO_VQ_CFG, gamma=gamma_v, gae_lambda=gae_v)
        w, meta = train_p1_delayed_credit_cppo(seed=sd, credit_mode="naive", cfg=cfg_g, tag=fam)
    elif fam == "unifback_3":
        w, meta = train_p1_delayed_credit_cppo(seed=sd, credit_mode="uniform_k", cfg=V46_EC_CPPO_VQ_CFG, lookback_k=3, tag="k3")
    elif fam == "learned_rd":
        w, meta = train_p1_delayed_credit_cppo(seed=sd, credit_mode="learned_rd", cfg=V46_EC_CPPO_VQ_CFG, rd_window=4, tag="w4")
    elif fam == "linear_idx_cem":
        w, meta = train_linear_index_cem(seed=sd)
    elif fam == "linear_idx_cppo":
        w, meta = train_linear_index_cppo(seed=sd, cfg=V46_EC_CPPO_VQ_CFG)
    elif fam == "hybrid_cg_strict_edf":
        w, meta = train_hybrid_cg_edf_cem(seed=sd, variant="strict")
    elif fam == "hybrid_cg_slack_edf":
        w, meta = train_hybrid_cg_edf_cem(seed=sd, variant="slack_aware")
    else:
        raise ValueError(fam)
    return fam, sd, w, meta


def _load_or_init_bundle(out_path: Path) -> dict:
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))
    return {
        "train_split": "TRAIN[0..911]_16UE_3REG_ZERO_DEV_CERT_LEAKAGE",
        "longgae_grid_meta": {},
        "longgae_selected": None,
        "checkpoints": {},
        "meta": {},
    }


def run_p1_training(out_path: Path = P1_TRAIN_BUNDLE, max_workers: int = 16) -> dict:
    verify_all_83_prior_locks_untouched()
    P1_OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = _load_or_init_bundle(out_path)
    ckpts: Dict[str, Dict[str, List[float]]] = bundle["checkpoints"]
    metas: Dict[str, Dict[str, dict]] = bundle["meta"]
    grid_meta: Dict[str, Dict[str, dict]] = bundle["longgae_grid_meta"]

    t0 = time.perf_counter()

    # Step 1A: 3-point `(gamma, gae_lambda)` tuning grid on 3 seeds + all fast P1-2 CEM jobs + `naive_matched`
    wave1_jobs = []
    for gname, gpair in LONG_GAE_GRID.items():
        fam = f"longgae_{gname}"
        for sd in P1_GRID_SEEDS_3:
            if str(sd) not in ckpts.get(fam, {}):
                wave1_jobs.append((fam, sd, gpair))
    for fam in ("linear_idx_cem", "hybrid_cg_strict_edf", "hybrid_cg_slack_edf"):
        for sd in E3_SEEDS_10:
            if str(sd) not in ckpts.get(fam, {}):
                wave1_jobs.append((fam, sd, None))
    for fam in ("naive_matched", "unifback_3", "learned_rd", "linear_idx_cppo"):
        for sd in E3_SEEDS_10:
            if str(sd) not in ckpts.get(fam, {}):
                wave1_jobs.append((fam, sd, None))

    if wave1_jobs:
        print(f"[P1 TRAIN] Running {len(wave1_jobs)} training jobs across {max_workers} workers (TRAIN [0..911] ONLY)...", flush=True)
        done = 0
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for fam, sd, w, meta in pool.map(_train_job_worker, wave1_jobs):
                ckpts.setdefault(fam, {})[str(sd)] = w
                metas.setdefault(fam, {})[str(sd)] = meta
                if fam.startswith("longgae_"):
                    grid_meta.setdefault(fam, {})[str(sd)] = {
                        "val_met": meta["train_val_all_met"],
                        "val_sf": meta["train_val_sf"],
                        "val_async": meta["train_val_async"],
                        "val_wue": meta["train_val_wue"],
                        "val_obj": round(meta["train_val_async"] + 0.25 * meta["train_val_wue"], 5),
                    }
                done += 1
                print(
                    f"  [TRAIN {done}/{len(wave1_jobs)}] {fam} sd={sd} ({meta['wall_seconds']}s) | "
                    f"val={meta['train_val_all_met']*100:.1f}%/{meta['train_val_async']*100:.2f}% "
                    f"wue={meta['train_val_wue']*100:.2f}% ({meta['selection_tier']})",
                    flush=True,
                )
                # Incremental save every 8 completed jobs so zero work is ever lost
                if done % 8 == 0 or done == len(wave1_jobs):
                    write_json(out_path, bundle)

    # Select best `(gamma, gae_lambda)` strictly on `TRAIN [900..911]` 3-seed validation mean!
    if bundle["longgae_selected"] is None:
        grid_scores = []
        for gname, gpair in LONG_GAE_GRID.items():
            fam = f"longgae_{gname}"
            rows = [grid_meta[fam][str(sd)] for sd in P1_GRID_SEEDS_3]
            m_met = sum(r["val_met"] for r in rows) / len(rows)
            m_sf = sum(r["val_sf"] for r in rows) / len(rows)
            m_obj = sum(r["val_obj"] for r in rows) / len(rows)
            grid_scores.append((1 if m_met >= 0.999 else 0, m_met, -m_sf, m_obj, gname, gpair))
        grid_scores.sort(reverse=True)
        best_gname, best_gpair = grid_scores[0][4], grid_scores[0][5]
        bundle["longgae_selected"] = {
            "name": best_gname,
            "gamma": best_gpair[0],
            "gae_lambda": best_gpair[1],
            "grid_summary": {
                g[4]: {"val_met": round(g[1], 4), "val_sf": round(-g[2], 6), "val_obj": round(g[3], 5)}
                for g in grid_scores
            },
        }
        # Copy the 3 already-trained seeds into canonical `naive_longgae`
        src_fam = f"longgae_{best_gname}"
        for sd in P1_GRID_SEEDS_3:
            ckpts.setdefault("naive_longgae", {})[str(sd)] = ckpts[src_fam][str(sd)]
            metas.setdefault("naive_longgae", {})[str(sd)] = metas[src_fam][str(sd)]
        write_json(out_path, bundle)
        print(f"[P1 TRAIN] Selected Naive_LongGAE strictly on TRAIN [900..911]: {bundle['longgae_selected']}", flush=True)

    # Step 1B: Complete remaining 7 seeds for selected `naive_longgae`
    sel = bundle["longgae_selected"]
    rem_jobs = [
        (f"longgae_{sel['name']}", sd, (sel["gamma"], sel["gae_lambda"]))
        for sd in E3_SEEDS_10
        if str(sd) not in ckpts.get("naive_longgae", {})
    ]
    if rem_jobs:
        print(f"[P1 TRAIN] Finishing {len(rem_jobs)} remaining seeds for Naive_LongGAE ({sel['name']})...", flush=True)
        with ProcessPoolExecutor(max_workers=min(max_workers, len(rem_jobs))) as pool:
            for fam, sd, w, meta in pool.map(_train_job_worker, rem_jobs):
                ckpts.setdefault(fam, {})[str(sd)] = w
                metas.setdefault(fam, {})[str(sd)] = meta
                ckpts.setdefault("naive_longgae", {})[str(sd)] = w
                metas.setdefault("naive_longgae", {})[str(sd)] = meta
                print(
                    f"  [TRAIN LongGAE] sd={sd} ({meta['wall_seconds']}s) | "
                    f"val={meta['train_val_all_met']*100:.1f}%/{meta['train_val_async']*100:.2f}% ({meta['selection_tier']})",
                    flush=True,
                )
        write_json(out_path, bundle)

    bundle["total_train_wall_seconds"] = round(time.perf_counter() - t0, 2)
    write_json(out_path, bundle)
    print(f"[P1 TRAIN] All P1-1 & P1-2 checkpoints saved to {out_path}.", flush=True)
    return bundle


# ---------------------------------------------------------------------------
# 2. Evaluation Workers (Untouched `DEV [1016..1079]`, ZERO `CERT` Access!)
# ---------------------------------------------------------------------------

def _raw_indist_worker(args):
    """Evaluate raw barrier-free (`No-BBF`, `r_min=-1, DynV=False`) In-Distribution performance."""
    arm, sd, pol, split, episodes = args
    cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
    seed_cfg = SeedSplitConfig()
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")
    ep_rows: Dict[str, dict] = {}
    mets, sfs, asys, wues = [], [], [], []
    for ep in episodes:
        r_mets, r_sfs, r_asys, r_wues = [], [], [], []
        for rg in regimes:
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode(split, ep, cfg)
            res = run_episode(split, ep, cfg, pol, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            m = 1.0 if res.all_protected_slas_met else 0.0
            r_mets.append(m)
            r_sfs.append(res.sla_shortfall_sum)
            r_asys.append(res.class_timely_rate["async_event"])
            r_wues.append(res.class_worst_ue_rate["async_event"])
            mets.append(m)
            sfs.append(res.sla_shortfall_sum)
            asys.append(res.class_timely_rate["async_event"])
            wues.append(res.class_worst_ue_rate["async_event"])
        ep_rows[str(ep)] = {
            "all_met": sum(r_mets) / 3.0,
            "sf": sum(r_sfs) / 3.0,
            "async": sum(r_asys) / 3.0,
            "wue": sum(r_wues) / 3.0,
        }
    n = float(len(mets))
    return arm, sd, {
        "all_met": sum(mets) / n,
        "sf": sum(sfs) / n,
        "async": sum(asys) / n,
        "wue": sum(wues) / n,
    }, ep_rows


def _p1_cf_audit_worker(args):
    """Bit-exact counterfactual barrier/DynV override audit on `DEV [1016..1047]` (`N=32`)."""
    arm, sd, pol, regime, split, episodes = args
    base_cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
    seed_cfg = SeedSplitConfig()
    acc: Dict[str, float] = {}
    for ep in episodes:
        if regime == "nominal_inf":
            cfg, cc = base_cfg, None
        elif regime == "imp_high_bler_20pct":
            cfg, cc = make_impairment_cfg_and_channel("imp_high_bler_20pct", split, ep)
        elif regime == "ood_sla_tighten_pure":
            cfg, cc = make_pure_sla_tighten_cfg(base_cfg), None
        else:
            raise ValueError(regime)
        run_episode(split, ep, cfg, pol, seed_cfg, False, custom_channel=cc)
        rates = pol.summary_rates()
        for k, v in rates.items():
            acc[k] = acc.get(k, 0.0) + float(v)
    n = float(len(episodes))
    return arm, regime, sd, {k: v / n for k, v in acc.items()}


def _pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / float(n)
    my = sum(ys) / float(n)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(vx * vy)


def audit_train_credit_alignment(v46_theta: Sequence[float], rd_psi_r: Sequence[float], rd_psi_c: Sequence[float]) -> dict:
    """Measure exact return/cost conservation & action-reward Pearson `r` across all 4 credit methods on TRAIN."""
    cfg = make_v4_cell_config(episode_duration_ns=2_000 * MS)
    seed_cfg = SeedSplitConfig()
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")
    ep_pairs = [(ep, rg) for ep in (10, 25, 40) for rg in regimes]

    grants_all: List[float] = []
    rew_cpg, rew_naive, rew_unif, rew_rd = [], [], [], []
    max_r_err = 0.0
    max_c_err = 0.0

    for idx, (ep_id, rg) in enumerate(ep_pairs):
        cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
        if rg == "drift_surge_inf":
            cm, cc = build_v4_drift_surge_episode("train", ep_id, cfg)
        ns = "p1_credit_align_audit"
        tag = idx + 1

        c_cpg = ExactCreditCMDPCollector(v46_theta, 0.22, ns, tag, use_vq=True)
        c_nai = DelayedCreditCMDPCollector(v46_theta, 0.22, ns, tag, credit_mode="naive", use_vq=True)
        c_uni = DelayedCreditCMDPCollector(v46_theta, 0.22, ns, tag, credit_mode="uniform_k", lookback_k=3, use_vq=True)
        c_rd = DelayedCreditCMDPCollector(v46_theta, 0.22, ns, tag, credit_mode="learned_rd", use_vq=True)

        run_episode("train", ep_id, cfg, c_cpg, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
        run_episode("train", ep_id, cfg, c_nai, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
        run_episode("train", ep_id, cfg, c_uni, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
        run_episode("train", ep_id, cfg, c_rd, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
        c_nai.flush_residual_credit()
        c_uni.flush_residual_credit()
        c_rd.flush_residual_credit()
        if c_cpg.transitions:
            c_cpg.transitions[-1].step_reward += c_cpg._unattributed_async_rew

        red_r = redistribute_causal_window_rd(c_rd.raw_settled_async_r, c_rd.rd_feats, rd_psi_r, window=4)
        red_c = redistribute_causal_window_rd(c_rd.raw_settled_miss_c, c_rd.rd_feats, rd_psi_c, window=4)

        T = len(c_cpg.transitions)
        assert T == len(c_nai.transitions) == len(c_uni.transitions) == len(c_rd.transitions)

        tot_r_cpg = sum(tr.step_reward for tr in c_cpg.transitions)
        tot_r_nai = sum(tr.step_reward for tr in c_nai.transitions)
        tot_r_uni = sum(tr.step_reward for tr in c_uni.transitions)
        tot_r_rd = sum(tr.step_reward for tr in c_rd.transitions) + sum(red_r)
        max_r_err = max(max_r_err, abs(tot_r_cpg - tot_r_nai), abs(tot_r_cpg - tot_r_uni), abs(tot_r_cpg - tot_r_rd))

        tot_c_cpg = sum(tr.step_cost for tr in c_cpg.transitions)
        tot_c_nai = sum(tr.step_cost for tr in c_nai.transitions)
        tot_c_uni = sum(tr.step_cost for tr in c_uni.transitions)
        tot_c_rd = sum(tr.step_cost for tr in c_rd.transitions) + sum(red_c)
        max_c_err = max(max_c_err, abs(tot_c_cpg - tot_c_nai), abs(tot_c_cpg - tot_c_uni), abs(tot_c_cpg - tot_c_rd))

        # Pure async-reward component per step = step_reward - base_step_reward(c_rd before red_r)
        for t in range(T):
            base_r = c_rd.transitions[t].step_reward
            grants_all.append(float(c_nai.n_async_grants_t[t]))
            rew_cpg.append(c_cpg.transitions[t].step_reward - base_r)
            rew_naive.append(c_nai.transitions[t].step_reward - base_r)
            rew_unif.append(c_uni.transitions[t].step_reward - base_r)
            rew_rd.append(red_r[t])

    return {
        "n_episodes": len(ep_pairs),
        "n_transitions": len(grants_all),
        "max_undiscounted_reward_conservation_err": max_r_err,
        "max_undiscounted_cost_conservation_err": max_c_err,
        "pearson_r_naive": round(_pearson_r(grants_all, rew_naive), 4),
        "pearson_r_unifback3": round(_pearson_r(grants_all, rew_unif), 4),
        "pearson_r_learned_rd": round(_pearson_r(grants_all, rew_rd), 4),
        "pearson_r_cpg_credit": round(_pearson_r(grants_all, rew_cpg), 4),
    }


def _build_main_eval_jobs(bundle: dict, v46_b: dict, v45_b: dict, ckpts_e37: dict) -> List[tuple]:
    split = "dev"
    eps = P1_DEV64_EPISODES
    allow_cert = False
    jobs: List[tuple] = [
        ("CG_Type1_PF", -1, CGType1PFBaseline("cg_t1"), C8_SHIFTS, split, eps, allow_cert),
    ]
    mlp_fams = {
        "CPG_Credit": v46_b["checkpoints"]["ec_cppo_vq"],
        "Naive_Matched": bundle["checkpoints"]["naive_matched"],
        "Naive_LongGAE": bundle["checkpoints"]["naive_longgae"],
        "UnifBack_3": bundle["checkpoints"]["unifback_3"],
        "Learned_RD": bundle["checkpoints"]["learned_rd"],
        "CPPO_v45": v45_b["checkpoints"]["cppo_pid_bal_vq"],
        "CEM_MLP": ckpts_e37["bu4_hlg_buf_vq_rl"],
    }
    for fam, sd_map in mlp_fams.items():
        for sd in E3_SEEDS_10:
            th = sd_map[str(sd)]
            jobs.append((f"{fam}_r5", sd, OARCv3CleanPolicy(th, True, f"{fam}_r5_{sd}", "full", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, eps, allow_cert))
            jobs.append((f"{fam}_r3", sd, OARCv3CleanPolicy(th, True, f"{fam}_r3_{sd}", "full", C5_OARC_DYNV_R3_CFG), C8_SHIFTS, split, eps, allow_cert))

    for fam_key, arm_pref in (("linear_idx_cem", "LinearIdx_CEM"), ("linear_idx_cppo", "LinearIdx_CPPO")):
        sd_map = bundle["checkpoints"][fam_key]
        for sd in E3_SEEDS_10:
            w = sd_map[str(sd)]
            jobs.append((f"{arm_pref}_r5", sd, LinearIndexOARCPolicy(w, f"{arm_pref}_r5_{sd}", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, eps, allow_cert))
            jobs.append((f"{arm_pref}_r3", sd, LinearIndexOARCPolicy(w, f"{arm_pref}_r3_{sd}", C5_OARC_DYNV_R3_CFG), C8_SHIFTS, split, eps, allow_cert))

    for sd in E3_SEEDS_10:
        ps = bundle["checkpoints"]["hybrid_cg_strict_edf"][str(sd)]
        jobs.append(("Hybrid_CG_Strict_EDF", sd, HybridCGStrictTunedEDFPolicy(ps, f"hyb_st_{sd}"), C8_SHIFTS, split, eps, allow_cert))
        pl = bundle["checkpoints"]["hybrid_cg_slack_edf"][str(sd)]
        jobs.append(("Hybrid_CG_Slack_EDF_r5", sd, HybridCGSlackAwareTunedEDFPolicy(pl, f"hyb_sl5_{sd}", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, eps, allow_cert))
        jobs.append(("Hybrid_CG_Slack_EDF_r3", sd, HybridCGSlackAwareTunedEDFPolicy(pl, f"hyb_sl3_{sd}", C5_OARC_DYNV_R3_CFG), C8_SHIFTS, split, eps, allow_cert))
    return jobs


def _build_raw_jobs(bundle: dict, v46_b: dict, v45_b: dict, ckpts_e37: dict) -> List[tuple]:
    split, eps = "dev", P1_DEV64_EPISODES
    jobs: List[tuple] = []
    mlp_fams = {
        "CPG_Credit": v46_b["checkpoints"]["ec_cppo_vq"],
        "Naive_Matched": bundle["checkpoints"]["naive_matched"],
        "Naive_LongGAE": bundle["checkpoints"]["naive_longgae"],
        "UnifBack_3": bundle["checkpoints"]["unifback_3"],
        "Learned_RD": bundle["checkpoints"]["learned_rd"],
        "CPPO_v45": v45_b["checkpoints"]["cppo_pid_bal_vq"],
        "CEM_MLP": ckpts_e37["bu4_hlg_buf_vq_rl"],
    }
    for fam, sd_map in mlp_fams.items():
        for sd in E3_SEEDS_10:
            jobs.append((f"{fam}_Raw", sd, OARCv3CleanPolicy(sd_map[str(sd)], True, f"raw_{fam}_{sd}", "full", NO_BBF_RAW_CFG), split, eps))
    for fam_key, arm_pref in (("linear_idx_cem", "LinearIdx_CEM"), ("linear_idx_cppo", "LinearIdx_CPPO")):
        for sd in E3_SEEDS_10:
            jobs.append((f"{arm_pref}_Raw", sd, LinearIndexOARCPolicy(bundle["checkpoints"][fam_key][str(sd)], f"raw_{arm_pref}_{sd}", NO_BBF_RAW_CFG), split, eps))
    for sd in E3_SEEDS_10:
        jobs.append(("Hybrid_CG_Slack_EDF_Raw", sd, HybridCGSlackAwareTunedEDFPolicy(bundle["checkpoints"]["hybrid_cg_slack_edf"][str(sd)], f"raw_hyb_{sd}", NO_BBF_RAW_CFG), split, eps))
    return jobs


def _build_cf_jobs(bundle: dict, v46_b: dict, v45_b: dict, ckpts_e37: dict) -> List[tuple]:
    split, eps = "dev", P1_CF32_EPISODES
    cf_regs = ("nominal_inf", "imp_high_bler_20pct", "ood_sla_tighten_pure")
    jobs: List[tuple] = []
    mlp_fams = {
        "CPG_Credit": v46_b["checkpoints"]["ec_cppo_vq"],
        "Naive_Matched": bundle["checkpoints"]["naive_matched"],
        "Naive_LongGAE": bundle["checkpoints"]["naive_longgae"],
        "UnifBack_3": bundle["checkpoints"]["unifback_3"],
        "Learned_RD": bundle["checkpoints"]["learned_rd"],
        "CPPO_v45": v45_b["checkpoints"]["cppo_pid_bal_vq"],
        "CEM_MLP": ckpts_e37["bu4_hlg_buf_vq_rl"],
    }
    for fam, sd_map in mlp_fams.items():
        for sd in V45_SEEDS_5:
            th = sd_map[str(sd)]
            for rg in cf_regs:
                jobs.append((f"{fam}_r5", sd, CounterfactualAuditPolicy(th, f"cf5_{fam}_{sd}", C7_OARC_DYNV_R5_CFG), rg, split, eps))
                jobs.append((f"{fam}_r3", sd, CounterfactualAuditPolicy(th, f"cf3_{fam}_{sd}", C5_OARC_DYNV_R3_CFG), rg, split, eps))
    for fam_key, arm_pref in (("linear_idx_cem", "LinearIdx_CEM"), ("linear_idx_cppo", "LinearIdx_CPPO")):
        for sd in V45_SEEDS_5:
            w = bundle["checkpoints"][fam_key][str(sd)]
            for rg in cf_regs:
                jobs.append((f"{arm_pref}_r5", sd, LinearCounterfactualAuditPolicy(w, f"cf5_{arm_pref}_{sd}", C7_OARC_DYNV_R5_CFG), rg, split, eps))
                jobs.append((f"{arm_pref}_r3", sd, LinearCounterfactualAuditPolicy(w, f"cf3_{arm_pref}_{sd}", C5_OARC_DYNV_R3_CFG), rg, split, eps))
    for sd in V45_SEEDS_5:
        pl = bundle["checkpoints"]["hybrid_cg_slack_edf"][str(sd)]
        for rg in cf_regs:
            jobs.append(("Hybrid_CG_Slack_EDF_r5", sd, HybridSlackCounterfactualAuditPolicy(pl, f"cf5_hyb_{sd}", C7_OARC_DYNV_R5_CFG), rg, split, eps))
            jobs.append(("Hybrid_CG_Slack_EDF_r3", sd, HybridSlackCounterfactualAuditPolicy(pl, f"cf3_hyb_{sd}", C5_OARC_DYNV_R3_CFG), rg, split, eps))
    return jobs


def _stress3_by_ep(sh_ep_arm: dict) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for sd_k, rg_map in sh_ep_arm.items():
        ep_ids = sorted(rg_map[C5_STRESS_3[0]].keys(), key=int)
        out[sd_k] = {
            ep_k: sum(rg_map[rg][ep_k]["all_met"] for rg in C5_STRESS_3) / float(len(C5_STRESS_3))
            for ep_k in ep_ids
        }
    return out


def run_p1_evaluation(max_workers: int = 16) -> dict:
    verify_all_83_prior_locks_untouched()
    t0 = time.perf_counter()
    bundle = json.loads(P1_TRAIN_BUNDLE.read_text(encoding="utf-8"))
    v46_b = json.loads(V46_TRAINED_BUNDLE.read_text(encoding="utf-8"))
    v45_b = json.loads(V45_TRAINED_BUNDLE.read_text(encoding="utf-8"))
    ckpts_e37 = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]

    p_main = P1_OUT_DIR / "p1_part_main_dev64.json"
    p_raw = P1_OUT_DIR / "p1_part_raw_dev64.json"
    p_cf = P1_OUT_DIR / "p1_part_cf_dev32.json"

    if p_main.exists():
        d_m = json.loads(p_main.read_text(encoding="utf-8"))
        ind_raw, ind_ep, sh_raw, sh_ep = d_m["ind_raw"], d_m["ind_ep"], d_m["sh_raw"], d_m["sh_ep"]
        print("[P1 EVAL] Loaded cached main DEV64 results.", flush=True)
    else:
        t1 = time.perf_counter()
        jobs = _build_main_eval_jobs(bundle, v46_b, v45_b, ckpts_e37)
        ind_raw, ind_ep, sh_raw, sh_ep = {}, {}, {}, {}
        print(f"[P1 EVAL] Running main DEV [1016..1079] (N=64) evaluation: {len(jobs)} jobs...", flush=True)
        done = 0
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, i3, ie, sa, se in pool.map(_c8_main_worker, jobs):
                ind_raw.setdefault(arm, {})[str(sd)] = i3
                ind_ep.setdefault(arm, {})[str(sd)] = ie
                sh_raw.setdefault(arm, {})[str(sd)] = sa
                sh_ep.setdefault(arm, {})[str(sd)] = se
                done += 1
                if done % 24 == 0 or done == len(jobs):
                    print(f"  [Main DEV64] {done}/{len(jobs)} done ({time.perf_counter() - t1:.1f}s)", flush=True)
        write_json(p_main, {"ind_raw": ind_raw, "ind_ep": ind_ep, "sh_raw": sh_raw, "sh_ep": sh_ep})

    if p_raw.exists():
        d_r = json.loads(p_raw.read_text(encoding="utf-8"))
        raw_agg, raw_ep = d_r["raw_agg"], d_r["raw_ep"]
        print("[P1 EVAL] Loaded cached raw No-BBF DEV64 results.", flush=True)
    else:
        t2 = time.perf_counter()
        r_jobs = _build_raw_jobs(bundle, v46_b, v45_b, ckpts_e37)
        raw_by_sd, raw_ep = {}, {}
        print(f"[P1 EVAL] Running barrier-free No-BBF DEV64 eval: {len(r_jobs)} jobs...", flush=True)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, agg_d, ep_d in pool.map(_raw_indist_worker, r_jobs):
                raw_by_sd.setdefault(arm, {})[str(sd)] = agg_d
                raw_ep.setdefault(arm, {})[str(sd)] = ep_d
        raw_agg = {}
        for arm, sd_map in raw_by_sd.items():
            vals = list(sd_map.values())
            n = float(len(vals))
            raw_agg[arm] = {
                "n_seeds": len(vals),
                "all_met": round(sum(v["all_met"] for v in vals) / n, 5),
                "sf": round(sum(v["sf"] for v in vals) / n, 6),
                "async": round(sum(v["async"] for v in vals) / n, 5),
                "wue": round(sum(v["wue"] for v in vals) / n, 5),
            }
        write_json(p_raw, {"raw_agg": raw_agg, "raw_ep": raw_ep})
        print(f"[P1 EVAL] Barrier-free No-BBF saved in {time.perf_counter() - t2:.1f}s.", flush=True)

    if p_cf.exists():
        cf_agg = json.loads(p_cf.read_text(encoding="utf-8"))
        print("[P1 EVAL] Loaded cached counterfactual audit.", flush=True)
    else:
        t3 = time.perf_counter()
        cf_jobs = _build_cf_jobs(bundle, v46_b, v45_b, ckpts_e37)
        cf_bkt: Dict[str, Dict[str, List[dict]]] = {}
        print(f"[P1 EVAL] Running counterfactual barrier override audit (N=32, 5 seeds): {len(cf_jobs)} jobs...", flush=True)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, rg, sd, rates in pool.map(_p1_cf_audit_worker, cf_jobs):
                cf_bkt.setdefault(arm, {}).setdefault(rg, []).append(rates)
        cf_agg = {}
        for arm, rg_map in cf_bkt.items():
            cf_agg[arm] = {}
            for rg, rows in rg_map.items():
                n = float(len(rows))
                keys = list(rows[0].keys())
                cf_agg[arm][rg] = {k: round(sum(r[k] for r in rows) / n, 5) for k in keys}
        write_json(p_cf, cf_agg)
        print(f"[P1 EVAL] Counterfactual audit saved in {time.perf_counter() - t3:.1f}s.", flush=True)

    # Credit alignment audit on TRAIN using seed 11 weights + trained RD predictors
    rd_meta_11 = bundle["meta"]["learned_rd"]["11"]
    credit_align = audit_train_credit_alignment(
        v46_b["checkpoints"]["ec_cppo_vq"]["11"],
        rd_meta_11["rd_psi_r"],
        rd_meta_11["rd_psi_c"],
    )

    # Aggregate core metrics (exact v4.6 / C8 schemas)
    ind_agg = _agg_arms(ind_raw)
    sh_agg = _agg_shifts(sh_raw, C8_SHIFTS)
    miss_break = {arm: compute_miss_consequence_breakdown(ind_ep[arm]) for arm in ind_ep}

    # Statistical tests: Family 1 (P1-1 Delayed Credit) & Family 2 (P1-2 Linear Index / Hybrid)
    episodes = P1_DEV64_EPISODES

    def _ind_cl(arm: str, key: str) -> List[List[float]]:
        if "-1" in ind_ep[arm]:
            return [_cluster_ind_by_ep(ind_ep[arm]["-1"], episodes, key)]
        return [_cluster_ind_by_ep(ind_ep[arm][str(sd)], episodes, key) for sd in E3_SEEDS_10]

    def _s3_cl(arm: str) -> List[List[float]]:
        if "-1" in sh_ep[arm]:
            return [[sum(sh_ep[arm]["-1"][rg][i]["met"] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))]]
        return [[sum(sh_ep[arm][str(sd)][rg][i]["met"] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))] for sd in E3_SEEDS_10]

    p1_1_tests = {
        "P11_CPG_vs_NaiveMatched_r5_async": clustered_paired_bootstrap_es(_ind_cl("CPG_Credit_r5", "async"), _ind_cl("Naive_Matched_r5", "async"), 4000, 1101),
        "P11_CPG_vs_NaiveLongGAE_r5_async": clustered_paired_bootstrap_es(_ind_cl("CPG_Credit_r5", "async"), _ind_cl("Naive_LongGAE_r5", "async"), 4000, 1102),
        "P11_CPG_vs_UnifBack3_r5_async": clustered_paired_bootstrap_es(_ind_cl("CPG_Credit_r5", "async"), _ind_cl("UnifBack_3_r5", "async"), 4000, 1103),
        "P11_CPG_vs_LearnedRD_r5_async": clustered_paired_bootstrap_es(_ind_cl("CPG_Credit_r5", "async"), _ind_cl("Learned_RD_r5", "async"), 4000, 1104),
        "P11_CPG_vs_NaiveMatched_r3_async": clustered_paired_bootstrap_es(_ind_cl("CPG_Credit_r3", "async"), _ind_cl("Naive_Matched_r3", "async"), 4000, 1105),
        "P11_CPG_vs_NaiveLongGAE_r3_async": clustered_paired_bootstrap_es(_ind_cl("CPG_Credit_r3", "async"), _ind_cl("Naive_LongGAE_r3", "async"), 4000, 1106),
        "P11_CPG_vs_UnifBack3_r3_async": clustered_paired_bootstrap_es(_ind_cl("CPG_Credit_r3", "async"), _ind_cl("UnifBack_3_r3", "async"), 4000, 1107),
        "P11_CPG_vs_LearnedRD_r3_async": clustered_paired_bootstrap_es(_ind_cl("CPG_Credit_r3", "async"), _ind_cl("Learned_RD_r3", "async"), 4000, 1108),
        "P11_CPG_vs_NaiveMatched_r5_stress3": clustered_paired_bootstrap_es(_s3_cl("CPG_Credit_r5"), _s3_cl("Naive_Matched_r5"), 4000, 1109),
        "P11_CPG_vs_LearnedRD_r5_stress3": clustered_paired_bootstrap_es(_s3_cl("CPG_Credit_r5"), _s3_cl("Learned_RD_r5"), 4000, 1110),
    }
    _apply_holm_inplace(p1_1_tests)

    p1_2_tests = {
        "P12_MLP_vs_LinearCEM_r5_async": clustered_paired_bootstrap_es(_ind_cl("CPG_Credit_r5", "async"), _ind_cl("LinearIdx_CEM_r5", "async"), 4000, 1201),
        "P12_MLP_vs_LinearCPPO_r5_async": clustered_paired_bootstrap_es(_ind_cl("CPG_Credit_r5", "async"), _ind_cl("LinearIdx_CPPO_r5", "async"), 4000, 1202),
        "P12_LinearCPPO_vs_LinearCEM_r5_async": clustered_paired_bootstrap_es(_ind_cl("LinearIdx_CPPO_r5", "async"), _ind_cl("LinearIdx_CEM_r5", "async"), 4000, 1203),
        "P12_MLP_vs_HybridSlack_r5_async": clustered_paired_bootstrap_es(_ind_cl("CPG_Credit_r5", "async"), _ind_cl("Hybrid_CG_Slack_EDF_r5", "async"), 4000, 1204),
        "P12_MLP_vs_HybridStrict_r5_async": clustered_paired_bootstrap_es(_ind_cl("CPG_Credit_r5", "async"), _ind_cl("Hybrid_CG_Strict_EDF", "async"), 4000, 1205),
        "P12_MLP_vs_LinearCEM_r3_async": clustered_paired_bootstrap_es(_ind_cl("CPG_Credit_r3", "async"), _ind_cl("LinearIdx_CEM_r3", "async"), 4000, 1206),
        "P12_MLP_vs_LinearCPPO_r3_async": clustered_paired_bootstrap_es(_ind_cl("CPG_Credit_r3", "async"), _ind_cl("LinearIdx_CPPO_r3", "async"), 4000, 1207),
        "P12_MLP_vs_HybridSlack_r3_async": clustered_paired_bootstrap_es(_ind_cl("CPG_Credit_r3", "async"), _ind_cl("Hybrid_CG_Slack_EDF_r3", "async"), 4000, 1208),
        "P12_MLP_vs_LinearCEM_r5_stress3": clustered_paired_bootstrap_es(_s3_cl("CPG_Credit_r5"), _s3_cl("LinearIdx_CEM_r5"), 4000, 1209),
        "P12_MLP_vs_HybridSlack_r5_stress3": clustered_paired_bootstrap_es(_s3_cl("CPG_Credit_r5"), _s3_cl("Hybrid_CG_Slack_EDF_r5"), 4000, 1210),
    }
    _apply_holm_inplace(p1_2_tests)

    # Pre-registered Gate evaluation
    def _s3(arm: str) -> float:
        return sum(sh_agg[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0

    p11_base_arms = ("Naive_Matched_r5", "Naive_LongGAE_r5", "UnifBack_3_r5", "Learned_RD_r5")
    p11_primary_keys = (
        "P11_CPG_vs_NaiveMatched_r5_async",
        "P11_CPG_vs_NaiveLongGAE_r5_async",
        "P11_CPG_vs_UnifBack3_r5_async",
        "P11_CPG_vs_LearnedRD_r5_async",
    )
    best_p11_base_s3 = max(_s3(a) for a in p11_base_arms)
    cpg_ovr = cf_agg["CPG_Credit_r5"]["nominal_inf"]["cbf_true_override_frac"]
    min_base_ovr = min(cf_agg[a]["nominal_inf"]["cbf_true_override_frac"] for a in p11_base_arms)

    gate_p1_1 = {
        "all_4_r5_async_holm_sig_pos": all(
            p1_1_tests[k]["mean_diff"] > 0.0 and p1_1_tests[k]["ci95_low"] > 0.0 and p1_1_tests[k]["sig_holm_005"]
            for k in p11_primary_keys
        ),
        "cpg_r5_met_ge_995": ind_agg["CPG_Credit_r5"]["all_slas_met_frac_mean"] >= 0.995,
        "cpg_r5_stress3_noninf": _s3("CPG_Credit_r5") >= best_p11_base_s3 - 0.015,
        "cpg_r5_lower_cbf_override_than_all_4": cpg_ovr < min_base_ovr,
        "cpg_r5_cbf_override": round(cpg_ovr, 4),
        "best_baseline_r5_cbf_override": round(min_base_ovr, 4),
    }
    gate_p1_1["PASS"] = (
        gate_p1_1["all_4_r5_async_holm_sig_pos"]
        and gate_p1_1["cpg_r5_met_ge_995"]
        and gate_p1_1["cpg_r5_stress3_noninf"]
    )

    d_lin = p1_2_tests["P12_MLP_vs_LinearCEM_r5_async"]
    d_hyb = p1_2_tests["P12_MLP_vs_HybridSlack_r5_async"]
    gate_p1_2 = {
        "delta_vs_linear_cem_r5_pp": round(d_lin["mean_diff"] * 100.0, 2),
        "delta_vs_linear_cem_r5_gt_1pp_sig": (d_lin["mean_diff"] > 0.01) and bool(d_lin["sig_holm_005"]),
        "delta_vs_hybrid_slack_r5_pp": round(d_hyb["mean_diff"] * 100.0, 2),
        "delta_vs_hybrid_slack_r5_gt_1pp_sig": (d_hyb["mean_diff"] > 0.01) and bool(d_hyb["sig_holm_005"]),
        "delta_vs_linear_cppo_r5_pp": round(p1_2_tests["P12_MLP_vs_LinearCPPO_r5_async"]["mean_diff"] * 100.0, 2),
        "delta_vs_hybrid_strict_r5_pp": round(p1_2_tests["P12_MLP_vs_HybridStrict_r5_async"]["mean_diff"] * 100.0, 2),
        "FULL_ASYNC_CLAIM_SUPPORTED": (
            (d_lin["mean_diff"] > 0.01 and bool(d_lin["sig_holm_005"]))
            and (d_hyb["mean_diff"] > 0.01 and bool(d_hyb["sig_holm_005"]))
        ),
    }

    summary = {
        "eval_split": "DEV[1016..1079]_N64_UNTOUCHED_ZERO_CERT_ACCESS",
        "cf_split": "DEV[1016..1047]_N32_5SEEDS",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "longgae_selected": bundle["longgae_selected"],
        "credit_alignment_train": credit_align,
        "ind_agg": ind_agg,
        "sh_agg": sh_agg,
        "raw_nobbf_agg": raw_agg,
        "cf_agg": cf_agg,
        "miss_breakdown": miss_break,
        "p1_1_tests": p1_1_tests,
        "p1_2_tests": p1_2_tests,
        "gate_p1_1": gate_p1_1,
        "gate_p1_2": gate_p1_2,
        "train_wall_summary": {
            fam: round(sum(m["wall_seconds"] for m in sdm.values()) / max(1, len(sdm)), 1)
            for fam, sdm in bundle["meta"].items()
        },
    }
    write_json(P1_OUT_DIR / "summary_p1_1_2.json", summary)
    _write_markdown_report(summary, P1_OUT_DIR / "REPORT_P1_1_2.md")
    print(f"[P1 EVAL] Done in {summary['elapsed_seconds']}s | Gate_P1_1={gate_p1_1['PASS']} | Gate_P1_2_Full={gate_p1_2['FULL_ASYNC_CLAIM_SUPPORTED']}", flush=True)
    return summary


def _fmt_test_row(name: str, t: dict) -> str:
    return (
        f"| `{name}` | {t['mean_diff']*100:+.2f} pp | [{t['ci95_low']*100:+.2f}, {t['ci95_high']*100:+.2f}] pp | "
        f"`{t['ep_win_tie_loss']}` | `{t['boot_p_raw_str']}` | **`{t['p_holm_str']}`** | `{t['sig_holm_005']}` |"
    )


def _write_markdown_report(s: dict, out_path: Path) -> None:
    ind, sh, raw, cf, mb = s["ind_agg"], s["sh_agg"], s["raw_nobbf_agg"], s["cf_agg"], s["miss_breakdown"]
    def _s3(a: str) -> float:
        return sum(sh[rg][a]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0

    lines: List[str] = [
        "# P1-1 & P1-2 Study Report — Untouched `DEV [1016..1079]` (`N = 64`, ZERO `CERT` Access)",
        "",
        f"- **Eval Elapsed**: `{s['elapsed_seconds']} s` | **83/83 Prior Frozen Locks**: Intact | **`CERT [2000..2999]`**: Hard-Locked (`allow_cert=False`)",
        f"- **`Naive_LongGAE` Selection (strictly on `TRAIN [900..911]`)**: `{s['longgae_selected']}`",
        f"- **Pre-Registered Gate P1-1 (Mainline A Make-or-Break)**: **`{s['gate_p1_1']['PASS']}`** (`{s['gate_p1_1']}`)",
        f"- **Pre-Registered Gate P1-2 ('Why RL?' Async > +1 pp vs Linear & Hybrid)**: **`{s['gate_p1_2']['FULL_ASYNC_CLAIM_SUPPORTED']}`** (`{s['gate_p1_2']}`)",
        "",
        "## 1. Study P1-1: `CPG-Credit` vs. Exact-Trainer Generic Delayed-Credit Baselines (`10` Seeds, `960` Eps)",
        "",
        "| Arm | Met% | Slips | Async% | W-UE% | PLC P99 (ms) | `BLER20` | `OLLA` | `Recov28%` | **3-Stress** | `Tighten` | Nom `CBF Ovr%` | Nom `RL-Unch%` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    p11_rows = [
        "CPG_Credit_r5", "Naive_Matched_r5", "Naive_LongGAE_r5", "UnifBack_3_r5", "Learned_RD_r5", "CPPO_v45_r5",
        "CPG_Credit_r3", "Naive_Matched_r3", "Naive_LongGAE_r3", "UnifBack_3_r3", "Learned_RD_r3", "CPPO_v45_r3",
    ]
    for arm in p11_rows:
        r = ind[arm]
        m = mb[arm]
        c = cf[arm]["nominal_inf"]
        ps = f"{r['plc_p99_survival_ms_mean']:.2f}" if r.get("plc_p99_survival_ms_mean") is not None else ">100"
        lines.append(
            f"| `{arm}` | {r['all_slas_met_frac_mean']*100:.1f}% | {m['slipped_episodes']}/{m['total_rollouts']} | "
            f"**{r['async_event_rate_mean']*100:.2f}%** | {r['async_worst_ue_mean']*100:.2f}% | {ps} | "
            f"{sh['imp_high_bler_20pct'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh['phy_olla_inspired_shock'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh['ns_bler_recover_28pct_10s'][arm]['all_slas_met_frac_mean']*100:.1f}% | **{_s3(arm)*100:.1f}%** | "
            f"{sh['ood_sla_tighten_pure'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"**{c['cbf_true_override_frac']*100:.2f}%** | {c['rl_unchanged_grant_frac']*100:.2f}% |"
        )

    lines += [
        "",
        "### P1-1 `TRAIN` Credit-Alignment Audit (Exact Undiscounted Conservation & Action–Reward Pearson `r`)",
        "",
        f"- Max reward conservation error: **`{s['credit_alignment_train']['max_undiscounted_reward_conservation_err']:.2e}`** | Max cost conservation error: **`{s['credit_alignment_train']['max_undiscounted_cost_conservation_err']:.2e}`**",
        f"- Action–reward Pearson `r` (`{s['credit_alignment_train']['n_transitions']}` steps): `Naive = {s['credit_alignment_train']['pearson_r_naive']}` | `UnifBack-3 = {s['credit_alignment_train']['pearson_r_unifback3']}` | `Learned-RD = {s['credit_alignment_train']['pearson_r_learned_rd']}` | **`CPG-Credit = {s['credit_alignment_train']['pearson_r_cpg_credit']}`**",
        "",
        "### P1-1 Statistical Tests (Clustered Paired Bootstrap, 4,000 Resamples, Family Holm FWER <= 0.05)",
        "",
        "| Test | Mean Diff | 95% CI | Ep W/T/L | Raw p | Family Holm | Sig |",
        "|---|---:|---|---:|---:|---:|:---:|",
    ]
    for k, t in s["p1_1_tests"].items():
        lines.append(_fmt_test_row(k, t))

    lines += [
        "",
        "## 2. Study P1-2: 'Why RL?' — Equal-Budget Linear Priority Index & Practical Hybrid CG+EDF (`10` Seeds)",
        "",
        "| Arm | Params | Budget | Met% | Slips | Async% | W-UE% | PLC P99 | **3-Stress** | `Tighten` | Nom `CBF Ovr%` | Nom `RL-Unch%` |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    p12_spec = [
        ("CPG_Credit_r5", 225, "960 ep"),
        ("LinearIdx_CPPO_r5", 40, "960 ep"),
        ("LinearIdx_CEM_r5", 40, "968 ep"),
        ("CEM_MLP_r5", 225, "968 ep"),
        ("Hybrid_CG_Slack_EDF_r5", 14, "968 ep"),
        ("Hybrid_CG_Strict_EDF", 10, "968 ep"),
        ("CG_Type1_PF", 0, "0 ep"),
        ("CPG_Credit_r3", 225, "960 ep"),
        ("LinearIdx_CPPO_r3", 40, "960 ep"),
        ("LinearIdx_CEM_r3", 40, "968 ep"),
        ("CEM_MLP_r3", 225, "968 ep"),
        ("Hybrid_CG_Slack_EDF_r3", 14, "968 ep"),
    ]
    for arm, np_, bud in p12_spec:
        r = ind[arm]
        m = mb[arm]
        ps = f"{r['plc_p99_survival_ms_mean']:.2f}" if r.get("plc_p99_survival_ms_mean") is not None else ">100"
        if arm in cf:
            ovr_s = f"**{cf[arm]['nominal_inf']['cbf_true_override_frac']*100:.2f}%**"
            unc_s = f"{cf[arm]['nominal_inf']['rl_unchanged_grant_frac']*100:.2f}%"
        else:
            ovr_s, unc_s = "N/A (Hard CG)", "N/A"
        lines.append(
            f"| `{arm}` | {np_} | {bud} | {r['all_slas_met_frac_mean']*100:.1f}% | {m['slipped_episodes']}/{m['total_rollouts']} | "
            f"**{r['async_event_rate_mean']*100:.2f}%** | {r['async_worst_ue_mean']*100:.2f}% | {ps} | "
            f"**{_s3(arm)*100:.1f}%** | {sh['ood_sla_tighten_pure'][arm]['all_slas_met_frac_mean']*100:.1f}% | {ovr_s} | {unc_s} |"
        )

    lines += [
        "",
        "### P1-2 Statistical Tests (Clustered Paired Bootstrap, 4,000 Resamples, Family Holm FWER <= 0.05)",
        "",
        "| Test | Mean Diff | 95% CI | Ep W/T/L | Raw p | Family Holm | Sig |",
        "|---|---:|---|---:|---:|---:|:---:|",
    ]
    for k, t in s["p1_2_tests"].items():
        lines.append(_fmt_test_row(k, t))

    lines += [
        "",
        "## 3. Raw Barrier-Free (`No-BBF`, `r_min = -1, DynV = False`) Performance on `DEV [1016..1079]` (`N = 64`)",
        "",
        "| Arm (`10` Seeds, Zero Deployment Filter) | Raw All-Met% | Raw Shortfall | Raw Async% | Raw W-UE% |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in (
        "CPG_Credit_Raw", "Naive_Matched_Raw", "Naive_LongGAE_Raw", "UnifBack_3_Raw", "Learned_RD_Raw",
        "CPPO_v45_Raw", "CEM_MLP_Raw", "LinearIdx_CPPO_Raw", "LinearIdx_CEM_Raw", "Hybrid_CG_Slack_EDF_Raw",
    ):
        r = raw[arm]
        lines.append(f"| `{arm}` | **{r['all_met']*100:.2f}%** | {r['sf']:.5f} | **{r['async']*100:.2f}%** | {r['wue']*100:.2f}% |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.train:
        run_p1_training(max_workers=args.workers)
    if args.eval:
        run_p1_evaluation(max_workers=args.workers)
    if not args.train and not args.eval:
        run_p1_training(max_workers=args.workers)
        run_p1_evaluation(max_workers=args.workers)


if __name__ == "__main__":
    main()
