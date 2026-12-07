r"""v8 Stage 1 & Stage 2 Development Probe (`TRAIN [0..911] -> DEV64 [1016..1079]`, ZERO `CERT` Access).

Evaluates `PredVQ-RL` (both with standard features and with `PureContract` class-label masking)
against `StaticClassCredit_CPT_Only`, `HARQSlack_AnalyticTau`, and `Unconditional_U1` across all 4
timing/arrival configurations (`cfg1_colocated_k2`, `cfg2_splitmac_k3`, `cfg3_mixed_intraclass`,
`cfg4_continuous_nonaligned`), AND evaluates multi-scale `PredVQ-RL` (`0.00%` override) + single-model
risk-conditioned Pareto curve (`s in {0.6, 0.85, 1.0, 1.35, 1.75}`) on `DEV64` (`nom_16ue`, `scale_24ue`,
`scale_32ue`, `congested_32ue`, `InF-BLER20`, `OLLA-Shock`, `EESM-BLER20`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, make_v4_cell_config, write_json
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import make_scaled_cell_config
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import clustered_paired_bootstrap_es
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import make_congested_scaled_cell_config
from r20_6g_tsn.std_rl.v7_oarc_v5_core import make_v7_phy_channel
from r20_6g_tsn.std_rl.run_p1_1_2_study import P1_DEV64_EPISODES
from r20_6g_tsn.std_rl.v5_1_unified_dev64_study import clustered_mean_ci95
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import make_indep_eesm_cfg_and_channel, run_episode_indep_eesm
from r20_6g_tsn.std_rl.v8_baselines_and_c99 import (
    HardPLCPredVQHybridPolicy,
    LinearIdxV8Policy,
    PredVQv8NativeC99Policy,
    compile_v8_c99_kernel,
    train_linear_v8_cem_seed,
)
from r20_6g_tsn.std_rl.v8_predvq_core import (
    PredVQCausalPolicy,
    build_nonaligned_phase_messages,
    make_timing_regime_cell_config,
    run_episode_with_tscai_bats,
    train_v8_policy_seed,
)


TIMING_CFGS_4 = (
    "cfg1_colocated_k2",
    "cfg2_splitmac_k3",
    "cfg3_mixed_intraclass",
    "cfg4_continuous_nonaligned",
)

STAGE1_ARMS_5 = (
    ("PredVQ_RL", "pred_vq", False),
    ("PredVQ_PureContract", "pred_vq", True),
    ("StaticClass_CPT_Only", "static_class_plc", False),
    ("HARQSlack_AnalyticTau", "harq_slack", False),
    ("Unconditional_U1", "uncond_u1", False),
)


def _eval_timing_arm_worker(args: Tuple[str, str, str, bool, int, bool]) -> Tuple[str, str, int, dict]:
    rg_tag, arm_nm, coll_mode, mask_cls, seed, smoke = args
    th_best, th_final, meta = train_v8_policy_seed(
        seed=seed,
        collector_mode=coll_mode,
        timing_regime=rg_tag,
        enable_risk_conditioning=(coll_mode == "pred_vq"),
        enable_multiscale_dr=False,
        mask_class_identity=mask_cls,
        smoke=smoke,
    )
    pol_mode = "pred_vq" if coll_mode == "pred_vq" else "settled_vq"
    pol = PredVQv8NativeC99Policy(
        th_best, name=f"{arm_nm}_s{seed}", mode=pol_mode, fixed_risk_s=None,
        mask_class_identity=mask_cls, enable_la_vq_term=True,
    )
    sc = SeedSplitConfig()
    eval_cfg = make_timing_regime_cell_config(rg_tag, 5_000_000_000)
    bler_cfg = replace(eval_cfg, channel=replace(eval_cfg.channel, bler_init=0.20, min_mcs=5))
    nonaligned = rg_tag == "cfg4_continuous_nonaligned"
    eps = P1_DEV64_EPISODES[:8] if smoke else P1_DEV64_EPISODES

    nom_sla, nom_asy, nom_wue, bler_sla = [], [], [], []
    for ep in eps:
        cm, bats = (build_nonaligned_phase_messages("dev", ep, eval_cfg) if nonaligned else (None, None))
        r_nom = run_episode_with_tscai_bats("dev", ep, eval_cfg, pol, sc, False, bats_ns=bats, custom_messages=cm)
        nom_sla.append(1.0 if r_nom.all_protected_slas_met else 0.0)
        nom_asy.append(r_nom.class_timely_rate["async_event"])
        nom_wue.append(r_nom.class_worst_ue_rate["async_event"])

        r_bl = run_episode_with_tscai_bats("dev", ep, bler_cfg, pol, sc, False, bats_ns=bats, custom_messages=cm)
        bler_sla.append(1.0 if r_bl.all_protected_slas_met else 0.0)

    return rg_tag, arm_nm, seed, {
        "meta": meta,
        "theta_best": th_best,
        "theta_final": th_final,
        "ep_nom_sla": nom_sla,
        "ep_nom_asy": nom_asy,
        "ep_nom_wue": nom_wue,
        "ep_bler20_sla": bler_sla,
    }


def _eval_multiscale_pareto_worker(args: Tuple[int, bool]) -> Tuple[int, dict]:
    seed, smoke = args
    th_best, th_final, meta = train_v8_policy_seed(
        seed=seed,
        collector_mode="pred_vq",
        timing_regime="cfg1_colocated_k2",
        enable_risk_conditioning=True,
        enable_multiscale_dr=True,
        mask_class_identity=False,
        smoke=smoke,
    )
    sc = SeedSplitConfig()
    eps = P1_DEV64_EPISODES[:8] if smoke else P1_DEV64_EPISODES
    cfg16 = make_v4_cell_config()
    cfg16_bl20 = replace(cfg16, channel=replace(cfg16.channel, bler_init=0.20, min_mcs=5))
    cfg24_ab = make_scaled_cell_config("bw30_24ue")
    cfg32_ab = make_scaled_cell_config("bw40_32ue")
    cfg32_cg = make_congested_scaled_cell_config("congested_32ue")

    out: Dict[str, dict] = {"meta": meta, "theta_best": th_best}
    # Evaluate adaptive `s(b)` + 3 representative fixed Pareto `s` points (`0.00, 1.00, 1.70`)
    for s_tag, s_val in [("adapt", None), ("s0.00", 0.00), ("s1.00", 1.00), ("s1.70", 1.70)]:
        pol = PredVQv8NativeC99Policy(th_best, name=f"ms_predvq_{s_tag}", mode="pred_vq", fixed_risk_s=s_val)
        n_sla, n_asy, bl_sla, olla_sla, eesm_sla = [], [], [], [], []
        for ep in eps:
            rn = run_episode("dev", ep, cfg16, pol, sc, False)
            n_sla.append(1.0 if rn.all_protected_slas_met else 0.0)
            n_asy.append(rn.class_timely_rate["async_event"])

            rb = run_episode("dev", ep, cfg16_bl20, pol, sc, False)
            bl_sla.append(1.0 if rb.all_protected_slas_met else 0.0)

            from r20_6g_tsn.hetero_vq.c3_realism_and_baselines_v4 import OLLAInspiredChannel
            ch_o = OLLAInspiredChannel("dev", ep, cfg16.num_ues, cfg16.total_batches, cfg16.channel)
            ro = run_episode("dev", ep, cfg16, pol, sc, False, custom_channel=ch_o)
            olla_sla.append(1.0 if ro.all_protected_slas_met else 0.0)

            ce, che = make_indep_eesm_cfg_and_channel("eesm_bler20", "dev", ep)
            re_res = run_episode_indep_eesm("dev", ep, ce, pol, sc, che, False)
            eesm_sla.append(1.0 if re_res.all_protected_slas_met else 0.0)

        d_tag = {
            "nom_sla": n_sla, "nom_asy": n_asy, "bler20_sla": bl_sla,
            "olla_sla": olla_sla, "eesm_bler20_sla": eesm_sla,
        }
        if s_tag == "adapt":
            s24, s32, c32 = [], [], []
            for ep in eps:
                s24.append(run_episode("dev", ep, cfg24_ab, pol, sc, False).class_timely_rate["async_event"])
                s32.append(run_episode("dev", ep, cfg32_ab, pol, sc, False).class_timely_rate["async_event"])
                c32.append(run_episode("dev", ep, cfg32_cg, pol, sc, False).class_timely_rate["async_event"])
            d_tag["scale_24ue_asy"] = s24
            d_tag["scale_32ue_asy"] = s32
            d_tag["congested_32ue_asy"] = c32
        out[s_tag] = d_tag

    # Also evaluate `HardPLC+PredVQ` hybrid on `nom_16ue` & `PLC-Heavy`
    from r20_6g_tsn.hetero_vq.external_validity_c6_v4 import make_shifted_mix_cfg
    cfg_plch = make_shifted_mix_cfg("mix_plc_heavy")
    pol_adapt = PredVQv8NativeC99Policy(th_best, name="ms_predvq_adapt", mode="pred_vq", fixed_risk_s=None)
    pol_hplc = HardPLCPredVQHybridPolicy(th_best, name="ms_hplc_predvq", mode="pred_vq", fixed_risk_s=None)

    out["adapt"]["plc_heavy_asy"] = [run_episode("dev", ep, cfg_plch, pol_adapt, sc, False).class_timely_rate["async_event"] for ep in eps]
    hp_nom = [run_episode("dev", ep, cfg16, pol_hplc, sc, False) for ep in eps]
    out["hplc_hybrid"] = {
        "nom_sla": [1.0 if r.all_protected_slas_met else 0.0 for r in hp_nom],
        "nom_asy": [r.class_timely_rate["async_event"] for r in hp_nom],
        "plc_heavy_asy": [run_episode("dev", ep, cfg_plch, pol_hplc, sc, False).class_timely_rate["async_event"] for ep in eps],
    }
    return seed, out


def _eval_linear_v8_worker(args: Tuple[int, bool]) -> Tuple[int, dict]:
    seed, smoke = args
    sc = SeedSplitConfig()
    eps = P1_DEV64_EPISODES[:8] if smoke else P1_DEV64_EPISODES
    cfg16 = make_v4_cell_config()
    cfg16_bl20 = replace(cfg16, channel=replace(cfg16.channel, bler_init=0.20, min_mcs=5))
    cfg24_ab = make_scaled_cell_config("bw30_24ue")
    cfg32_ab = make_scaled_cell_config("bw40_32ue")
    cfg32_cg = make_congested_scaled_cell_config("congested_32ue")

    lin_w, meta = train_linear_v8_cem_seed(seed=seed, enable_multiscale_dr=True, smoke=smoke)
    pol_lin = LinearIdxV8Policy(lin_w, name=f"ms_lin44_s{seed}")
    ln_nom = [run_episode("dev", ep, cfg16, pol_lin, sc, False) for ep in eps]
    return seed, {
        "meta": meta,
        "lin_w": lin_w,
        "nom_sla": [1.0 if r.all_protected_slas_met else 0.0 for r in ln_nom],
        "nom_asy": [r.class_timely_rate["async_event"] for r in ln_nom],
        "bler20_sla": [1.0 if run_episode("dev", ep, cfg16_bl20, pol_lin, sc, False).all_protected_slas_met else 0.0 for ep in eps],
        "scale_24ue_asy": [run_episode("dev", ep, cfg24_ab, pol_lin, sc, False).class_timely_rate["async_event"] for ep in eps],
        "scale_32ue_asy": [run_episode("dev", ep, cfg32_ab, pol_lin, sc, False).class_timely_rate["async_event"] for ep in eps],
        "congested_32ue_asy": [run_episode("dev", ep, cfg32_cg, pol_lin, sc, False).class_timely_rate["async_event"] for ep in eps],
    }


def run_stage1_and_2_probe(n_seeds: int = 3, workers: int = 32, smoke: bool = False, stage2_only: bool = False, out_path: Optional[Path] = None) -> dict:
    t0 = time.perf_counter()
    compile_v8_c99_kernel()
    seeds = list(E3_SEEDS_10[:n_seeds])
    cfgs_to_run = ("cfg1_colocated_k2",) if stage2_only else TIMING_CFGS_4
    arms_to_run = (("PredVQ_RL", "pred_vq", False), ("StaticClass_CPT_Only", "static_class_plc", False)) if stage2_only else STAGE1_ARMS_5
    tasks_s1 = [
        (rg, arm_nm, coll_mode, mask_cls, sd, smoke)
        for rg in cfgs_to_run
        for (arm_nm, coll_mode, mask_cls) in arms_to_run
        for sd in seeds
    ]
    tasks_s2 = [(sd, smoke) for sd in seeds]
    tasks_lin = [(sd, smoke) for sd in seeds]

    raw_s1: Dict[str, Dict[str, Dict[int, dict]]] = {rg: {a[0]: {} for a in arms_to_run} for rg in cfgs_to_run}
    raw_s2: Dict[int, dict] = {}
    raw_lin: Dict[int, dict] = {}

    tot_jobs = len(tasks_s1) + len(tasks_s2) + len(tasks_lin)
    with ProcessPoolExecutor(max_workers=max(1, min(workers, tot_jobs))) as ex:
        fut_s1 = {ex.submit(_eval_timing_arm_worker, t): t for t in tasks_s1}
        fut_s2 = {ex.submit(_eval_multiscale_pareto_worker, t): t for t in tasks_s2}
        fut_ln = {ex.submit(_eval_linear_v8_worker, t): t for t in tasks_lin}
        for f in as_completed(fut_s1):
            rg, arm_nm, sd, d = f.result()
            raw_s1[rg][arm_nm][sd] = d
        for f in as_completed(fut_s2):
            sd, d = f.result()
            raw_s2[sd] = d
        for f in as_completed(fut_ln):
            sd, d = f.result()
            raw_lin[sd] = d
    for sd in raw_s2:
        raw_s2[sd]["lin44_ms"] = {k: v for k, v in raw_lin[sd].items() if k not in ("meta", "lin_w")}

    summary_s1: Dict[str, dict] = {}
    for rg in cfgs_to_run:
        rg_d: Dict[str, dict] = {}
        for arm_nm, _, _ in arms_to_run:
            s_list = sorted(raw_s1[rg][arm_nm].keys())
            m_sla = [raw_s1[rg][arm_nm][sd]["ep_nom_sla"] for sd in s_list]
            m_asy = [raw_s1[rg][arm_nm][sd]["ep_nom_asy"] for sd in s_list]
            m_wue = [raw_s1[rg][arm_nm][sd]["ep_nom_wue"] for sd in s_list]
            m_bl = [raw_s1[rg][arm_nm][sd]["ep_bler20_sla"] for sd in s_list]
            rg_d[arm_nm] = {
                "nom_sla": clustered_mean_ci95(m_sla, n_boot=2000, seed=11),
                "nom_async": clustered_mean_ci95(m_asy, n_boot=2000, seed=12),
                "nom_wue": clustered_mean_ci95(m_wue, n_boot=2000, seed=13),
                "bler20_sla": clustered_mean_ci95(m_bl, n_boot=2000, seed=14),
            }
        # Paired head-to-head: `PredVQ_RL` vs available baselines
        s_list = sorted(raw_s1[rg]["PredVQ_RL"].keys())
        for ref_nm in [a[0] for a in arms_to_run if a[0].startswith("PredVQ")]:
            for base_nm in [a[0] for a in arms_to_run if not a[0].startswith("PredVQ")]:
                ma_asy = [raw_s1[rg][ref_nm][sd]["ep_nom_asy"] for sd in s_list]
                mb_asy = [raw_s1[rg][base_nm][sd]["ep_nom_asy"] for sd in s_list]
                ma_bl = [raw_s1[rg][ref_nm][sd]["ep_bler20_sla"] for sd in s_list]
                mb_bl = [raw_s1[rg][base_nm][sd]["ep_bler20_sla"] for sd in s_list]
                rg_d[f"h2h_{ref_nm}_vs_{base_nm}_async"] = clustered_paired_bootstrap_es(ma_asy, mb_asy, n_boot=2000, seed=21)
                rg_d[f"h2h_{ref_nm}_vs_{base_nm}_bler20"] = clustered_paired_bootstrap_es(ma_bl, mb_bl, n_boot=2000, seed=22)
        summary_s1[rg] = rg_d

    s_list2 = sorted(raw_s2.keys())
    summary_s2: Dict[str, dict] = {}
    for s_tag in ("adapt", "s0.00", "s1.00", "s1.70", "hplc_hybrid", "lin44_ms"):
        d_out = {
            k: clustered_mean_ci95([raw_s2[sd][s_tag][k] for sd in s_list2], n_boot=2000, seed=31)
            for k in raw_s2[s_list2[0]][s_tag].keys()
        }
        summary_s2[s_tag] = d_out

    res = {
        "n_seeds": n_seeds,
        "smoke": smoke,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "stage1_4timing_regimes": summary_s1,
        "stage2_multiscale_and_pareto": summary_s2,
    }
    if out_path is not None:
        write_json(out_path, res)
    print(f"V8 STAGE 1+2 PROBE COMPLETE in {res['wall_seconds']:.1f}s (seeds={n_seeds})")
    for rg, rd in summary_s1.items():
        print(f"=== {rg} ===")
        for arm_nm, _, _ in arms_to_run:
            ad = rd[arm_nm]
            print(
                f"  {arm_nm:22s} | SLA={ad['nom_sla']['mean']*100:6.2f}% | Async={ad['nom_async']['mean']*100:6.2f}% "
                f"| W-UE={ad['nom_wue']['mean']*100:6.2f}% | BLER20={ad['bler20_sla']['mean']*100:6.2f}%"
            )
    print("=== Stage 2 MultiScale + Pareto (`0.00%` Override) ===")
    for s_tag, sd_d in summary_s2.items():
        extra = ""
        if "scale_32ue_asy" in sd_d:
            extra += (
                f" | s24={sd_d['scale_24ue_asy']['mean']*100:6.2f}% | s32={sd_d['scale_32ue_asy']['mean']*100:6.2f}% "
                f"| c32={sd_d['congested_32ue_asy']['mean']*100:6.2f}%"
            )
        if "plc_heavy_asy" in sd_d:
            extra += f" | plch={sd_d['plc_heavy_asy']['mean']*100:6.2f}%"
        bl_s = f"{sd_d['bler20_sla']['mean']*100:6.2f}%" if "bler20_sla" in sd_d else "   n/a "
        ol_s = f"{sd_d['olla_sla']['mean']*100:6.2f}%" if "olla_sla" in sd_d else "   n/a "
        ee_s = f"{sd_d['eesm_bler20_sla']['mean']*100:6.2f}%" if "eesm_bler20_sla" in sd_d else "   n/a "
        print(
            f"  {s_tag:12s} | SLA={sd_d['nom_sla']['mean']*100:6.2f}% | Async={sd_d['nom_asy']['mean']*100:6.2f}% "
            f"| BLER20={bl_s} | OLLA={ol_s} | EESM20={ee_s}{extra}"
        )
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=min(48, os.cpu_count() or 8))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stage2-only", action="store_true")
    ap.add_argument("--out", type=str, default="")
    ns_args = ap.parse_args()
    run_stage1_and_2_probe(
        n_seeds=ns_args.seeds,
        workers=ns_args.workers,
        smoke=ns_args.smoke,
        stage2_only=ns_args.stage2_only,
        out_path=(Path(ns_args.out) if ns_args.out else None),
    )
