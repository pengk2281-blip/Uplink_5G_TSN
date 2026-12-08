r"""v9 Train-Deploy Consistent Risk-Conditioned `PredVQ-RL` 10-Seed Study & One-Shot Held-Out `dev[1500..1603]` (`N = 104`).

Strictly enforces ALL overnight red lines:
  1. Preserves 100% of all `326/326` frozen historical SHA-256 locks (`v4..v8`) untouched.
  2. ZERO `cert[...]` access anywhere (`allow_cert=False` hardcoded on every simulation call).
  3. `--train-all` touches ONLY `TRAIN [0..911]` and `DEV64 [1016..1079]`; NEVER touches `dev[1500..1603]`.
  4. `--freeze-protocol` locks SHA-256 hashes of all `v9` source files, C99/C++17 kernels, and 10-seed checkpoints
     BEFORE touching `dev[1500..1603]`.
  5. `--execute-dev104-once` enforces a strict one-shot empty-receipt guard (`EXECUTION_RECEIPT_V9_DEV104.json`)
     and executes held-out `dev[1500..1603]` (`N = 104`, `split='dev'`, `allow_cert=False`) EXACTLY ONCE.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    MS,
    SeedSplitConfig,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CGType1PFBaseline
from r20_6g_tsn.hetero_vq.external_validity_c6_v4 import (
    MultiCellICIChannel,
    make_shifted_mix_cfg,
    run_episode_c6_custom_tsn,
)
from r20_6g_tsn.hetero_vq.fair_baselines_and_offpol_c7_v4 import UnalignedTwoHopTandemTSNPort
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import make_scaled_cell_config
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_STRESS_3
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import _apply_holm_inplace
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_SHIFTS, _c8_main_worker
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import make_congested_scaled_cell_config
from r20_6g_tsn.std_rl.run_p1_1_2_study import P1_DEV64_EPISODES
from r20_6g_tsn.std_rl.v5_1_unified_dev64_study import (
    _mat_ind,
    _mat_shift,
    _mat_stress3,
    clustered_mean_ci95,
)
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import make_indep_eesm_cfg_and_channel
from r20_6g_tsn.std_rl.v7_3_1_patch_core import LGQPQMix2TierFullOARCShellPolicy
from r20_6g_tsn.std_rl.v7_3_surgical_core import Becker2025HybridCGDynPolicy, LGQPQMix2TierPolicy
from r20_6g_tsn.std_rl.v7_3_trainers import V73_BECKER_10SEED_BUNDLE
from r20_6g_tsn.std_rl.v7_4_core_and_baselines import FixedPLCPriorityPureVQDPPPolicy
from r20_6g_tsn.std_rl.v7_4_trainers_and_study import NOVQ_LAM_SWEEP_4, V74_QMIX_5S_BUNDLE
from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import paired_dual_stats_v75
from r20_6g_tsn.std_rl.v7_oarc_v5_core import CausalExact1BatchBnBv2Policy
from r20_6g_tsn.std_rl.v7_trainers import V7_OARCV5_RULES
from r20_6g_tsn.std_rl.v8_baselines_and_c99 import (
    HardPLCPredVQHybridPolicy,
    LinearIdxV8Policy,
    PredVQv8NativeC99Policy,
    export_python_sync_episodes_for_cpp_v8,
)
from r20_6g_tsn.std_rl.v8_cert18_core_and_study import (
    CPP_V8_REGIMES_7,
    PARETO_RISK_S_5,
    TIMING_CFGS_4,
    V8_LOCK_PATH,
    V8_STAGE1_BUNDLE,
    V8_STAGE2_BUNDLE,
    _run_episode_indep_eesm_v8,
    verify_all_313_prior_locks_untouched,
)
from r20_6g_tsn.std_rl.v8_predvq_core import (
    build_nonaligned_phase_messages,
    make_timing_regime_cell_config,
    run_episode_with_tscai_bats,
)
from r20_6g_tsn.std_rl.v9_baselines_and_c99 import (
    C99_V9_SRC,
    CPP_V9_SRC,
    HardPLCPredVQHybridV9Policy,
    LinearIdxV9Policy,
    PredVQv9NativeC99Policy,
    compile_v9_c99_kernel,
    compile_v9_cpp_stack,
    load_v9_c99_lib,
    run_standalone_cpp17_stack_v9,
    train_linear_v9_cem_seed,
    verify_cross_language_grant_parity_v9,
)
from r20_6g_tsn.std_rl.v9_predvq_core import (
    PredVQv9CausalPolicy,
    V9ArchConfig,
    train_v9_policy_seed,
)

# Frozen winning `V9_CandA_h30_linbud` architecture (matches default `V9ArchConfig()` identically!)
V9_FROZEN_ARCH: V9ArchConfig = V9ArchConfig()

V9_OUT_DIR = Path("r20_6g_tsn/artifacts/v9_predvq_dev104_20261207")
V9_STAGE1_BUNDLE = V9_OUT_DIR / "v9_stage1_4timing_10seeds_dev64.json"
V9_STAGE2_BUNDLE = V9_OUT_DIR / "v9_stage2_10seeds.json"
V9_DEV64_SUMMARY = V9_OUT_DIR / "v9_dev64_gate_and_latency_summary.json"
V9_PROTOCOL_PATH = V9_OUT_DIR / "PROTOCOL_V9_DEV104_LOCKED.md"
V9_DETAILS_PATH = V9_OUT_DIR / "v9_dev104_full_details.json"
V9_SUMMARY_PATH = V9_OUT_DIR / "summary_v9_dev104.json"
V9_RECEIPT_PATH = V9_OUT_DIR / "EXECUTION_RECEIPT_V9_DEV104.json"
V9_LOCK_PATH = V9_OUT_DIR / "V9_DEV104_SHA256_LOCK.json"

# Virgin held-out development slice `dev[1500..1603]` (`N = 104`, strictly `split='dev'`, ZERO `cert` access!)
V9_DEV104_EPISODES: Tuple[int, ...] = tuple(range(1500, 1604))

STAGE1_V9_ARMS_5: Tuple[Tuple[str, str, bool], ...] = (
    ("PredVQ_v9", "pred_vq", True),
    ("StaticContract_Alpha98", "static_contract_alpha98", True),
    ("StaticClass_CPT_Only", "static_class_plc", False),
    ("HARQSlack_AnalyticTau", "harq_slack", False),
    ("Unconditional_U1", "uncond_u1", False),
)

GEN_SCENARIOS_11: Tuple[str, ...] = (
    "eesm_nom",
    "eesm_olla",
    "eesm_bler20",
    "fixed_res_20ue",
    "scale_24ue",
    "scale_32ue",
    "congested_24ue",
    "congested_32ue",
    "mix_plc_heavy",
    "multicell_ici_surge",
    "unaligned_2hop_tsn",
)


def verify_all_326_prior_locks_untouched() -> Dict[str, int]:
    """Verify ALL 326 prior frozen SHA-256 locks (`313` v4..v7.6 + `13` v8 CERT18)."""
    prior = verify_all_313_prior_locks_untouched()
    v8_doc = json.loads(V8_LOCK_PATH.read_text(encoding="utf-8"))
    v8_files = v8_doc["files"]
    for raw_p, exp_h in v8_files.items():
        rel_p = raw_p[raw_p.index("r20_6g_tsn/"):] if "r20_6g_tsn/" in raw_p else raw_p
        cur_h = sha256_file(Path(rel_p))
        if cur_h != exp_h:
            raise RuntimeError(f"v8 SHA-256 lock mismatch on {rel_p}: expected {exp_h}, got {cur_h}")
    out = dict(prior)
    out["v8_cert18"] = len(v8_files)
    out["total"] = prior["total"] + len(v8_files)
    if out["total"] != 326:
        raise RuntimeError(f"Expected 326 prior SHA-256 locks, got {out['total']}")
    return out


# ---------------------------------------------------------------------------
# 1. Stage 1 & Stage 2 Training (`TRAIN [0..911]` -> `DEV64 [1016..1079]`, ZERO `dev[1500..1603]`!)
# ---------------------------------------------------------------------------

def _stage1_v9_worker(args: Tuple[str, str, str, bool, int, bool]) -> Tuple[str, str, int, dict]:
    rg_tag, arm_nm, coll_mode, mask_cls, seed, smoke = args
    arch = replace(V9_FROZEN_ARCH, mask_class_identity=mask_cls)
    tb, tf, meta = train_v9_policy_seed(
        seed=seed, collector_mode=coll_mode, timing_regime=rg_tag, arch=arch, smoke=smoke
    )
    if not meta["zero_fallback_verified"]:
        raise AssertionError(f"Non-zero fallback in Stage 1 v9 {rg_tag}/{arm_nm}/s={seed}")

    pol_mode = "pred_vq" if coll_mode == "pred_vq" else "settled_vq"
    pol = PredVQv9NativeC99Policy(tb, name=f"s1_{arm_nm}_{seed}", mode=pol_mode, fixed_risk_s=None, arch=arch)
    sc = SeedSplitConfig()
    eval_cfg = make_timing_regime_cell_config(rg_tag, (2_000 if smoke else 5_000) * MS)
    bler_cfg = replace(eval_cfg, channel=replace(eval_cfg.channel, bler_init=0.20, min_mcs=5))
    nonaligned = rg_tag == "cfg4_continuous_nonaligned"
    eps = P1_DEV64_EPISODES[:4] if smoke else P1_DEV64_EPISODES

    nom_sla, nom_asy, nom_wue, bler_sla, bler_asy = [], [], [], [], []
    for ep in eps:
        cm, bats = (build_nonaligned_phase_messages("dev", ep, eval_cfg) if nonaligned else (None, None))
        rn = run_episode_with_tscai_bats("dev", ep, eval_cfg, pol, sc, False, bats_ns=bats, custom_messages=cm)
        nom_sla.append(1.0 if rn.all_protected_slas_met else 0.0)
        nom_asy.append(float(rn.class_timely_rate["async_event"]))
        nom_wue.append(float(rn.class_worst_ue_rate["async_event"]))
        rb = run_episode_with_tscai_bats("dev", ep, bler_cfg, pol, sc, False, bats_ns=bats, custom_messages=cm)
        bler_sla.append(1.0 if rb.all_protected_slas_met else 0.0)
        bler_asy.append(float(rb.class_timely_rate["async_event"]))

    return rg_tag, arm_nm, seed, {
        "theta_best": tb,
        "theta_final": tf,
        "meta": meta,
        "ep_nom_sla": nom_sla,
        "ep_nom_asy": nom_asy,
        "ep_nom_wue": nom_wue,
        "ep_bler20_sla": bler_sla,
        "ep_bler20_asy": bler_asy,
    }


def _stage2_v9_rl_worker(args: Tuple[str, int, str, Optional[float], bool]) -> Tuple[str, int, dict]:
    arm_key, seed, coll_mode, lam_override, smoke = args
    tb, tf, meta = train_v9_policy_seed(
        seed=seed,
        collector_mode=coll_mode,
        timing_regime="cfg1_colocated_k2",
        arch=V9_FROZEN_ARCH,
        lam_max_override=lam_override,
        smoke=smoke,
    )
    if not meta["zero_fallback_verified"]:
        raise AssertionError(f"Non-zero fallback in Stage 2 v9 {arm_key}/s={seed}")
    return arm_key, seed, {"theta_best": tb, "theta_final": tf, "meta": meta}


def _stage2_v9_lin_worker(args: Tuple[int, bool]) -> Tuple[int, List[float], dict]:
    seed, smoke = args
    w, meta = train_linear_v9_cem_seed(seed=seed, arch=V9_FROZEN_ARCH, smoke=smoke)
    return seed, w, meta


def measure_c99_latency_v9(theta: Sequence[float], smoke: bool = False) -> dict:
    """Measure warmup-stabilized ISO C99 `PredVqV9Ctx` kernel latency (`12,240` batches) & assert 100.000% SHA-256 identity."""
    compile_v9_c99_kernel()
    lib = load_v9_c99_lib()
    sc = SeedSplitConfig()
    n_eps = 2 if smoke else 12
    out: Dict[str, dict] = {}
    for tag, cfg in [("16ue_nominal", make_v4_cell_config()), ("32ue_congested", make_congested_scaled_cell_config("congested_32ue"))]:
        pol_c = PredVQv9NativeC99Policy(theta, name=f"lat_v9_{tag}", arch=V9_FROZEN_ARCH)
        pol_py = PredVQv9CausalPolicy(theta, name=f"py_v9_{tag}", arch=V9_FROZEN_ARCH)
        r_wc = run_episode("train", 0, cfg, pol_c, sc, False)
        r_wp = run_episode("train", 0, cfg, pol_py, sc, False)
        if r_wc.decision_trace_sha256 != r_wp.decision_trace_sha256:
            raise AssertionError(f"v9 C99 vs Python SHA-256 mismatch on {tag}!")
        samples_ns: List[int] = []
        for ep in range(1, 1 + n_eps):
            run_episode("train", ep, cfg, pol_c, sc, False)
            samples_ns.extend(pol_c.kernel_latencies_ns)
        samples_ns.sort()
        m = len(samples_ns)

        py_ns: List[int] = []
        orig_sel = pol_py.select_grants

        def _timed_py(b, cut_ns, ledger, channel, cfg_in, _fn=orig_sel, _lst=py_ns):
            t_s = time.perf_counter_ns()
            ans = _fn(b, cut_ns, ledger, channel, cfg_in)
            _lst.append(time.perf_counter_ns() - t_s)
            return ans

        pol_py.select_grants = _timed_py  # type: ignore[method-assign]
        for ep in range(1, 1 + n_eps):
            run_episode("train", ep, cfg, pol_py, sc, False)
        py_ns.sort()
        mp = len(py_ns)

        out[tag] = {
            "ctx_bytes": int(lib.predvq_v9_sizeof_ctx()),
            "analytical_wcop": int(lib.predvq_v9_analytical_wcop(cfg.num_ues, cfg.channel.max_grants_per_batch)),
            "n_batches": m,
            "bit_exact_sha256": r_wc.decision_trace_sha256,
            "p50_us": round(samples_ns[int(0.50 * (m - 1))] / 1000.0, 3),
            "p99_us": round(samples_ns[int(0.99 * (m - 1))] / 1000.0, 3),
            "p999_us": round(samples_ns[int(0.999 * (m - 1))] / 1000.0, 3),
            "max_us": round(samples_ns[-1] / 1000.0, 3),
            "exceed_500us_count": sum(1 for x in samples_ns if x > 500_000),
            "python_eager_p50_us": round(py_ns[int(0.50 * (mp - 1))] / 1000.0, 3),
            "python_eager_p99_us": round(py_ns[int(0.99 * (mp - 1))] / 1000.0, 3),
            "python_eager_max_us": round(py_ns[-1] / 1000.0, 3),
            "python_exceed_500us_count": sum(1 for x in py_ns if x > 500_000),
        }
    return out


def run_v9_train_all(workers: int = 56, smoke: bool = False) -> dict:
    """Train ALL 10-seed v9 models + equal-pool baselines + Stage-1 4-timing (incl. StaticContract_Alpha98)."""
    t0 = time.perf_counter()
    locks = verify_all_326_prior_locks_untouched()
    compile_v9_c99_kernel()

    seeds = list(E3_SEEDS_10[:2] if smoke else E3_SEEDS_10)
    s1_jobs = [(rg, arm_nm, cm, mc, sd, smoke) for rg in TIMING_CFGS_4 for (arm_nm, cm, mc) in STAGE1_V9_ARMS_5 for sd in seeds]
    s2_rl_jobs = [("predvq_v9", sd, "pred_vq", None, smoke) for sd in seeds] + [
        (f"novq_v9_lam{lam:.1f}", sd, "no_vq", lam, smoke) for lam in NOVQ_LAM_SWEEP_4 for sd in seeds
    ]
    s2_lin_jobs = [(sd, smoke) for sd in seeds]

    print(
        f"[V9 TRAIN-ALL] Launching {len(s2_rl_jobs)} Stage-2 RL + {len(s2_lin_jobs)} Linear46 + "
        f"{len(s1_jobs)} Stage-1 jobs = {len(s2_rl_jobs)+len(s2_lin_jobs)+len(s1_jobs)} total across {workers} workers...",
        flush=True,
    )

    s1_raw: Dict[str, Dict[str, Dict[str, dict]]] = {rg: {a[0]: {} for a in STAGE1_V9_ARMS_5} for rg in TIMING_CFGS_4}
    s2_ckpt_best: Dict[str, Dict[str, List[float]]] = {}
    s2_ckpt_final: Dict[str, Dict[str, List[float]]] = {}
    s2_meta: Dict[str, Dict[str, dict]] = {}
    lin_ckpt: Dict[str, List[float]] = {}
    lin_meta: Dict[str, dict] = {}
    done_cnt = 0
    tot_jobs = len(s2_rl_jobs) + len(s2_lin_jobs) + len(s1_jobs)

    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        f_rl = {pool.submit(_stage2_v9_rl_worker, j): ("rl", j[0], j[1]) for j in s2_rl_jobs}
        f_ln = {pool.submit(_stage2_v9_lin_worker, j): ("ln", "lin46", j[0]) for j in s2_lin_jobs}
        f_s1 = {pool.submit(_stage1_v9_worker, j): ("s1", f"{j[0]}/{j[1]}", j[4]) for j in s1_jobs}
        all_f = {**f_rl, **f_ln, **f_s1}
        for f in as_completed(all_f):
            kind, tag, sd_tag = all_f[f]
            done_cnt += 1
            if kind == "rl":
                ak, sd, d = f.result()
                s2_ckpt_best.setdefault(ak, {})[str(sd)] = d["theta_best"]
                s2_ckpt_final.setdefault(ak, {})[str(sd)] = d["theta_final"]
                s2_meta.setdefault(ak, {})[str(sd)] = d["meta"]
            elif kind == "ln":
                sd, w, m = f.result()
                lin_ckpt[str(sd)] = w
                lin_meta[str(sd)] = m
            else:
                rg, arm_nm, sd, d = f.result()
                s1_raw[rg][arm_nm][str(sd)] = d
            if done_cnt % 20 == 0 or done_cnt == tot_jobs:
                print(f"  [PROGRESS] {done_cnt}/{tot_jobs} completed ({time.perf_counter()-t0:.1f}s) last={kind}:{tag}:s{sd_tag}", flush=True)

    s1_summary: Dict[str, dict] = {}
    for rg in TIMING_CFGS_4:
        rd: Dict[str, dict] = {}
        for arm_nm, _, _ in STAGE1_V9_ARMS_5:
            m_sla = [s1_raw[rg][arm_nm][str(sd)]["ep_nom_sla"] for sd in seeds]
            m_asy = [s1_raw[rg][arm_nm][str(sd)]["ep_nom_asy"] for sd in seeds]
            m_wue = [s1_raw[rg][arm_nm][str(sd)]["ep_nom_wue"] for sd in seeds]
            m_b20 = [s1_raw[rg][arm_nm][str(sd)]["ep_bler20_sla"] for sd in seeds]
            m_ba = [s1_raw[rg][arm_nm][str(sd)]["ep_bler20_asy"] for sd in seeds]
            rd[arm_nm] = {
                "nom_sla": clustered_mean_ci95(m_sla, seed=101),
                "nom_async": clustered_mean_ci95(m_asy, seed=102),
                "nom_wue": clustered_mean_ci95(m_wue, seed=103),
                "bler20_sla": clustered_mean_ci95(m_b20, seed=104),
                "bler20_async": clustered_mean_ci95(m_ba, seed=105),
            }
        for b_nm in ("StaticContract_Alpha98", "StaticClass_CPT_Only", "HARQSlack_AnalyticTau", "Unconditional_U1"):
            rd[f"h2h_PredVQ_v9_vs_{b_nm}_nom_async"] = paired_dual_stats_v75(
                [s1_raw[rg]["PredVQ_v9"][str(sd)]["ep_nom_asy"] for sd in seeds],
                [s1_raw[rg][b_nm][str(sd)]["ep_nom_asy"] for sd in seeds],
                n_boot=4000, seed=112,
            )
            rd[f"h2h_PredVQ_v9_vs_{b_nm}_bler20_sla"] = paired_dual_stats_v75(
                [s1_raw[rg]["PredVQ_v9"][str(sd)]["ep_bler20_sla"] for sd in seeds],
                [s1_raw[rg][b_nm][str(sd)]["ep_bler20_sla"] for sd in seeds],
                n_boot=4000, seed=113,
            )
        s1_summary[rg] = rd

    V9_OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_json(V9_STAGE1_BUNDLE, {
        "seeds": seeds,
        "smoke": smoke,
        "arch": asdict(V9_FROZEN_ARCH),
        "summary_dev64": s1_summary,
        "checkpoints_best": {
            rg: {arm_nm: {str(sd): s1_raw[rg][arm_nm][str(sd)]["theta_best"] for sd in seeds} for arm_nm, _, _ in STAGE1_V9_ARMS_5}
            for rg in TIMING_CFGS_4
        },
    })
    write_json(V9_STAGE2_BUNDLE, {
        "seeds": seeds,
        "smoke": smoke,
        "arch": asdict(V9_FROZEN_ARCH),
        "checkpoints_best_val": s2_ckpt_best,
        "checkpoints_final_iter": s2_ckpt_final,
        "training_meta_and_curves": s2_meta,
        "linear_v9_46p_checkpoints": lin_ckpt,
        "linear_v9_46p_meta": lin_meta,
    })

    c99_lat = measure_c99_latency_v9(s2_ckpt_best["predvq_v9"][str(seeds[0])], smoke=smoke)
    pvq_curves = [s2_meta["predvq_v9"][str(sd)]["curve"] for sd in seeds if s2_meta["predvq_v9"][str(sd)].get("curve")]
    mean_curve: List[dict] = []
    if pvq_curves:
        for idx_c in range(len(pvq_curves[0])):
            mean_curve.append({
                "iter": int(pvq_curves[0][idx_c]["iter"]),
                "train_batches": int(pvq_curves[0][idx_c]["train_batches"]),
                "train_ep_met_mean": round(sum(c[idx_c]["train_ep_met"] for c in pvq_curves) / len(pvq_curves), 6),
                "val5s_met_mean": round(sum(c[idx_c]["val5s_met"] for c in pvq_curves) / len(pvq_curves), 6),
                "val5s_async_timely_mean": round(sum(c[idx_c]["val5s_async_timely"] for c in pvq_curves) / len(pvq_curves), 6),
                "pid_lam_mean": round(sum(c[idx_c]["pid_lam"] for c in pvq_curves) / len(pvq_curves), 4),
            })

    dev_doc = {
        "prior_locks": locks,
        "arch": asdict(V9_FROZEN_ARCH),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "stage1_4timing_dev64": s1_summary,
        "mean_predvq_v9_learning_curve": mean_curve,
        "c99_kernel_latency_v9": c99_lat,
    }
    write_json(V9_DEV64_SUMMARY, dev_doc)
    print(f"[V9 TRAIN-ALL COMPLETE] wall={dev_doc['wall_seconds']}s c99_16ue_p50={c99_lat['16ue_nominal']['p50_us']}us c99_32ue_p50={c99_lat['32ue_congested']['p50_us']}us", flush=True)
    return dev_doc


# ---------------------------------------------------------------------------
# 2. Pre-Registration Protocol Lock & ONE-SHOT Held-Out `dev[1500..1603]` (`N = 104`)
# ---------------------------------------------------------------------------

def _required_v9_pre_lock_inputs() -> Tuple[Path, ...]:
    return (
        Path("r20_6g_tsn/std_rl/v9_predvq_core.py"),
        Path("r20_6g_tsn/std_rl/v9_baselines_and_c99.py"),
        Path("r20_6g_tsn/std_rl/v9_dev104_study.py"),
        C99_V9_SRC,
        CPP_V9_SRC,
        V9_STAGE1_BUNDLE,
        V9_STAGE2_BUNDLE,
        V8_STAGE2_BUNDLE,
        V74_QMIX_5S_BUNDLE,
    )


def freeze_v9_dev104_protocol() -> dict:
    verify_all_326_prior_locks_untouched()
    for out_p in (V9_DETAILS_PATH, V9_SUMMARY_PATH, V9_RECEIPT_PATH, V9_LOCK_PATH):
        if out_p.exists():
            raise RuntimeError(f"Pre-registration violated: {out_p} already exists before protocol freeze!")
    hashes = {p.as_posix(): sha256_file(p) for p in _required_v9_pre_lock_inputs()}
    lines = [
        "# Pre-Registered One-Shot Held-Out Development Protocol (`v9` — `dev[1500..1603]`, `N = 104`)",
        "",
        f"- **UTC Timestamp Locked**: `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        "- **Target Held-Out Slice**: `dev[1500..1603]` (`split='dev'`, `N = 104` virgin held-out episodes; `allow_cert=False`; ZERO `cert` access!).",
        "- **One-Shot Guarantee**: Executed **EXACTLY ONCE** via empty-receipt guard (`EXECUTION_RECEIPT_V9_DEV104.json`); ZERO post-evaluation tuning or re-runs allowed.",
        f"- **Frozen Architecture (`V9_CandA_h30_linbud`)**: `{json.dumps(asdict(V9_FROZEN_ARCH))}`",
        "- **Pre-Registered Acceptance Gates (`v9` vs frozen `v8` on same `dev[1500..1603]`, 10 seeds)**:",
        "  1. Nominal SLA `>= 99.9%`, Nominal Async `>= v8 - 0.30 pp`, W-UE non-degraded;",
        "  2. `3-Stress` SLA `>= v8 + 1.5 pp` AND `PredVQ_v9_Adapt vs s=0.00` paired `p < 0.05`;",
        "  3. `ood_sla_tighten_pure` (`99%/95%`) SLA `>= 90.0%`;",
        "  4. Python `eesm_nom` Async `>= v8 + 4.0 pp` AND `eesm_bler20` SLA `>= v8 - 2.0 pp` (target `>= v8`);",
        "  5. 11-regime Python boundary ledger remains `0` losses (`universal_dominance = True`);",
        "  6. C++17 `0` snapshot mismatches, `32 UE` beats `Linear`, and C++17 `cpp_16ue_nom / olla_shk / bler20_imp` materially improved.",
        "",
        "## Pre-Execution Input SHA-256 Hashes (`0` Post-Lock Edits Enforced)",
        "",
    ] + [f"- `{k}`: `{v}`" for k, v in hashes.items()]
    V9_OUT_DIR.mkdir(parents=True, exist_ok=True)
    V9_PROTOCOL_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"protocol_path": V9_PROTOCOL_PATH.as_posix(), "protocol_sha256": sha256_file(V9_PROTOCOL_PATH), "inputs": hashes}


def verify_v9_pre_exec_hashes() -> str:
    txt = V9_PROTOCOL_PATH.read_text(encoding="utf-8")
    for p in _required_v9_pre_lock_inputs():
        cur = sha256_file(p)
        if f"- `{p.as_posix()}`: `{cur}`" not in txt:
            raise RuntimeError(f"Post-lock modification detected for {p.as_posix()} against {V9_PROTOCOL_PATH}!")
    return sha256_file(V9_PROTOCOL_PATH)


def _load_all_v9_bundles() -> dict:
    return {
        "v9_s1": json.loads(V9_STAGE1_BUNDLE.read_text(encoding="utf-8")),
        "v9_s2": json.loads(V9_STAGE2_BUNDLE.read_text(encoding="utf-8")),
        "v8_s2": json.loads(V8_STAGE2_BUNDLE.read_text(encoding="utf-8")),
        "qmix": json.loads(V74_QMIX_5S_BUNDLE.read_text(encoding="utf-8")),
        "v7_rules": json.loads(V7_OARCV5_RULES.read_text(encoding="utf-8")),
        "becker10": json.loads(V73_BECKER_10SEED_BUNDLE.read_text(encoding="utf-8")),
    }


def _make_v9_eval_policy(arm: str, seed: int, bundles: dict):
    ss = str(seed)
    v9b = bundles["v9_s2"]["checkpoints_best_val"]
    v9f = bundles["v9_s2"]["checkpoints_final_iter"]
    v8b = bundles["v8_s2"]["checkpoints_best_val"]

    if arm == "PredVQ_v9_Adapt":
        return PredVQv9NativeC99Policy(v9b["predvq_v9"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None, arch=V9_FROZEN_ARCH)
    if arm == "PredVQ_v9_FinalIter":
        return PredVQv9NativeC99Policy(v9f["predvq_v9"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None, arch=V9_FROZEN_ARCH)
    if arm.startswith("PredVQ_v9_s"):
        sv = float(arm.split("PredVQ_v9_s")[1])
        return PredVQv9NativeC99Policy(v9b["predvq_v9"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=sv, arch=V9_FROZEN_ARCH)
    if arm.startswith("NoVQ_v9_lam"):
        lam_s = arm.split("NoVQ_v9_lam")[1]
        return PredVQv9NativeC99Policy(v9b[f"novq_v9_lam{lam_s}"][ss], name=f"{arm}_s{seed}", mode="no_vq", fixed_risk_s=0.0, arch=V9_FROZEN_ARCH, enable_la_vq_term=False)
    if arm == "LinearIdxV9_46p":
        return LinearIdxV9Policy(bundles["v9_s2"]["linear_v9_46p_checkpoints"][ss], name=f"{arm}_s{seed}", arch=V9_FROZEN_ARCH)
    if arm == "HardPLC_PredVQ_v9":
        return HardPLCPredVQHybridV9Policy(v9b["predvq_v9"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None, arch=V9_FROZEN_ARCH)
    # Frozen v8 head-to-head reference on the exact same `dev[1500..1603]` slice
    if arm == "PredVQ_v8_Adapt":
        return PredVQv8NativeC99Policy(v8b["predvq_ms"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None)
    if arm == "PredVQ_v8_s0.00":
        return PredVQv8NativeC99Policy(v8b["predvq_ms"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=0.0)
    if arm == "HardPLC_PredVQ_v8":
        return HardPLCPredVQHybridPolicy(v8b["predvq_ms"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None)
    if arm == "NoVQ_v8_lam6.0":
        return PredVQv8NativeC99Policy(v8b["novq_ms_lam6.0"][ss], name=f"{arm}_s{seed}", mode="no_vq", fixed_risk_s=1.0, enable_la_vq_term=False)
    if arm == "LinearIdxV8_44p":
        return LinearIdxV8Policy(bundles["v8_s2"]["linear_v8_44p_checkpoints"][ss], name=f"{arm}_s{seed}")
    # External baselines
    if arm == "FixedPLCPrio_PureVQDPP":
        return FixedPLCPriorityPureVQDPPPolicy(bundles["v7_rules"]["best_vqdpp"]["params"], name=arm, r_stress=5)
    if arm == "CausalExact1Batch_BnB_v2":
        return CausalExact1BatchBnBv2Policy(name=arm, r_stress=5)
    if arm == "QMIX_2Tier_5s_FullShell":
        return LGQPQMix2TierFullOARCShellPolicy(bundles["qmix"]["agent_checkpoints_best_val"][ss], name=f"{arm}_s{seed}", r_stress=5, record_cf_audit=True)
    if arm == "QMIX_2Tier_5s_Unshielded":
        return LGQPQMix2TierPolicy(bundles["qmix"]["agent_checkpoints_best_val"][ss], name=f"{arm}_s{seed}")
    if arm == "Becker2025_HybridCG_10s":
        return Becker2025HybridCGDynPolicy(bundles["becker10"]["params_by_seed"][ss], name=f"{arm}_s{seed}")
    if arm == "CG_Type1_PF":
        return CGType1PFBaseline()
    raise ValueError(f"Unknown v9 eval arm={arm!r}")


def _v9_gen_worker(args) -> Tuple[str, str, int, List[float], List[float], List[float]]:
    scen, arm, sd, pol, split_nm, eps = args
    sc = SeedSplitConfig()
    if scen in ("eesm_nom", "eesm_olla", "eesm_bler20"):
        mm = {"eesm_nom": "eesm_nom", "eesm_olla": "eesm_olla_shock", "eesm_bler20": "eesm_bler20"}
        mets, asys, prbs = [], [], []
        for ep in eps:
            ce, che = make_indep_eesm_cfg_and_channel(mm[scen], split_nm, ep)
            r = _run_episode_indep_eesm_v8(split_nm, ep, ce, pol, sc, che, False)
            mets.append(1.0 if r.all_protected_slas_met else 0.0)
            asys.append(float(r.class_timely_rate["async_event"]))
            prbs.append(float(r.prb_utilization))
        return scen, arm, sd, mets, asys, prbs

    if scen == "fixed_res_20ue":
        cfg = make_scaled_cell_config("load_20ue")
    elif scen in ("congested_24ue", "congested_32ue"):
        cfg = make_congested_scaled_cell_config(scen)
    elif scen == "scale_24ue":
        cfg = make_scaled_cell_config("bw30_24ue")
    elif scen == "scale_32ue":
        cfg = make_scaled_cell_config("bw40_32ue")
    elif scen == "mix_plc_heavy":
        cfg = make_shifted_mix_cfg("mix_plc_heavy")
    elif scen in ("multicell_ici_surge", "unaligned_2hop_tsn"):
        cfg = make_v4_cell_config(5_000 * MS)
    else:
        raise ValueError(f"Unknown scenario={scen!r}")

    mets, asys, prbs = [], [], []
    for ep in eps:
        if scen == "multicell_ici_surge":
            ch_i = MultiCellICIChannel(split_nm, ep, cfg.num_ues, cfg.total_batches, cfg.channel)
            r = run_episode(split_nm, ep, cfg, pol, sc, False, custom_channel=ch_i)
        elif scen == "unaligned_2hop_tsn":
            port = UnalignedTwoHopTandemTSNPort(cfg.tsn, split_nm, ep, cfg)
            r = run_episode_c6_custom_tsn(split_nm, ep, cfg, pol, port, sc, False, wired_xt_frames_per_cycle=3, wired_xt_wire_bytes=400).base
        else:
            r = run_episode(split_nm, ep, cfg, pol, sc, False)
        mets.append(1.0 if r.all_protected_slas_met else 0.0)
        asys.append(float(r.class_timely_rate["async_event"]))
        prbs.append(float(r.prb_utilization))
    return scen, arm, sd, mets, asys, prbs


def _v9_timing_worker(args) -> Tuple[str, str, int, dict]:
    rg_tag, arm_nm, pol_mode, mask_cls, sd, th, split_nm, eps = args
    arch = replace(V9_FROZEN_ARCH, mask_class_identity=mask_cls)
    pol = PredVQv9NativeC99Policy(th, name=f"dev104_{arm_nm}_{sd}", mode=pol_mode, fixed_risk_s=None, arch=arch)
    sc = SeedSplitConfig()
    eval_cfg = make_timing_regime_cell_config(rg_tag, 5_000 * MS)
    bler_cfg = replace(eval_cfg, channel=replace(eval_cfg.channel, bler_init=0.20, min_mcs=5))
    nonaligned = rg_tag == "cfg4_continuous_nonaligned"
    ns_l, na_l, nw_l, bs_l, ba_l = [], [], [], [], []
    for ep in eps:
        cm, bats = (build_nonaligned_phase_messages(split_nm, ep, eval_cfg) if nonaligned else (None, None))
        rn = run_episode_with_tscai_bats(split_nm, ep, eval_cfg, pol, sc, False, bats_ns=bats, custom_messages=cm)
        ns_l.append(1.0 if rn.all_protected_slas_met else 0.0)
        na_l.append(float(rn.class_timely_rate["async_event"]))
        nw_l.append(float(rn.class_worst_ue_rate["async_event"]))
        rb = run_episode_with_tscai_bats(split_nm, ep, bler_cfg, pol, sc, False, bats_ns=bats, custom_messages=cm)
        bs_l.append(1.0 if rb.all_protected_slas_met else 0.0)
        ba_l.append(float(rb.class_timely_rate["async_event"]))
    return rg_tag, arm_nm, sd, {"nom_sla": ns_l, "nom_asy": na_l, "nom_wue": nw_l, "bler20_sla": bs_l, "bler20_asy": ba_l}


def _cpp_v9_worker(args):
    rg_nm, pol_specs, out_str, ep_s, ep_c, sync_str = args
    doc = run_standalone_cpp17_stack_v9(
        pol_specs, Path(out_str), ep_start=ep_s, ep_count=ep_c, regime=rg_nm,
        sync_episodes_path=(Path(sync_str) if sync_str else None),
    )
    return rg_nm, doc["results"]


def detect_v9_boundaries(gen_summary: Dict[str, dict], ref_arm: str = "PredVQ_v9_Adapt") -> dict:
    sla_higher: List[dict] = []
    asy_higher: List[dict] = []
    comp_arms = ("LinearIdxV9_46p", "FixedPLCPrio_PureVQDPP", "NoVQ_v9_lam6.0", "QMIX_2Tier_5s_Unshielded", "HardPLC_PredVQ_v9")
    for sc_n, g in gen_summary.items():
        r_sla = g[ref_arm]["sla"]["mean"]
        r_asy = g[ref_arm]["async_timely"]["mean"]
        for ba in comp_arms:
            if ba not in g:
                continue
            b_sla = g[ba]["sla"]["mean"]
            b_asy = g[ba]["async_timely"]["mean"]
            if b_sla - r_sla >= 0.01:
                sla_higher.append({"scenario": sc_n, "baseline_arm": ba, "ref_minus_base_sla_pp": round((r_sla - b_sla) * 100.0, 2)})
            if b_asy - r_asy >= 0.0025 and b_sla >= 0.95:
                asy_higher.append({
                    "scenario": sc_n,
                    "baseline_arm": ba,
                    "ref_minus_base_async_pp": round((r_asy - b_asy) * 100.0, 2),
                    "baseline_sla_pct": round(b_sla * 100.0, 2),
                })
    return {
        "universal_dominance_across_all_regimes": (len(sla_higher) == 0 and len(asy_higher) == 0),
        "scenarios_where_baseline_sla_exceeds_proposed": sla_higher,
        "scenarios_where_feasible_baseline_async_exceeds_proposed": asy_higher,
    }


def _make_cpp_v9_policy_specs(bundles: dict, seeds: Sequence[int]) -> List[dict]:
    v9b = bundles["v9_s2"]["checkpoints_best_val"]
    v8b = bundles["v8_s2"]["checkpoints_best_val"]
    specs: List[dict] = []
    a = V9_FROZEN_ARCH
    v9_hyper = [
        1.0 if a.use_contract_weight else 0.0,
        1.0 if a.split_backlog_pert_weight else 0.0,
        1.0 if a.use_log_f1 else 0.0,
        1.0 if a.use_risk_input_feat else 0.0,
        float(a.contract_weight_exp),
        float(a.pert_coef),
        float(a.cusum_h),
        float(a.cusum_slope),
        float(a.debt_risk_coef),
        float(a.debt_risk_deadband),
        1.0 if a.linear_budget_risk else 0.0,
        float(a.budget_r_safe),
        float(a.budget_lin_gain),
    ]
    for sd in seeds:
        ss = str(sd)
        specs.append({"arm": "PredVQ_v9_Adapt", "seed": sd, "kind": "predvq_v9_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": a.eta_pred, "theta": v9b["predvq_v9"][ss], "hyper": v9_hyper})
        specs.append({"arm": "PredVQ_v9_s0.00", "seed": sd, "kind": "predvq_v9_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": 0.0, "eta_pred": a.eta_pred, "theta": v9b["predvq_v9"][ss], "hyper": v9_hyper})
        specs.append({"arm": "LinearIdxV9_46p", "seed": sd, "kind": "linear_idx_v9", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": a.eta_pred, "theta": bundles["v9_s2"]["linear_v9_46p_checkpoints"][ss], "hyper": v9_hyper})
        specs.append({"arm": "HardPLC_PredVQ_v9", "seed": sd, "kind": "hard_plc_predvq_v9", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": a.eta_pred, "theta": v9b["predvq_v9"][ss], "hyper": v9_hyper})
        specs.append({"arm": "NoVQ_v9_lam6.0", "seed": sd, "kind": "predvq_v9_mlp", "mode_code": 2, "mask_class_id": 1, "use_vq": False, "fixed_risk_s": 0.0, "eta_pred": a.eta_pred, "theta": v9b["novq_v9_lam6.0"][ss], "hyper": v9_hyper})
        # Frozen v8 head-to-head in C++17
        specs.append({"arm": "PredVQ_v8_Adapt", "seed": sd, "kind": "predvq_v8_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": v8b["predvq_ms"][ss]})
        specs.append({"arm": "QMIX_2Tier_5s_Unshielded", "seed": sd, "kind": "lgqp_qmix_2tier", "use_vq": True, "r_min": -1, "r_stress": -1, "theta": bundles["qmix"]["agent_checkpoints_best_val"][ss]})
        specs.append({"arm": "QMIX_2Tier_5s_FullShell", "seed": sd, "kind": "lgqp_qmix_2tier", "use_vq": True, "use_oarc_la": True, "r_min": 3, "r_stress": 5, "theta": bundles["qmix"]["agent_checkpoints_best_val"][ss]})
    vp = bundles["v7_rules"]["best_vqdpp"]["params"]
    vr_hy = [float(vp["v_async"]), float(vp["base_plc"]), float(vp["base_vis"]), float(vp["w_plc"]), float(vp["w_vis"]), float(vp["w_fair"]), float(vp["prb_pen"])]
    specs.append({"arm": "FixedPLCPrio_PureVQDPP", "seed": 11, "kind": "fixed_plc_pure_vqdpp", "use_vq": True, "r_min": 3, "r_stress": 5, "hyper": vr_hy})
    specs.append({"arm": "CausalExact1Batch_BnB_v2", "seed": 11, "kind": "causal_exact_1batch_bnb", "use_vq": True, "r_min": 3, "r_stress": 5, "hyper": [24.0, 4.5, 1.10, 0.16, 0.28, 0.25, 6.5, 3.0, 2.5]})
    specs.append({"arm": "CG_Type1_PF", "seed": 11, "kind": "cg_type1_pf", "use_vq": False, "r_min": -1, "r_stress": -1})
    return specs


def execute_v9_dev104_oneshot(workers: int = 56, smoke_dir: Optional[Path] = None) -> dict:
    """ONE-SHOT frozen held-out evaluation on virgin `dev[1500..1603]` (`N = 104`, `allow_cert=False`).

    When `smoke_dir` is provided, runs end-to-end strictly on `TRAIN [0..3]` (`split='train'`, `2` seeds)
    inside `smoke_dir` without touching `dev[1500..1603]` or `V9_OUT_DIR`.
    """
    t0 = time.perf_counter()
    smoke_mode = smoke_dir is not None
    out_dir = smoke_dir if smoke_dir is not None else V9_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    locks = verify_all_326_prior_locks_untouched()
    prot_sha = "SMOKE_DRY_RUN" if smoke_mode else verify_v9_pre_exec_hashes()

    receipt_p = out_dir / V9_RECEIPT_PATH.name
    details_p = out_dir / V9_DETAILS_PATH.name
    summary_p = out_dir / V9_SUMMARY_PATH.name
    lock_p = out_dir / V9_LOCK_PATH.name

    if not smoke_mode:
        if receipt_p.exists():
            raise RuntimeError(f"ONE-SHOT GUARD TRIGGERED: {receipt_p} already exists! Refusing to re-run dev[1500..1603]!")
        write_json(receipt_p, {
            "status": "STARTED",
            "utc_started": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "slice": "dev[1500..1603]",
            "n_episodes": len(V9_DEV104_EPISODES),
            "allow_cert": False,
            "protocol_sha256": prot_sha,
        })

    bundles = _load_all_v9_bundles()
    seeds = list(E3_SEEDS_10[:2] if smoke_mode else E3_SEEDS_10)
    split_nm = "train" if smoke_mode else "dev"
    eps: Tuple[int, ...] = (0, 1, 2, 3) if smoke_mode else V9_DEV104_EPISODES

    main_arms: List[Tuple[str, List[int]]] = [
        ("PredVQ_v9_Adapt", seeds),
        ("PredVQ_v9_FinalIter", seeds),
        *[(f"PredVQ_v9_s{sv:.2f}", seeds) for sv in PARETO_RISK_S_5],
        *[(f"NoVQ_v9_lam{lam:.1f}", seeds) for lam in NOVQ_LAM_SWEEP_4],
        ("LinearIdxV9_46p", seeds),
        ("HardPLC_PredVQ_v9", seeds),
        ("PredVQ_v8_Adapt", seeds),
        ("PredVQ_v8_s0.00", seeds),
        ("HardPLC_PredVQ_v8", seeds),
        ("NoVQ_v8_lam6.0", seeds),
        ("LinearIdxV8_44p", seeds),
        ("FixedPLCPrio_PureVQDPP", [11]),
        ("CausalExact1Batch_BnB_v2", [11]),
        ("QMIX_2Tier_5s_FullShell", seeds),
        ("QMIX_2Tier_5s_Unshielded", seeds),
        ("Becker2025_HybridCG_10s", seeds),
        ("CG_Type1_PF", [11]),
    ]
    gen_arms: List[Tuple[str, List[int]]] = [
        ("PredVQ_v9_Adapt", seeds),
        ("PredVQ_v9_s0.00", seeds),
        ("PredVQ_v8_Adapt", seeds),
        ("HardPLC_PredVQ_v9", seeds),
        ("LinearIdxV9_46p", seeds),
        ("NoVQ_v9_lam6.0", seeds),
        ("FixedPLCPrio_PureVQDPP", [11]),
        ("CausalExact1Batch_BnB_v2", [11]),
        ("QMIX_2Tier_5s_Unshielded", seeds),
    ]

    # Pre-compile C99 & C++17 binaries, verify 0 cross-language snapshot mismatches, & export sync EESM episodes
    compile_v9_c99_kernel()
    compile_v9_cpp_stack()
    cpp_specs = _make_cpp_v9_policy_specs(bundles, seeds)
    parity_specs = []
    for want_arm in ("PredVQ_v9_Adapt", "LinearIdxV9_46p", "HardPLC_PredVQ_v9", "NoVQ_v9_lam6.0", "CausalExact1Batch_BnB_v2"):
        sp = next(x for x in cpp_specs if x["arm"] == want_arm and x["seed"] == 11)
        parity_specs.append((sp, _make_v9_eval_policy(want_arm, 11, bundles)))
    parity_tmp = out_dir / "tmp_parity_v9"
    cpp_parity_res = verify_cross_language_grant_parity_v9(parity_specs, parity_tmp, arch=V9_FROZEN_ARCH, n_snapshots=(12 if smoke_mode else 48))
    for fp in parity_tmp.glob("*"):
        fp.unlink(missing_ok=True)
    parity_tmp.rmdir()
    sync_path = out_dir / "tmp_sync_eesm_bler20_dev104.json"
    export_python_sync_episodes_for_cpp_v8(split_nm, eps, "eesm_bler20", sync_path, num_ues=16, allow_cert=False)

    print(
        f"[V9 {'SMOKE' if smoke_mode else 'DEV104 ONE-SHOT'}] Parity verified "
        f"(mismatches={cpp_parity_res['total_mismatches']}/{cpp_parity_res['n_snapshots']*cpp_parity_res['n_arms_tested']}). "
        f"Launching eval on {split_nm}[{eps[0]}..{eps[-1]}] across {workers} workers...",
        flush=True,
    )
    ind_r_by: Dict[str, Dict[str, list]] = {}
    sh_r_by: Dict[str, Dict[str, dict]] = {}
    gen_raw: Dict[str, Dict[str, Dict[str, dict]]] = {sc_n: {} for sc_n in GEN_SCENARIOS_11}
    timing_raw: Dict[str, Dict[str, Dict[str, dict]]] = {rg: {} for rg in TIMING_CFGS_4}
    cpp_results: Dict[str, dict] = {}
    cpp_sync_res: dict = {}

    qmix_cf_rates: List[float] = []

    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        f_main = {}
        for arm, s_list in main_arms:
            for sd in s_list:
                pol = _make_v9_eval_policy(arm, sd, bundles)
                f_main[pool.submit(_c8_main_worker, (arm, sd, pol, C8_SHIFTS, split_nm, eps, False))] = (arm, sd)

        f_gen = {}
        for sc_n in GEN_SCENARIOS_11:
            for arm, s_list in gen_arms:
                for sd in s_list:
                    pol = _make_v9_eval_policy(arm, sd, bundles)
                    f_gen[pool.submit(_v9_gen_worker, (sc_n, arm, sd, pol, split_nm, eps))] = (sc_n, arm, sd)

        f_tim = {}
        for rg_tag in TIMING_CFGS_4:
            for arm_nm, coll_mode, mask_cls in STAGE1_V9_ARMS_5:
                pol_mode = "pred_vq" if coll_mode == "pred_vq" else "settled_vq"
                for sd in seeds:
                    th = bundles["v9_s1"]["checkpoints_best"][rg_tag][arm_nm][str(sd)]
                    f_tim[pool.submit(_v9_timing_worker, (rg_tag, arm_nm, pol_mode, mask_cls, sd, th, split_nm, eps))] = (rg_tag, arm_nm, sd)

        f_cpp = {}
        for rg_nm in CPP_V8_REGIMES_7:
            out_p = out_dir / f"tmp_cpp_v9_{rg_nm}.json"
            f_cpp[pool.submit(_cpp_v9_worker, (rg_nm, cpp_specs, str(out_p), int(eps[0]), len(eps), None))] = rg_nm
        out_sync = out_dir / "tmp_cpp_v9_sync_eesm_bler20.json"
        f_cpp_sync = pool.submit(_cpp_v9_worker, ("cpp_16ue_eesm_bler20", cpp_specs, str(out_sync), int(eps[0]), len(eps), str(sync_path)))

        for f in as_completed(f_main):
            arm, sd, _ia, ir, _sa, sr = f.result()
            ind_r_by.setdefault(arm, {})[str(sd)] = ir
            sh_r_by.setdefault(arm, {})[str(sd)] = sr
        print(f"  [DONE] Main 4-regime + tighten ({len(f_main)} jobs) in {time.perf_counter()-t0:.1f}s", flush=True)

        for f in as_completed(f_gen):
            sc_n, arm, sd, ms, asys, prbs = f.result()
            gen_raw[sc_n].setdefault(arm, {})[str(sd)] = {"sla": ms, "async": asys, "prb": prbs}
        print(f"  [DONE] 11-regime generalization ({len(f_gen)} jobs) in {time.perf_counter()-t0:.1f}s", flush=True)

        for f in as_completed(f_tim):
            rg_tag, arm_nm, sd, d = f.result()
            timing_raw[rg_tag].setdefault(arm_nm, {})[str(sd)] = d
        print(f"  [DONE] Stage-1 4-timing ({len(f_tim)} jobs) in {time.perf_counter()-t0:.1f}s", flush=True)

        for f in as_completed(f_cpp):
            rg_nm, rows = f.result()
            by_a: Dict[str, List[dict]] = {}
            for r in rows:
                by_a.setdefault(r["arm"], []).append(r["agg"])
            agg_rg: Dict[str, dict] = {}
            for anm, al in by_a.items():
                rec = {
                    "n_seeds": len(al),
                    "met": round(sum(x["met"] for x in al) / len(al), 6),
                    "async_timely": round(sum(x["async"] for x in al) / len(al), 6),
                    "wue": round(sum(x["wue"] for x in al) / len(al), 6),
                    "prb": round(sum(x["prb"] for x in al) / len(al), 6),
                    "emp_init_bler": round(sum(x["emp_init_bler"] for x in al) / len(al), 6),
                    "pre_la_init_bler": round(sum(x.get("pre_la_init_bler", x["emp_init_bler"]) for x in al) / len(al), 6),
                }
                if "lat_p50_us" in al[0]:
                    rec["cpp_lat_batches"] = int(al[0]["lat_batches"])
                    rec["cpp_lat_p50_us"] = round(sum(x["lat_p50_us"] for x in al) / len(al), 3)
                    rec["cpp_lat_p99_us"] = round(sum(x["lat_p99_us"] for x in al) / len(al), 3)
                    rec["cpp_lat_p999_us"] = round(sum(x["lat_p999_us"] for x in al) / len(al), 3)
                    rec["cpp_lat_max_us"] = round(max(x["lat_max_us"] for x in al), 3)
                    rec["cpp_lat_gt500us_cnt"] = int(sum(x["lat_gt500us_cnt"] for x in al))
                agg_rg[anm] = rec
            cpp_results[rg_nm] = agg_rg
        _, sync_rows = f_cpp_sync.result()
        by_s: Dict[str, List[dict]] = {}
        for r in sync_rows:
            by_s.setdefault(r["arm"], []).append(r["agg"])
        cpp_sync_res = {
            anm: {
                "n_seeds": len(al),
                "cpp17_sync_sla": round(sum(x["met"] for x in al) / len(al), 6),
                "cpp17_sync_async": round(sum(x["async"] for x in al) / len(al), 6),
            }
            for anm, al in by_s.items()
        }
        print(f"  [DONE] C++17 7-regime + sync variance decomp in {time.perf_counter()-t0:.1f}s", flush=True)

    # Clean temp files
    sync_path.unlink(missing_ok=True)
    for rg_nm in CPP_V8_REGIMES_7:
        (out_dir / f"tmp_cpp_v9_{rg_nm}.json").unlink(missing_ok=True)
    out_sync.unlink(missing_ok=True)

    # Measure QMIX_2Tier_5s_FullShell exact CF override rate on nominal (all evaluated seeds)
    sc = SeedSplitConfig()
    nom_cfg = make_v4_cell_config(5_000 * MS)
    for sd in seeds:
        qp = LGQPQMix2TierFullOARCShellPolicy(bundles["qmix"]["agent_checkpoints_best_val"][str(sd)], name=f"qmix_cf_{sd}", r_stress=5, record_cf_audit=True)
        for ep in eps:
            run_episode(split_nm, ep, nom_cfg, qp, sc, False)
        qmix_cf_rates.append(float(qp.summary_rates()["cbf_true_override_frac"]))

    # Aggregate Main Summary
    main_summary: Dict[str, dict] = {}
    for arm, s_list in main_arms:
        m_ns = _mat_ind(ind_r_by[arm], eps, "met")
        m_na = _mat_ind(ind_r_by[arm], eps, "async")
        m_nw = _mat_ind(ind_r_by[arm], eps, "wue")
        m_s3 = _mat_stress3(sh_r_by[arm])
        m_b20 = _mat_shift(sh_r_by[arm], C5_STRESS_3[0], "met")
        m_oll = _mat_shift(sh_r_by[arm], C5_STRESS_3[1], "met")
        m_r10 = _mat_shift(sh_r_by[arm], C5_STRESS_3[2], "met")
        m_tg = _mat_shift(sh_r_by[arm], "ood_sla_tighten_pure", "met")
        m_tga = _mat_shift(sh_r_by[arm], "ood_sla_tighten_pure", "async")
        main_summary[arm] = {
            "n_seeds": len(s_list),
            "nom_sla": clustered_mean_ci95(m_ns, seed=201),
            "nom_async": clustered_mean_ci95(m_na, seed=202),
            "nom_wue": clustered_mean_ci95(m_nw, seed=203),
            "stress3_sla": clustered_mean_ci95(m_s3, seed=204),
            "bler20_sla": clustered_mean_ci95(m_b20, seed=206),
            "olla_sla": clustered_mean_ci95(m_oll, seed=207),
            "recov10s_sla": clustered_mean_ci95(m_r10, seed=208),
            "tighten_sla": clustered_mean_ci95(m_tg, seed=209),
            "tighten_async": clustered_mean_ci95(m_tga, seed=210),
        }

    # Aggregate 11-regime generalization & boundary detector
    gen_summary: Dict[str, dict] = {}
    for sc_n in GEN_SCENARIOS_11:
        gs: Dict[str, dict] = {}
        for arm, s_list in gen_arms:
            sd_strs = [str(s) for s in s_list]
            gs[arm] = {
                "sla": clustered_mean_ci95([gen_raw[sc_n][arm][ss]["sla"] for ss in sd_strs], seed=301),
                "async_timely": clustered_mean_ci95([gen_raw[sc_n][arm][ss]["async"] for ss in sd_strs], seed=302),
                "prb_util": clustered_mean_ci95([gen_raw[sc_n][arm][ss]["prb"] for ss in sd_strs], seed=303),
            }
        gen_summary[sc_n] = gs
    boundaries_v9 = detect_v9_boundaries(gen_summary, "PredVQ_v9_Adapt")

    # Aggregate Stage-1 4-timing
    timing_summary: Dict[str, dict] = {}
    for rg_tag in TIMING_CFGS_4:
        td: Dict[str, dict] = {}
        sd_strs = [str(s) for s in seeds]
        for arm_nm, _, _ in STAGE1_V9_ARMS_5:
            td[arm_nm] = {
                "nom_sla": clustered_mean_ci95([timing_raw[rg_tag][arm_nm][ss]["nom_sla"] for ss in sd_strs], seed=401),
                "nom_async": clustered_mean_ci95([timing_raw[rg_tag][arm_nm][ss]["nom_asy"] for ss in sd_strs], seed=402),
                "nom_wue": clustered_mean_ci95([timing_raw[rg_tag][arm_nm][ss]["nom_wue"] for ss in sd_strs], seed=403),
                "bler20_sla": clustered_mean_ci95([timing_raw[rg_tag][arm_nm][ss]["bler20_sla"] for ss in sd_strs], seed=404),
            }
        for b_nm in ("StaticContract_Alpha98", "StaticClass_CPT_Only", "HARQSlack_AnalyticTau", "Unconditional_U1"):
            td[f"h2h_PredVQ_v9_vs_{b_nm}_nom_async"] = paired_dual_stats_v75(
                [timing_raw[rg_tag]["PredVQ_v9"][ss]["nom_asy"] for ss in sd_strs],
                [timing_raw[rg_tag][b_nm][ss]["nom_asy"] for ss in sd_strs],
                n_boot=(400 if smoke_mode else 6000), seed=412,
            )
            td[f"h2h_PredVQ_v9_vs_{b_nm}_bler20_sla"] = paired_dual_stats_v75(
                [timing_raw[rg_tag]["PredVQ_v9"][ss]["bler20_sla"] for ss in sd_strs],
                [timing_raw[rg_tag][b_nm][ss]["bler20_sla"] for ss in sd_strs],
                n_boot=(400 if smoke_mode else 6000), seed=413,
            )
        timing_summary[rg_tag] = td

    # Key Head-to-Head Paired Tests
    sd_strs_all = [str(s) for s in seeds]
    nb = 400 if smoke_mode else 8000
    h2h: Dict[str, dict] = {
        "v9_vs_v8_nom_async": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_Adapt"], eps, "async"), _mat_ind(ind_r_by["PredVQ_v8_Adapt"], eps, "async"), n_boot=nb, seed=501),
        "v9_vs_v8_nom_wue": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_Adapt"], eps, "wue"), _mat_ind(ind_r_by["PredVQ_v8_Adapt"], eps, "wue"), n_boot=nb, seed=502),
        "v9_vs_v8_stress3_sla": paired_dual_stats_v75(_mat_stress3(sh_r_by["PredVQ_v9_Adapt"]), _mat_stress3(sh_r_by["PredVQ_v8_Adapt"]), n_boot=nb, seed=503),
        "v9_adapt_vs_v9_s0_stress3_sla": paired_dual_stats_v75(_mat_stress3(sh_r_by["PredVQ_v9_Adapt"]), _mat_stress3(sh_r_by["PredVQ_v9_s0.00"]), n_boot=nb, seed=504),
        "v8_adapt_vs_v8_s0_stress3_sla": paired_dual_stats_v75(_mat_stress3(sh_r_by["PredVQ_v8_Adapt"]), _mat_stress3(sh_r_by["PredVQ_v8_s0.00"]), n_boot=nb, seed=505),
        "v9_vs_v8_tighten_sla": paired_dual_stats_v75(_mat_shift(sh_r_by["PredVQ_v9_Adapt"], "ood_sla_tighten_pure", "met"), _mat_shift(sh_r_by["PredVQ_v8_Adapt"], "ood_sla_tighten_pure", "met"), n_boot=nb, seed=506),
        "v9_vs_v8_eesm_nom_async": paired_dual_stats_v75([gen_raw["eesm_nom"]["PredVQ_v9_Adapt"][ss]["async"] for ss in sd_strs_all], [gen_raw["eesm_nom"]["PredVQ_v8_Adapt"][ss]["async"] for ss in sd_strs_all], n_boot=nb, seed=507),
        "v9_vs_v8_eesm_olla_async": paired_dual_stats_v75([gen_raw["eesm_olla"]["PredVQ_v9_Adapt"][ss]["async"] for ss in sd_strs_all], [gen_raw["eesm_olla"]["PredVQ_v8_Adapt"][ss]["async"] for ss in sd_strs_all], n_boot=nb, seed=508),
        "v9_vs_v8_eesm_bler20_sla": paired_dual_stats_v75([gen_raw["eesm_bler20"]["PredVQ_v9_Adapt"][ss]["sla"] for ss in sd_strs_all], [gen_raw["eesm_bler20"]["PredVQ_v8_Adapt"][ss]["sla"] for ss in sd_strs_all], n_boot=nb, seed=509),
        "v9_vs_novq9_lam6_stress3_sla": paired_dual_stats_v75(_mat_stress3(sh_r_by["PredVQ_v9_Adapt"]), _mat_stress3(sh_r_by["NoVQ_v9_lam6.0"]), n_boot=nb, seed=510),
        "v9_vs_novq9_lam6_nom_async": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_Adapt"], eps, "async"), _mat_ind(ind_r_by["NoVQ_v9_lam6.0"], eps, "async"), n_boot=nb, seed=511),
        "v9_vs_lin9_nom_async": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_Adapt"], eps, "async"), _mat_ind(ind_r_by["LinearIdxV9_46p"], eps, "async"), n_boot=nb, seed=512),
        "v9_vs_hardplc9_plc_heavy_async": paired_dual_stats_v75([gen_raw["mix_plc_heavy"]["PredVQ_v9_Adapt"][ss]["async"] for ss in sd_strs_all], [gen_raw["mix_plc_heavy"]["HardPLC_PredVQ_v9"][ss]["async"] for ss in sd_strs_all], n_boot=nb, seed=513),
        "v9_vs_vqdpp_nom_async": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_Adapt"], eps, "async"), _mat_ind(ind_r_by["FixedPLCPrio_PureVQDPP"], eps, "async"), n_boot=nb, seed=514),
        "v9_vs_qmix_shell_nom_async": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_Adapt"], eps, "async"), _mat_ind(ind_r_by["QMIX_2Tier_5s_FullShell"], eps, "async"), n_boot=nb, seed=515),
        "v9_vs_bnb_nom_async": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_Adapt"], eps, "async"), _mat_ind(ind_r_by["CausalExact1Batch_BnB_v2"], eps, "async"), n_boot=nb, seed=516),
        "v9_vs_bnb_eesm_nom_async": paired_dual_stats_v75([gen_raw["eesm_nom"]["PredVQ_v9_Adapt"][ss]["async"] for ss in sd_strs_all], [gen_raw["eesm_nom"]["CausalExact1Batch_BnB_v2"]["11"]["async"]], n_boot=nb, seed=517),
    }

    # Evaluate Pre-Registered Acceptance Gates honestly!
    v9m = main_summary["PredVQ_v9_Adapt"]
    v8m = main_summary["PredVQ_v8_Adapt"]
    gates = {
        "G1_nominal": (
            v9m["nom_sla"]["mean"] >= 0.999
            and (v9m["nom_async"]["mean"] - v8m["nom_async"]["mean"]) >= -0.003
            and (v9m["nom_wue"]["mean"] - v8m["nom_wue"]["mean"]) >= -0.003
        ),
        "G2_stress3_and_adapt_p": (
            (v9m["stress3_sla"]["mean"] - v8m["stress3_sla"]["mean"]) >= 0.015
            and float(h2h["v9_adapt_vs_v9_s0_stress3_sla"]["boot_p_raw"]) < 0.05
        ),
        "G3_sla_tighten_90pct": v9m["tighten_sla"]["mean"] >= 0.90,
        "G4_eesm_nom_and_bler20": (
            (gen_summary["eesm_nom"]["PredVQ_v9_Adapt"]["async_timely"]["mean"] - gen_summary["eesm_nom"]["PredVQ_v8_Adapt"]["async_timely"]["mean"]) >= 0.04
            and (gen_summary["eesm_bler20"]["PredVQ_v9_Adapt"]["sla"]["mean"] - gen_summary["eesm_bler20"]["PredVQ_v8_Adapt"]["sla"]["mean"]) >= -0.02
        ),
        "G5_11reg_zero_losses": bool(boundaries_v9["universal_dominance_across_all_regimes"]),
    }

    summary_doc = {
        "slice": f"{split_nm}[{eps[0]}..{eps[-1]}]",
        "n_episodes": len(eps),
        "allow_cert": False,
        "protocol_sha256": prot_sha,
        "prior_locks": locks,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "arch": asdict(V9_FROZEN_ARCH),
        "pre_registered_gates": gates,
        "all_python_gates_passed": all(gates.values()),
        "qmix_5s_fullshell_cf_override_dev104": {
            "mean_pct": round(sum(qmix_cf_rates) / len(qmix_cf_rates) * 100.0, 2),
            "per_seed_pct": [round(x * 100.0, 2) for x in qmix_cf_rates],
        },
        "main_summary": main_summary,
        "gen11_summary": gen_summary,
        "boundaries_11reg": boundaries_v9,
        "stage1_4timing_dev104": timing_summary,
        "head_to_head": h2h,
        "cpp17_parity": cpp_parity_res,
        "cpp17_7regimes": cpp_results,
        "cpp17_sync_eesm_bler20": cpp_sync_res,
    }
    write_json(details_p, {"ind_r_by": ind_r_by, "sh_r_by": sh_r_by, "gen_raw": gen_raw, "timing_raw": timing_raw})
    write_json(summary_p, summary_doc)
    write_json(receipt_p, {
        "status": "COMPLETED_ONCE",
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "slice": f"{split_nm}[{eps[0]}..{eps[-1]}]",
        "n_episodes": len(eps),
        "allow_cert": False,
        "protocol_sha256": prot_sha,
        "summary_sha256": sha256_file(summary_p),
    })

    if not smoke_mode:
        lock_files = {
            p.as_posix(): sha256_file(p)
            for p in (
                Path("r20_6g_tsn/std_rl/v9_predvq_core.py"),
                Path("r20_6g_tsn/std_rl/v9_baselines_and_c99.py"),
                Path("r20_6g_tsn/std_rl/v9_dev104_study.py"),
                C99_V9_SRC,
                CPP_V9_SRC,
                V9_STAGE1_BUNDLE,
                V9_STAGE2_BUNDLE,
                V9_DEV64_SUMMARY,
                V9_PROTOCOL_PATH,
                details_p,
                summary_p,
                receipt_p,
            )
        }
        write_json(lock_p, {"version": "v9_predvq_dev104_20261207", "prior_locks_verified": 326, "files": lock_files})
    print(f"[V9 {'SMOKE' if smoke_mode else 'DEV104 ONE-SHOT'} COMPLETE] wall={summary_doc['wall_seconds']}s gates={gates}", flush=True)
    return summary_doc


def main() -> None:
    import tempfile

    ap = argparse.ArgumentParser()
    ap.add_argument("--train-all", action="store_true")
    ap.add_argument("--dry-run-smoke", action="store_true")
    ap.add_argument("--freeze-protocol", action="store_true")
    ap.add_argument("--execute-dev104-once", action="store_true")
    ap.add_argument("--workers", type=int, default=56)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.train_all:
        run_v9_train_all(workers=args.workers, smoke=args.smoke)
    elif args.dry_run_smoke:
        with tempfile.TemporaryDirectory() as td:
            execute_v9_dev104_oneshot(workers=args.workers, smoke_dir=Path(td))
            print("DRY_RUN_SMOKE_PASS", flush=True)
    elif args.freeze_protocol:
        res = freeze_v9_dev104_protocol()
        print(json.dumps(res, indent=2))
    elif args.execute_dev104_once:
        execute_v9_dev104_oneshot(workers=args.workers)
    else:
        ap.error("Specify --train-all, --dry-run-smoke, --freeze-protocol, or --execute-dev104-once")


if __name__ == "__main__":
    main()
