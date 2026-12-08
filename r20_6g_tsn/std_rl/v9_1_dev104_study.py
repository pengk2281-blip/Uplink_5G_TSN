r"""v9.1 Unified Non-Attenuating Contract-Weighted & Control-Effort-Observed `PredVQ-RL v9.1`
10-Seed Study & One-Shot Held-Out `dev[1604..1707]` (`N = 104`, `allow_cert=False`).

Strictly enforces ALL overnight red lines & all 5 updated mechanical hard gates:
  1. Preserves 100% of all `326/326` frozen historical SHA-256 locks (`v4..v8`) AND frozen `v9` untouched.
  2. ZERO `cert[...]` access anywhere (`allow_cert=False` hardcoded on every simulation call).
  3. NEVER touches retired `dev[1500..1603]`; exclusive virgin held-out slice is `dev[1604..1707]` (`N = 104`).
  4. `--train-all` touches ONLY `TRAIN [0..911]` and `DEV64 [1016..1079]`.
  5. `--freeze-protocol` locks SHA-256 hashes of all `v9.1` source files, C99/C++17 kernels, and 10-seed
     checkpoints BEFORE touching `dev[1604..1707]`.
  6. `--execute-dev104-once` enforces an empty-receipt guard (`EXECUTION_RECEIPT_V9_1_DEV104.json`)
     and evaluates all 5 mechanical hard gates programmatically with ZERO post-hoc relaxation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import (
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
    PredVQv8NativeC99Policy,
    export_python_sync_episodes_for_cpp_v8,
)
from r20_6g_tsn.std_rl.v8_cert18_core_and_study import (
    CPP_V8_REGIMES_7,
    PARETO_RISK_S_5,
    TIMING_CFGS_4,
    V8_STAGE1_BUNDLE,
    V8_STAGE2_BUNDLE,
    _run_episode_indep_eesm_v8,
)
from r20_6g_tsn.std_rl.v8_predvq_core import (
    build_nonaligned_phase_messages,
    make_timing_regime_cell_config,
    run_episode_with_tscai_bats,
)
from r20_6g_tsn.std_rl.v9_1_baselines_and_c99 import (
    CPP_V91_SRC,
    HardPLCPredVQHybridV91Policy,
    LinearIdxV91Policy,
    PredVQv91NativeC99Policy,
    compile_v91_cpp_stack,
    run_standalone_cpp17_stack_v91,
    train_linear_v91_cem_seed,
    v91_hyper_vector,
    verify_cross_language_grant_parity_v91,
)
from r20_6g_tsn.std_rl.v9_baselines_and_c99 import (
    C99_V9_HDR,
    C99_V9_SRC,
    compile_v9_c99_kernel,
    load_v9_c99_lib,
)
from r20_6g_tsn.std_rl.v9_1_predvq_core import (
    PredVQv91CausalPolicy,
    V91ArchConfig,
    train_v91_policy_seed,
)
from r20_6g_tsn.std_rl.v9_dev104_study import (
    GEN_SCENARIOS_11,
    verify_all_326_prior_locks_untouched,
)

# Frozen winning `v9.1` architecture (locked strictly from DEV64 probes before 10-seed training!)
V91_FROZEN_ARCH: V91ArchConfig = V91ArchConfig()

V91_OUT_DIR = Path("r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208")
V91_STAGE1_BUNDLE = V91_OUT_DIR / "v9_1_stage1_4timing_10seeds_dev64.json"
V91_STAGE2_BUNDLE = V91_OUT_DIR / "v9_1_stage2_10seeds.json"
V91_DEV64_SUMMARY = V91_OUT_DIR / "v9_1_dev64_gate_and_latency_summary.json"
V91_PROTOCOL_PATH = V91_OUT_DIR / "PROTOCOL_V9_1_DEV104_LOCKED.md"
V91_DETAILS_PATH = V91_OUT_DIR / "v9_1_dev104_full_details.json"
V91_SUMMARY_PATH = V91_OUT_DIR / "summary_v9_1_dev104.json"
V91_RECEIPT_PATH = V91_OUT_DIR / "EXECUTION_RECEIPT_V9_1_DEV104.json"
V91_LOCK_PATH = V91_OUT_DIR / "V9_1_DEV104_SHA256_LOCK.json"

# Exclusive virgin held-out development slice `dev[1604..1707]` (`N = 104`, strictly `split='dev'`, ZERO `cert`!)
V91_DEV104_EPISODES: Tuple[int, ...] = tuple(range(1604, 1708))

STAGE1_V91_ARMS_5: Tuple[Tuple[str, str, bool], ...] = (
    ("PredVQ_v9_1", "pred_vq", True),
    ("StaticContract_Alpha98", "static_contract_alpha98", True),
    ("StaticClass_CPT_Only", "static_class_plc", False),
    ("HARQSlack_AnalyticTau", "harq_slack", False),
    ("Unconditional_U1", "uncond_u1", False),
)


# ---------------------------------------------------------------------------
# 1. Stage 1 & Stage 2 Training (`TRAIN [0..911]` -> `DEV64 [1016..1079]`, ZERO `dev[1604..1707]`!)
# ---------------------------------------------------------------------------

def _stage1_v91_worker(args: Tuple[str, str, str, bool, int, bool]) -> Tuple[str, str, int, dict]:
    rg_tag, arm_nm, coll_mode, mask_cls, seed, smoke = args
    arch = replace(V91_FROZEN_ARCH, mask_class_identity=mask_cls)
    tb, tf, meta = train_v91_policy_seed(
        seed=seed, collector_mode=coll_mode, timing_regime=rg_tag, arch=arch, smoke=smoke
    )
    if not meta["zero_fallback_verified"]:
        raise AssertionError(f"Non-zero fallback in Stage 1 v9.1 {rg_tag}/{arm_nm}/s={seed}")

    pol_mode = "pred_vq" if coll_mode == "pred_vq" else "settled_vq"
    pol = PredVQv91NativeC99Policy(tb, name=f"s1_v91_{arm_nm}_{seed}", mode=pol_mode, fixed_risk_s=None, arch=arch)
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


def _stage2_v91_rl_worker(args: Tuple[str, int, str, Optional[float], bool]) -> Tuple[str, int, dict]:
    arm_key, seed, coll_mode, lam_override, smoke = args
    tb, tf, meta = train_v91_policy_seed(
        seed=seed,
        collector_mode=coll_mode,
        timing_regime="cfg1_colocated_k2",
        arch=V91_FROZEN_ARCH,
        lam_max_override=lam_override,
        smoke=smoke,
    )
    if not meta["zero_fallback_verified"]:
        raise AssertionError(f"Non-zero fallback in Stage 2 v9.1 {arm_key}/s={seed}")
    return arm_key, seed, {"theta_best": tb, "theta_final": tf, "meta": meta}


def _stage2_v91_lin_worker(args: Tuple[int, bool]) -> Tuple[int, List[float], dict]:
    seed, smoke = args
    w, meta = train_linear_v91_cem_seed(seed=seed, arch=V91_FROZEN_ARCH, smoke=smoke)
    return seed, w, meta


def measure_c99_latency_v91(theta: Sequence[float], smoke: bool = False) -> dict:
    """Measure warmup-stabilized ISO C99 `PredVqV91Ctx` kernel latency (`12,240` batches) & assert 100.000% SHA-256 identity."""
    compile_v9_c99_kernel()
    lib = load_v9_c99_lib()
    sc = SeedSplitConfig()
    n_eps = 2 if smoke else 12
    out: Dict[str, dict] = {}
    for tag, cfg in [("16ue_nominal", make_v4_cell_config()), ("32ue_congested", make_congested_scaled_cell_config("congested_32ue"))]:
        pol_c = PredVQv91NativeC99Policy(theta, name=f"lat_v91_{tag}", arch=V91_FROZEN_ARCH)
        pol_py = PredVQv91CausalPolicy(theta, name=f"py_v91_{tag}", arch=V91_FROZEN_ARCH)
        r_wc = run_episode("train", 0, cfg, pol_c, sc, False)
        r_wp = run_episode("train", 0, cfg, pol_py, sc, False)
        if r_wc.decision_trace_sha256 != r_wp.decision_trace_sha256:
            raise AssertionError(f"v9.1 C99 vs Python SHA-256 mismatch on {tag}!")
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


def run_v91_train_all(workers: int = 56, smoke: bool = False) -> dict:
    """Train ALL 10-seed v9.1 models + equal-pool baselines + Stage-1 4-timing (incl. StaticContract_Alpha98)."""
    t0 = time.perf_counter()
    locks = verify_all_326_prior_locks_untouched()
    compile_v9_c99_kernel()

    seeds = list(E3_SEEDS_10[:2] if smoke else E3_SEEDS_10)
    s1_jobs = [(rg, arm_nm, cm, mc, sd, smoke) for rg in TIMING_CFGS_4 for (arm_nm, cm, mc) in STAGE1_V91_ARMS_5 for sd in seeds]
    s2_rl_jobs = [("predvq_v9_1", sd, "pred_vq", None, smoke) for sd in seeds] + [
        (f"novq_v9_1_lam{lam:.1f}", sd, "no_vq", lam, smoke) for lam in NOVQ_LAM_SWEEP_4 for sd in seeds
    ]
    s2_lin_jobs = [(sd, smoke) for sd in seeds]

    print(
        f"[V9.1 TRAIN-ALL] Launching {len(s2_rl_jobs)} Stage-2 RL + {len(s2_lin_jobs)} Linear46 + "
        f"{len(s1_jobs)} Stage-1 jobs = {len(s2_rl_jobs)+len(s2_lin_jobs)+len(s1_jobs)} total across {workers} workers...",
        flush=True,
    )

    s1_raw: Dict[str, Dict[str, Dict[str, dict]]] = {rg: {a[0]: {} for a in STAGE1_V91_ARMS_5} for rg in TIMING_CFGS_4}
    s2_ckpt_best: Dict[str, Dict[str, List[float]]] = {}
    s2_ckpt_final: Dict[str, Dict[str, List[float]]] = {}
    s2_meta: Dict[str, Dict[str, dict]] = {}
    lin_ckpt: Dict[str, List[float]] = {}
    lin_meta: Dict[str, dict] = {}
    done_cnt = 0
    tot_jobs = len(s2_rl_jobs) + len(s2_lin_jobs) + len(s1_jobs)

    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        f_rl = {pool.submit(_stage2_v91_rl_worker, j): ("rl", j[0], j[1]) for j in s2_rl_jobs}
        f_ln = {pool.submit(_stage2_v91_lin_worker, j): ("ln", "lin46", j[0]) for j in s2_lin_jobs}
        f_s1 = {pool.submit(_stage1_v91_worker, j): ("s1", f"{j[0]}/{j[1]}", j[4]) for j in s1_jobs}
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
        for arm_nm, _, _ in STAGE1_V91_ARMS_5:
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
            rd[f"h2h_PredVQ_v9_1_vs_{b_nm}_nom_async"] = paired_dual_stats_v75(
                [s1_raw[rg]["PredVQ_v9_1"][str(sd)]["ep_nom_asy"] for sd in seeds],
                [s1_raw[rg][b_nm][str(sd)]["ep_nom_asy"] for sd in seeds],
                n_boot=4000, seed=112,
            )
            rd[f"h2h_PredVQ_v9_1_vs_{b_nm}_bler20_sla"] = paired_dual_stats_v75(
                [s1_raw[rg]["PredVQ_v9_1"][str(sd)]["ep_bler20_sla"] for sd in seeds],
                [s1_raw[rg][b_nm][str(sd)]["ep_bler20_sla"] for sd in seeds],
                n_boot=4000, seed=113,
            )
        s1_summary[rg] = rd

    V91_OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_json(V91_STAGE1_BUNDLE, {
        "seeds": seeds,
        "smoke": smoke,
        "arch": asdict(V91_FROZEN_ARCH),
        "summary_dev64": s1_summary,
        "checkpoints_best": {
            rg: {arm_nm: {str(sd): s1_raw[rg][arm_nm][str(sd)]["theta_best"] for sd in seeds} for arm_nm, _, _ in STAGE1_V91_ARMS_5}
            for rg in TIMING_CFGS_4
        },
    })
    write_json(V91_STAGE2_BUNDLE, {
        "seeds": seeds,
        "smoke": smoke,
        "arch": asdict(V91_FROZEN_ARCH),
        "checkpoints_best_val": s2_ckpt_best,
        "checkpoints_final_iter": s2_ckpt_final,
        "training_meta_and_curves": s2_meta,
        "linear_v9_1_46p_checkpoints": lin_ckpt,
        "linear_v9_1_46p_meta": lin_meta,
    })

    c99_lat = measure_c99_latency_v91(s2_ckpt_best["predvq_v9_1"][str(seeds[0])], smoke=smoke)
    pvq_curves = [s2_meta["predvq_v9_1"][str(sd)]["curve"] for sd in seeds if s2_meta["predvq_v9_1"][str(sd)].get("curve")]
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
        "arch": asdict(V91_FROZEN_ARCH),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "stage1_4timing_dev64": s1_summary,
        "mean_predvq_v9_1_learning_curve": mean_curve,
        "c99_kernel_latency_v9_1": c99_lat,
    }
    write_json(V91_DEV64_SUMMARY, dev_doc)
    print(
        f"[V9.1 TRAIN-ALL COMPLETE] wall={dev_doc['wall_seconds']}s "
        f"c99_16ue_p50={c99_lat['16ue_nominal']['p50_us']}us c99_32ue_p50={c99_lat['32ue_congested']['p50_us']}us",
        flush=True,
    )
    return dev_doc


# ---------------------------------------------------------------------------
# 2. Pre-Registration Protocol Lock & ONE-SHOT Held-Out `dev[1604..1707]` (`N = 104`)
# ---------------------------------------------------------------------------

def _required_v91_pre_lock_inputs() -> Tuple[Path, ...]:
    return (
        Path("r20_6g_tsn/std_rl/v9_1_predvq_core.py"),
        Path("r20_6g_tsn/std_rl/v9_1_baselines_and_c99.py"),
        Path("r20_6g_tsn/std_rl/v9_1_dev104_study.py"),
        C99_V9_HDR,
        C99_V9_SRC,
        CPP_V91_SRC,
        V91_STAGE1_BUNDLE,
        V91_STAGE2_BUNDLE,
        V8_STAGE1_BUNDLE,
        V8_STAGE2_BUNDLE,
        V74_QMIX_5S_BUNDLE,
    )


def freeze_v91_dev104_protocol() -> dict:
    verify_all_326_prior_locks_untouched()
    for out_p in (V91_DETAILS_PATH, V91_SUMMARY_PATH, V91_RECEIPT_PATH, V91_LOCK_PATH):
        if out_p.exists():
            raise RuntimeError(f"Pre-registration violated: {out_p} already exists before protocol freeze!")
    hashes = {p.as_posix(): sha256_file(p) for p in _required_v91_pre_lock_inputs()}
    lines = [
        "# Pre-Registered One-Shot Held-Out Development Protocol (`v9.1` — `dev[1604..1707]`, `N = 104`)",
        "",
        f"- **UTC Timestamp Locked**: `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        "- **Target Held-Out Slice**: `dev[1604..1707]` (`split='dev'`, `N = 104` virgin held-out episodes; `allow_cert=False`; ZERO `cert` access; `dev[1500..1603]` strictly retired!).",
        "- **One-Shot Guarantee**: Executed **EXACTLY ONCE** via empty-receipt guard (`EXECUTION_RECEIPT_V9_1_DEV104.json`); ZERO post-evaluation tuning or re-runs allowed.",
        f"- **Frozen Architecture (`V91_FROZEN_ARCH`)**: `{json.dumps(asdict(V91_FROZEN_ARCH))}`",
        "- **Pre-Registered 5 Mechanical Hard Gates for Option C (`CERT19 = cert[3000..3103]`) — 100% ALL REQUIRED**:",
        "  1. `M1`: All 5 pre-registered held-out gates `G1..G5` PASS;",
        "  2. `M2`: Comprehensive clear lead over frozen `v8` on same slice without robbing Peter to pay Paul (`3-Stress >= v8 + 1.5 pp` AND paired `p < 0.05`, `Tight >= 90.0%`, `eesm_nom Asy >= v8 + 4.0 pp`, `NomSLA >= 99.9%`, `NomAsy/W-UE >= v8 - 0.30 pp`, AND Python 11 regimes + 4 timing ablations wins clearly > losses with ZERO single-regime regression `> 2.0 pp`);",
        "  3. `M3`: `PredVQ_v9_1_Adapt` beats equal-pool `NoVQ_v9_1_lam6.0` on `3-Stress SLA` with paired `p < 0.05`;",
        "  4. `M4`: `PredVQ_v9_1_Adapt` beats equal-pool `LinearIdxV91_46p` on BOTH Nominal Async & `3-Stress`, AND `Adapt vs s=0.00` on `3-Stress` has paired `p < 0.05`;",
        "  5. `M5`: C++17 `7`-regime standalone stack clearly beats `v8` overall (esp. `cpp_16ue_nom` clearly up, zero major regression), `0` cross-language snapshot mismatches, and `326/326` prior SHA-256 locks intact.",
        "",
        "## Pre-Execution Input SHA-256 Hashes (`0` Post-Lock Edits Enforced)",
        "",
    ] + [f"- `{k}`: `{v}`" for k, v in hashes.items()]
    V91_OUT_DIR.mkdir(parents=True, exist_ok=True)
    V91_PROTOCOL_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"protocol_path": V91_PROTOCOL_PATH.as_posix(), "protocol_sha256": sha256_file(V91_PROTOCOL_PATH), "inputs": hashes}


def verify_v91_pre_exec_hashes() -> str:
    txt = V91_PROTOCOL_PATH.read_text(encoding="utf-8")
    for p in _required_v91_pre_lock_inputs():
        cur = sha256_file(p)
        if f"- `{p.as_posix()}`: `{cur}`" not in txt:
            raise RuntimeError(f"Post-lock modification detected for {p.as_posix()} against {V91_PROTOCOL_PATH}!")
    return sha256_file(V91_PROTOCOL_PATH)


def _load_all_v91_bundles() -> dict:
    return {
        "v91_s1": json.loads(V91_STAGE1_BUNDLE.read_text(encoding="utf-8")),
        "v91_s2": json.loads(V91_STAGE2_BUNDLE.read_text(encoding="utf-8")),
        "v8_s1": json.loads(V8_STAGE1_BUNDLE.read_text(encoding="utf-8")),
        "v8_s2": json.loads(V8_STAGE2_BUNDLE.read_text(encoding="utf-8")),
        "qmix": json.loads(V74_QMIX_5S_BUNDLE.read_text(encoding="utf-8")),
        "v7_rules": json.loads(V7_OARCV5_RULES.read_text(encoding="utf-8")),
        "becker10": json.loads(V73_BECKER_10SEED_BUNDLE.read_text(encoding="utf-8")),
    }


def _make_v91_eval_policy(arm: str, seed: int, bundles: dict):
    ss = str(seed)
    b91 = bundles["v91_s2"]["checkpoints_best_val"]
    f91 = bundles["v91_s2"]["checkpoints_final_iter"]
    v8b = bundles["v8_s2"]["checkpoints_best_val"]

    if arm == "PredVQ_v9_1_Adapt":
        return PredVQv91NativeC99Policy(b91["predvq_v9_1"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH)
    if arm == "PredVQ_v9_1_FinalIter":
        return PredVQv91NativeC99Policy(f91["predvq_v9_1"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH)
    if arm.startswith("PredVQ_v9_1_s"):
        sv = float(arm.split("PredVQ_v9_1_s")[1])
        return PredVQv91NativeC99Policy(b91["predvq_v9_1"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=sv, arch=V91_FROZEN_ARCH)
    if arm.startswith("NoVQ_v9_1_lam"):
        lam_s = arm.split("NoVQ_v9_1_lam")[1]
        return PredVQv91NativeC99Policy(b91[f"novq_v9_1_lam{lam_s}"][ss], name=f"{arm}_s{seed}", mode="no_vq", fixed_risk_s=0.0, arch=V91_FROZEN_ARCH, enable_la_vq_term=False)
    if arm == "LinearIdxV91_46p":
        return LinearIdxV91Policy(bundles["v91_s2"]["linear_v9_1_46p_checkpoints"][ss], name=f"{arm}_s{seed}", arch=V91_FROZEN_ARCH)
    if arm == "HardPLC_PredVQ_v9_1":
        return HardPLCPredVQHybridV91Policy(b91["predvq_v9_1"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH)
    # Frozen v8 reference on same slice
    if arm == "PredVQ_v8_Adapt":
        return PredVQv8NativeC99Policy(v8b["predvq_ms"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None)
    if arm == "PredVQ_v8_s0.00":
        return PredVQv8NativeC99Policy(v8b["predvq_ms"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=0.0)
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
    raise ValueError(f"Unknown v9.1 eval arm={arm!r}")


def _v91_gen_worker(args) -> Tuple[str, str, int, List[float], List[float], List[float]]:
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


def _v91_timing_worker(args) -> Tuple[str, str, int, dict]:
    rg_tag, arm_nm, pol_kind, pol_mode, mask_cls, sd, th, split_nm, eps = args
    if pol_kind == "v8":
        pol = PredVQv8NativeC99Policy(th, name=f"dev104_v8_{sd}", mode="pred_vq", fixed_risk_s=None, mask_class_identity=True)
    else:
        arch = replace(V91_FROZEN_ARCH, mask_class_identity=mask_cls)
        pol = PredVQv91NativeC99Policy(th, name=f"dev104_{arm_nm}_{sd}", mode=pol_mode, fixed_risk_s=None, arch=arch)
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


def _cpp_v91_worker(args):
    rg_nm, pol_specs, out_str, ep_s, ep_c, sync_str = args
    doc = run_standalone_cpp17_stack_v91(
        pol_specs, Path(out_str), ep_start=ep_s, ep_count=ep_c, regime=rg_nm,
        sync_episodes_path=(Path(sync_str) if sync_str else None),
    )
    return rg_nm, doc["results"]


def detect_v91_boundaries(gen_summary: Dict[str, dict], ref_arm: str = "PredVQ_v9_1_Adapt") -> dict:
    sla_higher: List[dict] = []
    asy_higher: List[dict] = []
    comp_arms = ("LinearIdxV91_46p", "FixedPLCPrio_PureVQDPP", "NoVQ_v9_1_lam6.0", "QMIX_2Tier_5s_Unshielded", "HardPLC_PredVQ_v9_1")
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


def _make_cpp_v91_policy_specs(bundles: dict, seeds: Sequence[int]) -> List[dict]:
    b91 = bundles["v91_s2"]["checkpoints_best_val"]
    v8b = bundles["v8_s2"]["checkpoints_best_val"]
    hv = v91_hyper_vector(V91_FROZEN_ARCH)
    specs: List[dict] = []
    for sd in seeds:
        ss = str(sd)
        specs.append({"arm": "PredVQ_v9_1_Adapt", "seed": sd, "kind": "predvq_v9_1_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": b91["predvq_v9_1"][ss], "hyper": hv})
        specs.append({"arm": "PredVQ_v9_1_s0.00", "seed": sd, "kind": "predvq_v9_1_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": 0.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": b91["predvq_v9_1"][ss], "hyper": hv})
        specs.append({"arm": "LinearIdxV91_46p", "seed": sd, "kind": "linear_idx_v9_1", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": bundles["v91_s2"]["linear_v9_1_46p_checkpoints"][ss], "hyper": hv})
        specs.append({"arm": "HardPLC_PredVQ_v9_1", "seed": sd, "kind": "hard_plc_predvq_v9_1", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": b91["predvq_v9_1"][ss], "hyper": hv})
        specs.append({"arm": "NoVQ_v9_1_lam6.0", "seed": sd, "kind": "predvq_v9_1_mlp", "mode_code": 2, "mask_class_id": 1, "use_vq": False, "fixed_risk_s": 0.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": b91["novq_v9_1_lam6.0"][ss], "hyper": hv})
        specs.append({"arm": "PredVQ_v8_Adapt", "seed": sd, "kind": "predvq_v8_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": v8b["predvq_ms"][ss]})
        specs.append({"arm": "QMIX_2Tier_5s_Unshielded", "seed": sd, "kind": "lgqp_qmix_2tier", "use_vq": True, "r_min": -1, "r_stress": -1, "theta": bundles["qmix"]["agent_checkpoints_best_val"][ss]})
        specs.append({"arm": "QMIX_2Tier_5s_FullShell", "seed": sd, "kind": "lgqp_qmix_2tier", "use_vq": True, "use_oarc_la": True, "r_min": 3, "r_stress": 5, "theta": bundles["qmix"]["agent_checkpoints_best_val"][ss]})
    vp = bundles["v7_rules"]["best_vqdpp"]["params"]
    vr_hy = [float(vp["v_async"]), float(vp["base_plc"]), float(vp["base_vis"]), float(vp["w_plc"]), float(vp["w_vis"]), float(vp["w_fair"]), float(vp["prb_pen"])]
    specs.append({"arm": "FixedPLCPrio_PureVQDPP", "seed": 11, "kind": "fixed_plc_pure_vqdpp", "use_vq": True, "r_min": 3, "r_stress": 5, "hyper": vr_hy})
    specs.append({"arm": "CausalExact1Batch_BnB_v2", "seed": 11, "kind": "causal_exact_1batch_bnb", "use_vq": True, "r_min": 3, "r_stress": 5, "hyper": [24.0, 4.5, 1.10, 0.16, 0.28, 0.25, 6.5, 3.0, 2.5]})
    specs.append({"arm": "CG_Type1_PF", "seed": 11, "kind": "cg_type1_pf", "use_vq": False, "r_min": -1, "r_stress": -1})
    return specs


def evaluate_5_mechanical_hard_gates(
    main_summary: dict,
    gen_summary: dict,
    boundaries_11reg: dict,
    timing_summary: dict,
    h2h: dict,
    cpp_results: dict,
    cpp_parity_res: dict,
    locks: dict,
) -> dict:
    """Strictly evaluate ALL 5 updated mechanical hard gates for Option C (`CERT19`) authorization."""
    m91 = main_summary["PredVQ_v9_1_Adapt"]
    mv8 = main_summary["PredVQ_v8_Adapt"]
    mlin = main_summary["LinearIdxV91_46p"]

    # Gate 1: G1..G5 all PASS
    g1 = (
        m91["nom_sla"]["mean"] >= 0.999
        and (m91["nom_async"]["mean"] - mv8["nom_async"]["mean"]) >= -0.003
        and (m91["nom_wue"]["mean"] - mv8["nom_wue"]["mean"]) >= -0.003
    )
    g2 = (
        (m91["stress3_sla"]["mean"] - mv8["stress3_sla"]["mean"]) >= 0.015
        and float(h2h["v91_adapt_vs_v91_s0_stress3_sla"]["boot_p_raw"]) < 0.05
    )
    g3 = m91["tighten_sla"]["mean"] >= 0.90
    g4 = (
        (gen_summary["eesm_nom"]["PredVQ_v9_1_Adapt"]["async_timely"]["mean"] - gen_summary["eesm_nom"]["PredVQ_v8_Adapt"]["async_timely"]["mean"]) >= 0.04
        and (gen_summary["eesm_bler20"]["PredVQ_v9_1_Adapt"]["sla"]["mean"] - gen_summary["eesm_bler20"]["PredVQ_v8_Adapt"]["sla"]["mean"]) >= -0.02
    )
    g5 = bool(boundaries_11reg["universal_dominance_across_all_regimes"])
    g1_to_g5 = {"G1_nominal": g1, "G2_stress3_and_adapt_p": g2, "G3_sla_tighten_90pct": g3, "G4_eesm_nom_and_bler20": g4, "G5_11reg_zero_losses": g5}
    m1_pass = all(g1_to_g5.values())

    # Gate 2: Comprehensive clear lead over v8 without robbing Peter to pay Paul
    # Check primary metric across ALL 11 Python gen scenarios + 4 timing regimes (nom_asy & bler20_sla)
    v8_ledger_rows: List[dict] = []
    wins_vs_v8, losses_vs_v8, max_reg_pp = 0, 0, 0.0
    for sc_n in GEN_SCENARIOS_11:
        r91 = gen_summary[sc_n]["PredVQ_v9_1_Adapt"]
        rv8 = gen_summary[sc_n]["PredVQ_v8_Adapt"]
        d_sla = (r91["sla"]["mean"] - rv8["sla"]["mean"]) * 100.0
        d_asy = (r91["async_timely"]["mean"] - rv8["async_timely"]["mean"]) * 100.0
        # Primary comparison metric: SLA for stress-limited `eesm_bler20`, Async (with non-degraded SLA) otherwise
        if sc_n == "eesm_bler20":
            prim = d_sla
            reg_here = max(0.0, -d_sla)
        else:
            prim = d_asy if d_sla >= -0.5 else d_sla
            reg_here = max(0.0, -d_sla, -d_asy)
        max_reg_pp = max(max_reg_pp, reg_here)
        if prim >= 0.25:
            wins_vs_v8 += 1
        elif prim <= -0.25:
            losses_vs_v8 += 1
        v8_ledger_rows.append({"regime": sc_n, "d_sla_pp": round(d_sla, 2), "d_asy_pp": round(d_asy, 2), "max_reg_pp": round(reg_here, 2)})

    for rg_tag in TIMING_CFGS_4:
        t91 = timing_summary[rg_tag]["PredVQ_v9_1"]
        tv8 = timing_summary[rg_tag]["PredVQ_v8_RL"]
        d_ns = (t91["nom_sla"]["mean"] - tv8["nom_sla"]["mean"]) * 100.0
        d_na = (t91["nom_async"]["mean"] - tv8["nom_async"]["mean"]) * 100.0
        d_b20 = (t91["bler20_sla"]["mean"] - tv8["bler20_sla"]["mean"]) * 100.0
        reg_here = max(0.0, -d_ns, -d_na, -d_b20)
        max_reg_pp = max(max_reg_pp, reg_here)
        # Count each timing regime on both nominal async and bler20 SLA
        for val in (d_na, d_b20):
            if val >= 0.25:
                wins_vs_v8 += 1
            elif val <= -0.25:
                losses_vs_v8 += 1
        v8_ledger_rows.append({"regime": f"timing_{rg_tag}", "d_nom_sla_pp": round(d_ns, 2), "d_nom_asy_pp": round(d_na, 2), "d_bler20_sla_pp": round(d_b20, 2), "max_reg_pp": round(reg_here, 2)})

    m2_pass = (
        g1
        and (m91["stress3_sla"]["mean"] - mv8["stress3_sla"]["mean"]) >= 0.015
        and float(h2h["v91_vs_v8_stress3_sla"]["boot_p_raw"]) < 0.05
        and g3
        and (gen_summary["eesm_nom"]["PredVQ_v9_1_Adapt"]["async_timely"]["mean"] - gen_summary["eesm_nom"]["PredVQ_v8_Adapt"]["async_timely"]["mean"]) >= 0.04
        and (wins_vs_v8 > losses_vs_v8)
        and (max_reg_pp <= 2.0)
    )

    # Gate 3: vs equal-pool NoVQ (lam6.0) on 3-Stress SLA positive AND paired p < 0.05
    m3_pass = (
        float(h2h["v91_vs_novq91_lam6_stress3_sla"]["mean_diff"]) > 0.0
        and float(h2h["v91_vs_novq91_lam6_stress3_sla"]["boot_p_raw"]) < 0.05
    )

    # Gate 4: vs equal-pool LinearIdx on BOTH NomAsy & 3-Stress, AND Adapt vs s=0.00 paired p < 0.05
    m4_pass = (
        (m91["nom_async"]["mean"] > mlin["nom_async"]["mean"])
        and (m91["stress3_sla"]["mean"] > mlin["stress3_sla"]["mean"])
        and float(h2h["v91_adapt_vs_v91_s0_stress3_sla"]["mean_diff"]) > 0.0
        and float(h2h["v91_adapt_vs_v91_s0_stress3_sla"]["boot_p_raw"]) < 0.05
    )

    # Gate 5: C++17 7-regime clearly beats v8 overall (esp. cpp_16ue_nom >= +4 pp, zero major >2 pp regression), 0 parity mismatches, 326/326 locks
    cpp_wins, cpp_losses, cpp_max_reg = 0, 0, 0.0
    cpp_deltas: Dict[str, dict] = {}
    for rg_nm in CPP_V8_REGIMES_7:
        c91 = cpp_results[rg_nm]["PredVQ_v9_1_Adapt"]
        cv8 = cpp_results[rg_nm]["PredVQ_v8_Adapt"]
        ds = (c91["met"] - cv8["met"]) * 100.0
        da = (c91["async_timely"] - cv8["async_timely"]) * 100.0
        if "bler20" in rg_nm:
            prim = ds
            reg_c = max(0.0, -ds)
        else:
            prim = da if ds >= -0.5 else ds
            reg_c = max(0.0, -ds, -da)
        cpp_max_reg = max(cpp_max_reg, reg_c)
        if prim >= 0.5:
            cpp_wins += 1
        elif prim <= -0.5:
            cpp_losses += 1
        cpp_deltas[rg_nm] = {"d_sla_pp": round(ds, 2), "d_asy_pp": round(da, 2), "max_reg_pp": round(reg_c, 2)}

    m5_pass = (
        cpp_deltas["cpp_16ue_nom"]["d_asy_pp"] >= 4.0
        and cpp_wins > cpp_losses
        and cpp_max_reg <= 2.0
        and int(cpp_parity_res["total_mismatches"]) == 0
        and int(locks["total"]) == 326
    )

    hard_5 = {
        "M1_G1_G5_all_pass": m1_pass,
        "M2_v8_comprehensive_lead_no_rob_peter": m2_pass,
        "M3_vs_NoVQ_lam6_stress3_p05": m3_pass,
        "M4_vs_LinearIdx_and_Adapt_vs_s0": m4_pass,
        "M5_cpp17_7reg_parity0_locks326": m5_pass,
    }
    return {
        "G1_to_G5": g1_to_g5,
        "mechanical_hard_gates_5": hard_5,
        "cert19_hard_gate_authorized": all(hard_5.values()),
        "v8_11reg_plus_4timing_diagnostics": {
            "wins_vs_v8": wins_vs_v8,
            "losses_vs_v8": losses_vs_v8,
            "max_single_regime_regression_pp": round(max_reg_pp, 2),
            "rows": v8_ledger_rows,
        },
        "cpp17_vs_v8_diagnostics": {
            "wins_vs_v8": cpp_wins,
            "losses_vs_v8": cpp_losses,
            "max_single_regime_regression_pp": round(cpp_max_reg, 2),
            "per_regime": cpp_deltas,
        },
    }


def execute_v91_dev104_oneshot(workers: int = 56, smoke_dir: Optional[Path] = None) -> dict:
    """ONE-SHOT frozen held-out evaluation on exclusive virgin `dev[1604..1707]` (`N = 104`, `allow_cert=False`)."""
    t0 = time.perf_counter()
    smoke_mode = smoke_dir is not None
    out_dir = smoke_dir if smoke_dir is not None else V91_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    locks = verify_all_326_prior_locks_untouched()
    prot_sha = "SMOKE_DRY_RUN" if smoke_mode else verify_v91_pre_exec_hashes()

    receipt_p = out_dir / V91_RECEIPT_PATH.name
    details_p = out_dir / V91_DETAILS_PATH.name
    summary_p = out_dir / V91_SUMMARY_PATH.name
    lock_p = out_dir / V91_LOCK_PATH.name

    if not smoke_mode:
        if receipt_p.exists():
            raise RuntimeError(f"ONE-SHOT GUARD TRIGGERED: {receipt_p} already exists! Refusing to re-run dev[1604..1707]!")
        write_json(receipt_p, {
            "status": "STARTED",
            "utc_started": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "slice": "dev[1604..1707]",
            "n_episodes": len(V91_DEV104_EPISODES),
            "allow_cert": False,
            "protocol_sha256": prot_sha,
        })

    bundles = _load_all_v91_bundles()
    seeds = list(E3_SEEDS_10[:2] if smoke_mode else E3_SEEDS_10)
    split_nm = "train" if smoke_mode else "dev"
    eps: Tuple[int, ...] = (0, 1, 2, 3) if smoke_mode else V91_DEV104_EPISODES

    main_arms: List[Tuple[str, List[int]]] = [
        ("PredVQ_v9_1_Adapt", seeds),
        ("PredVQ_v9_1_FinalIter", seeds),
        *[(f"PredVQ_v9_1_s{sv:.2f}", seeds) for sv in PARETO_RISK_S_5],
        *[(f"NoVQ_v9_1_lam{lam:.1f}", seeds) for lam in NOVQ_LAM_SWEEP_4],
        ("LinearIdxV91_46p", seeds),
        ("HardPLC_PredVQ_v9_1", seeds),
        ("PredVQ_v8_Adapt", seeds),
        ("PredVQ_v8_s0.00", seeds),
        ("FixedPLCPrio_PureVQDPP", [11]),
        ("CausalExact1Batch_BnB_v2", [11]),
        ("QMIX_2Tier_5s_FullShell", seeds),
        ("QMIX_2Tier_5s_Unshielded", seeds),
        ("Becker2025_HybridCG_10s", seeds),
        ("CG_Type1_PF", [11]),
    ]
    gen_arms: List[Tuple[str, List[int]]] = [
        ("PredVQ_v9_1_Adapt", seeds),
        ("PredVQ_v9_1_s0.00", seeds),
        ("PredVQ_v8_Adapt", seeds),
        ("HardPLC_PredVQ_v9_1", seeds),
        ("LinearIdxV91_46p", seeds),
        ("NoVQ_v9_1_lam6.0", seeds),
        ("FixedPLCPrio_PureVQDPP", [11]),
        ("CausalExact1Batch_BnB_v2", [11]),
        ("QMIX_2Tier_5s_Unshielded", seeds),
    ]

    compile_v9_c99_kernel()
    compile_v91_cpp_stack()
    cpp_specs = _make_cpp_v91_policy_specs(bundles, seeds)
    parity_specs = []
    for want_arm in ("PredVQ_v9_1_Adapt", "LinearIdxV91_46p", "HardPLC_PredVQ_v9_1", "NoVQ_v9_1_lam6.0", "CausalExact1Batch_BnB_v2"):
        sp = next(x for x in cpp_specs if x["arm"] == want_arm and x["seed"] == 11)
        parity_specs.append((sp, _make_v91_eval_policy(want_arm, 11, bundles)))
    parity_tmp = out_dir / "tmp_parity_v91"
    cpp_parity_res = verify_cross_language_grant_parity_v91(parity_specs, parity_tmp, arch=V91_FROZEN_ARCH, n_snapshots=(12 if smoke_mode else 48))
    for fp in parity_tmp.glob("*"):
        fp.unlink(missing_ok=True)
    parity_tmp.rmdir()
    sync_path = out_dir / "tmp_sync_eesm_bler20_v91_dev104.json"
    export_python_sync_episodes_for_cpp_v8(split_nm, eps, "eesm_bler20", sync_path, num_ues=16, allow_cert=False)

    print(
        f"[V9.1 {'SMOKE' if smoke_mode else 'DEV104 ONE-SHOT'}] Parity verified "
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

    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        f_main = {}
        for arm, s_list in main_arms:
            for sd in s_list:
                pol = _make_v91_eval_policy(arm, sd, bundles)
                f_main[pool.submit(_c8_main_worker, (arm, sd, pol, C8_SHIFTS, split_nm, eps, False))] = (arm, sd)

        f_gen = {}
        for sc_n in GEN_SCENARIOS_11:
            for arm, s_list in gen_arms:
                for sd in s_list:
                    pol = _make_v91_eval_policy(arm, sd, bundles)
                    f_gen[pool.submit(_v91_gen_worker, (sc_n, arm, sd, pol, split_nm, eps))] = (sc_n, arm, sd)

        f_tim = {}
        for rg_tag in TIMING_CFGS_4:
            for arm_nm, coll_mode, mask_cls in STAGE1_V91_ARMS_5:
                pol_mode = "pred_vq" if coll_mode == "pred_vq" else "settled_vq"
                for sd in seeds:
                    th = bundles["v91_s1"]["checkpoints_best"][rg_tag][arm_nm][str(sd)]
                    f_tim[pool.submit(_v91_timing_worker, (rg_tag, arm_nm, "v91", pol_mode, mask_cls, sd, th, split_nm, eps))] = (rg_tag, arm_nm, sd)
            for sd in seeds:
                th8 = bundles["v8_s1"]["checkpoints_best"][rg_tag]["PredVQ_RL"][str(sd)]
                f_tim[pool.submit(_v91_timing_worker, (rg_tag, "PredVQ_v8_RL", "v8", "pred_vq", True, sd, th8, split_nm, eps))] = (rg_tag, "PredVQ_v8_RL", sd)

        f_cpp = {}
        for rg_nm in CPP_V8_REGIMES_7:
            out_p = out_dir / f"tmp_cpp_v91_{rg_nm}.json"
            f_cpp[pool.submit(_cpp_v91_worker, (rg_nm, cpp_specs, str(out_p), int(eps[0]), len(eps), None))] = rg_nm
        out_sync = out_dir / "tmp_cpp_v91_sync_eesm_bler20.json"
        f_cpp_sync = pool.submit(_cpp_v91_worker, ("cpp_16ue_eesm_bler20", cpp_specs, str(out_sync), int(eps[0]), len(eps), str(sync_path)))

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
        print(f"  [DONE] Stage-1 4-timing + v8 comparison ({len(f_tim)} jobs) in {time.perf_counter()-t0:.1f}s", flush=True)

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

    sync_path.unlink(missing_ok=True)
    for rg_nm in CPP_V8_REGIMES_7:
        (out_dir / f"tmp_cpp_v91_{rg_nm}.json").unlink(missing_ok=True)
    out_sync.unlink(missing_ok=True)

    # Exact QMIX_FullShell CF override rate on nominal
    sc = SeedSplitConfig()
    nom_cfg = make_v4_cell_config(5_000 * MS)
    qmix_cf_rates: List[float] = []
    for sd in seeds:
        qp = LGQPQMix2TierFullOARCShellPolicy(bundles["qmix"]["agent_checkpoints_best_val"][str(sd)], name=f"qmix_cf_{sd}", r_stress=5, record_cf_audit=True)
        for ep in eps:
            run_episode(split_nm, ep, nom_cfg, qp, sc, False)
        qmix_cf_rates.append(float(qp.summary_rates()["cbf_true_override_frac"]))

    main_summary: Dict[str, dict] = {}
    for arm, s_list in main_arms:
        main_summary[arm] = {
            "n_seeds": len(s_list),
            "nom_sla": clustered_mean_ci95(_mat_ind(ind_r_by[arm], eps, "met"), seed=201),
            "nom_async": clustered_mean_ci95(_mat_ind(ind_r_by[arm], eps, "async"), seed=202),
            "nom_wue": clustered_mean_ci95(_mat_ind(ind_r_by[arm], eps, "wue"), seed=203),
            "stress3_sla": clustered_mean_ci95(_mat_stress3(sh_r_by[arm]), seed=204),
            "bler20_sla": clustered_mean_ci95(_mat_shift(sh_r_by[arm], C5_STRESS_3[0], "met"), seed=206),
            "olla_sla": clustered_mean_ci95(_mat_shift(sh_r_by[arm], C5_STRESS_3[1], "met"), seed=207),
            "recov10s_sla": clustered_mean_ci95(_mat_shift(sh_r_by[arm], C5_STRESS_3[2], "met"), seed=208),
            "tighten_sla": clustered_mean_ci95(_mat_shift(sh_r_by[arm], "ood_sla_tighten_pure", "met"), seed=209),
            "tighten_async": clustered_mean_ci95(_mat_shift(sh_r_by[arm], "ood_sla_tighten_pure", "async"), seed=210),
        }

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
    boundaries_v91 = detect_v91_boundaries(gen_summary, "PredVQ_v9_1_Adapt")

    timing_summary: Dict[str, dict] = {}
    sd_strs_all = [str(s) for s in seeds]
    nb = 400 if smoke_mode else 8000
    for rg_tag in TIMING_CFGS_4:
        td: Dict[str, dict] = {}
        for arm_nm in [a[0] for a in STAGE1_V91_ARMS_5] + ["PredVQ_v8_RL"]:
            td[arm_nm] = {
                "nom_sla": clustered_mean_ci95([timing_raw[rg_tag][arm_nm][ss]["nom_sla"] for ss in sd_strs_all], seed=401),
                "nom_async": clustered_mean_ci95([timing_raw[rg_tag][arm_nm][ss]["nom_asy"] for ss in sd_strs_all], seed=402),
                "nom_wue": clustered_mean_ci95([timing_raw[rg_tag][arm_nm][ss]["nom_wue"] for ss in sd_strs_all], seed=403),
                "bler20_sla": clustered_mean_ci95([timing_raw[rg_tag][arm_nm][ss]["bler20_sla"] for ss in sd_strs_all], seed=404),
            }
        for b_nm in ("StaticContract_Alpha98", "StaticClass_CPT_Only", "HARQSlack_AnalyticTau", "Unconditional_U1", "PredVQ_v8_RL"):
            td[f"h2h_PredVQ_v9_1_vs_{b_nm}_nom_async"] = paired_dual_stats_v75(
                [timing_raw[rg_tag]["PredVQ_v9_1"][ss]["nom_asy"] for ss in sd_strs_all],
                [timing_raw[rg_tag][b_nm][ss]["nom_asy"] for ss in sd_strs_all],
                n_boot=(400 if smoke_mode else 6000), seed=412,
            )
            td[f"h2h_PredVQ_v9_1_vs_{b_nm}_bler20_sla"] = paired_dual_stats_v75(
                [timing_raw[rg_tag]["PredVQ_v9_1"][ss]["bler20_sla"] for ss in sd_strs_all],
                [timing_raw[rg_tag][b_nm][ss]["bler20_sla"] for ss in sd_strs_all],
                n_boot=(400 if smoke_mode else 6000), seed=413,
            )
        timing_summary[rg_tag] = td

    h2h: Dict[str, dict] = {
        "v91_vs_v8_nom_async": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "async"), _mat_ind(ind_r_by["PredVQ_v8_Adapt"], eps, "async"), n_boot=nb, seed=501),
        "v91_vs_v8_nom_wue": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "wue"), _mat_ind(ind_r_by["PredVQ_v8_Adapt"], eps, "wue"), n_boot=nb, seed=502),
        "v91_vs_v8_stress3_sla": paired_dual_stats_v75(_mat_stress3(sh_r_by["PredVQ_v9_1_Adapt"]), _mat_stress3(sh_r_by["PredVQ_v8_Adapt"]), n_boot=nb, seed=503),
        "v91_adapt_vs_v91_s0_stress3_sla": paired_dual_stats_v75(_mat_stress3(sh_r_by["PredVQ_v9_1_Adapt"]), _mat_stress3(sh_r_by["PredVQ_v9_1_s0.00"]), n_boot=nb, seed=504),
        "v8_adapt_vs_v8_s0_stress3_sla": paired_dual_stats_v75(_mat_stress3(sh_r_by["PredVQ_v8_Adapt"]), _mat_stress3(sh_r_by["PredVQ_v8_s0.00"]), n_boot=nb, seed=505),
        "v91_vs_v8_tighten_sla": paired_dual_stats_v75(_mat_shift(sh_r_by["PredVQ_v9_1_Adapt"], "ood_sla_tighten_pure", "met"), _mat_shift(sh_r_by["PredVQ_v8_Adapt"], "ood_sla_tighten_pure", "met"), n_boot=nb, seed=506),
        "v91_vs_v8_eesm_nom_async": paired_dual_stats_v75([gen_raw["eesm_nom"]["PredVQ_v9_1_Adapt"][ss]["async"] for ss in sd_strs_all], [gen_raw["eesm_nom"]["PredVQ_v8_Adapt"][ss]["async"] for ss in sd_strs_all], n_boot=nb, seed=507),
        "v91_vs_v8_eesm_olla_async": paired_dual_stats_v75([gen_raw["eesm_olla"]["PredVQ_v9_1_Adapt"][ss]["async"] for ss in sd_strs_all], [gen_raw["eesm_olla"]["PredVQ_v8_Adapt"][ss]["async"] for ss in sd_strs_all], n_boot=nb, seed=508),
        "v91_vs_v8_eesm_bler20_sla": paired_dual_stats_v75([gen_raw["eesm_bler20"]["PredVQ_v9_1_Adapt"][ss]["sla"] for ss in sd_strs_all], [gen_raw["eesm_bler20"]["PredVQ_v8_Adapt"][ss]["sla"] for ss in sd_strs_all], n_boot=nb, seed=509),
        "v91_vs_novq91_lam6_stress3_sla": paired_dual_stats_v75(_mat_stress3(sh_r_by["PredVQ_v9_1_Adapt"]), _mat_stress3(sh_r_by["NoVQ_v9_1_lam6.0"]), n_boot=nb, seed=510),
        "v91_vs_novq91_lam6_nom_async": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "async"), _mat_ind(ind_r_by["NoVQ_v9_1_lam6.0"], eps, "async"), n_boot=nb, seed=511),
        "v91_vs_lin91_nom_async": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "async"), _mat_ind(ind_r_by["LinearIdxV91_46p"], eps, "async"), n_boot=nb, seed=512),
        "v91_vs_lin91_stress3_sla": paired_dual_stats_v75(_mat_stress3(sh_r_by["PredVQ_v9_1_Adapt"]), _mat_stress3(sh_r_by["LinearIdxV91_46p"]), n_boot=nb, seed=518),
        "v91_vs_hardplc91_plc_heavy_async": paired_dual_stats_v75([gen_raw["mix_plc_heavy"]["PredVQ_v9_1_Adapt"][ss]["async"] for ss in sd_strs_all], [gen_raw["mix_plc_heavy"]["HardPLC_PredVQ_v9_1"][ss]["async"] for ss in sd_strs_all], n_boot=nb, seed=513),
        "v91_vs_vqdpp_nom_async": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "async"), _mat_ind(ind_r_by["FixedPLCPrio_PureVQDPP"], eps, "async"), n_boot=nb, seed=514),
        "v91_vs_qmix_shell_nom_async": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "async"), _mat_ind(ind_r_by["QMIX_2Tier_5s_FullShell"], eps, "async"), n_boot=nb, seed=515),
        "v91_vs_bnb_nom_async": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "async"), _mat_ind(ind_r_by["CausalExact1Batch_BnB_v2"], eps, "async"), n_boot=nb, seed=516),
        "v91_vs_bnb_eesm_nom_async": paired_dual_stats_v75([gen_raw["eesm_nom"]["PredVQ_v9_1_Adapt"][ss]["async"] for ss in sd_strs_all], [gen_raw["eesm_nom"]["CausalExact1Batch_BnB_v2"]["11"]["async"]], n_boot=nb, seed=517),
    }

    gate_eval = evaluate_5_mechanical_hard_gates(
        main_summary, gen_summary, boundaries_v91, timing_summary, h2h, cpp_results, cpp_parity_res, locks
    )

    summary_doc = {
        "slice": f"{split_nm}[{eps[0]}..{eps[-1]}]",
        "n_episodes": len(eps),
        "allow_cert": False,
        "protocol_sha256": prot_sha,
        "prior_locks": locks,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "arch": asdict(V91_FROZEN_ARCH),
        "pre_registered_gates": gate_eval["G1_to_G5"],
        "mechanical_hard_gates_5": gate_eval["mechanical_hard_gates_5"],
        "cert19_hard_gate_authorized": gate_eval["cert19_hard_gate_authorized"],
        "v8_11reg_plus_4timing_diagnostics": gate_eval["v8_11reg_plus_4timing_diagnostics"],
        "cpp17_vs_v8_diagnostics": gate_eval["cpp17_vs_v8_diagnostics"],
        "qmix_5s_fullshell_cf_override_dev104": {
            "mean_pct": round(sum(qmix_cf_rates) / len(qmix_cf_rates) * 100.0, 2),
            "per_seed_pct": [round(x * 100.0, 2) for x in qmix_cf_rates],
        },
        "main_summary": main_summary,
        "gen11_summary": gen_summary,
        "boundaries_11reg": boundaries_v91,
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
                Path("r20_6g_tsn/std_rl/v9_1_predvq_core.py"),
                Path("r20_6g_tsn/std_rl/v9_1_baselines_and_c99.py"),
                Path("r20_6g_tsn/std_rl/v9_1_dev104_study.py"),
                C99_V9_HDR,
                C99_V9_SRC,
                CPP_V91_SRC,
                V91_STAGE1_BUNDLE,
                V91_STAGE2_BUNDLE,
                V91_DEV64_SUMMARY,
                V91_PROTOCOL_PATH,
                details_p,
                summary_p,
                receipt_p,
            )
        }
        write_json(lock_p, {"version": "v9_1_predvq_dev104_20261208", "prior_locks_verified": 326, "files": lock_files})
    print(
        f"[V9.1 {'SMOKE' if smoke_mode else 'DEV104 ONE-SHOT'} COMPLETE] wall={summary_doc['wall_seconds']}s "
        f"G1..G5={gate_eval['G1_to_G5']} HARD5={gate_eval['mechanical_hard_gates_5']} "
        f"CERT19_AUTH={gate_eval['cert19_hard_gate_authorized']}",
        flush=True,
    )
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
        run_v91_train_all(workers=args.workers, smoke=args.smoke)
    elif args.dry_run_smoke:
        with tempfile.TemporaryDirectory() as td:
            execute_v91_dev104_oneshot(workers=args.workers, smoke_dir=Path(td))
            print("DRY_RUN_SMOKE_PASS", flush=True)
    elif args.freeze_protocol:
        res = freeze_v91_dev104_protocol()
        print(json.dumps(res, indent=2))
    elif args.execute_dev104_once:
        execute_v91_dev104_oneshot(workers=args.workers)
    else:
        ap.error("Specify --train-all, --dry-run-smoke, --freeze-protocol, or --execute-dev104-once")


if __name__ == "__main__":
    main()
