r"""v9.1 DEV64 One-At-a-Time (OAT) 16-Constant Sensitivity & Python-vs-C++17 Stack-Mechanics Root-Cause Diagnostic.

Strictly additive & non-blind (`DEV64 = dev[1016..1079]`, `allow_cert=False`, ZERO Retrain):
  - ZERO modifications to any of the `379/379` SHA-256 locked files (`v4..v9.1-ext-lyap-cppo`);
  - ZERO access to any `cert` slice (`allow_cert=False` enforced throughout).

Closes two specific peer-review / red-team diagnostic questions on `DEV64 [1016..1079]` (`N = 64`, `10` seeds):
  1. **Individual One-At-a-Time (OAT) `±20%` Sensitivity Across All 16 Fixed Deployment Constants (`32` OAT Arms)**:
     - Perturbs every one of the 8 thresholds/caps/spans (`cusum_h`, `cusum_max`, `avg_la_thresh_db`,
       `vt_la_thresh_db`, `debt_risk_deadband`, `budget_r_safe`, `budget_frac_start`, `budget_frac_span`) and
       8 gains/exponents (`contract_weight_exp`, `pert_coef`, `eta_pred`, `cusum_slope`, `avg_la_gain`,
       `vt_la_gain`, `debt_risk_coef`, `budget_lin_gain`) individually by `-20%` and `+20%` without retraining,
       checking for any single-constant fragility masked by groupwise shifts and reporting all `32/32` head-to-head
       margins against `LinearIdxV91_46p`, `NoVQ_lam6_Raw`, `Lyap_CPPO_PID`, and `PredVQ_v8_Adapt`.
  2. **Telescopic Factorial Root-Cause Isolation of the Python-vs-C++17 `EESM-BLER20` Stack-Mechanics Gap**:
     - On identical synchronized `DEV64` `eesm_bler20` realizations (`subband_sinr_db`, `cqi_obs_db`, `arrivals`,
       `crc_draws`), compiles an isolated temporary diagnostic C++17 binary swapping ONLY `NR_MCS_TAB1.thresh_db`
       (`[-6.2..+12.6 dB]`, 16-QAM starting at `+6.2 dB`) to Python `IndepEESM._SINR_THRESH_DB`
       (`[-6.7..+16.7 dB]`, 16-QAM starting at `+8.7 dB`), cleanly decomposing the total stack-mechanics gap
       into: (a) **SINR-to-MCS threshold table aggressiveness (`16-QAM` EESM $\beta=4.35$ exposure)** vs.
       (b) **8-HARQ process / MAC-ledger execution mechanics**, and explaining why `Predecessor` (`v8`, lacking
       the cell-LA observer `s_la`) suffers a larger C++17 penalty than `PredVQ-RL` (`v9.1`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, sha256_file
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10 as SEEDS_10, IN_DIST_REGIMES
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import NR_TS38214_URLLC_SINR_THRESH_DB
from r20_6g_tsn.std_rl.v7_3_surgical_core import IS_WINDOWS, MINGW_BIN_DIR, MINGW_REL_LINK_PREFIXES
from r20_6g_tsn.std_rl.v8_baselines_and_c99 import export_python_sync_episodes_for_cpp_v8
from r20_6g_tsn.std_rl.v9_1_cert19_study import _load_all_cert19_bundles, _make_cpp_cert19_specs
from r20_6g_tsn.std_rl.v9_1_dev104_study import V91_FROZEN_ARCH, V91_STAGE2_BUNDLE
from r20_6g_tsn.std_rl.v9_1_ext_lyap_cppo import (
    CPP_V91_EXT_EXE,
    CPP_V91_EXT_SRC,
    compile_v91_ext_cpp_stack,
    make_cpp_lyap_cppo_spec,
    run_standalone_cpp17_stack_v91_ext,
)
from r20_6g_tsn.std_rl.v9_1_ext_lyap_cppo_study import (
    EXT_LOCK_PATH,
    verify_all_370_prior_locks_untouched,
)

EXT_SEEDS_PATH = Path("r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/v9_1_ext_lyap_cppo_10seeds.json")
EXT_DEV_SUMMARY_PATH = Path("r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/summary_v9_1_ext_lyap_cppo_dev64.json")
from r20_6g_tsn.std_rl.v9_1_predvq_core import V91ArchConfig
from r20_6g_tsn.std_rl.v9_1_redteam_fortification import (
    DEV64_EPS,
    FORT_SUMMARY_PATH,
    SHIFT_4,
    _agg_arm,
)
from r20_6g_tsn.std_rl.v9_baselines_and_c99 import compile_v9_c99_kernel

DIAG_DIR = ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_dev64_oat_cpp_diag_20261209"
DIAG_SUMMARY_PATH = DIAG_DIR / "summary_v9_1_dev64_oat_cpp_diag.json"
DIAG_LOCK_PATH = DIAG_DIR / "V9_1_DEV64_DIAG_SHA256_LOCK.json"

ALL_16_DEPLOYMENT_CONSTANTS: Tuple[Tuple[str, str], ...] = (
    ("cusum_h", "threshold"),
    ("cusum_max", "threshold"),
    ("avg_la_thresh_db", "threshold"),
    ("vt_la_thresh_db", "threshold"),
    ("debt_risk_deadband", "threshold"),
    ("budget_r_safe", "threshold"),
    ("budget_frac_start", "threshold"),
    ("budget_frac_span", "threshold"),
    ("contract_weight_exp", "gain"),
    ("pert_coef", "gain"),
    ("eta_pred", "gain"),
    ("cusum_slope", "gain"),
    ("avg_la_gain", "gain"),
    ("vt_la_gain", "gain"),
    ("debt_risk_coef", "gain"),
    ("budget_lin_gain", "gain"),
)


def verify_all_379_prior_locks_untouched() -> Dict[str, int]:
    from tools.audit_v9_1_cert19 import restore_v9_gzipped_details_if_missing

    restore_v9_gzipped_details_if_missing()
    prior370 = verify_all_370_prior_locks_untouched()
    assert prior370["total_all_prior"] == 370
    ext_doc = json.loads((ROOT / EXT_LOCK_PATH).read_text(encoding="utf-8"))
    ext_files = ext_doc["files"]
    for rel_p, exp_h in ext_files.items():
        cur_h = sha256_file(ROOT / rel_p)
        if cur_h != exp_h:
            raise AssertionError(f"SHA-256 mismatch on locked ext file {rel_p}: expected {exp_h}, got {cur_h}")
    out = dict(prior370)
    out["v9_1_ext_lyap_cppo"] = len(ext_files)
    out["total_all_prior"] = 370 + len(ext_files)
    assert out["total_all_prior"] == 379
    return out


def build_oat_32_archs() -> Dict[str, Tuple[str, str, float, float, V91ArchConfig]]:
    """Build 32 One-At-a-Time `±20%` `V91ArchConfig` objects across all 16 deployment constants."""
    base = V91_FROZEN_ARCH
    out: Dict[str, Tuple[str, str, float, float, V91ArchConfig]] = {}
    for cname, cgroup in ALL_16_DEPLOYMENT_CONSTANTS:
        base_val = float(getattr(base, cname))
        for tag, mult in (("m20", 0.80), ("p20", 1.20)):
            new_val = round(base_val * mult, 4)
            if cname == "budget_frac_start" and mult > 1.0:
                new_val = min(0.85, new_val)
            arm_key = f"OAT_{cname}_{tag}"
            out[arm_key] = (cname, cgroup, base_val, new_val, replace(base, **{cname: new_val}))
    assert len(out) == 32
    return out


def _eval_eps_worker(args: tuple) -> tuple:
    from r20_6g_tsn.hetero_vq.config import make_v4_cell_config
    from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import _run_c8_regime_eps
    from r20_6g_tsn.std_rl.v7_1_core_and_eesm import make_indep_eesm_cfg_and_channel
    from r20_6g_tsn.std_rl.v8_cert18_core_and_study import _run_episode_indep_eesm_v8
    from r20_6g_tsn.std_rl.v9_1_baselines_and_c99 import PredVQv91NativeC99Policy
    from r20_6g_tsn.std_rl.v9_1_ext_lyap_cppo import LyapCPPOPIDCausalPolicy

    arm_nm, seed, pol_kind, theta, arch, split_nm, eps = args
    assert split_nm in ("dev", "train") and max(eps) < 2000, "Strictly non-blind dev/train only!"
    sc = SeedSplitConfig()
    if pol_kind == "lyap":
        pol = LyapCPPOPIDCausalPolicy(theta, name=f"{arm_nm}_s{seed}")
    else:
        pol = PredVQv91NativeC99Policy(
            theta,
            name=f"{arm_nm}_s{seed}",
            mode="pred_vq",
            fixed_risk_s=None,
            arch=arch,
            enable_la_vq_term=True,
        )

    base_cfg = make_v4_cell_config()
    nom_m, nom_a, nom_w = [], [], []
    for rg in IN_DIST_REGIMES:
        _, rows = _run_c8_regime_eps(rg, pol, split_nm, eps, False, base_cfg, sc)
        for rw in rows:
            nom_m.append(float(rw["met"]))
            nom_a.append(float(rw["async"]))
            nom_w.append(float(rw["wue"]))

    sh_m: Dict[str, List[float]] = {}
    for rg in SHIFT_4:
        _, rows = _run_c8_regime_eps(rg, pol, split_nm, eps, False, base_cfg, sc)
        sh_m[rg] = [float(rw["met"]) for rw in rows]

    enom_a, eb20_m, eb20_a = [], [], []
    for ep in eps:
        ce, che = make_indep_eesm_cfg_and_channel("eesm_nom", split_nm, ep)
        r = _run_episode_indep_eesm_v8(split_nm, ep, ce, pol, sc, che, False)
        enom_a.append(float(r.class_timely_rate["async_event"]))

        ce2, che2 = make_indep_eesm_cfg_and_channel("eesm_bler20", split_nm, ep)
        r2 = _run_episode_indep_eesm_v8(split_nm, ep, ce2, pol, sc, che2, False)
        eb20_m.append(1.0 if r2.all_protected_slas_met else 0.0)
        eb20_a.append(float(r2.class_timely_rate["async_event"]))

    return arm_nm, seed, {
        "nom_m": nom_m,
        "nom_a": nom_a,
        "nom_w": nom_w,
        "b20": sh_m["imp_high_bler_20pct"],
        "oll": sh_m["phy_olla_inspired_shock"],
        "r10": sh_m["ns_bler_recover_28pct_10s"],
        "tight": sh_m["ood_sla_tighten_pure"],
        "enom_a": enom_a,
        "eb20_m": eb20_m,
        "eb20_a": eb20_a,
    }


def _agg_for_eps(by_seed: Dict[int, dict], n_ep: int) -> dict:
    from r20_6g_tsn.std_rl.v5_1_unified_dev64_study import clustered_mean_ci95

    if n_ep == len(DEV64_EPS):
        return _agg_arm(by_seed)
    seeds = sorted(by_seed.keys())

    def _mat_3x(key: str) -> List[List[float]]:
        return [[(by_seed[s][key][i] + by_seed[s][key][i + n_ep] + by_seed[s][key][i + 2 * n_ep]) / 3.0 for i in range(n_ep)] for s in seeds]

    def _mat_1x(key: str) -> List[List[float]]:
        return [by_seed[s][key] for s in seeds]

    m_s3 = [[(by_seed[s]["b20"][i] + by_seed[s]["oll"][i] + by_seed[s]["r10"][i]) / 3.0 for i in range(n_ep)] for s in seeds]
    return {
        "nom_sla": clustered_mean_ci95(_mat_3x("nom_m"), seed=901),
        "nom_async": clustered_mean_ci95(_mat_3x("nom_a"), seed=902),
        "nom_wue": clustered_mean_ci95(_mat_3x("nom_w"), seed=903),
        "stress3_sla": clustered_mean_ci95(m_s3, seed=904),
        "tighten_sla": clustered_mean_ci95(_mat_1x("tight"), seed=908),
        "eesm_nom_async": clustered_mean_ci95(_mat_1x("enom_a"), seed=909),
        "eesm_bler20_sla": clustered_mean_ci95(_mat_1x("eb20_m"), seed=910),
        "eesm_bler20_async": clustered_mean_ci95(_mat_1x("eb20_a"), seed=911),
    }


def _build_cpp_py_mcs_thresh_source(orig_cpp: str) -> str:
    """Swap ONLY `NR_MCS_TAB1` `thresh_db` values to `IndepEESM._SINR_THRESH_DB` (`NR_TS38214_URLLC_SINR_THRESH_DB`)."""
    py_th = list(NR_TS38214_URLLC_SINR_THRESH_DB)
    while len(py_th) < 21:
        py_th.append(round(py_th[-1] + 1.4, 2))
    m = re.search(r"static constexpr std::array<McsEntry, 21> NR_MCS_TAB1 = \{\{(.*?)\}\};", orig_cpp, flags=re.DOTALL)
    if not m:
        raise RuntimeError("Could not locate NR_MCS_TAB1 in indep_nr_tsn_stack_sim_v9_1_ext.cpp!")
    entries = re.findall(r"\{\s*(\d+)\s*,\s*([0-9.]+)\s*,\s*([-0-9.]+)\s*\}", m.group(1))
    assert len(entries) == 21, f"Expected 21 NR_MCS_TAB1 entries, got {len(entries)}"
    new_rows = []
    for idx, (qm_s, r_s, _old_th) in enumerate(entries):
        new_rows.append(f"{{{qm_s}, {r_s}, {py_th[idx]:.2f}}}")
    rep_block = (
        "static constexpr std::array<McsEntry, 21> NR_MCS_TAB1 = {{\n    "
        + ", ".join(new_rows)
        + "\n}};"
    )
    patched = orig_cpp[: m.start()] + rep_block + orig_cpp[m.end() :]
    assert patched != orig_cpp
    return patched


def _compile_diag_cpp_variant(src_cpp: Path, out_exe: Path) -> None:
    out_exe.parent.mkdir(parents=True, exist_ok=True)
    src_rel = src_cpp.resolve().relative_to(ROOT.resolve()).as_posix()
    out_rel = out_exe.resolve().relative_to(ROOT.resolve()).as_posix()
    if IS_WINDOWS and (MINGW_BIN_DIR / "g++.exe").exists():
        gpp_bin = str(MINGW_BIN_DIR / "g++.exe")
        b_flags: List[str] = []
        for pref in MINGW_REL_LINK_PREFIXES:
            b_flags.extend(["-B", pref])
        cmd = [gpp_bin, "-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off", "-static", *b_flags, "-o", out_rel, src_rel]
    else:
        gpp_bin = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or "g++"
        cmd = [gpp_bin, "-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off", "-o", out_rel, src_rel, "-lm"]
    pr = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    if pr.returncode != 0:
        raise RuntimeError(f"Diagnostic C++17 build failed:\nSTDOUT: {pr.stdout}\nSTDERR: {pr.stderr}")


def _run_cpp_sync_eesm_bler20_factorial(
    split_nm: str,
    eps: Sequence[int],
    seeds: Sequence[int],
) -> dict:
    """Run synchronized `eesm_bler20` factorial isolation (`Full C++17` vs `C++17 w/ Python MCS Thresh`) in scratch dir."""
    assert split_nm in ("dev", "train") and max(eps) < 2000, "Strictly non-blind dev/train only!"
    compile_v91_ext_cpp_stack()
    orig_cpp = CPP_V91_EXT_SRC.read_text(encoding="utf-8")
    py_mcs_cpp = _build_cpp_py_mcs_thresh_source(orig_cpp)

    bundles = _load_all_cert19_bundles()
    cpp_specs_all = _make_cpp_cert19_specs(bundles, list(seeds))
    lyap_doc = json.loads((ROOT / EXT_SEEDS_PATH).read_text(encoding="utf-8"))
    lyap_best = lyap_doc["checkpoints_best_val_by_timing"]["cfg1_colocated_k2"]
    diag_specs = [
        sp for sp in cpp_specs_all if sp["arm"] in ("PredVQ_v9_1_Adapt", "PredVQ_v8_Adapt", "LinearIdxV91_46p", "NoVQ_v9_1_lam6.0")
    ]
    for sd in seeds:
        diag_specs.append(make_cpp_lyap_cppo_spec(lyap_best[str(sd)], int(sd), arm="Lyap_CPPO_PID"))

    exe_sfx = ".exe" if platform.system() == "Windows" else ""
    scratch_base = ROOT / ".research_scratch"
    scratch_base.mkdir(parents=True, exist_ok=True)
    td_p = Path(tempfile.mkdtemp(prefix="cpp_diag_", dir=str(scratch_base)))
    try:
        src_pymcs = td_p / "sim_pymcs.cpp"
        exe_pymcs = td_p / f"sim_pymcs{exe_sfx}"
        src_pymcs.write_text(py_mcs_cpp, encoding="utf-8")
        _compile_diag_cpp_variant(src_pymcs, exe_pymcs)

        sync_json = export_python_sync_episodes_for_cpp_v8(
            split_nm, eps, "eesm_bler20", td_p / "sync_eesm_bler20_dev.json", num_ues=16, allow_cert=False
        )
        out_full = td_p / "out_full.json"
        out_pymcs = td_p / "out_pymcs.json"
        doc_full = run_standalone_cpp17_stack_v91_ext(
            diag_specs, out_full, ep_start=eps[0], ep_count=len(eps), regime="cpp_16ue_eesm_bler20",
            sync_episodes_path=sync_json, exe_path=CPP_V91_EXT_EXE,
        )
        doc_pymcs = run_standalone_cpp17_stack_v91_ext(
            diag_specs, out_pymcs, ep_start=eps[0], ep_count=len(eps), regime="cpp_16ue_eesm_bler20",
            sync_episodes_path=sync_json, exe_path=exe_pymcs,
        )
    finally:
        shutil.rmtree(td_p, ignore_errors=True)

    def _agg_cpp_doc(doc: dict) -> Dict[str, dict]:
        by_arm: Dict[str, List[dict]] = {}
        for row in doc["results"]:
            by_arm.setdefault(row["arm"], []).append(row["agg"])
        out_a: Dict[str, dict] = {}
        for arm_k, rows in by_arm.items():
            n = float(len(rows))
            out_a[arm_k] = {
                "n_seeds": int(len(rows)),
                "sla_pct": round(sum(r["met"] for r in rows) / n * 100.0, 2),
                "async_pct": round(sum(r["async"] for r in rows) / n * 100.0, 2),
                "pre_la_init_bler_pct": round(sum(r["pre_la_init_bler"] for r in rows) / n * 100.0, 2),
                "emp_init_bler_pct": round(sum(r["emp_init_bler"] for r in rows) / n * 100.0, 2),
            }
        return out_a

    return {
        "cpp17_sync_full_nr_mcs_tab1": _agg_cpp_doc(doc_full),
        "cpp17_sync_with_python_mcs_thresholds": _agg_cpp_doc(doc_pymcs),
    }


def run_dev64_oat_and_cpp_diag(workers: int = 56, smoke: bool = False, reuse_oat_arms: bool = False) -> dict:
    t0 = time.perf_counter()
    prior379 = verify_all_379_prior_locks_untouched()
    assert prior379["total_all_prior"] == 379
    compile_v9_c99_kernel()

    split_nm = "train" if smoke else "dev"
    eps: Tuple[int, ...] = (0, 1) if smoke else DEV64_EPS
    seeds: Tuple[int, ...] = tuple(SEEDS_10[:2]) if smoke else tuple(SEEDS_10)

    s2_doc = json.loads((ROOT / V91_STAGE2_BUNDLE).read_text(encoding="utf-8"))
    b91 = s2_doc["checkpoints_best_val"]["predvq_v9_1"]
    lyap_doc = json.loads((ROOT / EXT_SEEDS_PATH).read_text(encoding="utf-8"))
    lyap_best = lyap_doc["checkpoints_best_val_by_timing"]["cfg1_colocated_k2"]
    lyap_fin = lyap_doc["checkpoints_final_iter_by_timing"]["cfg1_colocated_k2"]

    oat_archs = build_oat_32_archs()
    oat_specs = list(oat_archs.items())
    if smoke:
        oat_specs = oat_specs[:4]

    prev_wall = 0.0
    reused_oat_agg = None
    reused_lyap = None
    if reuse_oat_arms and not smoke and DIAG_SUMMARY_PATH.exists():
        prev_doc = json.loads(DIAG_SUMMARY_PATH.read_text(encoding="utf-8"))
        if len(prev_doc.get("oat_arms", {})) == 32 and "lyap_cppo_pid_dev64_full" in prev_doc:
            reused_oat_agg = prev_doc["oat_arms"]
            reused_lyap = prev_doc["lyap_cppo_pid_dev64_full"]
            prev_wall = float(prev_doc.get("wall_seconds", 0.0))

    raw_by_arm: Dict[str, Dict[int, dict]] = {}
    if reused_oat_agg is None:
        jobs = []
        for sd in (seeds if smoke else (seeds[0],)):
            jobs.append(("Base_v91_Sanity", sd, "v91", b91[str(sd)], V91_FROZEN_ARCH, split_nm, eps))
        for sd in seeds:
            jobs.append(("Lyap_CPPO_PID_BestVal", sd, "lyap", lyap_best[str(sd)], V91_FROZEN_ARCH, split_nm, eps))
            jobs.append(("Lyap_CPPO_PID_FinalIter", sd, "lyap", lyap_fin[str(sd)], V91_FROZEN_ARCH, split_nm, eps))
        for arm_k, (_cn, _cg, _bv, _nv, arch_obj) in oat_specs:
            for sd in seeds:
                jobs.append((arm_k, sd, "v91", b91[str(sd)], arch_obj, split_nm, eps))

        with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_eval_eps_worker, jb) for jb in jobs]
            for f in as_completed(futs):
                arm_nm, sd, res = f.result()
                raw_by_arm.setdefault(arm_nm, {})[sd] = res

    cpp_fact = _run_cpp_sync_eesm_bler20_factorial(split_nm, eps, seeds)

    if smoke:
        print("SMOKE PASS | cpp_fact=", json.dumps(cpp_fact))
        return {"smoke": True, "cpp_fact": cpp_fact}

    fort_doc = json.loads((ROOT / FORT_SUMMARY_PATH).read_text(encoding="utf-8"))
    fort_arms = fort_doc["arms"]
    base = fort_arms["Base_v91"]

    ext_dev_doc = json.loads((ROOT / EXT_DEV_SUMMARY_PATH).read_text(encoding="utf-8"))
    if reused_oat_agg is not None and reused_lyap is not None:
        agg_oat = reused_oat_agg
        agg_lyap_best = reused_lyap["BestVal"]
        agg_lyap_fin = reused_lyap["FinalIter"]
    else:
        agg_oat = {arm_k: _agg_for_eps(raw_by_arm[arm_k], len(eps)) for arm_k, _meta in oat_specs}
        agg_lyap_best = _agg_for_eps(raw_by_arm["Lyap_CPPO_PID_BestVal"], len(eps))
        agg_lyap_fin = _agg_for_eps(raw_by_arm["Lyap_CPPO_PID_FinalIter"], len(eps))
    assert abs(agg_lyap_best["stress3_sla"]["mean"] - ext_dev_doc["dev64_panel_a_lyap_cppo_pid"]["stress3_sla"]["mean"]) < 1e-6

    metric_keys = ("nom_sla", "nom_async", "stress3_sla", "tighten_sla", "eesm_nom_async", "eesm_bler20_sla")
    oat_max_deltas = {
        f"max_abs_{mk}_delta_pp": round(
            max(abs(agg_oat[ak][mk]["mean"] - base[mk]["mean"]) * 100.0 for ak in agg_oat), 2
        )
        for mk in metric_keys
    }

    per_constant_summary: Dict[str, dict] = {}
    for cname, cgroup in ALL_16_DEPLOYMENT_CONSTANTS:
        km = f"OAT_{cname}_m20"
        kp = f"OAT_{cname}_p20"
        _, _, bval, mval, _ = oat_archs[km]
        _, _, _, pval, _ = oat_archs[kp]
        per_constant_summary[cname] = {
            "group": cgroup,
            "base_val": bval,
            "minus20_val": mval,
            "plus20_val": pval,
            "deltas_minus20_pp": {
                mk: round((agg_oat[km][mk]["mean"] - base[mk]["mean"]) * 100.0, 2) for mk in metric_keys
            },
            "deltas_plus20_pp": {
                mk: round((agg_oat[kp][mk]["mean"] - base[mk]["mean"]) * 100.0, 2) for mk in metric_keys
            },
            "max_abs_delta_across_all_metrics_pp": round(
                max(
                    max(abs(agg_oat[km][mk]["mean"] - base[mk]["mean"]), abs(agg_oat[kp][mk]["mean"] - base[mk]["mean"])) * 100.0
                    for mk in metric_keys
                ),
                2,
            ),
        }

    ranked_constants = sorted(
        per_constant_summary.items(),
        key=lambda kv: kv[1]["max_abs_delta_across_all_metrics_pp"],
        reverse=True,
    )

    comparators = {
        "LinearIdxV91_46p": fort_arms["LinearIdxV91_46p"],
        "NoVQ_lam6_Raw": fort_arms["NoVQ_lam6_Raw"],
        "PredVQ_v8_Adapt": fort_arms["PredVQ_v8_Adapt"],
        "Lyap_CPPO_PID_BestVal": agg_lyap_best,
        "Lyap_CPPO_PID_FinalIter": agg_lyap_fin,
    }
    oat_comparator_margins: Dict[str, dict] = {}
    for comp_nm, c_arm in comparators.items():
        oat_comparator_margins[f"vs_{comp_nm}"] = {
            "base_v91_minus_comp_pp": {
                mk: round((base[mk]["mean"] - c_arm[mk]["mean"]) * 100.0, 2) for mk in metric_keys
            },
            "worst_oat32_v91_minus_comp_pp": {
                mk: round(min((agg_oat[ak][mk]["mean"] - c_arm[mk]["mean"]) * 100.0 for ak in agg_oat), 2)
                for mk in metric_keys
            },
            "n_oat32_positive_margins": {
                mk: sum(1 for ak in agg_oat if (agg_oat[ak][mk]["mean"] - c_arm[mk]["mean"]) > 0.0)
                for mk in metric_keys
            },
        }

    # Telescopic Python -> C++17(PyMCS) -> C++17(Full) decomposition on DEV64 synchronized `eesm_bler20`
    py_arms_map = {
        "PredVQ_v9_1_Adapt": round(base["eesm_bler20_sla"]["mean"] * 100.0, 2),
        "PredVQ_v8_Adapt": round(fort_arms["PredVQ_v8_Adapt"]["eesm_bler20_sla"]["mean"] * 100.0, 2),
        "LinearIdxV91_46p": round(fort_arms["LinearIdxV91_46p"]["eesm_bler20_sla"]["mean"] * 100.0, 2),
        "NoVQ_v9_1_lam6.0": round(fort_arms["NoVQ_lam6_Raw"]["eesm_bler20_sla"]["mean"] * 100.0, 2),
        "Lyap_CPPO_PID": round(agg_lyap_best["eesm_bler20_sla"]["mean"] * 100.0, 2),
    }
    telescopic_decomp: Dict[str, dict] = {}
    for arm_k, py_pct in py_arms_map.items():
        pymcs_obj = cpp_fact["cpp17_sync_with_python_mcs_thresholds"][arm_k]
        full_obj = cpp_fact["cpp17_sync_full_nr_mcs_tab1"][arm_k]
        pymcs_pct = pymcs_obj["sla_pct"]
        full_pct = full_obj["sla_pct"]
        telescopic_decomp[arm_k] = {
            "python_eesm_sla_pct": py_pct,
            "cpp17_sync_py_mcs_thresh_sla_pct": pymcs_pct,
            "cpp17_sync_full_nr_mcs_tab1_sla_pct": full_pct,
            "mac_8harq_ledger_delta_pp": round(pymcs_pct - py_pct, 2),
            "mcs_thresh_16qam_eesm_delta_pp": round(full_pct - pymcs_pct, 2),
            "total_sync_stack_mechanics_delta_pp": round(full_pct - py_pct, 2),
            "py_mcs_pre_to_emp_bler_pct": [pymcs_obj["pre_la_init_bler_pct"], pymcs_obj["emp_init_bler_pct"]],
            "full_nr_mcs_pre_to_emp_bler_pct": [full_obj["pre_la_init_bler_pct"], full_obj["emp_init_bler_pct"]],
        }

    v91_d = telescopic_decomp["PredVQ_v9_1_Adapt"]
    v8_d = telescopic_decomp["PredVQ_v8_Adapt"]
    reversal_analysis = {
        "python_v91_minus_v8_pp": round(v91_d["python_eesm_sla_pct"] - v8_d["python_eesm_sla_pct"], 2),
        "cpp17_py_mcs_v91_minus_v8_pp": round(
            v91_d["cpp17_sync_py_mcs_thresh_sla_pct"] - v8_d["cpp17_sync_py_mcs_thresh_sla_pct"], 2
        ),
        "cpp17_full_sync_v91_minus_v8_pp": round(
            v91_d["cpp17_sync_full_nr_mcs_tab1_sla_pct"] - v8_d["cpp17_sync_full_nr_mcs_tab1_sla_pct"], 2
        ),
        "differential_mac_8harq_shift_pp": round(
            v91_d["mac_8harq_ledger_delta_pp"] - v8_d["mac_8harq_ledger_delta_pp"], 2
        ),
        "differential_mcs_thresh_shift_pp": round(
            v91_d["mcs_thresh_16qam_eesm_delta_pp"] - v8_d["mcs_thresh_16qam_eesm_delta_pp"], 2
        ),
    }

    summary = {
        "version": "v9_1_dev64_oat_cpp_diag_20261209",
        "slice": "dev[1016..1079]",
        "n_episodes": len(DEV64_EPS),
        "n_seeds": len(SEEDS_10),
        "allow_cert": False,
        "prior_locks_verified": 379,
        "n_constants_oat_tested": 16,
        "n_oat_arms": 32,
        "wall_seconds": round(prev_wall + (time.perf_counter() - t0), 2),
        "oat_32arms_max_abs_deltas_pp": oat_max_deltas,
        "groupwise_4arms_max_abs_deltas_pp_ref": fort_doc["sensitivity_20pct_max_deltas"],
        "ranked_constants_by_max_abs_delta_pp": [
            {"constant": k, **v} for k, v in ranked_constants
        ],
        "oat_same_slice_comparator_margins_pp": oat_comparator_margins,
        "cpp17_eesm_bler20_telescopic_root_cause_dev64": {
            "telescopic_by_arm": telescopic_decomp,
            "v91_vs_v8_reversal_decomposition": reversal_analysis,
            "cpp_raw": cpp_fact,
        },
        "lyap_cppo_pid_dev64_full": {
            "BestVal": agg_lyap_best,
            "FinalIter": agg_lyap_fin,
        },
        "oat_arms": agg_oat,
    }

    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Re-verify all 379 prior locks untouched after run, then write 2-file SHA-256 lock manifest (`total = 381`)
    assert verify_all_379_prior_locks_untouched()["total_all_prior"] == 379
    lock_files = {
        "r20_6g_tsn/std_rl/v9_1_dev64_oat_and_cpp_mech_diag.py": sha256_file(Path(__file__).resolve()),
        "r20_6g_tsn/artifacts/v9_1_dev64_oat_cpp_diag_20261209/summary_v9_1_dev64_oat_cpp_diag.json": sha256_file(DIAG_SUMMARY_PATH),
    }
    DIAG_LOCK_PATH.write_text(
        json.dumps(
            {
                "version": "v9_1_dev64_oat_cpp_diag_20261209",
                "prior_locks_verified": 379,
                "diag_locks": len(lock_files),
                "total_locks": 379 + len(lock_files),
                "files": lock_files,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"V9.1 DEV64 OAT & C++17 ROOT-CAUSE DIAG COMPLETE | oat_max={json.dumps(oat_max_deltas)} | "
        f"top3={[x['constant'] + ':' + str(x['max_abs_delta_across_all_metrics_pp']) for x in summary['ranked_constants_by_max_abs_delta_pp'][:3]]} | "
        f"decomp_v91={json.dumps(v91_d)} | decomp_v8={json.dumps(v8_d)} | reversal={json.dumps(reversal_analysis)}"
    )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=56)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--reuse-oat-arms", action="store_true")
    ns = ap.parse_args()
    run_dev64_oat_and_cpp_diag(workers=ns.workers, smoke=ns.smoke, reuse_oat_arms=ns.reuse_oat_arms)
