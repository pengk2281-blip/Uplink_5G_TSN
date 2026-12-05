"""Clean-Room End-to-End Source Compilation & Live Episode Reproduction Verifier for `v7.4`."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, make_v4_cell_config, sha256_file, write_json
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import C6_LOO_NOCBF_CFG
from r20_6g_tsn.std_rl.v7_3_surgical_core import OARCv73Native225Policy, V73_CONF_CLEAN64_EPISODES, compile_v73_native_binaries
from r20_6g_tsn.std_rl.v7_4_core_and_baselines import (
    V74_OUT_DIR,
    compile_v74_cpp_stack,
    run_standalone_cpp17_stack_v74,
    verify_all_291_prior_locks_untouched,
)
from r20_6g_tsn.std_rl.v7_4_trainers_and_study import V74_LOCK_PATH, V74_RL_PARETO_BUNDLE, V74_SUMMARY_PATH


def run_cleanroom_v74() -> dict:
    locks = verify_all_291_prior_locks_untouched()
    s74 = json.loads(V74_SUMMARY_PATH.read_text(encoding="utf-8"))
    rl_b = json.loads(V74_RL_PARETO_BUNDLE.read_text(encoding="utf-8"))
    th11 = rl_b["checkpoints_best_val"]["harq_vq"]["11"]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        compile_v73_native_binaries(force=True)
        exe_clean = td_p / ("indep_nr_tsn_stack_sim_v74_clean.exe" if sys.platform.startswith("win") else "indep_nr_tsn_stack_sim_v74_clean")
        b_info = compile_v74_cpp_stack(out_exe=exe_clean, force=True)

        # 1. Fresh live Python simulation of `HARQSlack_225p_VQ_Raw` (`0.00%` override) on `CONF_CLEAN64`
        sc = SeedSplitConfig()
        cfg = make_v4_cell_config()
        py_mets = []
        for ep in V73_CONF_CLEAN64_EPISODES[:16]:
            r = run_episode("dev", ep, cfg, OARCv73Native225Policy(th11, "clean_vq_raw", C6_LOO_NOCBF_CFG, r_stress=-1), sc, False)
            py_mets.append(1.0 if r.all_protected_slas_met else 0.0)

        # 2. Fresh live C++17 `v7.4` simulation across all 10 seeds on `CONF_CLEAN64` `cpp_16ue_nom_raw`
        specs = [
            {"arm": "HARQSlack_225p_VQ_Raw", "seed": int(sd), "kind": "oarc_v5_mlp", "use_vq": True, "r_min": -1, "r_stress": -1, "theta": rl_b["checkpoints_best_val"]["harq_vq"][str(sd)], "hyper": []}
            for sd in rl_b["seeds"]
        ]
        cpp_doc = run_standalone_cpp17_stack_v74(specs, td_p / "clean_cpp.json", ep_start=1400, ep_count=64, regime="cpp_16ue_nom_raw", exe_path=exe_clean)
        fresh_cpp_asy = sum(r["agg"]["async"] for r in cpp_doc["results"]) / float(len(cpp_doc["results"]))
        locked_cpp_asy = s74["panel_d_cpp17_v74_summary"]["cpp_16ue_nom_raw"]["HARQSlack_225p_VQ_Raw"]["async_timely"]
        dev = abs(fresh_cpp_asy - locked_cpp_asy)
        if dev > 1e-6:
            raise AssertionError(f"Cleanroom C++17 deviation {dev} ({fresh_cpp_asy} vs {locked_cpp_asy})")

    receipt_path = V74_OUT_DIR / "CLEANROOM_V74_E2E_SIM_REPRO_RECEIPT.json"
    receipt = {
        "receipt": "CLEANROOM_V74_E2E_SIM_REPRO_RECEIPT",
        "utc_verified": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prior_locks_verified": locks["total"],
        "cpp17_cleanroom_build": b_info,
        "python_live_16ep_raw_sla_s11": sum(py_mets) / len(py_mets),
        "cpp17_live_10seed_64ep_async_timely": round(fresh_cpp_asy, 6),
        "locked_summary_async_timely": locked_cpp_asy,
        "max_abs_deviation": round(dev, 9),
    }
    write_json(receipt_path, receipt)

    # Register receipt in `V74_SHA256_LOCK.json` if not yet present (`10` total `v7.4` locks -> `301/301` total!)
    lock_doc = json.loads(V74_LOCK_PATH.read_text(encoding="utf-8"))
    rel_k = receipt_path.as_posix()
    if rel_k not in lock_doc["files"]:
        lock_doc["files"][rel_k] = sha256_file(receipt_path)
        write_json(V74_LOCK_PATH, lock_doc)

    print(f"CLEANROOM V7.4 REPRO: PASS | max_abs_deviation={dev:.9f} | total_v74_locks={len(lock_doc['files'])}")
    return receipt


if __name__ == "__main__":
    run_cleanroom_v74()
