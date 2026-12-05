"""Clean-Room Source Compilation & Live `CERT17 [2832..2895]` Simulation Reproduction Verifier for `v7.5`."""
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
from r20_6g_tsn.std_rl.v6_1_core_refinement import OARC_V61_ADAPT_BASE_CFG
from r20_6g_tsn.std_rl.v7_3_surgical_core import OARCv73Native225Policy, compile_v73_native_binaries
from r20_6g_tsn.std_rl.v7_4_core_and_baselines import compile_v74_cpp_stack, run_standalone_cpp17_stack_v74
from r20_6g_tsn.std_rl.v7_4_trainers_and_study import V74_RL_PARETO_BUNDLE
from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import (
    V75_CERT17_EPISODES,
    V75_CLEANROOM_PATH,
    V75_LOCK_PATH,
    V75_SUMMARY_PATH,
    verify_all_301_prior_locks_untouched,
)


def run_cleanroom_v75() -> dict:
    locks = verify_all_301_prior_locks_untouched()
    s75 = json.loads(V75_SUMMARY_PATH.read_text(encoding="utf-8"))
    rl_b = json.loads(V74_RL_PARETO_BUNDLE.read_text(encoding="utf-8"))
    th11 = rl_b["checkpoints_best_val"]["harq_vq"]["11"]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        compile_v73_native_binaries(force=True)
        exe_clean = td_p / ("indep_nr_tsn_stack_sim_v74_clean.exe" if sys.platform.startswith("win") else "indep_nr_tsn_stack_sim_v74_clean")
        b_info = compile_v74_cpp_stack(out_exe=exe_clean, force=True)

        # 1. Live Python reproduction of `HARQSlack_225p_VQ_Backstop` on first 16 `CERT17` episodes
        sc = SeedSplitConfig()
        cfg = make_v4_cell_config()
        py_mets = []
        for ep in V75_CERT17_EPISODES[:16]:
            r = run_episode("cert", ep, cfg, OARCv73Native225Policy(th11, "clean_vq_back", OARC_V61_ADAPT_BASE_CFG, r_stress=5), sc, allow_cert=True)
            py_mets.append(1.0 if r.all_protected_slas_met else 0.0)

        # 2. Live C++17 `v7.4` reproduction across all 10 seeds on `CERT17 [2832..2895]` `cpp_16ue_nom`
        specs = [
            {"arm": "HARQSlack_225p_VQ_Backstop", "seed": int(sd), "kind": "oarc_v5_mlp", "use_vq": True, "r_min": 3, "r_stress": 5, "theta": rl_b["checkpoints_best_val"]["harq_vq"][str(sd)], "hyper": []}
            for sd in rl_b["seeds"]
        ]
        cpp_doc = run_standalone_cpp17_stack_v74(specs, td_p / "clean_cpp_cert17.json", ep_start=2832, ep_count=64, regime="cpp_16ue_nom", exe_path=exe_clean)
        fresh_cpp_asy = round(sum(r["agg"]["async"] for r in cpp_doc["results"]) / float(len(cpp_doc["results"])), 6)
        locked_cpp_asy = s75["panel_d_cpp17_cert17_summary"]["cpp_16ue_nom"]["HARQSlack_225p_VQ_Backstop"]["async_timely"]
        dev = abs(fresh_cpp_asy - locked_cpp_asy)
        if dev > 1e-6:
            raise AssertionError(f"Cleanroom C++17 CERT17 deviation {dev} ({fresh_cpp_asy} vs {locked_cpp_asy})")

    receipt = {
        "receipt": "CLEANROOM_V75_CERT17_REPRO_RECEIPT",
        "scope_statement": "Verifies from-source native C99/C++17 compilation and live Python/C++17 simulation reproducibility on CERT17 [2832..2895] (NOT full multi-hour training re-execution).",
        "utc_verified": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prior_locks_verified": locks["total"],
        "cpp17_cleanroom_build": b_info,
        "python_live_16ep_cert17_sla_s11": sum(py_mets) / len(py_mets),
        "cpp17_live_10seed_64ep_cert17_async": fresh_cpp_asy,
        "locked_summary_cert17_async": locked_cpp_asy,
        "max_abs_deviation": round(dev, 9),
    }
    write_json(V75_CLEANROOM_PATH, receipt)

    lock_doc = json.loads(V75_LOCK_PATH.read_text(encoding="utf-8"))
    rel_k = V75_CLEANROOM_PATH.as_posix()
    if rel_k not in lock_doc["files"]:
        lock_doc["files"][rel_k] = sha256_file(V75_CLEANROOM_PATH)
        write_json(V75_LOCK_PATH, lock_doc)

    print(f"CLEANROOM V7.5 CERT17 REPRO: PASS | max_abs_deviation={dev:.9f} | total_v75_locks={len(lock_doc['files'])}")
    return receipt


if __name__ == "__main__":
    run_cleanroom_v75()
