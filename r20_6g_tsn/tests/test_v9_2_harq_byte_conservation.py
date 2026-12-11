"""Unit & Smoke Tests for Byte-Conserving C++17 HARQ Fix (`v9_2_harqfix`) & Two-Pool Independent-Seed Bootstrap.

Verifies:
  1. Built-in `--unit-test-harq-conservation` in `indep_nr_tsn_stack_sim_v9_2_harqfix.cpp` (when C++17 compiler available);
  2. Live C++17 smoke episodes on BOTH `cpp_16ue_bler20_imp` and `cpp_16ue_eesm_bler20` assert `byte_imbalance == 0`
     and `lost_leftover_bytes == 0` with non-zero `partial_retx_cnt > 0`;
  3. Mathematical invariants of `two_pool_independent_bootstrap` (exact observed diff, zero-diff symmetry, wider CI than
     artificially correlated pairing on independent seed pools);
  4. Locked `v9_1_harqfix_and_stats_audit_20261211` summary & `400/400` (or standalone) SHA-256 lock verification.
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.std_rl.v7_3_surgical_core import IS_WINDOWS
from r20_6g_tsn.std_rl.v9_1_baselines_and_c99 import v91_hyper_vector
from r20_6g_tsn.std_rl.v9_1_dev104_study import V91_FROZEN_ARCH
from r20_6g_tsn.std_rl.v9_1_harqfix_and_stats_audit import (
    CPP_V92_HARQFIX_SRC,
    two_pool_independent_bootstrap,
)
from tools.audit_v9_1_harqfix_stats import run_audit_v91_harqfix_stats
from tools.verify_cleanroom_v9_1_cert19 import compile_cpp17_to_path, find_cpp17_compiler


def test_two_pool_independent_bootstrap_invariants() -> None:
    rng = random.Random(42)
    # 1. Identical pool with wide seed spread -> exact 0 observed diff, wide symmetric CI (proves no false row pairing!)
    mat_wide = [[0.80 + 0.05 * s + 0.01 * rng.random() for _ in range(24)] for s in range(6)]
    r_same = two_pool_independent_bootstrap(mat_wide, mat_wide, n_boot=2000, seed=123)
    assert abs(r_same["mean_diff_pp"]) < 1e-9
    assert r_same["ci95_pp"][0] < -5.0 and r_same["ci95_pp"][1] > 5.0
    assert r_same["p_two_sided"] > 0.50

    # 2. Well-separated pools -> exact +5.00 pp observed diff and strictly positive 95% CI
    mat_a = [[0.80 + 0.005 * s + 0.005 * rng.random() for _ in range(24)] for s in range(10)]
    mat_b = [[x - 0.05 for x in row] for row in mat_a]
    r_shift = two_pool_independent_bootstrap(mat_a, mat_b, n_boot=2000, seed=123)
    assert abs(r_shift["mean_diff_pp"] - 5.0) < 1e-3
    assert r_shift["ci95_pp"][0] > 0.0
    assert r_shift["p_two_sided"] < 0.05


def test_v92_harqfix_cpp_unit_and_live_byte_conservation() -> bool:
    assert CPP_V92_HARQFIX_SRC.exists(), f"Missing {CPP_V92_HARQFIX_SRC}"
    cxx_bin = find_cpp17_compiler(allow_compiler=True)
    if cxx_bin is None:
        return False

    s2_path = ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_predvq_dev104_20261208" / "v9_1_stage2_10seeds.json"
    s2 = json.loads(s2_path.read_text(encoding="utf-8"))
    seed0 = int(s2["seeds"][0])
    th0 = s2["checkpoints_best_val"]["predvq_v9_1"][str(seed0)]
    spec = [{
        "arm": "PredVQ_v9_1_Adapt",
        "seed": seed0,
        "kind": "predvq_v9_1_mlp",
        "mode_code": 0,
        "mask_class_id": 1,
        "use_vq": True,
        "fixed_risk_s": -1.0,
        "eta_pred": V91_FROZEN_ARCH.eta_pred,
        "theta": th0,
        "hyper": v91_hyper_vector(V91_FROZEN_ARCH),
    }]

    with tempfile.TemporaryDirectory(prefix="predvq_v92_harqtest_") as td:
        td_p = Path(td)
        exe_p = td_p / ("sim_v92_harqfix.exe" if IS_WINDOWS else "sim_v92_harqfix")
        compile_cpp17_to_path(CPP_V92_HARQFIX_SRC, exe_p, cxx_bin)

        ut = subprocess.run([str(exe_p), "--unit-test-harq-conservation"], capture_output=True, text=True, check=True)
        assert "HARQ_BYTE_CONSERVATION_UNIT_TEST: PASS" in ut.stdout

        pol_p = td_p / "pol.json"
        pol_p.write_text(json.dumps(spec), encoding="utf-8")
        for rg in ("cpp_16ue_bler20_imp", "cpp_16ue_eesm_bler20"):
            out_p = td_p / f"out_{rg}.json"
            subprocess.run(
                [str(exe_p), "--policies", str(pol_p), "--out", str(out_p), "--ep-start", "1016", "--ep-count", "4", "--regime", rg],
                check=True,
                capture_output=True,
            )
            agg = json.loads(out_p.read_text(encoding="utf-8"))["results"][0]["agg"]
            assert agg["byte_imbalance"] == 0, f"Byte imbalance in {rg}: {agg}"
            assert agg["lost_leftover_bytes"] == 0, f"Lost leftover bytes in {rg}: {agg}"
            assert agg["partial_retx_cnt"] > 0, f"Expected partial retx activity in {rg}: {agg}"
    return True


def main() -> None:
    test_two_pool_independent_bootstrap_invariants()
    compiled = test_v92_harqfix_cpp_unit_and_live_byte_conservation()
    audit = run_audit_v91_harqfix_stats()
    assert audit["status"] == "PASS"
    print(f"V9.2 HARQ BYTE-CONSERVATION & TWO-POOL BOOTSTRAP TESTS: PASS (cpp17_compiled={compiled}, locks={audit['total_locks']})")


if __name__ == "__main__":
    main()
