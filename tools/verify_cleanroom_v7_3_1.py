"""Cross-Platform (`Windows` + `Linux gpu3`) End-to-End Clean-Room From-Source Compilation &
Fresh Simulation Reproduction Verifier (`v7.3.1`).

Inside a fresh isolated `tempfile.TemporaryDirectory` (with ZERO pre-built `.dll`/`.so`/`.exe`/ELF
binaries and ZERO `v4..v6` caches), executes:
  1. **From-Source ISO C99 (`225p` + `909p`) & C++17 (`v7.3` + `v7.3.1`) Compilation** with `-Wall -Wextra -Werror`;
  2. **11-Arm Cross-Language Grant Parity & Non-Noop `FullOARCShell` Unit Tests** (`TestV731PostClosurePatch.test_02..04`);
  3. **Fresh End-to-End Python `FullOARCShell` + Repaired C++17 `v7.3.1` Stack Re-Execution** on `CONF_CLEAN64`
     asserting `0.00000` discrepancy vs locked `v7_3_1_suiteJ_oarc_shell_2xqmix_and_reconciled_cpp17.json`;
  4. **Standalone Cryptographic SHA-256 Audits** across `v7 CERT16`, `v7.1`, `v7.2`, `v7.3`, and `v7.3.1`;
  5. **Deterministic Publication SVG & `CERT16`-Anchored Table Regeneration**.

Writes machine-verifiable receipt to:
  `r20_6g_tsn/artifacts/v7_3_1_postclosure_patch_20261205/CLEANROOM_V73_1_E2E_SIM_REPRO_RECEIPT.json`
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
RECEIPT_OUT = ROOT / "r20_6g_tsn" / "artifacts" / "v7_3_1_postclosure_patch_20261205" / "CLEANROOM_V73_1_E2E_SIM_REPRO_RECEIPT.json"

FRESH_SIM_CHECK_SCRIPT = """
import json
from pathlib import Path
from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.std_rl.v7_3_surgical_core import LGQPQMix2TierPolicy
from r20_6g_tsn.std_rl.v7_3_1_patch_core import (
    LGQPQMix2TierFullOARCShellPolicy,
    run_standalone_cpp17_stack_v73_1,
)

sc = SeedSplitConfig()
cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)

zfb = json.loads(Path("r20_6g_tsn/artifacts/v7_2_maintrack_final_20261204/v72_zero_fallback_vq_and_shield_strict10.json").read_text(encoding="utf-8"))
q1x = json.loads(Path("r20_6g_tsn/artifacts/v7_3_maintrack_surgical_closure_20261205/v73_lgqp_qmix_2tier_10seeds.json").read_text(encoding="utf-8"))
q2x = json.loads(Path("r20_6g_tsn/artifacts/v7_3_1_postclosure_patch_20261205/v73_1_qmix_2xbudget_10seeds_curves.json").read_text(encoding="utf-8"))
sj = json.loads(Path("r20_6g_tsn/artifacts/v7_3_1_postclosure_patch_20261205/v7_3_1_suiteJ_oarc_shell_2xqmix_and_reconciled_cpp17.json").read_text(encoding="utf-8"))

# 1) Fresh Python FullOARCShell non-noop check on CONF_CLEAN64 [1400..1403]
p_ad = LGQPQMix2TierPolicy(q1x["checkpoints"]["11"], use_oarc_la=False)
p_sh = LGQPQMix2TierFullOARCShellPolicy(q1x["checkpoints"]["11"], record_cf_audit=True, r_stress=5)
r_ad = run_episode("dev", 1400, cfg, p_ad, sc, False)
r_sh = run_episode("dev", 1400, cfg, p_sh, sc, False)
assert r_ad.decision_trace_sha256 != r_sh.decision_trace_sha256, "Clean-room FullOARCShell trace did not diverge from Adapt!"
assert p_sh.summary_rates()["cbf_true_override_frac"] > 0.0, "Clean-room FullOARCShell had zero barrier overrides!"

# 2) Fresh C++17 v7.3.1 64-episode simulation across all 10 seeds (`cpp_16ue_nom` & `cpp_16ue_bler20_imp`) vs locked Suite J
specs = []
for sd in (11, 22, 33, 44, 55, 66, 77, 88, 99, 110):
    sk = str(sd)
    specs.append({"arm": "SlotAligned_v72_ZeroFallback_VQ", "seed": sd, "kind": "oarc_v5_mlp", "use_vq": True, "use_oarc_la": True, "r_min": 3, "r_stress": 5, "theta": zfb["checkpoints"]["slot_aligned_v72_zfb_vq"][sk], "hyper": []})
    specs.append({"arm": "LGQP_QMIX_2Tier_FullOARCShell", "seed": sd, "kind": "lgqp_qmix_2tier", "use_vq": True, "use_oarc_la": True, "r_min": 3, "r_stress": 5, "theta": q1x["checkpoints"][sk], "hyper": []})
    specs.append({"arm": "LGQP_QMIX_2Tier_2xBudget_FullOARCShell", "seed": sd, "kind": "lgqp_qmix_2tier", "use_vq": True, "use_oarc_la": True, "r_min": 3, "r_stress": 5, "theta": q2x["checkpoints"][sk], "hyper": []})

for rg in ("cpp_16ue_nom", "cpp_16ue_bler20_imp"):
    doc = run_standalone_cpp17_stack_v73_1(specs, Path(f"_fresh731_{rg}.json"), ep_start=1400, ep_count=64, regime=rg)
    by_arm_met, by_arm_aet = {}, {}
    for row in doc["results"]:
        by_arm_met.setdefault(row["arm"], []).append(row["agg"]["met"])
        by_arm_aet.setdefault(row["arm"], []).append(row["agg"]["async"])
    for arm in by_arm_met:
        got_met = round(sum(by_arm_met[arm]) / len(by_arm_met[arm]), 5)
        exp_met = round(sj["cpp17_v73_1_confclean64_agg"][rg][arm]["met_ci"]["mean"], 5)
        got_aet = round(sum(by_arm_aet[arm]) / len(by_arm_aet[arm]), 5)
        exp_aet = round(sj["cpp17_v73_1_confclean64_agg"][rg][arm]["aet_ci"]["mean"], 5)
        assert abs(got_met - exp_met) <= 1e-5, f"C++17 v7.3.1 Met mismatch on {rg}/{arm}: {got_met} vs {exp_met}"
        assert abs(got_aet - exp_aet) <= 1e-5, f"C++17 v7.3.1 AET mismatch on {rg}/{arm}: {got_aet} vs {exp_aet}"

print("FRESH_V73_1_E2E_SIM_REPRO: PASS (Python FullOARCShell + full 64-ep C++17 v7.3.1 nom & bler20_imp matched 0.00000 discrepancy!)")
"""


def _copy_rel(src_root: Path, dst_root: Path, rel_path: str, exclude_binaries: bool = True) -> None:
    src = src_root / rel_path
    dst = dst_root / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        ign = (
            shutil.ignore_patterns(
                "__pycache__",
                "*.pyc",
                "*.dll",
                "*.so",
                "*.exe",
                "indep_nr_tsn_stack_sim_v72",
                "indep_nr_tsn_stack_sim_v73",
                "indep_nr_tsn_stack_sim_v73_1",
            )
            if exclude_binaries
            else shutil.ignore_patterns("__pycache__", "*.pyc")
        )
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=ign)
    else:
        shutil.copy2(src, dst)


def _stage_mingw_if_windows(src_root: Path, dst_root: Path) -> str:
    if sys.platform != "win32":
        return "posix_system_gcc"
    rel = "r20_6g_tsn/research_runtime/winlibs_16_2_0_ucrt_r2/mingw64"
    src = (src_root / rel).resolve()
    dst = dst_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), str(src)], capture_output=True, text=True)
    if r.returncode == 0 and (dst / "bin" / "gcc.exe").exists():
        return "ntfs_junction"
    _copy_rel(src_root, dst_root, rel, exclude_binaries=False)
    return "full_copy"


def main() -> int:
    t0 = time.perf_counter()
    py = sys.executable

    rel_items = [
        "r20_6g_tsn/__init__.py",
        "r20_6g_tsn/hetero_vq",
        "r20_6g_tsn/research",
        "r20_6g_tsn/std_rl",
        "r20_6g_tsn/tests",
        "tools/audit_v7_cert16.py",
        "tools/audit_v7_1_maintrack.py",
        "tools/audit_v7_2_final.py",
        "tools/generate_v7_2_maintrack_figures.py",
        "tools/verify_cleanroom_v7_2.py",
        "tools/audit_v7_3_final.py",
        "tools/generate_v7_3_maintrack_figures.py",
        "tools/verify_cleanroom_v7_3.py",
        "tools/audit_v7_3_1_final.py",
        "tools/generate_v7_3_1_final_figures.py",
        "tools/verify_cleanroom_v7_3_1.py",
        "r20_6g_tsn/artifacts/v7_audit_closed_dev64_20261203",
        "r20_6g_tsn/artifacts/v7_cert16_final_20261203",
        "r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204",
        "r20_6g_tsn/artifacts/v7_2_maintrack_final_20261204",
        "r20_6g_tsn/artifacts/v7_3_maintrack_surgical_closure_20261205",
        "r20_6g_tsn/artifacts/v7_3_1_postclosure_patch_20261205",
    ]
    cert_lock = json.loads((ROOT / "r20_6g_tsn/artifacts/v7_cert16_final_20261203/V7_CERT16_SHA256_LOCK.json").read_text(encoding="utf-8"))
    extra_ckpts = list(cert_lock["checkpoints_and_rules_sha256"].keys())

    steps_log = []
    with tempfile.TemporaryDirectory(prefix="cleanroom_v73_1_e2e_") as tmp_str:
        tmp = Path(tmp_str)
        for rp in rel_items + extra_ckpts:
            if rp == "r20_6g_tsn/artifacts/v7_3_1_postclosure_patch_20261205":
                src_d = ROOT / rp
                dst_d = tmp / rp
                dst_d.mkdir(parents=True, exist_ok=True)
                for item in src_d.iterdir():
                    if item.name != RECEIPT_OUT.name:
                        shutil.copy2(item, dst_d / item.name)
            else:
                _copy_rel(ROOT, tmp, rp, exclude_binaries=True)

        toolchain_mode = _stage_mingw_if_windows(ROOT, tmp)
        junc_dir = tmp / "r20_6g_tsn/research_runtime/winlibs_16_2_0_ucrt_r2/mingw64"
        try:
            for bin_nm in (
                "oarc_v5_native_kernel_v73.dll",
                "oarc_v5_native_kernel_v73.so",
                "indep_nr_tsn_stack_sim_v73.exe",
                "indep_nr_tsn_stack_sim_v73",
                "indep_nr_tsn_stack_sim_v73_1.exe",
                "indep_nr_tsn_stack_sim_v73_1",
            ):
                if (tmp / "r20_6g_tsn/std_rl/c_kernel" / bin_nm).exists():
                    raise RuntimeError(f"Pre-built binary leaked into clean room: {bin_nm}")

            (tmp / "_run_fresh_v73_1_check.py").write_text(FRESH_SIM_CHECK_SCRIPT, encoding="utf-8")
            cmds = [
                (
                    "compile_v73_and_v73_1_from_source",
                    [
                        py,
                        "-c",
                        "from r20_6g_tsn.std_rl.v7_3_surgical_core import compile_v73_native_binaries; "
                        "from r20_6g_tsn.std_rl.v7_3_1_patch_core import compile_v73_1_cpp_stack; "
                        "print(compile_v73_native_binaries(force=True), compile_v73_1_cpp_stack(force=True))",
                    ],
                ),
                (
                    "unit_tests_and_11arm_grant_parity",
                    [
                        py,
                        "-m",
                        "unittest",
                        "r20_6g_tsn.tests.test_v7_3_1_postclosure_patch.TestV731PostClosurePatch.test_02_qmix_full_oarc_shell_strictly_non_noop_python_and_eesm",
                        "r20_6g_tsn.tests.test_v7_3_1_postclosure_patch.TestV731PostClosurePatch.test_03_cpp17_v73_1_repaired_bler20_imp_matches_python_and_eliminates_windup",
                        "r20_6g_tsn.tests.test_v7_3_1_postclosure_patch.TestV731PostClosurePatch.test_04_cross_language_grant_parity_all_11_configs_including_full_oarc_shell",
                    ],
                ),
                ("fresh_e2e_v73_1_sim_repro", [py, "_run_fresh_v73_1_check.py"]),
                ("audit_v7_cert16", [py, "tools/audit_v7_cert16.py"]),
                ("audit_v7_1_standalone", [py, "tools/audit_v7_1_maintrack.py", "--standalone"]),
                ("audit_v7_2_standalone", [py, "tools/audit_v7_2_final.py", "--standalone"]),
                ("audit_v7_3_standalone", [py, "tools/audit_v7_3_final.py", "--standalone"]),
                ("audit_v7_3_1_standalone", [py, "tools/audit_v7_3_1_final.py", "--standalone"]),
                ("regen_v7_3_1_figures_and_tables", [py, "tools/generate_v7_3_1_final_figures.py"]),
            ]
            for name, cmd in cmds:
                st = time.perf_counter()
                res = subprocess.run(cmd, cwd=str(tmp), capture_output=True, text=True, timeout=600)
                el = round(time.perf_counter() - st, 3)
                if res.returncode != 0:
                    raise RuntimeError(f"Clean-room v7.3.1 step {name!r} failed ({res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
                steps_log.append({"step": name, "returncode": 0, "elapsed_seconds": el, "stdout": res.stdout.strip()})
                print(f"[Clean-Room v7.3.1 PASS] {name} ({el}s): {res.stdout.strip()}")
        finally:
            if toolchain_mode == "ntfs_junction" and junc_dir.exists():
                os.rmdir(junc_dir)

    receipt = {
        "cleanroom_v73_1_e2e_sim_repro_verified": True,
        "verified_on_os": f"{platform.system()} {platform.release()}",
        "verified_on_cpu": platform.processor() or platform.machine(),
        "utc_verified_at": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_seconds": round(time.perf_counter() - t0, 3),
        "steps": steps_log,
    }
    RECEIPT_OUT.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[Clean-Room v7.3.1 Receipt Saved] {RECEIPT_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
