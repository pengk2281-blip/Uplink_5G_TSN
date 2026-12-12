r"""Double-Blind Anonymized Submission Artifact Builder, Deep PDF-Stream Leak Scanner, & Cleanroom Native-Compile Gate.

Packages a clean, standalone, zero-git-history double-blind review archive at:
  `dist/anonymous_predvq_rl_icc_globecom.zip`
containing:
  - ISO C99 inference kernel (`predvq_native_kernel_v9.{h,c}`) & standalone C++17 3GPP/802.1Qbv simulators (`indep_nr_tsn_stack_sim_v9_1.cpp`, `indep_nr_tsn_stack_sim_v9_1_ext.cpp`, and byte-conserving `indep_nr_tsn_stack_sim_v9_2_harqfix.cpp`);
  - Complete transitive Python simulation/RL modules (`r20_6g_tsn/hetero_vq/*.py`, `r20_6g_tsn/std_rl/*.py`, required `r20_6g_tsn/research/*.py` helpers, and `r20_6g_tsn/tests/test_v9_*.py`);
  - Frozen 10-seed weights, pre-registered protocols, 16-episode cleanroom reference extract, and locked blind/dev JSON summaries (`v9.1 CERT19`, `REP20`, `Lyap-CPPO-PID`, `DEV64` fortification, `DEV64` OAT/C++17 diag, `DEV64` RL-attribution & joint 16-constant perturbation, `DEV64` 10-disjoint-seed independent retraining & Wilks-64 joint perturbation, blind 10-disjoint-seed retraining, blind RL-attribution supplementary controls, byte-conserving C++17 `v9_2_harqfix` & 20k two-pool bootstrap audit, `v9.2` equal-budget 16-param zero-RL & 5 mechanism diagnostics, `v9.3` Hou-Borkar-Kumar LDF / HARQ-LDF & 10x-candidate feasibility-first zero-RL B&B, `v9.1 DEV104`, `v8`, `v7.5`, `v7.4`, `v7.3`, `v7`);
  - Vector PDF figure generator, numerical provenance & font-embedding audit scripts, fresh cleanroom C99/C++17 build & reproduction script, and 6-page `IEEEtran` manuscript + companion forensics appendix (`paper/icc_globecom_maintrack/`);
  - Top-level English `README.md` with 5-step (`25`-command, matching the `25`-command cleanroom self-test) out-of-the-box reproduction instructions.

Enforces three mandatory verification gates on every build:
  1. **Deep Double-Blind Hygiene Scan**: Scans every archived file AND every decompressed `zlib` stream inside `.pdf`
     files to assert zero leakage of usernames, hostnames, IP addresses, or Git repository URLs;
  2. **Out-of-the-Box Standalone Execution & Fresh C99/C++17 Native Compilation Self-Test**: Extracts the built `.zip`
     into an isolated empty temporary directory, executes all `README.md` commands, and asserts fresh source-to-binary
     ISO C99 (`2,160 B`, bit-identical) and standalone C++17 (`0/288` parity) compilation whenever a C/C++ toolchain
     is available on the build host;
  3. **Zero-Compiler Pure-Python Fallback Verification**: Verifies `--no-compiler` pure-Python blind reproduction
     (`max_abs_deviation = 0.0`) for reviewers inspecting without a local C/C++ toolchain.
"""
from __future__ import annotations

from contextlib import contextmanager
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, Iterator, List, Optional
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.std_rl.v7_3_surgical_core import IS_WINDOWS, MINGW_BIN_DIR, MINGW_REL_LINK_PREFIXES

OUT_ZIP = ROOT / "dist" / "anonymous_predvq_rl_icc_globecom.zip"

SENSITIVE_TOKENS = (
    b"pengk2281",
    b"Users\\KPP",
    b"Users/KPP",
    b"lab401",
    b"116.57.77",
    b"/app3/pkp/",
    b"github.com/pengk",
)

ANON_README = r"""# Double-Blind Review Artifact: PredVQ-RL for Mixed-Flow Uplink Scheduling

This standalone anonymized repository accompanies the IEEE conference submission:
**"Toward 6G-TSN: Predictive Virtual-Queue Guided Constrained RL for Mixed-Flow Uplink Scheduling"**.

## Contents

- `r20_6g_tsn/std_rl/c_kernel/`:
  - `predvq_native_kernel_v9.h`, `predvq_native_kernel_v9.c`: 2,160-byte static-context, zero-malloc ISO C99 inference kernel (`-std=c99 -O3 -fno-fast-math`).
  - `indep_nr_tsn_stack_sim_v9_1.cpp`, `indep_nr_tsn_stack_sim_v9_1_ext.cpp`, `indep_nr_tsn_stack_sim_v9_2_harqfix.cpp`: Standalone C++17 6-subband LDPC BG2 EESM + 5-bit Short-BSR + 8-HARQ + IEEE 802.1Qbv simulators (including the byte-conserving `v9_2_harqfix` successor verifying `0 B` lost, `0` byte imbalance across 100% of episodes, and `0/384` 8-arm snapshot parity).
- `r20_6g_tsn/hetero_vq/`, `r20_6g_tsn/std_rl/`, & `r20_6g_tsn/research/`:
  - Complete Python discrete-time 5G-Advanced TDD / IEEE 802.1Qbv environment, multi-TB causal HARQ-TAS survival model, risk-conditioned `PredVQ-RL` CPPO-PID trainer, baselines, and evaluation suites.
- `r20_6g_tsn/artifacts/`:
  - `v9_1_predvq_cert19_final_20261208/`: Pre-registered primary blind protocol (`PROTOCOL_CERT19_LOCKED.md`), 104-episode 10-seed summary (`summary_v9_1_cert19.json`), 16-episode cleanroom reference (`v9_1_cert19_cleanroom_16ep_ref.json`), receipts, and SHA-256 lock manifest.
  - `v9_1_rep20_replication_20261208/`: Post-primary zero-edit disjoint-episode mechanism replication protocol (`PROTOCOL_REP20_LOCKED.md`), disjoint 104-episode 10-seed summary (`summary_v9_1_rep20.json`, 5/5 pre-registered Holm $m=5$ retaining $H_1$ + 4 core Linear-46/Predecessor checks), one-shot receipt, and SHA-256 lock manifest.
  - `v9_1_predvq_dev104_20261208/`: Frozen 10-seed multi-timing and main 16-UE weight checkpoints, locked dev protocol/summary, and C99 kernel latency benchmark summary.
  - `v9_1_redteam_fortification_20261208/`: Development-set (`N = 64`, 10 seeds) groupwise `+-20%` 16-constant perturbation sensitivity and `2x2` VQ-scoring vs. VQ-LA attribution.
  - `v9_1_dev64_oat_cpp_diag_20261209/`: Development-set (`N = 64`, 10 seeds) 32-arm individual One-At-a-Time (OAT) `+-20%` 16-constant sensitivity and 2-factor factorial root-cause decomposition of the Python-vs-C++17 `EESM-BLER20` stack-mechanics gap.
  - `v9_1_dev64_rl_attrib_joint_sens_20261209/`: Development-set (`N = 64`, 10 seeds) optimizer-matched `Linear-46 CPPO-PID` vs. `MLP-255 CPPO-PID` attribution, single-factor cross-batch credit ablation, 16-draw simultaneous 16-constant random `+-20%` perturbation, and empirical bounded-logit preemption verification.
  - `v9_1_dev64_indep_retrain_joint64_20261209/`: Development-set (`N = 64`) 10-disjoint-seed (`101..1010`), permuted-order from-scratch independent retraining across Python/C99 and standalone C++17 stacks plus Wilks-95% (`64`-draw, `96.25%` coverage) simultaneous 16-constant random `+-20%` perturbation.
  - `v9_1_blind_indep_retrain_20261210/`: One-shot read-only supplementary evaluation of the locked 10-disjoint-seed (`101..1010`) retrained checkpoints across BOTH frozen 104-episode blind slices (`CERT19` + `REP20`, Python/C99 + 7-regime C++17, `0/96` parity), protocol, receipt, and SHA-256 lock manifest.
  - `v9_1_blind_supp_controls_20261210/`: One-shot read-only blind RL-attribution supplementary controls across BOTH frozen 104-episode blind slices (`CERT19` + `REP20`: 1-Batch Non-Causal Reference [myopic 2-slot, not physical bound], zero-RL `PredVQ+1B B&B`, zero-RL `PredVQ+2B [4-slot] B&B`, independent `3-Batch RHC-LP`, and optimizer-matched `CPPO Linear-46`), protocol, receipt, summary, and SHA-256 lock manifest.
  - `v9_1_harqfix_and_stats_audit_20261211/`: Additive byte-conserving C++17 HARQ-fix (`v9_2_harqfix`) audit across BOTH blind slices (`0 B` lost, `0` imbalance, `0/384` parity, `-2.31 pp` synchronized Python-to-C++17 delta) and 20,000-draw two-pool independent-seed bootstrap summary + SHA-256 lock manifest.
  - `v9_2_mechanism_and_zerorl_audit_20261211/`: Equal-budget (`355.2k` batches/seed x 10 CEM seeds on `TRAIN[0..887]`) 16-parameter zero-RL `PredVQ+1B B&B` comparator (`summary_v9_2_zerorl_tuned16.json`, `v9_2_zerorl_tuned16_10seeds.json`), five zero-retrain read-only mechanism diagnostics (`summary_v9_2_mechanism_diag.json`: NW-TT feedback delay/loss/jitter, online `s_u(b)` & shell attribution, `P_surv` 10-bin ECE/Brier calibration, worst-UE & consecutive-miss run lengths, Prop. 1 boundary count), and SHA-256 lock manifest.
  - `v9_3_ldf_and_highbudget_zerorl_20261212/`: Hou-Borkar-Kumar `Standard_LDF` (0 tuned), `HARQ_LDF_Strict` (0 tuned), 6-parameter greedy `HARQ_LDF_Tuned`, and 10x-candidate (`2,160` cands/seed, `5.184M` batches/seed = `51.84M` total across 10 seeds on zero-val-overlap `TRAIN[0..887]`) feasibility-first zero-RL `PredVQ_1Batch_BnB_FF16` (`BestVal`, `FinalIter`, `Best1`) evaluated read-only across BOTH blind sets with 20,000-draw two-pool bootstrap (`v9_3_ldf_and_ff16_params.json`, `summary_v9_3_ldf_and_highbudget_zerorl.json`, `V9_3_LDF_HIGHBUDGET_SHA256_LOCK.json`).
  - `v9_1_ext_lyap_cppo_20261209/`: Adapted centralized constrained-RL baseline (`Lyap-CPPO-PID`, adapted from Bi et al. 2021 + Stooke et al. 2020; 293 active weights, `0.00%` override, equal VQ-LA/TSCAI shell and `355.2k` 10-seed budget) protocol, 10-seed weights, dev summary, primary + replication blind summary (`0/288` 6-arm C++17 parity), receipt, and SHA-256 lock manifest.
- `paper/icc_globecom_maintrack/`:
  - 6-page `IEEEtran` LaTeX source (`main.tex`, with `\ifdoubleblind` toggle for single-blind EDAS vs. zero-PII archive), full-author bibliography (`references.bib`, 29 verified entries incl. Hou-Borkar-Kumar LDF), companion forensic appendix (`COMPANION_FORENSICS.md`), pure-vector figures (`figures/*.pdf`), and compiled `main.pdf`.
- `tools/`:
  - `generate_icc_paper_figures_v9_1_pdf.py`: Regenerates all three vector PDF figures directly from locked JSON summaries with automated bounding-box collision checks.
  - `verify_paper_numbers_v9_1.py`: Verifies SHA-256 locks, numerical provenance, table-bolding integrity, embedded IEEE Times fonts, citations/DOIs, and exact 6-page PDF compliance.
  - `verify_cleanroom_v9_1_cert19.py`: Compiles fresh ISO C99 (`2,160 B`) and standalone C++17 binaries from source in an isolated temporary directory and reproduces 16 blind episodes (`max_abs_deviation = 0.0`, C99 vs. Python bit-identical; supports `--no-compiler` pure-Python fallback).

## Out-of-the-Box Verification Commands (Python 3.10+ Standard Library Only)

All commands below run out-of-the-box with Python 3.10+ standard library only (zero third-party pip packages).
When `gcc`/`g++` (or `clang`/`clang++`) is on `PATH`, Commands 4 and 5 compile and bit-verify both the native ISO C99
kernel (`-std=c99 -Wall -Wextra -Werror`) and standalone C++17 simulator (`-std=c++17 -Wall -Wextra -Werror`) from
source; on machines without a C/C++ compiler, they execute pure-Python verification (`max_abs_deviation = 0.0`).

```bash
# 1. Regenerate all three vector PDF figures directly from locked JSON summaries
python3 tools/generate_icc_paper_figures_v9_1_pdf.py

# 2. Verify primary blind set, disjoint-episode replication, Lyap-CPPO-PID, and DEV64 diagnostic SHA-256 locks
python3 tools/audit_v9_1_cert19.py
python3 tools/audit_v9_1_rep20.py
python3 tools/audit_v9_1_ext_lyap_cppo.py
python3 tools/audit_v9_1_dev64_diag.py
python3 tools/audit_v9_1_dev64_rl_attrib.py
python3 tools/audit_v9_1_dev64_indep_retrain.py
python3 tools/audit_v9_1_blind_indep_retrain.py
python3 tools/audit_v9_1_blind_supp_controls.py
python3 tools/audit_v9_1_harqfix_stats.py
python3 tools/audit_v9_2_mechanism_zerorl.py
python3 tools/audit_v9_3_ldf_highbudget.py

# 3. Audit all manuscript percentages/pp, JSON anchors, table bolding, Times font embedding, citations/DOIs, and 6-page PDF budget
python3 tools/verify_paper_numbers_v9_1.py
python3 tools/verify_paper_numbers.py

# 4. Run unit & smoke tests (includes native C99 bit-identity, analytical PPO gradients, HARQ byte conservation, LDF/10x FF16, & C++17 parity)
python3 r20_6g_tsn/tests/test_v9_1_predvq_dev.py
python3 r20_6g_tsn/tests/test_v9_1_ext_lyap_cppo.py
python3 r20_6g_tsn/tests/test_v9_1_dev64_rl_attrib.py
python3 r20_6g_tsn/tests/test_v9_1_dev64_indep_retrain.py
python3 r20_6g_tsn/tests/test_v9_1_blind_indep_retrain.py
python3 r20_6g_tsn/tests/test_v9_1_blind_supp_controls.py
python3 r20_6g_tsn/tests/test_v9_2_harq_byte_conservation.py
python3 r20_6g_tsn/tests/test_v9_2_mechanism_and_zerorl.py
python3 r20_6g_tsn/tests/test_v9_3_ldf_and_highbudget_zerorl.py

# 5. Compile fresh C99 + C++17 binaries in cleanroom temp dir & reproduce 16 blind episodes (plus pure-Python fallback check)
python3 tools/verify_cleanroom_v9_1_cert19.py
python3 tools/verify_cleanroom_v9_1_cert19.py --no-compiler
```
"""


def _win_short_ascii(p: Path) -> str:
    s = str(p.resolve())
    if not IS_WINDOWS or s.isascii():
        return s
    import ctypes as _ct
    buf = _ct.create_unicode_buffer(1024)
    n = _ct.windll.kernel32.GetShortPathNameW(s, buf, 1024)
    if n > 0 and buf.value.isascii():
        return buf.value
    return s


@contextmanager
def _selftest_compiler_env_ctx() -> Iterator[tuple[Dict[str, str], bool]]:
    """Provide system or host C/C++ compiler PATH to isolated cleanroom self-test without bundling compilers in zip.

    On Windows hosts where the repository sits under a non-ASCII directory (e.g. CJK path) and NTFS 8.3 short names are
    disabled, temporarily exposes `r20_6g_tsn/research_runtime` through a pure-ASCII `%TEMP%` directory junction (`mklink /J`)
    and unlinks the junction reparse point via `rmdir` before temp cleanup.
    """
    env = os.environ.copy()
    has_sys_c = bool(env.get("CC") or shutil.which("gcc") or shutil.which("clang"))
    has_sys_cxx = bool(env.get("CXX") or shutil.which("g++") or shutil.which("clang++"))
    if has_sys_c and has_sys_cxx:
        yield env, True
        return
    if IS_WINDOWS and (ROOT / MINGW_BIN_DIR / "gcc.exe").exists() and (ROOT / MINGW_BIN_DIR / "g++.exe").exists():
        m_bin = _win_short_ascii(ROOT / MINGW_BIN_DIR)
        b_dirs = [_win_short_ascii(ROOT / pref).replace("\\", "/").rstrip("/") + "/" for pref in MINGW_REL_LINK_PREFIXES]
        if m_bin.isascii() and all(bd.isascii() for bd in b_dirs):
            env["PATH"] = m_bin + os.pathsep + env.get("PATH", "")
            env["MINGW_B_DIRS"] = os.pathsep.join(b_dirs)
            yield env, True
            return
        rt_src = (ROOT / "r20_6g_tsn" / "research_runtime").resolve()
        with tempfile.TemporaryDirectory(prefix="predvq_tc_") as tc_td:
            tc_td_p = Path(tc_td)
            if str(tc_td_p).isascii() and rt_src.exists():
                junc_rt = tc_td_p / "research_runtime"
                mk = subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(junc_rt), str(rt_src)],
                    capture_output=True,
                    text=True,
                )
                try:
                    rel_rt = Path("r20_6g_tsn/research_runtime")
                    j_bin = junc_rt / MINGW_BIN_DIR.relative_to(rel_rt)
                    if mk.returncode == 0 and (j_bin / "gcc.exe").exists():
                        jb_dirs = [
                            (junc_rt / Path(pref).relative_to(rel_rt)).as_posix().rstrip("/") + "/"
                            for pref in MINGW_REL_LINK_PREFIXES
                        ]
                        env["PATH"] = str(j_bin) + os.pathsep + env.get("PATH", "")
                        env["MINGW_B_DIRS"] = os.pathsep.join(jb_dirs)
                        yield env, True
                        return
                finally:
                    if junc_rt.exists():
                        subprocess.run(["cmd", "/c", "rmdir", str(junc_rt)], capture_output=True, text=True)
    yield env, False


def _build_cleanroom_16ep_ref_bytes() -> Optional[bytes]:
    """Extract tiny 16-episode nominal seed-0 reference from `v9_1_cert19_full_details.json(.gz)` for standalone zip."""
    det_json = ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_predvq_cert19_final_20261208" / "v9_1_cert19_full_details.json"
    det_gz = det_json.with_suffix(".json.gz")
    s2_path = ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_predvq_dev104_20261208" / "v9_1_stage2_10seeds.json"
    existing_ref = ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_predvq_cert19_final_20261208" / "v9_1_cert19_cleanroom_16ep_ref.json"
    if not s2_path.exists():
        return existing_ref.read_bytes() if existing_ref.exists() else None
    seed0 = str(json.loads(s2_path.read_text(encoding="utf-8"))["seeds"][0])
    details = None
    if det_json.exists():
        details = json.loads(det_json.read_text(encoding="utf-8"))
    elif det_gz.exists():
        with gzip.open(det_gz, "rt", encoding="utf-8") as gf:
            details = json.load(gf)
    elif existing_ref.exists():
        return existing_ref.read_bytes()
    if details is None:
        return None
    rows = {
        str(int(r["ep"])): {"ep": int(r["ep"]), "async": float(r["async"]), "met": float(r["met"])}
        for r in details["ind_r_by"]["PredVQ_v9_1_Adapt"][seed0]
        if r.get("rg", r.get("regime")) == "nominal_inf" and 3000 <= int(r["ep"]) < 3016
    }
    import statistics as _st
    all_seeds = [str(x) for x in json.loads(s2_path.read_text(encoding="utf-8"))["seeds"]]
    s_sla, s_asy, s_st3, s_ti = [], [], [], []
    for sd in all_seeds:
        ir = details["ind_r_by"]["PredVQ_v9_1_Adapt"][sd]
        s_sla.append(sum(r["met"] for r in ir) / len(ir) * 100.0)
        s_asy.append(sum(r["async"] for r in ir) / len(ir) * 100.0)
        sh = details["sh_r_by"]["PredVQ_v9_1_Adapt"][sd]
        s_st3.append(sum(sum(r["met"] for r in sh[k]) / len(sh[k]) for k in ("imp_high_bler_20pct", "phy_olla_inspired_shock", "ns_bler_recover_28pct_10s")) / 3.0 * 100.0)
        ti = sh["ood_sla_tighten_pure"]
        s_ti.append(sum(r["met"] for r in ti) / len(ti) * 100.0)
    cross_seed = {
        "nom_sla_sd": round(_st.stdev(s_sla), 2),
        "nom_async_sd": round(_st.stdev(s_asy), 2),
        "stress3_sd": round(_st.stdev(s_st3), 2),
        "tight_sd": round(_st.stdev(s_ti), 2),
        "stress3_min": round(min(s_st3), 2),
        "tight_min": round(min(s_ti), 2),
    }
    payload = {"seed": int(seed0), "slice": "cert[3000..3015]", "rows": rows, "cert19_10seed_stats": cross_seed}
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _collect_artifact_paths() -> List[Path]:
    rels: List[Path] = []
    for sub in ("r20_6g_tsn/hetero_vq", "r20_6g_tsn/std_rl"):
        for p in sorted((ROOT / sub).glob("*.py")):
            rels.append(p.relative_to(ROOT))
    for req_res in (
        "r20_6g_tsn/__init__.py",
        "r20_6g_tsn/research/jf_r20_channel_aware_link_srs_ledger_v1.py",
        "r20_6g_tsn/research/jf_r20_channel_aware_profile_compatibility_v1.py",
        "r20_6g_tsn/research/standard_nr_kj1_bearer_v1.py",
    ):
        if not (ROOT / req_res).exists():
            raise FileNotFoundError(f"Missing required dependency for anonymous archive: {req_res}")
        rels.append(Path(req_res))
    for p in sorted((ROOT / "r20_6g_tsn/std_rl/c_kernel").iterdir()):
        if p.suffix in (".h", ".c", ".cpp"):
            rels.append(p.relative_to(ROOT))
    for t_nm in (
        "r20_6g_tsn/tests/test_v9_1_predvq_dev.py",
        "r20_6g_tsn/tests/test_v9_1_ext_lyap_cppo.py",
        "r20_6g_tsn/tests/test_v9_1_dev64_rl_attrib.py",
        "r20_6g_tsn/tests/test_v9_1_dev64_indep_retrain.py",
        "r20_6g_tsn/tests/test_v9_1_blind_indep_retrain.py",
        "r20_6g_tsn/tests/test_v9_1_blind_supp_controls.py",
        "r20_6g_tsn/tests/test_v9_2_harq_byte_conservation.py",
        "r20_6g_tsn/tests/test_v9_2_mechanism_and_zerorl.py",
        "r20_6g_tsn/tests/test_v9_3_ldf_and_highbudget_zerorl.py",
        "r20_6g_tsn/tests/test_v8_predvq_closure.py",
    ):
        if not (ROOT / t_nm).exists():
            raise FileNotFoundError(f"Missing required test file for anonymous archive: {t_nm}")
        rels.append(Path(t_nm))
    for tool_nm in (
        "tools/generate_icc_paper_figures_pdf.py",
        "tools/generate_icc_paper_figures_v9_1_pdf.py",
        "tools/verify_cleanroom_v9_1_cert19.py",
        "tools/audit_v9_1_cert19.py",
        "tools/audit_v9_1_rep20.py",
        "tools/audit_v9_1_ext_lyap_cppo.py",
        "tools/audit_v9_1_dev64_diag.py",
        "tools/audit_v9_1_dev64_rl_attrib.py",
        "tools/audit_v9_1_dev64_indep_retrain.py",
        "tools/audit_v9_1_blind_indep_retrain.py",
        "tools/audit_v9_1_blind_supp_controls.py",
        "tools/audit_v9_1_harqfix_stats.py",
        "tools/audit_v9_2_mechanism_zerorl.py",
        "tools/audit_v9_3_ldf_highbudget.py",
        "tools/verify_paper_numbers_v9_1.py",
        "tools/verify_paper_numbers.py",
    ):
        if not (ROOT / tool_nm).exists():
            raise FileNotFoundError(f"Missing required tool script for anonymous archive: {tool_nm}")
        rels.append(Path(tool_nm))
    for p in sorted((ROOT / "paper/icc_globecom_maintrack").rglob("*")):
        if p.is_file() and p.suffix in (".tex", ".bib", ".pdf", ".md"):
            rels.append(p.relative_to(ROOT))
    explicit_artifacts = (
        "r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/PROTOCOL_CERT19_LOCKED.md",
        "r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json",
        "r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/EXECUTION_RECEIPT_CERT19.json",
        "r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/CLEANROOM_V9_1_CERT19_REPRO_RECEIPT.json",
        "r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/V9_1_CERT19_SHA256_LOCK.json",
        "r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/PROTOCOL_REP20_LOCKED.md",
        "r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/summary_v9_1_rep20.json",
        "r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/EXECUTION_RECEIPT_REP20.json",
        "r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/V9_1_REP20_SHA256_LOCK.json",
        "r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/v9_1_stage1_4timing_10seeds_dev64.json",
        "r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/v9_1_stage2_10seeds.json",
        "r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/v9_1_dev64_gate_and_latency_summary.json",
        "r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/summary_v9_1_dev104.json",
        "r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/V9_1_DEV104_SHA256_LOCK.json",
        "r20_6g_tsn/artifacts/v9_1_redteam_fortification_20261208/summary_v9_1_fortification_dev64.json",
        "r20_6g_tsn/artifacts/v9_1_redteam_fortification_20261208/V9_1_FORTIFICATION_SHA256_LOCK.json",
        "r20_6g_tsn/artifacts/v9_1_dev64_oat_cpp_diag_20261209/summary_v9_1_dev64_oat_cpp_diag.json",
        "r20_6g_tsn/artifacts/v9_1_dev64_oat_cpp_diag_20261209/V9_1_DEV64_DIAG_SHA256_LOCK.json",
        "r20_6g_tsn/artifacts/v9_1_dev64_rl_attrib_joint_sens_20261209/summary_v9_1_dev64_rl_attrib_joint_sens.json",
        "r20_6g_tsn/artifacts/v9_1_dev64_rl_attrib_joint_sens_20261209/V9_1_DEV64_RL_ATTRIB_SHA256_LOCK.json",
        "r20_6g_tsn/artifacts/v9_1_dev64_indep_retrain_joint64_20261209/summary_v9_1_dev64_indep_retrain_joint64.json",
        "r20_6g_tsn/artifacts/v9_1_dev64_indep_retrain_joint64_20261209/V9_1_DEV64_INDEP_RETRAIN_SHA256_LOCK.json",
        "r20_6g_tsn/artifacts/v9_1_blind_indep_retrain_20261210/PROTOCOL_BLIND_INDEP_RETRAIN_LOCKED.md",
        "r20_6g_tsn/artifacts/v9_1_blind_indep_retrain_20261210/summary_v9_1_blind_indep_retrain.json",
        "r20_6g_tsn/artifacts/v9_1_blind_indep_retrain_20261210/EXECUTION_RECEIPT_BLIND_INDEP_RETRAIN.json",
        "r20_6g_tsn/artifacts/v9_1_blind_indep_retrain_20261210/V9_1_BLIND_INDEP_RETRAIN_SHA256_LOCK.json",
        "r20_6g_tsn/artifacts/v9_1_blind_supp_controls_20261210/PROTOCOL_BLIND_SUPP_CONTROLS_LOCKED.md",
        "r20_6g_tsn/artifacts/v9_1_blind_supp_controls_20261210/summary_v9_1_blind_supp_controls.json",
        "r20_6g_tsn/artifacts/v9_1_blind_supp_controls_20261210/EXECUTION_RECEIPT_BLIND_SUPP_CONTROLS.json",
        "r20_6g_tsn/artifacts/v9_1_blind_supp_controls_20261210/V9_1_BLIND_SUPP_CONTROLS_SHA256_LOCK.json",
        "r20_6g_tsn/artifacts/v9_1_harqfix_and_stats_audit_20261211/summary_v9_1_harqfix_and_stats.json",
        "r20_6g_tsn/artifacts/v9_1_harqfix_and_stats_audit_20261211/V9_1_HARQFIX_STATS_SHA256_LOCK.json",
        "r20_6g_tsn/artifacts/v9_2_mechanism_and_zerorl_audit_20261211/v9_2_zerorl_tuned16_10seeds.json",
        "r20_6g_tsn/artifacts/v9_2_mechanism_and_zerorl_audit_20261211/summary_v9_2_zerorl_tuned16.json",
        "r20_6g_tsn/artifacts/v9_2_mechanism_and_zerorl_audit_20261211/summary_v9_2_mechanism_diag.json",
        "r20_6g_tsn/artifacts/v9_2_mechanism_and_zerorl_audit_20261211/V9_2_MECHANISM_ZERORL_SHA256_LOCK.json",
        "r20_6g_tsn/artifacts/v9_3_ldf_and_highbudget_zerorl_20261212/v9_3_ldf_and_ff16_params.json",
        "r20_6g_tsn/artifacts/v9_3_ldf_and_highbudget_zerorl_20261212/summary_v9_3_ldf_and_highbudget_zerorl.json",
        "r20_6g_tsn/artifacts/v9_3_ldf_and_highbudget_zerorl_20261212/V9_3_LDF_HIGHBUDGET_SHA256_LOCK.json",
        "r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/PROTOCOL_EXT_LYAP_CPPO_LOCKED.md",
        "r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/v9_1_ext_lyap_cppo_10seeds.json",
        "r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/summary_v9_1_ext_lyap_cppo_dev64.json",
        "r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/summary_v9_1_ext_lyap_cppo_blind.json",
        "r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/EXECUTION_RECEIPT_EXT_LYAP_CPPO.json",
        "r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/V9_1_EXT_LYAP_CPPO_SHA256_LOCK.json",
        "r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/summary_v8_cert18.json",
        "r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/v8_stage1_4timing_10seeds_dev64.json",
        "r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/v8_stage2_multiscale_pareto_10seeds.json",
        "r20_6g_tsn/artifacts/v7_5_cert17_final_20261205/summary_v7_5_cert17.json",
        "r20_6g_tsn/artifacts/v7_4_rl_pareto_and_qmix_closure_20261205/v74_qmix_5s_stabilized_10seeds_curves.json",
        "r20_6g_tsn/artifacts/v7_3_maintrack_surgical_closure_20261205/v73_becker2025_hybrid_cg_10seeds.json",
        "r20_6g_tsn/artifacts/v7_audit_closed_dev64_20261203/v7_oarc_v5_train160_tuned_rules_and_bnb_v2.json",
        "r20_6g_tsn/artifacts/v7_cert16_final_20261203/summary_v7_cert.json",
    )
    for rel_s in explicit_artifacts:
        if not (ROOT / rel_s).exists():
            raise FileNotFoundError(f"Missing required artifact for anonymous archive: {rel_s}")
        rels.append(Path(rel_s))
    return sorted(set(rels))


def _scan_bytes_incl_pdf_streams(arc_name: str, raw: bytes) -> List[str]:
    blobs = [raw]
    if arc_name.lower().endswith(".pdf"):
        for m in re.finditer(rb"stream(?:\r\n|\n)(.*?)endstream", raw, flags=re.DOTALL):
            try:
                blobs.append(zlib.decompress(m.group(1)))
            except zlib.error:
                pass
    hits: List[str] = []
    for blob in blobs:
        low = blob.lower()
        for tok in SENSITIVE_TOKENS:
            if tok.lower() in low:
                hits.append(f"{arc_name} contains {tok.decode('ascii', errors='ignore')!r}")
    return sorted(set(hits))


def _self_test_extracted_zip(zip_path: Path) -> dict:
    """Unzip into an isolated empty directory and execute all README commands + fresh C99/C++17 compilation."""
    ran: List[str] = []
    c99_verified = False
    cpp17_verified = False
    with _selftest_compiler_env_ctx() as (sub_env, expect_native_compile):
        with tempfile.TemporaryDirectory(prefix="predvq_anon_selftest_") as td:
            td_path = Path(td)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(td_path)
            cmds = [
                [sys.executable, "tools/generate_icc_paper_figures_v9_1_pdf.py"],
                [sys.executable, "tools/audit_v9_1_cert19.py"],
                [sys.executable, "tools/audit_v9_1_rep20.py"],
                [sys.executable, "tools/audit_v9_1_ext_lyap_cppo.py"],
                [sys.executable, "tools/audit_v9_1_dev64_diag.py"],
                [sys.executable, "tools/audit_v9_1_dev64_rl_attrib.py"],
                [sys.executable, "tools/audit_v9_1_dev64_indep_retrain.py"],
                [sys.executable, "tools/audit_v9_1_blind_indep_retrain.py"],
                [sys.executable, "tools/audit_v9_1_blind_supp_controls.py"],
                [sys.executable, "tools/audit_v9_1_harqfix_stats.py"],
                [sys.executable, "tools/audit_v9_2_mechanism_zerorl.py"],
                [sys.executable, "tools/audit_v9_3_ldf_highbudget.py"],
                [sys.executable, "tools/verify_paper_numbers_v9_1.py"],
                [sys.executable, "tools/verify_paper_numbers.py"],
                [sys.executable, "r20_6g_tsn/tests/test_v9_1_predvq_dev.py"],
                [sys.executable, "r20_6g_tsn/tests/test_v9_1_ext_lyap_cppo.py"],
                [sys.executable, "r20_6g_tsn/tests/test_v9_1_dev64_rl_attrib.py"],
                [sys.executable, "r20_6g_tsn/tests/test_v9_1_dev64_indep_retrain.py"],
                [sys.executable, "r20_6g_tsn/tests/test_v9_1_blind_indep_retrain.py"],
                [sys.executable, "r20_6g_tsn/tests/test_v9_1_blind_supp_controls.py"],
                [sys.executable, "r20_6g_tsn/tests/test_v9_2_harq_byte_conservation.py"],
                [sys.executable, "r20_6g_tsn/tests/test_v9_2_mechanism_and_zerorl.py"],
                [sys.executable, "r20_6g_tsn/tests/test_v9_3_ldf_and_highbudget_zerorl.py"],
                [sys.executable, "tools/verify_cleanroom_v9_1_cert19.py"],
                [sys.executable, "tools/verify_cleanroom_v9_1_cert19.py", "--no-compiler"],
            ]
            for cmd in cmds:
                proc = subprocess.run(cmd, cwd=td_path, env=sub_env, capture_output=True, text=True)
                if proc.returncode != 0:
                    raise AssertionError(
                        f"Standalone anonymous archive self-test FAILED on {' '.join(cmd)}:\n"
                        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                    )
                tag = " ".join(cmd[1:])
                ran.append(tag)
                if tag == "r20_6g_tsn/tests/test_v9_1_predvq_dev.py" and expect_native_compile:
                    if "c99_compiled=True, cpp17_compiled=True" not in proc.stdout:
                        raise AssertionError(f"Expected native C99+C++17 compilation in cleanroom unit test, got: {proc.stdout!r}")
                if tag == "r20_6g_tsn/tests/test_v9_1_ext_lyap_cppo.py" and expect_native_compile:
                    if "cpp17_compiled=True" not in proc.stdout:
                        raise AssertionError(f"Expected native 6-arm C++17 compilation in cleanroom ext test, got: {proc.stdout!r}")
                if tag == "tools/verify_cleanroom_v9_1_cert19.py" and expect_native_compile:
                    if "C99_fresh_compile=True (2160 B, bit_identical=True" not in proc.stdout or "CPP17_fresh_compile=True" not in proc.stdout:
                        raise AssertionError(f"Expected fresh C99+C++17 compilation in cleanroom verifier, got: {proc.stdout!r}")
                    c99_verified = True
                    cpp17_verified = True
                if tag == "tools/verify_cleanroom_v9_1_cert19.py --no-compiler":
                    if "PURE-PYTHON, NO C COMPILER ON PATH): PASS" not in proc.stdout:
                        raise AssertionError(f"Expected pure-Python fallback verification pass, got: {proc.stdout!r}")
    return {
        "ran": ran,
        "c99_cleanroom_compiled": c99_verified,
        "cpp17_cleanroom_compiled": cpp17_verified,
    }


def build_and_verify_anonymous_zip(out_zip: Path = OUT_ZIP, run_selftest: bool = True) -> dict:
    rels = _collect_artifact_paths()
    ref16_bytes = _build_cleanroom_16ep_ref_bytes()
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    leaks: List[str] = []
    n_written = 0

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("README.md", ANON_README)
        zf.writestr("r20_6g_tsn/research/__init__.py", b"")
        zf.writestr("r20_6g_tsn/tests/__init__.py", b"")
        zf.writestr("tools/__init__.py", b"")
        n_written += 4
        if ref16_bytes is not None:
            ref_arc = "r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/v9_1_cert19_cleanroom_16ep_ref.json"
            leaks.extend(_scan_bytes_incl_pdf_streams(ref_arc, ref16_bytes))
            zf.writestr(ref_arc, ref16_bytes)
            n_written += 1
        for rel_p in rels:
            arc_name = rel_p.as_posix()
            raw = (ROOT / rel_p).read_bytes()
            if rel_p.name.endswith("LOCK.json"):
                raw = raw.replace(b"/home/lab401/app3/pkp/projects/Uplink_5G_TSN/", b"")
            leaks.extend(_scan_bytes_incl_pdf_streams(arc_name, raw))
            zf.writestr(arc_name, raw)
            n_written += 1

    if leaks:
        out_zip.unlink(missing_ok=True)
        raise AssertionError("Double-blind hygiene check FAILED — sensitive tokens detected:\n  " + "\n  ".join(leaks))

    st_res = _self_test_extracted_zip(out_zip) if run_selftest else {"ran": [], "c99_cleanroom_compiled": False, "cpp17_cleanroom_compiled": False}
    ran_cmds = st_res["ran"]
    size_mb = round(out_zip.stat().st_size / (1024.0 * 1024.0), 2)
    print(
        f"ANONYMOUS ARTIFACT PACKAGE VERIFIED: {out_zip.as_posix()} | files={n_written} | "
        f"size={size_mb} MB | leaks=0 | c99_cleanroom_compiled={st_res['c99_cleanroom_compiled']} | "
        f"cpp17_cleanroom_compiled={st_res['cpp17_cleanroom_compiled']} | selftest_passed={len(ran_cmds)}"
    )
    return {
        "zip_path": out_zip.as_posix(),
        "n_files": n_written,
        "size_mb": size_mb,
        "leaks": 0,
        "c99_cleanroom_compiled": st_res["c99_cleanroom_compiled"],
        "cpp17_cleanroom_compiled": st_res["cpp17_cleanroom_compiled"],
        "selftest_commands": ran_cmds,
    }


if __name__ == "__main__":
    build_and_verify_anonymous_zip()
