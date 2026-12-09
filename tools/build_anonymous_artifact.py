r"""Double-Blind Anonymized Submission Artifact Builder, Deep PDF-Stream Leak Scanner, & Standalone Execution Gate.

Packages a clean, standalone, zero-git-history double-blind review archive at:
  `dist/anonymous_predvq_rl_icc_globecom.zip`
containing:
  - ISO C99 inference kernel (`predvq_native_kernel_v9.{h,c}`) & standalone C++17 3GPP/802.1Qbv simulators (`indep_nr_tsn_stack_sim_v9_1.cpp` and 6-arm `indep_nr_tsn_stack_sim_v9_1_ext.cpp`);
  - Complete transitive Python simulation/RL modules (`r20_6g_tsn/hetero_vq/*.py`, `r20_6g_tsn/std_rl/*.py`, required `r20_6g_tsn/research/*.py` helpers, and `r20_6g_tsn/tests/test_v9_1_*.py`);
  - Frozen 10-seed weights, pre-registered protocols, 16-episode cleanroom reference extract, and locked blind/dev JSON summaries (`v9.1 CERT19`, `REP20`, `Lyap-CPPO-PID`, `DEV64` fortification, `v9.1 DEV104`, `v8`, `v7.5`, `v7.4`, `v7.3`, `v7`);
  - Vector PDF figure generator, numerical provenance & font-embedding audit scripts, cleanroom reproduction script, and 6-page `IEEEtran` manuscript (`paper/icc_globecom_maintrack/`);
  - Top-level English `README.md` with 5-step (`10`-command) out-of-the-box reproduction instructions.

Enforces two mandatory verification gates on every build:
  1. **Deep Double-Blind Hygiene Scan**: Scans every archived file AND every decompressed `zlib` stream inside `.pdf`
     files to assert zero leakage of usernames, hostnames, IP addresses, or Git repository URLs;
  2. **Out-of-the-Box Standalone Execution Self-Test**: Extracts the built `.zip` into an isolated empty temporary
     directory and executes all 10 `README.md` commands (`generate_icc_paper_figures_v9_1_pdf.py`,
     `audit_v9_1_cert19.py`, `audit_v9_1_rep20.py`, `audit_v9_1_ext_lyap_cppo.py`, `audit_v9_1_dev64_diag.py`,
     `verify_paper_numbers_v9_1.py`, `verify_paper_numbers.py`, `test_v9_1_predvq_dev.py`,
     `test_v9_1_ext_lyap_cppo.py`, and `verify_cleanroom_v9_1_cert19.py`) to guarantee
     zero `ModuleNotFoundError` or missing-file failures for reviewers.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import List, Optional
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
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

ANON_README = """# Double-Blind Review Artifact: PredVQ-RL for Mixed-Flow Uplink Scheduling

This standalone anonymized repository accompanies the IEEE conference submission:
**"Toward 6G-TSN: Predictive Virtual-Queue Guided Constrained RL for Mixed-Flow Uplink Scheduling"**.

## Contents

- `r20_6g_tsn/std_rl/c_kernel/`:
  - `predvq_native_kernel_v9.h`, `predvq_native_kernel_v9.c`: 2,160-byte static-context, zero-malloc ISO C99 inference kernel (`-std=c99 -O3 -fno-fast-math`).
  - `indep_nr_tsn_stack_sim_v9_1.cpp`, `indep_nr_tsn_stack_sim_v9_1_ext.cpp`: Standalone C++17 6-subband LDPC BG2 EESM + 5-bit Short-BSR + 8-HARQ + IEEE 802.1Qbv simulators (5-arm locked baseline + 6-arm extension adding `Lyap-CPPO-PID`, `0/288` snapshot parity).
- `r20_6g_tsn/hetero_vq/`, `r20_6g_tsn/std_rl/`, & `r20_6g_tsn/research/`:
  - Complete Python discrete-time 5G-Advanced TDD / IEEE 802.1Qbv environment, multi-TB causal HARQ-TAS survival model, risk-conditioned `PredVQ-RL` CPPO-PID trainer, baselines, and evaluation suites.
- `r20_6g_tsn/artifacts/`:
  - `v9_1_predvq_cert19_final_20261208/`: Pre-registered blind confirmation protocol (`PROTOCOL_CERT19_LOCKED.md`), 104-episode 10-seed summary (`summary_v9_1_cert19.json`), 16-episode cleanroom reference (`v9_1_cert19_cleanroom_16ep_ref.json`), receipts, and SHA-256 lock manifest.
  - `v9_1_rep20_replication_20261208/`: Post-primary zero-edit disjoint-episode replication protocol (`PROTOCOL_REP20_LOCKED.md`), disjoint 104-episode 10-seed summary (`summary_v9_1_rep20.json`, 5/5 pre-registered Holm $m=5$ including `Linear-46`), one-shot receipt, and SHA-256 lock manifest.
  - `v9_1_predvq_dev104_20261208/`: Frozen 10-seed multi-timing and main 16-UE weight checkpoints, locked dev protocol/summary, and C99 kernel latency benchmark summary.
  - `v9_1_redteam_fortification_20261208/`: Development-set (`N = 64`, 10 seeds) groupwise `+-20%` 16-constant (8 thresholds, 8 gains) perturbation sensitivity (with same-set comparators) and `2x2` VQ-scoring vs. VQ-LA attribution.
  - `v9_1_dev64_oat_cpp_diag_20261209/`: Development-set (`N = 64`, 10 seeds) 32-arm individual One-At-a-Time (OAT) `+-20%` 16-constant sensitivity and 2-factor telescopic factorial root-cause decomposition of the Python-vs-C++17 `EESM-BLER20` stack-mechanics gap and ranking reversal.
  - `v9_1_ext_lyap_cppo_20261209/`: Supplementary adapted centralized constrained-RL baseline (`Lyap-CPPO-PID`, adapted from Bi et al. 2021 + Stooke et al. 2020; 293 active weights, `0.00%` override, equal VQ-LA/TSCAI shell and `355.2k` 10-seed budget) pre-registered protocol (`PROTOCOL_EXT_LYAP_CPPO_LOCKED.md`), 10-seed weights, dev summary, read-only primary + replication blind summary (`summary_v9_1_ext_lyap_cppo_blind.json`, `0/288` 6-arm C++17 parity), receipt, and SHA-256 lock manifest.
- `paper/icc_globecom_maintrack/`:
  - 6-page `IEEEtran` LaTeX source (`main.tex`), bibliography (`references.bib`), pure-vector figures (`figures/*.pdf`), and compiled `main.pdf`.
- `tools/`:
  - `generate_icc_paper_figures_v9_1_pdf.py`: Regenerates all three vector PDF figures directly from locked JSON summaries with automated bounding-box collision checks.
  - `verify_paper_numbers_v9_1.py`: Verifies `v9.1` SHA-256 locks, numerical provenance, table-bolding integrity, embedded IEEE Times fonts, citations/DOIs, and exact 6-page PDF compliance.
  - `verify_cleanroom_v9_1_cert19.py`: Compiles the ISO C99 kernel in an isolated temporary directory and reproduces 16 blind episodes from frozen weights (`max_abs_deviation = 0.0`, C99 vs. Python bit-identical).

## Out-of-the-Box Verification Commands (Python 3.10+ Standard Library Only)

All commands below run out-of-the-box with Python 3.10+ standard library only (zero third-party pip packages).
When `gcc`/`g++` (or `clang`/`clang++`) is available on `PATH`, Commands 3 and 4 also compile and bit-verify the
native ISO C99 kernel and standalone C++17 simulator; on machines without a C/C++ compiler, they verify the
pure-Python 16-episode blind reproduction (`max_abs_deviation = 0.0`) and print a clear toolchain notice.

```bash
# 1. Regenerate all three vector PDF figures directly from locked JSON summaries
python3 tools/generate_icc_paper_figures_v9_1_pdf.py

# 2. Verify primary blind set, disjoint-episode replication, adapted centralized Lyap-CPPO-PID, and DEV64 OAT/C++17 diagnostic SHA-256 locks
python3 tools/audit_v9_1_cert19.py
python3 tools/audit_v9_1_rep20.py
python3 tools/audit_v9_1_ext_lyap_cppo.py
python3 tools/audit_v9_1_dev64_diag.py

# 3. Audit all manuscript percentages/pp, JSON anchors, table bolding, Times font embedding, citations/DOIs, and 6-page PDF budget
python3 tools/verify_paper_numbers_v9_1.py

# 4. Run unit & smoke tests (includes native C99 bit-identity & 0/288 6-arm C++17 snapshot parity when gcc/g++ are on PATH)
python3 r20_6g_tsn/tests/test_v9_1_predvq_dev.py
python3 r20_6g_tsn/tests/test_v9_1_ext_lyap_cppo.py

# 5. Run 16-episode blind reproduction (compiles & verifies C99 bit-identity if gcc/clang is on PATH, else pure-Python)
python3 tools/verify_cleanroom_v9_1_cert19.py
```
"""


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


def _self_test_extracted_zip(zip_path: Path) -> List[str]:
    """Unzip into an isolated empty directory and execute all README commands out-of-the-box."""
    ran: List[str] = []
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
            [sys.executable, "tools/verify_paper_numbers_v9_1.py"],
            [sys.executable, "tools/verify_paper_numbers.py"],
            [sys.executable, "r20_6g_tsn/tests/test_v9_1_predvq_dev.py"],
            [sys.executable, "r20_6g_tsn/tests/test_v9_1_ext_lyap_cppo.py"],
            [sys.executable, "tools/verify_cleanroom_v9_1_cert19.py"],
        ]
        for cmd in cmds:
            proc = subprocess.run(cmd, cwd=td_path, capture_output=True, text=True)
            if proc.returncode != 0:
                raise AssertionError(
                    f"Standalone anonymous archive self-test FAILED on {' '.join(cmd)}:\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            ran.append(cmd[-1])
    return ran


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

    ran_cmds = _self_test_extracted_zip(out_zip) if run_selftest else []
    size_mb = round(out_zip.stat().st_size / (1024.0 * 1024.0), 2)
    print(
        f"ANONYMOUS ARTIFACT PACKAGE VERIFIED: {out_zip.as_posix()} | files={n_written} | "
        f"size={size_mb} MB | leaks=0 | selftest_passed={len(ran_cmds)} ({', '.join(ran_cmds)})"
    )
    return {
        "zip_path": out_zip.as_posix(),
        "n_files": n_written,
        "size_mb": size_mb,
        "leaks": 0,
        "selftest_commands": ran_cmds,
    }


if __name__ == "__main__":
    build_and_verify_anonymous_zip()
