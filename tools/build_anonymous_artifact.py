r"""Double-Blind Anonymized Submission Artifact Builder & Leak Scanner (`tools/build_anonymous_artifact.py`).

Packages a clean, standalone, zero-git-history double-blind review archive at:
  `dist/anonymous_predvq_rl_icc_globecom.zip`
containing:
  - ISO C99 inference kernel (`predvq_native_kernel_v9.{h,c}`) & standalone C++17 3GPP/802.1Qbv simulator (`indep_nr_tsn_stack_sim_v9_1.cpp`);
  - Python simulation/RL modules (`r20_6g_tsn/hetero_vq/*.py`, `r20_6g_tsn/std_rl/*.py`, `r20_6g_tsn/tests/test_v9_1_predvq_dev.py`);
  - Frozen 10-seed weights, pre-registered protocols, and locked blind/dev JSON summaries (`v9.1 CERT19`, `DEV64` fortification, `v8`, `v7.5`, `v7.4`, `v7.3`, `v7`);
  - Vector PDF figure generator, numerical provenance audit scripts, cleanroom reproduction script, and 6-page `IEEEtran` manuscript (`paper/icc_globecom_maintrack/`);
  - Top-level English `README.md` with 3-step reproduction instructions.

Enforces an automated **Double-Blind Hygiene Scan** across every archived file (including binary/PDF strings) to assert
zero leakage of local usernames, hostnames, IP addresses, or Git repository URLs.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import List
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT_ZIP = ROOT / "dist" / "anonymous_predvq_rl_icc_globecom.zip"

# Sensitive host/user/repo tokens that must NEVER appear inside the double-blind review zip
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

This anonymized repository accompanies the IEEE conference submission:
**"Toward 6G-TSN: Predictive Virtual-Queue Guided Constrained RL for Mixed-Flow Uplink Scheduling"**.

## Contents

- `r20_6g_tsn/std_rl/c_kernel/`:
  - `predvq_native_kernel_v9.h`, `predvq_native_kernel_v9.c`: 2,160-byte static-RAM, zero-malloc ISO C99 inference kernel (`-std=c99 -O3 -fno-fast-math`).
  - `indep_nr_tsn_stack_sim_v9_1.cpp`: Standalone C++17 6-subband LDPC BG2 EESM + 5-bit Short-BSR + 8-HARQ + IEEE 802.1Qbv simulator.
- `r20_6g_tsn/hetero_vq/` & `r20_6g_tsn/std_rl/`:
  - Python discrete-time 5G-Advanced TDD / IEEE 802.1Qbv environment, multi-TB causal HARQ-TAS survival model, risk-conditioned `PredVQ-RL` CPPO-PID trainer, baselines, and evaluation suites.
- `r20_6g_tsn/artifacts/`:
  - `v9_1_predvq_cert19_final_20261208/`: Pre-registered blind confirmation protocol (`PROTOCOL_CERT19_LOCKED.md`), 104-episode 10-seed summary (`summary_v9_1_cert19.json`), execution/cleanroom receipts, and SHA-256 lock manifest.
  - `v9_1_predvq_dev104_20261208/`: Frozen 10-seed Stage-1/Stage-2 weight checkpoints and C99 kernel latency benchmark summary.
  - `v9_1_redteam_fortification_20261208/`: Development-slice (`N = 64`, 10 seeds) `+-20%` 16-constant joint perturbation sensitivity (with same-slice comparators) and `2x2` VQ-scoring vs. VQ-LA attribution.
- `paper/icc_globecom_maintrack/`:
  - 6-page `IEEEtran` LaTeX source (`main.tex`), bibliography (`references.bib`), pure-vector figures (`figures/*.pdf`), and compiled `main.pdf`.
- `tools/`:
  - `verify_cleanroom_v9_1_cert19.py`: Compiles the ISO C99 kernel in an isolated temporary directory and reproduces 16 blind episodes from frozen weights (`max_abs_deviation = 0.0`, C99 vs. Python bit-identical).
  - `generate_icc_paper_figures_v9_1_pdf.py`: Regenerates all three vector PDF figures directly from the JSON summaries with automated bounding-box collision checks.
  - `verify_paper_numbers_v9_1.py`: Context-aware numerical provenance, table-bolding integrity, citation, and 6-page PDF verifier.

## Quick Verification Commands

```bash
# 1. Regenerate vector PDF figures directly from locked JSON summaries
python3 tools/generate_icc_paper_figures_v9_1_pdf.py

# 2. Run isolated cleanroom C99 compilation + bit-exact episode reproduction (requires gcc & Python 3.10+)
python3 tools/verify_cleanroom_v9_1_cert19.py

# 3. Run unit tests for contract-only features, risk observer, and PredVQ dynamics
pytest r20_6g_tsn/tests/test_v9_1_predvq_dev.py -v
```
"""


def _collect_artifact_paths() -> List[Path]:
    rels: List[Path] = []
    for sub in ("r20_6g_tsn/hetero_vq", "r20_6g_tsn/std_rl"):
        for p in sorted((ROOT / sub).glob("*.py")):
            rels.append(p.relative_to(ROOT))
    if (ROOT / "r20_6g_tsn/__init__.py").exists():
        rels.append(Path("r20_6g_tsn/__init__.py"))
    for p in sorted((ROOT / "r20_6g_tsn/std_rl/c_kernel").iterdir()):
        if p.suffix in (".h", ".c", ".cpp"):
            rels.append(p.relative_to(ROOT))
    for t_nm in ("r20_6g_tsn/tests/test_v9_1_predvq_dev.py", "r20_6g_tsn/tests/test_v8_predvq_closure.py"):
        if (ROOT / t_nm).exists():
            rels.append(Path(t_nm))
    for tool_nm in (
        "tools/generate_icc_paper_figures_pdf.py",
        "tools/generate_icc_paper_figures_v9_1_pdf.py",
        "tools/verify_cleanroom_v9_1_cert19.py",
        "tools/audit_v9_1_cert19.py",
        "tools/verify_paper_numbers_v9_1.py",
        "tools/verify_paper_numbers.py",
    ):
        if (ROOT / tool_nm).exists():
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
        "r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/v9_1_stage1_4timing_10seeds_dev64.json",
        "r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/v9_1_stage2_10seeds.json",
        "r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/v9_1_dev64_gate_and_latency_summary.json",
        "r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/summary_v9_1_dev104.json",
        "r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/V9_1_DEV104_SHA256_LOCK.json",
        "r20_6g_tsn/artifacts/v9_1_redteam_fortification_20261208/summary_v9_1_fortification_dev64.json",
        "r20_6g_tsn/artifacts/v9_1_redteam_fortification_20261208/V9_1_FORTIFICATION_SHA256_LOCK.json",
        "r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/summary_v8_cert18.json",
        "r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/v8_stage1_4timing_10seeds_dev64.json",
        "r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/v8_stage2_multiscale_10seeds.json",
        "r20_6g_tsn/artifacts/v7_5_cert17_final_20261205/summary_v7_5_cert17.json",
        "r20_6g_tsn/artifacts/v7_4_rl_pareto_and_qmix_closure_20261205/v74_qmix_5s_stabilized_10seeds_curves.json",
        "r20_6g_tsn/artifacts/v7_3_maintrack_surgical_closure_20261205/v73_becker_10seed_bundle.json",
        "r20_6g_tsn/artifacts/v7_audit_closed_dev64_20261203/v7_oarcv5_tuned_rules.json",
        "r20_6g_tsn/artifacts/v7_cert16_final_20261203/summary_v7_cert.json",
    )
    for rel_s in explicit_artifacts:
        if (ROOT / rel_s).exists():
            rels.append(Path(rel_s))
    return sorted(set(rels))


def build_and_verify_anonymous_zip(out_zip: Path = OUT_ZIP) -> dict:
    rels = _collect_artifact_paths()
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    leaks: List[str] = []

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("README.md", ANON_README)
        for rel_p in rels:
            raw = (ROOT / rel_p).read_bytes()
            if rel_p.name.endswith("LOCK.json"):
                raw = raw.replace(b"/home/lab401/app3/pkp/projects/Uplink_5G_TSN/", b"")
            for tok in SENSITIVE_TOKENS:
                if tok.lower() in raw.lower():
                    leaks.append(f"{rel_p.as_posix()} contains {tok.decode('ascii', errors='ignore')!r}")
            zf.writestr(rel_p.as_posix(), raw)

    if leaks:
        out_zip.unlink(missing_ok=True)
        raise AssertionError(f"Double-blind hygiene check FAILED — sensitive tokens detected:\n  " + "\n  ".join(leaks))

    size_mb = round(out_zip.stat().st_size / (1024.0 * 1024.0), 2)
    print(f"ANONYMOUS ARTIFACT PACKAGE VERIFIED: {out_zip.as_posix()} | files={len(rels)+1} | size={size_mb} MB | leaks=0")
    return {"zip_path": out_zip.as_posix(), "n_files": len(rels) + 1, "size_mb": size_mb, "leaks": 0}


if __name__ == "__main__":
    build_and_verify_anonymous_zip()
