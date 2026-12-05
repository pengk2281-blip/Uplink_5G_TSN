"""Automated Integrity, Anti-Jargon, Numerical Provenance, & 6-Page Limit Audit for `main.tex` / `main.pdf`.

Verifies:
  1. All `310/310` SHA-256 locks across `v4..v7.5` remain untouched;
  2. `paper/icc_globecom_maintrack/main.tex` contains ZERO internal project/slice/hash jargon
     (`CERT16`, `CERT17`, `OARC`, `v7.`, `v7_`, `CONF_CLEAN64`, `DEV64`, `SHA-256`, `boot deg.`);
  3. Every headline metric, 95% CI, Holm difference, boundary counter-example, C++17 metric,
     and C99 kernel number in `main.tex` matches `summary_v7_5_cert17.json` to exact rounded precision;
  4. `paper/icc_globecom_maintrack/main.pdf` exists and has strictly `6` pages (`IEEEtran` conference limit).
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import V75_SUMMARY_PATH
from tools.audit_v7_5_cert17 import run_audit_v75

TEX_PATH = ROOT / "paper" / "icc_globecom_maintrack" / "main.tex"
BIB_PATH = ROOT / "paper" / "icc_globecom_maintrack" / "references.bib"
PDF_PATH = ROOT / "paper" / "icc_globecom_maintrack" / "main.pdf"

FORBIDDEN_INTERNAL_TOKENS = (
    "CERT16",
    "CERT17",
    "CONF_CLEAN64",
    "DEV_HELD64",
    "HELD_CONF64",
    "DEV64",
    "OARC",
    "v7.",
    "v7_",
    "SHA-256",
    "boot deg.",
    "0 slips",
)


def _count_pdf_pages(pdf_path: Path) -> int:
    data = pdf_path.read_bytes()
    if not data.startswith(b"%PDF-"):
        raise AssertionError(f"Invalid PDF header in {pdf_path}")
    blobs = [data]
    for m in re.finditer(rb"/Length\s+(\d+)[^>]*?>>\s*stream(?:\r\n|\n)", data):
        slen = int(m.group(1))
        start = m.end()
        try:
            blobs.append(zlib.decompress(data[start : start + slen]))
        except zlib.error:
            pass
    merged = b"\n".join(blobs)
    return len(re.findall(rb"/Type\s*/Page(?![a-zA-Z])", merged))


def verify_paper_package() -> dict:
    audit_res = run_audit_v75()
    tot_locks = int(audit_res["prior_locks"]) + int(audit_res["v75_locks"])
    if not TEX_PATH.exists() or not BIB_PATH.exists():
        raise FileNotFoundError("Missing main.tex or references.bib")

    tex = TEX_PATH.read_text(encoding="utf-8")
    for bad in FORBIDDEN_INTERNAL_TOKENS:
        if bad in tex:
            raise AssertionError(f"Forbidden internal token {bad!r} found in {TEX_PATH}!")

    s = json.loads(V75_SUMMARY_PATH.read_text(encoding="utf-8"))
    pa = s["panel_a_cert17_16ue"]
    hyps = s["primary_confirmatory_family_holm_m5"]["hypotheses"]
    gen = s["panel_c_cert17_generalization_11regimes"]
    cpp = s["panel_d_cpp17_cert17_summary"]
    lat = s["c99_inference_kernel_verification"]["measured_12240_batches"]

    expected_Snippets = [
        # Main proposed Raw & Backstop + FinalIter
        f"{pa['HARQSlack_225p_VQ_Raw']['async_timely']['mean']*100:.2f}",
        f"[{pa['HARQSlack_225p_VQ_Raw']['async_timely']['ci95'][0]*100:.2f},{pa['HARQSlack_225p_VQ_Raw']['async_timely']['ci95'][1]*100:.2f}]",
        f"{pa['HARQSlack_225p_VQ_Backstop']['async_timely']['mean']*100:.2f}",
        f"[{pa['HARQSlack_225p_VQ_Backstop']['async_timely']['ci95'][0]*100:.2f},{pa['HARQSlack_225p_VQ_Backstop']['async_timely']['ci95'][1]*100:.2f}]",
        f"{pa['HARQSlack_225p_VQ_FinalIter_Raw']['async_timely']['mean']*100:.2f}",
        f"{pa['HARQSlack_225p_VQ_Raw']['bler20_met']['mean']*100:.2f}",
        f"{pa['HARQSlack_225p_VQ_Backstop']['bler20_met']['mean']*100:.2f}",
        f"{pa['HARQSlack_225p_VQ_Raw']['stress3_met']['mean']*100:.2f}",
        f"{pa['HARQSlack_225p_VQ_Backstop']['stress3_met']['mean']*100:.2f}",
        # Ablations & Baselines in Table I
        f"{pa['SlotAligned_v72_VQ_Raw']['async_timely']['mean']*100:.2f}",
        f"{pa['Shield_v72_Strict10_Raw']['stress3_met']['mean']*100:.2f}",
        f"{pa['Shield_v72_Strict10_Backstop']['batch_override_frac']*100:.2f}",
        f"{pa['FixedPLCPrio_LearnedRes']['async_timely']['mean']*100:.2f}",
        f"{pa['FixedPLCPrio_LearnedRes']['olla_shock_met']['mean']*100:.2f}",
        f"{pa['FixedPLCPrio_LearnedRes']['stress3_met']['mean']*100:.2f}",
        f"{pa['HARQSlack_225p_NoVQ_lam6.0_Backstop']['async_timely']['mean']*100:.2f}",
        f"{pa['HARQSlack_225p_NoVQ_lam6.0_Backstop']['stress3_met']['mean']*100:.2f}",
        f"{pa['QMIX_2Tier_5s_Stab_FullOARCShell']['async_timely']['mean']*100:.2f}",
        f"{pa['LinearIdx_CEM_40p_Backstop']['async_timely']['mean']*100:.2f}",
        f"{pa['FixedPLCPrio_PureVQDPP']['async_timely']['mean']*100:.2f}",
        f"{pa['CausalExact1Batch_BnB_v2']['async_timely']['mean']*100:.2f}",
        f"{pa['Becker2025_HybridCG_10s']['async_timely']['mean']*100:.2f}",
        # Confirmatory m=5 differences
        f"{hyps['C1_VQ_Gain_Backstop_vs_NoVQ6']['mean_diff']*100:+.2f}",
        f"{hyps['C2_PureRule_Gain_Backstop_vs_FixedPLC_PureVQDPP']['mean_diff']*100:+.2f}",
        f"{hyps['C3_LinearRL_Gain_Backstop_vs_LinearIdx40p']['mean_diff']*100:+.2f}",
        f"{hyps['C4_MARL_Gain_Backstop_vs_QMIX5s_FullShell']['mean_diff']*100:+.2f}",
        f"{hyps['C5_MyopicBnB_Gain_Backstop_vs_ExactBnBv2']['mean_diff']*100:+.2f}",
        # Generalization & Explicit Counter-Examples (S0-2 / S1-B)
        f"{gen['scale_32ue']['LinearIdx_CEM_40p_Backstop']['async_timely']['mean']*100:.2f}",
        f"{gen['scale_32ue']['HARQSlack_225p_VQ_Backstop']['async_timely']['mean']*100:.2f}",
        f"{gen['eesm_bler20']['HARQSlack_225p_VQ_Raw']['sla']['mean']*100:.1f}",
        f"{gen['eesm_bler20']['HARQSlack_225p_VQ_Backstop']['sla']['mean']*100:.1f}",
        f"{cpp['cpp_16ue_nom']['HARQSlack_225p_VQ_Backstop']['async_timely']*100:.2f}",
        f"{cpp['cpp_32ue_congested']['LinearIdx_CEM_40p_Backstop']['async_timely']*100:.2f}",
        f"{cpp['cpp_32ue_congested']['HARQSlack_225p_VQ_Backstop']['async_timely']*100:.2f}",
        # C99 Inference Kernel
        f"{lat['16ue_nominal']['OARCv5_225p_NativeC99_PureKernel']['p99_us']:.2f}",
        f"{lat['32ue_congested']['OARCv5_225p_NativeC99_PureKernel']['p99_us']:.2f}",
    ]
    for snip in expected_Snippets:
        if snip not in tex:
            raise AssertionError(f"Expected JSON-verified number {snip!r} missing from {TEX_PATH}!")

    if not PDF_PATH.exists():
        raise FileNotFoundError(f"Missing compiled manuscript PDF: {PDF_PATH}")
    n_pages = _count_pdf_pages(PDF_PATH)
    if n_pages != 6:
        raise AssertionError(f"IEEE ICC/GLOBECOM page budget violated: expected 6 pages, got {n_pages}!")

    print(
        f"PAPER PACKAGE AUDIT: PASS | locks={tot_locks}/310 | "
        f"verified_numbers={len(expected_Snippets)} | forbidden_tokens=0 | pdf_pages={n_pages}"
    )
    return {
        "locks": tot_locks,
        "verified_numbers": len(expected_Snippets),
        "pdf_pages": n_pages,
    }


if __name__ == "__main__":
    verify_paper_package()
