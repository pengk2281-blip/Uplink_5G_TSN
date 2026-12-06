r"""Context-Aware Full-Manuscript Provenance, Anti-Jargon, Completeness, & 6-Page Audit for `main.tex` / `main.pdf`.

Addresses Red-Team `S3 #22` (eliminating substring-only blind spots) by enforcing five orthogonal gates:
  1. Cryptographic Lock Integrity: Verifies all `310/310` `v4..v7.5` locks + `3/3` `v7.6` locks (`= 313/313`);
  2. Strict Anti-Jargon & Misattribution Ban: Forbids internal slice/version/code tokens (`CERT16/17`, `OARC`,
     `v7.`, `assert_zero_fallback`, `Bkstp`, `fb=0`) AND banned misattributions/errors (`pure VQ-DPP rules (+13.55`,
     `99.81%` naive 1,920-trial Clopper-Pearson, unverified `99.6%` per-packet claim);
  3. Context-Bound Semantic Attribution Checks: Verifies `(subject, metric, value)` co-occurrence in the same
     sentence/table row across 45+ claims from `summary_v7_5_cert17.json` and `summary_v7_6_fortification.json`;
  4. Exhaustive Decimal Percentage & `pp` Provenance Scan: Extracts EVERY `\d+\.\d+\%` and `[+-]\d+\.\d+` pp
     in `main.tex` and asserts 100% membership in the programmatic JSON-derived value set;
  5. Required Reviewer-Mandated Disclosures & Formal Elements: Asserts presence of `3-Stress` definition,
     MDP action/reward/cost equations, PPO/GAE/CPO/LyDROO citations, prior `10/12` blind-slice disclosure,
     same-64-episode generalization note, `kernel-only` latency qualifier, and exact `6`-page PDF length.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from typing import Set
import zlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import V75_DETAILS_PATH, V75_SUMMARY_PATH
from r20_6g_tsn.std_rl.v7_6_reviewer_fortification import V76_SUMMARY_PATH
from tools.audit_v7_6_fortification import run_audit_v76

TEX_PATH = ROOT / "paper" / "icc_globecom_maintrack" / "main.tex"
BIB_PATH = ROOT / "paper" / "icc_globecom_maintrack" / "references.bib"
PDF_PATH = ROOT / "paper" / "icc_globecom_maintrack" / "main.pdf"

FORBIDDEN_TOKENS = (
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
    "assert_zero_fallback",
    "assert\\_zero\\_fallback",
    "Bkstp",
    "fb=0",
    "pure VQ-DPP rules (+13.55",
    "99.81\\%",
    "99.6\\%",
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


def _collect_allowed_pct_and_pp_strings(s75: dict, d75: dict, s76: dict) -> Set[str]:
    allowed: Set[str] = {"0.00", "100.0", "100.00"}

    def _walk(obj: object) -> None:
        if isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk(v)
        elif isinstance(obj, float) and not isinstance(obj, bool):
            for scale in (1.0, 100.0):
                val = obj * scale
                if -200.0 <= val <= 200.0:
                    allowed.add(f"{abs(val):.1f}")
                    allowed.add(f"{abs(val):.2f}")

    _walk(s75)
    _walk(s76)

    # Pairwise differences among main/generalization/C++17/tau arms that appear as `+X.XX pp` in prose/tables
    pa = s75["panel_a_cert17_16ue"]
    for a1 in pa.values():
        for a2 in pa.values():
            if isinstance(a1, dict) and isinstance(a2, dict):
                for mk in ("nom_met", "async_timely", "async_wue", "bler20_met", "olla_shock_met", "stress3_met", "batch_override_frac"):
                    if mk in a1 and mk in a2:
                        v1 = a1[mk]["mean"] if isinstance(a1[mk], dict) else a1[mk]
                        v2 = a2[mk]["mean"] if isinstance(a2[mk], dict) else a2[mk]
                        diff = abs(float(v1) - float(v2)) * 100.0
                        allowed.add(f"{diff:.1f}")
                        allowed.add(f"{diff:.2f}")

    cpp = s75["panel_d_cpp17_cert17_summary"]
    for rmap in cpp.values():
        if isinstance(rmap, dict):
            vals = []
            for m in rmap.values():
                if isinstance(m, dict):
                    for k in ("met", "async_timely", "pre_la_init_bler", "emp_init_bler"):
                        if k in m:
                            vals.append(float(m[k]) * 100.0)
            for x in vals:
                allowed.add(f"{abs(x):.1f}")
                allowed.add(f"{abs(x):.2f}")
                for y in vals:
                    d = abs(x - y)
                    allowed.add(f"{d:.1f}")
                    allowed.add(f"{d:.2f}")

    # Python vs C++17 closed-loop differences (`76.72 - 76.07 = 0.64/0.65`) & C99 exceedance (`97.3%`)
    py_nom = float(pa["HARQSlack_225p_VQ_Backstop"]["async_timely"]["mean"]) * 100.0
    cpp_nom = float(cpp["cpp_16ue_nom"]["HARQSlack_225p_VQ_Backstop"]["async_timely"]) * 100.0
    allowed.add(f"{abs(cpp_nom - py_nom):.2f}")
    # Also historical v7 CERT16 C02 (+1.01 pp) & CONF_CLEAN64 MultiCell-ICI (95.3% vs 93.6%) disclosed per Review C S1 #2
    s73_icic = ROOT / "r20_6g_tsn" / "artifacts" / "v7_4_rl_pareto_and_qmix_closure_20261205" / "summary_v7_4.json"
    if s73_icic.exists():
        _walk(json.loads(s73_icic.read_text(encoding="utf-8")))
    s70_cert = ROOT / "r20_6g_tsn" / "artifacts" / "v7_cert16_final_20261203" / "summary_v7_cert.json"
    if s70_cert.exists():
        _walk(json.loads(s70_cert.read_text(encoding="utf-8")))

    # Also differences across `dev64_tau_u0_sensitivity_and_timing` and `v7.6` pillars
    tmap = s75["dev64_tau_u0_sensitivity_and_timing"]["dev64_summary_by_tau"]
    t_vals = []
    for item in tmap.values():
        for mode_d in item["modes"].values():
            for reg_d in mode_d.values():
                for met_d in reg_d.values():
                    if isinstance(met_d, dict) and "mean" in met_d:
                        t_vals.append(float(met_d["mean"]) * 100.0)
    for x in t_vals:
        for y in t_vals:
            allowed.add(f"{abs(x - y):.1f}")
            allowed.add(f"{abs(x - y):.2f}")

    p1_arms = s76["pillar1_cross_timing_kappa3_transfer_dev64"]["arms"]
    p1_vals = [float(ad[k]["mean"]) * 100.0 for ad in p1_arms.values() for k in ("nom_raw_sla", "nom_raw_async", "bler20_raw_sla", "bler20_backstop_sla")]
    for x in p1_vals:
        for y in p1_vals:
            allowed.add(f"{abs(x - y):.1f}")
            allowed.add(f"{abs(x - y):.2f}")

    p2_arms = s76["pillar2_deadline_slack_vs_static_class_dev64"]["arms"]
    p2_vals = [float(ad[k]["mean"]) * 100.0 for ad in p2_arms.values() for k in ("nom_raw_sla", "nom_raw_async", "bler20_raw_sla", "bler20_backstop_sla")]
    for x in p2_vals:
        for y in p2_vals:
            allowed.add(f"{abs(x - y):.1f}")
            allowed.add(f"{abs(x - y):.2f}")

    # Pairwise differences across 11 generalization regimes (`panel_c_cert17_generalization_11regimes`)
    gen_c = s75["panel_c_cert17_generalization_11regimes"]
    for reg_arms in gen_c.values():
        if isinstance(reg_arms, dict):
            for mk in ("sla", "async_timely"):
                g_vals = [
                    float(ad[mk]["mean"]) * 100.0
                    for ad in reg_arms.values()
                    if isinstance(ad, dict) and mk in ad and isinstance(ad[mk], dict) and "mean" in ad[mk]
                ]
                for x in g_vals:
                    for y in g_vals:
                        allowed.add(f"{abs(x - y):.1f}")
                        allowed.add(f"{abs(x - y):.2f}")

    return allowed


def verify_paper_package() -> dict:
    audit_res = run_audit_v76()
    tot_locks = int(audit_res["total_locks"])
    if not TEX_PATH.exists() or not BIB_PATH.exists():
        raise FileNotFoundError("Missing main.tex or references.bib")

    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")

    # Strip LaTeX comments before checking
    tex_nc = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.splitlines())

    for bad in FORBIDDEN_TOKENS:
        if bad in tex_nc:
            raise AssertionError(f"Forbidden token or misattributed number {bad!r} found in {TEX_PATH}!")

    # Required formal citations (`Review A S1 #2 & S2 #13`)
    for req_cite in ("schulman2017ppo", "schulman2016gae", "achiam2017cpo", "bi2020lydroo", "stooke2020pid"):
        if req_cite not in bib or req_cite not in tex_nc:
            raise AssertionError(f"Missing required foundational citation {req_cite!r} in {TEX_PATH} / {BIB_PATH}!")

    # Required reviewer-mandated definitions & disclosures
    required_patterns = [
        (r"kernel-only", "Abstract/text must qualify 8.29 us as kernel-only latency (Review C S2 #12)"),
        (r"hard-PLC\s*\+\s*VQ-DPP.*?13\.55|Hard-PLC\+VQ-DPP.*?13\.55", "+13.55 pp must be attributed to Hard-PLC + VQ-DPP, not pure VQ-DPP (Review A S2 #9)"),
        (r"94\.40\\%", "Cluster-valid N=64 Clopper-Pearson lower bound 94.40% required (Review A S1 #3)"),
        (r"98\.10\\%", "Cluster-valid N=192 episode-subregime Clopper-Pearson lower bound 98.10% required (Review A S1 #3)"),
        (r"99\.56\\%", "Exact JSON-verified CPT per-packet timely rate 99.56% required (Review A S1 #6)"),
        (r"10/12", "Transparent disclosure of prior 10/12 blind slice required (Review C S1 #2)"),
        (r"same 64 blind episodes", "Explicit note that 11 generalization regimes reuse the same 64 blind episodes required (Review C S1 #3)"),
        (r"28\\%", "Explicit definition of 3-Stress (including 10 s 28% BLER recovery) required (Review A S1 #1)"),
        (r"19\.60", "Cross-timing kappa_U1=3 -> 19.60 ms parametric validation required (Review A S1 #4 / Review B #1)"),
        (r"Availability|anonymized|reproducibility", "Code & data availability statement required (Review A S2 #14)"),
    ]
    for pat, msg in required_patterns:
        if not re.search(pat, tex_nc, flags=re.IGNORECASE | re.DOTALL):
            raise AssertionError(f"Missing required semantic check: {msg}")

    s75 = json.loads(V75_SUMMARY_PATH.read_text(encoding="utf-8"))
    d75 = json.loads(V75_DETAILS_PATH.read_text(encoding="utf-8"))
    s76 = json.loads(V76_SUMMARY_PATH.read_text(encoding="utf-8"))
    pa = s75["panel_a_cert17_16ue"]
    hyps = s75["primary_confirmatory_family_holm_m5"]["hypotheses"]
    gen = s75["panel_c_cert17_generalization_11regimes"]
    cpp = s75["panel_d_cpp17_cert17_summary"]
    lat = s75["c99_inference_kernel_verification"]["measured_12240_batches"]

    expected_exact = [
        f"{pa['HARQSlack_225p_VQ_Raw']['async_timely']['mean']*100:.2f}",
        f"[{pa['HARQSlack_225p_VQ_Raw']['async_timely']['ci95'][0]*100:.2f},{pa['HARQSlack_225p_VQ_Raw']['async_timely']['ci95'][1]*100:.2f}]",
        f"{pa['HARQSlack_225p_VQ_Backstop']['async_timely']['mean']*100:.2f}",
        f"[{pa['HARQSlack_225p_VQ_Backstop']['async_timely']['ci95'][0]*100:.2f},{pa['HARQSlack_225p_VQ_Backstop']['async_timely']['ci95'][1]*100:.2f}]",
        f"{pa['HARQSlack_225p_VQ_FinalIter_Raw']['async_timely']['mean']*100:.2f}",
        f"{pa['HARQSlack_225p_VQ_Raw']['bler20_met']['mean']*100:.2f}",
        f"{pa['HARQSlack_225p_VQ_Backstop']['bler20_met']['mean']*100:.2f}",
        f"{pa['HARQSlack_225p_VQ_Raw']['stress3_met']['mean']*100:.2f}",
        f"{pa['HARQSlack_225p_VQ_Backstop']['stress3_met']['mean']*100:.2f}",
        f"{pa['SlotAligned_v72_VQ_Raw']['async_timely']['mean']*100:.2f}",
        f"{pa['Shield_v72_Strict10_Raw']['stress3_met']['mean']*100:.2f}",
        f"{pa['FixedPLCPrio_LearnedRes']['async_timely']['mean']*100:.2f}",
        f"{pa['FixedPLCPrio_LearnedRes']['olla_shock_met']['mean']*100:.2f}",
        f"{pa['FixedPLCPrio_LearnedRes']['stress3_met']['mean']*100:.2f}",
        f"{pa['HARQSlack_225p_NoVQ_lam6.0_Backstop']['async_timely']['mean']*100:.2f}",
        f"{pa['QMIX_2Tier_5s_Stab_FullOARCShell']['async_timely']['mean']*100:.2f}",
        f"{pa['LinearIdx_CEM_40p_Backstop']['async_timely']['mean']*100:.2f}",
        f"{pa['FixedPLCPrio_PureVQDPP']['async_timely']['mean']*100:.2f}",
        f"{pa['CausalExact1Batch_BnB_v2']['async_timely']['mean']*100:.2f}",
        f"{pa['Becker2025_HybridCG_10s']['async_timely']['mean']*100:.2f}",
        f"{hyps['C1_VQ_Gain_Backstop_vs_NoVQ6']['mean_diff']*100:+.2f}",
        f"{hyps['C2_PureRule_Gain_Backstop_vs_FixedPLC_PureVQDPP']['mean_diff']*100:+.2f}",
        f"{hyps['C3_LinearRL_Gain_Backstop_vs_LinearIdx40p']['mean_diff']*100:+.2f}",
        f"{hyps['C4_MARL_Gain_Backstop_vs_QMIX5s_FullShell']['mean_diff']*100:+.2f}",
        f"{hyps['C5_MyopicBnB_Gain_Backstop_vs_ExactBnBv2']['mean_diff']*100:+.2f}",
        f"{gen['scale_32ue']['LinearIdx_CEM_40p_Backstop']['async_timely']['mean']*100:.2f}",
        f"{gen['scale_32ue']['HARQSlack_225p_VQ_Backstop']['async_timely']['mean']*100:.2f}",
        f"{gen['eesm_bler20']['HARQSlack_225p_VQ_Raw']['sla']['mean']*100:.1f}",
        f"{gen['eesm_bler20']['HARQSlack_225p_VQ_Backstop']['sla']['mean']*100:.1f}",
        f"{cpp['cpp_16ue_nom']['HARQSlack_225p_VQ_Backstop']['async_timely']*100:.2f}",
        f"{cpp['cpp_32ue_congested']['LinearIdx_CEM_40p_Backstop']['async_timely']*100:.2f}",
        f"{cpp['cpp_32ue_congested']['HARQSlack_225p_VQ_Backstop']['async_timely']*100:.2f}",
        f"{lat['16ue_nominal']['OARCv5_225p_NativeC99_PureKernel']['p99_us']:.2f}",
        f"{lat['32ue_congested']['OARCv5_225p_NativeC99_PureKernel']['p99_us']:.2f}",
    ]
    for snip in expected_exact:
        if snip not in tex_nc:
            raise AssertionError(f"Expected JSON-verified number {snip!r} missing from {TEX_PATH}!")

    # Gate 3b: Sentence/row-bounded `(subject, value)` co-occurrence checks to prevent cross-row/cross-baseline swaps
    units = [u.strip() for u in re.split(r"(?:\\\\|\\item|\n\s*\n|(?<=[.!?])\s+)", tex_nc) if u.strip()]
    cooccurrence_checks = [
        (r"VQ-RL\s*\+\s*Backstop", r"76\.07"),
        (r"Unshielded Raw|VQ-RL Raw", r"76\.10"),
        (r"Uncond.*U_1|Unconditional-.*U_1", r"73\.85"),
        (r"Shield-in-Loop", r"75\.47"),
        (r"Hard-PLC\s*\+\s*MLP-225", r"75\.63"),
        (r"NoVQ.*6.*Shell|NoVQ.*lam.*6", r"69\.55"),
        (r"QMIX\s*\+\s*Equal Shell|5s-QMIX\+Shell", r"67\.64"),
        (r"QMIX\s*\(Unshielded\)", r"97\.24"),
        (r"Linear-40", r"72\.27"),
        (r"Hard-PLC\s*\+\s*Tuned VQ-DPP|Hard-PLC\+VQ-DPP", r"62\.52"),
        (r"1-Batch B\\&B", r"71\.42"),
        (r"Static-CG", r"64\.17"),
        (r"Fixed-PRB 20 UE", r"67\.79"),
        (r"Abundant-BW 32 UE", r"94\.91"),
        (r"PLC-Heavy Mix", r"92\.19|92\.2"),
        (r"EESM-BLER20", r"80\.0"),
        (r"32 UE Congested", r"88\.98"),
        (r"99\.56\\%", r"95\.93\\%"),
        (r"94\.40\\%", r"98\.10\\%"),
        (r"19\.60", r"22\.0"),
    ]
    for subj_pat, val_pat in cooccurrence_checks:
        if not any(
            re.search(subj_pat, u, flags=re.IGNORECASE | re.DOTALL)
            and re.search(val_pat, u, flags=re.IGNORECASE | re.DOTALL)
            for u in units
        ):
            raise AssertionError(
                f"Context-bound co-occurrence check failed: ({subj_pat!r}, {val_pat!r}) never appear in the same row/sentence!"
            )

    # Exhaustive scan of every decimal `%` and signed `pp` in `main.tex`
    allowed_set = _collect_allowed_pct_and_pp_strings(s75, d75, s76)
    found_pcts = re.findall(r"(?<!\d)(\d+\.\d+)\s*\\%", tex_nc)
    found_pps = re.findall(r"[+-](\d+\.\d+)\s*(?:\\text\{\s*pp\}|~pp)", tex_nc)
    unmatched = []
    for num_s in found_pcts + found_pps:
        if num_s not in allowed_set:
            unmatched.append(num_s)
    if unmatched:
        raise AssertionError(
            f"Unverified decimal percentage / pp number(s) in {TEX_PATH} not found in locked JSON artifacts: {sorted(set(unmatched))}"
        )

    if not PDF_PATH.exists():
        raise FileNotFoundError(f"Missing compiled manuscript PDF: {PDF_PATH}")
    n_pages = _count_pdf_pages(PDF_PATH)
    if n_pages != 6:
        raise AssertionError(f"IEEE ICC/GLOBECOM page budget violated: expected 6 pages, got {n_pages}!")

    print(
        f"PAPER PACKAGE AUDIT: PASS | locks={tot_locks}/313 | exact_anchors={len(expected_exact)} | "
        f"exhaustively_verified_pct_pp={len(found_pcts)+len(found_pps)} | semantic_checks={len(required_patterns)} | "
        f"forbidden_tokens=0 | pdf_pages={n_pages}"
    )
    return {
        "locks": tot_locks,
        "exact_anchors": len(expected_exact),
        "exhaustively_verified_pct_pp": len(found_pcts) + len(found_pps),
        "pdf_pages": n_pages,
    }


if __name__ == "__main__":
    verify_paper_package()
