r"""Context-Aware Full-Manuscript Provenance, Anti-Jargon, Completeness, & 6-Page Audit for `v8` `main.tex` / `main.pdf`.

Enforces five orthogonal verification gates across the entire `326/326` locked evidence chain:
  1. Cryptographic Lock Integrity: Calls `run_audit_v8()` verifying all `313/313` prior (`v4..v7.6`) locks +
     `13/13` `v8` `CERT18` locks (`= 326/326` SHA-256 locks);
  2. Strict Anti-Jargon & Misattribution Ban: Forbids internal slice/version/code tokens (`CERT16/17/18`, `DEV64`,
     `OARC`, `v7.`, `v8.`, `v8_`, `SHA-256`, `assert_zero_fallback`, `Bkstp`, `fb=0`, raw snake_case regime IDs,
     naive `99.81%` Clopper-Pearson);
  3. Foundational Citations & Mandatory Honest Disclosures: Verifies required citations (`huang2011delay`,
     `page1954cusum`, `3gpp_ts23501`, `schulman2017ppo`, `schulman2016gae`, `achiam2017cpo`, `bi2020lydroo`,
     `stooke2020pid`, `becker2026noms`, `rashid2018qmix`) and mandatory reviewer disclosures (honest `5/6` Holm
     with `H1` `p = 0.0602` & exact sign `3.14e-9`, prior `10/12` and `5/5` blind slices, same `104` blind episodes
     note, `kernel-only` latency qualifier, cluster-valid `96.52%`/`98.82%` Clopper-Pearson bounds, `-17.50 pp`
     stack-mechanics decomposition, C++17 `Exog. BLER20` & shielded baseline boundaries, and Availability statement);
  4. Exact JSON Anchors & Context-Bound `(subject, value)` Co-Occurrence Checks: Verifies 40+ formatted JSON metrics
     and 25+ sentence/row-bounded `(subject, value)` pairs directly from `summary_v8_cert18.json` and
     `v8_dev64_gate_and_latency_summary.json`;
  5. Exhaustive Decimal `%` & Signed `pp` Provenance Scan + Exact 6-Page PDF Assertion: Extracts EVERY `\d+\.\d+\%`
     and `[+-]\d+\.\d+` pp in `main.tex`, asserts 100% membership in the programmatic JSON-derived value set, and
     verifies `main.pdf` has strictly `6` pages.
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

from r20_6g_tsn.std_rl.v8_cert18_core_and_study import V8_DEV64_SUMMARY, V8_SUMMARY_PATH
from tools.audit_v8_predvq_cert18 import run_audit_v8

TEX_PATH = ROOT / "paper" / "icc_globecom_maintrack" / "main.tex"
BIB_PATH = ROOT / "paper" / "icc_globecom_maintrack" / "references.bib"
PDF_PATH = ROOT / "paper" / "icc_globecom_maintrack" / "main.pdf"

FORBIDDEN_TOKENS = (
    "CERT16",
    "CERT17",
    "CERT18",
    "CONF_CLEAN64",
    "DEV_HELD64",
    "HELD_CONF64",
    "DEV64",
    "OARC",
    "v7.",
    "v7_",
    "v8.",
    "v8_",
    "SHA-256",
    "boot deg.",
    "0 slips",
    "assert_zero_fallback",
    "assert\\_zero\\_fallback",
    "Bkstp",
    "fb=0",
    "cpp_16ue_",
    "cpp\\_16ue\\_",
    "eesm_nom",
    "eesm\\_nom",
    "mix_plc_heavy",
    "mix\\_plc\\_heavy",
    "99.81\\%",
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


def _collect_allowed_pct_and_pp_strings(s8: dict, dev8: dict) -> Set[str]:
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

    _walk(s8)
    _walk(dev8)

    # Panel A pairwise differences (`+X.XX pp`)
    pa = s8["panel_a_cert18_16ue"]
    for a1 in pa.values():
        for a2 in pa.values():
            if isinstance(a1, dict) and isinstance(a2, dict):
                for mk in (
                    "nom_met",
                    "async_timely",
                    "async_wue",
                    "bler20_met",
                    "olla_shock_met",
                    "recov10s_met",
                    "stress3_met",
                    "batch_override_frac",
                ):
                    if mk in a1 and mk in a2:
                        v1 = a1[mk]["mean"] if isinstance(a1[mk], dict) else a1[mk]
                        v2 = a2[mk]["mean"] if isinstance(a2[mk], dict) else a2[mk]
                        diff = abs(float(v1) - float(v2)) * 100.0
                        allowed.add(f"{diff:.1f}")
                        allowed.add(f"{diff:.2f}")

    # Panel B multi-timing pairwise differences
    pb = s8["panel_b_cert18_multi_timing_and_contract"]
    for cfg_d in pb.values():
        if isinstance(cfg_d, dict):
            for mk in ("nom_sla", "nom_async", "nom_wue", "bler20_sla", "bler20_async"):
                vals = [
                    float(ad[mk]["mean"]) * 100.0
                    for ad in cfg_d.values()
                    if isinstance(ad, dict) and mk in ad and isinstance(ad[mk], dict) and "mean" in ad[mk]
                ]
                for x in vals:
                    for y in vals:
                        allowed.add(f"{abs(x - y):.1f}")
                        allowed.add(f"{abs(x - y):.2f}")

    # Panel C 11-regime generalization pairwise differences
    pc = s8["panel_c_cert18_generalization_11regimes"]
    for reg_arms in pc.values():
        if isinstance(reg_arms, dict):
            for mk in ("sla", "async_timely"):
                vals = [
                    float(ad[mk]["mean"]) * 100.0
                    for ad in reg_arms.values()
                    if isinstance(ad, dict) and mk in ad and isinstance(ad[mk], dict) and "mean" in ad[mk]
                ]
                for x in vals:
                    for y in vals:
                        allowed.add(f"{abs(x - y):.1f}")
                        allowed.add(f"{abs(x - y):.2f}")

    # Panel D C++17 7-regime values & pairwise differences
    pd = s8["panel_d_cpp17_7regimes"]
    for rmap in pd.values():
        if isinstance(rmap, dict):
            for mk in ("met", "async_timely", "pre_la_init_bler", "emp_init_bler"):
                vals = [float(m[mk]) * 100.0 for m in rmap.values() if isinstance(m, dict) and mk in m]
                for x in vals:
                    allowed.add(f"{abs(x):.1f}")
                    allowed.add(f"{abs(x):.2f}")
                    for y in vals:
                        allowed.add(f"{abs(x - y):.1f}")
                        allowed.add(f"{abs(x - y):.2f}")

    # Python eager >500us exceedance percentages derived directly from `c99_kernel_latency` counts
    lat = dev8["c99_kernel_latency"]
    for sk in ("16ue_nominal", "32ue_congested"):
        pct_exc = 100.0 * float(lat[sk]["python_exceed_500us_count"]) / float(lat[sk]["n_batches"])
        allowed.add(f"{pct_exc:.1f}")
        allowed.add(f"{pct_exc:.2f}")

    # Historical disclosed prior 10/12 slice (`+1.01 pp` vs Linear) + QMIX 5s final curve (`67.4%`)
    s70_cert = ROOT / "r20_6g_tsn" / "artifacts" / "v7_cert16_final_20261203" / "summary_v7_cert.json"
    if s70_cert.exists():
        _walk(json.loads(s70_cert.read_text(encoding="utf-8")))
    s75_sum = ROOT / "r20_6g_tsn" / "artifacts" / "v7_5_cert17_final_20261205" / "summary_v7_5_cert17.json"
    if s75_sum.exists():
        _walk(json.loads(s75_sum.read_text(encoding="utf-8")))

    # Threshold constants explicitly appearing as `>= 1.0 pp` / `>= 0.25 pp` boundary ledger criteria
    allowed.update({"1.0", "0.25"})
    return allowed


def verify_paper_package() -> dict:
    audit_res = run_audit_v8()
    tot_locks = int(audit_res["total_locks"])
    if tot_locks != 326:
        raise AssertionError(f"Expected 326 total SHA-256 locks, got {tot_locks}!")
    if not TEX_PATH.exists() or not BIB_PATH.exists():
        raise FileNotFoundError("Missing main.tex or references.bib")

    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")
    tex_nc = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.splitlines())

    for bad in FORBIDDEN_TOKENS:
        if bad in tex_nc:
            raise AssertionError(f"Forbidden token or misattributed number {bad!r} found in {TEX_PATH}!")

    # Required foundational citations in BOTH `references.bib` and `main.tex`
    req_cites = (
        "schulman2017ppo",
        "schulman2016gae",
        "achiam2017cpo",
        "bi2020lydroo",
        "stooke2020pid",
        "huang2011delay",
        "page1954cusum",
        "3gpp_ts23501",
        "becker2026noms",
        "rashid2018qmix",
    )
    for req_cite in req_cites:
        if req_cite not in bib or req_cite not in tex_nc:
            raise AssertionError(f"Missing required foundational citation {req_cite!r} in {TEX_PATH} / {BIB_PATH}!")

    # Required reviewer-mandated disclosures & formal elements
    required_patterns = [
        (r"kernel-only", "Latency must be qualified as kernel-only"),
        (r"5/6", "Honest 5/6 Holm-Bonferroni outcome must be disclosed"),
        (r"0\.0602", "Honest H1 p_Holm=0.0602 must be disclosed"),
        (r"3\.14.*10\^\{-9\}", "H1 exact binomial sign test p=3.14e-9 must be reported"),
        (r"96\.52\\%", "Cluster-valid N=104 Clopper-Pearson two-sided bound 96.52% required"),
        (r"98\.82\\%", "Cluster-valid N=312 episode-subregime Clopper-Pearson bound 98.82% required"),
        (r"99\.31\\%.*97\.64\\%", "Exact JSON-verified InF-BLER20 per-packet timely rates 99.31% CPT / 97.64% PVI required"),
        (r"10/12.*5/5", "Transparent disclosure of both prior 64-episode blind slices (10/12 and 5/5) required"),
        (r"same 104 blind episodes", "Explicit note that 11 generalization regimes reuse the same 104 blind episodes required"),
        (r"28\\%", "Explicit definition of 3-Stress (including 10 s 28% BLER recovery) required"),
        (r"-17\.50.*6\.83", "Synchronized-realization C++17 variance decomposition (-17.50 pp / +6.83 pp) required"),
        (r"0/384", "Cross-language C++17 snapshot parity 0/384 mismatches required"),
        (r"2,048|2\{,\}048", "ISO C99 2,048-byte static RAM budget required"),
        (r"Availability|anonymized", "Code & artifact availability statement required"),
    ]
    for pat, msg in required_patterns:
        if not re.search(pat, tex_nc, flags=re.IGNORECASE | re.DOTALL):
            raise AssertionError(f"Missing required semantic check: {msg}")

    s8 = json.loads(V8_SUMMARY_PATH.read_text(encoding="utf-8"))
    dev8 = json.loads(V8_DEV64_SUMMARY.read_text(encoding="utf-8"))
    pa = s8["panel_a_cert18_16ue"]
    hyps = s8["primary_confirmatory_family_holm_m6"]["hypotheses"]
    pb = s8["panel_b_cert18_multi_timing_and_contract"]
    pc = s8["panel_c_cert18_generalization_11regimes"]
    pd = s8["panel_d_cpp17_7regimes"]
    vd = s8["panel_d_eesm_bler20_variance_decomposition"]
    lat = dev8["c99_kernel_latency"]

    expected_exact = [
        f"{pa['PredVQ_RL_Adapt']['nom_met']['mean']*100:.2f}",
        f"{pa['PredVQ_RL_Adapt']['async_timely']['mean']*100:.2f}",
        f"[{pa['PredVQ_RL_Adapt']['async_timely']['ci95'][0]*100:.2f},{pa['PredVQ_RL_Adapt']['async_timely']['ci95'][1]*100:.2f}]",
        f"{pa['PredVQ_RL_Adapt']['async_wue']['mean']*100:.2f}",
        f"{pa['PredVQ_RL_Adapt']['bler20_met']['mean']*100:.2f}",
        f"{pa['PredVQ_RL_Adapt']['olla_shock_met']['mean']*100:.2f}",
        f"{pa['PredVQ_RL_Adapt']['stress3_met']['mean']*100:.2f}",
        f"[{pa['PredVQ_RL_Adapt']['stress3_met']['ci95'][0]*100:.2f},{pa['PredVQ_RL_Adapt']['stress3_met']['ci95'][1]*100:.2f}]",
        f"{pa['PredVQ_RL_FinalIter']['async_timely']['mean']*100:.2f}",
        f"{pa['PredVQ_RL_FinalIter']['stress3_met']['mean']*100:.2f}",
        f"{pa['PredVQ_RL_s0.00']['async_timely']['mean']*100:.2f}",
        f"{pa['PredVQ_RL_s1.50']['stress3_met']['mean']*100:.2f}",
        f"{pa['Shielded_PredVQ_Backstop']['stress3_met']['mean']*100:.2f}",
        f"{pa['HardPLC_PredVQ_Hybrid']['async_timely']['mean']*100:.2f}",
        f"{pa['HardPLC_PredVQ_Hybrid']['stress3_met']['mean']*100:.2f}",
        f"{pa['NoVQ_v8_lam6.0']['async_timely']['mean']*100:.2f}",
        f"{pa['NoVQ_v8_lam6.0']['stress3_met']['mean']*100:.2f}",
        f"{pa['LinearIdxV8_44p']['async_timely']['mean']*100:.2f}",
        f"{pa['QMIX_2Tier_5s_FullShell']['async_timely']['mean']*100:.2f}",
        f"{pa['FixedPLCPrio_PureVQDPP']['async_timely']['mean']*100:.2f}",
        f"{pa['CausalExact1Batch_BnB_v2']['async_timely']['mean']*100:.2f}",
        f"{pa['Becker2025_HybridCG_10s']['async_timely']['mean']*100:.2f}",
        f"{pa['CG_Type1_PF']['async_timely']['mean']*100:.2f}",
        f"{hyps['H1_VQ_Stress_Gain_vs_NoVQ6']['mean_diff']*100:+.2f}",
        f"{hyps['H2_Contract_vs_StaticClass_Cfg4']['mean_diff']*100:+.2f}",
        f"{hyps['H3_PureRule_Gain_vs_FixedPLCPure']['mean_diff']*100:+.2f}",
        f"{hyps['H4_MARL_Gain_vs_QMIX5s']['mean_diff']*100:+.2f}",
        f"{hyps['H5_ExactBnB_Gain']['mean_diff']*100:+.2f}",
        f"{hyps['H6_Autonomous_vs_HardPLCHybrid_PLCHeavy']['mean_diff']*100:+.2f}",
        f"{pb['cfg3_mixed_intraclass']['PredVQ_RL']['nom_async']['mean']*100:.2f}",
        f"{pb['cfg3_mixed_intraclass']['PredVQ_RL']['bler20_sla']['mean']*100:.2f}",
        f"{pb['cfg4_continuous_nonaligned']['PredVQ_RL']['nom_async']['mean']*100:.2f}",
        f"{pb['cfg4_continuous_nonaligned']['PredVQ_RL']['bler20_sla']['mean']*100:.2f}",
        f"{pb['cfg4_continuous_nonaligned']['StaticClass_CPT_Only']['nom_async']['mean']*100:.2f}",
        f"{pb['cfg4_continuous_nonaligned']['StaticClass_CPT_Only']['bler20_sla']['mean']*100:.2f}",
        f"{pc['scale_32ue']['PredVQ_RL_Adapt']['async_timely']['mean']*100:.2f}",
        f"{pc['congested_32ue']['PredVQ_RL_Adapt']['async_timely']['mean']*100:.2f}",
        f"{pc['mix_plc_heavy']['PredVQ_RL_Adapt']['async_timely']['mean']*100:.2f}",
        f"{pc['eesm_bler20']['PredVQ_RL_Adapt']['sla']['mean']*100:.1f}",
        f"{pd['cpp_16ue_nom']['PredVQ_RL_Adapt']['async_timely']*100:.2f}",
        f"{pd['cpp_16ue_plc_heavy']['PredVQ_RL_Adapt']['met']*100:.1f}",
        f"{pd['cpp_16ue_bler20_imp']['PredVQ_RL_Adapt']['met']*100:.1f}",
        f"{pd['cpp_16ue_eesm_bler20']['PredVQ_RL_Adapt']['met']*100:.1f}",
        f"{pd['cpp_32ue_tight6']['PredVQ_RL_Adapt']['async_timely']*100:.2f}",
        f"{pd['cpp_32ue_abundant8']['PredVQ_RL_Adapt']['async_timely']*100:.2f}",
        f"{vd['PredVQ_RL_Adapt']['stack_mechanics_delta_pp']:.2f}",
        f"{vd['PredVQ_RL_Adapt']['prng_realization_delta_pp']:+.2f}",
        f"{lat['16ue_nominal']['p99_us']:.2f}",
        f"{lat['32ue_congested']['p99_us']:.2f}",
        f"{lat['16ue_nominal']['max_us']:.2f}",
        f"{lat['32ue_congested']['max_us']:.2f}",
    ]
    for snip in expected_exact:
        if snip not in tex_nc:
            raise AssertionError(f"Expected JSON-verified number {snip!r} missing from {TEX_PATH}!")

    # Sentence/row-bounded `(subject, value)` co-occurrence checks
    units = [u.strip() for u in re.split(r"(?:\\\\|\\item|\n\s*\n|(?<=[.!?])\s+)", tex_nc) if u.strip()]
    cooccurrence_checks = [
        (r"PredVQ-RL Adapt", r"76\.39"),
        (r"PredVQ-RL Adapt", r"88\.81"),
        (r"FinalIter", r"76\.48"),
        (r"Shielded PredVQ|Shielded Backstop", r"89\.55"),
        (r"Analytic-\\tau_\{U_0\}|HARQ-Slack", r"76\.83"),
        (r"Unconditional-\$U_1\$", r"75\.18"),
        (r"Hard-PLC.*PredVQ", r"75\.71"),
        (r"NoVQ.*6", r"68\.06"),
        (r"NoVQ.*6", r"84\.42"),
        (r"Linear-44", r"72\.03"),
        (r"QMIX.*Equal Shell|QMIX\+Shell", r"67\.42"),
        (r"QMIX.*Unshielded", r"95\.16"),
        (r"Hard-PLC.*VQ-DPP", r"61\.96"),
        (r"1-Batch B\\&B", r"73\.12"),
        (r"Static-CG", r"64\.12"),
        (r"Type-1 CG", r"51\.98"),
        (r"cfg3", r"87\.05"),
        (r"cfg4", r"90\.67"),
        (r"cfg4", r"90\.87"),
        (r"cfg2", r"99\.13"),
        (r"Abundant-BW 32 UE", r"94\.34"),
        (r"PLC-Heavy.*H_6|PLC-Heavy", r"73\.34"),
        (r"EESM-BLER20", r"84\.0"),
        (r"Exog\..*BLER20", r"47\.6"),
        (r"32 UE Tight-6", r"63\.28"),
        (r"99\.31\\%", r"97\.64\\%"),
        (r"96\.52\\%", r"98\.82\\%"),
        (r"-17\.50", r"\+6\.83"),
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
    allowed_set = _collect_allowed_pct_and_pp_strings(s8, dev8)
    found_pcts = re.findall(r"(?<!\d)(\d+\.\d+)\s*\\%", tex_nc)
    found_pps = re.findall(r"[+-](\d+\.\d+)\s*(?:\\text\{\s*pp\}|~pp)", tex_nc)
    unmatched = [num_s for num_s in (found_pcts + found_pps) if num_s not in allowed_set]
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
        f"PAPER PACKAGE AUDIT V8: PASS | locks={tot_locks}/326 | exact_anchors={len(expected_exact)} | "
        f"cooccurrence_checks={len(cooccurrence_checks)} | exhaustively_verified_pct_pp={len(found_pcts)+len(found_pps)} | "
        f"semantic_checks={len(required_patterns)} | forbidden_tokens=0 | pdf_pages={n_pages}"
    )
    return {
        "locks": tot_locks,
        "exact_anchors": len(expected_exact),
        "cooccurrence_checks": len(cooccurrence_checks),
        "exhaustively_verified_pct_pp": len(found_pcts) + len(found_pps),
        "pdf_pages": n_pages,
    }


if __name__ == "__main__":
    verify_paper_package()
