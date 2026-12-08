r"""Context-Aware Full-Manuscript Provenance, Anti-Jargon, Completeness, & 6-Page Audit for `v9.1` `main.tex` / `main.pdf`.

Enforces five orthogonal verification gates across the entire `363/363` locked evidence chain:
  1. Cryptographic Lock Integrity: Calls `run_audit_v9_1_cert19()` verifying all `351/351` prior (`v4..v9.1-dev`)
     locks + `12/12` `CERT19` locks (`= 363/363` SHA-256 locks);
  2. Strict Anti-Jargon & Misattribution Ban: Forbids internal slice/version/code tokens (`CERT16/17/18/19`,
     `DEV64`, `DEV104`, `OARC`, `v7.`, `v8.`, `v9.`, `v9_`, `SHA-256`, `assert_zero_fallback`, `Bkstp`, `fb=0`,
     raw snake_case regime IDs, naive `99.81%` Clopper-Pearson, and stale `{16,20,24,32}` training-pool text);
  3. Foundational Citations & Mandatory Honest Disclosures: Verifies required citations (`huang2011delay`,
     `page1954cusum`, `3gpp_ts23501`, `schulman2017ppo`, `schulman2016gae`, `achiam2017cpo`, `bi2020lydroo`,
     `stooke2020pid`, `becker2026noms`, `rashid2018qmix`) and mandatory disclosures (6/6 Holm sweep, pure 16-UE
     training pool, prior 10/12 + 5/5 + 5/6 blind slices, same 104 blind episodes note, `kernel-only` latency
     qualifier, cluster-valid `96.52%`/`98.82%` Clopper-Pearson bounds, 5 blind component ablations, `-7.98/+5.19 pp`
     C++17 variance decomposition, `0/240` parity, C++17 `1-Batch B&B` latency and `Exog. BLER20` / `24-UE` boundaries,
     and Availability statement);
  4. Exact JSON Anchors & Context-Bound `(subject, value)` Co-Occurrence Checks directly from
     `summary_v9_1_cert19.json` and `v9_1_dev64_gate_and_latency_summary.json`;
  5. Exhaustive Decimal `%` & Signed `pp` Provenance Scan + Exact 6-Page PDF Assertion.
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

from tools.audit_v9_1_cert19 import run_audit_v91_cert19

V91_CERT19_SUMMARY = (
    ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_predvq_cert19_final_20261208" / "summary_v9_1_cert19.json"
)
V91_CERT19_FULL = (
    ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_predvq_cert19_final_20261208" / "v9_1_cert19_full_details.json"
)
V91_DEV64_LAT_SUMMARY = (
    ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_predvq_dev104_20261208" / "v9_1_dev64_gate_and_latency_summary.json"
)

TEX_PATH = ROOT / "paper" / "icc_globecom_maintrack" / "main.tex"
BIB_PATH = ROOT / "paper" / "icc_globecom_maintrack" / "references.bib"
PDF_PATH = ROOT / "paper" / "icc_globecom_maintrack" / "main.pdf"

FORBIDDEN_TOKENS = (
    "CERT16",
    "CERT17",
    "CERT18",
    "CERT19",
    "CONF_CLEAN64",
    "DEV_HELD64",
    "HELD_CONF64",
    "DEV64",
    "DEV104",
    "OARC",
    "v7.",
    "v7_",
    "v8.",
    "v8_",
    "v9.",
    "v9_",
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
    "scale_24ue",
    "scale\\_24ue",
    "{16,20,24,32}",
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


def _collect_allowed_pct_and_pp_strings(s19: dict, dev19: dict) -> Set[str]:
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

    _walk(s19)
    _walk(dev19)

    # Panel A pairwise differences
    pa = s19["panel_a_cert19_16ue"]
    for a1 in pa.values():
        for a2 in pa.values():
            if isinstance(a1, dict) and isinstance(a2, dict):
                for mk in (
                    "nom_sla",
                    "nom_async",
                    "nom_wue",
                    "bler20_sla",
                    "olla_sla",
                    "recov10s_sla",
                    "stress3_sla",
                    "tighten_sla",
                    "tighten_async",
                ):
                    if mk in a1 and mk in a2 and isinstance(a1[mk], dict) and isinstance(a2[mk], dict):
                        diff = abs(float(a1[mk]["mean"]) - float(a2[mk]["mean"])) * 100.0
                        allowed.add(f"{diff:.1f}")
                        allowed.add(f"{diff:.2f}")

    # Panel B multi-timing pairwise differences
    pb = s19["panel_b_cert19_multi_timing"]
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
    pc = s19["panel_c_cert19_generalization_11regimes"]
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
    pd = s19["panel_d_cpp17_7regimes"]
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

    # Python eager >500us exceedance percentages derived directly from `c99_kernel_latency_v9_1`
    lat = dev19["c99_kernel_latency_v9_1"]
    for sk in ("16ue_nominal", "32ue_congested"):
        pct_exc = 100.0 * float(lat[sk]["python_exceed_500us_count"]) / float(lat[sk]["n_batches"])
        allowed.add(f"{pct_exc:.1f}")
        allowed.add(f"{pct_exc:.2f}")

    # Exact BLER20 per-packet CPT / PVI timely rates directly from `v9_1_cert19_full_details.json`
    if V91_CERT19_FULL.exists():
        fd = json.loads(V91_CERT19_FULL.read_text(encoding="utf-8"))
        b20_rows = [ep for sd in fd["sh_r_by"]["PredVQ_v9_1_Adapt"].values() for ep in sd["imp_high_bler_20pct"]]
        cpt_pkt = sum(float(r["plc"]) for r in b20_rows) / float(len(b20_rows)) * 100.0
        pvi_pkt = sum(float(r["vis"]) for r in b20_rows) / float(len(b20_rows)) * 100.0
        allowed.update({f"{cpt_pkt:.2f}", f"{pvi_pkt:.2f}", f"{cpt_pkt:.1f}", f"{pvi_pkt:.1f}"})

    # Analytical critical drift rate `e* = ln(90/84) / ln((16/10)/(84/90)) = 12.80%`
    import math as _m

    e_star_pct = 100.0 * _m.log(90.0 / 84.0) / (_m.log(0.16 / 0.10) + _m.log(90.0 / 84.0))
    allowed.add(f"{e_star_pct:.2f}")

    # Historical disclosed prior blind slices (`v7`, `v7.5`, `v8`)
    for hist_p in (
        ROOT / "r20_6g_tsn" / "artifacts" / "v7_cert16_final_20261203" / "summary_v7_cert.json",
        ROOT / "r20_6g_tsn" / "artifacts" / "v7_5_cert17_final_20261205" / "summary_v7_5_cert17.json",
        ROOT / "r20_6g_tsn" / "artifacts" / "v8_predvq_cert18_final_20261206" / "summary_v8_cert18.json",
    ):
        if hist_p.exists():
            _walk(json.loads(hist_p.read_text(encoding="utf-8")))

    return allowed


def verify_paper_package_v9_1() -> dict:
    audit_res = run_audit_v91_cert19()
    tot_locks = int(audit_res["total_locks"])
    if tot_locks != 363:
        raise AssertionError(f"Expected 363 total SHA-256 locks, got {tot_locks}!")
    if not TEX_PATH.exists() or not BIB_PATH.exists():
        raise FileNotFoundError("Missing main.tex or references.bib")

    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")
    tex_nc = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.splitlines())

    for bad in FORBIDDEN_TOKENS:
        if bad in tex_nc:
            raise AssertionError(f"Forbidden token or misattributed number {bad!r} found in {TEX_PATH}!")
    if re.search(r"Clopper-Pearson[^.\n]*99\.81\\%|lower bound[^.\n]*99\.81\\%", tex_nc, flags=re.IGNORECASE):
        raise AssertionError(f"Forbidden naive unclustered 99.81% Clopper-Pearson bound found in {TEX_PATH}!")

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

    required_patterns = [
        (r"kernel-only", "Latency must be qualified as kernel-only"),
        (r"6/6", "6/6 Global Holm-Bonferroni sweep must be reported"),
        (r"9\.67.*10\^\{-23\}", "H1 exact binomial sign test p=9.67e-23 must be reported"),
        (r"0/3,?\{?,?\}?120", "Zero nominal violations 0/3,120 must be reported"),
        (r"96\.52\\%", "Cluster-valid N=104 Clopper-Pearson two-sided bound 96.52% required"),
        (r"98\.82\\%", "Cluster-valid N=312 episode-subregime Clopper-Pearson bound 98.82% required"),
        (r"99\.58\\%.*97\.11\\%", "Exact JSON-verified InF-BLER20 per-packet timely rates 99.58% CPT / 97.11% PVI required"),
        (r"10/12.*5/5.*5/6.*0\.0602", "Transparent disclosure of all three prior blind slices (10/12, 5/5, 5/6 with p=0.0602) required"),
        (r"purely on the 16-UE", "Exact 16-UE training pool (zero 20/24/32-UE training episodes) must be stated"),
        (r"same 104 blind episodes", "Explicit note that 11 generalization regimes reuse the same 104 blind episodes required"),
        (r"28\\%", "Explicit definition of 3-Stress (including 10 s 28% BLER recovery) required"),
        (r"NoUnmaskVt.*FixedVmax", "Pre-registered blind component ablations (NoUnmaskVt, FixedVmax) required"),
        (r"-7\.98.*5\.19", "Synchronized-realization C++17 variance decomposition (-7.98 pp / +5.19 pp) required"),
        (r"0/240", "Cross-language C++17 snapshot parity 0/240 mismatches required"),
        (r"2,160|2\{,\}160", "ISO C99 2,160-byte static RAM budget required"),
        (r"2\.10.*3\.53", "Native C++17 1-Batch B&B P50 latency boundary (2.10--3.53 us) required"),
        (r"Availability|anonymized", "Code & artifact availability statement required"),
    ]
    for pat, msg in required_patterns:
        if not re.search(pat, tex_nc, flags=re.IGNORECASE | re.DOTALL):
            raise AssertionError(f"Missing required semantic check: {msg}")

    s19 = json.loads(V91_CERT19_SUMMARY.read_text(encoding="utf-8"))
    dev19 = json.loads(V91_DEV64_LAT_SUMMARY.read_text(encoding="utf-8"))
    pa = s19["panel_a_cert19_16ue"]
    hyps = s19["primary_confirmatory_family_holm_m6"]["hypotheses"]
    pb = s19["panel_b_cert19_multi_timing"]
    pc = s19["panel_c_cert19_generalization_11regimes"]
    pd = s19["panel_d_cpp17_7regimes"]
    vd = s19["panel_d_eesm_bler20_variance_decomposition"]
    lat = dev19["c99_kernel_latency_v9_1"]

    expected_exact = [
        f"{pa['PredVQ_v9_1_Adapt']['nom_sla']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_Adapt']['nom_async']['mean']*100:.2f}",
        f"[{pa['PredVQ_v9_1_Adapt']['nom_async']['ci95'][0]*100:.2f},{pa['PredVQ_v9_1_Adapt']['nom_async']['ci95'][1]*100:.2f}]",
        f"{pa['PredVQ_v9_1_Adapt']['nom_wue']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_Adapt']['bler20_sla']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_Adapt']['olla_sla']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_Adapt']['recov10s_sla']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_Adapt']['stress3_sla']['mean']*100:.2f}",
        f"[{pa['PredVQ_v9_1_Adapt']['stress3_sla']['ci95'][0]*100:.2f},{pa['PredVQ_v9_1_Adapt']['stress3_sla']['ci95'][1]*100:.2f}]",
        f"{pa['PredVQ_v9_1_Adapt']['tighten_sla']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_FinalIter']['nom_async']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_FinalIter']['stress3_sla']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_s0.00']['nom_async']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_s0.00']['stress3_sla']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_s1.50']['stress3_sla']['mean']*100:.2f}",
        f"{pa['PredVQ_v8_Adapt']['stress3_sla']['mean']*100:.2f}",
        f"{pa['HardPLC_PredVQ_v9_1']['nom_async']['mean']*100:.2f}",
        f"{pa['HardPLC_PredVQ_v9_1']['stress3_sla']['mean']*100:.2f}",
        f"{pa['NoVQ_v9_1_lam6.0']['nom_async']['mean']*100:.2f}",
        f"{pa['NoVQ_v9_1_lam6.0']['stress3_sla']['mean']*100:.2f}",
        f"{pa['LinearIdxV91_46p']['nom_async']['mean']*100:.2f}",
        f"{pa['LinearIdxV91_46p']['stress3_sla']['mean']*100:.2f}",
        f"{pa['QMIX_2Tier_5s_FullShell']['nom_async']['mean']*100:.2f}",
        f"{pa['QMIX_2Tier_5s_Unshielded']['nom_sla']['mean']*100:.2f}",
        f"{pa['FixedPLCPrio_PureVQDPP']['nom_async']['mean']*100:.2f}",
        f"{pa['CausalExact1Batch_BnB_v2']['nom_async']['mean']*100:.2f}",
        f"{pa['Becker2025_HybridCG_10s']['nom_async']['mean']*100:.2f}",
        f"{pa['CG_Type1_PF']['nom_async']['mean']*100:.2f}",
        f"{hyps['H1_VQ_Stress_Gain_vs_NoVQ6']['mean_diff']*100:+.2f}",
        f"{hyps['H2_Contract_vs_StaticClass_Cfg4']['mean_diff']*100:+.2f}",
        f"{hyps['H3_PureRule_Gain_vs_FixedPLCPure']['mean_diff']*100:+.2f}",
        f"{hyps['H4_MARL_Gain_vs_QMIX5s']['mean_diff']*100:+.2f}",
        f"{hyps['H5_ExactBnB_Gain']['mean_diff']*100:+.2f}",
        f"{hyps['H6_Autonomous_vs_HardPLCHybrid_PLCHeavy']['mean_diff']*100:+.2f}",
        f"{pb['cfg3_mixed_intraclass']['PredVQ_v9_1']['nom_async']['mean']*100:.2f}",
        f"{pb['cfg3_mixed_intraclass']['PredVQ_v9_1']['bler20_sla']['mean']*100:.2f}",
        f"{pb['cfg4_continuous_nonaligned']['PredVQ_v9_1']['nom_async']['mean']*100:.2f}",
        f"{pb['cfg4_continuous_nonaligned']['PredVQ_v9_1']['bler20_sla']['mean']*100:.2f}",
        f"{pb['cfg4_continuous_nonaligned']['StaticContract_Alpha98']['nom_async']['mean']*100:.2f}",
        f"{pb['cfg4_continuous_nonaligned']['StaticClass_CPT_Only']['nom_async']['mean']*100:.2f}",
        f"{pb['cfg4_continuous_nonaligned']['StaticClass_CPT_Only']['bler20_sla']['mean']*100:.2f}",
        f"{pc['eesm_nom']['PredVQ_v9_1_Adapt']['async_timely']['mean']*100:.2f}",
        f"{pc['eesm_olla']['PredVQ_v9_1_Adapt']['async_timely']['mean']*100:.2f}",
        f"{pc['eesm_bler20']['PredVQ_v9_1_Adapt']['sla']['mean']*100:.1f}",
        f"{pc['scale_32ue']['PredVQ_v9_1_Adapt']['async_timely']['mean']*100:.2f}",
        f"{pc['congested_32ue']['PredVQ_v9_1_Adapt']['async_timely']['mean']*100:.2f}",
        f"{pc['mix_plc_heavy']['PredVQ_v9_1_Adapt']['async_timely']['mean']*100:.2f}",
        f"{pd['cpp_16ue_nom']['PredVQ_v9_1_Adapt']['async_timely']*100:.2f}",
        f"{pd['cpp_16ue_plc_heavy']['PredVQ_v9_1_Adapt']['met']*100:.1f}",
        f"{pd['cpp_16ue_bler20_imp']['PredVQ_v9_1_Adapt']['met']*100:.1f}",
        f"{pd['cpp_16ue_eesm_bler20']['PredVQ_v9_1_Adapt']['met']*100:.1f}",
        f"{pd['cpp_32ue_tight6']['PredVQ_v9_1_Adapt']['async_timely']*100:.2f}",
        f"{pd['cpp_32ue_abundant8']['PredVQ_v9_1_Adapt']['async_timely']*100:.2f}",
        f"{vd['PredVQ_v9_1_Adapt']['stack_mechanics_delta_pp']:.2f}",
        f"{vd['PredVQ_v9_1_Adapt']['prng_realization_delta_pp']:+.2f}",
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
        (r"PredVQ-RL Adapt", r"76\.23"),
        (r"PredVQ-RL Adapt", r"94\.01"),
        (r"PredVQ-RL Adapt", r"91\.92"),
        (r"FinalIter", r"76\.26"),
        (r"s\\!=\\!0\.00|no risk adapt", r"91\.41"),
        (r"Prior-Gen PredVQ", r"92\.21"),
        (r"Hard-PLC.*PredVQ", r"75\.60"),
        (r"NoVQ.*6", r"67\.34"),
        (r"NoVQ.*6", r"81\.31"),
        (r"Linear-46", r"72\.72"),
        (r"QMIX.*Equal Shell|QMIX\+Shell", r"67\.14"),
        (r"QMIX.*Equal Shell|QMIX\+Shell", r"12\.35"),
        (r"QMIX.*Unshielded", r"96\.19"),
        (r"Hard-PLC.*VQ-DPP", r"62\.00"),
        (r"1-Batch B\\&B", r"73\.30"),
        (r"Static-CG", r"63\.67"),
        (r"Type-1 CG", r"51\.78"),
        (r"NoUnmaskVt", r"83\.9"),
        (r"FixedVmax", r"93\.65"),
        (r"cfg3", r"90\.96"),
        (r"cfg4", r"90\.76"),
        (r"cfg4", r"89\.81"),
        (r"cfg2", r"82\.57"),
        (r"EESM Nominal", r"67\.02"),
        (r"EESM-BLER20", r"84\.6"),
        (r"16 UE EESM Nominal", r"70\.99"),
        (r"16 UE EESM-BLER20", r"81\.8"),
        (r"Exog\..*BLER20", r"64\.6"),
        (r"32 UE Tight-6", r"72\.67"),
        (r"99\.58\\%", r"97\.11\\%"),
        (r"96\.52\\%", r"98\.82\\%"),
        (r"-7\.98", r"\+5\.19"),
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
    allowed_set = _collect_allowed_pct_and_pp_strings(s19, dev19)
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
        f"PAPER PACKAGE AUDIT V9.1: PASS | locks={tot_locks}/363 | exact_anchors={len(expected_exact)} | "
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
    verify_paper_package_v9_1()
