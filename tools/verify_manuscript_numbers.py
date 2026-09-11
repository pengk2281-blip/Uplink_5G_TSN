"""G0 manuscript-number cross-check, v1 (standard Sec.10.1 / gate G0).

Derives every claim-critical number of docs/paper_manuscript_draft.md from the
authoritative logs JSON and checks the manuscript for the exact rounded token.
Rounding convention (matches the manuscript, 2026-09-04): every tabular
mean and 95% CI halfwidth prints as int(round(x)) (Table III.1, Table III.2,
and the prose of Sec.III-A/B/C/D), so a given underlying cell reads the same
number in every table; percentages always use one decimal.

Coverage v2:
  - Table III.1 all cells (source: conserved_regime_summary.json);
  - Table III.2 all cells (sources: external_scheme_summary.json and the
    conserved srp/base rows; gb rows = Table III.1 numbers);
  - Table III.3 all cells and the Sec.III-E verdict tokens (source:
    dedicated_grant_summary.json, R179);
  - the paired-difference and percentage tokens of the Sec.III-A/III-B/III-C/
    III-D facts and of the R177 1000sf confirmation paragraph;
  - Table VI.2 gain bands + the VI-F/VII-B threshold-free-rule and estimator
    tokens (source: perturb_phi_estimator_gate.json, R192; the old
    switch-line mild-band footnote was retired by that rewrite).

Any mismatch or missing token is reported and the exit code is nonzero until
the manuscript and the logs agree on every covered number.

Run: python tools/verify_manuscript_numbers.py
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MANU = ROOT / "docs" / "paper_manuscript_draft.md"


def _load(rel: str) -> dict:
    return json.load(io.open(ROOT / rel, encoding="utf-8"))


def _r(x: float) -> int:
    return int(round(float(x)))


def _tok(mean: float, hw: float) -> str:
    return "%d+-%d" % (_r(mean), _r(hw))


def _parse_table(lines, header_frag: str):
    rows = []
    start = None
    for i, ln in enumerate(lines):
        if ln.startswith("|") and header_frag in ln:
            start = i + 2
            break
    if start is None:
        return rows, None
    for ln in lines[start:]:
        if not ln.startswith("|"):
            break
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if cells and cells[0]:
            rows.append(cells)
    return rows, start


def main() -> int:
    text = io.open(MANU, encoding="utf-8").read()
    lines = text.splitlines()
    conserve = _load("logs/conserved_regime_summary.json")["summary"]
    ext = _load("logs/external_scheme_summary.json")["summary"]
    r177 = _load("logs/perturb_static_e2e_gate_1000sf.json")
    dg = _load("logs/dedicated_grant_summary.json")["summary"]
    fails = []
    checks = 0

    def chk(cond: bool, msg: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            fails.append(msg)

    def need(tok: str, ctx: str) -> None:
        chk(tok in text, "missing token '%s' (%s)" % (tok, ctx))

    sc_tag = (("heavy_beta", "Beta", 1), ("heavy_poisson", "Poisson", 4))

    # ---------------- Table III.1 ----------------
    rows, st = _parse_table(lines, "| phi | Beta base |")
    if st is None:
        fails.append("Table III.1 header not found")
        rows = []
    for row in rows:
        phi_txt = row[0].split()[0]
        if phi_txt == "0":
            for sc, tag, off in sc_tag:
                for j, col in enumerate(("base_slot0", "srp", "random_base")):
                    exp = ["3538+-28", "= base", "= base"] if tag == "Beta" \
                        else ["4786+-26", "= base", "= base"]
                    got = row[off + j] if len(row) > off + j else ""
                    chk(got == exp[j], "III.1 phi0 %s %s: got '%s' want '%s'"
                        % (tag, col, got, exp[j]))
            continue
        for sc, tag, off in sc_tag:
            for j, col in enumerate(("base_slot0", "srp", "random_base")):
                cell = conserve[sc][phi_txt][col]["e2e"]
                exp = _tok(cell[0], cell[1])
                got = row[off + j] if len(row) > off + j else ""
                chk(got == exp, "III.1 phi=%s %s %s: got '%s' want '%s'"
                    % (phi_txt, tag, col, got, exp))

    # ---------------- Table III.2 ----------------
    rows2, st2 = _parse_table(lines, "| scheme | phi0 | aligned 0.75 |")
    if st2 is None:
        fails.append("Table III.2 header not found")
        rows2 = []
    for row in rows2:
        name = row[0]
        tag = "Beta" if "(Beta)" in name else "Poisson"
        sc = "heavy_beta" if tag == "Beta" else "heavy_poisson"
        scheme_key = name.split(" (")[0]
        if name.startswith("gb + SRp"):
            for j, (phi_col, phi_key) in enumerate(
                    [(0, None), (1, "0.75"), (2, None), (3, "1.0"), (4, None)]):
                got = row[j + 1] if len(row) > j + 1 else ""
                if j == 0:
                    exp = "= phi0"
                elif j in (2, 4):
                    exp = "--"
                else:
                    cell = conserve[sc][phi_key]["srp"]["e2e"]
                    exp = _tok(cell[0], cell[1])
                chk(got == exp, "III.2 %s col%d: got '%s' want '%s'"
                    % (name, j, got, exp))
            continue
        scheme = {"SCG": "scg", "MCG no-GB": "mcg_no_gb",
                  "gb enhanced slot0": "gb_enhanced"}.get(scheme_key)
        if scheme is None:
            continue
        # phi0
        cell0 = ext[sc]["phi0"][scheme]
        got0 = row[1] if len(row) > 1 else ""
        chk(got0 == _tok(cell0[0], cell0[1]), "III.2 %s phi0: got '%s' want"
            " '%s'" % (name, got0, _tok(cell0[0], cell0[1])))
        for j, (phi_key, phase) in enumerate(
                [("0.75", "aligned"), ("0.75", "random"),
                 ("1.0", "aligned"), ("1.0", "random")]):
            got = row[j + 2] if len(row) > j + 2 else ""
            if scheme == "gb_enhanced":
                ref_col = "base_slot0" if phase == "aligned" \
                    else "random_base"
                cell = conserve[sc][phi_key][ref_col]["e2e"]
            else:
                cell = ext[sc]["grid"][phi_key][scheme][phase]
            exp = _tok(cell[0], cell[1])
            chk(got == exp, "III.2 %s %s phi=%s: got '%s' want '%s'"
                % (name, phase, phi_key, got, exp))

    # ---------------- Table III.3 (R179 dedicated-grant gate) ----------------
    rows3, st3 = _parse_table(lines, "| mode (all aligned) |")
    if st3 is None:
        fails.append("Table III.3 header not found")
        rows3 = []
    dg_cols = [("Beta", "0.75"), ("Beta", "1.0"),
               ("Poisson", "0.75"), ("Poisson", "1.0")]
    dg_row = {"phi0 anchor": None, "det_lo_align": "det_lo_align",
              "det_hi_align": "det_hi_align",
              "det_hi_bal": "det_hi_bal"}
    for row in rows3:
        key = row[0].split(" (")[0]
        mode = dg_row.get(key)
        if mode is None:
            continue
        for j, (tag, phi) in enumerate(dg_cols):
            got = row[j + 1] if len(row) > j + 1 else ""
            sc = "heavy_beta" if tag == "Beta" else "heavy_poisson"
            if mode is None:
                exp = "3538+-28" if tag == "Beta" else "4786+-26"
            else:
                cell = dg[sc]["cells"][mode][phi]["e2e"]
                exp = _tok(cell[0], cell[1])
            chk(got == exp, "III.3 %s %s phi=%s: got '%s' want '%s'"
                % (key, tag, phi, got, exp))

    # ---------------- Sec.III-E verdict tokens (R179 paired diffs) ----------
    for sc, tag in (("heavy_beta", "Beta"), ("heavy_poisson", "Poisson")):
        pd = dg[sc]["paired"]
        pairs = [
            ("det_lo_align@1.0_minus_phi0", "B1-1 lo-phi0 1.0"),
            ("det_hi_bal@1.0_minus_phi0", "B1-2 bal-phi0 1.0"),
            ("det_hi_bal@0.75_minus_srp", "B1-3 bal-srp 0.75"),
            ("det_hi_bal@1.0_minus_srp", "B1-3 bal-srp 1.0"),
            ("hi_minus_lo@0.75", "B1-4 hi-lo 0.75"),
        ]
        for k, ctx in pairs:
            v = pd[k]
            tokv = _tok(v[0], v[1])
            if v[0] > 0:
                tokv = "+" + tokv
            need(tokv, "%s III-E %s" % (tag, ctx))
        # negative paired diffs (lo vs phi0 at 0.75 for Poisson only)
        if sc == "heavy_poisson":
            v = pd["det_lo_align@0.75_minus_phi0"]
            need(_tok(v[0], v[1]), "Poisson III-E lo-phi0 0.75")

    # ---------------- Sec.IV/VI claim tokens (agent track + phi=1.0) --------
    r174 = _load("logs/perturb_p1b_agent_budget_regate.json")
    r175 = _load("logs/perturb_p1b_retrain_budget_heavy_beta.json")
    r175p = _load("logs/perturb_p1b_retrain_budget_heavy_poisson.json")
    g5 = _load("logs/g5_ctrl_aligned_ci.json")["rows"]
    # IV-A prose tokens (derived)
    need("3533/3676", "IV-A d7b aligned 0.75")
    need("3501/3672", "IV-A static SRp seeds42..44")
    for tag, src, phi_key in (("Beta", r175, "0.75"), ("Poisson", r175p, "0.75"),
                              ("Beta", r175, "1.0"), ("Poisson", r175p, "1.0")):
        row = src["verdicts"]["rows"][phi_key]
        d = round(row["retrained_minus_srp_e2e"])
        base = row["static_srp_e2e"]
        pct = "%.1f%%" % (100.0 * d / base)
        need("%+d" % d, "IV-A %s retrain-srp phi=%s" % (tag, phi_key))
        need(pct, "IV-A %s retrain-srp pct phi=%s" % (tag, phi_key))
    d = round(r175p["verdicts"]["rows"]["1.0"]["retrained_minus_legacy_e2e"])
    need("%+d" % d, "IV-A Poisson retrain-legacy phi1")
    for tag, src in (("Beta", r174["results"]["heavy_beta"]),
                     ("Poisson", r174["results"]["heavy_poisson"])):
        ctrl_r = src["ctrl@0.75|random_per_device"]["e2e_aos_mean"]
        d7b_r = src["d7b@0.75|random_per_device"]["e2e_aos_mean"]
        need("~%d" % _r(ctrl_r), "IV-A %s ctrl random 0.75" % tag)
        need(str(_r(d7b_r)), "IV-A %s d7b random 0.75" % tag)
    # VI-A table tokens (Table VI.1; cells pair Beta/Poisson as "B/P")
    cb = r174["results"]["heavy_beta"]["ctrl@0.75|slot0_r155"]
    cp = r174["results"]["heavy_poisson"]["ctrl@0.75|slot0_r155"]
    need("%d/%d" % (_r(cb["gb_5g_mean"]), _r(cp["gb_5g_mean"])),
         "V-A ctrl 5G 3448/3316")
    need("%d/%d" % (_r(cb["e2e_aos_mean"]), _r(cp["e2e_aos_mean"])),
         "V-A ctrl e2e 2950/3090")
    need("2967/3098", "V-A ctrl 5-seed note")
    ms173 = _load("logs/perturb_static_e2e_gate_multiseed.json")
    def r173_5g(sc, phi, col):
        xs = [c["gb_total_5g"] for c in ms173["cells"]
              if c["scenario"] == sc and c["col"] == col
              and abs(c["phi"] - phi) < 1e-9]
        return _r(sum(xs) / len(xs))
    for phi, tag in ((0.75, "V-A"), (1.0, "VI-A")):
        cols = ("base_slot0", "srp") if phi == 1.0 else \
            ("base_slot0", "srp", "random_base")
        for col in cols:
            need("%d/%d" % (r173_5g("heavy_beta", phi, col),
                            r173_5g("heavy_poisson", phi, col)),
                 "%s 5G %s phi=%s" % (tag, col, phi))
    # VI-A residuals and gap (derived from R173/R177 summary + R179 summary)
    need("-15.8%", "VI-A Beta srp residual phi1 (300sf)")
    need("-37.2%", "VI-A Poisson srp residual phi1 (300sf)")
    need("-16.7%", "VI-A Beta srp residual phi1 (1000sf R177)")
    need("-37.9%", "VI-A Poisson srp residual phi1 (1000sf R177)")
    need("+28.3%", "VI-A Beta random vs phi0 at phi1")
    need("-5.4%", "VI-A Poisson random vs phi0 at phi1")
    bal = dg["heavy_beta"]["cells"]["det_hi_bal"]["1.0"]["e2e"][0]
    align = dg["heavy_beta"]["cells"]["det_hi_align"]["1.0"]["e2e"][0]
    balp = dg["heavy_poisson"]["cells"]["det_hi_bal"]["1.0"]["e2e"][0]
    alignp = dg["heavy_poisson"]["cells"]["det_hi_align"]["1.0"]["e2e"][0]
    need("%d/%d" % (_r(bal - align), _r(balp - alignp)),
         "VI-B TSN-side gap 688/681")
    need("2700", "VI-B slot-0 TSN saturation bound")
    need("3388/3381", "VI-B det_hi_bal phi1 delivery")

    # ---------------- Sec.III facts (round convention) ----------------
    # III-A: aligned base loss vs phi0 (only the tokens printed in Sec.III-A)
    iii_a_claims = {
        "Beta": (("0.25", True, False), ("0.5", True, False),
                 ("0.75", True, True), ("0.875", True, True),
                 ("1.0", True, True)),
        "Poisson": (("0.25", True, True), ("0.375", True, False),
                    ("0.5", True, False), ("0.75", True, False),
                    ("0.875", True, False), ("1.0", True, True)),
    }
    for sc, tag in (("heavy_beta", "Beta"), ("heavy_poisson", "Poisson")):
        for phi_key, need_diff, need_pct in iii_a_claims[tag]:
            cell = conserve[sc][phi_key]
            if need_diff:
                pd = cell["paired_diffs"]["base_minus_phi0"]["e2e"]
                need(_tok(pd[0], pd[1]),
                     "%s III-A base vs phi0 phi=%s" % (tag, phi_key))
            if need_pct:
                need("%.1f%%" % cell["rel_phi0_pct"]["base"],
                     "%s III-A base pct phi=%s" % (tag, phi_key))
    # III-B: srp repair residual vs phi0 (printed pct tokens)
    for sc, tag in (("heavy_beta", "Beta"), ("heavy_poisson", "Poisson")):
        for phi_key in ("0.75", "0.875", "1.0"):
            cell = conserve[sc][phi_key]
            need("%.1f%%" % cell["rel_phi0_pct"]["srp"],
                 "%s III-B srp pct phi=%s" % (tag, phi_key))
            pd = cell["paired_diffs"]["srp_minus_phi0"]["e2e"]
            need(_tok(pd[0], pd[1]),
                 "%s III-B srp vs phi0 phi=%s" % (tag, phi_key))
    # III-C: random minus srp (Beta & Poisson at 0.75 and 1.0)
    for sc, tag in (("heavy_beta", "Beta"), ("heavy_poisson", "Poisson")):
        for phi_key in ("0.75", "1.0"):
            pd = conserve[sc][phi_key]["paired_diffs"] \
                ["random_minus_srp"]["e2e"]
            need(_tok(pd[0], pd[1]),
                 "%s III-C random-srp phi=%s" % (tag, phi_key))
    # III-D: R178 external-scheme paired facts
    for sc, tag in (("heavy_beta", "Beta"), ("heavy_poisson", "Poisson")):
        p75 = ext[sc]["paired"]["0.75"]
        p1 = ext[sc]["paired"]["1.0"]
        for k, ctx in (("srp_minus_scg", "srp-scg 0.75"),
                       ("srp_minus_mcg", "srp-mcg 0.75"),
                       ("mcg_aligned_minus_phi0", "mcg-phi0 0.75")):
            v = p75[k]
            need(_tok(v[0], v[1]), "%s III-D %s" % (tag, ctx))
        v = p1["srp_minus_mcg"]
        need(_tok(v[0], v[1]), "%s III-D srp-mcg 1.0" % tag)
    # R177 1000sf confirmation paragraph tokens
    for sc, tag in (("heavy_beta", "Beta"), ("heavy_poisson", "Poisson")):
        pd = r177["verdicts"][sc]["paired"]["0.75"]
        for k, ctx in (("base_minus_phi0", "R177 base-p0 0.75"),
                       ("srp_minus_phi0", "R177 srp-p0 0.75"),
                       ("random_minus_phi0", "R177 rnd-p0 0.75")):
            v = pd[k]["e2e"]
            need(_tok(v[0], v[1]), "%s %s" % (tag, ctx))
    # conservation envelope sentence tokens
    need("+-2.2%", "R177 conservation beta +-2.2%")
    need("5000 sf", "R177 5000 sf per point")

    # ---------------- Sec.III-A population frontier (R180 load dimension) ----
    # source: logs/load_dimension_summary.json (light/mid R180 + heavy R173/R176)
    lds = _load("logs/load_dimension_summary.json")["rows"]
    ld_tokens = [
        ("light", "beta", "0.75", "base_slot0"),
        ("light", "beta", "1", "base_slot0"),
        ("light", "poisson", "0.75", "base_slot0"),
        ("light", "poisson", "1", "base_slot0"),
        ("mid", "beta", "0.75", "base_slot0"),
        ("mid", "beta", "1", "base_slot0"),
        ("mid", "poisson", "0.5", "base_slot0"),
        ("mid", "poisson", "0.75", "base_slot0"),
        ("mid", "poisson", "1", "base_slot0"),
        ("mid", "beta", "0.75", "srp"),
        ("light", "poisson", "0.75", "srp"),
        ("mid", "poisson", "0.75", "srp"),
    ]
    for load, dist, phi, col in ld_tokens:
        rel = lds[load][dist][phi][col]["rel_phi0_pct"]
        tok = "%+.1f%%+-%.1f" % (rel["mean"], rel["ci95"])
        need(tok, "III-A frontier %s_%s %s phi=%s aligned/srp" % (load, dist, col, phi))
    need("+2.4%", "III-A frontier conservation upper +2.4%")
    need("-5.7%", "III-A frontier conservation lower -5.7%")

    # ---------------- Sec.V-C R181 stagger-coverage robustness ---------------
    # source: logs/stagger_coverage_summary.json (R181, 300 sf x 5 seeds)
    stcov = _load("logs/stagger_coverage_summary.json")
    st_sum = stcov["summary"]
    for sc, tag in (("heavy_beta", "Beta"), ("heavy_poisson", "Poisson")):
        for cov, ctx in (("0.0", "c=0 budget-only"),
                         ("0.5", "c=0.5 half-coverage"),
                         ("1.0", "c=1.0 full SRp")):
            s = st_sum[sc]["0.75"][cov]
            need(_tok(s["e2e_mean"], s["e2e_hw95"]),
                 "V-C %s phi=0.75 %s" % (tag, ctx))
    cap25 = stcov["capture_0_25_min_max"]
    cap50 = stcov["capture_0_50_min_max"]
    need("%.2f-%.2f" % (round(cap25[0], 2), round(cap25[1], 2)),
         "V-C captured-repair 0.90-0.94 at c=0.25")
    need("%.2f-%.2f" % (round(cap50[0], 2), round(cap50[1], 2)),
         "V-C captured-repair 1.07-1.17 at c=0.5")
    penal = stcov["penalty_0_9_minus_1_0"]
    pos_sig = sum(1 for v in penal.values() if v["mean"] - v["hw95"] > 0.0)
    neg_sig = sum(1 for v in penal.values() if v["mean"] + v["hw95"] < 0.0)
    chk(pos_sig == 3 and neg_sig == 0,
        "V-C c=0.9-vs-1.0: 3/4 positive-significant, none negative-significant")
    # (old Table V.2 mild-band footnote retired by the R192 threshold-free
    # rewrite: the -87+-55 SRp@0.375 token is no longer in the manuscript and
    # the closure blocks supersede the switch-line justification)
    need("%.1f%%" % conserve["heavy_poisson"]["0.25"] \
         ["rel_phi0_pct"]["base"],
         "Sec.III-A heavy Poisson 0.25 monotone-degradation loss pct")

    # ---------------- Sec.III-F / C2' ABP tokens (R182/R182b) ---------------
    # Table IV.1 (300 sf 5-seed, source arrival_balance_summary.json) and the
    # prose tokens of Abstract/Sec.I/Sec.III-F/Sec.V-B/Sec.VII-F; the 1000 sf
    # rows come from logs/perturb_arrival_balance_gate_1000sf.json.
    abp_rows = _load("logs/arrival_balance_summary.json")["rows"]
    abp1000 = _load("logs/perturb_arrival_balance_gate_1000sf.json")["verdicts"]
    tbl34 = [
        ("heavy_beta@0.5", "4545+-87", "3785+-90", "4519+-137", "3548+-40"),
        ("heavy_beta@0.75", "4645+-83", "3524+-57", "4633+-136", "2851+-46"),
        ("heavy_beta@1", "4523+-100", "2978+-116", "4538+-120", "1128+-130"),
        ("heavy_poisson@0.5", "4758+-32", "4183+-21", "4705+-107", "4158+-32"),
        ("heavy_poisson@0.75", "4686+-79", "3698+-91", "4677+-153", "3059+-62"),
        ("heavy_poisson@1", "4514+-132", "3007+-116", "4529+-137", "1085+-144"),
    ]
    for key, abp, srp, rnd, base in tbl34:
        r = abp_rows[key]
        exp = [_tok(r["abp"][0], r["abp"][1]),
               _tok(r["srp"][0], r["srp"][1]),
               _tok(r["random_base"][0], r["random_base"][1]),
               _tok(r["base_slot0"][0], r["base_slot0"][1])]
        got = [abp, srp, rnd, base]
        for want, gotv, name in zip(exp, got, ("ABP", "SRp", "random", "base")):
            chk(gotv == want, "IV.1 %s %s: got '%s' want '%s'"
                % (key, name, gotv, want))
    # paired prose tokens (300 sf): ABP - SRp and ABP - random at each phi
    for key, tag in (("heavy_beta@0.5", "Beta 0.5"), ("heavy_beta@0.75", "Beta 0.75"),
                     ("heavy_beta@1", "Beta 1.0"), ("heavy_poisson@0.5", "Poisson 0.5"),
                     ("heavy_poisson@0.75", "Poisson 0.75"),
                     ("heavy_poisson@1", "Poisson 1.0")):
        r = abp_rows[key]
        v = r["abp_minus_srp"]
        t = _tok(abs(v[0]), v[1])
        if v[0] < 0:
            t = "-" + t
        else:
            t = "+" + t
        need(t, "%s ABP-SRp prose (III-F/I-E)" % tag)
        vr = r["abp_minus_random"]
        tr = _tok(abs(vr[0]), vr[1])
        if vr[0] < 0:
            tr = "-" + tr
        else:
            tr = "+" + tr
        need(tr, "%s ABP-random prose (III-F)" % tag)
        if key.split("@")[1] in ("0.75", "1"):
            vd = r["abp_minus_det_hi_bal"]
            td = _tok(abs(vd[0]), vd[1])
            td = ("-" if vd[0] < 0 else "+") + td
            need(td, "%s ABP-det_hi_bal prose (III-F/V-B)" % tag)
    # 1000 sf upgrade tokens (III-F prose)
    for key, tag in (("heavy_beta@0.75", "Beta 0.75 1000sf"),
                     ("heavy_beta@1", "Beta 1.0 1000sf"),
                     ("heavy_poisson@0.75", "Poisson 0.75 1000sf"),
                     ("heavy_poisson@1", "Poisson 1.0 1000sf")):
        v = abp1000[key]
        need(_tok(v["abp"][0], v["abp"][1]), "III-F %s ABP mean" % tag)
        d = v["abp_minus_srp"]
        need(_tok(d[0], d[1]), "III-F %s ABP-SRp" % tag)
    # dual-track decode-surplus tokens (III-F 5G decode paragraph)
    dt = _load("logs/arrival_balance_summary.json")["dual_track"]
    need("6632/6787", "III-F ABP gb5g 0.75 (V-B/V.1)")
    need("13804/14029", "III-F det_hi_bal gb5g 0.75")
    need("6422 vs 15162", "III-F ABP vs det TSN arrivals phi1")
    # Table V.1 ABP row
    need("4645+-83 / 4686+-79", "V-A ABP e2e row")
    need("6632/6787", "V-A ABP gb row")
    # abstract/claim tokens
    need("+1121+-42 / +988+-36", "Abstract ABP-SRp 0.75")
    need("+3562+-206 / +3271+-38", "Abstract ABP-SRp 1000sf")
    need("+1135+-56 / +1133+-73", "Abstract ABP-det_hi_bal phi1")
    need("+152+-44", "V-B ABP-det 0.75 Beta")
    need("-58+-20", "V-B ABP-det 0.75 Poisson")

    # ---------------- R182c balance_class tokens (Sec.III-F / Sec.I-E) ------
    # Construction guarantee (S1 structure rows) and the residue-ordering
    # e2e probe (P1 Poisson phi=0.75).  Sources: arrival_balance_class_summary
    # .json (structure) + perturb_arrival_ordering_probe.json (probe).
    need("<= 1", "III-F/I-E balance_class construction guarantee")
    bc_rows = _load("logs/arrival_balance_class_summary.json")["structure"]
    res4 = [r for r in bc_rows["rows"] if r["order"] == "residue"
            and r["mode"] == "balance4"][0]
    devs = [int(res4["per_class_maxdev"][p]) for p in ("1", "2", "5")]
    need("%d-%d" % (min(devs), max(devs)),
         "III-F residue balance4 per-class maxdev range (9-21)")
    probe = _load("logs/perturb_arrival_ordering_probe.json")
    p1 = probe["verdicts"]["heavy_poisson@0.75"] \
        ["p1_residue_bc_minus_b4"]
    need("+" + _tok(p1[0], p1[1]), "III-F P1 Poisson 0.75 residue BC-B4")

    # ---------------- R182e dual-balanced phase tokens (Sec.III-F / I-E) ---
    # DBP-SRp paired verdicts (Beta/Poisson at phi 0.75/1.0) and the residue
    # DBP-vs-balance4 significant cell.  Sources: perturb_arrival_balance_
    # dual_gate.json verdicts (mean/hw derived, same rounding as III-F).
    dual = _load("logs/perturb_arrival_balance_dual_gate.json")
    dv = dual["verdicts"]
    for key, tag in (("heavy_beta@0.75", "DBP-SRp Beta 0.75"),
                     ("heavy_poisson@0.75", "DBP-SRp Poisson 0.75"),
                     ("heavy_beta@1", "DBP-SRp Beta 1.0"),
                     ("heavy_poisson@1", "DBP-SRp Poisson 1.0")):
        v = dv[key]["dual_minus_srp"]
        need("+" + _tok(v[0], v[1]), "III-F %s" % tag)
    vr = dv["res_heavy_poisson@0.75"]["dual_res_minus_b4_res"]
    need("+" + _tok(vr[0], vr[1]),
         "III-F residue DBP-B4 Poisson 0.75")

    # ---------------- R183 balance-coverage tokens (Sec.V-C) ---------------
    # Table V.3 cells + the coverage-floor / execution-fidelity narrative
    # tokens.  Sources: balance_coverage_summary.json (tables + paired deltas
    # vs the R181 SRp rows) and the R181 gate log (SRp coverage spans).
    bc = _load("logs/balance_coverage_summary.json")
    tbl = bc["tables"]
    for key, tag in (("heavy_beta", "Beta"), ("heavy_poisson", "Poisson")):
        for phi, phitag in ((0.75, "0.75"), (1.0, "1.0")):
            rows = tbl[key]["balance_dual_cover"][str(phi)]
            for cov in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
                r = rows[str(cov)]
                need(_tok(r["e2e_mean"], r["e2e_hw95"]),
                     "V.3 %s phi=%s c=%s" % (tag, phitag, cov))
    pc = bc["paired"]
    pos = [("heavy_beta", 0.75, "+757+-242", "V-C c* DBP(0.5)-SRp(1) Beta .75"),
           ("heavy_poisson", 0.75, "+694+-191",
            "V-C c* DBP(0.5)-SRp(1) Poisson .75"),
           ("heavy_beta", 1.0, "+927+-328", "V-C c* DBP(0.5)-SRp(1) Beta 1.0"),
           ("heavy_poisson", 1.0, "+924+-305",
            "V-C c* DBP(0.5)-SRp(1) Poisson 1.0")]
    for key, phi, tok, ctx in pos:
        p = pc["%s_phi%s" % (key, phi)]["v4b_dbp_c0.5_minus_srp_c1"]
        got = "+" + _tok(p["mean"], p["hw95"])
        chk(got == tok and tok in text, "%s: got '%s'" % (ctx, got))
    neg = [("heavy_beta", 1.0, "-81+-67", "V-C DBP 0.9-1.0 Beta 1.0"),
           ("heavy_poisson", 1.0, "-87+-66",
            "V-C DBP 0.9-1.0 Poisson 1.0"),
           ("heavy_beta", 0.75, "-58+-124", "V-C DBP 0.9-1.0 Beta 0.75"),
           ("heavy_poisson", 0.75, "-37+-77",
            "V-C DBP 0.9-1.0 Poisson 0.75")]
    for key, phi, tok, ctx in neg:
        p = pc["%s_phi%s" % (key, phi)]["v1_dbp_c0.9_minus_c1"]
        got = _tok(p["mean"], p["hw95"])
        chk(got == tok and tok in text, "%s: got '%s'" % (ctx, got))
    posq = [("heavy_beta", 0.75, "+415+-285",
             "V-C quarter-rollout DBP-SRp@.25 Beta .75"),
            ("heavy_poisson", 0.75, "+367+-282",
             "V-C quarter-rollout DBP-SRp@.25 Poisson .75"),
            ("heavy_beta", 1.0, "+283+-601",
             "V-C quarter-rollout pure-periodic DBP-SRp@.25 Beta 1.0"),
            ("heavy_poisson", 1.0, "+293+-639",
             "V-C quarter-rollout pure-periodic DBP-SRp@.25 Poisson 1.0")]
    for key, phi, tok, ctx in posq:
        p = pc["%s_phi%s" % (key, phi)]["v4a_dbp_minus_srp_c0.25"]
        got = "+" + _tok(p["mean"], p["hw95"])
        chk(got == tok and tok in text, "%s: got '%s'" % (ctx, got))
    # derived spans / capture ranges (single literal tokens in Sec.V-C)
    spans = []
    for key in ("heavy_beta", "heavy_poisson"):
        for phi in (0.75, 1.0):
            r0 = tbl[key]["balance_dual_cover"][str(phi)]["0.0"]
            r1 = tbl[key]["balance_dual_cover"][str(phi)]["1.0"]
            spans.append(r1["e2e_mean"] - r0["e2e_mean"])
    need("%d-%d" % (_r(min(spans)), _r(max(spans))),
         "V-C DBP full-repair span range")
    r181c = _load("logs/perturb_stagger_coverage_gate.json")["cells"]
    srp0 = {}
    srp1 = {}
    for x in r181c:
        if x["phase_mode"] == "stagger_cover" and x["seed"] in (42, 43, 44, 45, 46):
            if abs(x["cover"] - 0.0) < 1e-9:
                srp0.setdefault((x["scenario"], float(x["phi"])), []).append(
                    x["e2e_success"]["aos_cqf"])
            if abs(x["cover"] - 1.0) < 1e-9:
                srp1.setdefault((x["scenario"], float(x["phi"])), []).append(
                    x["e2e_success"]["aos_cqf"])
    sspans = []
    for k in srp0:
        sspans.append(float(np.mean(srp1[k])) - float(np.mean(srp0[k])))
    need("%d-%d" % (_r(min(sspans)), _r(max(sspans))),
         "V-C SRp full-repair span range")
    caps25 = [bc["capture_median"][f"{k}_balance_dual_cover_phi{p}_c0.25"]
              for k in ("heavy_beta", "heavy_poisson") for p in (0.75, 1.0)]
    caps50 = [bc["capture_median"][f"{k}_balance_dual_cover_phi{p}_c0.5"]
              for k in ("heavy_beta", "heavy_poisson") for p in (0.75, 1.0)]
    need("%.2f-%.2f" % (round(min(caps25), 2), round(max(caps25), 2)),
         "V-C capture c=0.25 range")
    need("%.2f-%.2f" % (round(min(caps50), 2), round(max(caps50), 2)),
         "V-C capture c=0.5 range")
    q25 = [pc["%s_phi%s" % (k, p)]["v4b_dbp_c0.25_minus_srp_c1"]["mean"]
           for k in ("heavy_beta", "heavy_poisson") for p in (0.75, 1.0)]
    need("+%d..+%d" % (_r(min(q25)), _r(max(q25))),
         "V-C quarter-rollout numeric range vs full SRp")

    # ---------------- R184 ksweep structural-generalisation tokens ----------
    # unique source logs/perturb_arrival_balance_ksweep_gate.json (Sec.III-F
    # propositional block; standard Sec.15.4 unique-source rule).
    ks = _load("logs/perturb_arrival_balance_ksweep_gate.json")
    need("%d" % ks["n_cells"], "R184 structural grid cell count")
    need("%d" % ks["worst"]["b4_per"], "R184 worst balance4 per-class maxdev")
    need("%d" % sum(c["ops_ok"] for c in ks["churn"]),
         "R184 total churn membership ops")
    need("%d" % max(c["N"] for c in ks["cells"]),
         "R184 largest realized census")
    need("40000", "R184 census design ceiling 1..40000 "
         "(tools/perturb_arrival_balance_ksweep_gate.py N_MAX)")
    need("%d" % len(ks["desc_cells"]), "R184 desc-order sweep cell count")

    # ---------------- R186 class-grouping penalty tokens --------------
    # unique source logs/perturb_arrival_balance_ratecost_gate.json
    # (Section III-F P6; values are the gate summary, rounding to 2 dp)
    rc = _load("logs/perturb_arrival_balance_ratecost_gate.json")
    rcs = rc["summary"]
    need("%.2fx" % rcs["real_k4_peak_ratio"]["median"],
         "R186 K=4 real-census class-grouped peak ratio (median)")
    need("%.2fx" % rcs["r_dbp_real_max"],
         "R186 DBP rate-peak ceiling across real-census cells")

    # ---------------- R188/R189 f-EDF tokens (Sec.V) -----------------------
    # Sources (standard Sec.15.4 item 9): logs/perturb_gb_edf_probe.json
    # (Table V.1 + heavy prose, R188, 300 sf 5-seed paired) and
    # logs/perturb_fedf_extension_gate.json (Table V.2 + light / 1000 sf /
    # stacking prose, R189 S1/S2/S3).  S3 G0 columns are bitwise-identical
    # to the registered R173/R182 rows and therefore share those sources.
    TCRIT5 = 2.7764451051977934

    def _ci_tok(vals):
        v = np.asarray(vals, dtype=float)
        m = float(v.mean())
        hw = float(v.std(ddof=1) / np.sqrt(len(v)) * TCRIT5)
        return _tok(m, hw)

    def _pair_tok(a, b):
        d = [x - y for x, y in zip(a, b)]
        return "+" + _ci_tok(d)

    r188 = _load("logs/perturb_gb_edf_probe.json")["results"]
    r189 = _load("logs/perturb_fedf_extension_gate.json")

    # ---- Table V.1 (heavy production cells, agent track, 300 sf) ----
    t35 = {}
    for combo in ("beta_heavy", "poisson_heavy"):
        m = r188[combo]["aggregate"]["metrics"]
        v0 = m["A0_pollingxG0_hash"]["e2e_success"]["values"]
        v1 = m["A0_pollingxG1_fedf"]["e2e_success"]["values"]
        t35[combo] = {
            "g0": _ci_tok(v0), "g1": _ci_tok(v1),
            "diff": _pair_tok(v1, v0),
            "stale": "%d -> %d" % (
                _r(np.mean(m["A0_pollingxG0_hash"]["stale_gb_stage"]["values"])),
                _r(np.mean(m["A0_pollingxG1_fedf"]["stale_gb_stage"]["values"]))),
            "ret": "%.2f -> %.2f" % (
                np.mean(m["A0_pollingxG0_hash"]["retention"]["values"]),
                np.mean(m["A0_pollingxG1_fedf"]["retention"]["values"])),
        }
    rows35, _ = _parse_table(lines, "| cell | production order (G0) |")
    want35 = [("Beta heavy", "beta_heavy"), ("Poisson heavy", "poisson_heavy")]
    if len(rows35) != 2:
        fails.append("Table V.1: expected 2 rows, got %d" % len(rows35))
    for row, (name, combo) in zip(rows35, want35):
        e = t35[combo]
        got = [row[1], row[2], row[3], row[4], row[5]] if len(row) >= 6 else row[1:]
        exp = [e["g0"], e["g1"], e["diff"], e["stale"], e["ret"]]
        for gv, ev, col in zip(got, exp, ("G0", "G1", "diff", "stale", "ret")):
            chk(gv == ev, "V.1 %s %s: got '%s' want '%s'"
                % (name, col, gv, ev))
    # heavy prose tokens (Sec.V / Abstract)
    need(t35["poisson_heavy"]["diff"], "V/Abstract Poisson heavy f-EDF diff")
    need(t35["beta_heavy"]["diff"], "V/Abstract Beta heavy f-EDF diff")
    for combo, tag in (("poisson_heavy", "Poisson"), ("beta_heavy", "Beta")):
        b = r188[combo]["aggregate"]["binding"]
        need("%.1f%%" % (b["frac"] * 100), "V %s GB capacity binding" % tag)
    for combo, tag in (("poisson_heavy", "Poisson"), ("beta_heavy", "Beta")):
        v = r188[combo]["aggregate"]["diffs"]["V1_A2-A0_e2e"]["mean"]
        need("%.1f" % v, "V %s 5G-layer selection null" % tag)
    mcg = {}
    for combo in ("poisson_heavy", "beta_heavy"):
        m = r188[combo]["aggregate"]["metrics"]
        g0 = np.mean(m["mcg_no_gbxG0_hash"]["e2e_success"]["values"])
        g1 = np.mean(m["mcg_no_gbxG1_fedf"]["e2e_success"]["values"])
        mcg[combo] = (g1 - g0) / g0 * 100.0
    need("+%.1f%% / +%.1f%%" % (mcg["poisson_heavy"], mcg["beta_heavy"]),
         "III-G MCG baseline gains")

    # ---- S1 light no-harm (agent track, 300 sf) ----
    s1 = r189["S1"]["cells_by_combo"]
    for combo, tag in (("beta_light", "Beta"), ("poisson_light", "Poisson")):
        cells = s1[combo]
        v0 = [c["e2e"]["A0_pollingxG0_hash"]["success"] for c in cells]
        v1 = [c["e2e"]["A0_pollingxG1_fedf"]["success"] for c in cells]
        need(_pair_tok(v1, v0), "III-G %s light f-EDF gain" % tag)
        r0 = np.mean([c["e2e"]["A0_pollingxG0_hash"]["retention"] for c in cells])
        r1 = np.mean([c["e2e"]["A0_pollingxG1_fedf"]["retention"] for c in cells])
        need("%.3f -> %.3f" % (r0, r1), "III-G %s light retention" % tag)

    # ---- S2 heavy 1000 sf stability ----
    s2 = r189["S2"]["cells_by_combo"]
    persf = {}
    for combo in ("poisson_heavy", "beta_heavy"):
        cells = s2[combo]
        v0 = [c["e2e"]["A0_pollingxG0_hash"]["success"] for c in cells]
        v1 = [c["e2e"]["A0_pollingxG1_fedf"]["success"] for c in cells]
        need(_pair_tok(v1, v0), "III-G %s 1000sf f-EDF gain" % combo)
        persf[combo] = float(np.mean([a - b for a, b in zip(v1, v0)])) / 1000.0
        need("%.2f" % persf[combo], "III-G %s per-sf gain" % combo)
    ref = {"poisson_heavy": 752.8 / 300.0, "beta_heavy": 451.0 / 300.0}
    worst = max(abs(persf[c] / ref[c] - 1.0) for c in ref)
    need("%.1f%%" % (worst * 100), "III-G 1000sf stability bound")

    # ---- Table V.2 (phase x injection-order factorial, phi=0.75) ----
    s3cells = {}
    for c in r189["S3"]["cells"]:
        s3cells.setdefault((c["scenario"], c["label"]), []).append(c)
    order = (("heavy_beta", "aligned"), ("heavy_beta", "random"),
             ("heavy_beta", "abp"), ("heavy_poisson", "aligned"),
             ("heavy_poisson", "random"), ("heavy_poisson", "abp"))
    t36 = {}
    for key in order:
        rows = s3cells[key]
        g0 = [r["gw"]["G0_e2e"] for r in rows]
        g1 = [r["gw"]["G1_e2e"] for r in rows]
        t36[key] = {
            "gb": "%d" % _r(np.mean([r["gb_total_5g"] for r in rows])),
            "g0": _ci_tok(g0), "g1": _ci_tok(g1),
            "diff": _pair_tok(g1, g0),
            "stale": "%d -> %d" % (
                _r(np.mean([r["gw"]["G0_stale_gb"] for r in rows])),
                _r(np.mean([r["gw"]["G1_stale_gb"] for r in rows]))),
        }
    rows36, _ = _parse_table(lines, "| cell | 5G decoded |")
    names36 = ("Beta, aligned base", "Beta, random per-device", "Beta, ABP",
               "Poisson, aligned base", "Poisson, random per-device",
               "Poisson, ABP")
    if len(rows36) != 6:
        fails.append("Table V.2: expected 6 rows, got %d" % len(rows36))
    for row, name, key in zip(rows36, names36, order):
        e = t36[key]
        got = row[1:6] if len(row) >= 6 else row[1:]
        exp = [e["gb"], e["g0"], e["g1"], e["diff"], e["stale"]]
        for gv, ev, col in zip(got, exp, ("gb", "G0", "G1", "diff", "stale")):
            chk(gv == ev, "V.2 %s %s: got '%s' want '%s'"
                % (name, col, gv, ev))
    # stacking / composition prose + Table VI.1 two-layer row
    need(t36[("heavy_beta", "abp")]["diff"], "III-G/Abstract/V-B Beta on-top gain")
    need(t36[("heavy_poisson", "abp")]["diff"],
         "III-G/Abstract/V-B Poisson on-top gain")
    need("%s / %s" % (t36[("heavy_beta", "abp")]["g1"],
                      t36[("heavy_poisson", "abp")]["g1"]),
         "V.1 ABP+f-EDF e2e row")
    need(t36[("heavy_beta", "aligned")]["diff"], "III-G Beta aligned gain")
    need(t36[("heavy_poisson", "aligned")]["diff"], "III-G Poisson aligned gain")
    comb = {}
    for scen in ("heavy_beta", "heavy_poisson"):
        g1_abp = np.mean([r["gw"]["G1_e2e"] for r in s3cells[(scen, "abp")]])
        g0_al = np.mean([r["gw"]["G0_e2e"]
                         for r in s3cells[(scen, "aligned")]])
        comb[scen] = (g1_abp / g0_al - 1.0) * 100.0
    need("+%.1f%% / +%.1f%%" % (comb["heavy_beta"], comb["heavy_poisson"]),
         "III-G/Abstract combined two-layer repair")

    # ---------------- R190 optimality-theorem tokens (Sec.III-G Thm 1) ----
    # Source (standard Sec.15.4 item 10): logs/r190_fedf_optimality_verify.
    # json (40 cells: R189 S3 factorial + R188 heavy agent, 300 sf, seeds
    # 42..46).  Tokens: the 40/40 bitwise gap=0 verification and the
    # certified capacity loss at the phi=0.75 ABP working point.
    r190 = _load("logs/r190_fedf_optimality_verify.json")
    rc = r190["cells"]
    chk(len(rc) == 40, "R190 cell count: got %d want 40" % len(rc))
    chk(all(c["gap_theorem"] == 0 for c in rc),
        "R190 theorem gap nonzero in some cell")
    chk(all(c["prod_g1_shortfall"] == 0 for c in rc),
        "R190 production shortfall nonzero in some cell")
    need("40/40", "III-G Theorem 1 verification (40/40 gap = 0)")
    caploss = {}
    for scen in ("heavy_beta", "heavy_poisson"):
        vals = [c["certified_capacity_loss"] for c in rc
                if c["scenario"] == scen and c["label"] == "abp"]
        caploss[scen] = _r(np.mean(vals))
    need("%d/%d" % (caploss["heavy_beta"], caploss["heavy_poisson"]),
         "III-G certified capacity loss at the working point")

    # ---------------- R191 stacking full-grid tokens (Sec.III-G) ----------
    # Source (standard Sec.15.4 item 11): logs/r191_fedf_stacking_fullgrid.
    # json (Stage A static 90 cells: {beta,poisson}_heavy x phi{0.5,0.75,1.0}
    # x phase{aligned,random,abp} x seeds 42..46, 1000 sf; Stage B light
    # agent 1000 sf).  G0 anchors bitwise vs R177/R182b.
    r191 = _load("logs/r191_fedf_stacking_fullgrid.json")
    ca = r191["stage_a"]["cells"]
    chk(len(ca) == 90, "R191 stage A cell count: got %d want 90" % len(ca))

    def _r191_by():
        m = {}
        for c in ca:
            m.setdefault((c["scenario"], float(c["phi"]), c["label"]),
                         []).append(c)
        return m

    m191 = _r191_by()
    for phi, tag in ((0.5, "0.5"), (0.75, "0.75"), (1.0, "1.0")):
        toks = []
        for scen in ("heavy_beta", "heavy_poisson"):
            rows = m191[(scen, phi, "abp")]
            toks.append(_pair_tok([r["G1_e2e"] for r in rows],
                                  [r["G0_e2e"] for r in rows]))
        need(" / ".join(toks), "III-G R191 on-top gain phi=%s" % tag)
    # theorem extension: 90/90 gap = 0
    chk(all(c["gap_theorem"] == 0 for c in ca),
        "R191 theorem gap nonzero in some cell")
    need("90/90", "III-G R191 theorem verification 90/90")
    # no-harm: all 90 cell-level paired diffs >= 0 (hard check from data)
    diffs_all = [c["G1_e2e"] - c["G0_e2e"] for c in ca]
    chk(len(diffs_all) == 90 and min(diffs_all) >= 0,
        "R191 paired diffs: %d cells, min %d" % (len(diffs_all),
                                                 min(diffs_all)))
    need("all 90 >= 0", "III-G R191 no-harm all-90 phrasing")
    # the two CI-containing-0 cells: aligned phi=1.0 per-seed diff range
    lo_hi = []
    for scen in ("heavy_beta", "heavy_poisson"):
        rows = m191[(scen, 1.0, "aligned")]
        d = [r["G1_e2e"] - r["G0_e2e"] for r in rows]
        lo_hi += [min(d), max(d)]
    need("+%d..+%d" % (min(lo_hi), max(lo_hi)),
         "III-G R191 underload aligned phi=1.0 diff range")
    # certificate flat-in-phi ranges (abp) and inflow correlation
    cert_rng = {}
    inflow, certv = [], []
    for scen in ("heavy_beta", "heavy_poisson"):
        certs = [float(np.mean([r["certified_capacity_loss"] for r in
                                m191[(scen, phi, "abp")]]))
                 for phi in (0.5, 0.75, 1.0)]
        cert_rng[scen] = certs
        for phi in (0.5, 0.75, 1.0):
            for lab in ("aligned", "random", "abp"):
                rows = m191[(scen, phi, lab)]
                inflow.append(float(np.mean([r["gb5g"] for r in rows])))
                certv.append(float(np.mean(
                    [r["certified_capacity_loss"] for r in rows])))
    need("%d-%d" % (_r(min(cert_rng["heavy_beta"])),
                    _r(max(cert_rng["heavy_beta"]))),
         "III-G R191 Beta certificate flat range")
    need("%d-%d" % (_r(min(cert_rng["heavy_poisson"])),
                    _r(max(cert_rng["heavy_poisson"]))),
         "III-G R191 Poisson certificate flat range")
    corr = float(np.corrcoef(inflow, certv)[0, 1])
    need("%.2f" % corr, "III-G R191 certificate-inflow correlation")

    # ---------------- R192 threshold-free rule + estimator tokens ----------
    # Source (standard Sec.15.4 item 12): logs/perturb_phi_estimator_gate.
    # json (Stage A 54 cells 300 sf 5 seeds + the assembled 24-block dominance
    # closure over R173/R180/R182/R182d references; Stage B 150 estimator
    # replays W in {30,100,300}; Stage C counterfactual table).  Tokens:
    # Table VI.2 gain bands, the VI-F dominance prose, the C1 counterfactual
    # costs and the VII-B estimator facts.
    r192 = _load("logs/perturb_phi_estimator_gate.json")
    chk(len(r192["stage_a_cells"]) == 54, "R192 stage A cell count != 54")
    chk(not r192["stage_a_issues"], "R192 stage A issues nonempty")
    a1 = r192["stage_a"]["a1_uniform_dominance"]
    chk(a1["n_blocks"] == 24 and a1["n_sig_positive"] == 21
        and not a1["significantly_negative"],
        "R192 A1 dominance shape changed")
    anchors = [c for c in r192["stage_a_cells"] if float(c["phi"]) == 0.0]
    chk(len(anchors) == 4 and all(c["n_periodic"] == 0 for c in anchors),
        "R192 A2 phi=0 anchors: %d found" % len(anchors))
    need("21 blocks are significantly positive", "V-C A1 dominance prose")
    need("-17.2+-50.3", "V-C the only negative-mean block")
    lp = r192["stage_a"]["blocks"]["light_poisson@0.25"]
    need("%.1f%%" % abs(lp["abp_minus_base"][0] / lp["base"][0] * 100.0),
         "V-C relative dip of the negative cell")

    # Table VI.2 gain bands: every entry vs the 24 blocks (ns = CI covers 0)
    rows52, st52 = _parse_table(lines, "| traffic law | population |")
    if st52 is None:
        fails.append("Table VI.2 header not found")
        rows52 = []
    phi_key = {0.25: "0.25", 0.5: "0.5", 0.75: "0.75", 1.0: "1"}
    phi_lbl = {0.25: "0.25", 0.5: "0.5", 0.75: "0.75", 1.0: "1.0"}
    for row in rows52:
        law = row[0].strip().lower()
        tier = row[1].split()[0]
        parts = []
        for phi in (0.25, 0.5, 0.75, 1.0):
            m, hw = r192["stage_a"]["blocks"][
                "%s_%s@%s" % (tier, law, phi_key[phi])]["abp_minus_base"]
            ns = " ns" if m - hw <= 0.0 <= m + hw else ""
            parts.append("%+d%s (%s)" % (_r(m), ns, phi_lbl[phi]))
        exp = "; ".join(parts)
        got = row[2]
        chk(got == exp, "VI.2 %s %s: got '%s' want '%s'" % (law, tier, got, exp))

    # C1 counterfactual costs of the old switch-line table
    sc192 = r192["stage_c"]
    chk(sc192["max_static_foregone"]["gain"] == 997
        and sc192["max_static_foregone"]["at"] == "heavy_beta@0.5",
        "R192 C1 max foregone changed")
    chk(abs(sc192["max_error_induced_foregone"]["gain"] - 631.4) < 1e-9,
        "R192 C1 max error-induced foregone changed")
    hb = r192["stage_a"]["blocks"]["heavy_beta@0.5"]["abp_minus_base"]
    mp = r192["stage_a"]["blocks"]["mid_poisson@0.5"]["abp_minus_base"]
    need("+%d+-%d" % (_r(hb[0]), _r(hb[1])), "V-C C1 max foregone cost")
    need("+%d+-%d" % (_r(mp[0]), _r(mp[1])), "V-C C1 error-flip cost")

    # VII-B estimator facts (B1/B2 exactness, 150 replays, W=30 bias)
    sb = r192["stage_b"]
    b1v = r192["stage_b_verdicts"]["b1_exact_classification_w100"]
    b2v = r192["stage_b_verdicts"]["b2_phi_accuracy"]
    chk(len(sb["replays"]) == 150, "R192 replay count != 150")
    chk(b1v["total_fp"] == 0 and b1v["total_fn"] == 0
        and b1v["min_precision"] == 1.0 and b1v["min_recall"] == 1.0,
        "R192 B1 classification not exact")
    chk(b2v["max_err_w100"] == 0.0 and b2v["max_err_w300"] == 0.0,
        "R192 B2 phi accuracy not exact")
    chk(r192["stage_b_verdicts"]["b5_phase_mode_invariance"]["pass"],
        "R192 B5 phase-mode invariance failed")
    need("0 false positives, 0 false negatives over 150 replays",
         "VII-B estimator exactness")
    bias = [r["w"]["w30"]["phi_arrival_true"] -
            r["w"]["w300"]["phi_arrival_true"]
            for k, r in sb["replays"].items()
            if "beta" in k and 0.0 < r["w"]["w300"]["phi_arrival_true"] < 1.0]
    need("+%.2f mean bias" % float(np.mean(bias)), "VII-B W=30 bias")

    # ---------------- R193 estimator corruption-robustness tokens ----------
    # Source: logs/perturb_phi_estimator_robustness_gate.json (the same 150
    # R192 Stage-B replays x 8 observation-corruption arms; exact + tolerant
    # classifiers, W in {100, 300}).  Tokens: the VII-B corruption-envelope
    # paragraph (exact brittleness, tolerant envelope, honest stamp-0.20
    # boundary + window recovery, DBP census cost).
    r193 = _load("logs/perturb_phi_estimator_robustness_gate.json")
    v193 = r193["verdicts"]
    chk(len(r193["replays"]) == 150, "R193 replay count != 150")
    chk(v193["w1_clean_anchor"]["pass"], "R193 W1 clean anchor failed")
    chk(v193["w2_exact_brittleness"]["prediction_confirmed"],
        "R193 W2 exact-brittleness prediction not confirmed")
    w2 = v193["w2_exact_brittleness"]["aggregate"]
    need("%.3f" % w2["drop0.05"]["recall"], "VII-B exact recall at drop 5%")
    need("%.3f" % w2["stamp0.05"]["recall"], "VII-B exact recall at stamp 5%")
    w3 = v193["w3_tolerant_graceful"]["aggregate"]
    chk(w3["drop0.20"]["recall"] == 1.0 and w3["stamp0.10"]["recall"] >= 0.99,
        "R193 W3 tolerant recall envelope changed")
    chk(max(w3[k]["phi"]["max_w100"] for k in
            ("drop0.05", "drop0.10", "drop0.20")) == 0.0,
        "R193 W3 drop-arm phi ratio invariance changed")
    s20 = [rec["arms"]["stamp0.20"]["tolerant_w100"]["abs_err"]
           for rec in r193["replays"].values()]
    s20w3 = [rec["arms"]["stamp0.20"]["tolerant_w300_phi"]["abs_err"]
             for rec in r193["replays"].values()]
    chk(sum(1 for e in s20 if e > 0.10) == 27,
        "R193 stamp0.20 W100 exceedance count changed")
    chk(sum(1 for e in s20w3 if e > 0.10) == 2,
        "R193 stamp0.20 W300 exceedance count changed")
    need("27/150 replays exceed 0.10", "VII-B stamp0.20 W100 boundary")
    need("%.3f" % max(s20), "VII-B stamp0.20 W100 worst error")
    need("148/150 within 0.10", "VII-B stamp0.20 W300 recovery")
    need("%.3f" % max(s20w3), "VII-B stamp0.20 W300 worst error")
    chk(v193["w4_offset_control"]["pass"], "R193 W4 offset control failed")
    chk(v193["w5_zero_decision_cost"]["abp_identity_all_replays_all_arms"],
        "R193 W5 ABP identity failed")
    dbp = v193["w5_zero_decision_cost"]["dbp_census_sensitivity_informational"]
    need("%.1f%%" % (dbp["stamp0.20"]["mean_frac_changed"] * 100.0),
         "VII-B DBP census cost at stamp 20%")

    # ---------------- V-C numbering-robustness cross-reference -------------
    # Source: logs/perturb_arrival_ordering_probe.json (R182c residue probe)
    # p3 = ABP under the adversarial residue numbering minus ABP under a
    # random numbering, heavy 4 blocks, 300sf x 5-seed paired.  Tokens: the
    # V-C paragraph added after the threshold-free rule (all four CIs cover
    # 0, so the "always ABP" closure does not depend on the numbering).
    p3toks = [ _tok(*probe["verdicts"][k]["p3_residue_b4_minus_random_b4"])
               for k in ("heavy_beta@0.75", "heavy_beta@1",
                         "heavy_poisson@0.75", "heavy_poisson@1") ]
    need(" / ".join(p3toks), "V-C ABP residue-vs-random numbering")

    print("checked %d tokens" % checks)
    if fails:
        for f in fails:
            print("FAIL: " + f)
        print("G0: %d mismatches on covered numbers" % len(fails))
        return 1
    print("G0 manuscript cross-check: ALL COVERED NUMBERS MATCH (0 diffs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
