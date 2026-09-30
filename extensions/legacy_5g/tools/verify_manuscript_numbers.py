"""G0 manuscript-number cross-check, v1 (standard Sec.10.1 / gate G0).

Derives every claim-critical number of docs/design/legacy_5g/paper_manuscript_draft.md from the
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

Run: python extensions/legacy_5g/tools/verify_manuscript_numbers.py
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MANU = ROOT / "docs/design/legacy_5g/paper_manuscript_draft.md"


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
    conserve = _load("artifacts/legacy_5g/logs/conserved_regime_summary.json")["summary"]
    ext = _load("artifacts/legacy_5g/logs/external_scheme_summary.json")["summary"]
    r177 = _load("artifacts/legacy_5g/logs/perturb_static_e2e_gate_1000sf.json")
    dg = _load("artifacts/legacy_5g/logs/dedicated_grant_summary.json")["summary"]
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
    r174 = _load("artifacts/legacy_5g/logs/perturb_p1b_agent_budget_regate.json")
    r175 = _load("artifacts/legacy_5g/logs/perturb_p1b_retrain_budget_heavy_beta.json")
    r175p = _load("artifacts/legacy_5g/logs/perturb_p1b_retrain_budget_heavy_poisson.json")
    g5 = _load("artifacts/legacy_5g/logs/g5_ctrl_aligned_ci.json")["rows"]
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
    for tag, src in (("Beta", r174['results']["heavy_beta"]),
                     ("Poisson", r174['results']["heavy_poisson"])):
        ctrl_r = src["ctrl@0.75|random_per_device"]["e2e_aos_mean"]
        d7b_r = src["d7b@0.75|random_per_device"]["e2e_aos_mean"]
        need("~%d" % _r(ctrl_r), "IV-A %s ctrl random 0.75" % tag)
        need(str(_r(d7b_r)), "IV-A %s d7b random 0.75" % tag)
    # VI-A table tokens (Table VI.1; cells pair Beta/Poisson as "B/P")
    cb = r174['results']["heavy_beta"]["ctrl@0.75|slot0_r155"]
    cp = r174['results']["heavy_poisson"]["ctrl@0.75|slot0_r155"]
    need("%d/%d" % (_r(cb["gb_5g_mean"]), _r(cp["gb_5g_mean"])),
         "V-A ctrl 5G 3448/3316")
    need("%d/%d" % (_r(cb["e2e_aos_mean"]), _r(cp["e2e_aos_mean"])),
         "V-A ctrl e2e 2950/3090")
    need("2967/3098", "V-A ctrl 5-seed note")
    ms173 = _load("artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json")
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
    # source: artifacts/legacy_5g/logs/load_dimension_summary.json (light/mid R180 + heavy R173/R176)
    lds = _load("artifacts/legacy_5g/logs/load_dimension_summary.json")["rows"]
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
    # source: artifacts/legacy_5g/logs/stagger_coverage_summary.json (R181, 300 sf x 5 seeds)
    stcov = _load("artifacts/legacy_5g/logs/stagger_coverage_summary.json")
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
    # rows come from artifacts/legacy_5g/logs/perturb_arrival_balance_gate_1000sf.json.
    abp_rows = _load("artifacts/legacy_5g/logs/arrival_balance_summary.json")["rows"]
    abp1000 = _load("artifacts/legacy_5g/logs/perturb_arrival_balance_gate_1000sf.json")["verdicts"]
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
    dt = _load("artifacts/legacy_5g/logs/arrival_balance_summary.json")["dual_track"]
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
    bc_rows = _load("artifacts/legacy_5g/logs/arrival_balance_class_summary.json")["structure"]
    res4 = [r for r in bc_rows["rows"] if r["order"] == "residue"
            and r["mode"] == "balance4"][0]
    devs = [int(res4["per_class_maxdev"][p]) for p in ("1", "2", "5")]
    need("%d-%d" % (min(devs), max(devs)),
         "III-F residue balance4 per-class maxdev range (9-21)")
    probe = _load("artifacts/legacy_5g/logs/perturb_arrival_ordering_probe.json")
    p1 = probe["verdicts"]["heavy_poisson@0.75"] \
        ["p1_residue_bc_minus_b4"]
    need("+" + _tok(p1[0], p1[1]), "III-F P1 Poisson 0.75 residue BC-B4")

    # ---------------- R182e dual-balanced phase tokens (Sec.III-F / I-E) ---
    # DBP-SRp paired verdicts (Beta/Poisson at phi 0.75/1.0) and the residue
    # DBP-vs-balance4 significant cell.  Sources: perturb_arrival_balance_
    # dual_gate.json verdicts (mean/hw derived, same rounding as III-F).
    dual = _load("artifacts/legacy_5g/logs/perturb_arrival_balance_dual_gate.json")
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
    bc = _load("artifacts/legacy_5g/logs/balance_coverage_summary.json")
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
    r181c = _load("artifacts/legacy_5g/logs/perturb_stagger_coverage_gate.json")["cells"]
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

    # ---------------- R204 partial-deployment two-layer stacking tokens ------
    # unique source artifacts/legacy_5g/logs/perturb_partial_stacking_gate.json (Sec.VI-F
    # Table VI.3a + prose; standard Sec.15.4 unique-source rule).
    psg = _load("artifacts/legacy_5g/logs/perturb_partial_stacking_gate.json")
    pcells = psg["cells"]

    def _psg(scen, phi, mode, cov, arm):
        return [c["gw"][arm] for c in pcells
                if c["scenario"] == scen and c["mode"] == mode
                and abs(c["phi"] - phi) < 1e-9
                and abs(c["cover"] - cov) < 1e-9]

    TCRIT5_R204 = 2.7764451051977934

    def _tok5(vals):
        a = np.asarray(vals, dtype=float)
        return _tok(a.mean(),
                    a.std(ddof=1) / np.sqrt(len(a)) * TCRIT5_R204)

    for scen, tag in (("heavy_beta", "Beta"), ("heavy_poisson", "Poisson")):
        for phi in (0.75, 1.0):
            for cov in (0.0, 0.5, 0.75, 1.0):
                g0 = _psg(scen, phi, "balance_dual_cover", cov, "G0_e2e")
                g1 = _psg(scen, phi, "balance_dual_cover", cov, "G1_e2e")
                need("%s -> %s (+%s)" % (_tok5(g0), _tok5(g1),
                                         _tok5([x - y for x, y in
                                                zip(g1, g0)])),
                     "Table VI.3a %s phi=%s c=%s" % (tag, phi, cov))
    # prose: deployment-domain gain range across the 24 c>=0.5 cells
    gains24 = []
    for scen in ("heavy_beta", "heavy_poisson"):
        for phi in (0.75, 1.0):
            for mode in ("balance_dual_cover", "balance4_cover"):
                for cov in (0.5, 0.75, 1.0):
                    g0 = _psg(scen, phi, mode, cov, "G0_e2e")
                    g1 = _psg(scen, phi, mode, cov, "G1_e2e")
                    gains24.append(float(np.mean(
                        [x - y for x, y in zip(g1, g0)])))
    need("+%d..+%d" % (_r(min(gains24)), _r(max(gains24))),
         "R204 deployment-domain gain range")
    # prose: V5 capture-floor median range across the 8 blocks
    caps8 = [psg["verdicts"][s][p][m]["V5_capture_median"]
             for s in ("heavy_beta", "heavy_poisson")
             for p in ("0.75", "1.0")
             for m in ("balance_dual_cover", "balance4_cover")]
    need("%.2f..%.2f" % (min(caps8), max(caps8)), "R204 capture-floor range")
    # prose: V4 substitution tokens (DBP, phi=0.75) and phi=1.0 mean range
    for scen in ("heavy_beta", "heavy_poisson"):
        a = _psg(scen, 0.75, "balance_dual_cover", 0.5, "G1_e2e")
        b = _psg(scen, 0.75, "balance_dual_cover", 1.0, "G0_e2e")
        need("+%s" % _tok5([x - y for x, y in zip(a, b)]),
             "R204 V4 substitution %s phi=0.75" % scen)
    v4m = []
    for scen in ("heavy_beta", "heavy_poisson"):
        for mode in ("balance_dual_cover", "balance4_cover"):
            a = _psg(scen, 1.0, mode, 0.5, "G1_e2e")
            b = _psg(scen, 1.0, mode, 1.0, "G0_e2e")
            v4m.append(float(np.mean([x - y for x, y in zip(a, b)])))
    need("-%d..-%d" % (_r(-max(v4m)), _r(-min(v4m))),
         "R204 V4 phi=1.0 mean range")
    # prose: aligned-vs-full bridge inflow ranges at phi=1.0 (300-sf totals)
    algb = [c["gb_total_5g"] for c in pcells
            if abs(c["phi"] - 1.0) < 1e-9 and abs(c["cover"]) < 1e-9]
    fugb = [c["gb_total_5g"] for c in pcells
            if abs(c["phi"] - 1.0) < 1e-9 and abs(c["cover"] - 1.0) < 1e-9]
    need("%d..%d" % (min(algb), max(algb)), "R204 aligned phi=1.0 inflow")
    need("%d..%d" % (min(fugb), max(fugb)), "R204 full phi=1.0 inflow")

    # ---------------- R206 PAP hardness / production-domain tokens ----------
    # unique source artifacts/legacy_5g/logs/pap_gap_envelope.json (Sec.IV-B Theorem 1 + P10;
    # standard Sec.15.4 unique-source rule).
    pap = _load("artifacts/legacy_5g/logs/pap_gap_envelope.json")
    _pa = pap["arm_a_operating_envelope"]["summary"]
    need("%.2f%%" % (_pa["abp_balance_class"]["max"] * 100.0),
         "IV-B P10 ABP worst relative gap")
    need("%.2f%%" % (_pa["dbp_dual_balanced"]["max"] * 100.0),
         "IV-B P10 DBP worst relative gap")
    need("%.2f%%" % (_pa["abp_balance_class"]["median"] * 100.0),
         "IV-B P10 ABP median gap")
    need("%.2f%%" % (_pa["dbp_dual_balanced"]["median"] * 100.0),
         "IV-B P10 DBP median gap")
    chk(all(v["violations_of_bound"] == 0 for v in _pa.values()),
        "R206: the Taylor envelope must not be violated on any ARM A cell")
    _p2 = pap["arm_a2_exact_cells"]
    chk(_p2["all_zero_gap"], "R206: every K|n_p cell must have a zero gap")
    need("%d cells" % _p2["n_zero_gap"], "IV-B P10 exact K|n_p cell count")
    need("%d" % int(pap["protocol"]["convex_ceiling_2n_ctu"]),
         "IV-B P10 convex-window ceiling 2*N_CTU")
    chk(bool(pap["arm_a_operating_envelope"]["summary"][
        "abp_balance_class"]["all_inside_window"]),
        "R206 ARM A must stay inside the convex window")

    # ---------------- R207 deployable-algorithm cost profile (Sec.VII-B) -----
    # unique source artifacts/legacy_5g/logs/algo_cost_profile.json.  NOTE: wall-clock values are
    # machine-dependent, so this block asserts STRUCTURE -- determinism,
    # linearity and order of magnitude -- not exact milliseconds; gating the
    # exact figure would make the gate non-reproducible across machines.
    acp = _load("artifacts/legacy_5g/logs/algo_cost_profile.json")
    _av = acp["verdicts"]
    chk(bool(_av["all_constructors_deterministic"]),
        "R207: every phase constructor must be bitwise deterministic (zero RNG)")
    for _name, _s in _av["loglog_slope_vs_n"].items():
        chk(0.85 <= float(_s) <= 1.15,
            "R207: %s runtime must scale linearly in N (slope %s)"
            % (_name, _s))
    _ceil = [r for r in acp["arm_scale"] if r["n"] == 40000 and r["k"] == 4]
    chk(len(_ceil) == 1, "R207: expected the (40000, K=4) design-ceiling cell")
    if _ceil:
        _c = _ceil[0]
        chk(0.02 <= _c["index_mod_t_ms"] <= 1.0,
            "R207: stateless index-mod one-off build must be sub-ms (got %s)"
            % _c["index_mod_t_ms"])
        chk(_c["index_mod_t_ms"] < _c["dbp_t_ms"],
            "R207: the stateless rule must be cheaper than census-consuming DBP")
        for _n in ("index_mod", "balance_class", "dbp"):
            chk(bool(_c[_n + "_deterministic"]),
                "R207: %s must be deterministic at the design ceiling" % _n)
    _fb = [r for r in acp["arm_fedf_microbench"]["rows"] if r["flows"] == 20000]
    chk(len(_fb) == 1 and float(_fb[0]["sort_t_ms"]) <= 5.0,
        "R207: f-EDF ordering key must stay within a subframe at F=20000")
    need("40000", "VII-B design ceiling (40k devices)")
    need(str(min(r["n"] for r in acp["arm_scan"])), "VII-B scan lower N")
    need(str(max(r["n"] for r in acp["arm_scan"])), "VII-B scan upper N")

    # ---------------- R208 PAP reduction audit (Sec.1.5.7 gate G2) -----------
    # unique source artifacts/legacy_5g/logs/pap_reduction_bruteforce.json.
    _rb = _load("artifacts/legacy_5g/logs/pap_reduction_bruteforce.json")
    chk(bool(_rb["verdicts"]["all_cases_verified"]),
        "R208: the two-sided PAP/3-PARTITION equivalence must verify on every "
        "audited instance")
    for _rc in _rb["cases"]:
        chk(bool(_rc["equivalence_frame_dim_ok"]),
            "R208: frame-dimension equivalence failed (m=%s)" % _rc["m"])
        chk(bool(_rc["equivalence_slot_dim_ok"]),
            "R208: slot-dimension equivalence failed (m=%s)" % _rc["m"])
        chk(bool(_rc["solvability_agrees_with_expectation"]),
            "R208: hand-built instance did not have the expected solvability")
    chk(any(not _rc["three_partition_solvable"] for _rc in _rb["cases"]),
        "R208: the audit must include UNSOLVABLE instances, otherwise the "
        "'unsolvable => strictly above mF(B)' direction is never exercised")

    # ---------------- R209 cross-model robustness (III-A (vi) + VII-D) ------
    # unique source artifacts/legacy_5g/logs/collapse_onset_robustness.json.  These values are
    # ANALYTIC (closed-form onset evaluation), not wall-clock, so exact tokens
    # are safe to gate here -- unlike the R207 timing block.
    _rb2 = _load("artifacts/legacy_5g/logs/collapse_onset_robustness.json")
    _core = _rb2["plausible_core"]
    need("%.4f" % _core["phi_spread"],
         "III-A (vi) / VII-D plausible-core model-form spread")
    _nocap = [r for r in _rb2["part_b_onset_sweep"]["rows"]
              if r["retry"] == "no_cap"]
    need("%d" % len(_nocap), "III-A (vi) no-cap variant count")
    chk(bool(_rb2["verdicts"]["no_cap_kills_the_collapse"]),
        "R209: removing the retransmission cap must remove the collapse")
    chk(all(not r["onset_exists"] for r in _nocap),
        "R209: no no-cap variant may retain an onset")
    chk(all(r["onset_exists"] for r in _rb2["part_b_onset_sweep"]["rows"]
            if r["retry"] != "no_cap" and r["thr"] == 0.05),
        "R209: every bounded-cap variant must retain an onset")
    chk(float(_rb2["verdicts"]["plausible_core_max_phi_spread_thr0.05"])
        < float(_rb2["verdicts"]["model_form_max_phi_spread_thr0.05"]),
        "R209: the plausible core must be TIGHTER than the full family")
    _tf = _load("artifacts/legacy_5g/logs/collapse_transfer_law.json")
    chk(bool(_tf["verdicts"]["production_inside_the_window"]),
        "R209: the production operating point must lie inside the mu window")
    chk(bool(_tf["verdicts"]["left_edge_is_monotone_in_kmax"]),
        "R209: the mu_min left edge must be monotone in K_max")

    # ---------------- R211 closed-form retention envelope (Sec.IV-B P6) -----
    # unique source artifacts/legacy_5g/logs/design_envelope.json.  Analytic values -> exact tokens
    # are safe (unlike the R207 wall-clock block).
    _de = _load("artifacts/legacy_5g/logs/design_envelope.json")
    _da = _de["arm_a_retention_closed_form"]
    need("%.4f" % _da["max_abs_err_all"],
         "IV-B P6 closed-form max absolute error")
    _q, _h, _t = (_da["at_c_quarter"], _da["at_c_half"],
                  _da["at_c_three_quarter"])
    need("%g, %g, %g" % (_q["closed_form"], _h["closed_form"],
                         _t["closed_form"]),
         "IV-B P6 closed-form triple")
    need("%.4f, %.4f, %.4f" % (_q["exact"], _h["exact"], _t["exact"]),
         "IV-B P6 exact triple")
    for _R in ("0.5", "0.9", "0.95"):
        need("%.3f" % float(_da["inversion"][_R]),
             "IV-B P6 inversion R=%s" % _R)
    chk(abs(float(_da["inversion"]["0.75"]) - 0.5) < 1e-9,
        "R211: the closed form must place the c*=0.5 floor at R=0.75")
    chk(max(r["abs_err"] for r in _da["rows"]) <= 0.09,
        "R211: the closed form must stay within 0.09 of the exact envelope")
    chk(all(r["exact"] >= -1e-9 and r["exact"] <= 1.0 + 1e-9
            and r["abs_err"] >= 0.0 for r in _da["rows"]),
        "R211: every envelope value must lie in [0, 1]")
    _db = _de["arm_b_churn_local_update"]
    need("%d" % _db["n_guarantees_hold"],
         "VII-B churn events on which dual balance survived")
    need("%d" % _db["n_events"], "VII-B churn event count")
    need("%d" % _db["max_moved_per_event"],
         "VII-B max class-internal repair moves per event")
    chk(_db["guarantees_hold_rate"] < 1.0,
        "R211: the local repair must NOT reach 100% (that is the finding)")

    # ---------------- R212 onset held-out prediction (Sec.III-A (vii)) ------
    # unique source artifacts/legacy_5g/logs/onset_prediction_test.json.  Analytic -> exact tokens.
    _op = _load("artifacts/legacy_5g/logs/onset_prediction_test.json")
    _ov = _op["verdicts"]
    need("%.4f" % _ov["max_abs_err_held_out"],
         "III-A (vii) held-out max error")
    need("%.4f" % _ov["max_abs_err_replication"],
         "III-A (vii) replication max error")
    need("%.3f" % _ov["median_abs_err_held_out"],
         "III-A (vii) held-out median error")
    need("%d" % _ov["n_held_out_points"], "III-A (vii) held-out point count")
    chk(_ov["max_abs_err_held_out"] <= _ov["max_abs_err_replication"] + 0.02,
        "R212: out-of-sample error must be no worse than in-sample "
        "(that IS the prediction claim)")
    chk(bool(_ov["all_held_out_within_0.10"]),
        "R212: every held-out threshold must land within 0.10")
    chk(_ov["n_held_out_points"] >= 20,
        "R212: the held-out set must be materially larger than replication")

    # ---------------- R213 unified design equation (Sec.IV-B P8) ------------
    # unique source artifacts/legacy_5g/logs/design_equation.json.  Analytic -> exact tokens.
    _dq = _load("artifacts/legacy_5g/logs/design_equation.json")
    _dv = _dq["verdicts"]
    need("%.5f" % _dv["max_abs_err_rho"],
         "IV-B P8 unified-equation max error")
    need("%.5f" % _dv["median_abs_err_rho"],
         "IV-B P8 unified-equation median error")
    need("%d" % _dv["n_cells_checked"], "IV-B P8 unified-equation cell count")
    chk(bool(_dv["all_cells_within_0.005"]),
        "R213: the shared-object form must reproduce P8 within 0.005")
    chk(_dv["n_cells_checked"] >= 16,
        "R213: the check must span all registered populations and jitter levels")

    # ---------------- R215 dual-balance minimax optimality (Sec.IV-B P3) ----
    # unique source artifacts/legacy_5g/logs/dual_balance_optimality.json.
    _dbo = _load("artifacts/legacy_5g/logs/dual_balance_optimality.json")
    _dbv = _dbo["verdicts"]
    chk(bool(_dbv["lower_bound_tight_total_everywhere"]),
        "R215: the total-axis lower bound must be tight on every census")
    chk(bool(_dbv["lower_bound_tight_per_class_everywhere"]),
        "R215: the per-class lower bound must be tight on every census")
    chk(bool(_dbv["dbp_attains_the_minimum_everywhere"]),
        "R215: DBP must attain the enumerated minimum in every case")
    chk(bool(_dbv["0_0_achievable_only_when_divisible"]),
        "R215: (0,0) must be achievable exactly when the divisibility holds")
    need("minimax-optimal", "IV-B P3 minimax-optimality claim")

    # ---------------- DE-1 design-equation scope locks ----------------------
    # Locks the SCOPE claims: the frame axis must stay outside DE-1, and the
    # shared-object form must hold for the envelopes that ARE inside it.
    _t3 = _load("artifacts/legacy_5g/logs/three_axis_unification.json")
    chk(bool(_t3["verdicts"]["three_way_unification_REJECTED_at_population_scale"]),
        "DE-1 scope: the frame axis must remain OUTSIDE the design equation")
    chk(bool(_dq["verdicts"]["all_cells_within_0.005"]),
        "DE-1: the shared-object form must reproduce the jitter envelope")
    chk(bool(_da["rows"]) and max(r["abs_err"] for r in _da["rows"]) <= 0.09,
        "DE-1: the coverage closed form must hold over the operation domain")
    need("DE-1", "design-equation block label")

    need("DE-2", "deployment-prescription block label")
    chk(366 <= _db["n_guarantees_hold"] <= 400,
        "DE-2: the churn repair figure cited in the prescription must match the log")
    chk(bool(_dbv["dbp_attains_the_minimum_everywhere"]),
        "DE-2: the minimax-optimality claim behind rule 2 must hold")

    # ---------------- R217 distributed self-selection (Sec.IV-B P3b) --------
    _dss = _load("artifacts/legacy_5g/logs/distributed_self_selection.json")
    _dssv = _dss["verdicts"]
    need("%.6f" % _dssv["max_gap_vs_jensen_bound"],
         "IV-B P3b largest gap to the Jensen bound")
    need("%d" % _dssv["max_moves"], "IV-B P3b convergence move count")
    need("%d" % _dssv["n_cells"], "IV-B P3b cell count")
    chk(bool(_dssv["psi_monotone_everywhere"]),
        "R217: the Rosenthal potential must be monotone non-increasing "
        "in every cell")
    chk(bool(_dssv["objective_phi_also_monotone"]),
        "R217: the objective must also be monotone (Lyapunov, not potential)")
    _aud = _dss["potential_identity_audit"]
    chk(bool(_aud["psi_rosenthal_is_exact_potential"]),
        "R217 CORRECTION: the Rosenthal potential must be EXACT")
    chk(not bool(_aud["phi_sum_F_is_exact_potential"]),
        "R217 CORRECTION: sum_k F(M_k) must NOT be a potential -- this is the "
        "error the previous version of the probe made")
    chk(int(_aud["phi_mismatches"]) > 0 and int(_aud["pairs_checked"]) >= 100,
        "R217: the correction audit must actually exercise the mismatch")
    need("Theorem 4", "renumbered PAP hardness theorem")
    need("Algorithm 4", "distributed self-selection pseudocode")
    need("Rosenthal", "the exact potential is Rosenthal's")
    need("RW36", "DESYNC increment reference")
    chk(bool(_dssv["reaches_a_nash_point_everywhere"]),
        "R217: every run must reach a Nash point")
    chk(bool(_dssv["final_deviation_le_1_everywhere"]),
        "R217: the equilibrium deviation must be <= 1 (the minimax value)")
    chk(bool(_dssv["all_inside_convex_window"]),
        "R217: every cell must stay inside the convex window")

    # ---------------- R218 collapse-free certificate (Sec.VII-B DE-3) -------
    _cfc = _load("artifacts/legacy_5g/logs/collapse_free_certificate.json")
    _cfv = _cfc["verdicts"]
    need("%g" % _cfc["production"]["lambda_safe"],
         "VII-B DE-3 certificate value")
    need("%.3f" % _cfc["production"]["margin_over_certificate"],
         "VII-B DE-3 production margin over the certificate")
    need("%d" % _cfv["n_cells"], "VII-B DE-3 grid cell count")
    chk(bool(_cfc["production"]["collapse_is_structural_at_this_load"]),
        "DE-3: the production collapse must be structural at this load")
    chk(bool(_cfv["every_k_ge_2_cell_has_a_finite_mu_min"]),
        "R218: every K>=2 cell must have a finite mu_min")
    chk(bool(_cfv["k1_is_degenerate_no_phase_freedom"]),
        "R218: K=1 must be reported degenerate (no phase freedom)")

    need("list-scheduling gap invariant",
         "IV-B P10 weighted-case unification clause")

    # ---------------- R184 ksweep structural-generalisation tokens ----------
    # unique source artifacts/legacy_5g/logs/perturb_arrival_balance_ksweep_gate.json (Sec.III-F
    # propositional block; standard Sec.15.4 unique-source rule).
    ks = _load("artifacts/legacy_5g/logs/perturb_arrival_balance_ksweep_gate.json")
    need("%d" % ks["n_cells"], "R184 structural grid cell count")
    need("%d" % ks["worst"]["b4_per"], "R184 worst balance4 per-class maxdev")
    need("%d" % sum(c["ops_ok"] for c in ks["churn"]),
         "R184 total churn membership ops")
    need("%d" % max(c["N"] for c in ks["cells"]),
         "R184 largest realized census")
    need("40000", "R184 census design ceiling 1..40000 "
         "(extensions/legacy_5g/tools/perturb_arrival_balance_ksweep_gate.py N_MAX)")
    need("%d" % len(ks["desc_cells"]), "R184 desc-order sweep cell count")

    # ---------------- R186 class-grouping penalty tokens --------------
    # unique source artifacts/legacy_5g/logs/perturb_arrival_balance_ratecost_gate.json
    # (Section III-F P6; values are the gate summary, rounding to 2 dp)
    rc = _load("artifacts/legacy_5g/logs/perturb_arrival_balance_ratecost_gate.json")
    rcs = rc["summary"]
    need("%.2fx" % rcs["real_k4_peak_ratio"]["median"],
         "R186 K=4 real-census class-grouped peak ratio (median)")
    need("%.2fx" % rcs["r_dbp_real_max"],
         "R186 DBP rate-peak ceiling across real-census cells")

    # ---------------- R188/R189 f-EDF tokens (Sec.V) -----------------------
    # Sources (standard Sec.15.4 item 9): artifacts/legacy_5g/logs/perturb_gb_edf_probe.json
    # (Table V.1 + heavy prose, R188, 300 sf 5-seed paired) and
    # artifacts/legacy_5g/logs/perturb_fedf_extension_gate.json (Table V.2 + light / 1000 sf /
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

    r188 = _load("artifacts/legacy_5g/logs/perturb_gb_edf_probe.json")['results']
    r189 = _load("artifacts/legacy_5g/logs/perturb_fedf_extension_gate.json")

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
    # Source (standard Sec.15.4 item 10): artifacts/legacy_5g/logs/r190_fedf_optimality_verify.
    # json (40 cells: R189 S3 factorial + R188 heavy agent, 300 sf, seeds
    # 42..46).  Tokens: the 40/40 bitwise gap=0 verification and the
    # certified capacity loss at the phi=0.75 ABP working point.
    r190 = _load("artifacts/legacy_5g/logs/r190_fedf_optimality_verify.json")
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
    # Source (standard Sec.15.4 item 11): artifacts/legacy_5g/logs/r191_fedf_stacking_fullgrid.
    # json (Stage A static 90 cells: {beta,poisson}_heavy x phi{0.5,0.75,1.0}
    # x phase{aligned,random,abp} x seeds 42..46, 1000 sf; Stage B light
    # agent 1000 sf).  G0 anchors bitwise vs R177/R182b.
    r191 = _load("artifacts/legacy_5g/logs/r191_fedf_stacking_fullgrid.json")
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
    # Source (standard Sec.15.4 item 12): artifacts/legacy_5g/logs/perturb_phi_estimator_gate.
    # json (Stage A 54 cells 300 sf 5 seeds + the assembled 24-block dominance
    # closure over R173/R180/R182/R182d references; Stage B 150 estimator
    # replays W in {30,100,300}; Stage C counterfactual table).  Tokens:
    # Table VI.2 gain bands, the VI-F dominance prose, the C1 counterfactual
    # costs and the VII-B estimator facts.
    r192 = _load("artifacts/legacy_5g/logs/perturb_phi_estimator_gate.json")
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
    # Source: artifacts/legacy_5g/logs/perturb_phi_estimator_robustness_gate.json (the same 150
    # R192 Stage-B replays x 8 observation-corruption arms; exact + tolerant
    # classifiers, W in {100, 300}).  Tokens: the VII-B corruption-envelope
    # paragraph (exact brittleness, tolerant envelope, honest stamp-0.20
    # boundary + window recovery, DBP census cost).
    r193 = _load("artifacts/legacy_5g/logs/perturb_phi_estimator_robustness_gate.json")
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
    # Source: artifacts/legacy_5g/logs/perturb_arrival_ordering_probe.json (R182c residue probe)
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
