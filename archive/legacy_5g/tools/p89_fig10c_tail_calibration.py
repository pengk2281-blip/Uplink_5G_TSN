"""P89: calibrate the CL AoS tail from paper digitized values (results-
inferred assumption) and validate against ALL Fig.9/10 panels.

METHODOLOGY (user-approved 2026-08-19, with the constraint that all
assumptions must be verified for reasonableness BEFORE production
changes): the 5G-side latency tail is NOT published, but its existence
and magnitude are CONSTRAINED by paper evidence:

  1. Mechanism is public: Eq.(2) g_m(t), Algorithm 3 gate (Eq.13),
     L2209-2212 "AoS discards deadline-exceeding flows -> improves util".
  2. Paper Fig.10(c) digitized (p70): CQF util 98.3->97.6 (miss 1.7->2.4%
     of injected hops), AoS 99.9->99.0 (miss 0.1->1.0%). The tail's size
     is therefore PINNED by the paper's own figure, not free-tuned.
  3. Physics: L261-266 "deadline range can only allow PART of the flows
     to retransmit with GB" (GB polling 4ms > CL 2ms deadline) -- a
     deadline-crossing 5G-side tail is the paper's own physics.
  4. Cross-consistency: one tail simultaneously explains (a) Fig.9(a)
     AoS==CQF success, (b) Fig.10(a) AoS latency 1-2us BELOW CQF,
     (c) Fig.10(c) CQF/AoS miss rates, (d) miss rates GROWING with load
     (= gateway wait growth, no extra knob needed).

ANALYTIC CALIBRATION (no grid search):
  cl_la flow mix: CL 60% (hop avg 4), LA 40% (hop avg 5)
    -> CL hop share of injected hops = 2.4/4.4 = 0.545
  Band A (aos = 15-hop): passes gate (aos+hop=15<=16), meets deadline
    only at gw_wait=0 -> misses iff wait>=1 (wait grows with load).
    AoS miss @60k ~= A * P(wait>=1) * 0.545 ~= 1.0%  ->  A = 1.8%
  Band B (aos = 17-hop): gate-blocked (17>16); CQF injects & always
    misses; AoS never injects. CQF-only miss = B * 0.545 = 1.4% -> B = 2.6%
  Total CL tail = 4.4% of CL flows. Band values are per-flow hop-relative
  ("1 slot past the deadline margin" / "1 slot past the gate margin"),
  deterministic by flow_id (same hash family as stratified_with_tail).
  The SAME per-flow-type tail applies in es_cl (CL is 20% there) --
  unified by flow type, NOT scene-adapted.

PRE-REGISTERED ADOPTION CRITERIA (must ALL hold for the calibrated config):
  C1: Fig.10(c) mean|err| improves by >= 1.0 pp vs baseline.
  C2: No other panel (Fig.9a/9b/10a/10b/10d mean|err|) degrades by
      more than 1.0 (pp for util, % for success/latency).
  C3: Composite (mean of the 6 panel mean|err|) decreases.

Probe only -- production fig910.py is NOT modified. Monkeypatching
fig910.gateway_aos_slots is scoped to this process.
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import reproduction.fig910 as f910  # noqa: E402
from reproduction.core.system_model_v3 import FlowType, SystemParameters  # noqa: E402

X12 = [5000 * (i + 1) for i in range(12)]
IDX6 = [1, 3, 5, 7, 9, 11]  # 10k..60k (digitized paper points)

# Paper digitized references (p70/p77/p87, Beta/Poisson labels corrected)
PAPER9 = {
    "cl_la": {
        "beta": {"cqf": [9432, 14285, 16005, 16956, 17584, 18091],
                 "aos": [9624, 14530, 16275, 17253, 17890, 18335]},
        "poisson": {"cqf": [10000, 19068, 22891, 23397, 23424, 23441],
                    "aos": [9624, 18806, 23179, 23764, 23808, 23808]},
    },
    "es_cl": {
        "beta": {"cqf": [6610, 7261, 7962, 8363, 8613, 8822],
                 "aos": [5125, 11392, 12351, 13553, 14296, 14830]},
        "poisson": {"cqf": [5309, 9873, 11233, 11167, 11083, 11041],
                    "aos": [5426, 10658, 15589, 19110, 20579, 20804]},
    },
}
PAPER10 = {
    "cl_la": {
        "beta": {"cqf": [643, 690, 710, 733, 740, 742],
                 "aos": [644, 689, 708, 732, 739, 742]},
        "poisson": {"cqf": [628, 661, 704, 713, 716, 719],
                    "aos": [627, 658, 708, 711, 717, 718]},
        "util_cqf": [98.3, 98.1, 97.7, 97.6, 97.6, 97.6],
        "util_aos": [99.9, 99.6, 99.2, 98.9, 99.1, 99.0],
    },
    "es_cl": {
        "beta": {"cqf": [564, 605, 622, 646, 653, 655],
                 "aos": [548, 572, 595, 607, 613, 631]},
        "poisson": {"cqf": [551, 583, 578, 626, 630, 632],
                    "aos": [548, 552, 564, 587, 620, 620]},
        "util_cqf": [53.2, 51.2, 48.1, 47.2, 46.8, 46.7],
        "util_aos": [99.6, 99.0, 97.0, 93.7, 90.0, 88.5],
    },
}

CONFIGS = [
    ("c0_baseline", None, None),        # production stratified_frame
    ("c1_calibrated", 0.018, 0.026),    # A=1.8%, B=2.6% (analytic)
    ("c2_allA", 0.044, 0.0),            # ablation: all wait-sensitive
    ("c3_allB", 0.0, 0.044),            # ablation: all gate-blocked
]


def make_tail_gateway_aos(band_a_frac: float, band_b_frac: float):
    """Replacement for fig910.gateway_aos_slots: stratified_frame core
    plus a CLOSED_LOOP-only AoS tail in two hop-relative bands."""
    def fn(params, flow, model=f910.DEFAULT_GATEWAY_AOS_MODEL, age_mod=None):
        core_mod = age_mod if age_mod is not None else (params.T_frame + 2)
        core = int((flow.flow_id * 7) % core_mod)
        if flow.flow_type == FlowType.CLOSED_LOOP:
            h = f910._tsn_hop_slots(flow)
            mixed = (flow.flow_id * 37 + (flow.flow_id // 11) * 17 + 5) % 10000
            a_thr = int(round(band_a_frac * 10000))
            b_thr = a_thr + int(round(band_b_frac * 10000))
            if mixed < a_thr:
                return max(core, 15 - h)   # band A: gate-pass, miss iff wait>=1
            if mixed < b_thr:
                return max(core, 17 - h)   # band B: gate-blocked, CQF-only miss
        return core
    return fn


def pct_err(repro, paper):
    return [round((r / p - 1) * 100, 1) if p else 0.0
            for r, p in zip(repro, paper)]


def pp_err(repro, paper):
    return [round(r - p, 2) for r, p in zip(repro, paper)]


def mabs(e):
    return round(sum(abs(x) for x in e) / len(e), 2) if e else 0.0


def main() -> int:
    params = SystemParameters()
    original_fn = f910.gateway_aos_slots
    report = {}
    panel_means = {}

    for name, a_frac, b_frac in CONFIGS:
        if a_frac is None:
            f910.gateway_aos_slots = original_fn
        else:
            f910.gateway_aos_slots = make_tail_gateway_aos(a_frac, b_frac)
        print(f"\n########## {name} (A={a_frac}, B={b_frac}) ##########")
        res = f910.run_tsn_per_flow_type(
            params, injection_counts=X12, num_subframes=1000, num_trials=2)

        cfg = {"curves": {}, "panels": {}}
        panels = {}

        # -- Fig.9(a)/(b): success counts (4 curves each) --
        for group, panel in (("cl_la", "fig9a"), ("es_cl", "fig9b")):
            errs = []
            for dist in ("beta", "poisson"):
                for sched, key in (("cqf", "cqf_success"),
                                   ("aos", "aos_cqf_success")):
                    repro = [round(v) for v in res[group][dist][key]]
                    paper = PAPER9[group][dist][sched]
                    e = pct_err([repro[i] for i in IDX6], paper)
                    errs += e
                    cfg["curves"][f"{panel}/{dist}/{sched}"] = {
                        "repro": repro, "paper": paper, "err": e}
            panels[panel] = mabs(errs)

        # -- Fig.10(a)/(b): latency (4 curves each) --
        for group, panel in (("cl_la", "fig10a"), ("es_cl", "fig10b")):
            errs = []
            for dist in ("beta", "poisson"):
                for sched, key in (("cqf", "cqf_latency"),
                                   ("aos", "aos_cqf_latency")):
                    repro = [round(v) for v in res[group][dist][key]]
                    paper = PAPER10[group][dist][sched]
                    e = pct_err([repro[i] for i in IDX6], paper)
                    errs += e
                    cfg["curves"][f"{panel}/{dist}/{sched}"] = {
                        "repro": repro, "paper": paper, "err": e}
            panels[panel] = mabs(errs)

        # -- Fig.10(c)/(d): utilization (2 sched x 2 dist vs paper) --
        for group, panel in (("cl_la", "fig10c"), ("es_cl", "fig10d")):
            errs = []
            for dist in ("beta", "poisson"):
                for sched, key, pk in (
                    ("cqf", "cqf_utilization", "util_cqf"),
                    ("aos", "aos_cqf_utilization", "util_aos"),
                ):
                    repro = [round(v, 2) for v in res[group][dist][key]]
                    paper = PAPER10[group][pk]
                    e = pp_err([repro[i] for i in IDX6], paper)
                    errs += e
                    cfg["curves"][f"{panel}/{dist}/{sched}"] = {
                        "repro": repro, "paper": paper, "err": e}
            panels[panel] = mabs(errs)

        panels["composite"] = round(
            sum(panels[p] for p in
                ("fig9a", "fig9b", "fig10a", "fig10b", "fig10c", "fig10d")) / 6, 2)
        panel_means[name] = panels
        cfg["panels"] = panels
        report[name] = cfg
        print(f"\n[{name}] panel mean|err|: {panels}")

    f910.gateway_aos_slots = original_fn

    # ---- summary + pre-registered criteria ----
    print("\n" + "=" * 90)
    print("SUMMARY (panel mean|err|; success/latency in %, utilization in pp)")
    print("=" * 90)
    hdr = f"{'panel':10s}" + "".join(f"{n:>16s}" for n, _, _ in CONFIGS)
    print(hdr)
    for panel in ("fig9a", "fig9b", "fig10a", "fig10b", "fig10c", "fig10d",
                  "composite"):
        row = f"{panel:10s}"
        for n, _, _ in CONFIGS:
            row += f"{panel_means[n][panel]:>16.2f}"
        print(row)

    base = panel_means["c0_baseline"]
    cal = panel_means["c1_calibrated"]
    print("\nPre-registered adoption criteria for c1_calibrated:")
    c1 = (base["fig10c"] - cal["fig10c"]) >= 1.0
    print(f"  C1 fig10c improves >=1.0pp: "
          f"{base['fig10c']} -> {cal['fig10c']}  {'PASS' if c1 else 'FAIL'}")
    c2 = all(cal[p] - base[p] <= 1.0 for p in
             ("fig9a", "fig9b", "fig10a", "fig10b", "fig10d"))
    for p in ("fig9a", "fig9b", "fig10a", "fig10b", "fig10d"):
        d = round(cal[p] - base[p], 2)
        print(f"    {p}: {base[p]} -> {cal[p]} ({'+' if d >= 0 else ''}{d})")
    print(f"  C2 no panel degrades >1.0: {'PASS' if c2 else 'FAIL'}")
    c3 = cal["composite"] < base["composite"]
    print(f"  C3 composite decreases: {base['composite']} -> "
          f"{cal['composite']}  {'PASS' if c3 else 'FAIL'}")
    verdict = "ADOPT-CANDIDATE" if (c1 and c2 and c3) else "REJECT"
    print(f"\nVERDICT: {verdict}")

    # detailed curves for the target panel + main side-effect panel (c1)
    for panel_key in ("fig10c", "fig9a"):
        print(f"\n----- c1_calibrated detailed: {panel_key} -----")
        for curve, d in report["c1_calibrated"]["curves"].items():
            if curve.startswith(panel_key + "/"):
                print(f"  {curve:22s} repro={d['repro']}")
                print(f"  {'':22s} paper={d['paper']}")
                print(f"  {'':22s} err  ={d['err']}")

    (ROOT / "artifacts/legacy_5g/logs" / "p89_fig10c_tail_calibration.json").write_text(
        json.dumps({"panel_means": panel_means, "detail": report}, indent=1),
        encoding="utf-8")
    print("\nsaved artifacts/legacy_5g/logs/p89_fig10c_tail_calibration.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
