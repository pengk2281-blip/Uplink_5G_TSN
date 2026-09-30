"""R192: input-free ABP dominance closure + online phi/phase regime estimator.

Motivation (red-team Q4 / standard Sec.15.2, C5' cognitive positioning):
the current defence of the deployment rule reads phi as a *configuration
fact* (Table V.2 thresholds) and defers the online estimator to "optional
extension".  Two upgrades close this in one probe:

(1) UNIFORM DOMINANCE HYPOTHESIS (static track).  Assembling the logged
    evidence: ABP - base is CI-significant positive at every measured
    cell (heavy {0.5, 0.75, 1.0} x {beta, poisson}: +600..+3429, R182;
    mid {0.75, 1.0}: +1316..+2282, R182d), is bitwise ZERO at phi=0
    (R182-4, empty periodic set -> identical code path), and is nowhere
    negative.  If the closure cells (heavy phi=0.25; mid/light
    phi={0.25, 0.5}) keep that property, then ABP dominates the aligned
    base on the ENTIRE tested (law x tier x phi) grid and the static
    deployment rule degenerates to a threshold-free, input-free form:
    "always ABP" (a no-op at phi=0, a repair from the first aligned
    loss, a gain band in between).  The phi-estimation burden then
    vanishes for CONTROL and survives only for AWARENESS -- the
    cleanest possible answer to "why cognitive" (C5').

(2) ONLINE REGIME ESTIMATOR (awareness layer, gNB-local).  Per-device
    lattice classifier on the OFFERED arrival process (contention-side
    PHY observable, pre-decode -- offered arrivals are phase- and
    collapse-invariant in count, so the estimator is unbiased exactly
    where the collapse would censor decoded statistics):
      device i is periodic with period p in {1,2,5} iff over the window
      W (a) every arrival subframe is congruent to one residue mod p
      (exact lattice) and (b) |n_i - W/p| <= 1 (tight density; offered
      periodic emission is deterministic, event devices are ~0.075
      flows/sf/device and cannot reach W/p arrivals on one lattice).
    phi_hat = classified arrival share; the phase census recovers each
    periodic device's (period class, slot-in-subframe lattice phase).
    Subframe-level arrivals are phase-mode-invariant (phase moves flows
    WITHIN a subframe), so the estimate is identical under any deployed
    phase table -- verified once per law against the balanced table.

PREREGISTERED VERDICTS (written BEFORE running; 5-seed paired t-95% CI,
main metric e2e aos_cqf; ABP cells = run_static_e2e_cell(scenario, law,
sf, "balance4", realloc=False), base references from the R173 (heavy) /
R180 (mid, light) logs, ABP references from R182 (heavy) / R182d
(mid, light)):

  Stage A -- dominance closure (50 new ABP cells + 4 phi=0 identity
  anchors):
  R192-A1 (uniform dominance): in EVERY block of the closed grid
      {light, mid, heavy} x {beta, poisson} x phi {0.25, 0.5, 0.75,
      1.0} (24 blocks) the paired ABP - base CI never excludes 0 in the
      negative direction.  Secondary (strict form): every block mean
      >= 0.  A single significantly-negative block falsifies the
      threshold-free rule and the paper keeps a measured threshold.
  R192-A2 (no-op at phi=0 across tiers): ABP phi=0 cells (light/mid x
      both laws, seed 42) are bitwise identical to the R180 base_slot0
      phi=0 rows (gb_total_5g and e2e).
  R192-A3 (conservation): every new cell's offered audit total equals
      the same-(tier, law, phi, seed) base reference audit total (phase
      does not change arrival counts).

  Stage B -- estimator error grid (generator-only replays, no 5G sim;
      grid {beta, poisson} x {light, mid, heavy} x phi {0, 0.25, 0.5,
      0.75, 1.0} x seeds 42..46, full 300-sf replay, windows
      W in {30, 100, 300} estimated from the same replay):
  R192-B1 (exact classification at W=100): device-level precision and
      recall of the periodic classifier are both 100% (any deviation is
      an honest FAIL with the measured rates).
  R192-B2 (phi accuracy): |phi_hat - phi_arrival_true| <= 0.02 at
      W=100 and <= 0.01 at W=300 in every replay (phi_arrival_true =
      true periodic arrival share within the window, computed from the
      generator's periodic set; the residual |phi_arrival_true -
      phi_param| is generator sampling noise, reported, no verdict).
  R192-B3 (short window): |phi_hat - phi_arrival_true| <= 0.05 at
      W=30 (event false positives inflate; measured).
  R192-B4 (phase census): for every true periodic device the recovered
      (period, slot) equals the ground truth (aligned table: slot 0;
      balanced table: device_idx mod K) at W=100.
  R192-B5 (phase-mode invariance): per-device arrival SUBFRAME sets are
      identical under slot0_r155 vs balance4 (same seed), and the
      census slots match the respective table -- the estimator reading
      is independent of the deployed phase rule.

  Stage C -- decision regret (computed from Stage A + logged evidence,
      no new cells):
  R192-C1 (input-free regret): under the corrected threshold-free rule
      the decision regret is identically 0 for ANY estimation error
      (the rule consumes no phi input).  The counterfactual table
      quantifies what the OLD threshold rule (Table V.2) forfeits: at
      delta=0 the cells where the old rule keeps production while
      ABP - base > 0 (e.g. Beta heavy phi=0.5: +997+-74), and the extra
      flips induced by |delta| <= 0.2 near each old threshold; the
      maximum foregone gain is registered as the value of input-freeness.

Evidence: artifacts/legacy_5g/logs/perturb_phi_estimator_gate.json.  Read-only probe
(production code untouched; same driver as R173/R182 for Stage A).
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import argparse
import importlib.util
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
SEEDS = (42, 43, 44, 45, 46)
NUM_SF = 300
MAIN = "aos_cqf"
TIERS = (("light", 10000), ("mid", 25000), ("heavy", None))
LAWS = ("beta", "poisson")
NEW_PHIS = (0.25, 0.5)          # closure cells (0.75/1.0 exist in R182/R182d)
HEAVY_NEW_PHIS = (0.25,)        # heavy 0.5/0.75/1.0 exist in R182
EST_PHIS = (0.0, 0.25, 0.5, 0.75, 1.0)
WINDOWS = (30, 100, 300)
PERIOD_UNIVERSE = (1, 2, 5)

# Old (v3.8 Table V.2) thresholds: ABP domain is phi > thr (exclusive)
# except where noted.  (law, tier) -> (threshold, exclusive?)
OLD_RULE = {
    ("beta", "heavy"): (0.5, True),
    ("beta", "mid"): (0.5, True),
    ("beta", "light"): (1.0, False),
    ("poisson", "heavy"): (0.5, True),
    ("poisson", "mid"): (0.5, False),
    ("poisson", "light"): (0.75, False),
}


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_e2e = _load_tool("perturb_static_e2e_gate_probe",
                  "perturb_static_e2e_gate.py")
run_static_e2e_cell = _e2e.run_static_e2e_cell
_r170 = _load_tool("perturb_load_phase_control_probe",
                   "perturb_load_phase_control.py")

import numpy as np  # noqa: E402

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402
from reproduction import fig67  # noqa: E402


# ---------------------------------------------------------------- helpers
def _ci95(xs):
    n = len(xs)
    m = mean(xs)
    s = stdev(xs) if n > 1 else 0.0
    h = (T95[n - 1] * s / math.sqrt(n)) if n > 1 else 0.0
    return round(m, 1), round(h, 1)


def _paired(xs, ys):
    return _ci95([x - y for x, y in zip(xs, ys)])


def _load(path: str) -> dict:
    return json.loads((ROOT / "artifacts/legacy_5g/logs" / path).read_text(encoding="utf-8"))


def _base_refs() -> dict:
    """base_slot0 per-seed e2e, keyed (tier_law, phi, seed).

    heavy from R173, mid/light from R180 (same driver, same seeds).
    """
    refs = {}
    d173 = _load("perturb_static_e2e_gate_multiseed.json")
    for c in d173["cells"]:
        if c["col"] == "base_slot0":
            refs[(c["scenario"], float(c["phi"]), c["seed"])] = c
    d180 = _load("perturb_load_dimension_gate.json")
    for c in d180["cells"]:
        if c["col"] == "base_slot0":
            refs[(c["scenario"], float(c["phi"]), c["seed"])] = c
    return refs


def _abp_refs() -> dict:
    """Existing ABP per-seed cells, keyed (tier_law, phi, seed)."""
    refs = {}
    d182 = _load("perturb_arrival_balance_gate.json")
    for c in d182["cells"]:
        refs[(c["scenario"], float(c["phi"]), c["seed"])] = c
    d182d = _load("perturb_arrival_balance_loaddim_gate.json")
    for c in d182d["cells"]:
        refs[(c["scenario"], float(c["phi"]), c["seed"])] = c
    return refs


# ---------------------------------------------------- Stage B: estimator
def _replay_arrivals(law: str, tier: str, nd: int, phi: float, seed: int,
                     phase_mode: str = "slot0_r155",
                     sf_total: int = NUM_SF):
    """Generator-only replay: per-device (subframe, slot) arrival records.

    Mirrors audit_generator's RNG discipline (snapshot -> reset -> replay
    -> restore) so the offered stream is bit-identical to the paired
    simulation cells.
    """
    gp.seed_all(seed)
    if nd is None:
        nd = fig67.scenario_devices(tier)
    sim = fig67.make_sim_from_profile(
        nd, sf_total, law, tier,
        fig67.paper_t_sub(law, tier), "paper_public")
    gen = _r170.LoadPhaseFlowGenerator.from_generator(
        sim.flow_generator, phi, load_mode="budget_constant",
        phase_mode=phase_mode, phase_seed=seed)
    np_state = np.random.get_state()
    phase_state = gen._phase_rng.get_state()
    gen.reset()
    dev_sf: dict[int, list[int]] = {}
    dev_slot: dict[int, list[int]] = {}
    for sf in range(sf_total):
        for _dev, fl in gen.generate_flows(sf, sf_total):
            did = int(fl.device_id)
            dev_sf.setdefault(did, []).append(sf)
            slot = int(fl.generation_time
                       / gen.params.slot_duration_ms) % gen.params.T_frame
            dev_slot.setdefault(did, []).append(slot)
    np.random.set_state(np_state)
    gen._phase_rng.set_state(phase_state)
    truth = {
        "periodic_set": sorted(gen._periodic_set),
        "periods": dict(gen._device_periods),
        "slots": dict(getattr(gen, "_device_slots", {}) or {}),
        "n_periodic_devices": int(gen._n_periodic),
    }
    return dev_sf, dev_slot, truth


def _classify(dev_sf: dict[int, list[int]], W: int):
    """Lattice classifier: (periodic: {dev: p_hat}, stats).

    Rule (pre-registered): device is periodic with period p iff all its
    arrival subframes in [0, W) share one residue mod p AND the arrival
    count is within 1 of W/p (tight density -- offered periodic emission
    is deterministic; event devices sit ~2 orders of magnitude below
    W/p and cannot jointly pass both tests).
    """
    periodic: dict[int, int] = {}
    n_arr_all = 0
    n_arr_classified = 0
    for dev, sfs in dev_sf.items():
        s_in = [s for s in sfs if s < W]
        n = len(s_in)
        n_arr_all += n
        if n == 0:
            continue
        hit = None
        for p in PERIOD_UNIVERSE:
            if abs(n - W / p) > 1.0:
                continue
            residues = {s % p for s in s_in}
            if len(residues) == 1:
                hit = p
                break
        if hit is not None:
            periodic[dev] = hit
            n_arr_classified += n
    phi_hat = (n_arr_classified / n_arr_all) if n_arr_all else 0.0
    return periodic, phi_hat, (n_arr_all, n_arr_classified)


def _census(dev_slot: dict[int, list[int]], dev_sf: dict[int, list[int]],
            W: int, periodic_hat: dict[int, int]):
    """Recovered (period, slot phase) for classified devices."""
    out = {}
    for dev in periodic_hat:
        slots = [s for s, sf in zip(dev_slot[dev], dev_sf[dev]) if sf < W]
        out[dev] = (periodic_hat[dev],
                    Counter(slots).most_common(1)[0][0] if slots else -1)
    return out


# ------------------------------------------------------------ Stage A
def stage_a(sf: int, smoke: bool) -> tuple[list, list]:
    """New ABP closure cells + identity anchors. Returns (cells, issues).

    Reference checks (A2 bitwise / A3 audit parity) only run at the full
    300-sf horizon (smoke cells at 60 sf are not comparable to the
    logged 300-sf reference rows).
    """
    enforce = (sf == NUM_SF)
    base_refs = _base_refs() if enforce else {}
    cells, issues = [], []
    plan = []
    for law in LAWS:
        for tier, nd in TIERS:
            phis = HEAVY_NEW_PHIS if tier == "heavy" else NEW_PHIS
            if tier == "heavy" and smoke:
                phis = (0.25,)
            for phi in phis:
                seeds = (42, 43) if smoke else SEEDS
                for seed in seeds:
                    plan.append((tier, nd, law, phi, seed))
            if not smoke and tier in ("light", "mid"):
                # phi = 0 bitwise no-op anchor (seed 42 only)
                plan.append((tier, nd, law, 0.0, 42))
    for tier, nd, law, phi, seed in plan:
        t0 = time.time()
        cell = run_static_e2e_cell(
            tier, law, sf, phi, "balance4", False, seed=seed,
            num_devices=nd)
        cell["col"] = "abp"
        cell["tier"] = tier
        cell["wall_s"] = round(time.time() - t0, 1)
        cells.append(cell)
        print(f"A cell {tier}_{law} phi={phi:g} seed={seed}: "
              f"gb={cell['gb_total_5g']:.0f} "
              f"e2e={cell['e2e_success'][MAIN]:.0f} "
              f"audit={cell['audit']['total']} [{cell['wall_s']}s]",
              flush=True)
        scen = f"{tier}_{law}"
        if not enforce:
            continue
        ref = base_refs.get((scen, phi, seed))
        if ref is None:
            issues.append(f"missing base ref {scen} phi={phi:g} seed={seed}")
            continue
        if abs(phi) < 1e-9:
            if (cell["gb_total_5g"] != ref["gb_total_5g"]
                    or cell["e2e_success"][MAIN] != ref["e2e_success"][MAIN]):
                issues.append(
                    f"A2 identity phi0 {scen} seed={seed}: gb "
                    f"{cell['gb_total_5g']} vs {ref['gb_total_5g']}, e2e "
                    f"{cell['e2e_success'][MAIN]} vs "
                    f"{ref['e2e_success'][MAIN]}")
        elif cell["audit"]["total"] != ref["audit"]["total"]:
            issues.append(
                f"A3 audit {scen} phi={phi:g} seed={seed}: "
                f"{cell['audit']['total']} vs {ref['audit']['total']}")
    return cells, issues


def stage_a_verdicts(new_cells, sf, enforce) -> dict:
    """Assemble the 24-block dominance grid + verdicts A1."""
    base_refs = _base_refs()
    abp_refs = _abp_refs()
    for c in new_cells:
        abp_refs[(c["scenario"], float(c["phi"]), c["seed"])] = c
    blocks = {}
    for law in LAWS:
        for tier, _nd in TIERS:
            for phi in (0.25, 0.5, 0.75, 1.0):
                scen = f"{tier}_{law}"
                abp, base = [], []
                for s in SEEDS:
                    a = abp_refs.get((scen, phi, s))
                    b = base_refs.get((scen, phi, s))
                    if a is None or b is None:
                        break
                    abp.append(a["e2e_success"][MAIN])
                    base.append(b["e2e_success"][MAIN])
                if len(abp) == len(SEEDS):
                    blocks[f"{scen}@{phi:g}"] = {
                        "abp": _ci95(abp), "base": _ci95(base),
                        "abp_minus_base": _paired(abp, base),
                    }
    out = {"blocks": blocks}
    if enforce:
        sig_neg = [k for k, v in blocks.items()
                   if v["abp_minus_base"][0] + v["abp_minus_base"][1] < 0]
        mean_neg = [k for k, v in blocks.items()
                    if v["abp_minus_base"][0] < 0]
        sig_pos = [k for k, v in blocks.items()
                   if v["abp_minus_base"][0] - v["abp_minus_base"][1] > 0]
        out["a1_uniform_dominance"] = {
            "pass": not sig_neg,
            "strict_all_means_ge0": not mean_neg,
            "n_blocks": len(blocks),
            "n_sig_positive": len(sig_pos),
            "significantly_negative": sig_neg,
            "mean_negative": mean_neg,
        }
        print(f"A1 dominance: pass={not sig_neg} strict={not mean_neg} "
              f"blocks={len(blocks)} sig_pos={len(sig_pos)} "
              f"sig_neg={sig_neg}", flush=True)
    return out


# ------------------------------------------------------------ Stage B
def stage_b(smoke: bool) -> dict:
    replays = {}
    for law in LAWS:
        for tier, nd in TIERS:
            phis = (0.75,) if smoke else EST_PHIS
            seeds = (42,) if smoke else SEEDS
            for phi in phis:
                for seed in seeds:
                    t0 = time.time()
                    dev_sf, dev_slot, truth = _replay_arrivals(
                        law, tier, nd, phi, seed)
                    rec = _eval_replay(dev_sf, dev_slot, truth)
                    rec["wall_s"] = round(time.time() - t0, 1)
                    replays[f"{tier}_{law}@phi{phi:g}#s{seed}"] = rec
                    w100 = rec["w"]["w100"]
                    print(f"B replay {tier}_{law} phi={phi:g} seed={seed}: "
                          f"W100 phi_hat={w100['phi_hat']:.4f} "
                          f"vs true={w100['phi_arrival_true']:.4f} "
                          f"P/R={w100['precision']:.4f}/"
                          f"{w100['recall']:.4f} "
                          f"[{rec['wall_s']}s]", flush=True)
    # B5: phase-mode invariance (heavy, one law pair, phi=0.75, seed 42)
    inv = {}
    if not smoke:
        for law in LAWS:
            sf0, slot0, truth0 = _replay_arrivals(
                law, "heavy", 50000, 0.75, 42, phase_mode="slot0_r155")
            sfb, slotb, truthb = _replay_arrivals(
                law, "heavy", 50000, 0.75, 42, phase_mode="balance4")
            same_sf = sf0 == sfb
            per0, phi0, _ = _classify(sf0, 100)
            perb, phib, _ = _classify(sfb, 100)
            cen0 = _census(slot0, sf0, 100, per0)
            cenb = _census(slotb, sfb, 100, perb)
            ok_census_b = all(
                slot == d % 4 for d, (_p, slot) in cenb.items())
            ok_census_0 = all(
                slot == 0 for _d, (_p, slot) in cen0.items())
            inv[law] = {
                "subframe_sets_identical": bool(same_sf),
                "phi_hat_slot0": round(phi0, 4),
                "phi_hat_balance4": round(phib, 4),
                "census_slot0_all_zero": bool(ok_census_0),
                "census_balance4_matches_imodK": bool(ok_census_b),
            }
            print(f"B5 invariance {law}: same_sf={same_sf} "
                  f"phi {phi0:.4f}/{phib:.4f} census0={ok_census_0} "
                  f"censusB={ok_census_b}", flush=True)
    return {"replays": replays, "invariance": inv}


def _eval_replay(dev_sf, dev_slot, truth) -> dict:
    pset = set(truth["periodic_set"])
    rec = {"n_periodic_devices_truth": len(pset), "w": {}}
    for W in WINDOWS:
        periodic_hat, phi_hat, (n_all, n_cls) = _classify(dev_sf, W)
        # ground-truth arrival share within the window
        n_true_per = sum(1 for d, sfs in dev_sf.items() if d in pset
                         for s in sfs if s < W)
        phi_true = n_true_per / n_all if n_all else 0.0
        tp = len(pset & set(periodic_hat))
        fp = len(set(periodic_hat) - pset)
        fn = len(pset - set(periodic_hat))
        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec_ = tp / (tp + fn) if (tp + fn) else 1.0
        # period correctness among true positives
        p_ok = sum(1 for d in pset & set(periodic_hat)
                   if truth["periods"].get(d) == periodic_hat[d])
        # census correctness (slot phase)
        cen = _census(dev_slot, dev_sf, W, periodic_hat)
        slots_truth = truth["slots"]
        cen_ok = sum(1 for d, (p, slot) in cen.items()
                     if d in pset and slots_truth.get(d, 0) == slot)
        rec["w"][f"w{W}"] = {
            "phi_hat": round(phi_hat, 4),
            "phi_arrival_true": round(phi_true, 4),
            "abs_err": round(abs(phi_hat - phi_true), 4),
            "precision": round(prec, 4), "recall": round(rec_, 4),
            "fp_devices": fp, "fn_devices": fn,
            "period_correct": f"{p_ok}/{len(pset & set(periodic_hat))}",
            "census_slot_correct": f"{cen_ok}/{len(cen)}",
            "n_arrivals_window": n_all,
        }
    return rec


def stage_b_verdicts(stage_b_out: dict, enforce: bool) -> dict:
    v = {}
    if not enforce:
        return v
    reps = stage_b_out["replays"]
    w100 = [r["w"]["w100"] for r in reps.values()]
    w300 = [r["w"]["w300"] for r in reps.values()]
    w30 = [r["w"]["w30"] for r in reps.values()]
    v["b1_exact_classification_w100"] = {
        "pass": all(r["precision"] == 1.0 and r["recall"] == 1.0
                    for r in w100),
        "min_precision": min(r["precision"] for r in w100),
        "min_recall": min(r["recall"] for r in w100),
        "total_fp": sum(r["fp_devices"] for r in w100),
        "total_fn": sum(r["fn_devices"] for r in w100),
    }
    v["b2_phi_accuracy"] = {
        "pass_w100": all(r["abs_err"] <= 0.02 for r in w100),
        "pass_w300": all(r["abs_err"] <= 0.01 for r in w300),
        "max_err_w100": max(r["abs_err"] for r in w100),
        "max_err_w300": max(r["abs_err"] for r in w300),
    }
    v["b3_short_window_w30"] = {
        "pass": all(r["abs_err"] <= 0.05 for r in w30),
        "max_err_w30": max(r["abs_err"] for r in w30),
        "total_fp_w30": sum(r["fp_devices"] for r in w30),
    }
    census_bad = [r["census_slot_correct"] for r in w100
                  if not r["census_slot_correct"].startswith(
                      r["census_slot_correct"].split("/")[1])]
    per_bad = [r["period_correct"] for r in w100
               if r["period_correct"].split("/")[0]
               != r["period_correct"].split("/")[1]]
    v["b4_phase_census_w100"] = {
        "pass": not census_bad and not per_bad,
        "period_mismatch": per_bad, "census_mismatch": census_bad,
    }
    inv = stage_b_out["invariance"]
    v["b5_phase_mode_invariance"] = {
        "pass": all(i["subframe_sets_identical"]
                    and i["census_slot0_all_zero"]
                    and i["census_balance4_matches_imodK"]
                    and i["phi_hat_slot0"] == i["phi_hat_balance4"]
                    for i in inv.values()) if inv else None,
        "detail": inv,
    }
    for k, r in v.items():
        if isinstance(r, dict) and "pass" in r:
            print(f"{k}: pass={r['pass']}", flush=True)
    return v


# ------------------------------------------------------------ Stage C
def stage_c(a_verdicts: dict, enforce: bool) -> dict:
    """Counterfactual regret of the OLD threshold rule vs input-free."""
    blocks = a_verdicts["blocks"]
    table = {}
    if not enforce:
        return table
    max_static, max_flip = 0.0, 0.0
    arg_static = arg_flip = None
    for key, blk in blocks.items():
        scen, phi_s = key.split("@")
        tier, law = scen.split("_")
        phi = float(phi_s)
        thr, exclusive = OLD_RULE[(law, tier)]
        gain = blk["abp_minus_base"]

        def _old_uses_abp(p: float) -> bool:
            return p > thr if exclusive else p >= thr

        # delta = 0 foregone: old rule keeps production while ABP gains
        if not _old_uses_abp(phi) and gain[0] > 0:
            table[key] = {"old_action": "production",
                          "foregone_gain_delta0": gain}
            if gain[0] > max_static:
                max_static, arg_static = gain[0], key
        # error-induced flips at |delta| <= 0.2
        elif _old_uses_abp(phi):
            for delta in (-0.2, 0.2):
                if not _old_uses_abp(phi + delta) and gain[0] > max_flip:
                    max_flip, arg_flip = gain[0], f"{key}(delta={delta:+g})"
                    break
    return {
        "old_rule_foregone_table": table,
        "max_static_foregone": {"gain": max_static, "at": arg_static},
        "max_error_induced_foregone": {"gain": max_flip, "at": arg_flip},
        "new_rule_regret": "identically 0 for any estimation error "
                           "(threshold-free, no phi input)",
    }


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sf", type=int, default=NUM_SF)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sf = 60 if args.smoke else args.sf
    enforce = (sf == NUM_SF)
    t_all = time.time()

    out = {
        "protocol": {
            "probe": "R192 input-free ABP dominance + phi/phase estimator",
            "sf": sf,
            "seeds": list(SEEDS),
            "metric": "e2e_success[aos_cqf] / phi_hat abs error",
            "abp_mode": "balance4, realloc=False",
            "estimator": "per-device lattice classifier, tight density, "
                         "offered arrivals, windows 30/100/300",
            "references": {
                "R173": "artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json",
                "R180": "artifacts/legacy_5g/logs/perturb_load_dimension_gate.json",
                "R182": "artifacts/legacy_5g/logs/perturb_arrival_balance_gate.json",
                "R182d": "artifacts/legacy_5g/logs/perturb_arrival_balance_loaddim_gate.json",
            },
        },
        "generated": datetime.now().isoformat(timespec="seconds"),
    }

    # Stage A
    cells, issues = stage_a(sf, args.smoke)
    out["stage_a_cells"] = cells
    out["stage_a_issues"] = issues
    a_verdicts = stage_a_verdicts(cells, sf, enforce)
    out["stage_a"] = a_verdicts

    # Stage B
    b_out = stage_b(args.smoke)
    out["stage_b"] = b_out
    out["stage_b_verdicts"] = stage_b_verdicts(b_out, enforce)

    # Stage C
    out["stage_c"] = stage_c(a_verdicts, enforce)

    # Exit gate = hard identity/conservation checks only (A2/A3);
    # hypothesis verdicts (A1, B1-B5, C1) are registered outcomes.
    ok = not issues
    out["all_pass"] = bool(ok)
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_phi_estimator_gate.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"\nevidence -> {out_path} (wall {time.time() - t_all:.0f}s, "
          f"issues={len(issues)}, all_pass={out['all_pass']})", flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
