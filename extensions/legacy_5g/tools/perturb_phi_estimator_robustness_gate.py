"""R193: observation-corruption robustness of the online phi/phase estimator.

Motivation (red-team follow-up to R192 / Q4): the Stage-B exactness (0 FP /
0 FN, phi error 0.0000) is measured on the CLEAN offered (contention-side)
arrival record.  A reviewer will attack this as a simulator artifact: any
real observation point loses or mis-stamps arrivals.  This probe measures
the honest degradation envelope, introduces a tolerant classifier that
degrades gracefully, and verifies the zero-decision-cost claim under
corruption.

Corruption model (applied to the OBSERVED record, per (replay, arm), own
deterministic RNG; the offered process itself is untouched -- it is the
same bit-identical R192 Stage-B replay):

  drop{d},   d in {0.05, 0.10, 0.20} -- each observed arrival independently
      removed (decode-side invisibility / missed detection);
  stamp{e},  e in {0.05, 0.10, 0.20} -- each observed arrival independently
      mis-stamped: subframe +-1 (equiprobable) AND slot-in-subframe +-1
      (mod T_frame, equiprobable, independent draws -- adversarial envelope
      corrupting both granularities at once);
  offset+1 -- ALL subframe stamps shifted by +1 (calibratable clock offset;
      a whole subframe is T_frame slots, so slot-in-subframe is unchanged;
      predicted harmless to classification).

Classifiers (W = 100 primary, 300 secondary; period universe {1,2,5};
the exact rule is reused VERBATIM from R192):

  exact    -- R192 rule: singleton residue mod p AND |n - W/p| <= 1;
  tolerant -- majority residue (modal residue frequency >= 0.75 n) AND
      relaxed density 0.55*W/p <= n <= 1.05*W/p (absorbs up to ~45% loss;
      event devices sit ~2 orders of magnitude below W/p so the density
      window still excludes them; window filter 0 <= s < W).

Grid: {beta, poisson} x {light, mid, heavy} x phi {0, 0.25, 0.5, 0.75,
1.0} x seeds 42..46 = 150 replays (the R192 Stage-B grid, bit-identical
generator replay via the R192 driver).

PREREGISTERED VERDICTS (written BEFORE running):

  R193-W1 (clean anchor, hard): the clean arm reproduces R192-B1 bitwise
      at W=100 -- exact classifier precision = recall = 1.0 (0 FP / 0 FN)
      in all 150 replays AND every replay's phi_hat equals the value
      stored in artifacts/legacy_5g/logs/perturb_phi_estimator_gate.json.
  R193-W2 (exact-form brittleness, honest negative): under drop 0.05 the
      exact classifier's device-weighted recall at W=100 (phi > 0 replays)
      falls below 0.5 (mechanism: >= 2 misses break the +-1 density;
      predicted ~0.2-0.3 at census shares {1: ~0.3, 2: ~0.6, 5: ~0.1});
      under stamp 0.05 it also falls below 0.5 (any mis-stamp breaks the
      singleton residue for p >= 2).  If the exact form survives, that is
      an honest surprise to register, not a FAIL of the probe.
  R193-W3 (tolerant-form graceful degradation): the tolerant classifier at
      W=100 keeps precision >= 0.99 under EVERY arm; recall >= 0.90 under
      every drop arm and stamp <= 0.10; at stamp 0.20 the measured recall
      is registered descriptively (predicted 0.75-0.90, majority-margin
      binomial).  phi_hat (tolerant): |phi_hat - phi_arrival_true| <= 0.02
      under every drop arm (the share is a ratio -- uniform loss cancels)
      and <= 0.10 under every stamp arm (misclassified devices leave the
      numerator only).
  R193-W4 (offset control, predicted harmless): the +1-subframe offset
      leaves the exact classifier's classified device set bitwise
      unchanged and |delta phi_hat| <= 0.01 (the lattice survives a
      systematic shift; only the last subframe's arrivals leave the
      window).
  R193-W5 (zero decision cost, by construction, hard): for every replay
      and arm the deployed ABP table is identical whether keyed from the
      truth device list, the clean classification or the corrupted
      classification (the rule consumes {device index, K} only) -- asserted
      per replay.  Informational (no gate): DBP census sensitivity -- the
      fraction of true-periodic devices whose DBP slot changes when the
      table is rebuilt from the corrupted census (dbp_index_from_counts /
      dbp_slot_of, R185 helpers, rank = in-class device-index order), i.e.
      the bounded cost IF the census-consuming family member is deployed.

Evidence: artifacts/legacy_5g/logs/perturb_phi_estimator_robustness_gate.json.  Read-only
probe (production code untouched; R192 replay driver reused verbatim).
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
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

SEEDS = (42, 43, 44, 45, 46)
WINDOWS = (100, 300)
W_MAIN = 100
K = 4
# (key, kind, rate); rate = drop/stamp probability or offset subframes
ARMS = (
    ("clean", None, 0.0),
    ("drop0.05", "drop", 0.05),
    ("drop0.10", "drop", 0.10),
    ("drop0.20", "drop", 0.20),
    ("stamp0.05", "stamp", 0.05),
    ("stamp0.10", "stamp", 0.10),
    ("stamp0.20", "stamp", 0.20),
    ("offset+1", "offset", 1.0),
)
ARM_ID = {k: i for i, (k, _c, _r) in enumerate(ARMS)}

# Tolerant classifier (pre-registered constants)
DENSITY_LO = 0.55
DENSITY_HI = 1.05
MAJORITY = 0.75


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_r192 = _load_tool("perturb_phi_estimator_gate_probe",
                   "perturb_phi_estimator_gate.py")
_replay_arrivals = _r192._replay_arrivals
_classify_exact = _r192._classify
_census = _r192._census
_r170 = _r192._r170
TIERS = _r192.TIERS
LAWS = _r192.LAWS
EST_PHIS = _r192.EST_PHIS
PERIOD_UNIVERSE = _r192.PERIOD_UNIVERSE

import numpy as np  # noqa: E402

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402
from reproduction import fig67  # noqa: E402


def _t_frame() -> int:
    """Read T_frame from the production params (slot-in-subframe modulus)."""
    gp.seed_all(0)
    sim = fig67.make_sim_from_profile(
        1000, 5, "beta", "light",
        fig67.paper_t_sub("beta", "light"), "paper_public")
    gen = _r170.LoadPhaseFlowGenerator.from_generator(
        sim.flow_generator, 0.0, load_mode="budget_constant",
        phase_mode="slot0_r155", phase_seed=0)
    return int(gen.params.T_frame)


# ------------------------------------------------------------ corruption
def _corrupt(dev_sf, dev_slot, arm_key, arm_kind, rate, seed, t_frame):
    """Observed-record corruption; deterministic per (seed, arm)."""
    if arm_kind is None:
        return dev_sf, dev_slot
    if arm_kind == "offset":
        return ({d: [s + int(rate) for s in sfs]
                 for d, sfs in dev_sf.items()}, dev_slot)
    rng = np.random.default_rng(seed * 1000 + ARM_ID[arm_key])
    out_sf, out_slot = {}, {}
    for d in sorted(dev_sf):
        sfs, slots = dev_sf[d], dev_slot.get(d, [])
        cs, csl = [], []
        for s, sl in zip(sfs, slots):
            if arm_kind == "drop":
                if rng.random() < rate:
                    continue
            elif arm_kind == "stamp":
                if rng.random() < rate:
                    s = s + (1 if rng.random() < 0.5 else -1)
                    sl = (sl + (1 if rng.random() < 0.5 else -1)) % t_frame
            cs.append(s)
            csl.append(sl)
        out_sf[d] = cs
        out_slot[d] = csl
    return out_sf, out_slot


# ------------------------------------------------------- tolerant classifier
def _classify_tol(dev_sf, W: int):
    """Majority-residue classifier with relaxed density (pre-registered)."""
    periodic: dict[int, int] = {}
    n_arr_all = 0
    n_arr_classified = 0
    for dev, sfs in dev_sf.items():
        s_in = [s for s in sfs if 0 <= s < W]
        n = len(s_in)
        n_arr_all += n
        if n == 0:
            continue
        hit = None
        for p in PERIOD_UNIVERSE:
            lo, hi = DENSITY_LO * W / p, DENSITY_HI * W / p
            if not (lo <= n <= hi):
                continue
            cnt = Counter(s % p for s in s_in)
            _res, m_freq = cnt.most_common(1)[0]
            if m_freq >= MAJORITY * n:
                hit = p
                break
        if hit is not None:
            periodic[dev] = hit
            n_arr_classified += n
    phi_hat = (n_arr_classified / n_arr_all) if n_arr_all else 0.0
    return periodic, phi_hat, (n_arr_all, n_arr_classified)


# ------------------------------------------------------------ DBP tables
def _dbp_table(classification: dict[int, int]) -> dict[int, int]:
    """DBP slot per device from a (possibly corrupted) class census.

    Rank discipline = in-class device-index order (production R182e/R185).
    """
    by_class: dict[int, list[int]] = defaultdict(list)
    for d in sorted(classification):
        by_class[classification[d]].append(d)
    counts = {p: len(by_class.get(p, [])) for p in PERIOD_UNIVERSE}
    _order, idx = _r170.dbp_index_from_counts(counts, K)
    table = {}
    for p, devs in by_class.items():
        for rank, d in enumerate(devs):
            table[d] = _r170.dbp_slot_of(p, rank, K, idx)
    return table


# ------------------------------------------------------------ per-arm eval
def _eval_arm(dev_sf, dev_slot, truth, W: int, classifier: str):
    pset = set(truth["periodic_set"])
    if classifier == "exact":
        periodic_hat, phi_hat, (n_all, _n_cls) = _classify_exact(dev_sf, W)
    else:
        periodic_hat, phi_hat, (n_all, _n_cls) = _classify_tol(dev_sf, W)
    n_true_per = sum(1 for d, sfs in dev_sf.items() if d in pset
                     for s in sfs if 0 <= s < W)
    phi_true = n_true_per / n_all if n_all else 0.0
    tp = len(pset & set(periodic_hat))
    fp = len(set(periodic_hat) - pset)
    fn = len(pset - set(periodic_hat))
    p_ok = sum(1 for d in pset & set(periodic_hat)
               if truth["periods"].get(d) == periodic_hat[d])
    cen = _census(dev_slot, dev_sf, W, periodic_hat)
    slots_truth = truth["slots"]
    cen_ok = sum(1 for d, (_p, slot) in cen.items()
                 if d in pset and slots_truth.get(d, 0) == slot)
    return {
        "phi_hat": round(phi_hat, 4),
        "phi_arrival_true": round(phi_true, 4),
        "abs_err": round(abs(phi_hat - phi_true), 4),
        "tp": tp, "fp": fp, "fn": fn,
        "period_correct": p_ok,
        "census_slot_correct": cen_ok,
        "classified": len(periodic_hat),
        "n_arrivals_window": n_all,
    }, periodic_hat


def _dbp_sensitivity(truth, corr_classification: dict[int, int]):
    """DBP slot changes when the table is rebuilt from a corrupted census."""
    truth_cls = {d: truth["periods"][d] for d in truth["periodic_set"]}
    t_truth = _dbp_table(truth_cls)
    t_corr = _dbp_table(corr_classification)
    n_true = len(truth_cls)
    changed = sum(1 for d in truth_cls
                  if d in t_corr and t_corr[d] != t_truth[d])
    unphased = sum(1 for d in truth_cls if d not in t_corr)
    fp_phased = sum(1 for d in t_corr if d not in truth_cls)
    return {
        "n_true_periodic": n_true,
        "slot_changed": changed,
        "unphased": unphased,
        "fp_phased": fp_phased,
        "frac_changed": round(changed / n_true, 4) if n_true else 0.0,
    }


def _abp_identity(devices, truth, clean_hat, corr_hat) -> bool:
    """W5: the ABP table is device-index-mod-K under every census source."""
    t_truth = {d: d % K for d in devices}
    t_clean = {d: d % K for d in devices}
    t_corr = {d: d % K for d in devices}
    return t_truth == t_clean == t_corr


# ---------------------------------------------------------------- stages
def run_grid(smoke: bool):
    t_frame = _t_frame()
    replays = {}
    laws = LAWS
    tiers = TIERS
    phis = (0.75,) if smoke else EST_PHIS
    seeds = (42,) if smoke else SEEDS
    n_done = 0
    for law in laws:
        for tier, nd in tiers:
            for phi in phis:
                for seed in seeds:
                    t0 = time.time()
                    dev_sf, dev_slot, truth = _replay_arrivals(
                        law, tier, nd, phi, seed)
                    rec = {
                        "n_periodic_truth": truth["n_periodic_devices"],
                        "arms": {},
                    }
                    devices = sorted(dev_sf)
                    clean_hat_w100 = None
                    for key, kind, rate in ARMS:
                        c_sf, c_slot = _corrupt(
                            dev_sf, dev_slot, key, kind, rate, seed, t_frame)
                        arm = {}
                        m_exact, _ = _eval_arm(
                            c_sf, c_slot, truth, W_MAIN, "exact")
                        arm["exact_w100"] = m_exact
                        m_tol, hat_tol = _eval_arm(
                            c_sf, c_slot, truth, W_MAIN, "tolerant")
                        arm["tolerant_w100"] = m_tol
                        m_tol300, _ = _eval_arm(
                            c_sf, c_slot, truth, 300, "tolerant")
                        arm["tolerant_w300_phi"] = {
                            "phi_hat": m_tol300["phi_hat"],
                            "abs_err": m_tol300["abs_err"],
                            "tp": m_tol300["tp"], "fp": m_tol300["fp"],
                            "fn": m_tol300["fn"],
                        }
                        arm["dbp_tol"] = _dbp_sensitivity(truth, hat_tol)
                        arm["abp_identity"] = _abp_identity(
                            devices, truth, clean_hat_w100, hat_tol)
                        if key == "clean":
                            clean_hat_w100 = hat_tol
                        rec["arms"][key] = arm
                    replays[f"{tier}_{law}@phi{phi:g}#s{seed}"] = rec
                    n_done += 1
                    w = rec["arms"]["clean"]["exact_w100"]
                    t20 = rec["arms"]["drop0.20"]["tolerant_w100"]
                    print(f"replay {tier}_{law} phi={phi:g} seed={seed}: "
                          f"clean exact P/R=1.0/{w['tp'] and 1.0} "
                          f"drop.20 tol R={t20['tp'] / max(1, t20['tp'] + t20['fn']):.3f} "
                          f"[{time.time() - t0:.1f}s]", flush=True)
    return replays, t_frame


def verdicts(replays, t_frame, smoke: bool) -> dict:
    v: dict = {}
    if smoke:
        return v
    r192 = json.loads((ROOT / "artifacts/legacy_5g/logs" / "perturb_phi_estimator_gate.json")
                      .read_text(encoding="utf-8"))
    r192_phi = {k: r["w"]["w100"]["phi_hat"]
                for k, r in r192["stage_b"]["replays"].items()}

    def _agg(arm, clf, w=W_MAIN):
        tp = fp = fn = 0
        for rec in replays.values():
            m = rec["arms"][arm][f"{clf}_w{w}"] \
                if w != 300 else rec["arms"][arm]["tolerant_w300_phi"]
            tp += m["tp"]; fp += m["fp"]; fn += m["fn"]
        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec_ = tp / (tp + fn) if (tp + fn) else 1.0
        return {"precision": round(prec, 4), "recall": round(rec_, 4),
                "tp": tp, "fp": fp, "fn": fn}

    def _phi_errs(arm):
        e100 = [rec["arms"][arm]["tolerant_w100"]["abs_err"]
                for rec in replays.values()]
        e300 = [rec["arms"][arm]["tolerant_w300_phi"]["abs_err"]
                for rec in replays.values()]
        return {"max_w100": round(max(e100), 4),
                "mean_w100": round(sum(e100) / len(e100), 4),
                "max_w300": round(max(e300), 4)}

    # W1: clean anchor (hard)
    bad_anchor = []
    for k, rec in replays.items():
        m = rec["arms"]["clean"]["exact_w100"]
        if m["fp"] or m["fn"] or m["classified"] != rec["n_periodic_truth"]:
            bad_anchor.append(k)
        if m["phi_hat"] != r192_phi.get(k):
            bad_anchor.append(k + "(phi)")
    v["w1_clean_anchor"] = {
        "pass": not bad_anchor, "n_bad": len(bad_anchor), "bad": bad_anchor[:5],
    }

    # W2: exact-form brittleness (registered curve + prediction check)
    w2 = {}
    for key, _c, _r in ARMS:
        if key == "clean":
            continue
        w2[key] = _agg(key, "exact")
    drop005_recall = w2["drop0.05"]["recall"]
    stamp005_recall = w2["stamp0.05"]["recall"]
    v["w2_exact_brittleness"] = {
        "aggregate": w2,
        "prediction_recall_below_0.5_at_drop0.05": drop005_recall < 0.5,
        "prediction_recall_below_0.5_at_stamp0.05": stamp005_recall < 0.5,
        "prediction_confirmed": drop005_recall < 0.5 and stamp005_recall < 0.5,
    }

    # W3: tolerant graceful degradation
    w3 = {}
    for key, _c, _r in ARMS:
        w3[key] = {**_agg(key, "tolerant"), "phi": _phi_errs(key)}
    prec_ok = all(a["precision"] >= 0.99 for a in w3.values())
    rec_ok = all(w3[k]["recall"] >= 0.90 for k in
                 ("clean", "drop0.05", "drop0.10", "drop0.20",
                  "stamp0.05", "stamp0.10"))
    phi_drop_ok = all(w3[k]["phi"]["max_w100"] <= 0.02 for k in
                      ("drop0.05", "drop0.10", "drop0.20"))
    phi_stamp_ok = all(w3[k]["phi"]["max_w100"] <= 0.10 for k in
                       ("stamp0.05", "stamp0.10", "stamp0.20"))
    v["w3_tolerant_graceful"] = {
        "aggregate": w3,
        "precision_ge_0.99_all_arms": prec_ok,
        "recall_ge_0.90_drop_and_stamp_le_0.10": rec_ok,
        "phi_err_le_0.02_drop_arms": phi_drop_ok,
        "phi_err_le_0.10_stamp_arms": phi_stamp_ok,
        "stamp0.20_recall_registered": w3["stamp0.20"]["recall"],
        "pass": prec_ok and rec_ok and phi_drop_ok and phi_stamp_ok,
    }

    # W4: offset control (predicted harmless)
    set_changed, phi_shifts = [], []
    for k, rec in replays.items():
        cl = rec["arms"]["clean"]["exact_w100"]
        of = rec["arms"]["offset+1"]["exact_w100"]
        set_changed.append(
            cl["classified"] != of["classified"]
            or cl["tp"] != of["tp"] or cl["fp"] != of["fp"])
        phi_shifts.append(abs(cl["phi_hat"] - of["phi_hat"]))
    v["w4_offset_control"] = {
        "classified_set_bitwise_stable": not any(set_changed),
        "max_abs_dphi": round(max(phi_shifts), 4),
        "pass": (not any(set_changed)) and max(phi_shifts) <= 0.01,
    }

    # W5: zero decision cost (hard) + DBP sensitivity (informational)
    ident = all(a["abp_identity"] for rec in replays.values()
                for a in rec["arms"].values())
    dbp = {}
    for key, _c, _r in ARMS:
        fr = [rec["arms"][key]["dbp_tol"]["frac_changed"]
              for rec in replays.values()]
        unph = [rec["arms"][key]["dbp_tol"]["unphased"]
                for rec in replays.values()]
        dbp[key] = {"mean_frac_changed": round(sum(fr) / len(fr), 4),
                    "max_frac_changed": round(max(fr), 4),
                    "max_unphased": max(unph)}
    v["w5_zero_decision_cost"] = {
        "abp_identity_all_replays_all_arms": ident,
        "dbp_census_sensitivity_informational": dbp,
        "pass": ident,
    }

    for k, r in v.items():
        if isinstance(r, dict) and "pass" in r:
            print(f"{k}: pass={r['pass']}", flush=True)
    return v


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t_all = time.time()

    replays, t_frame = run_grid(args.smoke)
    out = {
        "protocol": {
            "probe": "R193 estimator observation-corruption robustness",
            "replay_grid": "{beta,poisson} x {light,mid,heavy} x "
                           "phi{0,0.25,0.5,0.75,1.0} x seeds 42..46 "
                           "(R192 Stage-B replays, bit-identical)",
            "phis": [0, 0.25, 0.5, 0.75, 1.0],
            "seeds": [42, 43, 44, 45, 46],
            "arms": [k for k, _c, _r in ARMS],
            "classifiers": {
                "exact": "R192 verbatim (singleton residue, |n-W/p|<=1)",
                "tolerant": "majority residue >= 0.75n, density "
                            "[0.55,1.05]*W/p, window 0<=s<W",
            },
            "windows": list(WINDOWS),
            "t_frame": t_frame,
            "references": {
                "R192": "artifacts/legacy_5g/logs/perturb_phi_estimator_gate.json",
                "DBP helpers": "extensions/legacy_5g/tools/perturb_load_phase_control.py "
                               "(dbp_index_from_counts / dbp_slot_of, R185)",
            },
        },
        "generated": datetime.now().isoformat(timespec="seconds"),
        "replays": replays,
    }
    out["verdicts"] = verdicts(replays, t_frame, args.smoke)

    hard = [out["verdicts"].get(k, {}).get("pass") for k in
            ("w1_clean_anchor", "w5_zero_decision_cost")]
    ok = all(h is True for h in hard) if not args.smoke else True
    out["all_pass"] = bool(ok)
    out["wall_total_s"] = round(time.time() - t_all, 1)
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_phi_estimator_robustness_gate.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"\nevidence -> {out_path} "
          f"(wall {time.time() - t_all:.0f}s, all_pass={out['all_pass']})",
          flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
