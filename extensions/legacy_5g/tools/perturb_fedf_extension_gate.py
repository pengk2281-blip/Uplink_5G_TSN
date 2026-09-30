"""R189 (2026-09-04): f-EDF adoption-path extension gate — S1 light no-harm,
S2 heavy-1000sf stability, S3 ABP x f-EDF stacking (eval-only, pre-registered).

BACKGROUND: R188 (artifacts/legacy_5g/logs/perturb_gb_edf_probe.json) validated freshness-aware
EDF gateway injection (f-EDF: serve by effective expiry
min(gw_arrival+2, e2e-deadline) ascending) on the agent track heavy cells
(300sf x seeds 42..46): e2e +752.8/+451.0, gb-stale -71%/-49%, retention
0.18->0.33/0.30, Fig.8 heavy e2e gap closure 67%/82%, MCG baseline +6.7%/+4.6%,
purge~0 + deadline_miss=0 (pure service ordering). Adoption path approved by
user (2026-09-04): f-EDF enters as an INNOVATION-track mechanism with the ABP
architecture (production reproduction path _select_batch_unbiased stays
paper-faithful); this gate performs the pre-registered extension validation.

DESIGN: three stages, one probe, JSON rewritten after each stage (partial
evidence survives interruption). Stage order S1 -> S3 -> S2 (fast first).

S1 (light no-harm, AGENT track, 300sf x seeds 42..46):
    {poisson_light, beta_light} x arms A0 (production GB order) x gateway
    {G0 hash, G1 f-EDF}; tracks gb_enhanced + mcg_no_gb (r142 machinery,
    calibration agents, G0 bitwise self-checked vs production).
    S1-V1 (no-harm, HARD): G1-G0 paired e2e CI lower bound >= 0 in BOTH
        light scenarios (null or positive both pass; harm fails).
    S1-V2 (mechanism, descriptive): gb-stage stale diff direction <= 0.
    Rationale: light retains 93.6%/81.2% of the 5G gain (R142) — some
    compression exists (esp. beta_light), small positive or null expected.

S3 (ABP x f-EDF stacking, STATIC budget-conserved track, phi=0.75, 300sf,
    seeds 42..46):
    cells phase {slot0_r155 (aligned collapse), random_per_device,
    balance4 (ABP)} x gateway {G0, G1}, metric e2e aos_cqf. G1 is injected
    by wrapping r142.e2e_replay inside run_static_e2e_cell (G0 = original
    machinery, bitwise comparable to the R173/R182 logged per-seed rows).
    S3-V1 (no-harm, HARD): G1-G0 paired CI lower bound >= 0 in all 6 cells
        (phase x scenario).
    S3-V2 (ordering lever in the collapse regime, HARD): G1-G0 > 0 with CI
        excluding 0 under slot0_r155 in >= 1 scenario (ordering deaths
        concentrate where the pile-up is worst).
    S3-V3 (stacking, pre-registered interpretation table — neither outcome
        is a FAIL): under balance4, if G1-G0 CI excludes 0 positively ->
        "composes" (additive layers); if CI contains 0 -> "overlaps" (ABP
        already removes the overload deaths f-EDF recovers). Reported with
        magnitude; descriptive complementarity check: mean gain(aligned)
        >= mean gain(abp) (predicted: more overload -> more recoverable
        ordering deaths).
    S3-V4 (audit, HARD): G0 cells bitwise == R173/R182 logged rows
        (base_slot0/random_base vs artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.
        json, balance4 vs artifacts/legacy_5g/logs/perturb_arrival_balance_gate.json, same
        scenario/phi/seed) AND ABP main effect replicates under G0
        (balance4 - base_slot0 > 0, CI excludes 0, both scenarios).

S2 (heavy 1000sf stability, AGENT track, seeds 42..46, arms=A0 only):
    S2-V1 (HARD): G1-G0 > 0 CI excludes 0, both scenarios.
    S2-V2 (HARD): per-sf gain mean within [0.67, 1.33] x of the R188 300sf
        reference (PoH 752.8/300 = 2.509/sf, BeH 451.0/300 = 1.503/sf).
    S3-V3 -> S2-V3 (audit, HARD): A0xG0 imp_e2e mean within +/-3pp of the
        R142 1000sf registered values (PoH 9.04, BeH 11.63).

RUN:
  python extensions/legacy_5g/tools/perturb_fedf_extension_gate.py            # full (~25 min)
  python extensions/legacy_5g/tools/perturb_fedf_extension_gate.py --smoke    # 60sf sanity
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
import copy
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

SEEDS = (42, 43, 44, 45, 46)
SF_S1 = 300
SF_S2 = 1000
SF_S3 = 300
S3_PHI = 0.75
# phase_mode -> label (+ R173 column name for the anchor audit)
S3_PHASES = (
    ("slot0_r155", "aligned", "base_slot0"),
    ("random_per_device", "random", "random_base"),
    ("balance4", "abp", None),  # balance4 anchored against the R182 log
)
R188_GAIN_PER_SF = {"poisson_heavy": 752.8 / 300.0, "beta_heavy": 451.0 / 300.0}
R142_IMPE2E_1000SF = {"poisson_heavy": 9.04, "beta_heavy": 11.63}


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_r188 = _load_tool("r188_probe", "perturb_gb_edf_probe.py")
_e2e = _load_tool("e2e_gate", "perturb_static_e2e_gate.py")


def _derive(row: dict, mcg_row: dict | None, n_arm: float,
            n_mcg: float) -> dict:
    """Attach the R188 derived metrics to a replay row."""
    row["imp_5g_pct"] = _r188.pct(n_arm, n_mcg)
    if mcg_row is not None:
        row["imp_e2e_pct"] = _r188.pct(row["success"], mcg_row["success"])
        row["retention"] = (row["imp_e2e_pct"] / row["imp_5g_pct"]) \
            if row["imp_5g_pct"] else 0.0
    else:
        row["imp_e2e_pct"] = 0.0
        row["retention"] = 0.0
    row["stage_success_split"] = _r188._stage_split(row["success_detail"])
    row["stale_gb_stage"] = _r188._bucket_sum(row["buckets"], "stale", "gb")
    row["stale_total"] = _r188._bucket_sum(row["buckets"], "stale")
    return row


def _replay(params, arrivals, scheduler: str, gw_policy: str) -> dict:
    if gw_policy == "G0_hash":
        return _r188.e2e_replay_selfchecked(params, arrivals, scheduler,
                                            gw_policy)
    return _r188._replay(params, arrivals, scheduler, gw_policy)


# ---------------------------------------------------------------------------
# S1/S2: agent-track cells (r188 run_5g_stage, arms subset)
# ---------------------------------------------------------------------------

def run_agent_cell(distribution: str, scenario: str, sf: int, seed: int) -> dict:
    combo = f"{distribution}_{scenario}"
    print(f"  [{combo} seed={seed} sf={sf}] 5G stage ...", flush=True)
    stage = _r188.run_5g_stage(distribution, scenario, sf, seed,
                               arms=("A0_polling",))
    params = stage["params"]
    n_mcg = stage["n5g"]["mcg_no_gb"]
    cell = {
        "seed": seed,
        "sf": sf,
        "n5g": {"A0_polling": stage["n5g"]["A0_polling"],
                "mcg_no_gb": n_mcg},
        "binding": stage["binding"],
        "stage_elapsed_s": stage["elapsed_s"],
        "e2e": {},
    }
    e2e = cell["e2e"]
    for pol in ("G0_hash", "G1_fedf"):
        mcg_row = _replay(params, stage["arrivals"]["mcg_no_gb"], "aos_cqf", pol)
        _derive(mcg_row, None, n_mcg, n_mcg)
        e2e[f"mcg_no_gbx{pol}"] = mcg_row
        row = _replay(params, stage["arrivals"]["A0_polling"], "aos_cqf", pol)
        _derive(row, mcg_row, stage["n5g"]["A0_polling"], n_mcg)
        e2e[f"A0_pollingx{pol}"] = row
    cqf = _r188._replay(params, stage["arrivals"]["A0_polling"], "cqf",
                        "G0_hash")
    cell["cqf_anchor"] = {
        "success": cqf["success"],
        "equals-aos": cqf["success"] == e2e["A0_pollingxG0_hash"]["success"],
    }
    return cell


def _g1_g0_diffs(cells: list) -> list:
    return [c["e2e"]["A0_pollingxG1_fedf"]["success"]
            - c["e2e"]["A0_pollingxG0_hash"]["success"] for c in cells]


def agent_stage(combos: list[tuple[str, str]], sf: int, seeds: list[int],
                enforce: bool) -> dict:
    res = {"sf": sf, "seeds": list(seeds), "cells_by_combo": {}}
    for distribution, scenario in combos:
        combo = f"{distribution}_{scenario}"
        cells = []
        for seed in seeds:
            cell = run_agent_cell(distribution, scenario, sf, seed)
            cells.append(cell)
            g0 = cell["e2e"]["A0_pollingxG0_hash"]
            g1 = cell["e2e"]["A0_pollingxG1_fedf"]
            print(f"    seed {seed}: G0 e2e={g0['success']} "
                  f"impe2e={g0['imp_e2e_pct']:.1f}% "
                  f"ret={g0['retention']:.2f} stale_gb={g0['stale_gb_stage']}"
                  f" | G1 e2e={g1['success']} "
                  f"impe2e={g1['imp_e2e_pct']:.1f}% "
                  f"ret={g1['retention']:.2f} stale_gb={g1['stale_gb_stage']}"
                  f" | cqf==aos {cell['cqf_anchor']['equals-aos']}",
                  flush=True)
        res["cells_by_combo"][combo] = cells
    if enforce:
        res["verdicts"] = {}
        all_no_harm = True
        for combo, cells in res["cells_by_combo"].items():
            ci = _r188.paired_ci(_g1_g0_diffs(cells))
            st = [c["e2e"]["A0_pollingxG1_fedf"]["stale_gb_stage"]
                  - c["e2e"]["A0_pollingxG0_hash"]["stale_gb_stage"]
                  for c in cells]
            ok = ci["ci_lo"] >= -1e-9
            all_no_harm &= ok
            res["verdicts"][combo] = {
                "G1_minus_G0_e2e": ci,
                "stale_gb_diff_mean": float(np.mean(st)),
                "no_harm_PASS": ok,
            }
        res["verdicts"]["S1_V1_no_harm_all"] = bool(all_no_harm)
    return res


# ---------------------------------------------------------------------------
# S3: static-track ABP x f-EDF factorial (r173/r182 machinery + G1 wrapper)
# ---------------------------------------------------------------------------

_G0_STASH: dict = {}
_G1_STASH: dict = {}
_orig_e2e_replay = None


def _install_replay_patch():
    global _orig_e2e_replay
    _orig_e2e_replay = _e2e.r142.e2e_replay

    def _both(params, arrivals, scheduler):
        g0 = _orig_e2e_replay(params, arrivals, scheduler)
        _G0_STASH[scheduler] = g0
        _G1_STASH[scheduler] = _r188._replay(
            params,
            [[copy.deepcopy(f) for f in batch] for batch in arrivals],
            scheduler, "G1_fedf")
        return g0

    _e2e.r142.e2e_replay = _both


def _remove_replay_patch():
    if _orig_e2e_replay is not None:
        _e2e.r142.e2e_replay = _orig_e2e_replay


def run_s3_cell(scenario: str, distribution: str, sf: int, phi: float,
                phase_mode: str, seed: int) -> dict:
    _G0_STASH.clear()
    _G1_STASH.clear()
    _install_replay_patch()
    try:
        cell = _e2e.run_static_e2e_cell(scenario, distribution, sf, phi,
                                        phase_mode, False, seed=seed)
    finally:
        _remove_replay_patch()
    g0, g1 = _G0_STASH["aos_cqf"], _G1_STASH["aos_cqf"]
    cell["gw"] = {
        "G0_e2e": int(cell["e2e_success"]["aos_cqf"]),
        "G1_e2e": int(g1["success"]),
        "G0_stale_gb": _r188._bucket_sum(g0["buckets"], "stale", "gb"),
        "G1_stale_gb": _r188._bucket_sum(g1["buckets"], "stale", "gb"),
        "G0_stale_total": _r188._bucket_sum(g0["buckets"], "stale"),
        "G1_stale_total": _r188._bucket_sum(g1["buckets"], "stale"),
        "G1_injected": int(g1["injected"]),
        "G1_discarded": int(g1["discarded"]),
        "cqf_eq_aos_G0": bool(cell["e2e_cqf_eq_aos"]),
    }
    return cell


def _s3_anchor_maps():
    by173 = {}
    p173 = ROOT / "artifacts/legacy_5g/logs" / "perturb_static_e2e_gate_multiseed.json"
    if p173.exists():
        d = json.loads(p173.read_text(encoding="utf-8"))
        for c in d.get("cells", []):
            by173[(c["scenario"], float(c["phi"]), int(c["seed"]),
                   c["col"])] = c
    by182 = {}
    p182 = ROOT / "artifacts/legacy_5g/logs" / "perturb_arrival_balance_gate.json"
    if p182.exists():
        d = json.loads(p182.read_text(encoding="utf-8"))
        for c in d.get("cells", []):
            if c.get("phase_mode") == "balance4":
                by182[(c["scenario"], float(c["phi"]), int(c["seed"]))] = c
    return by173, by182


def s3_stage(seeds: list[int], sf: int, enforce: bool) -> dict:
    res = {"sf": sf, "phi": S3_PHI, "seeds": list(seeds), "cells": []}
    by_key = {}
    for scenario, distribution in (("heavy", "beta"), ("heavy", "poisson")):
        for phase_mode, label, _col in S3_PHASES:
            for seed in seeds:
                t0 = time.time()
                cell = run_s3_cell(scenario, distribution, sf, S3_PHI,
                                   phase_mode, seed)
                cell["label"] = label
                cell["wall_s"] = round(time.time() - t0, 1)
                res["cells"].append(cell)
                by_key[(cell["scenario"], label, seed)] = cell
                print(f"    {cell['scenario']} {label} seed={seed}: "
                      f"gb={cell['gb_total_5g']} G0={cell['gw']['G0_e2e']} "
                      f"G1={cell['gw']['G1_e2e']} "
                      f"stale_gb {cell['gw']['G0_stale_gb']}"
                      f"->{cell['gw']['G1_stale_gb']} "
                      f"[{cell['wall_s']}s]", flush=True)
    if not enforce:
        return res

    # ---- S3-V1/V2/V3 paired verdicts ----
    res["verdicts"] = {}
    gains = {}
    for scen in ("heavy_beta", "heavy_poisson"):
        for label in ("aligned", "random", "abp"):
            diffs = [by_key[(scen, label, s)]["gw"]["G1_e2e"]
                     - by_key[(scen, label, s)]["gw"]["G0_e2e"]
                     for s in seeds]
            gains[(scen, label)] = diffs
            res["verdicts"][f"{scen}@{label}"] = {
                "G1_minus_G0_e2e": _r188.paired_ci(diffs)}
    no_harm = all(
        res["verdicts"][f"{scen}@{label}"]["G1_minus_G0_e2e"]["ci_lo"] >= -1e-9
        for scen in ("heavy_beta", "heavy_poisson")
        for label in ("aligned", "random", "abp"))
    collapse_gain = [
        res["verdicts"][f"{scen}@aligned"]["G1_minus_G0_e2e"]["ci_lo"] > 0
        for scen in ("heavy_beta", "heavy_poisson")]
    abp_cis = {scen: res["verdicts"][f"{scen}@abp"]["G1_minus_G0_e2e"]
               for scen in ("heavy_beta", "heavy_poisson")}
    stacking = {
        scen: ("composes" if abp_cis[scen]["ci_lo"] > 0 else "overlaps")
        for scen in abp_cis}
    complementarity = {
        scen: float(np.mean(gains[(scen, "aligned")]))
        >= float(np.mean(gains[(scen, "abp")]))
        for scen in ("heavy_beta", "heavy_poisson")}
    # ABP ranking preservation under G1 (descriptive)
    rank_g1 = {}
    for scen in ("heavy_beta", "heavy_poisson"):
        d = [by_key[(scen, "abp", s)]["gw"]["G1_e2e"]
             - by_key[(scen, "random", s)]["gw"]["G1_e2e"] for s in seeds]
        rank_g1[scen] = _r188.paired_ci(d)

    # ---- S3-V4 anchors + ABP main-effect replication ----
    by173, by182 = _s3_anchor_maps()
    anchor_issues = []
    for scen, seed in ((s, sd) for s in ("heavy_beta", "heavy_poisson")
                       for sd in seeds):
        cell = by_key[(scen, "aligned", seed)]
        ref = by173.get((scen, S3_PHI, seed, "base_slot0"))
        if ref is None or cell["gw"]["G0_e2e"] != ref["e2e_success"]["aos_cqf"]:
            anchor_issues.append(f"anchor base_slot0 {scen} seed={seed}")
        cell = by_key[(scen, "random", seed)]
        ref = by173.get((scen, S3_PHI, seed, "random_base"))
        if ref is None or cell["gw"]["G0_e2e"] != ref["e2e_success"]["aos_cqf"]:
            anchor_issues.append(f"anchor random_base {scen} seed={seed}")
        cell = by_key[(scen, "abp", seed)]
        ref = by182.get((scen, S3_PHI, seed))
        if ref is None or cell["gw"]["G0_e2e"] != ref["e2e_success"]["aos_cqf"]:
            anchor_issues.append(f"anchor balance4 {scen} seed={seed}")
    abp_main = {}
    for scen in ("heavy_beta", "heavy_poisson"):
        d = [by_key[(scen, "abp", s)]["gw"]["G0_e2e"]
             - by_key[(scen, "aligned", s)]["gw"]["G0_e2e"] for s in seeds]
        abp_main[scen] = _r188.paired_ci(d)
    abp_replicates = all(v["ci_lo"] > 0 for v in abp_main.values())

    res["verdicts"]["meta"] = {
        "S3_V1_no_harm_all_6": bool(no_harm),
        "S3_V2_collapse_gain_ge1_scenario": bool(any(collapse_gain)),
        "S3_V3_stacking": stacking,
        "S3_V3_complementarity_mean_aligned_ge_abp": complementarity,
        "S3_V3_abp_vs_random_under_G1": rank_g1,
        "S3_V4_anchor_issues": anchor_issues,
        "S3_V4_anchors_bitwise": not anchor_issues,
        "S3_V4_abp_main_effect_G0": abp_main,
        "S3_V4_abp_main_replicates": bool(abp_replicates),
    }
    return res


# ---------------------------------------------------------------------------
# S2 verdicts (stability + audit) attach to the agent-stage result
# ---------------------------------------------------------------------------

def s2_verdicts(res: dict, sf: int) -> dict:
    v = {}
    positive = True
    stable = True
    audit = True
    for combo, cells in res["cells_by_combo"].items():
        ci = _r188.paired_ci(_g1_g0_diffs(cells))
        positive &= ci["ci_lo"] > 0
        per_sf = ci["mean"] / sf
        ref = R188_GAIN_PER_SF[combo]
        ratio = per_sf / ref
        stable &= (0.67 <= ratio <= 1.33)
        imp = float(np.mean([c["e2e"]["A0_pollingxG0_hash"]["imp_e2e_pct"]
                             for c in cells]))
        audit &= abs(imp - R142_IMPE2E_1000SF[combo]) <= 3.0
        v[combo] = {
            "G1_minus_G0_e2e": ci,
            "gain_per_sf": per_sf,
            "r188_ref_per_sf": ref,
            "ratio_vs_r188": ratio,
            "imp_e2e_A0G0_mean": imp,
            "stable_PASS": bool(0.67 <= ratio <= 1.33),
            "audit_PASS": bool(abs(imp - R142_IMPE2E_1000SF[combo]) <= 3.0),
        }
    v["S2_V1_positive_both"] = bool(positive)
    v["S2_V2_persf_stable_both"] = bool(stable)
    v["S2_V3_audit_both"] = bool(audit)
    return v


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--out", default=str(
        ROOT / "artifacts/legacy_5g/logs" / "perturb_fedf_extension_gate.json"))
    args = ap.parse_args()

    seeds = [42] if args.smoke else [int(s) for s in args.seeds.split(",")]
    sf_s1 = 60 if args.smoke else SF_S1
    sf_s3 = 60 if args.smoke else SF_S3
    sf_s2 = 60 if args.smoke else SF_S2
    # smoke: shorten S3 phi grid is fixed; enforce only in full mode
    enforce = not args.smoke
    s1_combos = (("beta", "light"),) if args.smoke \
        else (("poisson", "light"), ("beta", "light"))

    out_path = Path(args.out)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "smoke": bool(args.smoke),
        "note": "R189 eval-only pre-registered extension gate; production "
                "config/code unchanged",
        "protocol": {
            "seeds": seeds,
            "sf": {"S1": sf_s1, "S3": sf_s3, "S2": sf_s2},
            "s3_phi": S3_PHI,
            "reference": {
                "R188": "artifacts/legacy_5g/logs/perturb_gb_edf_probe.json",
                "R173": "artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json",
                "R182": "artifacts/legacy_5g/logs/perturb_arrival_balance_gate.json",
                "R142": "artifacts/legacy_5g/logs/r142_fig8_e2e_decomposition.json",
            },
        },
    }

    t_all = time.time()

    print(f"\n=== S1 light no-harm ({sf_s1}sf x seeds {seeds}) ===", flush=True)
    payload["S1"] = agent_stage(s1_combos, sf_s1, seeds, enforce)
    out_path.write_text(json.dumps(payload, indent=1, default=str),
                        encoding="utf-8")

    print(f"\n=== S3 ABP x f-EDF stacking (phi={S3_PHI}, {sf_s3}sf x seeds "
          f"{seeds}) ===", flush=True)
    payload["S3"] = s3_stage(seeds, sf_s3, enforce)
    out_path.write_text(json.dumps(payload, indent=1, default=str),
                        encoding="utf-8")

    print(f"\n=== S2 heavy 1000sf stability ({sf_s2}sf x seeds {seeds}) ===",
          flush=True)
    combos_s2 = (("beta", "heavy"),) if args.smoke \
        else (("poisson", "heavy"), ("beta", "heavy"))
    payload["S2"] = agent_stage(combos_s2, sf_s2, seeds, enforce)
    if enforce:
        payload["S2"]["verdicts"] = s2_verdicts(payload["S2"], sf_s2)
        for k in ("S1", "S3", "S2"):
            v = payload.get(k, {}).get("verdicts", {})
            if v:
                print(f"\n--- {k} verdicts ---", flush=True)
                for name, item in v.items():
                    print(f"  {name}: {json.dumps(item, default=str)[:200]}",
                          flush=True)
    out_path.write_text(json.dumps(payload, indent=1, default=str),
                        encoding="utf-8")
    print(f"\nsaved: {out_path} (wall {time.time() - t_all:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
