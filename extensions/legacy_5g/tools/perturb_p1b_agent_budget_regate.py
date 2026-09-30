"""R174: budget-load re-gate of EXISTING agents + e2e oracle (TCCN G4/G5).

Context (R170-R173, docs/design/legacy_5g/TCCN_positive_contribution_standard.md v0.5):
all agent-track e2e evidence (R168/d13_e2e_agent_gate, R161 fair retrain,
E4 matrix) was built on the LEGACY generator (R155 load drift + slot-0
aligned).  Under the corrected budget_constant generator the STATIC track
verdict is closed (R171/R172 single seed, R173 5-seed CI): structure-aware
static mechanism SRp < random-phase remedy on 5G and e2e.  The remaining
open question (P1b, eval-only half) is what the EXISTING learned agents
do under the corrected generator:
  (i)   do the trained agents keep their aligned-region advantage
        (d7b vs ctrl/ctrl_stg; vs static SRp) at budget load?
  (ii)  is the "free random-phase remedy" still free when a learned
        agent (trained on aligned slots) controls the MAC?
  (iii) phi=0 no-regression anchors under budget (bitwise vs E4/d13).

Grid (per scenario heavy_beta/heavy_poisson, 300 sf, 3 runs seed 42..44):
  phi=0.0 : ctrl(slot0) anchor, d7b(stagger env) anchor   [legacy==budget]
  phi=0.5 : d7b50 (stagger env) x {aligned(stagger), random_per_device}
  phi=0.75/1.0: {d7b(stag,feat), ctrl(no-stag), ctrl_stg(stag)} x
                {aligned, random_per_device}
Aligned means the generator phase the model was trained with (d7b/ctrl_stg:
phase=stagger class slots; ctrl: phase=slot0).  Random phase randomises the
per-device periodic slot while the ENV feature/class bookkeeping keeps its
training semantics -> feature mismatch under random is itself a finding.

Static references come from R173 logs (same seeds 42..44, 300 sf) for
base_slot0 / srp / random_base at the same phi, 5G gb and e2e aos_cqf.

PREREGISTERED EVAL-ONLY VERDICTS (adjudicate when runs==3):
  A aligned learning layer vs mechanism: e2e(d7b) vs e2e(ctrl_stg) at
    phi=0.75 and 1.0 (features on top of stagger); plus both vs R173
    static SRp mean.
  B free random remedy under agents: per agent cell, mean e2e(random) vs
    mean e2e(aligned) (>= -1% relative => random not worse for that
    agent family).
  C mainline claim d7b vs ctrl (phi=0.75) and d7b50 vs ctrl (phi=0.5)
    at budget load, 5G + e2e (paper claim requires e2e retention > 0).
  D phi=0 anchors bitwise (<=0.5% per-run) vs E4/d13 logs.
Evidence: artifacts/legacy_5g/logs/perturb_p1b_agent_budget_regate.json.  Read-only probe
(no training, no production change).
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
import os
import sys
import time
import types
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(os.environ.get("TEMP", "/tmp")) / "mplcache_r174"),
)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import random  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


r170 = _load_tool("perturb_load_phase_control_probe",
                  "perturb_load_phase_control.py")
ag = _load_tool("d13_agent_gate_probe", "d13_e2e_agent_gate.py")

d6 = ag.d6
r142 = ag.r142
LoadPhaseFlowGenerator = r170.LoadPhaseFlowGenerator
SCHEDULERS = ("cqf", "aos_cqf")
MAIN = "aos_cqf"
SEED = 42
EVAL_SF = 300
NUM_RUNS = 3
DIST_BY_SCENARIO = {"heavy_beta": "beta", "heavy_poisson": "poisson"}
# (col, phi, model_key, phase_mode, use_features); env_stagger derived.
CELLS = [
    ("ctrl", 0.0, "ctrl", "slot0_r155", False),
    ("d7b", 0.0, "d7b", "stagger", True),
    ("d7b50", 0.5, "d7b50", "stagger", True),
    ("d7b50", 0.5, "d7b50", "random_per_device", True),
    ("d7b", 0.75, "d7b", "stagger", True),
    ("d7b", 0.75, "d7b", "random_per_device", True),
    ("ctrl", 0.75, "ctrl", "slot0_r155", False),
    ("ctrl", 0.75, "ctrl", "random_per_device", False),
    ("ctrl_stg", 0.75, "ctrl", "stagger", False),
    ("ctrl_stg", 0.75, "ctrl", "random_per_device", False),
    ("d7b", 1.0, "d7b", "stagger", True),
    ("d7b", 1.0, "d7b", "random_per_device", True),
    ("ctrl", 1.0, "ctrl", "slot0_r155", False),
    ("ctrl", 1.0, "ctrl", "random_per_device", False),
    ("ctrl_stg", 1.0, "ctrl", "stagger", False),
    ("ctrl_stg", 1.0, "ctrl", "random_per_device", False),
]
# model keys copied from d13 module (kept explicit for self-containment)
MODEL_KEYS = {"d7b": ("d6phi75_stg", 21), "d7b50": ("d6phi50_stg", 21),
              "ctrl": (None, 20)}


def model_path(scenario: str, key: str) -> Path:
    tag, _ = MODEL_KEYS[key]
    if tag is None:
        return ROOT / "artifacts/legacy_5g/models" / f"cmappo_{scenario}.pt"
    return ROOT / "artifacts/legacy_5g/models" / f"cmappo_{scenario}_{tag}.pt"


def env_stagger_for(col: str, use_features: bool) -> bool:
    """Training env semantics: feature agents and ctrl_stg see class slots."""
    if use_features:
        return True
    return col == "ctrl_stg"


def build_env_budget(sim, distribution: str, episode_subframes: int,
                     phi: float, phase_mode: str, use_features: bool,
                     env_stagger: bool, seed: int):
    gen = LoadPhaseFlowGenerator.from_generator(
        sim.flow_generator, phi, load_mode="budget_constant",
        phase_mode=phase_mode, phase_seed=seed)
    return d6.PeriodEnv(
        sim.params, sim.channel_model, sim.frame_structure, sim.sic_decoder,
        num_devices=sim.num_devices, distribution=distribution,
        total_subframes=episode_subframes, t_sub=sim.t_sub,
        reward_mode="bs_decoded", use_gb=True,
        phi=phi, stagger=env_stagger, flow_generator=gen,
        use_features=use_features)


def _mean(vals):
    return float(sum(vals)) / len(vals) if vals else float("nan")


def _rel(a, b):
    return (a - b) / b * 100.0 if b else float("nan")


def eval_cell(agent, scenario: str, distribution: str, phi: float,
              phase_mode: str, use_features: bool, env_stagger: bool,
              seed: int, num_runs: int, eval_sf: int) -> list[dict]:
    """Per-run deterministic agent rollout on the budget generator with
    TSN arrival collection (same semantics as d13.eval_collect)."""
    runs_out = []
    for run in range(num_runs):
        rs = seed + run
        random.seed(rs)
        np.random.seed(rs)
        torch.manual_seed(rs)
        sim = d6.build_sim(scenario, distribution, eval_sf)
        env = build_env_budget(sim, distribution, eval_sf, phi, phase_mode,
                               use_features, env_stagger, rs)
        params = sim.params
        arrivals = [[] for _ in range(eval_sf)]
        flow_meta = {}
        bucket = {"zero_margin": 0, "out_of_window": 0}
        inner = env.mcg_framework
        orig_process = inner.process_subframe

        def _patched(self, devices, flows, sf, action_dicts=None):
            results_5g, stats_5g = orig_process(devices, flows, sf,
                                                action_dicts)
            best = gp._best_transmission_results(results_5g)
            for result in best.values():
                snap = getattr(result, "flow_snapshot", None)
                meta = {
                    "stage": getattr(result, "stage", "?"),
                    "latency_slots": int(getattr(result, "latency_slots", 0)),
                    "flow_type": ag.flow_type_name(
                        snap.flow_type.value if snap is not None else -1),
                    "deadline": (float(snap.deadline)
                                 if snap is not None else -1.0),
                    "hop": int(r142._tsn_hop_slots(snap))
                           if snap is not None else 1,
                }
                tsn_flow = gp._fig8_tsn_flow_from_result(params, result)
                if tsn_flow is None:
                    bucket["zero_margin"] += 1
                    continue
                entry_slot = int(round(
                    tsn_flow.generation_time / params.slot_duration_ms))
                entry_subframe = entry_slot // params.T_frame
                if 0 <= entry_subframe < eval_sf:
                    tsn_flow._5g_meta = meta
                    arrivals[entry_subframe].append(tsn_flow)
                    flow_meta[int(result.flow_id)] = meta
                else:
                    bucket["out_of_window"] += 1
            return results_5g, stats_5g

        inner.process_subframe = types.MethodType(_patched, inner)
        total = 0.0
        elapsed = 0.0
        try:
            obs = env.reset()
            t0 = time.time()
            for _ in range(eval_sf):
                actions, _, _ = agent.select_actions(obs,
                                                     deterministic=True)
                obs, reward, done, _ = env.step(
                    agent.decode_actions(actions))
                total += float(reward)
                if done:
                    break
            elapsed = time.time() - t0
        finally:
            inner.process_subframe = orig_process
        e2e = {}
        for scheduler in SCHEDULERS:
            e2e[scheduler] = r142.e2e_replay(params, arrivals, scheduler)
        rec = {
            "rs": rs,
            "gb_total_5g": float(total),
            "n_arrivals_tsn": int(sum(len(b) for b in arrivals)),
            "zero_margin": int(bucket["zero_margin"]),
            "out_of_window": int(bucket["out_of_window"]),
            "e2e_success": {s: int(e2e[s]["success"]) for s in SCHEDULERS},
            "e2e_cqf_eq_aos": bool(
                e2e["cqf"]["success"] == e2e["aos_cqf"]["success"]),
            "elapsed_s": round(elapsed, 1),
        }
        runs_out.append(rec)
        print("    run rs=%d 5G=%.0f arr=%d e2e_aos=%d (t=%.1fs)"
              % (rs, total, rec["n_arrivals_tsn"],
                 rec["e2e_success"][MAIN], rec["elapsed_s"]), flush=True)
    return runs_out


def _r173_static(scenario: str) -> dict:
    """Static per-(phi,col) means over R173 seeds 42..44 (300 sf)."""
    p = ROOT / "artifacts/legacy_5g/logs" / "perturb_static_e2e_gate_multiseed.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    want_seeds = {42, 43, 44}
    for c in d.get("cells", []):
        if c["scenario"] != scenario or int(c["seed"]) not in want_seeds:
            continue
        key = (float(c["phi"]), c["col"])
        out.setdefault(key, []).append({
            "gb": float(c["gb_total_5g"]),
            "e2e": float(c["e2e_success"][MAIN]),
        })
    agg = {}
    for (phi, col), rows in out.items():
        agg.setdefault(phi, {})[col] = {
            "gb_mean": _mean([r["gb"] for r in rows]),
            "e2e_mean": _mean([r["e2e"] for r in rows]),
        }
    return agg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenarios", nargs="+",
                    default=["heavy_beta", "heavy_poisson"])
    ap.add_argument("--eval-runs", type=int, default=NUM_RUNS)
    ap.add_argument("--sf", type=int, default=EVAL_SF)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    scenarios = ["heavy_beta"] if args.smoke else list(args.scenarios)
    num_runs = 1 if args.smoke else args.eval_runs
    sf = 40 if args.smoke else args.sf
    adjudicate = (num_runs == NUM_RUNS and sf == EVAL_SF)
    cells = CELLS if not args.smoke else [
        ("ctrl", 0.75, "ctrl", "slot0_r155", False),
        ("ctrl", 0.75, "ctrl", "random_per_device", False),
    ]

    agents = {}
    results = {}
    t_all = time.time()
    for scenario in scenarios:
        distribution = DIST_BY_SCENARIO[scenario]
        scen_rows = {}
        for col, phi, model_key, phase_mode, use_feat in cells:
            ckey = (scenario, model_key)
            if ckey not in agents:
                path = model_path(scenario, model_key)
                if not path.exists():
                    raise FileNotFoundError(f"missing model: {path}")
                _, state_dim = MODEL_KEYS[model_key]
                agents[ckey] = d6.load_agent(str(path), state_dim)
            agent = agents[ckey]
            env_stag = env_stagger_for(col, use_feat)
            print(f"\n=== {scenario} phi={phi:g} col={col} "
                  f"(model={model_key} phase={phase_mode} "
                  f"feat={use_feat} env_stag={env_stag}) x {num_runs} ===",
                  flush=True)
            runs = eval_cell(agent, scenario, distribution, phi, phase_mode,
                             use_feat, env_stag, SEED, num_runs, sf)
            anchor = None
            anchor_pass = None
            if abs(phi) < 1e-9 and adjudicate:
                try:
                    anchor = ag._anchor_runs(scenario, col, 0.0)[:num_runs]
                    errs = [abs(r["gb_total_5g"] - a) / a * 100.0
                            for r, a in zip(runs, anchor)]
                    anchor_pass = bool(max(errs) <= 0.5)
                except Exception as exc:  # anchor missing -> informational
                    print("anchor lookup skipped: %s" % exc, flush=True)
            row = {
                "phi": phi, "col": col, "model": model_key,
                "phase_mode": phase_mode, "use_features": bool(use_feat),
                "env_stagger": bool(env_stag),
                "gb_5g_mean": _mean([r["gb_total_5g"] for r in runs]),
                "gb_5g_runs": [r["gb_total_5g"] for r in runs],
                "e2e_aos_mean": _mean(
                    [r["e2e_success"][MAIN] for r in runs]),
                "e2e_aos_runs": [r["e2e_success"][MAIN] for r in runs],
                "e2e_cqf_mean": _mean([r["e2e_success"]["cqf"]
                                       for r in runs]),
                "anchor_runs": anchor,
                "anchor_pass": anchor_pass,
                "elapsed_s_mean": _mean([r["elapsed_s"] for r in runs]),
            }
            scen_rows[f"{col}@{phi:g}|{phase_mode}"] = row
        results[scenario] = scen_rows

    # ---- verdicts ----
    verdicts = {}
    for scenario in scenarios:
        rows = results[scenario]
        r173 = _r173_static(scenario) if adjudicate else {}
        v = {"adjudicated": adjudicate}

        def g(col, phi, phase):
            return rows.get(f"{col}@{phi:g}|{phase}")

        anchors = [g("ctrl", 0.0, "slot0_r155"), g("d7b", 0.0, "stagger")]
        v["phi0_anchor_pass_all"] = bool(adjudicate and all(
            x is not None and x["anchor_pass"] for x in anchors))
        v["phi0_ctrl_gb"] = (g("ctrl", 0.0, "slot0_r155") or {}).get(
            "gb_5g_mean")
        v["phi0_d7b_gb"] = (g("d7b", 0.0, "stagger") or {}).get(
            "gb_5g_mean")
        for phi in (0.75, 1.0):
            key = f"phi={phi:g}"
            seg = {}
            for col in ("d7b", "ctrl", "ctrl_stg"):
                al = g(col, phi, "stagger" if col != "ctrl" else "slot0_r155")
                rn = g(col, phi, "random_per_device")
                if al is None or rn is None:
                    continue
                seg[col] = {
                    "aligned_e2e": al["e2e_aos_mean"],
                    "aligned_gb": al["gb_5g_mean"],
                    "random_e2e": rn["e2e_aos_mean"],
                    "random_gb": rn["gb_5g_mean"],
                    "random_minus_aligned_e2e_pct": _rel(
                        rn["e2e_aos_mean"], al["e2e_aos_mean"]),
                }
            stat = r173.get(float(phi), {})
            srp = stat.get("srp", {})
            rnd = stat.get("random_base", {})
            base = stat.get("base_slot0", {})
            seg["static_srp"] = {"e2e": srp.get("e2e_mean"),
                                 "gb": srp.get("gb_mean")}
            seg["static_random"] = {"e2e": rnd.get("e2e_mean"),
                                    "gb": rnd.get("gb_mean")}
            seg["static_base"] = {"e2e": base.get("e2e_mean"),
                                  "gb": base.get("gb_mean")}
            if "d7b" in seg and "ctrl_stg" in seg and "ctrl" in seg:
                seg["feat_layer_gt_stagger_only_e2e"] = bool(
                    seg["d7b"]["aligned_e2e"]
                    > seg["ctrl_stg"]["aligned_e2e"])
                seg["stagger_gt_nostag_e2e"] = bool(
                    seg["ctrl_stg"]["aligned_e2e"] > seg["ctrl"]["aligned_e2e"])
                seg["d7b_gt_ctrl_e2e"] = bool(
                    seg["d7b"]["aligned_e2e"] > seg["ctrl"]["aligned_e2e"])
                if srp:
                    seg["d7b_gt_static_srp_e2e"] = bool(
                        seg["d7b"]["aligned_e2e"] > srp["e2e_mean"])
                    seg["d7b_minus_srp_e2e"] = (
                        seg["d7b"]["aligned_e2e"] - srp["e2e_mean"])
                for col in ("d7b", "ctrl", "ctrl_stg"):
                    c = seg[col]
                    c["random_not_worse_than_aligned_e2e"] = bool(
                        c["random_e2e"] >= c["aligned_e2e"] * 0.99)
            v[key] = seg
        # phi=0.5 fair cell
        d50al = g("d7b50", 0.5, "stagger")
        d50rn = g("d7b50", 0.5, "random_per_device")
        if d50al is not None:
            v["phi=0.5"] = {
                "d7b50_aligned_e2e": d50al["e2e_aos_mean"],
                "d7b50_aligned_gb": d50al["gb_5g_mean"],
                "d7b50_random_e2e": (d50rn["e2e_aos_mean"]
                                     if d50rn else None),
                "d7b50_random_not_worse_e2e": bool(
                    d50rn is not None
                    and d50rn["e2e_aos_mean"]
                    >= d50al["e2e_aos_mean"] * 0.99),
            }
        verdicts[scenario] = v

    out = {
        "protocol": {
            "probe": "R174 budget-load existing-agent re-gate (eval only)",
            "sf": sf, "num_runs": num_runs, "seed": SEED,
            "generator": "budget_constant (R170)",
            "metric": "bs_decoded -> " + MAIN,
            "static_ref": "artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json "
                          "(seeds 42..44)",
            "adjudicated": bool(adjudicate),
        },
        'results': results,
        "verdicts": verdicts,
    }
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_p1b_agent_budget_regate.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"\nR174 total wall {time.time() - t_all:.0f}s -> {out_path}",
          flush=True)
    if adjudicate:
        for scenario in scenarios:
            v = verdicts[scenario]
            print(f"--- {scenario} ---", flush=True)
            for phi in (0.75, 1.0):
                seg = v[f"phi={phi:g}"]
                print(f"  phi={phi:g} d7b/ctrl_stg/ctrl aligned e2e = "
                      f"{seg['d7b']['aligned_e2e']:.0f}/"
                      f"{seg['ctrl_stg']['aligned_e2e']:.0f}/"
                      f"{seg['ctrl']['aligned_e2e']:.0f} | "
                      f"static srp={seg['static_srp']['e2e']:.0f} "
                      f"random={seg['static_random']['e2e']:.0f}", flush=True)
                print(f"      d7b>srp={seg['d7b_gt_static_srp_e2e']} "
                      f"(d7b-srp={seg['d7b_minus_srp_e2e']:+.0f}) | "
                      f"feat>stg={seg['feat_layer_gt_stagger_only_e2e']} | "
                      f"rnd-not-worse: "
                      f"d7b={seg['d7b']['random_not_worse_than_aligned_e2e']} "
                      f"ctrl={seg['ctrl']['random_not_worse_than_aligned_e2e']}"
                      f" stg={seg['ctrl_stg']['random_not_worse_than_aligned_e2e']}",
                      flush=True)
            print(f"  phi0 anchors pass={v['phi0_anchor_pass_all']} "
                  f"(ctrl {v['phi0_ctrl_gb']:.0f} / d7b {v['phi0_d7b_gb']:.0f})",
                  flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())