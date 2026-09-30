"""E4 ablation driver — phi sweep x scenario matrix (roadmap D9-D12).

Uses the D8 module extensions/legacy_5g/periodic_mechanism.py as the single entry
point for the periodic MCG mechanism (static cells) and for agent-track
evals (R158/D6 eval protocol).  Scenarios: heavy_beta / heavy_poisson (the
R155 mixed-traffic degradation pair).  Columns per (scenario, phi):

  static_base      static track, all levers off          (R155 baseline)
  static_srp       static track, stagger+realloc         (D5 mechanism ceiling)
  d6_agent         D6 feature agent, env stagger=False   (no mechanism)
  d7b_agent        D7-B feature agent, env stagger=True  (mainline)
  ctrl_agent       R136 production agent, env stagger=False
  ctrl_stg_agent   R136 production agent, env stagger=True (mechanism alone)

Static cells: 300 sf x 1 run, deterministic (seed 42).  Agent cells:
300 sf x eval_runs with seeds 42+r (R158 protocol).

Pre-registered criteria:
  C1 identity @phi=0.75: static_base == R157 baseline (2958/3053) and
     static_srp == R157 SRp (4937/5139), tol 1e-6.
  C2 mainline: d7b_agent gb @phi=0.75 >= static_srp gb (D5 ceiling).
  C3 worst-case robustness: d6_agent recovery @phi=0.75 >= thresholds
     (beta 40.4% / poisson 25.0%); sweep curve stays >= static_base at
     every phi (mechanism-free recovery at every mixing ratio).
  C4 sweep: d7b_agent gb_mean >= static_srp gb at every phi where SRp is
     defined; report mechanism-vs-policy decomposition per phi.

Eval-only probe: no training, no production pkl/figure/model writes.
Evidence -> artifacts/legacy_5g/logs/perturb_E4_phi_matrix.json.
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
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import extensions.legacy_5g.periodic_mechanism as pm

DIST_BY_SCENARIO = {
    "heavy_beta": "beta",
    "heavy_poisson": "poisson",
}
# R155 static phi=0 (pure event) anchors per scenario
PHI0_STATIC = {"heavy_beta": 5409.0, "heavy_poisson": 7231.0}

# (column, model key, env stagger, use features)
AGENT_COLUMNS = [
    ("d6_agent", "d6", False, True),
    ("d7b_agent", "d7b", True, True),
    ("ctrl_agent", "ctrl", False, False),
    ("ctrl_stg_agent", "ctrl", True, False),
]
# model key -> (file tag suffix, obs dim); ctrl = production R136 model
MODEL_KEY = {
    "d6": ("d6phi75", 21),
    "d7b": ("d6phi75_stg", 21),
    "ctrl": (None, 20),
}

D7B_COL = "d7b_agent"
D6_COL = "d6_agent"


def model_path(scenario: str, key: str) -> Path:
    tag, _ = MODEL_KEY[key]
    if tag is None:
        return ROOT / "artifacts/legacy_5g/models" / f"cmappo_{scenario}.pt"
    return ROOT / "artifacts/legacy_5g/models" / f"cmappo_{scenario}_{tag}.pt"


def load_agents(scenario: str) -> dict:
    agents = {}
    for key in ("d6", "d7b", "ctrl"):
        _, state_dim = MODEL_KEY[key]
        path = model_path(scenario, key)
        if not path.exists():
            continue
        agents[key] = pm.load_agent(str(path), state_dim)
    return agents


def run_static(scenario: str, distribution: str, sf: int, phi: float,
               stagger: bool, realloc: bool) -> float:
    r = pm.run_static_cell(scenario, distribution, sf, stagger, realloc,
                           False, phi=phi)
    return float(r["gb_total"])


def recovery(gb: float, base: float, phi0: float):
    denom = phi0 - base
    if denom < 1.0:
        return None
    return (gb - base) / denom * 100.0


def cell_gb(row, col):
    v = row[col]
    if isinstance(v, dict):
        return v.get("gb_mean")
    return v


def fmt_cell(row, col) -> str:
    v = row[col]
    if not isinstance(v, dict):
        return f"{v:,.0f}"
    if v.get("error"):
        return "ERR"
    rec = v.get("recovery_pct")
    rec_s = "" if rec is None else f"({rec:+.1f}%)"
    return f"{v['gb_mean']:,.0f}{rec_s}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenarios", nargs="+",
                    default=["heavy_beta", "heavy_poisson"])
    ap.add_argument("--phis", default="0.0,0.25,0.5,0.75,1.0",
                    help="comma-separated phi grid")
    ap.add_argument("--sf", type=int, default=300)
    ap.add_argument("--eval-runs", type=int, default=3)
    ap.add_argument("--out", default="artifacts/legacy_5g/logs/perturb_E4_phi_matrix.json")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run: heavy_beta x phi in {0.25,0.75}, 1 run")
    args = ap.parse_args()

    scenarios = list(args.scenarios)
    phis = [float(x) for x in args.phis.split(",") if x.strip() != ""]
    if args.smoke:
        scenarios = ["heavy_beta"]
        phis = [0.25, 0.75]
        args.eval_runs = 1
    eval_runs = args.eval_runs
    sf = args.sf
    seed = 42

    t_start = time.time()
    protocol = {
        "phis": phis,
        "scenarios": scenarios,
        "sf": sf,
        "eval_runs": eval_runs,
        "seed": seed,
        "columns": {
            "static_base": "levers off (R155 baseline)",
            "static_srp": "stagger+realloc (D5/R157 mechanism ceiling)",
            "d6_agent": "D6 feature agent, env stagger=False",
            "d7b_agent": "D7-B feature agent, env stagger=True (mainline)",
            "ctrl_agent": "R136 production agent, env stagger=False",
            "ctrl_stg_agent": "R136 production agent, env stagger=True",
        },
        "identity_anchors": {
            "heavy_beta": {"base": 2958.0, "srp": 4937.0},
            "heavy_poisson": {"base": 3053.0, "srp": 5139.0},
        },
        "phi0_static": dict(PHI0_STATIC),
    }

    out = {"protocol": protocol, "rows": {}, "identity": {}, "verdicts": {}}
    all_ok = True

    for scenario in scenarios:
        distribution = DIST_BY_SCENARIO[scenario]
        phi0 = PHI0_STATIC[scenario]
        agents = load_agents(scenario)
        rows = []
        for phi in phis:
            row = {"phi": phi}
            base_gb = run_static(scenario, distribution, sf, phi,
                                 False, False)
            srp_gb = run_static(scenario, distribution, sf, phi,
                                True, True)
            row["static_base"] = base_gb
            row["static_srp"] = srp_gb
            for col, key, env_stagger, use_feat in AGENT_COLUMNS:
                cell = {"gb_mean": None, "gb_runs": [], "error": None}
                if key not in agents:
                    cell["error"] = "model_missing"
                else:
                    try:
                        runs = pm.eval_agent(
                            agents[key], scenario, distribution, phi,
                            env_stagger, use_feat, seed=seed,
                            num_runs=eval_runs, eval_sf=sf)
                        cell["gb_runs"] = [float(v) for v in runs]
                        cell["gb_mean"] = (
                            float(sum(runs)) / len(runs) if runs else None)
                    except Exception as exc:  # boundary phi robustness
                        cell["error"] = f"{type(exc).__name__}: {exc}"
                row[col] = cell
            # per-phi recovery vs static levers-off base
            for col, _, _, _ in AGENT_COLUMNS:
                gb = row[col].get("gb_mean")
                if gb is not None and not row[col].get("error"):
                    row[col]["recovery_pct"] = recovery(gb, base_gb, phi0)
            rows.append(row)
        out["rows"][scenario] = rows

        # ---- identity gate at phi=0.75 (C1) ----
        idc = {"heavy_beta": (2958.0, 4937.0),
               "heavy_poisson": (3053.0, 5139.0)}[scenario]
        id_rows = [r for r in rows if abs(r["phi"] - 0.75) < 1e-9]
        id_ok = None
        if id_rows:
            r0 = id_rows[0]
            id_ok = (abs(r0["static_base"] - idc[0]) < 1e-6
                     and abs(r0["static_srp"] - idc[1]) < 1e-6)
        out["identity"][scenario] = {
            "checked": len(id_rows) > 0,
            "ok": bool(id_ok),
            "detail": None if not id_rows else {
                "static_base": id_rows[0]["static_base"],
                "static_srp": id_rows[0]["static_srp"],
                "expected": list(idc),
            },
        }
        all_ok = all_ok and bool(id_ok)

        # ---- verdicts per scenario ----
        v = {}
        r75 = next((r for r in rows if abs(r["phi"] - 0.75) < 1e-9), None)
        if r75 is not None:
            v["c2_d7b_gb_phi075"] = cell_gb(r75, D7B_COL)
            v["c2_srp_gb_phi075"] = r75["static_srp"]
            v["c2_mainline_ge_srp_phi075"] = bool(
                v["c2_d7b_gb_phi075"] is not None
                and v["c2_d7b_gb_phi075"] >= r75["static_srp"] - 1e-9)
            v["c3_d6_recovery_phi075"] = r75[D6_COL].get("recovery_pct")
            v["c3_threshold"] = {"heavy_beta": 40.4,
                                 "heavy_poisson": 25.0}[scenario]
            v["c3_story_confirmed"] = bool(
                v["c3_d6_recovery_phi075"] is not None
                and v["c3_d6_recovery_phi075"] >= v["c3_threshold"])
        exceed = []
        for r in rows:
            d7b = cell_gb(r, D7B_COL)
            if d7b is not None and d7b >= r["static_srp"] - 1e-9:
                exceed.append(r["phi"])
        v["c4_d7b_ge_srp_phis"] = exceed
        v["c4_d7b_ge_srp_all"] = len(exceed) == len(rows)
        # C3 sweep arm: d6 agent stays >= static base at every phi
        v["c3_sweep_d6_ge_base_all"] = all(
            cell_gb(r, D6_COL) is not None
            and cell_gb(r, D6_COL) >= r["static_base"] - 1e-9
            for r in rows)
        out["verdicts"][scenario] = v

        # ---- console table ----
        print(f"\n=== scenario {scenario} (phi0 static = {phi0:,.0f}) ===")
        print("phi   static_base   static_srp    d6_agent          "
              "d7b_agent         ctrl_agent        ctrl_stg")
        for r in rows:
            print(f"{r['phi']:>4.2f} {fmt_cell(r, 'static_base'):>13s} "
                  f"{fmt_cell(r, 'static_srp'):>13s} "
                  f"{fmt_cell(r, D6_COL):>18s} "
                  f"{fmt_cell(r, D7B_COL):>18s} "
                  f"{fmt_cell(r, 'ctrl_agent'):>18s} "
                  f"{fmt_cell(r, 'ctrl_stg_agent'):>13s}")

    out["wall_s"] = round(time.time() - t_start, 1)
    out["identity_all_pass"] = all_ok
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"\nidentity_all_pass={all_ok}  wall_s={out['wall_s']}  "
          f"saved -> {out_path}")
    return 0 if all_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())