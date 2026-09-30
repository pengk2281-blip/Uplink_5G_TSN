"""E4 fair-ablation retrain at a target phi (roadmap D9-D12 follow-up).

Cross-phi evals in archive/legacy_5g/tools/perturb_e4_phi_matrix.py transfer the phi=0.75
trained agents to other mixing ratios.  For a fair per-phi ablation this
driver retrains the MAINLINE (D7-B: stagger feature agent, R161 recipe) at
the target phi and compares against (a) the same-phi D5 static SRp ceiling,
(b) the phi=0.75-trained transfer numbers (read from
artifacts/legacy_5g/logs/perturb_E4_phi_matrix.json when present), and (c) the production
control in the same stagger env.

Recovery basis is the SAME-phi static levers-off baseline (unlike the D6
probe whose basis is the R155 phi=0.75 loss).  Both are reported:
  - rec_vs_same_phi_base  = (gb - base_phi) / (phi0_static - base_phi)
  - rec_vs_r155_loss      = (gb - base_phi075) / (phi0_static - base_phi075)
  where base_phi075 = R157 baseline (2958/3053) and phi0_static = R157
  phi0 anchor (5409/7231).

Training recipe mirrors R161 (300 ep x 1000 sf, seed 42, reward_mode
paper_e2e_deadline, stagger=True).  Model tag via the R158 probe
model_tag -> artifacts/legacy_5g/models/cmappo_<scenario>_<dist>_d6phi<NN>_stg.pt.

Eval-only / eval+train probe; no production writes.  Evidence ->
artifacts/legacy_5g/logs/perturb_E4_fair_retrain_phi050.json (phi in name, configurable).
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

DIST_BY_SCENARIO = {"heavy_beta": "beta", "heavy_poisson": "poisson"}
PHI0_STATIC = {"heavy_beta": 5409.0, "heavy_poisson": 7231.0}
# R157/R155 static anchors at phi=0.75 (D6/D7-B reference basis)
BASE_PHI075 = {"heavy_beta": 2958.0, "heavy_poisson": 3053.0}
STATE_DIM = 21
SEED = 42


def fair_basis(phi: float, base_phi075: float, phi0: float):
    """(rec basis A: same-phi base, B: R155 phi=0.75 base)."""
    return base_phi075, phi0  # tuple anchor for R155 basis


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phi", type=float, default=0.5)
    ap.add_argument("--scenarios", nargs="+",
                    default=["heavy_beta", "heavy_poisson"])
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--train-sf", type=int, default=1000)
    ap.add_argument("--eval-sf", type=int, default=300)
    ap.add_argument("--eval-runs", type=int, default=3)
    ap.add_argument("--models-dir", default="artifacts/legacy_5g/models")
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-train", action="store_true",
                    help="evaluate existing target-phi models only")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny train: 2 episodes x 120 sf, 1 eval run")
    args = ap.parse_args()
    phi = args.phi
    if args.smoke:
        args.episodes, args.train_sf, args.eval_sf, args.eval_runs = \
            2, 120, 120, 1
    out_name = args.out or (f"artifacts/legacy_5g/logs/perturb_E4_fair_retrain_phi"
                            f"{int(round(phi * 100)):02d}.json")
    scenarios = list(args.scenarios)

    transfer_ref = {}
    e4_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_E4_phi_matrix.json"
    if e4_path.exists():
        try:
            e4 = json.loads(e4_path.read_text(encoding="utf-8"))
            for s in scenarios:
                for r in e4["rows"][s]:
                    if abs(r["phi"] - phi) < 1e-9:
                        transfer_ref[s] = {
                            "d7b_transfer_gb": r["d7b_agent"]["gb_mean"],
                            "static_srp_gb": r["static_srp"],
                            "static_base_gb": r["static_base"],
                        }
        except Exception:
            pass

    t_start = time.time()
    out = {"protocol": {
        "phi": phi, "seed": SEED, "episodes": args.episodes,
        "train_sf": args.train_sf, "eval_sf": args.eval_sf,
        "eval_runs": args.eval_runs,
        "recipe": "R161 D7-B stagger feature agent retrain",
        "recovery_basis": "same-phi static levers-off base (fair) + "
                          "R155 phi=0.75 base (reference)",
        "models_dir": args.models_dir,
    }, 'models': {}, "verdicts": {}}

    for key in scenarios:
        scenario_root, distribution = key.split("_", 1)
        phi0 = PHI0_STATIC[key]
        base075 = BASE_PHI075[key]
        # same-phi static anchors
        base_phi = pm.run_static_cell(
            key, distribution, args.eval_sf, False, False, False,
            phi=phi)["gb_total"]
        srp_phi = pm.run_static_cell(
            key, distribution, args.eval_sf, True, True, False,
            phi=phi)["gb_total"]
        tag = pm._d6.model_tag(scenario_root, distribution, phi, True)
        model_path = str(Path(args.models_dir) / f"cmappo_{tag}.pt")
        entry = {"tag": tag, "model_path": model_path,
                 "static_base_phi": float(base_phi),
                 "static_srp_phi": float(srp_phi)}
        rewards = None

        def rec_vs(gb: float, base: float) -> float:
            denom = phi0 - base
            return None if denom < 1.0 else (gb - base) / denom * 100.0

        if not args.skip_train:
            print(f"\n=== fair retrain: {key} phi={phi} stagger=True ===",
                  flush=True)
            _, save_path, rewards = pm._d6.train_d6(
                scenario_root, distribution, args.episodes, args.train_sf,
                phi, True, SEED, 0, 50, args.models_dir)
            entry["trained"] = True
            entry["save_path"] = save_path
            if rewards:
                entry["reward_first10_mean"] = float(
                    sum(rewards[:10]) / min(10, len(rewards)))
                entry["reward_last10_mean"] = float(
                    sum(rewards[-10:]) / min(10, len(rewards)))
                entry["reward_late_vs_early"] = (
                    entry["reward_last10_mean"] - entry["reward_first10_mean"])

        if Path(model_path).exists():
            agent = pm.load_agent(model_path, STATE_DIM)
            runs = pm.eval_agent(agent, key, distribution, phi, True, True,
                                 seed=SEED, num_runs=args.eval_runs,
                                 eval_sf=args.eval_sf)
            gb = float(sum(runs)) / len(runs)
            entry["d7b_gb_mean"] = gb
            entry["d7b_gb_runs"] = [float(v) for v in runs]
            entry["rec_vs_same_phi_base"] = rec_vs(gb, float(base_phi))
            entry["rec_vs_r155_base075"] = rec_vs(gb, base075)
            # production control in same stagger env
            ctrl_path = ROOT / "artifacts/legacy_5g/models" / f"cmappo_{key}.pt"
            if ctrl_path.exists():
                ctrl = pm.load_agent(str(ctrl_path), 20)
                cruns = pm.eval_agent(ctrl, key, distribution, phi, True,
                                      False, seed=SEED,
                                      num_runs=args.eval_runs,
                                      eval_sf=args.eval_sf)
                cgb = float(sum(cruns)) / len(cruns)
                entry["ctrl_gb_mean"] = cgb
                entry["ctrl_gb_runs"] = [float(v) for v in cruns]
                entry["ctrl_rec_vs_same_phi_base"] = rec_vs(cgb,
                                                            float(base_phi))
        out['models'][key] = entry

        # ---- verdict vs SRp / transfer ----
        v = {}
        tr = transfer_ref.get(key)
        if tr:
            v["transfer_d7b_gb"] = tr["d7b_transfer_gb"]
        if entry.get("d7b_gb_mean") is not None:
            v["fair_ge_srp_phi"] = bool(
                entry["d7b_gb_mean"] >= srp_phi - 1e-9)
            if tr and tr.get("d7b_transfer_gb") is not None:
                v["fair_vs_transfer_gb_delta"] = (
                    entry["d7b_gb_mean"] - tr["d7b_transfer_gb"])
        out["verdicts"][key] = v

        print(f"scenario={key} phi={phi}: base={base_phi:,.0f} "
              f"srp={srp_phi:,.0f} d7b_fair={entry.get('d7b_gb_mean')} "
              f"rec_same_phi={entry.get('rec_vs_same_phi_base')} "
              f"transfer={tr.get('d7b_transfer_gb') if tr else None}")

    out["wall_s"] = round(time.time() - t_start, 1)
    out_path = ROOT / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"\nwall_s={out['wall_s']}  saved -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())