"""Scan path-loss exponent assumptions against paper Fig. 6/7 targets.

The paper gives FSPL in Eq. (7) and uses an attenuation factor eta in Eq. (8),
but the numerical eta value is not listed with the simulation parameters. This
script makes that uncertainty explicit instead of baking one fitted value into
the default simulator.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from reproduction.assumptions import PAPER_TARGETS
from reproduction.grids import parse_float_grid
from reproduction.scoring import improvement_metrics as _improvement_metrics
from reproduction.scoring import normalized_abs_error
from reproduction.core.simulation_v4 import FullSimulationV4


def run_case(
    eta: float,
    distribution: str,
    scenario: str,
    path_loss_model: str,
    num_subframes: int,
    eval_runs: int,
    quiet: bool,
) -> Dict[str, float]:
    num_devices = 10000 if scenario == "light" else 50000
    sim = FullSimulationV4(
        num_devices=num_devices,
        num_subframes=num_subframes,
        distribution=distribution,
        scenario=scenario,
        t_sub=1000,
        path_loss_model=path_loss_model,
        path_loss_exponent=eta,
    )

    if quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            results = sim.run_5g_side_comparison(num_runs=eval_runs)
    else:
        results = sim.run_5g_side_comparison(num_runs=eval_runs)
    return _improvement_metrics(results)


def scan_etas(
    etas: List[float],
    path_loss_model: str,
    num_subframes: int,
    eval_runs: int,
    quiet: bool = True,
) -> Dict:
    rows = []
    for eta in etas:
        cases = {}
        normalized_l1 = 0.0
        absolute_l1 = 0.0
        for (distribution, scenario), spec in PAPER_TARGETS.items():
            metrics = run_case(
                eta,
                distribution,
                scenario,
                path_loss_model,
                num_subframes,
                eval_runs,
                quiet,
            )
            metric_name = str(spec["metric"])
            target = float(spec["target"])
            value = float(metrics[metric_name])
            abs_error = abs(value - target)
            norm_error = normalized_abs_error(value, target)
            absolute_l1 += abs_error
            normalized_l1 += norm_error
            cases[f"{distribution}_{scenario}"] = {
                "metric": metric_name,
                "value": value,
                "target": target,
                "abs_error": abs_error,
                "normalized_abs_error": norm_error,
            }

        rows.append(
            {
                "eta": eta,
                "path_loss_model": path_loss_model,
                "absolute_l1": absolute_l1,
                "normalized_l1": normalized_l1,
                "cases": cases,
            }
        )

    rows.sort(key=lambda row: (row["normalized_l1"], row["absolute_l1"]))
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "path_loss_model": path_loss_model,
        "num_subframes": num_subframes,
        "eval_runs": eval_runs,
        "targets": {f"{d}_{s}": spec for (d, s), spec in PAPER_TARGETS.items()},
        "rows": rows,
        "best": rows[0] if rows else None,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan path-loss eta sensitivity.")
    parser.add_argument("--etas", default="1.0-5.0:0.5")
    parser.add_argument(
        "--path-loss-model",
        default="paper_eta",
        choices=("paper_eta", "paper_fspl", "legacy_uma"),
    )
    parser.add_argument("--num-subframes", type=int, default=200)
    parser.add_argument("--eval-runs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("artifacts/legacy_5g/results/path_loss_eta_scan.json"))
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = scan_etas(
        parse_float_grid(args.etas),
        args.path_loss_model,
        args.num_subframes,
        args.eval_runs,
        quiet=not args.verbose,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    best = result["best"]
    if best:
        print(
            f"Best eta={best['eta']} model={best['path_loss_model']} "
            f"normalized_l1={best['normalized_l1']:.4f} "
            f"absolute_l1={best['absolute_l1']:.2f}"
        )
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
