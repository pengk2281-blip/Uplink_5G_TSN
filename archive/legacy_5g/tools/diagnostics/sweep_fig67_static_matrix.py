"""Multi-seed Fig. 6/7 static matrix for CG1 GB capacity diagnostics."""

from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[4]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import argparse
import contextlib
import io
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reproduction.core import simulation_v4 as simulation_module
from reproduction.assumptions import PAPER_SCG_TARGETS, PAPER_TARGETS
from reproduction.diagnostics import (
    aggregate_seed_runs,
    parse_int_values,
    parse_peak_configs,
    parse_seed_values,
)
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices
from reproduction.results import write_json
from reproduction.scoring import improvement_metrics, score_cases


PeakConfig = Tuple[str, int]
_RAW_RESULTS_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}


def _apply_cg1_reserved(frameworks: Dict[str, Any], cg1_reserved_slots: int) -> None:
    frameworks["gb_enhanced"].cg_configs[0]["reserved_ctu_slots"] = int(cg1_reserved_slots)


@contextlib.contextmanager
def patched_cg1_reserved(cg1_reserved_slots: int):
    """Patch per-run framework creation so only GB-enhanced MCG sees CG1 GB slots."""
    original_create = simulation_module.create_mcg_frameworks

    def create_with_cg1_reserved(*args, **kwargs):
        frameworks = original_create(*args, **kwargs)
        _apply_cg1_reserved(frameworks, cg1_reserved_slots)
        return frameworks

    simulation_module.create_mcg_frameworks = create_with_cg1_reserved
    try:
        yield
    finally:
        simulation_module.create_mcg_frameworks = original_create


def run_matrix_case(
    distribution: str,
    scenario: str,
    *,
    num_subframes: int,
    eval_runs: int,
    seed: int,
    profile: str,
    gb_polling_ctus: int,
    cg1_reserved_slots: int,
    peak_window_mode: str,
    peak_window_half_width: int,
    paired_framework_randomness: bool,
    quiet: bool,
) -> Dict[str, float]:
    """Run one target case with explicit matrix overrides."""
    cache_key = (
        distribution,
        scenario,
        num_subframes,
        eval_runs,
        seed,
        profile,
        int(gb_polling_ctus),
        int(cg1_reserved_slots),
        bool(paired_framework_randomness),
    )
    results = _RAW_RESULTS_CACHE.get(cache_key)
    if results is None:
        np.random.seed(seed)
        sim = make_sim_from_profile(
            scenario_devices(scenario),
            num_subframes,
            distribution,
            scenario,
            paper_t_sub(distribution, scenario),
            profile,
        )
        sim.params.gb_polling_ctus_per_reserved_slot = int(gb_polling_ctus)

        with patched_cg1_reserved(cg1_reserved_slots):
            if quiet:
                with contextlib.redirect_stdout(io.StringIO()):
                    results = sim.run_5g_side_comparison(
                        num_runs=eval_runs,
                        paired_framework_randomness=paired_framework_randomness,
                    )
            else:
                results = sim.run_5g_side_comparison(
                    num_runs=eval_runs,
                    paired_framework_randomness=paired_framework_randomness,
                )
        _RAW_RESULTS_CACHE[cache_key] = results

    return improvement_metrics(results, peak_window_mode, peak_window_half_width)


def compare_matrix_targets(
    *,
    num_subframes: int,
    eval_runs: int,
    seed: int,
    profile: str,
    gb_polling_ctus: int,
    cg1_reserved_slots: int,
    peak_window_mode: str,
    peak_window_half_width: int,
    paired_framework_randomness: bool = False,
    quiet: bool = True,
) -> Dict[str, Any]:
    """Run the four Fig. 6/7 targets for one matrix configuration and seed."""
    cases: Dict[str, Dict[str, Any]] = {}
    for case_index, ((distribution, scenario), spec) in enumerate(PAPER_TARGETS.items()):
        metrics = run_matrix_case(
            distribution,
            scenario,
            num_subframes=num_subframes,
            eval_runs=eval_runs,
            seed=seed + case_index,
            profile=profile,
            gb_polling_ctus=gb_polling_ctus,
            cg1_reserved_slots=cg1_reserved_slots,
            peak_window_mode=peak_window_mode,
            peak_window_half_width=peak_window_half_width,
            paired_framework_randomness=paired_framework_randomness,
            quiet=quiet,
        )
        metric_name = str(spec["metric"])
        target = float(spec["target"])
        value = float(metrics[metric_name])
        case_key = f"{distribution}_{scenario}"
        cases[case_key] = {
            "metric": metric_name,
            "value": value,
            "target": target,
            "abs_error": abs(value - target),
            "normalized_abs_error": abs(value - target) / abs(target) if target else abs(value),
            "peak_window": (
                [int(metrics["peak_window_lo"]), int(metrics["peak_window_hi"])]
                if metric_name == "peak"
                else None
            ),
        }
        scg_spec = PAPER_SCG_TARGETS.get((distribution, scenario))
        if scg_spec:
            scg_metric_name = str(scg_spec["metric"])
            scg_target = float(scg_spec["target"])
            scg_value = float(metrics[scg_metric_name])
            cases[case_key].update(
                {
                    "secondary_scg_metric": scg_metric_name,
                    "secondary_scg_value": scg_value,
                    "secondary_scg_target": scg_target,
                    "secondary_scg_abs_error": abs(scg_value - scg_target),
                    "secondary_scg_normalized_abs_error": (
                        abs(scg_value - scg_target) / abs(scg_target)
                        if scg_target
                        else abs(scg_value)
                    ),
                    "secondary_scg_target_approximate": bool(
                        scg_spec.get("approximate", False)
                    ),
                }
            )
    return {
        "seed": seed,
        "cases": cases,
        "score": score_cases(cases),
    }


def run_matrix(
    *,
    cg1_reserved_values: List[int],
    gb_polling_values: List[int],
    peak_configs: List[PeakConfig],
    seeds: List[int],
    num_subframes: int,
    eval_runs: int,
    profile: str,
    paired_framework_randomness: bool = False,
    quiet: bool = True,
) -> Dict[str, Any]:
    """Run the full static diagnostic matrix."""
    rows: List[Dict[str, Any]] = []
    per_seed_rows: List[Dict[str, Any]] = []

    for cg1_reserved in cg1_reserved_values:
        for gb_polling in gb_polling_values:
            for peak_mode, peak_half_width in peak_configs:
                seed_runs = []
                for seed in seeds:
                    run = compare_matrix_targets(
                        num_subframes=num_subframes,
                        eval_runs=eval_runs,
                        seed=seed,
                        profile=profile,
                        gb_polling_ctus=gb_polling,
                        cg1_reserved_slots=cg1_reserved,
                        peak_window_mode=peak_mode,
                        peak_window_half_width=peak_half_width,
                        paired_framework_randomness=paired_framework_randomness,
                        quiet=quiet,
                    )
                    seed_runs.append(run)
                    per_seed_rows.append(
                        {
                            "cg1_reserved_slots": cg1_reserved,
                            "gb_polling_ctus_per_reserved_slot": gb_polling,
                            "peak_window_mode": peak_mode,
                            "peak_window_half_width": peak_half_width,
                            **run,
                        }
                    )
                aggregate = aggregate_seed_runs(seed_runs)
                rows.append(
                    {
                        "cg1_reserved_slots": cg1_reserved,
                        "gb_polling_ctus_per_reserved_slot": gb_polling,
                        "peak_window_mode": peak_mode,
                        "peak_window_half_width": peak_half_width,
                        **aggregate,
                    }
                )

    ranking = sorted(
        [
            {
                "rank": index + 1,
                "cg1_reserved_slots": row["cg1_reserved_slots"],
                "gb_polling_ctus_per_reserved_slot": row[
                    "gb_polling_ctus_per_reserved_slot"
                ],
                "peak_window_mode": row["peak_window_mode"],
                "peak_window_half_width": row["peak_window_half_width"],
                "mean_normalized_l1": row["score"]["mean_normalized_l1"],
                "stdev_normalized_l1": row["score"]["stdev_normalized_l1"],
            }
            for index, row in enumerate(
                sorted(rows, key=lambda item: item["score"]["mean_normalized_l1"])
            )
        ],
        key=lambda item: item["rank"],
    )

    return {
        "metadata": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "script": "sweep_fig67_static_matrix.py",
            "purpose": "multi_seed_cg1_gb_peak_window_static_diagnostic",
            "interpretation": (
                "Non-paper-public static sensitivity matrix. Better alignment "
                "indicates plausible under-specified assumptions, not a claimed "
                "paper parameter set."
            ),
        },
        "config": {
            "profile": profile,
            "cg1_reserved_values": cg1_reserved_values,
            "gb_polling_values": gb_polling_values,
            "peak_configs": [
                {"mode": mode, "half_width": half_width}
                for mode, half_width in peak_configs
            ],
            "seeds": seeds,
            "num_subframes": num_subframes,
            "eval_runs": eval_runs,
            "paired_framework_randomness": paired_framework_randomness,
            "seed_policy": "Each seed is offset per Fig. 6/7 case in compare_matrix_targets.",
        },
        "ranking": ranking,
        "rows": rows,
        "per_seed_rows": per_seed_rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a multi-seed CG1/GB/peak-window matrix for Fig. 6/7."
    )
    parser.add_argument("--cg1-reserved", default="0,1,2")
    parser.add_argument("--gb-polling", default="1,2,3")
    parser.add_argument(
        "--peak-configs",
        default="default:5,actual_peak:0,actual_peak:5",
        help="Comma-separated peak mode and half-width pairs.",
    )
    parser.add_argument("--seeds", default="42-44")
    parser.add_argument("--num-subframes", type=int, default=120)
    parser.add_argument("--eval-runs", type=int, default=2)
    parser.add_argument("--profile", default="paper_public")
    parser.add_argument(
        "--paired-framework-randomness",
        action="store_true",
        help="Use paired access/channel randomness across frameworks.",
    )
    parser.add_argument(
        "--output",
        default="artifacts/legacy_5g/results/fig67_static_matrix_cg1_gb_peak.json",
    )
    parser.add_argument(
        "--quiet",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Suppress simulator progress output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_matrix(
        cg1_reserved_values=parse_int_values(args.cg1_reserved),
        gb_polling_values=parse_int_values(args.gb_polling),
        peak_configs=parse_peak_configs(args.peak_configs),
        seeds=parse_seed_values(args.seeds),
        num_subframes=args.num_subframes,
        eval_runs=args.eval_runs,
        profile=args.profile,
        paired_framework_randomness=args.paired_framework_randomness,
        quiet=args.quiet,
    )
    write_json(Path(args.output), report)
    print(f"Wrote static matrix report to {args.output}")
    print("Top configurations:")
    for row in report["ranking"][:5]:
        print(
            f"  #{row['rank']}: cg1={row['cg1_reserved_slots']} "
            f"gb={row['gb_polling_ctus_per_reserved_slot']} "
            f"peak={row['peak_window_mode']}:{row['peak_window_half_width']} "
            f"mean_norm_l1={row['mean_normalized_l1']:.4f} "
            f"std={row['stdev_normalized_l1']:.4f}"
        )


if __name__ == "__main__":
    main()
