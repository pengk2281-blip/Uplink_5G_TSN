"""Joint eta x flow_mix parameter scan for simulation fidelity.

Scans path-loss exponent (eta) and flow-type probabilities (ES/CL/LA) in a 2D
grid, evaluating each combination against the four published Fig. 6/7 targets.
Produces global and constrained rankings plus per-scenario sensitivity analysis.

R68e 口径注 (2026-08-17): 论文判分映射为 Fig.6 Beta=peak / Fig.7
Poisson=overall (PAPER_TARGETS 的 metric 字段); 本工具的默认
--peak-window-mode paper_peak 是 R68e 前的历史口径, 仅供历史扫描复现,
新扫描请显式传 beta=peak / poisson=overall 口径 (见 scoring.py)。

Usage examples::

    # Quick single-point validation
    python archive/legacy_5g/tools/diagnostics/scan_eta_flowmix.py --eta-range "4.0" --flow-mixes "0.30/0.60/0.10"

    # Full coarse sweep (9 eta x 11 flow_mix = 99 combos x 4 cases)
    python archive/legacy_5g/tools/diagnostics/scan_eta_flowmix.py --eta-range "2.0-6.0:0.5"

    # Fine sweep around a known good region
    python archive/legacy_5g/tools/diagnostics/scan_eta_flowmix.py --eta-range "3.0-4.5:0.1" \\
        --flow-mixes "0.10/0.80/0.10;0.15/0.75/0.10;0.20/0.70/0.10"
"""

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
import csv
import io
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reproduction.assumptions import PAPER_TARGETS
from reproduction.grids import FlowMix, parse_float_grid, parse_flow_mix_grid
from reproduction.results import build_result_metadata
from reproduction.scoring import (
    PEAK_WINDOW_MODES,
    improvement_metrics,
    normalized_abs_error,
    score_cases,
)
from reproduction.core.simulation_v4 import FullSimulationV4


# ---------------------------------------------------------------------------
#  Built-in default flow mix grid (11 simplex points, CL dominant)
# ---------------------------------------------------------------------------

DEFAULT_FLOW_MIXES: List[FlowMix] = [
    (0.10, 0.80, 0.10),  # CL extremely dominant
    (0.15, 0.70, 0.15),  # CL strongly dominant
    (0.20, 0.60, 0.20),  # symmetric around CL
    (0.20, 0.70, 0.10),  # CL dominant, low LA
    (0.30, 0.60, 0.10),  # current code default
    (0.10, 0.70, 0.20),  # CL dominant, high LA
    (0.30, 0.50, 0.20),  # elevated ES
    (0.05, 0.85, 0.10),  # CL extremely dominant, low ES
    (0.40, 0.50, 0.10),  # high ES, low LA
    (0.15, 0.60, 0.25),  # elevated LA
    (0.25, 0.55, 0.20),  # near-uniform, CL bias
]

# Case labels for display / CSV columns
_CASE_KEYS = [
    ("poisson", "heavy"),
    ("beta", "heavy"),
    ("poisson", "light"),
    ("beta", "light"),
]
_CASE_LABELS = {
    ("poisson", "heavy"): "PoH",
    ("beta", "heavy"): "BeH",
    ("poisson", "light"): "PoL",
    ("beta", "light"): "BeL",
}


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------


def case_seed(base_seed: int, case_index: int) -> int:
    """Stable per-case seed so parameter rows compare the same traffic draw."""
    return int(base_seed) + int(case_index)


def _run_case(
    eta: float,
    flow_mix: FlowMix,
    distribution: str,
    scenario: str,
    num_subframes: int,
    eval_runs: int,
    quiet: bool,
    seed: int,
    peak_window_mode: str,
    peak_window_half_width: int,
    ctu_allocation_mode: str = "mcg_only",
    gb_polling_ctus: float = 1.0,
) -> Dict[str, float]:
    """Run one (eta, flow_mix, case) and return improvement metrics."""
    np.random.seed(seed)
    num_devices = 10000 if scenario == "light" else 50000
    sim = FullSimulationV4(
        num_devices=num_devices,
        num_subframes=num_subframes,
        distribution=distribution,
        scenario=scenario,
        t_sub=1000,
        path_loss_model="paper_eta",
        path_loss_exponent=eta,
    )
    sim.params.flow_type_probabilities = flow_mix
    sim.params.ctu_allocation_mode = ctu_allocation_mode
    sim.params.gb_polling_ctus_per_reserved_slot = gb_polling_ctus

    if quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            results = sim.run_5g_side_comparison(num_runs=eval_runs)
    else:
        results = sim.run_5g_side_comparison(num_runs=eval_runs)
    return improvement_metrics(results, peak_window_mode, peak_window_half_width)


# ---------------------------------------------------------------------------
#  Core scan
# ---------------------------------------------------------------------------


_CSV_FIELDNAMES = [
    "eta", "es", "cl", "la",
    "score", "absolute_l1", "normalized_l1",
    "PoH_value", "PoH_err",
    "BeH_value", "BeH_err",
    "PoL_value", "PoL_err",
    "BeL_value", "BeL_err",
]


def scan_eta_flowmix(
    eta_values: List[float],
    flow_mixes: List[FlowMix],
    num_subframes: int = 10,
    eval_runs: int = 1,
    base_seed: int = 42,
    quiet: bool = True,
    peak_window_mode: str = "paper_peak",
    peak_window_half_width: int = 2,
    incremental_csv_path: Path | None = None,
    ctu_allocation_mode: str = "mcg_only",
    gb_polling_ctus: float = 1.0,
) -> List[Dict]:
    """Run all (eta, flow_mix) combinations against the four paper targets.

    Returns a list of result dicts, one per combination, sorted by score.
    If *incremental_csv_path* is given, each row is appended immediately so
    partial results survive crashes in long scans.
    """
    rows: List[Dict] = []
    total_combos = len(eta_values) * len(flow_mixes)
    combo_index = 0

    # Open incremental CSV writer if requested
    inc_file = None
    inc_writer = None
    if incremental_csv_path is not None:
        incremental_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not incremental_csv_path.exists()
        inc_file = open(incremental_csv_path, "a", newline="", encoding="utf-8")
        inc_writer = csv.DictWriter(inc_file, fieldnames=_CSV_FIELDNAMES,
                                    extrasaction="ignore")
        if write_header:
            inc_writer.writeheader()

    for eta in eta_values:
        for flow_mix in flow_mixes:
            combo_index += 1
            cases: Dict[str, Dict] = {}

            for case_index, ((dist, scen), spec) in enumerate(PAPER_TARGETS.items()):
                metrics = _run_case(
                    eta, flow_mix, dist, scen,
                    num_subframes, eval_runs, quiet,
                    case_seed(base_seed, case_index),
                    peak_window_mode, peak_window_half_width,
                    ctu_allocation_mode, gb_polling_ctus,
                )
                metric_name = str(spec["metric"])
                target = float(spec["target"])
                value = float(metrics[metric_name])
                cases[f"{dist}_{scen}"] = {
                    "metric": metric_name,
                    "value": value,
                    "target": target,
                    "abs_error": abs(value - target),
                    "normalized_abs_error": normalized_abs_error(value, target),
                    "peak_window": (
                        [int(metrics["peak_window_lo"]), int(metrics["peak_window_hi"])]
                        if metric_name == "peak"
                        else None
                    ),
                }

            scores = score_cases(cases)

            # Extract per-case values for easy access
            row: Dict = {
                "eta": eta,
                "flow_mix": flow_mix,
                "es": flow_mix[0],
                "cl": flow_mix[1],
                "la": flow_mix[2],
                "score": scores["normalized_l1"],
                "absolute_l1": scores["absolute_l1"],
                "normalized_l1": scores["normalized_l1"],
                "cases": cases,
            }
            # Add per-case values as top-level keys for CSV / display
            for (dist, scen), _spec in PAPER_TARGETS.items():
                key = f"{dist}_{scen}"
                label = _CASE_LABELS[(dist, scen)]
                row[f"{label}_value"] = cases[key]["value"]
                row[f"{label}_err"] = cases[key]["normalized_abs_error"]

            rows.append(row)

            # Write incrementally so partial results survive crashes
            if inc_writer is not None:
                inc_writer.writerow(row)
                inc_file.flush()

            if not quiet:
                print(
                    f"  [{combo_index}/{total_combos}] eta={eta:.2f} "
                    f"mix=({flow_mix[0]:.2f},{flow_mix[1]:.2f},{flow_mix[2]:.2f}) "
                    f"score={scores['normalized_l1']:.4f}"
                )

    # Close incremental CSV
    if inc_file is not None:
        inc_file.close()

    rows.sort(key=lambda r: (r["normalized_l1"], r["absolute_l1"]))
    return rows


# ---------------------------------------------------------------------------
#  Sensitivity analysis
# ---------------------------------------------------------------------------


def compute_sensitivity(
    rows: List[Dict],
    eta_values: List[float],
    flow_mixes: List[FlowMix],
) -> Dict[str, Dict[str, float]]:
    """Compute per-scenario sensitivity to eta and flow_mix.

    For each scenario, measures how much the metric value varies across one
    dimension while holding the other fixed, then averages over the fixed
    dimension's settings.
    """
    sensitivity: Dict[str, Dict[str, float]] = {}

    for (dist, scen), _spec in PAPER_TARGETS.items():
        key = f"{dist}_{scen}"
        label = _CASE_LABELS[(dist, scen)]
        val_key = f"{label}_value"

        # eta sensitivity: for each flow_mix, range of values across eta
        eta_ranges = []
        for fm in flow_mixes:
            vals = [r[val_key] for r in rows if r["flow_mix"] == fm]
            if len(vals) >= 2:
                eta_ranges.append(max(vals) - min(vals))
        avg_eta_range = float(np.mean(eta_ranges)) if eta_ranges else 0.0

        # flow_mix sensitivity: for each eta, range of values across flow_mix
        mix_ranges = []
        for eta in eta_values:
            vals = [r[val_key] for r in rows if r["eta"] == eta]
            if len(vals) >= 2:
                mix_ranges.append(max(vals) - min(vals))
        avg_mix_range = float(np.mean(mix_ranges)) if mix_ranges else 0.0

        sensitivity[key] = {
            "label": label,
            "eta_range": round(avg_eta_range, 4),
            "flow_mix_range": round(avg_mix_range, 4),
            "dominant": "eta" if avg_eta_range > avg_mix_range else "flow_mix",
        }

    return sensitivity


# ---------------------------------------------------------------------------
#  Output formatting
# ---------------------------------------------------------------------------


def _header(n: int) -> str:
    return (
        f"{'Rank':>{n}}  {'eta':>5}  {'ES':>5}  {'CL':>5}  {'LA':>5}  "
        f"{'Score':>8}  {'PoH%':>7}  {'BeH%':>7}  {'PoL%':>7}  {'BeL%':>7}"
    )


def _row_str(row: Dict, rank: int) -> str:
    return (
        f"{rank:>4}  {row['eta']:>5.1f}  {row['es']:>5.2f}  {row['cl']:>5.2f}  "
        f"{row['la']:>5.2f}  {row['score']:>8.4f}  "
        f"{row['PoH_value']:>7.2f}  {row['BeH_value']:>7.2f}  "
        f"{row['PoL_value']:>7.2f}  {row['BeL_value']:>7.2f}"
    )


def print_ranking(rows: List[Dict], n: int = 10, title: str = "") -> None:
    """Print a ranked table of results."""
    if title:
        print(f"\n{'=' * 80}")
        print(f"  {title}")
        print(f"{'=' * 80}")
    print(_header(4))
    print("-" * 80)
    for i, row in enumerate(rows[:n], 1):
        print(_row_str(row, i))


def print_sensitivity(sensitivity: Dict[str, Dict[str, float]]) -> None:
    """Print per-scenario sensitivity summary."""
    print(f"\n{'=' * 80}")
    print("  Per-Scenario Sensitivity")
    print(f"{'=' * 80}")
    print(f"{'Scenario':<16} {'eta range':>12} {'mix range':>12} {'dominant':>10}")
    print("-" * 54)
    for key in ["poisson_heavy", "beta_heavy", "poisson_light", "beta_light"]:
        s = sensitivity[key]
        print(
            f"{s['label']:<16} {s['eta_range']:>12.4f} {s['flow_mix_range']:>12.4f} "
            f"{s['dominant']:>10}"
        )


def save_csv(rows: List[Dict], path: Path) -> None:
    """Write all scan results to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_json(
    rows: List[Dict],
    sensitivity: Dict[str, Dict[str, float]],
    eta_values: List[float],
    flow_mixes: List[FlowMix],
    num_subframes: int,
    eval_runs: int,
    base_seed: int,
    peak_window_mode: str,
    peak_window_half_width: int,
    path: Path,
) -> None:
    """Write full results as JSON."""
    # Convert flow_mix tuples for JSON serialization
    json_rows = []
    for r in rows:
        jr = dict(r)
        jr["flow_mix"] = list(jr["flow_mix"])
        json_rows.append(jr)

    constrained = [r for r in rows if r.get("PoH_err", 1.0) < 0.05]

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "grid": {
            "eta_values": eta_values,
            "num_eta": len(eta_values),
            "num_flow_mixes": len(flow_mixes),
            "total_combinations": len(eta_values) * len(flow_mixes),
        },
        "num_subframes": num_subframes,
        "eval_runs": eval_runs,
        "base_seed": base_seed,
        "peak_window_mode": peak_window_mode,
        "peak_window_half_width": peak_window_half_width,
        "targets": {f"{d}_{s}": spec for (d, s), spec in PAPER_TARGETS.items()},
        "sensitivity": sensitivity,
        "global_best": json_rows[0] if json_rows else None,
        "constrained_best": (
            {
                "count": len(constrained),
                "best": dict(constrained[0]) if constrained else None,
            }
        ),
        "rows": json_rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=_json_default)


def _json_default(obj):
    """Handle tuple and numpy types in JSON serialization."""
    if isinstance(obj, tuple):
        return list(obj)
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Joint eta x flow_mix parameter scan for simulation fidelity.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Single point validation:\n"
            '  python archive/legacy_5g/tools/diagnostics/scan_eta_flowmix.py --eta-range "4.0" '
            '--flow-mixes "0.30/0.60/0.10"\n'
            "  # Full coarse sweep:\n"
            '  python archive/legacy_5g/tools/diagnostics/scan_eta_flowmix.py --eta-range "2.0-6.0:0.5"\n'
            "  # Fine sweep:\n"
            '  python archive/legacy_5g/tools/diagnostics/scan_eta_flowmix.py --eta-range "3.0-4.5:0.1" \\\n'
            '    --flow-mixes "0.10/0.80/0.10;0.15/0.75/0.10"\n'
        ),
    )
    parser.add_argument(
        "--eta-range", default="2.0-6.0:0.5",
        help='Eta scan range (default: "2.0-6.0:0.5")',
    )
    parser.add_argument(
        "--flow-mixes", default=None,
        help=(
            'Semicolon-separated ES/CL/LA triples, e.g. "0.3/0.6/0.1;0.1/0.8/0.1". '
            "If omitted, uses 11 built-in simplex points."
        ),
    )
    parser.add_argument("--num-subframes", type=int, default=10)
    parser.add_argument("--eval-runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--peak-window-mode", choices=PEAK_WINDOW_MODES, default="paper_peak",
    )
    parser.add_argument("--peak-window-half-width", type=int, default=5)
    parser.add_argument(
        "--output-csv", type=Path,
        default=Path("artifacts/legacy_5g/results/eta_flowmix_scan.csv"),
    )
    parser.add_argument(
        "--output-json", type=Path,
        default=Path("artifacts/legacy_5g/results/eta_flowmix_scan.json"),
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print per-combination progress",
    )
    parser.add_argument(
        "--incremental", action="store_true",
        help="Write CSV rows incrementally (survives crashes in long scans)",
    )
    parser.add_argument(
        "--ctu-allocation-mode", choices=["mcg_only", "shared"], default="mcg_only",
        help="CTU allocation: mcg_only (64 CTU for MCG, GB separate) or shared (64 CTU across MCG+reserved)",
    )
    parser.add_argument(
        "--gb-polling-ctus", type=float, default=1.0,
        help="Effective polled CTUs per reserved slot (default: 1.0)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Parse grids
    eta_values = parse_float_grid(args.eta_range)
    if args.flow_mixes is not None:
        flow_mixes = parse_flow_mix_grid(args.flow_mixes)
    else:
        flow_mixes = list(DEFAULT_FLOW_MIXES)

    total_combos = len(eta_values) * len(flow_mixes)
    print(f"eta x flow_mix scan: {len(eta_values)} eta x {len(flow_mixes)} mixes "
          f"= {total_combos} combinations x 4 cases = {total_combos * 4} runs")
    print(f"eta range: {eta_values}")
    print(f"flow mixes: {len(flow_mixes)} points")
    if not args.verbose:
        print("(use --verbose for per-combination progress)")
    print()

    quiet = not args.verbose

    # Run scan with optional incremental CSV writing
    inc_path = args.output_csv if args.incremental else None

    rows = scan_eta_flowmix(
        eta_values, flow_mixes,
        num_subframes=args.num_subframes,
        eval_runs=args.eval_runs,
        base_seed=args.seed,
        quiet=quiet,
        peak_window_mode=args.peak_window_mode,
        peak_window_half_width=args.peak_window_half_width,
        incremental_csv_path=inc_path,
        ctu_allocation_mode=args.ctu_allocation_mode,
        gb_polling_ctus=args.gb_polling_ctus,
    )

    # Global ranking
    print_ranking(rows, n=10, title="Top-10 Global Best")

    # Constrained ranking (Poisson heavy error < 5%)
    constrained = [r for r in rows if r.get("PoH_err", 1.0) < 0.05]
    if constrained:
        print_ranking(
            constrained, n=10,
            title=f"Top-10 Constrained (|Poisson heavy err| < 5%, {len(constrained)} candidates)",
        )
    else:
        print("\n  No combinations satisfy |Poisson heavy err| < 5%.")

    # Sensitivity analysis
    sensitivity = compute_sensitivity(rows, eta_values, flow_mixes)
    print_sensitivity(sensitivity)

    # Save outputs
    save_csv(rows, args.output_csv)
    print(f"\nCSV saved: {args.output_csv.resolve()}")

    save_json(
        rows, sensitivity, eta_values, flow_mixes,
        args.num_subframes, args.eval_runs, args.seed,
        args.peak_window_mode, args.peak_window_half_width,
        args.output_json,
    )
    print(f"JSON saved: {args.output_json.resolve()}")

    # Summary
    if rows:
        best = rows[0]
        print(
            f"\nBest: eta={best['eta']:.1f} "
            f"mix=({best['es']:.2f},{best['cl']:.2f},{best['la']:.2f}) "
            f"score={best['score']:.4f}"
        )
        if constrained:
            cb = constrained[0]
            print(
                f"Constrained best: eta={cb['eta']:.1f} "
                f"mix=({cb['es']:.2f},{cb['cl']:.2f},{cb['la']:.2f}) "
                f"score={cb['score']:.4f}"
            )


if __name__ == "__main__":
    main()
