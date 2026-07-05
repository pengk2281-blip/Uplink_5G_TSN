"""Shared pure helpers for diagnostic scans.

These helpers are intentionally free of long-running simulator calls.  CLI
diagnostic scripts can import them, and tests can cover their behavior without
depending on untracked scratch files.
"""

from __future__ import annotations

import statistics
from typing import Any, Dict, Iterable, List, Tuple

from reproduction.scoring import score_cases

PeakConfig = Tuple[str, int]


def parse_int_values(spec: str) -> List[int]:
    """Parse comma-separated integers."""
    values = [int(item.strip()) for item in spec.split(",") if item.strip()]
    if not values:
        raise ValueError("At least one integer value is required")
    return values


def parse_seed_values(spec: str) -> List[int]:
    """Parse a comma-separated seed list or an inclusive seed range."""
    spec = spec.strip()
    if "-" in spec and "," not in spec:
        start, end = [int(part.strip()) for part in spec.split("-", 1)]
        step = 1 if end >= start else -1
        return list(range(start, end + step, step))
    return parse_int_values(spec)


def parse_peak_configs(spec: str) -> List[PeakConfig]:
    """Parse peak configs like default:5,actual_peak:0."""
    configs: List[PeakConfig] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError("Peak configs must use mode:half_width")
        mode, half_width = item.split(":", 1)
        configs.append((mode.strip(), int(half_width.strip())))
    if not configs:
        raise ValueError("At least one peak config is required")
    return configs


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(statistics.fmean(values)) if values else 0.0


def _stdev(values: Iterable[float]) -> float:
    values = list(values)
    return float(statistics.stdev(values)) if len(values) > 1 else 0.0


def aggregate_seed_runs(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate seed-level runs for one matrix configuration."""
    normalized_scores = [float(run["score"]["normalized_l1"]) for run in seed_runs]
    absolute_scores = [float(run["score"]["absolute_l1"]) for run in seed_runs]
    cases: Dict[str, Any] = {}
    for case_key in seed_runs[0]["cases"]:
        values = [float(run["cases"][case_key]["value"]) for run in seed_runs]
        errors = [float(run["cases"][case_key]["abs_error"]) for run in seed_runs]
        norm_errors = [
            float(run["cases"][case_key]["normalized_abs_error"])
            for run in seed_runs
        ]
        first_case = seed_runs[0]["cases"][case_key]
        cases[case_key] = {
            "metric": first_case["metric"],
            "target": first_case["target"],
            "mean_value": _mean(values),
            "stdev_value": _stdev(values),
            "mean_abs_error": _mean(errors),
            "mean_normalized_abs_error": _mean(norm_errors),
            "seed_values": values,
        }
    return {
        "score": {
            "mean_normalized_l1": _mean(normalized_scores),
            "stdev_normalized_l1": _stdev(normalized_scores),
            "mean_absolute_l1": _mean(absolute_scores),
            "stdev_absolute_l1": _stdev(absolute_scores),
            "seed_normalized_l1": normalized_scores,
        },
        "cases": cases,
    }


def rank_action_candidates(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Attach score blocks and return candidates sorted by normalized L1."""
    ranked = []
    for candidate in candidates:
        row = dict(candidate)
        row["score"] = score_cases(row["cases"])
        ranked.append(row)
    return sorted(ranked, key=lambda item: item["score"]["normalized_l1"])
