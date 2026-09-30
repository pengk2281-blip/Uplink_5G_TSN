"""Shared Fig. 6/7 scoring utilities."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


PEAK_WINDOW_MODES = ("default", "actual_peak", "oracle_improvement", "paper_peak", "beta_theory_peak")


def normalized_abs_error(value: float, target: float) -> float:
    """Normalize absolute error by target magnitude."""
    return abs(value - target) / abs(target) if target else abs(value)


def peak_window_indices(num_subframes: int, center: int, half_width: int) -> Tuple[int, int]:
    """Return a half-open peak window clipped to the simulation horizon."""
    if num_subframes <= 0:
        raise ValueError("num_subframes must be positive")
    if half_width < 0:
        raise ValueError("peak-window half width cannot be negative")
    center = max(0, min(int(center), num_subframes - 1))
    return max(0, center - half_width), min(num_subframes, center + half_width + 1)


def window_improvement(results: Dict, lo: int, hi: int) -> float:
    """Compute GB-vs-MCG improvement over a half-open subframe window."""
    gb = np.asarray(results["gb_enhanced_avg"], dtype=float)
    mcg = np.asarray(results["mcg_no_gb_avg"], dtype=float)
    gb_peak = gb[lo:hi].mean()
    mcg_peak = mcg[lo:hi].mean()
    return float((gb_peak - mcg_peak) / mcg_peak * 100.0) if mcg_peak > 0 else 0.0


def select_peak_window(
    results: Dict,
    peak_window_mode: str = "default",
    peak_window_half_width: int = 5,
) -> Tuple[int, int]:
    """Select the Fig. 6/7 peak window with an explicit comparison rule."""
    if peak_window_mode not in PEAK_WINDOW_MODES:
        raise ValueError(f"peak_window_mode must be one of {PEAK_WINDOW_MODES}")
    gb = np.asarray(results["gb_enhanced_avg"], dtype=float)
    if peak_window_mode == "default":
        lo, hi = results.get("peak_window", (0, len(gb)))
        return int(lo), int(hi)

    flow_counts = np.asarray(results["flow_counts_avg"], dtype=float)
    if peak_window_mode == "actual_peak":
        center = int(np.argmax(flow_counts))
        return peak_window_indices(len(flow_counts), center, peak_window_half_width)

    if peak_window_mode == "paper_peak":
        # "at the flow peak" = center on the subframe with maximum flow count.
        center = int(np.argmax(flow_counts))
        return peak_window_indices(len(flow_counts), center, peak_window_half_width)

    if peak_window_mode == "beta_theory_peak":
        # R108 (2026-08-27): 登记口径 — Beta 到达的理论峰位于 0.4*N 子帧
        # (3GPP Beta(i, a, b) 峰值位置参数; 见 archive/legacy_5g/tools/r102_fair_compare.py
        # "beta peak 0.4*N, poisson argmax"). R102 锚定值 BeL 13.09 即此口径.
        # 与 paper_peak (argmax 实际峰) 的差异: 有限样本下 argmax 相对理论峰
        # 有随机漂移, 两口径对同一 pkl 可给出 PASS/WARN 两种结论.
        center = int(0.4 * len(flow_counts))
        return peak_window_indices(len(flow_counts), center, peak_window_half_width)

    # oracle_improvement: exhaustive search over all subframes
    best = None
    for center in range(len(gb)):
        lo, hi = peak_window_indices(len(gb), center, peak_window_half_width)
        score = window_improvement(results, lo, hi)
        if best is None or score > best[0]:
            best = (score, lo, hi)
    assert best is not None
    return best[1], best[2]


def improvement_metrics(
    results: Dict,
    peak_window_mode: str = "default",
    peak_window_half_width: int = 5,
) -> Dict[str, float]:
    """Compute overall and peak GB-vs-MCG improvement metrics."""
    gb = np.asarray(results["gb_enhanced_avg"], dtype=float)
    mcg = np.asarray(results["mcg_no_gb_avg"], dtype=float)
    overall = float((gb.sum() - mcg.sum()) / mcg.sum() * 100.0) if mcg.sum() > 0 else 0.0

    lo, hi = select_peak_window(results, peak_window_mode, peak_window_half_width)
    peak = window_improvement(results, lo, hi)
    metrics = {"overall": overall, "peak": peak, "peak_window_lo": lo, "peak_window_hi": hi}

    if "scg_avg" in results:
        scg = np.asarray(results["scg_avg"], dtype=float)
        metrics["overall_scg"] = (
            float((gb.sum() - scg.sum()) / scg.sum() * 100.0) if scg.sum() > 0 else 0.0
        )
        gb_peak = gb[lo:hi].mean()
        scg_peak = scg[lo:hi].mean()
        metrics["peak_scg"] = (
            float((gb_peak - scg_peak) / scg_peak * 100.0) if scg_peak > 0 else 0.0
        )

    return metrics


def score_cases(cases: Dict[str, Dict[str, float | str]]) -> Dict[str, float]:
    """Score Fig. 6/7 cases with absolute and normalized L1 error.

    Cases marked ``"qualitative": True`` are excluded from the L1 sum because
    their targets are prose descriptions (e.g. "more than about one time")
    rather than precise numeric values; including them would distort the
    quantitative alignment metric.
    """
    absolute_l1 = 0.0
    normalized_l1 = 0.0
    for case in cases.values():
        if case.get("qualitative"):
            continue
        value = float(case["value"])
        target = float(case["target"])
        absolute_l1 += abs(value - target)
        normalized_l1 += normalized_abs_error(value, target)
    return {"absolute_l1": absolute_l1, "normalized_l1": normalized_l1}
