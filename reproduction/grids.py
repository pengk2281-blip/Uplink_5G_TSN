"""Shared parsers for reproduction scans and figure commands."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


FlowMix = Tuple[float, float, float]


def parse_float_grid(selection: str) -> List[float]:
    """Parse comma values and start-stop:step ranges."""
    values: List[float] = []
    for item in selection.split(","):
        token = item.strip()
        if not token:
            continue
        if "-" in token:
            if ":" in token:
                span, step_text = token.split(":", 1)
                step = float(step_text)
            else:
                span, step = token, 0.5
            start_text, end_text = span.split("-", 1)
            start, end = float(start_text), float(end_text)
            if step <= 0:
                raise ValueError("range step must be positive")
            if start > end:
                start, end = end, start
            n = int(round((end - start) / step))
            values.extend(round(start + i * step, 10) for i in range(n + 1))
        else:
            values.append(float(token))
    if not values:
        raise ValueError("at least one grid value is required")
    return values


def parse_int_grid(selection: str) -> List[int]:
    """Parse comma values and start-stop:step integer ranges."""
    values: List[int] = []
    for item in selection.split(","):
        token = item.strip()
        if not token:
            continue
        if "-" in token:
            if ":" in token:
                span, step_text = token.split(":", 1)
                step = int(step_text)
            else:
                span, step = token, 1
            start_text, end_text = span.split("-", 1)
            start, end = int(start_text), int(end_text)
            if step <= 0:
                raise ValueError("range step must be positive")
            if start > end:
                start, end = end, start
            values.extend(range(start, end + 1, step))
        else:
            values.append(int(token))

    if not values:
        raise ValueError("at least one grid value is required")
    return values


def parse_flow_mix_grid(selection: str) -> List[FlowMix]:
    """Parse ES/CL/LA probability triples separated by semicolons."""
    mixes: List[FlowMix] = []
    for item in selection.split(";"):
        token = item.strip()
        if not token:
            continue
        parts = token.replace(",", "/").split("/")
        if len(parts) != 3:
            raise ValueError("flow mix must have three probabilities: ES/CL/LA")
        mix = tuple(float(part.strip()) for part in parts)
        if any(p < 0 for p in mix):
            raise ValueError("flow mix probabilities cannot be negative")
        if not np.isclose(sum(mix), 1.0):
            raise ValueError("flow mix probabilities must sum to 1.0")
        mixes.append(mix)  # type: ignore[arg-type]

    if not mixes:
        raise ValueError("at least one flow mix is required")
    return mixes


def parse_injection_counts(selection: str) -> List[int]:
    """Parse comma values and start-stop:step injection count ranges."""
    counts: List[int] = []
    for item in selection.split(","):
        token = item.strip()
        if not token:
            continue
        if "-" in token:
            if ":" in token:
                span, step_text = token.split(":", 1)
                step = int(step_text)
            else:
                span, step = token, 5000
            start_text, end_text = span.split("-", 1)
            start, end = int(start_text), int(end_text)
            if start > end:
                start, end = end, start
            if step <= 0:
                raise ValueError("Injection count range step must be positive.")
            counts.extend(range(start, end + 1, step))
        else:
            counts.append(int(token))

    if not counts or any(count <= 0 for count in counts):
        raise ValueError("Injection counts must be positive integers.")
    return counts


def parse_window_half_widths(selection: str) -> List[int]:
    """Parse comma values and start-stop:step peak-window half-widths."""
    return parse_int_grid(selection)
