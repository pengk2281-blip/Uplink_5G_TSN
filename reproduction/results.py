"""Shared result metadata and JSON writing helpers."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from reproduction.assumptions import fig67_profile_metadata


def build_result_metadata(
    profile: str,
    num_subframes: int,
    eval_runs: int,
    seed: int,
    peak_window_mode: str = "default",
    peak_window_half_width: int = 5,
) -> Dict[str, Any]:
    """Build a consistent metadata block for reproduction result JSON."""
    profile_metadata = fig67_profile_metadata(profile)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "profile": profile_metadata["profile"],
        "paper_public_default": profile_metadata["paper_public_default"],
        "num_subframes": num_subframes,
        "eval_runs": eval_runs,
        "seed": seed,
        "peak_window_mode": peak_window_mode,
        "peak_window_half_width": peak_window_half_width,
        "path_loss_exponent": profile_metadata["path_loss_exponent"],
        "gb_polling_ctus_per_reserved_slot": profile_metadata[
            "gb_polling_ctus_per_reserved_slot"
        ],
        "gb_failure_filter": profile_metadata["gb_failure_filter"],
        "noise_power_dbm": profile_metadata["noise_power_dbm"],
        "flow_type_probabilities": profile_metadata["flow_type_probabilities"],
        "interpretation_choices": profile_metadata["interpretation_choices"],
        "core_model_evidence": profile_metadata["core_model_evidence"],
        "unpublished_assumptions": profile_metadata["unpublished_assumptions"],
        "evidence": profile_metadata["evidence"],
    }


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON payload with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
