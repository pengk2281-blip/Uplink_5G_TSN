"""R105d: Are cal vs fid params identical after _set_X_params?

If params.gb_polling_ctus_per_reserved_slot or gb_failure_filter differ,
then process_subframe calls will inherently produce different results
because the SIMULATION PHYSICS is different — not an RNG leak at all.

This probe compares the two SystemParameters objects attribute-by-attribute
for all relevant attributes that could change the fixed-decoded
SCG/MCG baseline (those do not depend on agent action_dicts — only on
the params + random channels).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import generate_paper_figures_v2 as g  # noqa: E402

OUT = ROOT / "logs" / "r105d_params_equality.json"


def build_params(ct, scenario):
    params, channel_model, frame_structure, sic_decoder = g.create_system()
    if ct == "fidelity":
        g._set_fidelity_params(params)
    else:
        params.path_loss_model = "paper_eta"
        g._set_calibration_params(params, scenario)
    return params


def param_diff(p1, p2):
    IGNORE = {"cache", "_frame"}
    attrs = sorted(set(list(vars(p1).keys()) + list(vars(p2).keys())))
    diffs = {}
    same = {}
    import numpy as np
    for k in attrs:
        if k in IGNORE:
            continue
        v1 = getattr(p1, k, "<MISSING>")
        v2 = getattr(p2, k, "<MISSING>")
        eq = False
        try:
            if isinstance(v1, np.ndarray) or isinstance(v2, np.ndarray):
                eq = np.array_equal(np.asarray(v1), np.asarray(v2))
            else:
                eq = v1 == v2
        except Exception:
            eq = repr(v1) == repr(v2)
        (same if eq else diffs)[k] = {"cal": _sh(v1), "fid": _sh(v2)}
    return same, diffs


def _sh(v):
    if isinstance(v, float):
        return round(v, 8)
    if hasattr(v, "__len__") and not isinstance(v, str):
        try:
            lv = list(v)
        except Exception:
            lv = [str(v)]
        if len(lv) > 6:
            return f"[{len(lv)} items]"
        return lv
    return v


def main() -> int:
    out = {"generated_at": datetime.now().isoformat(timespec="seconds")}
    for scen in ("light", "heavy"):
        g.seed_all(42); p_cal = build_params("calibration", scen)
        g.seed_all(42); p_fid = build_params("fidelity", scen)
        same, diffs = param_diff(p_cal, p_fid)
        out[scen] = {
            "n_same_attrs": len(same), "n_diff_attrs": len(diffs),
            "diff_attrs": diffs,
            "all_equal": len(diffs) == 0,
        }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1)[:5000])
    print(f"\nsaved {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
