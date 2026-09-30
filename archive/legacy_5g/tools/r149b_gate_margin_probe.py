"""R149b probe: why does the Algorithm-3 gate condition (remaining >= hop)
hold for EVERY gateway arrival in the Fig.8 pipeline?

Dumps (remaining_slots - hop) and 5G-latency distributions of the arriving
flows + per-flow-type breakdown. Read-only.
"""

from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "extensions/legacy_5g/tools"))

from r67_e2e_transmission_diagnosis import run_5g_stage  # noqa: E402
from reproduction.fig910 import _tsn_hop_slots  # noqa: E402


def main() -> int:
    for distribution, scenario, sf in [("poisson", "heavy", 300),
                                       ("beta", "heavy", 600)]:
        print(f"===== {scenario}_{distribution} ({sf}sf) =====", flush=True)
        stage = run_5g_stage(distribution, scenario, sf, "calibration", "artifacts/legacy_5g/models")
        params = stage["params"]
        slot_ms = params.slot_duration_ms
        for key in ("mcg_no_gb", "gb_enhanced"):
            margin = Counter()      # floor(remaining_slots) - hop
            hop_hist = Counter()
            for batch in stage["arrivals"][key]:
                for f in batch:
                    # fig8 flow: deadline 字段已被改写为剩余 deadline (ms),
                    # generation_time 已被改写为网关到达时刻.
                    hop = _tsn_hop_slots(f)
                    rem_slots = f.deadline / slot_ms
                    margin[int(np.floor(rem_slots)) - hop] += 1
                    hop_hist[hop] += 1
            total = sum(margin.values())
            neg = sum(v for k, v in margin.items() if k < 0)
            print(f"  [{key}] arrivals {total} | gate-would-fire (margin<0): {neg}")
            print(f"    margin (floor(rem_slots)-hop) hist: "
                  f"{dict(sorted(margin.items()))}")
            print(f"    hop hist: {dict(sorted(hop_hist.items()))}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
