"""P71 diagnosis: Fig.10 gap root-cause analysis.

Quantifies where the reproduction diverges from the paper's digitized
Fig. 9/10 values:
  1. Gateway capacity bottleneck: arrived vs injected vs success counts
     (paper Fig.9(a) cl_la success ≈ injected — no capacity clipping).
  2. gw_wait distribution of injected flows (paper Fig.10(a)(b) latency
     grows ~0.8 slot from 10k to 60k; reproduction grows ~0.1 slot).
  3. Utilization under queue_occupied (success_hops/injected_hops).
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from reproduction.fig910 import (  # noqa: E402
    _build_tsn_arrivals,
    _gateway_arrival_slot,
    _simulate_tsn_scheduler,
    _tsn_hop_slots,
    TSN_GROUPS,
)
from reproduction.core.system_model_v3 import SystemParameters  # noqa: E402


def diagnose(params: SystemParameters, count: int, distribution: str, flow_types) -> None:
    arrivals = _build_tsn_arrivals(
        params, count, distribution, flow_types, num_subframes=1000,
        gateway_aos_model="stratified_frame",
    )
    for scheduler in ("cqf", "aos_cqf"):
        res = _simulate_tsn_scheduler(
            params, arrivals, scheduler,
            preserve_arrival_slot=True, carry_gateway_pending=True,
            psfp_metering_alpha=0.1,
        )
        modes = res["utilization_modes"]
        print(
            f"  {distribution:7s} {scheduler:8s} count={count:6d} "
            f"arrived={res['arrived']:8.0f} injected={res['injected']:8.0f} "
            f"success={res['success']:8.0f} discarded={res['discarded']:8.0f} "
            f"lat={res['latency_us']:6.1f}us "
            f"q_occ={modes['queue_occupied']:5.1f} psfp={modes['psfp_metered']:5.1f}"
        )


def main() -> int:
    params = SystemParameters()
    print(f"tsn_slot_us={params.tsn_slot_duration_us}  tsn_queue_size={params.tsn_queue_size}")
    print(f"gateway_capacity/slot = {params.tsn_queue_size} -> "
          f"{params.tsn_queue_size * params.T_frame}/subframe -> "
          f"{params.tsn_queue_size * params.T_frame * 1000}/1000sf")
    for group_name, flow_types in TSN_GROUPS.items():
        print(f"\n=== {group_name} ===")
        for count in (10000, 30000, 60000):
            for distribution in ("beta", "poisson"):
                diagnose(params, count, distribution, flow_types)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
