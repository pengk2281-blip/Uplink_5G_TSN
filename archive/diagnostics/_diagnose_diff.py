"""Diagnose why AoS+CQF == CQF in es_cl scenario."""
import sys
sys.path.insert(0, '.')
import numpy as np
np.random.seed(42)
from system_model_v3 import FlowType, create_system
from reproduction.fig910 import _build_tsn_arrivals, _simulate_tsn_scheduler, TSN_GROUPS

params, _, _, _ = create_system()

# es_cl, high injection
arrivals = _build_tsn_arrivals(params, 60000, "beta", TSN_GROUPS["es_cl"], 1000, "stratified_frame")
print(f"Total flows: {sum(len(sf) for sf in arrivals)}")

# Run CQF
cqf = _simulate_tsn_scheduler(
    params, arrivals, "cqf",
    preserve_arrival_slot=True,
    gateway_capacity_override=None,
)
print(f"\nCQF: success={cqf['success']:.0f}, injected={cqf['injected']:.0f}, arrived={cqf['arrived']:.0f}, discarded={cqf['discarded']:.0f}")

# Run AoS+CQF with priority order
aos = _simulate_tsn_scheduler(
    params, arrivals, "aos_cqf",
    preserve_arrival_slot=True,
    aos_priority_order=True,
    gateway_capacity_override=None,
)
print(f"AoS+CQF (priority=True): success={aos['success']:.0f}, injected={aos['injected']:.0f}, arrived={aos['arrived']:.0f}, discarded={aos['discarded']:.0f}")
print(f"  diff: success={aos['success']-cqf['success']:.0f}, injected={aos['injected']-cqf['injected']:.0f}, discarded={aos['discarded']-cqf['discarded']:.0f}")

# Run AoS+CQF without priority order
aos2 = _simulate_tsn_scheduler(
    params, arrivals, "aos_cqf",
    preserve_arrival_slot=True,
    aos_priority_order=False,
    gateway_capacity_override=None,
)
print(f"AoS+CQF (priority=False): success={aos2['success']:.0f}, injected={aos2['injected']:.0f}, arrived={aos2['arrived']:.0f}, discarded={aos2['discarded']:.0f}")
print(f"  diff: success={aos2['success']-cqf['success']:.0f}, injected={aos2['injected']-cqf['injected']:.0f}, discarded={aos2['discarded']-cqf['discarded']:.0f}")
