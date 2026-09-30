"""Diagnose actual gateway wait time in TSN network.

Question: Does queue_size=3 allow flows to wait >1 subframe at the gateway
(Switch 0), violating the project memory constraint "CQF max_gateway_wait_slots
must be set to 1 (strict 1-cycle pipeline)"?

Approach:
- Run a real simulation with heavy Beta traffic
- For each flow that enters Switch 0, measure how many subframes it stays
  in switch_queues[0] before being forwarded to Switch 1
- Report the distribution of gateway wait times

If max(wait) == 1 for all flows, then queue_size=3 is just a buffer cap and
does NOT violate the 1-cycle constraint (flows are forwarded immediately
in the next advance() call). If max(wait) > 1, then flows are queuing
and the constraint IS violated.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from reproduction.core.system_model_v3 import SystemParameters, ChannelModel, FrameStructure, SICDecoder, create_system
from reproduction.core.mcg_gf_noma_v3 import GBEnhancedMCGGFNOMA, TransmissionResult
from reproduction.core.simulation_v4 import FlowGenerator, AoSScheduler, TSNNetwork, _successful_flows_within_deadline


class InstrumentedTSNNetwork(TSNNetwork):
    """TSN network that records per-flow gateway wait time."""

    def __init__(self, params):
        super().__init__(params)
        # flow_id -> list of subframes where flow was in switch_queues[0]
        self.gateway_wait_log: Dict[int, List[int]] = defaultdict(list)
        self.current_subframe = 0

    def set_subframe(self, sf: int):
        self.current_subframe = sf

    def process_injection(self, flows):
        # Record injection subframe for each flow
        for flow in flows:
            self.gateway_wait_log[flow.flow_id] = []
        return super().process_injection(flows)

    def advance(self):
        # Before forwarding, snapshot which flows are at switch 0
        for flow in self.switch_queues.get(0, []):
            self.gateway_wait_log[flow.flow_id].append(self.current_subframe)
        return super().advance()


def run_diagnostic(num_subframes: int = 200, scenario: str = "heavy"):
    """Run a short Beta heavy simulation and measure gateway wait times."""
    np.random.seed(42)

    params, channel_model, frame_structure, sic_decoder = create_system()
    tsn = InstrumentedTSNNetwork(params)
    aos = AoSScheduler(params)
    mcg = GBEnhancedMCGGFNOMA(params, channel_model, frame_structure, sic_decoder)

    # Heavy Beta: M=50000 devices, T_sub=1000
    num_devices = 50000 if scenario == "heavy" else 10000
    gen = FlowGenerator(params, channel_model, num_devices, "beta", t_sub=1000)

    # Sub-queue occupancy at gateway (switch 0)
    gw_queue_occupancy = []
    wait_times = []

    for sf in range(num_subframes):
        tsn.set_subframe(sf)
        flows_with_devices = gen.generate_flows(sf, num_subframes)
        flows = [f for _, f in flows_with_devices]
        devices = [d for d, _ in flows_with_devices]

        if not flows:
            # Still need to advance TSN to forward existing flows
            _ = tsn.advance()
            gw_queue_occupancy.append(len(tsn.switch_queues.get(0, [])))
            continue

        results, _ = mcg.process_subframe(devices, flows, sf)
        ok_flows = _successful_flows_within_deadline(flows, results, params.slot_duration_ms)
        injected, discarded, _ = aos.schedule_flows(ok_flows, tsn)

        tsn.process_injection(injected)
        gw_queue_occupancy.append(len(tsn.switch_queues.get(0, [])))
        _ = tsn.advance()

    # Compute gateway wait time per flow
    wait_counter = defaultdict(int)
    max_wait = 0
    for flow_id, subframes in tsn.gateway_wait_log.items():
        n = len(subframes)
        wait_counter[n] += 1
        if n > max_wait:
            max_wait = n

    # Summary
    total_flows_logged = sum(wait_counter.values())
    wait_distribution = {k: v for k, v in sorted(wait_counter.items())}

    print(f"\n=== Gateway Wait Diagnostic ({scenario} Beta, {num_subframes}sf) ===")
    print(f"Total flows logged at gateway: {total_flows_logged}")
    print(f"Max gateway wait (subframes): {max_wait}")
    print(f"Wait distribution (wait_subframes -> count):")
    for w, c in wait_distribution.items():
        pct = 100.0 * c / total_flows_logged if total_flows_logged else 0
        print(f"  wait={w}sf: {c} flows ({pct:.2f}%)")

    print(f"\nGateway queue occupancy per subframe:")
    print(f"  mean: {np.mean(gw_queue_occupancy):.2f}")
    print(f"  max:  {max(gw_queue_occupancy)}")
    print(f"  min:  {min(gw_queue_occupancy)}")

    # Verdict
    print(f"\n=== VERDICT ===")
    if max_wait <= 1:
        print(f"PASS: max_wait={max_wait} <= 1. queue_size={params.tsn_queue_size} is just a")
        print(f"buffer cap. Flows are forwarded immediately in the next advance() call.")
        print(f"The 1-cycle pipeline constraint (project memory) is SATISFIED.")
    else:
        print(f"FAIL: max_wait={max_wait} > 1. Some flows stay at gateway for {max_wait}")
        print(f"subframes, violating the 1-cycle pipeline constraint.")
        print(f"Fractions: {[f'{k}sf={100.0*v/total_flows_logged:.2f}%' for k,v in sorted(wait_counter.items())]}")

    return {
        "scenario": scenario,
        "num_subframes": num_subframes,
        "queue_size": params.tsn_queue_size,
        "total_flows_at_gateway": total_flows_logged,
        "max_wait_subframes": max_wait,
        "wait_distribution": {str(k): v for k, v in wait_distribution.items()},
        "gw_queue_occupancy_mean": float(np.mean(gw_queue_occupancy)),
        "gw_queue_occupancy_max": int(max(gw_queue_occupancy)),
    }


if __name__ == "__main__":
    results = []
    for scen in ["light", "heavy"]:
        try:
            r = run_diagnostic(num_subframes=200, scenario=scen)
            results.append(r)
        except Exception as e:
            print(f"ERROR in {scen}: {e}")
            import traceback
            traceback.print_exc()

    out = Path("diag_gateway_wait_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {out}")
