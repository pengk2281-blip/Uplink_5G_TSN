"""Offline joint feasibility for the frozen 40 B industrial periodic flows.

The oracle knows the outcome of each possible dedicated transmission. Its
placement is evaluated with all remaining RBs in occupied slots closed to
events. This yields a sufficient reservation; the chosen matching minimizes
neither the number of closed slots nor the number of displaced event packets.
"""
from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow

from .jf_industrial_mixed_access_v1 import (
    DATA_SLOTS, FRAME_NS, RBS, SLOT_NS, directed_would_decode, gateway_ingress_ns,
)
from .jf_industrial_mixed_flow_v1 import (
    FRAME_BYTES, WIRE_NS_PER_BIT, WIRE_OVERHEAD_BYTES, earliest_completion_ns,
)


CQF_FRAME_LIMIT = 3
WIRE_TIME_NS = (FRAME_BYTES + WIRE_OVERHEAD_BYTES) * 8 * WIRE_NS_PER_BIT


def oracle_calendar(workload, radio_seed, *, horizon):
    """Return (per-frame tile->mid mappings, unplaced IDs) within the given horizon.

    Flow runs from message to dedicated tile, then through the tile's CQF
    collecting slot to the sink. Each tile can carry one packet. The slot
    accepts at most three. Every candidate meets the receiver deadline even
    as third serialized frame, so successful placements are jointly timely
    under slot isolation and do not require a class-aware tie breaker.
    """
    if horizon <= 0:
        raise ValueError("horizon must cover at least one radio frame")
    messages = sorted((m for m in workload if m.kind == "periodic"),
                      key=lambda m: (m.deadline_ns, m.ue, m.mid))
    if len({m.mid for m in messages}) != len(messages):
        raise ValueError("periodic message identifiers must be distinct")
    previous_deadline = defaultdict(int)
    for msg in messages:
        if msg.payload_bytes != FRAME_BYTES or msg.generated_ns < previous_deadline[msg.ue]:
            raise ValueError("expected fixed-size nonoverlapping updates from each UE")
        previous_deadline[msg.ue] = msg.deadline_ns

    result = tuple({} for _ in range(horizon))
    if not messages:
        return result, ()
    message_start = 1
    tile_start = message_start + len(messages)
    tiles_per_frame = RBS * DATA_SLOTS
    slot_start = tile_start + horizon * tiles_per_frame
    sink = slot_start + horizon * DATA_SLOTS
    sources, targets, capacities = [], [], []

    def add_edge(start, end, capacity):
        sources.append(start)
        targets.append(end)
        capacities.append(capacity)

    candidate_tiles = set()
    for i, msg in enumerate(messages):
        node = message_start + i
        add_edge(0, node, 1)
        earliest = msg.ready_ns // FRAME_NS
        latest = min(horizon - 1, msg.deadline_ns // FRAME_NS)
        for frame in range(earliest, latest + 1):
            for slot in range(DATA_SLOTS):
                if frame * FRAME_NS + slot * SLOT_NS < msg.ready_ns:
                    continue
                ingress = gateway_ingress_ns(frame, slot * RBS)
                tail = earliest_completion_ns(msg, ingress) + (CQF_FRAME_LIMIT - 1) * WIRE_TIME_NS
                if tail > msg.deadline_ns:
                    continue
                for rb in range(RBS):
                    tile = slot * RBS + rb
                    if directed_would_decode(msg.ue, frame, tile, radio_seed):
                        absolute_tile = frame * tiles_per_frame + tile
                        add_edge(node, tile_start + absolute_tile, 1)
                        candidate_tiles.add(absolute_tile)

    for tile in sorted(candidate_tiles):
        add_edge(tile_start + tile, slot_start + tile // RBS, 1)
    for slot in sorted({tile // RBS for tile in candidate_tiles}):
        add_edge(slot_start + slot, sink, CQF_FRAME_LIMIT)
    network = coo_matrix((np.asarray(capacities, dtype=np.int32), (sources, targets)),
                         shape=(sink + 1, sink + 1)).tocsr()
    matching = maximum_flow(network, 0, sink)
    flow = matching.flow.tocsr()
    unplaced = []
    for i, msg in enumerate(messages):
        node = message_start + i
        for k in range(flow.indptr[node], flow.indptr[node + 1]):
            if flow.data[k] > 0:
                frame, tile = divmod(int(flow.indices[k]) - tile_start, tiles_per_frame)
                result[frame][tile] = msg.mid
                break
        else:
            unplaced.append(msg.mid)
    if sum(map(len, result)) != matching.flow_value:
        raise RuntimeError("forward tile assignments are inconsistent with integral flow")
    return result, tuple(unplaced)
