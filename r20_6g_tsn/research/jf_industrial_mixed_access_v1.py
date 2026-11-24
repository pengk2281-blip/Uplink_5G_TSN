"""Conditional packet-service model on a shared JointFlow subframe catalogue.

Each of four data offsets contains four RBs. On an open (offset, RB),
four signatures are available for direct event access. Signature 4*offset+s
occurs once per RB per frame, so these are 64 (RB, signature) coordinates
in total. A directed packet owns a whole (offset, RB), sidelining all four
of its signatures. This time expansion and one 40 B packet per successful
transmission are successor assumptions, not NR transport-block calculations.
The fixed GF configuration sends one copy (K=1); there are no free replicas.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b
from math import log1p, sqrt
from typing import Protocol, Sequence

from reproduction.core.system_model_v3 import ChannelModel, SICDecoder, SystemParameters


FRAME_NS = 1_000_000
SLOT_NS = 125_000
DATA_SLOTS = 4
RBS = 4
SIGNATURES_PER_TILE = 4
DECODE_NS = 35_678
FORWARD_NS = 50_000
FEEDBACK_NS = 71_355
OBSERVATION_OFFSET_NS = DATA_SLOTS * SLOT_NS + DECODE_NS + FEEDBACK_NS
FREEZE_OFFSET_NS = 750_000

_PARAMS = SystemParameters(gf_collision_mode="all_fail")
_CHANNEL = ChannelModel(_PARAMS)
_SIC = SICDecoder(_PARAMS, _CHANNEL)


class RadioEvent(Protocol):
    mid: str
    ue: int
    ready_ns: int
    payload_bytes: int


@dataclass(frozen=True)
class DirectedGrant:
    mid: str
    ue: int
    tile: int
    kind: str = "periodic"


@dataclass(frozen=True)
class RecoveryNotice:
    """Only a separately evidenced identity/time report may supply this input."""

    mid: str
    ue: int
    visible_ns: int
    deadline_upper_ns: int


@dataclass(frozen=True)
class Attempt:
    """Private evaluation record. Expose identified events only after decode."""

    mid: str
    ue: int
    kind: str
    slot: int
    rb: int | None
    signature: int | None
    success: bool
    reason: str
    ready_ns: int | None
    feedback_ns: int | None


@dataclass(frozen=True)
class GroupObservation:
    slot: int
    opened: int
    idle: int
    singleton: int
    collision: int
    decoded: int
    visible_ns: int


@dataclass(frozen=True)
class FrameResult:
    attempts: tuple[Attempt, ...]
    stats: tuple[GroupObservation, ...]
    costs: dict[str, int]


def access_frame_slot(ready_ns: int) -> tuple[int, int]:
    """Use the next configured offset strictly after this UE becomes ready."""
    if ready_ns < 0:
        raise ValueError("ready time must be nonnegative")
    frame, offset = divmod(ready_ns, FRAME_NS)
    next_slot = offset // SLOT_NS + 1
    if next_slot >= DATA_SLOTS:
        return frame + 1, 0
    return frame, next_slot


def gateway_ingress_ns(frame: int, tile: int) -> int:
    """Successful complete packet at TSN ingress; excludes CQF and PLC time."""
    if frame < 0 or not 0 <= tile < DATA_SLOTS * RBS:
        raise ValueError("invalid subframe or tile")
    slot = tile // RBS
    return frame * FRAME_NS + (slot + 1) * SLOT_NS + DECODE_NS + FORWARD_NS


def _uniform(key: str) -> float:
    # Midpoint of a 52-bit bin gives an open-interval variate on every platform.
    raw = int.from_bytes(blake2b(key.encode(), digest_size=8).digest(), "big") >> 12
    return (raw + 0.5) / (1 << 52)


@lru_cache(maxsize=32_768)
def _mean_power(seed: int, ue: int) -> float:
    radius_km = sqrt(_uniform(f"location/{seed}/{ue}")) * _PARAMS.coverage_radius_km
    return float(_PARAMS.transmit_power_mw * _CHANNEL.calculate_path_loss(radius_km))


def _received_power(seed: int, ue: int, frame: int, slot: int, rb: int) -> float:
    # |h|² for circular complex Gaussian fading is unit-mean exponential.
    fading = -log1p(-_uniform(f"fading/{seed}/{ue}/{frame}/{slot}/{rb}"))
    return _mean_power(seed, ue) * fading


def directed_would_decode(ue: int, frame: int, tile: int, seed: int) -> bool:
    """Evaluation-only radio draw for a dedicated opportunity, never an observation.

    The caller must check release, receiver deadline, and downstream service.
    Evaluating this on alternative physical placements gives the evaluator
    future fading unavailable to the online scheduler.
    """
    if frame < 0 or not 0 <= tile < DATA_SLOTS * RBS:
        raise ValueError("invalid subframe or tile")
    slot, rb = divmod(tile, RBS)
    power = _received_power(seed, ue, frame, slot, rb)
    return bool(power >= _PARAMS.noise_power_mw * _PARAMS.sinr_threshold_linear)


def _contention_choice(event: RadioEvent, seed: int, frame: int, slot: int,
                       open_rbs: list[int]) -> tuple[int, int]:
    # A uniform random ordering over RBs is independent of the policy. Removing
    # an RB changes only those choices for which it had the highest priority.
    prefix = f"access/{seed}/{event.ue}/{event.mid}/{frame}/{slot}"
    rb = max(open_rbs, key=lambda candidate: _uniform(f"{prefix}/rb/{candidate}"))
    local_signature = int(_uniform(f"{prefix}/code/{rb}") * SIGNATURES_PER_TILE)
    return rb, SIGNATURES_PER_TILE * slot + local_signature


def _validate_grants(frame: int, grants: Sequence[DirectedGrant],
                     notices: Sequence[RecoveryNotice]) -> None:
    seen_tiles = set()
    seen_messages = set()
    notice_by_identity = {(notice.ue, notice.mid): notice for notice in notices}
    freeze = (frame - 1) * FRAME_NS + FREEZE_OFFSET_NS
    for grant in grants:
        if grant.kind not in ("periodic", "recovery"):
            raise ValueError("invalid directed grant type")
        if not 0 <= grant.tile < DATA_SLOTS * RBS or grant.tile in seen_tiles:
            raise ValueError("overlapping or invalid directed tile")
        if grant.mid in seen_messages:
            raise ValueError("one copy per packet in the registered frame")
        if grant.kind == "recovery":
            notice = notice_by_identity.get((grant.ue, grant.mid))
            if notice is None or notice.visible_ns >= freeze:
                raise ValueError("named recovery needs a pre-freeze identity report")
            # Earliest gateway arrival is a necessary check. The scheduler must
            # also use the known downstream service bound before issuing a grant.
            if gateway_ingress_ns(frame, grant.tile) >= notice.deadline_upper_ns:
                raise ValueError("named recovery has no remaining end-to-end time")
        seen_tiles.add(grant.tile)
        seen_messages.add(grant.mid)


def run_frame(frame: int, events: Sequence[RadioEvent], grants: Sequence[DirectedGrant],
              wireless_seed: int, recovery_notices: Sequence[RecoveryNotice] = ()) -> FrameResult:
    """Evaluate a frozen allocation and the events due at this frame's four CGs.

    Neither the private event list nor undecoded Attempt identities are a BS
    observation. No identity report is generated by anonymous collision/SINR
    failure. The caller handles eligibility, TSN, and later decisions.
    """
    if frame < 0:
        raise ValueError("frame must be nonnegative")
    _validate_grants(frame, grants, recovery_notices)
    grants_by_tile = {grant.tile: grant for grant in grants}
    visible_ns = frame * FRAME_NS + OBSERVATION_OFFSET_NS
    events_by_slot = defaultdict(list)
    for event in events:
        event_frame, slot = access_frame_slot(event.ready_ns)
        if event_frame != frame or event.payload_bytes != 40:
            raise ValueError("event belongs to another frame or packet service")
        events_by_slot[slot].append(event)

    attempts = []
    observations = []
    costs = Counter({
        "data_rb_slots": DATA_SLOTS * RBS,
        "directed_grants": len(grants),
        "periodic_grants": sum(g.kind == "periodic" for g in grants),
        "recovery_grants": sum(g.kind == "recovery" for g in grants),
        "open_gf_rb_slots": DATA_SLOTS * RBS - len(grants),
        "gf_attempts": 0,
        "closed_pool_events": 0,
        "gf_occupied_rb_slots": 0,
        "extra_replicas": 0,
        "signaling_slots": 3,
        "guard_slots": 1,
        "frame_configurations": 1,
        "group_summary_reports": 1,
        "directed_result_entries": len(grants),
    })
    for slot in range(DATA_SLOTS):
        open_rbs = [rb for rb in range(RBS) if slot * RBS + rb not in grants_by_tile]
        choices = defaultdict(list)
        for event in events_by_slot[slot]:
            if not open_rbs:
                costs["closed_pool_events"] += 1
                attempts.append(Attempt(event.mid, event.ue, "event", slot, None,
                                        None, False, "pool_closed", None, None))
                continue
            rb, signature = _contention_choice(event, wireless_seed, frame, slot, open_rbs)
            choices[(rb, signature)].append(event)
            costs["gf_attempts"] += 1

        singleton_count = sum(len(group) == 1 for group in choices.values())
        decoded_count = 0
        for rb in range(RBS):
            tile = slot * RBS + rb
            if tile in grants_by_tile:
                grant = grants_by_tile[tile]
                success = directed_would_decode(grant.ue, frame, tile, wireless_seed)
                attempts.append(Attempt(grant.mid, grant.ue, grant.kind, slot, rb,
                                        None, success, "decoded" if success else "sinr",
                                        gateway_ingress_ns(frame, tile) if success else None,
                                        visible_ns))
                continue
            rb_events = []
            singleton_ctus = []
            collision_ctus = []
            for local_signature in range(SIGNATURES_PER_TILE):
                signature = SIGNATURES_PER_TILE * slot + local_signature
                group = choices.get((rb, signature), ())
                if not group:
                    continue
                powers = [(event.mid, _received_power(wireless_seed, event.ue, frame, slot, rb))
                          for event in group]
                if len(group) == 1:
                    singleton_ctus.append({"ctu_id": signature, "device_id": powers[0][0],
                                           "received_power": powers[0][1]})
                else:
                    collision_ctus.append({"ctu_id": signature, "device_powers": powers})
                rb_events.extend((event, signature, len(group) > 1) for event in group)
            if not rb_events:
                continue
            costs["gf_occupied_rb_slots"] += 1
            decoded, _ = _SIC.decode_rb_level(rb, singleton_ctus, collision_ctus)
            decoded_set = set(decoded)
            decoded_count += len(decoded_set)
            for event, signature, collided in rb_events:
                success = event.mid in decoded_set
                reason = "decoded" if success else ("collision" if collided else "sinr")
                attempts.append(Attempt(event.mid, event.ue, "event", slot, rb, signature,
                                        success, reason,
                                        gateway_ingress_ns(frame, tile) if success else None,
                                        visible_ns))
        opened = len(open_rbs) * SIGNATURES_PER_TILE
        observations.append(GroupObservation(slot, opened, opened - len(choices),
                                             singleton_count, len(choices) - singleton_count,
                                             decoded_count, visible_ns))
    costs["occupied_rb_slots"] = len(grants) + costs["gf_occupied_rb_slots"]
    return FrameResult(tuple(attempts), tuple(observations), dict(costs))
