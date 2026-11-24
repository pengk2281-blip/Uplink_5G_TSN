"""Causal public observations and endpoint accounting on the isolated JF calendar."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import inf, log10, sqrt

from . import jf_industrial_mixed_access_v1 as air
from .jf_industrial_mixed_flow_v1 import cqf_settle
from .jf_periodic_protection_cost_v1 import CostResult, simulate_cost


@dataclass
class CoveredResult(CostResult):
    coverage: dict


class PublicHistory:
    """Simulate just the anonymized feedback that follows each committed frame."""

    def __init__(self, workload, radio_seed):
        self._radio_seed = radio_seed
        self._next_frame = 0
        self._events = defaultdict(list)
        for message in workload:
            if message.kind == "event":
                frame, slot = air.access_frame_slot(message.ready_ns)
                self._events[frame].append((slot, message))

    def after_frame(self, frame, calendar_entry, next_freeze_ns):
        """Return open-group results for the next decision; a protected group is unknown."""
        if frame != self._next_frame:
            raise ValueError("Feedback must follow the consecutive committed prefix")
        actual_freeze = frame * air.FRAME_NS + air.FREEZE_OFFSET_NS
        visible = frame * air.FRAME_NS + air.OBSERVATION_OFFSET_NS
        if next_freeze_ns != actual_freeze or visible >= next_freeze_ns:
            raise ValueError("Feedback is not available at the specified next freeze")
        closed = {tile // air.RBS for tile in calendar_entry}
        # Isolation prevents transmissions in closed groups. Dedicated grants in
        # those groups cannot affect SIC or observations on an open group.
        senders = [msg for slot, msg in self._events.pop(frame, ()) if slot not in closed]
        stats = air.run_frame(frame, senders, (), self._radio_seed).stats
        self._next_frame += 1
        return tuple(None if stat.slot in closed else stat for stat in stats)


def _coverage_margin(radio_seed, ue, frame, tile):
    # Same per-opportunity fading and pessimistic 10 x 10 m diagonal used by
    # tools.account_jf_periodic_protection.coverage_check.
    slot, rb = divmod(tile, air.RBS)
    fading = air._received_power(radio_seed, ue, frame, slot, rb) / air._mean_power(radio_seed, ue)
    mean_power = air._PARAMS.transmit_power_mw * air._CHANNEL.calculate_path_loss(sqrt(200) / 1000)
    threshold = air._PARAMS.sinr_threshold_linear * air._PARAMS.noise_power_mw
    return mean_power * fading / threshold


def evaluate_arm(workload, radio_seed, calendar):
    """Fully settle one calendar using the registered near-field periodic coverage.

    The reference event radio, resource accounting, and both flow endpoints run
    unchanged. A periodic fade below threshold removes that packet from the CQF
    input and the complete port is settled again, including changed serial tails.
    """
    log = [{"frame": frame, "directed": list(grants.items())}
           for frame, grants in enumerate(calendar)]
    result = simulate_cost(workload, radio_seed, log, "reliable_isolated")
    examined = 0
    weakest = inf
    failures = []
    for message in workload:
        if message.kind != "periodic":
            continue
        outcome = result.outcomes[message.mid]
        margin = _coverage_margin(radio_seed, message.ue, outcome["tx_frame"], outcome["tx_tile"])
        examined += 1
        weakest = min(weakest, margin)
        if margin < 1:
            failures.append(message.mid)
            outcome.update(gateway_ns=None, completion_ns=None, timely=False, reason="sinr",
                           first_radio="sinr")
    if failures:
        receipts = cqf_settle((m, result.outcomes[m.mid]["gateway_ns"]) for m in workload
                              if result.outcomes[m.mid]["gateway_ns"] is not None)
        for mid, receipt in receipts.items():
            result.outcomes[mid].update(completion_ns=receipt.completion_ns,
                                        timely=receipt.on_time, reason=receipt.reason)
    coverage = {"examined": examined, "wireless_failures": len(failures),
                "weakest_margin_dB": 10 * log10(weakest) if examined else None,
                "failed_ids": failures}
    return CoveredResult(result.outcomes, result.costs, result.frames, coverage)


def verify_public_history(result, observations):
    """Check online open-group decode counts against independently replayed event receipts."""
    if len(result.frames) != len(observations):
        raise ValueError("Incomplete observation trace")
    decoded = Counter()
    for outcome in result.outcomes.values():
        if outcome["kind"] == "event" and outcome["gateway_ns"] is not None:
            decoded[outcome["tx_frame"], outcome["tx_tile"] // air.RBS] += 1
    for frame, (entry, groups) in enumerate(zip(result.frames, observations)):
        expected_visible = frame * air.FRAME_NS + air.OBSERVATION_OFFSET_NS
        if len(groups) != air.DATA_SLOTS:
            raise ValueError("Missing group observations")
        for slot, stat in enumerate(groups):
            if slot in entry["muted_slots"]:
                if stat is not None:
                    raise ValueError("Exposed protected-group information")
            elif (stat is None or stat.slot != slot or stat.visible_ns != expected_visible
                  or stat.decoded != decoded[frame, slot]):
                raise ValueError("Public feedback differs from the full radio replay")
