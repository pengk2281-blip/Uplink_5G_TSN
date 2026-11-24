"""Load a portable trace; outcomes keyed by packet/attempt, not decision order."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from ..model.traffic import PacketSpec

DEFAULT_TRACE = Path(__file__).with_name('stage5_deterministic.json')


@dataclass(frozen=True)
class Scenario:
    name: str
    scope: str
    packets: tuple[PacketSpec, ...]
    outcomes: tuple[tuple[str, tuple[bool, ...]], ...]
    gateway_entries: tuple[tuple[str, int], ...] = ()

    def outcome_mapping(self):
        return dict(self.outcomes)


def load_scenarios(config, path=DEFAULT_TRACE):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if (data['profile_sha256'] != config.profile_sha256 or data['ticks_per_ms'] != config.ticks_per_ms
            or data['sampling'] != 'explicit_deterministic_packet_attempt_outcomes'):
        raise ValueError('trace must bind current verified profile and integer timebase')
    scenarios = []
    for item in data['scenarios']:
        if type(item['name']) is not str or not re.fullmatch(r'[A-Za-z0-9_]+', item['name']):
            raise ValueError('scenario name must be a safe portable file identifier')
        packets = tuple(PacketSpec(**p) for p in item['packets'])
        ids = {p.packet_id for p in packets}
        if len(ids) != len(packets):
            raise ValueError('trace packet IDs must be unique')
        entries = item.get('gateway_entries', {})
        outcomes = item.get('outcomes', {})
        if entries:
            if set(entries) != ids or outcomes:
                raise ValueError('gateway-only cases cannot be represented as radio cases')
            if any(type(t) is not int or t < p.generation_tick
                   for p in packets for t in [entries[p.packet_id]]):
                raise ValueError('invalid gateway entry tick')
        elif set(outcomes) != ids:
            raise ValueError('every radio packet needs an explicit outcome branch')
        if any(type(seq) is not list or len(seq) != config.max_attempts
               or any(type(x) is not bool for x in seq) for seq in outcomes.values()):
            raise ValueError('outcome branches require exactly max_attempts Boolean values')
        scenarios.append(Scenario(item['name'], item['scope'], packets,
                          tuple((pid, tuple(seq)) for pid, seq in sorted(outcomes.items())),
                          tuple(sorted(entries.items()))))
    if len({s.name for s in scenarios}) != len(scenarios):
        raise ValueError('scenario names must be unique')
    return tuple(scenarios), hashlib.sha256(raw).hexdigest()
