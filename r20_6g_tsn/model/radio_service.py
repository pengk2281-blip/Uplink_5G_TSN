"""Deterministic outcome replay: only decode events consume outcome entries.

The configured iid p is metadata for the frozen link abstraction. Deterministic
traces do not estimate p, draw randomness, model soft combining or expose future
decode results to admission. Random sampling is deliberately deferred.
"""


class DeterministicOutcomes:
    def __init__(self, outcomes):
        self._outcomes = {}
        self.consumed = {}
        for packet_id, sequence in outcomes.items():
            sequence = tuple(sequence)
            if not sequence or any(type(v) is not bool for v in sequence):
                raise ValueError('outcomes must be nonempty booleans: True=success')
            self._outcomes[packet_id] = sequence

    def decode(self, packet_id, attempt_number):
        if attempt_number != self.consumed.get(packet_id, 0) + 1:
            raise ValueError('decode attempts must be consumed exactly once in order')
        if packet_id not in self._outcomes or attempt_number > len(self._outcomes[packet_id]):
            raise ValueError('deterministic outcome missing for actual attempt')
        self.consumed[packet_id] = attempt_number
        return self._outcomes[packet_id][attempt_number - 1]

    def contains(self, packet_id):
        return packet_id in self._outcomes
