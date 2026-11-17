"""Explicit FDRS paper reimplementation contract; no author-model claim.

Integer CQF slots, flow features and local allocated occupancy are policy data.
Matrix A follows printed Eq.3, B follows its tau+m textual interpretation.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import hashlib
from .fdrs import QueueMatrix

CONFIG_PATH = Path(__file__).with_name('fdrs_reimplementation.json')


def load_contract():
    data = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
    data['_contract_sha256'] = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
    return data


@dataclass(frozen=True)
class GatewayContext:
    tick: int
    packet_id: str
    generation_tick: int
    deadline_tick: int
    payload_bytes: int
    attempt_count: int
    cycle_ticks: int
    legal_latest_offset: int
    scope: str


@dataclass(frozen=True)
class GatewayDecision:
    packet_id: str
    injection_offset: int


class LocalAllocatedWindow:
    """Only own decoded-flow reservations, never actual CQF or future outcomes."""
    def __init__(self, *, horizon, interpretation):
        self.horizon = horizon
        self.convention = {'interpretation_A': 'literal_equation_3',
                           'interpretation_B': 'semantic_tau_plus_m_adapter'}[interpretation]
        self.matrix = QueueMatrix(('e0',), horizon, ((0,) * horizon,))

    def move_to(self, slot):
        if type(slot) is not int or slot < self.matrix.tick_index:
            raise ValueError('local allocated window cannot move backwards')
        while self.matrix.tick_index < slot:
            self.matrix = self.matrix.advance(((0,) * self.horizon,), convention=self.convention)

    def reserve(self, offset):
        if type(offset) is not int or not 0 <= offset < self.horizon:
            raise ValueError('reservation outside matrix')
        # First wired service is the strict NEXT boundary after release. The
        # paper's Omega path is mapped to that service column, not offset alone.
        column = offset + 1
        if column >= self.horizon:
            raise ValueError('service column outside matrix')
        self.matrix = self.matrix.reserve_observed((('e0', column),), size_units=1,
                                                   observed_tick_index=self.matrix.tick_index)
        return self.matrix.rows[0][column] > 1

    def observation(self, context):
        """Eq6 one-link route, size, deadline, repetition and own Q, normalized.

        Fixed payload has one abstract size unit; other lengths are not silently
        given the same units. Sampling diagnostic 2ms deadlines uses registered
        configured horizon, not future arrival contents. No added AoS/reward.
        """
        if context.payload_bytes != 20:
            raise ValueError('paper length mapping only defined for frozen 20-byte payload')
        self.move_to(context.tick // context.cycle_ticks)
        return (1.0, 1.0, (context.deadline_tick-context.generation_tick)
                / (self.horizon*context.cycle_ticks), max(0, context.attempt_count-1),
                *self.matrix.rows[0])
