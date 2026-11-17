"""Whole-TB grants and half-open radio reservations, independent of policy."""
from dataclasses import dataclass
from .timebase import integer_tick


@dataclass(frozen=True)
class Opportunity:
    opportunity_id: str
    start_tick: int
    end_tick: int
    rb_indices: tuple
    symbols: int
    budget_bits: int
    cell_id: str = 'cell0'

    def __post_init__(self):
        integer_tick(self.start_tick)
        integer_tick(self.end_tick)
        if self.end_tick <= self.start_tick or not self.opportunity_id:
            raise ValueError('invalid opportunity interval/id')
        if not self.rb_indices or len(set(self.rb_indices)) != len(self.rb_indices):
            raise ValueError('nonempty unique RBs required')
        if any(type(v) is not int or v < 0 for v in self.rb_indices):
            raise ValueError('invalid RB index')
        if type(self.symbols) is not int or self.symbols <= 0:
            raise ValueError('positive symbol count required')
        integer_tick(self.budget_bits)


@dataclass(frozen=True)
class Reservation:
    packet_id: str
    ue_id: str
    opportunity: Opportunity
    pdu_bits: int


class ResourceBook:
    def __init__(self):
        self.reservations = []

    def admit(self, opportunity, packet_id, ue_id, pdu_bits):
        integer_tick(pdu_bits)
        if pdu_bits == 0 or pdu_bits > opportunity.budget_bits:
            return 'radio_capacity_insufficient'
        for old in self.reservations:
            other = old.opportunity
            overlap = max(opportunity.start_tick, other.start_tick) < min(opportunity.end_tick, other.end_tick)
            if not overlap or opportunity.cell_id != other.cell_id:
                continue
            if old.ue_id == ue_id:
                return 'same_UE_overlap'
            if set(opportunity.rb_indices).intersection(other.rb_indices):
                return 'shared_RB_overlap'
        self.reservations.append(Reservation(packet_id, ue_id, opportunity, pdu_bits))
        return None
