"""UL-only policy contract. All observations are immutable, causal values."""
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Candidate:
    packet_id: str
    flow_id: str
    ue_id: str
    generation_tick: int
    deadline_tick: int
    ready_tick: int
    attempt_count: int
    pdu_bits: int


@dataclass(frozen=True)
class FeedbackObservation:
    packet_id: str
    tick: int
    attempt: int
    success: bool


@dataclass(frozen=True)
class Context:
    tick: int
    opportunity_id: str
    end_tick: int
    rb_indices: tuple[int, ...]
    budget_bits: int
    candidates: tuple[Candidate, ...]
    feedback_history: tuple[FeedbackObservation, ...]
    local_queue_packets: int
    service_history: tuple[tuple[str, int, str], ...]


@dataclass(frozen=True)
class Decision:
    packet_ids: tuple[str, ...]
    opportunity_id: str
    rb_indices: tuple[int, ...]
    metadata: tuple[tuple[str, str], ...] = ()


class Scheduler(Protocol):
    name: str
    complexity: str

    def select(self, context: Context) -> Decision: ...


def choose(context, candidate, rule):
    return Decision(() if candidate is None else (candidate.packet_id,),
                    context.opportunity_id, context.rb_indices, (("rule", rule),))
