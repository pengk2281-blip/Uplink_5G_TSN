"""FIFO sanity policy; stable identity tie-break, no retry bonus."""
from .base_scheduler import choose


class FIFO:
    name = 'FIFO'
    complexity = 'O(n) time, O(1) auxiliary space per selection'

    def select(self, context):
        candidate = min(context.candidates, key=lambda p: (p.generation_tick, p.packet_id), default=None)
        return choose(context, candidate, 'generation_tick,packet_id')
