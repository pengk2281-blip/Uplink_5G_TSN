"""EDF sanity policy; absolute deadline, then FIFO/identity ties."""
from .base_scheduler import choose


class EDF:
    name = 'EDF'
    complexity = 'O(n) time, O(1) auxiliary space per selection'

    def select(self, context):
        candidate = min(context.candidates,
                        key=lambda p: (p.deadline_tick, p.generation_tick, p.packet_id), default=None)
        return choose(context, candidate, 'deadline_tick,generation_tick,packet_id')
