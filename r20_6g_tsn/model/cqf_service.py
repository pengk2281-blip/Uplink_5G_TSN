"""Strict-next-boundary, two rotating one-packet buffers and cycle accounting."""
from .timebase import integer_tick


class CQFService:
    def __init__(self, config):
        self.config = config
        self.collecting = {}
        self.active = {}
        self.accepted_ids = set()
        self.peak_buffer_packets = 0

    def enqueue(self, packet_id, tick, wire_bits):
        integer_tick(tick)
        integer_tick(wire_bits)
        if packet_id in self.accepted_ids:
            return {'duplicate': True}
        if wire_bits <= 0 or wire_bits > self.config.cqf_cycle_bits:
            return {'rejected': 'cqf_link_capacity_insufficient'}
        boundary = self.config.cqf_boundary(tick)
        batch = (boundary - self.config.cqf_phase_ticks) // self.config.cqf_cycle_ticks
        buffer_index = batch % 2
        # The previous use of this rotating buffer must have completed first.
        if any(k % 2 == buffer_index for k in self.active):
            raise RuntimeError('CQF rotating buffer reused before completion')
        queue = self.collecting.setdefault(batch, [])
        if len(queue) >= self.config.cqf_buffer_packets:
            return {'rejected': 'cqf_buffer_overflow'}
        queue.append((packet_id, wire_bits, tick))
        self.accepted_ids.add(packet_id)
        self.peak_buffer_packets = max(self.peak_buffer_packets, len(queue))
        return {'boundary_tick': boundary, 'batch': batch, 'buffer_index': buffer_index}

    def gate(self, tick):
        integer_tick(tick)
        offset = tick - self.config.cqf_phase_ticks
        if offset % self.config.cqf_cycle_ticks:
            raise ValueError('gate is not on CQF boundary')
        batch = offset // self.config.cqf_cycle_ticks
        queue = self.collecting.pop(batch, [])
        if len(queue) > self.config.cqf_gate_packets or sum(x[1] for x in queue) > self.config.cqf_cycle_bits:
            raise RuntimeError('admission broke CQF gate/link invariant')
        if any(entry_tick >= tick for _, _, entry_tick in queue):
            raise RuntimeError('CQF batch must be frozen before same-tick arrivals')
        if queue:
            self.active[batch] = tuple(x[0] for x in queue)
        return batch, tuple(x[0] for x in queue)

    def complete(self, batch, packet_id):
        if packet_id not in self.active.get(batch, ()):
            raise ValueError('CQF completion without active batch membership')
        remaining = tuple(p for p in self.active[batch] if p != packet_id)
        if remaining:
            self.active[batch] = remaining
        else:
            del self.active[batch]
