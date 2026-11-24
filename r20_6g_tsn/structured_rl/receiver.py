"""Receiver-side measurement only. Never supplied to actor or scheduler."""
from .contracts import tick, load_settings
from .observer import Outcome, ReleasedReport


class ReceiverMonitor:
    def __init__(self, contracts, settings=None):
        self.settings = settings or load_settings()
        self.contracts = {c.flow_id: c for c in contracts}
        self.state = {c.flow_id: dict(cursor=0, first=None, last=None, interval_U=0,
                                     total_U=0, outcomes=[]) for c in contracts}
        self.packets = {}; self.deliveries = {}; self.deadlines = set(); self.watermark = 0

    def register(self, packet):
        self.packets[packet.packet_id] = packet

    def advance(self, flow, now):
        tick(now); s = self.state[flow]; c = self.contracts[flow]
        if now < s['cursor']:
            raise ValueError('receiver clock regressed')
        down = 0 if not c.has_time or s['first'] is None else max(0, now-max(s['cursor'], s['first']+c.survival_ticks+1))
        s['interval_U'] += down; s['total_U'] += down; s['cursor'] = now

    def delivered(self, pid, now):
        p = self.packets[pid]; self.advance(p.flow_id, now); self.deliveries[pid] = now
        # Late delivery is delivered, but does NOT restore the fresh service contract.
        if now <= p.deadline:
            self.state[p.flow_id].update(first=None, last=now)

    def deadline(self, pid, now):
        p = self.packets[pid]
        if pid in self.deadlines or now != p.deadline:
            raise ValueError('duplicate/mistimed deadline accounting')
        self.advance(p.flow_id, now)
        m = int(pid not in self.deliveries or self.deliveries[pid] > now)
        s = self.state[p.flow_id]; s['outcomes'].append(Outcome(pid, now, m)); self.deadlines.add(pid)
        if m and s['first'] is None:
            s['first'] = now

    def measure(self, right):
        if right-self.watermark != self.settings['receiver_cycle_ticks']:
            raise ValueError('canonical measurement clock required')
        frames = []
        for i in sorted(self.contracts):
            self.advance(i, right); s = self.state[i]
            frames.append(ReleasedReport(i, self.watermark, right,
                right+self.settings['receiver_delay_ticks'], s['interval_U'],
                tuple(s['outcomes']), s['first'], s['last']))
            s['interval_U'] = 0; s['outcomes'] = []
        self.watermark = right
        return tuple(frames)
