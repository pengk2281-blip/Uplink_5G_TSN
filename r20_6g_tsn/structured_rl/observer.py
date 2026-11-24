"""Capability-separated public observer. No simulator/trace/receiver reference."""
from dataclasses import dataclass, replace
from fractions import Fraction as F
from .contracts import tick, load_settings


@dataclass(frozen=True)
class PublicPacket:
    packet_id: str
    flow_id: str
    generation: int
    deadline: int
    ready: int
    payload: int = 20
    attempts: int = 0
    acknowledged: bool = False
    feedback_pending: bool = False
    predicted_delivery: int | None = None
    route: str = 'radio'
    def __post_init__(self):
        for v in (self.generation, self.deadline, self.ready): tick(v)
        if self.deadline <= self.generation or type(self.attempts) is not int or self.attempts < 0:
            raise ValueError('invalid public packet')
        if self.route not in ('radio','gateway'):raise ValueError('invalid current ingress route')


@dataclass(frozen=True)
class Outcome:
    packet_id: str
    deadline: int
    miss: int


@dataclass(frozen=True)
class ReleasedReport:
    flow_id: str
    start: int
    end: int
    release: int
    unavailable_ticks: int
    outcomes: tuple
    first_missed_deadline: int | None
    last_timely_delivery: int | None


@dataclass(frozen=True)
class FlowView:
    contract: object
    Z: F
    Y: F | None
    watermark: int
    first_missed_deadline: int | None
    last_timely_delivery: int | None
    pending_intervals: int
    time_opportunity_safe: bool
    N: int
    M: int
    U: int
    ewma: F


@dataclass(frozen=True)
class Observation:
    tick: int
    flows: tuple
    packets: tuple
    candidate_ids: tuple
    cqf_phase_ticks: int
    local_queue_count: int
    def __post_init__(self):
        tick(self.tick)
        if any(p.generation > self.tick for p in self.packets):
            raise ValueError('future packet in observation')
        for v in self.flows:
            if v.watermark > self.tick or v.Z < 0 or (v.Y is not None and v.Y < 0):
                raise ValueError('future watermark/negative debt')
            if v.contract.has_time != (v.Y is not None):
                raise ValueError('absent time debt must use an explicit mask')
            if any(t is not None and t > v.watermark for t in (v.first_missed_deadline, v.last_timely_delivery)):
                raise ValueError('unreported receiver state in observation')


class CausalObserver:
    def __init__(self, contracts, model, settings=None):
        self.settings = settings or load_settings()
        self.contracts = {c.flow_id: c for c in contracts}
        if len(self.contracts) != len(contracts):
            raise ValueError('unique flow IDs required')
        self.model = model  # immutable public calendar and physical constants only
        self.packets = {}
        self._flows = {i: dict(Z=F(0), Y=F(0) if c.has_time else None,
                              watermark=0, first=None, last=None, N=0, M=0, U=0, ewma=F(0))
                       for i, c in self.contracts.items()}
        self._settled = set()
        self.cost_ledger = []
        self.report_log = []

    def register_generated(self, packet, now):
        tick(now)
        if packet.generation > now or packet.packet_id in self.packets:
            raise ValueError('future generation or duplicate packet')
        if packet.flow_id not in self.contracts:
            raise ValueError('unknown business contract')
        self.packets[packet.packet_id] = packet

    def accept_released(self, report, now):
        """An immutable, already released payload is the ONLY receiver input."""
        tick(now)
        for v in (report.start, report.end, report.release, report.unavailable_ticks):
            tick(v)
        c = self.contracts[report.flow_id]
        f = self._flows[report.flow_id]
        if report.release > now or report.release != report.end + self.settings['receiver_delay_ticks']:
            raise ValueError('report not released / invalid delay')
        if report.start != f['watermark'] or report.end - report.start != self.settings['receiver_cycle_ticks']:
            raise ValueError('noncanonical or duplicate report interval')
        if report.unavailable_ticks > report.end-report.start or (not c.has_time and report.unavailable_ticks):
            raise ValueError('invalid time channel')
        batches = {}
        # Validate the WHOLE payload before mutating any state.
        ids = set()
        for x in report.outcomes:
            if x.packet_id in ids or x.packet_id in self._settled or x.packet_id not in self.packets:
                raise ValueError('unknown/duplicate outcome')
            p = self.packets[x.packet_id]
            if (p.flow_id != c.flow_id or x.deadline != p.deadline or
                    not report.start < x.deadline <= report.end or type(x.miss) is not int or x.miss not in (0, 1)):
                raise ValueError('future/malformed deadline outcome')
            ids.add(x.packet_id)
            nn, mm = batches.get(x.deadline, (0, 0))
            batches[x.deadline] = (nn+1, mm+x.miss)
        for v in (report.first_missed_deadline, report.last_timely_delivery):
            if v is not None and (type(v) is not int or v < 0 or v > report.end):
                raise ValueError('future receiver status')
        avg = F(0)
        for d, (nn, mm) in sorted(batches.items()):
            g = mm-c.epsilon*nn
            f['Z'] = max(F(0), f['Z']+g)
            f['N'] += nn; f['M'] += mm; avg += g
            # Batch mean avoids ID-order artifacts for simultaneous packets.
            f['ewma'] = (f['ewma']+F(mm, nn))/2
        self._settled.update(ids)
        time_cost = None
        if c.has_time:
            time_cost = F(report.unavailable_ticks)-c.eta_time*(report.end-report.start)
            f['Y'] = max(F(0), f['Y']+time_cost)
        f.update(watermark=report.end, first=report.first_missed_deadline,
                 last=report.last_timely_delivery, U=f['U']+report.unavailable_ticks)
        self.cost_ledger.append(dict(flow_id=c.flow_id, release_tick=report.release,
            measurement_interval=(report.start, report.end), packet_ids=tuple(sorted(ids)),
            average_channel=avg, time_channel=time_cost, time_channel_mask=c.has_time))
        self.report_log.append(report)

    def refresh(self, context):
        """Reconstruct attempted/feedback state only from the scheduler contract."""
        now = tick(context.tick)
        served = {}
        for pid, s, opid in context.service_history:
            if s > now or pid not in self.packets:
                raise ValueError('future/unknown service history')
            served.setdefault(pid, []).append(s)
        feedback = {}
        for x in context.feedback_history:
            if x.tick > now or x.packet_id not in self.packets:
                raise ValueError('unreleased feedback')
            feedback[x.packet_id] = x
        current = {p.packet_id: p for p in context.candidates}
        active = []; all_current = []
        for pid, p in sorted(self.packets.items()):
            attempts = len(served.get(pid, ()))
            x = feedback.get(pid)
            pending = attempts > (x.attempt if x else 0)
            good = bool(x and x.success)
            ready = p.ready
            if x and not x.success:
                ready = x.tick+self.model.preparation_ticks
            if pid in current:
                q = current[pid]
                if q.attempt_count != attempts:
                    raise ValueError('public attempt histories disagree')
                ready = q.ready_tick
            predicted = None
            if good:
                op = next((op for op in self.model.opportunities(served[pid][-1])
                           if op.start_tick == served[pid][-1]), None)
                predicted = self.model.optimistic_delivery(op.end_tick)
            q = replace(p, attempts=attempts, ready=ready, acknowledged=good,
                        feedback_pending=pending, predicted_delivery=predicted)
            all_current.append(q)
            if p.deadline >= now: active.append(q)
        views = []
        for i, c in sorted(self.contracts.items()):
            f = self._flows[i]; wm = f['watermark']
            # Potential unreported receiver transitions, NOT a hidden true-state query.
            uncertain = any(p.flow_id == i and wm < p.deadline <= now and
                            p.packet_id not in self._settled for p in self.packets.values())
            uncertain |= any(p.flow_id==i and p.route=='gateway' and p.packet_id not in self._settled
                             for p in self.packets.values())
            uncertain |= any(p.flow_id == i and p.predicted_delivery is not None and
                             wm < p.predicted_delivery <= now for p in all_current)
            # A pending TB could already have delivered before its feedback; infer
            # only possible transitions from public TX timestamps, never outcomes.
            for p in all_current:
                if p.flow_id == i and p.feedback_pending and p.packet_id in served:
                    op = next(op for op in self.model.opportunities(served[p.packet_id][-1])
                              if op.start_tick == served[p.packet_id][-1])
                    d = self.model.optimistic_delivery(op.end_tick)
                    uncertain |= wm < d <= now and d <= p.deadline
            pending_count = max(0, now//self.settings['receiver_cycle_ticks']-wm//self.settings['receiver_cycle_ticks'])
            views.append(FlowView(c, f['Z'], f['Y'], wm, f['first'], f['last'],
                                  pending_count, not uncertain, f['N'], f['M'], f['U'], f['ewma']))
        return Observation(now, tuple(views), tuple(active), tuple(current),
                           self.model.cqf_phase_ticks, context.local_queue_packets)

    def take_costs(self, cursor):
        """Exactly-once caller cursor; vector channels remain separate."""
        if type(cursor) is not int or not 0 <= cursor <= len(self.cost_ledger):
            raise ValueError('invalid settlement cursor')
        return tuple(self.cost_ledger[cursor:]), len(self.cost_ledger)
