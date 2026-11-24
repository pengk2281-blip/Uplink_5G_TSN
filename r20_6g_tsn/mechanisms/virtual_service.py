"""Causal packet-level shadow CQF and separate per-flow proxy violation debt."""
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class KnownPacket:
    packet_id: str
    flow_id: str
    generation_tick: int
    deadline_tick: int
    payload_bytes: int


@dataclass(frozen=True)
class CausalSnapshot:
    tick: int
    packets: tuple
    feedback: tuple


def local_snapshot(environment):
    """Publisher of G1-authorized generated-local data, never actual delivery.

    Access only generated _local IDs (not all future specs), returned feedback,
    and current clock. Private CQF/packet state/outcomes/metrics are not read.
    """
    sim=environment._sim
    packets=[]
    for pid in sorted(sim._local):
        spec=sim._specs[pid]
        if spec.generation_tick > sim.now:
            raise ValueError('future local generation')
        packets.append(KnownPacket(pid,spec.flow_id,spec.generation_tick,
            spec.generation_tick+spec.deadline_duration_ticks,spec.payload_bytes))
    return CausalSnapshot(sim.now,tuple(packets),tuple(sim._feedback))


class VirtualService:
    def __init__(self, config, *, epsilon='0.1', weight='1', service_coefficient='1', initial='0'):
        self.config=config
        self.epsilon=Fraction(str(epsilon));self.weight=Fraction(str(weight))
        self.service_coefficient=Fraction(str(service_coefficient));self.initial=Fraction(str(initial))
        if not 0 <= self.epsilon <= 1 or self.weight <= 0 or self.service_coefficient <= 0 or self.initial < 0:
            raise ValueError('invalid VQ coefficients')
        if self.service_coefficient*self.epsilon > 1:
            raise ValueError('effective violation target cannot exceed one')
        self.reset()

    def reset(self):
        self.clock=0;self.known={};self.reports={};self.debts={}
        self.settled=set();self.settlements=[];self.trajectory=[]
        self.last_pressure=Fraction(0)

    def boundary(self,entry):
        c=self.config
        return c.cqf_phase_ticks+((entry-c.cqf_phase_ticks)//c.cqf_cycle_ticks+1)*c.cqf_cycle_ticks

    def predictions(self,tick):
        confirmed={}
        for report in sorted(self.reports.values(),key=lambda r:(r.tick,r.packet_id,r.attempt)):
            if report.tick <= tick and report.success and report.packet_id not in confirmed:
                entry=report.tick-self.config.feedback_ticks+self.config.forwarding_ticks
                confirmed[report.packet_id]=(entry,self.boundary(entry))
        result={};batch_counts={}
        for pid,(entry,boundary) in sorted(confirmed.items(),key=lambda x:(x[1][0],x[0])):
            spec=self.known[pid]
            occupied=batch_counts.get(boundary,0)
            rejected=occupied >= self.config.cqf_buffer_packets or (spec.payload_bytes+self.config.wire_overhead_bytes)*8>self.config.cqf_cycle_bits
            if not rejected:batch_counts[boundary]=occupied+1
            result[pid]={'entry':entry,'service':boundary,'delivery':None if rejected else boundary+self.config.cqf_cycle_ticks,
                         'predicted_rejection':rejected}
        return result

    def advance(self, snapshot):
        if type(snapshot.tick) is not int or snapshot.tick < self.clock:
            raise ValueError('integer causal nondecreasing clock required')
        for p in snapshot.packets:
            if (type(p.generation_tick) is not int or type(p.deadline_tick) is not int
                    or p.generation_tick < 0 or p.generation_tick > snapshot.tick or p.deadline_tick <= p.generation_tick):
                raise ValueError('invalid/future known packet')
            if p.packet_id in self.known and self.known[p.packet_id]!=p:
                raise ValueError('local packet identity changed')
            self.known[p.packet_id]=p
            self.debts.setdefault(p.flow_id,self.initial)
        for r in snapshot.feedback:
            if (type(r.tick) is not int or r.tick > snapshot.tick or r.packet_id not in self.known
                    or type(r.attempt) is not int or not 1 <= r.attempt <= self.config.max_attempts
                    or type(r.success) is not bool or r.tick < self.known[r.packet_id].generation_tick):
                raise ValueError('future or unidentified feedback')
            key=(r.packet_id,r.attempt)
            if key in self.reports and self.reports[key]!=r:
                raise ValueError('feedback identity changed')
            self.reports[key]=r
        self.last_pressure=Fraction(0)
        deadlines=sorted({p.deadline_tick for p in self.known.values()
            if p.deadline_tick<=snapshot.tick and p.packet_id not in self.settled})
        for deadline in deadlines:
            prediction=self.predictions(deadline) # no use of reports after d
            flows=sorted({p.flow_id for p in self.known.values() if p.deadline_tick==deadline and p.packet_id not in self.settled})
            for flow in flows:
                batch=[p for p in self.known.values() if p.deadline_tick==deadline and p.flow_id==flow and p.packet_id not in self.settled]
                misses=[];unconfirmed=[]
                for p in batch:
                    item=prediction.get(p.packet_id)
                    if item is None:unconfirmed.append(p.packet_id)
                    if item is None or item['delivery'] is None or item['delivery']>deadline:misses.append(p.packet_id)
                before=self.debts[flow]
                delta=self.weight*(len(misses)-self.service_coefficient*self.epsilon*len(batch))
                after=max(Fraction(0),before+delta)
                pressure=before*delta
                self.debts[flow]=after;self.last_pressure+=pressure
                self.settled.update(p.packet_id for p in batch)
                self.settlements.append({'deadline_tick':deadline,'reported_at_tick':snapshot.tick,'flow_id':flow,
                    'packet_ids':sorted(p.packet_id for p in batch),'proxy_miss_ids':sorted(misses),
                    'unconfirmed_ids':sorted(unconfirmed),'N':len(batch),'M':len(misses),
                    'Z_before':str(before),'Z_after':str(after),'delta':str(delta),'pressure':str(pressure)})
        self.clock=snapshot.tick
        prediction=self.predictions(snapshot.tick)
        backlog=sum(p['delivery'] is not None and p['delivery']>snapshot.tick for p in prediction.values())
        self.trajectory.append({'tick':snapshot.tick,'R':backlog,'Z':{f:str(z) for f,z in self.debts.items()},
            'settled_packets':len(self.settled),'proxy_misses':sum(s['M'] for s in self.settlements),
            'cumulative_proxy_violation_fraction':[sum(s['M'] for s in self.settlements),len(self.settled)],
            'pressure_increment':str(self.last_pressure)})
        return self.last_pressure

    def candidate_features(self, context):
        c=self.config
        maximum=max(self.debts.values(),default=Fraction(0))
        values=[self.trajectory[-1]['R']/4,float(maximum/(1+maximum))]
        for p in context.candidates if context is not None else ():
            debt=self.debts.get(p.flow_id,self.initial)
            last_gate=c.cqf_phase_ticks+((p.deadline_tick-c.cqf_cycle_ticks-c.cqf_phase_ticks)//c.cqf_cycle_ticks)*c.cqf_cycle_ticks
            latest=last_gate-1
            entry=context.end_tick+c.decode_ticks+c.forwarding_ticks
            ready=context.end_tick+c.decode_ticks+c.feedback_ticks+c.preparation_ticks
            n=ready//c.calendar_period_ticks
            spans=[((n+i)*c.calendar_period_ticks+w.start_tick,(n+i)*c.calendar_period_ticks+w.end_tick)
                   for i in (0,1) for w in c.windows]
            _,end=min((a,b) for a,b in spans if a>=ready)
            possible=self.boundary(end+c.decode_ticks+c.forwarding_ticks)+c.cqf_cycle_ticks<=p.deadline_tick
            retry=possible and p.attempt_count+1<c.max_attempts
            values.extend((float(debt/(1+debt)),(latest-entry)/c.deadline_ticks,float(retry)))
        count=len(context.candidates) if context is not None else 0
        values.extend([0.0]*3*(4-count))
        return tuple(values)
