"""Three page-5 rules, using only detached strict-before UE reports and the common ledger."""
from dataclasses import dataclass, field
from collections import Counter

from r20_6g_tsn.research import kj1_scenario_common_e1_v1 as M
R,S=M.R,M.S
HORIZON=1055*R.MS
METHODS=('UPPER','BSR','SERIAL')


@dataclass
class Demand:
    lo:int=1
    hi:int=998
    first_sr:int=-1
    touched:bool=False
    done:bool=False
    confirmed:int=0
    report_at:int=-1
    report_lo:int=-1
    report_hi:int=-1
    report_offset:int=0
    inflight:set=field(default_factory=set)
    parts:set=field(default_factory=set)


def site(g): return (g.epoch,g.slot,g.symbol,g.rb,g.width)


def estimate(s,method):
    upper=200-s.confirmed
    if method=='BSR' and s.report_at>=0:
        upper=min(upper,s.report_hi-(s.confirmed-s.report_offset))
    return max(0,upper)


def why(s,method):
    if s.first_sr<0 or s.done:return 'inactive'
    if s.report_at<0 and s.inflight:return 'first_in_flight'
    if method=='SERIAL' and s.inflight:return 'wait'
    # After the first report each outstanding full continuation may carry 27 application bytes.
    # The prediction never removes the actual grant from the radio ledger.
    if estimate(s,method)<=27*len(s.inflight):return 'covered'
    return 'needs_service'


class Public(M.PublicState):
    def __init__(self,law,endpoint,horizon=HORIZON):
        super().__init__(law,endpoint,horizon)
        self.demand={};self.live=set();self._menu=();self.stats=Counter()

    def ue(self,u):
        return self.demand.setdefault(u,Demand())

    def observe(self,t,records):
        assert t>=self.tick
        self.tick=t; self.ledger.retire(t)
        self.active=[g for g in self.active if g.interval[1]+R.DECODE>=t]
        for ready,row in records:
            assert ready<t
            u=row['ue']
            if u<4:continue  # protected periodic emitters have no event in this experiment
            s=self.ue(u)
            if row['kind']=='SR':
                if s.first_sr<0:
                    sent=R.span(row['epoch_observed'],*self._cells[(u//2)//12],1)[0]
                    delay=dict(self.law.delays)['E2']
                    # Previous configured SR was two milliseconds earlier. A pure single-event
                    # UE had no earlier grant or suppression before the first request.
                    assert not s.touched
                    s.lo=max(1,(sent-2*R.MS-delay)//R.MS+1)
                    s.hi=min(998,(sent-delay)//R.MS)
                    assert s.lo<=s.hi
                    s.first_sr=ready;self.live.add(u)
                continue
            if row['kind']!='PUSCH':continue
            gid=row['grant_id'];assert gid in s.inflight and gid in self.grants
            s.inflight.remove(gid);self.received.add(gid)
            if row['crc']!='OK' or row.get('duplicate_HARQ'):continue
            prev=s.confirmed
            for h in row.get('rlc',()):
                if h['lcid']!=4:continue
                sig=h['sn'],h['si'],h['offset'],h['data_octets']
                if sig in s.parts:continue
                s.parts.add(sig)
                # The decoded first RLC data contains 2 B PDCP + 1 B SDAP, only once.
                b=h['data_octets']-(3 if h['si'] in (0,1) else 0)
                assert 0<b<=27
                s.confirmed+=b
            if 'event_application_bytes' in row:assert s.confirmed-prev==row['event_application_bytes']
            assert s.confirmed<=200
            for v in row.get('bsr',()):
                if v['lcg']!=1:continue
                assert v['field_bits']==5 and v['upper_bytes'] is not None
                s.report_at=ready;s.report_offset=s.confirmed
                s.report_lo=v['lower_bytes'];s.report_hi=v['upper_bytes']
            if prev==0 and s.confirmed:
                assert s.confirmed==24 and s.report_at==ready,'first segment did not carry short BSR'
            if any(lcid==4 for lcid,_ in row.get('complete_protocols',())):
                assert 100<=s.confirmed<=200
                s.done=True;self.live.discard(u)
        self.live={u for u in self.live if (self.ue(u).hi+50)*R.MS>=t}
        if t<self.horizon:
            self._menu=tuple(row for row in self.rows() if row[4]==12)

    def commit(self,g):
        super().commit(g); self.ue(g.ue).inflight.add(g.grant_id)

    def choose(self,method):
        for u in sorted(self.live,key=lambda i:(self.demand[i].lo,self.demand[i].first_sr,i)):
            s=self.demand[u]
            if why(s,method)!='needs_service':continue
            for row in self._menu:
                g=self.grant(u,row)
                if not self.legal(g):continue
                at=g.interval[1]+R.DECODE+R.FORWARD
                ph=self.endpoint.gateway_phase_ticks
                earliest=ph+((at-ph)//S.CYCLE+2)*S.CYCLE
                if earliest>(s.hi+50)*R.MS:break # ordered by time, same-duration wide slots
                return g
        return None

    def evidence(self,u):
        s=self.demand[u]
        return dict(ue=u,first_sr=s.first_sr,birth_range_ms=[s.lo,s.hi],confirmed=s.confirmed,
            last_bsr=[s.report_at,s.report_lo,s.report_hi,s.report_offset],
            inflight=sorted(s.inflight),upper_remaining=estimate(s,'UPPER'),bsr_remaining=estimate(s,'BSR'),
            upper_action=why(s,'UPPER'),bsr_action=why(s,'BSR'))
