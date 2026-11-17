"""Feasible mixed-flow witness and delayed receiver reports, no RL imports."""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'artifacts/stage8c_guidance'
sys.path.insert(0,str(ROOT/'research/stage8c2'));sys.path.insert(0,str(ROOT.parent))
from exact_control import frozen_inputs
from r20_6g_tsn.baselines.base_scheduler import choose
from r20_6g_tsn.adapters.scheduler_adapter import ScheduledSimulator
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec


@dataclass(frozen=True)
class ReceiverPacket:
    packet_id: str
    deadline: int
    delivery: int|None


def downtime(packets,survival,start,end):
    """Receiver-only realized state; all future events are excluded at cutoff.

    Deadline equality is timely; a fresh timely delivery restores service.
    DOWN starts first representable tick strictly after first missed D + S.
    This function is not callable by the online scheduler with private packets.
    """
    if any(type(v) is not int for v in (survival,start,end)) or start<0 or end<start:
        raise ValueError('invalid integer observation interval')
    if survival<0 or len({p.packet_id for p in packets})!=len(packets):raise ValueError('invalid receiver packet identity / survival')
    if any(type(p.deadline) is not int or p.deadline<0 or
           (p.delivery is not None and (type(p.delivery) is not int or p.delivery<0)) for p in packets):
        raise ValueError('invalid integer receiver timestamps')
    events=[]
    for p in packets:
        if p.delivery is not None and p.delivery<=p.deadline and p.delivery<=end:
            events.append((p.delivery,0,'restore'))
        if p.deadline<=end:
            events.append((p.deadline,1,'miss' if p.delivery is None or p.delivery>p.deadline else 'met'))
    first=None; cursor=0; total=0
    def integrate(a,b):
        return 0 if first is None else max(0,min(b,end)-max(a,start,first+survival+1))
    for tick,priority,kind in sorted(events):
        total+=integrate(cursor,tick);cursor=tick
        if kind=='restore':first=None
        elif kind=='miss' and first is None:first=tick
    total+=integrate(cursor,end)
    return total


def reports(packets,survival,end,cycle,delay):
    """Fixed-cycle canonical updates, report >= physical interval end+delay."""
    if min(cycle,delay)<=0 or any(type(v) is not int for v in (end,cycle,delay)):
        raise ValueError('positive integer report contract required')
    frames=[]
    for right in range(cycle,end+1,cycle):
        left=right-cycle
        settled=[dict(packet_id=p.packet_id,deadline=p.deadline,
                      M=int(p.delivery is None or p.delivery>p.deadline),N=1)
                 for p in sorted(packets,key=lambda p:(p.deadline,p.packet_id)) if left<p.deadline<=right]
        # Receiver snapshot at the *reported watermark*, never at actor now.
        status_events=[]
        for p in packets:
            if p.delivery is not None and p.delivery<=p.deadline and p.delivery<=right:
                status_events.append((p.delivery,0,'restore'))
            if p.deadline<=right and (p.delivery is None or p.delivery>p.deadline):
                status_events.append((p.deadline,1,'miss'))
        first=None;last_good=None
        for tick,priority,kind in sorted(status_events):
            if kind=='restore':first=None;last_good=tick
            elif first is None:first=tick
        frames.append(dict(start=left,end=right,reported_at=right+delay,
                           U_ticks=downtime(packets,survival,left,right),outcomes=settled,
                           status=dict(first_missed_deadline=first,last_timely_delivery=last_good,
                                       DOWN=first is not None and right>first+survival)))
    return frames


def ingest(frames,now,epsilon=F(1,10),eta=F(1,10000)):
    """Actor gets completed reports, never packets or private event outcomes."""
    if type(now) is not int or now<0 or not 0<=epsilon<=1 or not 0<=eta<=1:raise ValueError('invalid clock / SLA')
    z=y=F(0);wm=0;ids=set();N=M=U=0;status=None
    for r in frames:
        if r['reported_at']>now:continue
        if any(type(r[k]) is not int for k in ('start','end','reported_at','U_ticks')):
            raise ValueError('noninteger time report')
        if r['reported_at']<r['end'] or r['end']>now or r['start']!=wm or r['end']<=r['start']:
            raise ValueError('out-of-order / future report')
        if not 0<=r['U_ticks']<=r['end']-r['start']:raise ValueError('invalid unavailable duration')
        batches={}
        for x in r['outcomes']:
            if x['packet_id'] in ids or type(x['deadline']) is not int or not r['start']<x['deadline']<=r['end']:
                raise ValueError('duplicate/future settlement')
            if type(x['M']) is not int or x['M'] not in (0,1) or x['N']!=1:raise ValueError('invalid packet denominator')
            ids.add(x['packet_id']);N+=x['N'];M+=x['M']
            nn,mm=batches.get(x['deadline'],(0,0));batches[x['deadline']]=(nn+1,mm+x['M'])
        for d,(nn,mm) in sorted(batches.items()):z=max(F(0),z+mm-epsilon*nn)
        U+=r['U_ticks'];y=max(F(0),y+r['U_ticks']-eta*(r['end']-r['start']));wm=r['end'];status=r.get('status')
    return dict(Z=str(z),Y_time_ticks=str(y),watermark=wm,N=N,M=M,U_ticks=U,receiver_status_at_watermark=status)


class PriorityWitness:
    name='research_causal_mixed_contract_witness';complexity='O(known candidates)'
    def select(self,context):
        # A always gets the first opportunity and its failed first attempt gets
        # the second. B gets it only after A success has actually been reported.
        a=next((p for p in context.candidates if p.flow_id=='A'),None)
        b=next((p for p in context.candidates if p.flow_id=='B'),None)
        return choose(context,a or b,'causal A primary/retry then B')


def main():
    protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'));t=frozen_inputs()
    checks=[]
    def check(n,b):
        checks.append(dict(name=n,passed=bool(b)))
        if not b:raise AssertionError(n)
    T=2*t.resolution;D=t.resolution;S=T;p=t.failure;q=p*p
    L0=t.delivery(*t.windows[0]);L1=t.delivery(*t.windows[1])
    optimistic=q*q*(1-(1-q)*F(D-L0+1,T))
    Lconditional=((1-p)*L0+p*(1-p)*L1)/(1-q)
    achievable=q*q*(1-(1-q)*F(D-Lconditional+1,T))
    eta=F(protocol['contracts']['A']['eta_time'])
    check('study target strictly above achievable witness, not only above lower bound',optimistic<achievable<eta)
    check('standard 1e-6 remains infeasible without changing radio',optimistic>F(1,1000000))
    check('renewal geometric sum reaches witness from below',
        0<sum((1-q)**2*q**k*F((k-1)*T-(D-Lconditional)-1,T) for k in range(2,14))<achievable)
    cfg=load_model_config();E_A=E_B=F(0);traces=[]
    # Exact integration of all 4 attempt bits in the aligned shared busy period.
    for bits in product((True,False),repeat=4):
        prob=F(1)
        for b in bits:prob*=1-p if b else p
        sim=ScheduledSimulator(cfg,PriorityWitness(),{'A0':bits[:2],'B0':bits[2:]})
        sim.add_trace([PacketSpec('A0',0,D,flow_id='A',ue_id='A'),PacketSpec('B0',0,D,flow_id='B',ue_id='B')]);sim.run()
        ra,rb=sim.packets['A0'],sim.packets['B0']
        E_A+=prob*ra.on_time;E_B+=prob*rb.on_time
        check('kernel denominator/capacity/overflow '+str(bits),sim.report()['metrics']['generated']==2 and sim.report()['metrics']['cqf_overflow']==0)
        check('causal witness trace '+str(bits),ra.attempt_count==1+int(not bits[0]) and rb.attempt_count==int(bits[0]))
        traces.append(dict(bits=bits,probability=str(prob),A_delivery=ra.delivery_tick,B_delivery=rb.delivery_tick,
            decisions=[dict(tick=x['tick'],packet=x['decision']['packet_ids']) for x in sim.decisions]))
    check('A gets .99 timely probability',E_A==F(99,100))
    check('B gets .81 timely probability',E_B==F(81,100))
    check('mixed average SLA witness feasible with research B epsilon',1-E_A<F('0.1') and 1-E_B<F(protocol['contracts']['B']['epsilon']))
    # Independent temporal/causal observation examples.
    pp=[ReceiverPacket('a0',D,None),ReceiverPacket('a1',T+D,None),ReceiverPacket('a2',2*T+D,2*T+L0)]
    rr=reports(pp,S,3*T,t.cqf_cycle,t.cqf_cycle)
    final=ingest(rr,3*T+t.cqf_cycle)
    check('time observer reproduces first-attempt restoration downtime',final['U_ticks']==49919)
    rr2=reports([*pp[:2],ReceiverPacket('a2',2*T+D,2*T+L1)],S,3*T,t.cqf_cycle,t.cqf_cycle)
    check('retry restoration time differs',ingest(rr2,3*T+t.cqf_cycle)['U_ticks']==61439)
    early=T+D+t.cqf_cycle
    check('future restoration cannot enter earlier report',ingest(rr,early)==ingest(rr2,early))
    check('no report before its release time',ingest(rr,t.cqf_cycle)['watermark']==0)
    check('actor watermark lags actual tick',ingest(rr,2*T)['watermark']<=2*T-t.cqf_cycle)
    eq=[ReceiverPacket('f',D,None),ReceiverPacket('s',T+D,T+D)]
    check('equality restore avoids DOWN',downtime(eq,S,0,2*T)==0)
    late=[ReceiverPacket('f',D,None),ReceiverPacket('late',T+D,T+D+1)]
    check('late old delivery neither erases miss nor restores service',downtime(late,S,0,2*T)==T-D-1)
    check('all debts nonnegative exact rational numbers',F(final['Z'])>=0 and F(final['Y_time_ticks'])>=0)
    check('time debt telescopes on reported prefix',F(final['Y_time_ticks'])>=final['U_ticks']-eta*final['watermark'])
    check('average debt telescopes on settled denominator',F(final['Z'])>=final['M']-F('0.1')*final['N'])
    def fld(v,u,s,why):return dict(value=v,unit=u,source_type=s,reason=why)
    contract=dict(id='STAGE8C3-MIXED-VQ-CONTRACT-v1',fixed_title=protocol['fixed_title'],formal_profile_changed=False,
        radio=dict(p='1/10',max_attempts=2,UL_calendar='frozen',capacity_bits=350,CQF='frozen'),
        Class_A=dict(name='periodic_control_research_instance',payload=fld(20,'byte','standard_explicit','TS22.104V16.5 Table5.2-1 row'),
            period=fld(61440,'ticks','standard_derived','2ms business transfer interval'),
            deadline=fld(30720,'ticks','research_assumption','1ms study deadline, not standard fixed latency'),
            survival=fld(61440,'ticks','standard_derived','2ms business survival time, timer at first missed expected deadline'),
            epsilon=fld('1/10','ratio','research_assumption','preserved prior average SLA'),
            eta_time_study=fld('1/10000','ratio','research_assumption','research evaluation target with constructive witness, not standard requirement'),
            standard_eta=fld('1/1000000','ratio','standard_derived','broader endpoint of standard target, explicitly infeasible here'),
            queues=['Z_avg','Y_time'],restore_rule=fld('timely fresh update only','rule','research_assumption','late restoration/application recovery outside scope')),
        Class_B=dict(name='general_periodic_real_time',payload=fld(20,'byte','legacy_reused','old study payload'),
            period=fld(122880,'ticks','legacy_reused','4ms legacy interval'),deadline=fld(30720,'ticks','legacy_reused','1ms legacy deadline'),
            epsilon=fld('1/5','ratio','research_assumption','aligned joint witness B miss=.19; .20 target allows contention without making impossible SLA'),
            prior_epsilon='1/10 in frozen older contracts remains unchanged',queues=['Z_avg'],survival=None),
        classes_generation_phase=fld(0,'ticks','research_assumption','aligned competition every second Class A arrival'),
        receiver_reporting=dict(delay=fld(3840,'ticks','research_assumption','one CQF cycle study reporting latency, no claim standard guarantees this'),
            update_cycle_ticks=3840,watermark='only closed intervals with end+delay <= current decision tick',
            Z='deadline-batch outcome on receiver; sender replays received batches once',Y='fixed-cycle downtime integral; sender replays same canonical updates',
            physical_status_is_not_actor_visible=True,extension='explicit successor reported-state contract; original G1/G4 interfaces unchanged',
            unknowns=['actual deployment report transport latency/reliability','application restart/safe-state behavior']),
        recurrence=dict(Z='[Z+M-epsilon*N]^+; packets',Y='[Y+U-eta*Delta]^+; ticks',
            normalization='Y/T_ref; duration normalization for optimization only, never change raw debt',
            endpoint='DOWN at first_missed_deadline+survival+1; half-open integer intervals',
            episode='carry debt/timer across segments of same business; independent simulated business may reset explicitly'),
        physical_witness=dict(minimum_bracket=[str(optimistic),str(achievable)],minimum_exact_proved=False,
            optimistic_lower=float(optimistic),achievable_upper=float(achievable),study_eta=float(eta),
            mean_recovery_ticks=str(Lconditional),A_timely_probability=str(E_A),B_timely_probability=str(E_B),
            stationary_iid=True,proof='renewal sum over >=2 failed fresh updates; exact G4 integration of shared busy period',
            policy='A first + feedback-triggered retry; B second after observed A success',
            availability_guarantee_for_RL=False,standard_compliance_claim=False),
        training_allowed=False)
    (OUT/'mixed_contract.json').write_text(json.dumps(contract,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    evidence=dict(id='STAGE8C3-CONTRACT-EVIDENCE-v1',passed=True,checks=checks,check_count=len(checks),
        witness_replays=16,trace_sample=traces,reported_observation_example=final,
        training=False,future_information_used=False)
    (OUT/'contract_evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(checks=len(checks),eta_bracket=[float(optimistic),float(achievable)],study_eta=float(eta),A=str(E_A),B=str(E_B))))

if __name__=='__main__': main()
