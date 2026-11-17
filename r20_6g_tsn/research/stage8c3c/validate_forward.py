"""Machine evidence: offline references, deterministic G4 replay, no training."""
from dataclasses import replace,asdict
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import tracemalloc

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/stage8c3c'
sys.path.insert(0,str(ROOT.parent));sys.path.insert(0,str(Path(__file__).parent))
sys.path.insert(0,str(ROOT/'research/stage8c2'));sys.path.insert(0,str(ROOT/'research/stage8c_guidance'))
from rl_training.stage8c3c_actor import torch
from test_structured import fixture,MODEL
from exact_control import ExactWindow,Packet,frozen_inputs
from opportunity_review import Opportunity,protected,teacher,named
from contract_review import ReceiverPacket,reports,ingest,downtime
from r20_6g_tsn.adapters.scheduler_adapter import ScheduledSimulator
from r20_6g_tsn.baselines.base_scheduler import choose
from functools import lru_cache
from r20_6g_tsn.structured_rl.actor import StructuredActor,parameter_hash
from r20_6g_tsn.structured_rl.opportunity import JointOpportunity
from r20_6g_tsn.structured_rl.contracts import make_contract
from r20_6g_tsn.structured_rl.adapter import ReportedSimulator
from r20_6g_tsn.structured_rl.comparators import SharedDecisionView,GuidanceRule,INTERFACES
from r20_6g_tsn.model.traffic import PacketSpec

def dump(v):
    if isinstance(v,F):return str(v)
    if isinstance(v,Path):return str(v)
    raise TypeError(type(v))
def write(name,data): (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,default=dump,allow_nan=False)+'\n',encoding='utf-8')
def main():
    torch.set_num_threads(1); actor=StructuredActor();start_hash=parameter_hash(actor)
    checks=[]
    def check(name,valid):
        checks.append(dict(name=name,passed=bool(valid)))
        if not valid:raise AssertionError(name)
    prior=json.loads((ROOT/'artifacts/stage8c_guidance/opportunity_evidence.json').read_text(encoding='utf-8'))
    bounded=[];agree=0;Hagree=0;regret=F(0)
    for r in prior['enumeration']:
        obs,ctx,O=fixture(deadlines=tuple(r['deadlines']),z=tuple(F(x) for x in r['weights']),
                          attempts=tuple(r['initial_attempts']),L=r['opportunities'])
        reference=r['O_joint_service_rows']
        for a,row in reference.items():
            j=O.action_ids.index(a)
            check(r['label']+'/'+a+' exact joint X',O.X[j]==tuple(F(x) for x in row))
            check(r['label']+'/'+a+' H mask',O.legal_mask[j])
        out=actor(obs,O,ctx);action=actor.action(out,O,greedy=True)
        expected=r['rules']['Z_plus_H_plus_O']['action']
        check(r['label']+' actual actor fixed guidance action',action==expected)
        oracle_vals={a:F(v) for a,v in r['first_action_values'].items()}
        maxv=max(oracle_vals.values());current=oracle_vals[action]
        agree+=current==maxv
        # Retain old H-teacher membership, do NOT hide the known one-state counterexample.
        Hagree+=r['rules']['Z_plus_H_plus_O']['H_oracle_optimal_member']
        regret+=maxv-current
        view=SharedDecisionView(ctx,obs,O)
        check(r['label']+' learned utility remains separate',out['utility'].detach().eq(0).all())
        check(r['label']+' rule and neutral actor share information',GuidanceRule(actor).select_shared(view)==action)
        bounded.append(dict(label=r['label'],action=action,exact_X=True,nodes=O.nodes,
                            branches=O.branches,depth=O.depth,O_ns=O.elapsed_ns,
                            forward_ns=out['elapsed_ns'],first_action_regret=str(maxv-current)))
    check('all 464 registered states retained',len(bounded)==464)
    check('teacher agreement preserved without optimal Q feature',agree==451 and Hagree==463)
    check('known O counterexample still present',any(F(x['first_action_regret'])>0 for x in bounded))
    write('teacher_agreement.json',dict(states=464,checks=checks,bounded=bounded,optimal_agreement=agree,
        same_H_optimal_agreement=Hagree,mean_first_action_regret=str(regret/464),
        no_training_performance_claim=True,teacher_only_offline=True,reference_rows_exact=True))

    # Algebraic conflicts migrated to actual torch actor; timestamps shifted by a
    # whole calendar period to avoid negative initial generations in G4.
    cases={}
    definitions={
        'A_Z_vs_Y':dict(deadlines=(92160,80640),classes=('B','A'),z=(2,1),y=(0,491520),generations=(61440,49920),first=(None,19200),origin=61440,L=1),
        'B_unrepayable':dict(deadlines=(7687,19200),z=(5,2),L=1),
        'C_survival_vs_avg':dict(deadlines=(80640,92160),classes=('A','B'),z=(F(1,2),F(3,5)),y=(61440,0),generations=(49920,61440),first=(19200,None),origin=61440,L=1),
        'D_joint_two_UL':dict(deadlines=(30720,)*3,z=(F(11,10),1,1),L=2),
        'E_externality':dict(deadlines=(61440,56400,56400),z=(F(11,10),1,1)),
        'zero_Y_boundary':dict(deadlines=(80640,92160),classes=('A','B'),z=(F(1,2),F(3,5)),y=(0,0),generations=(49920,61440),first=(19200,None),origin=61440,L=1)}
    expected=('B','B','A','A','B','B')
    old_conflicts=json.loads((ROOT/'artifacts/stage8c_guidance/conflict_evidence.json').read_text(encoding='utf-8'))['cases']
    old_names=('A_high_Z_vs_high_Y','B_high_Z_without_opportunity','C_control_survival_vs_realtime_debt',
               'D_shared_last_two_UL','E_high_Z_destroys_other_retry_CQF_paths','C_zero_time_debt_boundary')
    for (name,kw),answer,old_name in zip(definitions.items(),expected,old_names):
        obs,ctx,O=fixture(**kw);out=actor(obs,O,ctx);a=actor.action(out,O,greedy=True)
        check(name+' real actor behavior',a==answer)
        check(name+' unchanged exact DP optimum membership',a==old_conflicts[old_name]['exact_action'])
        # Independently recompute time deltas using previous event-integral
        # implementation and old fixed-policy recursion. No production calls.
        t=frozen_inputs();origin=kw.get('origin',0)
        oldops=tuple(op for op in t.opportunities(max(p.deadline for p in obs.packets)) if op[0]>=ctx.tick)
        if kw.get('L'):oldops=oldops[:kw['L']]
        wp=[Packet(p.packet_id,j,p.generation,p.deadline,p.payload,p.ready,p.attempts)
            for j,p in enumerate(obs.packets)]
        w=ExactWindow(t,wp,oldops)
        end=max(t.delivery(*op) for op in oldops[:4])
        end=max(end,min(max(p.deadline for p in wp),oldops[min(4,len(oldops))-1][0]+t.calendar_period))
        @lru_cache(None)
        def terminal_U(st):
            result=[]
            for j,v in enumerate(obs.flows):
                if not v.contract.has_time:result.append(F(0));continue
                p=wp[j];aa,rr,ok=st[j];delivery=None
                if ok:
                    tx=rr-oldops[0][1]-t.decode-t.feedback-t.preparation
                    delivery=t.delivery(*next(q for q in oldops if q[0]==tx))
                rp=[ReceiverPacket(p.packet_id,p.deadline,delivery)]
                if v.first_missed_deadline is not None:
                    rp.insert(0,ReceiverPacket('historic',v.first_missed_deadline,None))
                result.append(F(downtime(rp,v.contract.survival_ticks,ctx.tick,end)))
            return tuple(result)
        @lru_cache(None)
        def follow_U(k,st):
            if k==min(4,len(oldops)):return terminal_U(st)
            cand=[j for j in protected(w,k,st) if j is not None]
            selected=min(cand,key=lambda j:(w.packets[j].deadline,w.packets[j].packet_id)) if cand else None
            return force_U(k,st,selected)
        def force_U(k,st,selected):
            if selected is None:return follow_U(k+1,st)
            good=follow_U(k+1,w.branch(k,st,selected,True));bad=follow_U(k+1,w.branch(k,st,selected,False))
            return tuple((1-t.failure)*x+t.failure*y for x,y in zip(good,bad))
        base=force_U(0,w.initial,None)
        for idx,pid in enumerate(O.action_ids):
            selected=next((j for j,p in enumerate(wp) if p.packet_id==pid),None)
            row=force_U(0,w.initial,selected)
            check(name+'/'+pid+' independent exact time opportunity delta',
                  O.delta_U[idx]==tuple(x-y for x,y in zip(row,base)))
        cases[name]=dict(action=a,expected=answer,guidance=out['guidance'].detach().tolist(),
            scores=out['scores'].detach().tolist(),mask=O.legal_mask,H=O.H,
            delta_X=O.delta_X,delta_U=O.delta_U,time_masks=O.time_masks,
            DP_reference=old_conflicts[old_name],Z_H_rule=GuidanceRule(actor,use_O=False).select_shared(SharedDecisionView(ctx,obs,O)),
            Z_H_O_rule=GuidanceRule(actor).select_shared(SharedDecisionView(ctx,obs,O)),
            fixture_scope='bounded diagnostic window; extended deadlines explicitly diagnostics, not business contract changes')
    write('conflict_actor_evidence.json',dict(passed=True,cases=cases,zero_readout=True,
        interpretation='mechanism-direction checks only, untrained probabilities are not learned performance'))

    # Development-only deterministic smoke replay. Certification file NOT opened.
    development=json.loads((OUT/'development_traces.json').read_text(encoding='utf-8'));replays=[]
    for s in development:
        def run():
            sim=ReportedSimulator(MODEL,[make_contract(c['flow_id'],c['contract']) for c in s['contracts']],
                StructuredActor(),s['private_TB_outcomes'],greedy=False)
            sim.add_trace(tuple(PacketSpec(**p) for p in s['packets']));sim.run();return sim
        sim=run();repeat=run()
        causal=[(d['tick'],d['action'],d['actor']['probabilities']) for d in sim.scheduler.audit]
        causal2=[(d['tick'],d['action'],d['actor']['probabilities']) for d in repeat.scheduler.audit]
        check(s['id']+' same seed actions/probabilities',causal==causal2)
        check(s['id']+' same physical event trace',sim.log==repeat.log)
        check(s['id']+' complete reported denominator',sum(v['N'] for v in sim.observer._flows.values())==len(s['packets']))
        check(s['id']+' final measurement flushed',all(v['watermark']==sim.tail_accounting_tick for v in sim.observer._flows.values()))
        labels=sim.transitions.prelude+[r for step in sim.transitions.transitions for r in step['vector_costs']]
        check(s['id']+' vector costs exactly once including prelude/tail',len(labels)==len(sim.observer.cost_ledger))
        check(s['id']+' actual on-time reward matches denominator metrics',
              sum(step['on_time_reward'] for step in sim.transitions.transitions)==sum(p.on_time for p in sim.packets.values()))
        check(s['id']+' final transition includes all released labels',sim.transitions.transitions[-1]['terminal'])
        class Replay:
            name='offline identical-decision kernel crosscheck';complexity='O(1)'
            def select(self,ctx):
                action=next(d['action'] for d in sim.scheduler.audit if d['tick']==ctx.tick)
                return choose(ctx,next((p for p in ctx.candidates if p.packet_id==action),None),'frozen decision replay')
        plain=ScheduledSimulator(MODEL,Replay(),s['private_TB_outcomes'])
        plain.add_trace(tuple(PacketSpec(**p) for p in s['packets']));plain.run()
        check(s['id']+' unchanged G4 packet results',all(
            (p.delivery_tick,p.deadline_missed,p.attempt_count,p.cqf_enqueue_tick,p.cqf_service_tick)==
            (plain.packets[pid].delivery_tick,plain.packets[pid].deadline_missed,plain.packets[pid].attempt_count,
             plain.packets[pid].cqf_enqueue_tick,plain.packets[pid].cqf_service_tick) for pid,p in sim.packets.items()))
        ref=[]
        for fid,c in sim.receiver.contracts.items():
            packets=[ReceiverPacket(p.packet_id,p.deadline,sim.receiver.deliveries.get(p.packet_id))
                     for p in sim.receiver.packets.values() if p.flow_id==fid]
            # Independent previous report/integration implementation, same clock.
            rr=reports(packets,c.survival_ticks or 0,sim.tail_accounting_tick,3840,3840)
            val=ingest(rr,sim.tail_accounting_tick+3840,c.epsilon,c.eta_time or F(0))
            actual=sim.observer._flows[fid]
            check(s['id']+'/'+fid+' Z independent receiver comparison',F(val['Z'])==actual['Z'])
            if c.has_time:
                check(s['id']+'/'+fid+' exact U/Y ticks',val['U_ticks']==actual['U'] and F(val['Y_time_ticks'])==actual['Y'])
            ref.append(dict(flow=fid,N=actual['N'],M=actual['M'],U_ticks=actual['U'],Z=actual['Z'],Y=actual['Y']))
        replays.append(dict(id=s['id'],packets=len(s['packets']),UL_decisions=len(sim.scheduler.audit),
            last_physical_accounting_tick=sim.tail_accounting_tick,final_report_release=sim.now,
            same_seed_identical=True,receivers=ref,
            O_ns=[d['opportunity'].elapsed_ns for d in sim.scheduler.audit],
            nodes=[d['opportunity'].nodes for d in sim.scheduler.audit],
            forward_ns=[d['actor']['elapsed_ns'] for d in sim.scheduler.audit],
            decision_classes=dict(empty=sum(len(d['opportunity'].action_ids)==1 for d in sim.scheduler.audit),
                protected=sum(sum(d['opportunity'].legal_mask)==1 and len(d['opportunity'].action_ids)>1 for d in sim.scheduler.audit),
                multiple=sum(sum(d['opportunity'].legal_mask)>1 for d in sim.scheduler.audit))))
        # Save causal audit without private future outcomes. Timing is diagnostic.
        write(s['id']+'_audit.json',dict(decisions=[dict(tick=d['tick'],action=d['action'],
            actor=d['actor'],O=asdict(d['opportunity']),observation=asdict(d['observation'])) for d in sim.scheduler.audit],
            monitor_events=sim.monitor_log,vector_costs=sim.observer.cost_ledger,
            transitions=sim.transitions.transitions,pre_action_labels=sim.transitions.prelude))
    write('development_smoke.json',dict(passed=True,training=False,replays=replays,
                                     certification_evaluated=False,no_policy_performance_inference=True))
    obs,ctx,O=fixture(deadlines=(61440,56400,56400),z=(F(11,10),1,1))
    tracemalloc.start();begin=perf_counter_ns();out=actor(obs,O,ctx)
    seconds_ns=perf_counter_ns()-begin;_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    checkpoint=OUT/'initial_actor.pt'
    if checkpoint.exists():
        loaded=StructuredActor.load_initial(checkpoint)
        check('existing new initial checkpoint repeat parameters',parameter_hash(actor)==parameter_hash(loaded))
        checkpoint_sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    else:
        checkpoint_sha=actor.save_initial(checkpoint);loaded=StructuredActor.load_initial(checkpoint)
    check('forward-only actor parameter unchanged',parameter_hash(actor)==start_hash==parameter_hash(loaded))
    complexity=[]
    for n in (1,2,3,4,8):
        oo,cc,_=fixture(deadlines=(61440,)*n,z=(1,)*n)
        tracemalloc.start();start=perf_counter_ns();op=JointOpportunity(MODEL).calculate(oo,cc)
        _,mem=tracemalloc.get_traced_memory();tracemalloc.stop()
        forward=actor(oo,op,cc)
        complexity.append(dict(candidates=n,actions=len(op.action_ids),flows=n,depth=op.depth,
            nodes=op.nodes,branches=op.branches,O_ns=op.elapsed_ns,total_observer_probe_ns=perf_counter_ns()-start,
            O_python_peak_bytes=mem,actor_forward_ns=forward['elapsed_ns'],
            compressed_feature_elements=len(op.action_ids)*n*2))
    write('forward_validation.json',dict(passed=True,checks=checks,check_count=len(checks),
        teacher_states=464,conflict_cases=len(cases),development_replays=len(replays)*2,
        parameter_hash=start_hash,initial_checkpoint_sha256=checkpoint_sha,
        optimizer_steps=0,optimizer_constructed=False,certification_evaluations=0,
        dimensions=dict(per_candidate_physical=20,physical_embedding=16,per_flow_constraint=2,
                        per_action_flow_opportunity=2,explicit_Y_mask=True),
        complexity=dict(max_depth=4,max_candidates=8,max_active_packets=16,max_nodes=10000,
                        parameters=sum(p.numel() for p in actor.parameters()),
                        diagnostic_forward_ns=seconds_ns,python_peak_bytes=peak,
                        memory_scope='Python tracemalloc excludes native torch allocation; parameter bytes reported separately',
                        parameter_bytes=sum(p.numel()*p.element_size() for p in actor.parameters())),
        complexity_probes=complexity,baseline_interfaces=INTERFACES))
    print(json.dumps(dict(passed=True,checks=len(checks),states=464,development_replays=12,training=False)))

if __name__=='__main__':main()
