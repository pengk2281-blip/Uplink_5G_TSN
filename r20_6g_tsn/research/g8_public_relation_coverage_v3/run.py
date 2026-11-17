"""Frozen 6912 public snapshots: legal retries, asymmetric debt, report latency."""
from collections import defaultdict,Counter
from dataclasses import asdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from time import monotonic
import json,hashlib
from ..g8_original_reentry_close_v1 import packed
from ..g8_public_relation_stress_v2.encoder import encode
from ..g8_public_state_intervention_v1.run import public_state,serialize,MATCH
from ..g8_original_entry_v1.audit import stats,independent_stats
from ..stage8c4n.structure import safety
from ..stage8c4g.exact import calendar_after,ExactOpportunity
from ...structured_rl.opportunity import JointOpportunity
from ...structured_rl.observer import CausalObserver,PublicPacket
from ...structured_rl.receiver import ReceiverMonitor
from ...baselines.base_scheduler import Candidate,Context,FeedbackObservation
from ...model.config import load_model_config
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,seal

OUT=BASE/'artifacts/g8_public_relation_coverage_v3'
PARENT=BASE/'artifacts/g8_original_reentry_close_v1'
PROTO=BASE/'docs/G8_PUBLIC_RELATION_COVERAGE_V3_PROTOCOL.md'
MODES=('original_information','relation_count','relation_priority')


def history(model,cycles,counts):
    originals=[public_state(model,cycles,8000,8000,0,n,'A')[2] for n in counts]
    packets=tuple(p for i,old in zip(('A','B'),originals) for p in old.packets.values()
                  if p.packet_id.startswith('old'+i))
    reports=sorted((r for i,old in zip(('A','B'),originals) for r in old.report_log if r.flow_id==i),
                   key=lambda r:(r.end,r.flow_id))
    contracts=list(originals[0].contracts.values());receiver=ReceiverMonitor(contracts)
    for packet in packets:receiver.register(packet)
    restored=[]
    for end in range(receiver.settings['receiver_cycle_ticks'],reports[-1].end+1,receiver.settings['receiver_cycle_ticks']):
        if end==30720:
            for packet in packets:receiver.deadline(packet.packet_id,30720)
        restored.extend(receiver.measure(end))
    assert restored==reports
    return contracts,packets,reports


def state(model,templates,cell):
    cycles,phase,kind_a,kind_b,offset_c,offset_d,number_a,number_b,time_mode=cell
    contracts,old_packets,reports=templates[(cycles,number_a,number_b)]
    observer=CausalObserver(contracts,model)
    for packet in old_packets:observer.register_generated(packet,0)
    for report in reports:observer.accept_released(report,report.release)
    ops=list(calendar_after(model,cycles*model.calendar_period_ticks,(cycles+1)*model.calendar_period_ticks))
    current=ops[phase];now=current.start_tick;service=[];feedback=[];candidate_metadata={}
    for pid,fid,kind in (('a','A',kind_a),('b','B',kind_b)):
        if kind=='retry':
            assert phase==1
            previous=ops[0];generation=cycles*model.calendar_period_ticks
            packet=PublicPacket(pid,fid,generation,generation+30720,generation+model.preparation_ticks)
            release=previous.end_tick+model.decode_ticks+model.feedback_ticks
            ready=release+model.preparation_ticks
            service.append((pid,previous.start_tick,previous.opportunity_id))
            feedback.append(FeedbackObservation(pid,release,1,False));attempts=1
        else:
            offset=model.preparation_ticks if kind=='fresh_prep' else int(kind.split('_')[1])
            generation=now-offset;packet=PublicPacket(pid,fid,generation,generation+30720,generation+model.preparation_ticks)
            ready=packet.ready;attempts=0
        observer.register_generated(packet,now)
        candidate_metadata[pid]=(packet,ready,attempts)
    assert len({v[1] for v in service})==len(service)
    assert all(f.tick<=now for f in feedback)
    for pid,fid,offset in (('c','A',offset_c),('d','B',offset_d)):
        generation=now-offset
        observer.register_generated(PublicPacket(pid,fid,generation,generation+30720,generation+model.preparation_ticks),now)
    if time_mode!='none':
        fid=time_mode[-1];deadline=now-100
        assert reports[-1].end<deadline
        observer.register_generated(PublicPacket('e',fid,deadline-30720,deadline,deadline-30720+model.preparation_ticks),now)
    candidates=tuple(Candidate(pid,p.flow_id,p.flow_id,p.generation,p.deadline,ready,attempts,model.pdu_bits(p.payload))
                     for pid,(p,ready,attempts) in candidate_metadata.items())
    context=Context(now,current.opportunity_id,current.end_tick,current.rb_indices,current.budget_bits,candidates,
                    tuple(feedback),4,tuple(service))
    observation=observer.refresh(context)
    assert len(observation.packets)==4 and observation.candidate_ids==('a','b')
    for candidate in context.candidates:
        packet=next(p for p in observation.packets if p.packet_id==candidate.packet_id)
        assert packet.attempts==candidate.attempt_count and packet.ready==candidate.ready_tick
        assert packet.ready<=now and model.optimistic_delivery(current.end_tick)<=packet.deadline
    assert not any(p.feedback_pending for p in observation.packets)
    for v in observation.flows:
        assert v.Z==F(9*(number_a if v.contract.flow_id=='A' else number_b),10)
        assert v.time_opportunity_safe==(time_mode!='unreported_'+v.contract.flow_id)
    return observation,context


def main():
    if OUT.exists():raise FileExistsError('one additive v3 coverage')
    parent=read(PARENT/'delivery_manifest.json');verify(parent['bindings'],parent['external'])
    entry=dict(bindings=dict(parent['bindings']),external=parent['external'],total_states=6912,
               total_queries_per_implementation=6912,execution_limit_seconds=180,output_limit_bytes=256*1024**2,
               new_training=False,old_heldout_semantic_access=False,automatic_retries=0)
    for p in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):
        entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);start=monotonic();rows=[];meta=[];groups={m:defaultdict(list) for m in MODES}
    optimized_queries=reference_queries=0
    try:
        model=load_model_config(require_verified_gates=False);optimized=ExactOpportunity(model);reference=JointOpportunity(model)
        fresh=('fresh_prep','fresh_8000','fresh_12000')
        debts=((1,1),(1,2),(2,1));templates={}
        for cycles,debt in product((4,8),debts):templates[(cycles,*debt)]=history(model,cycles,debt)
        write_at(OUT,'history_templates.json',[dict(cycles=k[0],counts=k[1:],reports=serialize([asdict(r) for r in v[2]]),
            old_packets=serialize([asdict(p) for p in v[1]]),independent_receiver_passed=True) for k,v in templates.items()])
        grid=[]
        for cycles,phase in product((4,8),(0,1)):
            kinds=fresh+('retry',) if phase==1 else fresh
            for a,b in product(kinds,repeat=2):
                if a==b=='retry':continue
                for c,d,debt,time_mode in product((0,1000,5000,model.preparation_ticks-1),
                        (0,1000,5000,model.preparation_ticks-1),debts,('none','unreported_A','unreported_B')):
                    grid.append((cycles,phase,a,b,c,d,*debt,time_mode))
        assert len(grid)==6912;write_at(OUT,'grid.json',grid)
        coverage=Counter()
        for index,cell in enumerate(grid):
            if monotonic()-start>180:raise TimeoutError('v3 public-state coverage clock')
            observation,context=state(model,templates,cell);view=safety(model,observation,context)
            inputs={mode:encode(model,observation,context,view,mode=mode) for mode in MODES}
            original,mask=inputs[MODES[0]]
            assert all(list(v[1])==list(mask) for v in inputs.values())
            o=optimized.calculate(observation,context);optimized_queries+=1
            ref=reference.calculate(observation,context);reference_queries+=1
            assert all(getattr(o,f)==getattr(ref,f) for f in MATCH)
            assert o.H==view.H and o.legal_mask==view.h_mask and o.time_masks==view.time_masks
            guidance=[sum(v.Z*x-(v.Y*u/v.contract.period**2 if v.Y is not None else 0)
                          for v,x,u in zip(observation.flows,dx,du)) for dx,du in zip(o.delta_X,o.delta_U)]
            m=dict(features=[r[:27] for r in original],mask=list(mask),guidance=list(map(str,guidance)),
                actions=list(view.actions),deadlines={p.packet_id:p.deadline_tick for p in context.candidates})
            for mode,(ff,_) in inputs.items():groups[mode][packed(ff,m)].append(index)
            meta.append(m)
            coverage['legal_'+str(sum(mask))]+=1
            coverage['H_'+str(view.H[:-1])]+=1
            coverage['time_'+str(view.time_masks)]+=1
            coverage['retry_'+str(sum(p.attempt_count>0 for p in context.candidates))]+=1
            rows.append(dict(index=index,cell=cell,observation=serialize(asdict(observation)),context=serialize(asdict(context)),
                features=inputs[MODES[-1]][0],mask=list(mask),H=serialize(view.H),h_mask=list(view.h_mask),
                time_masks=list(view.time_masks),dominance=view.dominance,guidance=list(map(str,guidance)),
                delta_X=serialize(o.delta_X),delta_U=serialize(o.delta_U),independent_reference_passed=True))
            if index%1000==999:print(dict(completed_states=index+1,seconds=monotonic()-start),flush=True)
        answers=[]
        for mode,grouping in groups.items():
            details=[]
            for ids in grouping.values():
                s=stats(ids,meta);ref=independent_stats(ids,meta);assert all(s[f]==ref[f] for f in ref)
                details.append(dict(indices=ids,**s))
            conflicts=[r for r in details if r['conflict']]
            lower=sum((F(r['minimum_total_regret']) for r in details),F())
            errors=sum(r['minimum_deterministic_errors'] for r in details)
            answers.append(dict(mode=mode,input_groups=len(grouping),conflicting_groups=len(conflicts),
                conflicting_rows=sum(r['rows'] for r in conflicts),minimum_total_regret=str(lower),
                minimum_mean_regret=str(lower/len(rows)),minimum_errors=errors,minimum_error_fraction=errors/len(rows)))
            write_at(OUT,'groups_'+mode+'.json',details)
        analysis=dict(states=len(rows),registered_states=6912,unexecuted_states=6912-len(rows),modes=answers,
            coverage=dict(coverage),independent_history_templates=6,optimized_queries=optimized_queries,
            reference_queries=reference_queries,all_reference_checks_passed=True,
            TB_feedback_pending_reachable_at_next_UL_under_frozen_complete_history=False,
            receiver_report_pending_time_masks_checked=True,global_information_sufficiency_proven=False,
            method_effect_verified=False,analysis_novelty_verified=False,
            new_network_forwards=0,new_parameter_positions=0,new_solver_calls=0,new_training=0,new_environment_rollouts=0,
            G8_original=False,G8_claims_closure=True,execution_seconds=monotonic()-start)
        write_at(OUT,'rows.json',rows);write_at(OUT,'analysis.json',analysis)
        output_bytes=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
        assert output_bytes<256*1024**2
        write_at(OUT,'decision.json',dict(passed=True,complete=True,states=6912,unexecuted_states=0,
            relation_priority_conflicting_groups=answers[-1]['conflicting_groups'],G8_original=False,output_bytes=output_bytes))
        verify(entry['bindings'],entry['external']);print(analysis,flush=True)
    except BaseException as exc:
        write_at(OUT,'partial_rows.json',rows);write_at(OUT,'failure.json',dict(error=repr(exc),completed_states=len(rows),
            unexecuted_states=6912-len(rows),optimized_queries=optimized_queries,reference_queries=reference_queries,
            seconds=monotonic()-start));raise
    finally:seal(OUT,entry)


if __name__=='__main__':main()
