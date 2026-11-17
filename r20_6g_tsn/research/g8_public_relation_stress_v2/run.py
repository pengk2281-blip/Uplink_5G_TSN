from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from time import monotonic
import hashlib
import numpy as np
from ..g8_public_state_intervention_v1.run import public_state,serialize,MATCH
from ..g8_original_entry_v1.audit import key,reference_key,stats,independent_stats
from ..g8_public_state_intervention_v1_review.encoder import counts
from ..stage8c4n.structure import safety,features
from ..stage8c4g.exact import calendar_after,ExactOpportunity
from ...structured_rl.opportunity import JointOpportunity
from ...structured_rl.observer import CausalObserver,PublicPacket
from ...baselines.base_scheduler import Context,Candidate
from ...model.config import load_model_config
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,seal
from .encoder import next_priority,encode

OUT=BASE/'artifacts/g8_public_relation_stress_v2'
PARENT=BASE/'artifacts/g8_public_state_intervention_v1_review'
PROTO=BASE/'docs/G8_PUBLIC_RELATION_STRESS_V2_PROTOCOL.md'


def state(model,cycles,op_index,offset,offset_c,offset_d):
    _,_,old=public_state(model,cycles,8000,8000,0,1,'A')
    contracts=list(old.contracts.values());observer=CausalObserver(contracts,model)
    for p in old.packets.values():
        if p.packet_id.startswith('old'):observer.register_generated(p,0)
    for report in old.report_log:observer.accept_released(report,report.release)
    current=list(calendar_after(model,cycles*model.calendar_period_ticks,(cycles+1)*model.calendar_period_ticks))[op_index]
    now=current.start_tick;packets=[]
    for pid,fid,age in (('a','A',offset),('b','B',offset),('c','A',offset_c),('d','B',offset_d)):
        generation=now-age;p=PublicPacket(pid,fid,generation,generation+30720,generation+model.preparation_ticks)
        observer.register_generated(p,now);packets.append(p)
    candidates=tuple(Candidate(p.packet_id,p.flow_id,p.flow_id,p.generation,p.deadline,p.ready,p.attempts,
                               model.pdu_bits(p.payload)) for p in packets if p.ready<=now)
    assert tuple(p.packet_id for p in candidates)==('a','b')
    context=Context(now,current.opportunity_id,current.end_tick,current.rb_indices,current.budget_bits,candidates,(),4,())
    observation=observer.refresh(context)
    assert len(observation.packets)==4 and all(v.time_opportunity_safe for v in observation.flows)
    assert observation.flows[0].Z==observation.flows[1].Z and observation.flows[0].Y==observation.flows[1].Y
    return observation,context


def main():
    if OUT.exists():raise FileExistsError('one stress registration')
    parent=read(PARENT/'delivery_manifest.json');verify(parent['bindings'],parent['external'])
    entry=dict(bindings=dict(parent['bindings']),external=parent['external'],total_states=128,new_training=False,
               old_heldout_semantic_access=False,automatic_retries=0)
    for p in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):
        entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);start=monotonic();rows=[];meta=[];groupings=[defaultdict(list) for _ in range(3)]
    optimized_queries=reference_queries=0
    try:
        model=load_model_config(require_verified_gates=False);optimized=ExactOpportunity(model);reference=JointOpportunity(model)
        grid=list(product((4,8),(0,1),(8000,12000),(0,1000,5000,model.preparation_ticks-1),
                          (0,1000,5000,model.preparation_ticks-1)))
        assert len(grid)==128;write_at(OUT,'grid.json',[list(c) for c in grid])
        for index,cell in enumerate(grid):
            if monotonic()-start>120:raise TimeoutError('stress execution clock')
            obs,ctx=state(model,*cell);view=safety(model,obs,ctx)
            ff,mask=features(model,obs,ctx,view,'B4')
            cc=counts(obs,ctx,view);rank=next_priority(model,obs,ctx,view)
            assert cc==[1,1,0]
            old_info,_=encode(model,obs,ctx,view,mode='original_information')
            count_info,_=encode(model,obs,ctx,view,mode='relation_count')
            full_info,_=encode(model,obs,ctx,view)
            assert all(len(a)==len(b)==len(c)==29 and a[:27]==b[:27]==c[:27]==base
                       for a,b,c,base in zip(old_info,count_info,full_info,ff))
            o=optimized.calculate(obs,ctx);optimized_queries+=1
            ref=reference.calculate(obs,ctx);reference_queries+=1
            assert all(getattr(o,f)==getattr(ref,f) for f in MATCH)
            assert o.H==view.H and o.legal_mask==view.h_mask
            g=[sum(v.Z*x-v.Y*u/v.contract.period**2 for v,x,u in zip(obs.flows,dx,du))
               for dx,du in zip(o.delta_X,o.delta_U)]
            m=dict(features=ff,mask=mask,actions=list(view.actions),deadlines={p.packet_id:p.deadline_tick for p in ctx.candidates},
                   guidance=list(map(str,g)))
            signature=key(m);assert signature==reference_key(m)
            groupings[0][signature].append(index);groupings[1][(signature,tuple(cc))].append(index)
            groupings[2][(signature,tuple(cc),tuple(rank))].append(index);meta.append(m)
            rows.append(dict(index=index,cell=list(cell),observation=serialize(asdict(obs)),context=serialize(asdict(ctx)),
                features=ff,mask=list(mask),H=serialize(view.H),same_flow_counts=cc,next_priority=rank,
                guidance=list(map(str,g)),delta_X=serialize(o.delta_X),delta_U=serialize(o.delta_U),
                signature_sha256=hashlib.sha256(signature).hexdigest(),independent_reference_passed=True))
        results=[]
        for name,groups in zip(('original','relation_count','relation_count_and_priority'),groupings):
            details=[]
            for ids in groups.values():
                s=stats(ids,meta);ind=independent_stats(ids,meta)
                assert all(s[f]==ind[f] for f in ind);details.append(dict(indices=ids,**s))
            conflicts=[r for r in details if r['conflict']]
            lower=sum((F(r['minimum_total_regret']) for r in details),F())
            errors=sum(r['minimum_deterministic_errors'] for r in details)
            results.append(dict(mode=name,input_groups=len(groups),conflicting_groups=len(conflicts),
                conflicting_rows=sum(r['rows'] for r in conflicts),minimum_total_regret=str(lower),
                minimum_mean_regret=str(lower/len(rows)),minimum_errors=errors,minimum_error_fraction=errors/len(rows)))
            write_at(OUT,f'groups_{name}.json',details)
        analysis=dict(states=128,modes=results,all_independent_reference_checks_passed=True,
            optimized_queries=optimized_queries,reference_queries=reference_queries,execution_seconds=monotonic()-start,
            next_priority_is_not_general_H_reference_action=True,global_input_sufficiency_proven=False,
            new_network_forwards=0,new_parameters=0,new_training=0,new_environment_rollouts=0,
            G8_original=False,G8_claims_closure=True)
        write_at(OUT,'rows.json',rows);write_at(OUT,'analysis.json',analysis)
        write_at(OUT,'decision.json',dict(passed=True,complete=True,
            raw_count_conflict_found=results[1]['conflicting_groups']>0,
            count_and_priority_finite_stress_conflicts=results[2]['conflicting_groups'],G8_original=False))
        verify(entry['bindings'],entry['external']);print(analysis,flush=True)
    except BaseException as exc:
        write_at(OUT,'partial_rows.json',rows);write_at(OUT,'failure.json',dict(error=repr(exc),completed_states=len(rows),
            optimized_queries=optimized_queries,reference_queries=reference_queries));raise
    finally:seal(OUT,entry)


if __name__=='__main__':main()
