"""Preregistered public, finite burst-state intervention; no learner imports."""
from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from time import monotonic
import hashlib

from ..g8_original_entry_v1.audit import key, reference_key, stats, independent_stats
from ..mainline_warm_transfer_v1.common import ROOT, BASE, read, sha, verify, write_at, seal
from ..stage8c4n.structure import safety, features
from ..stage8c4g.exact import ExactOpportunity, calendar_after
from ...structured_rl.opportunity import JointOpportunity
from ...structured_rl.observer import CausalObserver, PublicPacket, Outcome, ReleasedReport
from ...structured_rl.contracts import make_contract, load_settings
from ...model.config import load_model_config
from ...baselines.base_scheduler import Candidate, Context

OUT = BASE/'artifacts/g8_public_state_intervention_v1'
PARENT = BASE/'artifacts/g8_original_entry_v1'
PROTO = BASE/'docs/G8_PUBLIC_STATE_INTERVENTION_V1_PROTOCOL.md'
MATCH = ('action_ids','legal_mask','flow_ids','X','U','delta_X','delta_U','H','time_masks','depth','pending_packet_ids')


def public_state(model, cycles, offset_a, offset_b, offset_c, misses, owner):
    contracts = [make_contract(i, 'A') for i in ('A','B')]
    observer = CausalObserver(contracts, model)
    settings = load_settings()
    current = next(calendar_after(model, cycles*model.calendar_period_ticks,
                                  (cycles+1)*model.calendar_period_ticks))
    now = current.start_tick
    # Reports precede the decision. Every debt is computed by the causal API.
    for i in ('A','B'):
        for j in range(misses):
            observer.register_generated(PublicPacket(f'old{i}{j}',i,0,30720,model.preparation_ticks),0)
    report_cycle = settings['receiver_cycle_ticks']
    watermark = (now-settings['receiver_delay_ticks'])//report_cycle*report_cycle
    for end in range(report_cycle,watermark+1,report_cycle):
        start = end-report_cycle
        for contract in contracts:
            outcomes = tuple(Outcome(f'old{contract.flow_id}{j}',30720,1) for j in range(misses)) if start<30720<=end else ()
            first = 30720 if end>=30720 else None
            threshold = 30720+contract.survival_ticks+1
            unavailable = max(0,end-max(start,threshold))
            report = ReleasedReport(contract.flow_id,start,end,end+settings['receiver_delay_ticks'],
                                    unavailable,outcomes,first,None)
            observer.accept_released(report,report.release)
    packets = []
    for pid,fid,offset in (('a','A',offset_a),('b','B',offset_b),('c',owner,offset_c)):
        generation = now-offset
        packet = PublicPacket(pid,fid,generation,generation+30720,generation+model.preparation_ticks)
        observer.register_generated(packet,now)
        packets.append(packet)
    candidates = tuple(Candidate(p.packet_id,p.flow_id,p.flow_id,p.generation,p.deadline,p.ready,p.attempts,
                                 model.pdu_bits(p.payload)) for p in packets if p.ready<=now)
    assert tuple(p.packet_id for p in candidates)==('a','b')
    context = Context(now,current.opportunity_id,current.end_tick,current.rb_indices,current.budget_bits,
                      candidates,(),3,())
    observation = observer.refresh(context)
    assert len(observation.packets)==3 and all(p.generation<=now for p in observation.packets)
    assert all(v.Z==F(9*misses,10) and v.N==v.M==misses for v in observation.flows)
    assert observation.flows[0].Y==observation.flows[1].Y and observation.flows[0].Y>0
    assert all(v.watermark==watermark and v.time_opportunity_safe for v in observation.flows)
    return observation,context,observer


def augmented_counts(observation, context, view):
    current={c.packet_id for c in context.candidates}
    pp={p.packet_id:p for p in observation.packets}
    return tuple(sum(p.flow_id==pp[a].flow_id and p.packet_id not in current and
                     not p.feedback_pending and not p.acknowledged for p in observation.packets)
                 if a!='idle' else 0 for a in view.actions)


def serialize(value):
    if isinstance(value,F):return str(value)
    if isinstance(value,dict):return {k:serialize(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [serialize(v) for v in value]
    return value


def main():
    if OUT.exists():raise FileExistsError('single additive intervention, no overwrite')
    parent=read(PARENT/'delivery_manifest.json')
    entry=dict(bindings=dict(parent['bindings']),external=parent['external'],
               new_training=False,old_heldout_semantic_access=False,total_states=288,
               automatic_retries=0,execution_limit_seconds=120)
    for p in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):
        entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    verify(entry['bindings'],entry['external']);write_at(OUT,'entry.json',entry)
    start=monotonic();rows=[];meta=[];groups=defaultdict(list);extended=defaultdict(list)
    optimized_queries=reference_queries=0
    try:
        model=load_model_config(require_verified_gates=False)
        optimized=ExactOpportunity(model);reference=JointOpportunity(model)
        grid=list(product((4,8),(model.preparation_ticks,8000,12000),
                          (model.preparation_ticks,8000,12000),(0,1000,5000,model.preparation_ticks-1),
                          (1,2),('A','B')))
        assert len(grid)==288
        write_at(OUT,'grid.json',[list(cell) for cell in grid])
        for index,cell in enumerate(grid):
            if monotonic()-start>120:raise TimeoutError('intervention execution clock')
            obs,ctx,observer=public_state(model,*cell)
            view=safety(model,obs,ctx)
            ff,mask=features(model,obs,ctx,view,'B4')
            o=optimized.calculate(obs,ctx);optimized_queries+=1
            ref=reference.calculate(obs,ctx);reference_queries+=1
            assert all(getattr(o,f)==getattr(ref,f) for f in MATCH), (index,'independent exact reference')
            assert o.H==view.H and o.legal_mask==view.h_mask
            g=[sum(v.Z*x-v.Y*u/v.contract.period**2 for v,x,u in zip(obs.flows,dx,du))
               for dx,du in zip(o.delta_X,o.delta_U)]
            m=dict(features=ff,mask=mask,actions=list(view.actions),
                   deadlines={p.packet_id:p.deadline_tick for p in ctx.candidates},guidance=list(map(str,g)))
            signature=key(m);assert signature==reference_key(m)
            counts=augmented_counts(obs,ctx,view)
            groups[signature].append(index);extended[(signature,counts)].append(index);meta.append(m)
            rows.append(dict(index=index,cell=list(cell),observation=serialize(asdict(obs)),context=serialize(asdict(ctx)),
                reports=serialize([asdict(r) for r in observer.report_log]),features=ff,mask=list(mask),
                H=serialize(view.H),dominance=view.dominance,signature_sha256=hashlib.sha256(signature).hexdigest(),
                extra_known_same_flow_counts=list(counts),guidance=list(map(str,g)),
                delta_X=serialize(o.delta_X),delta_U=serialize(o.delta_U),
                independent_exact_reference_passed=True))
        details=[];extension_details=[]
        for signature,ids in groups.items():
            s=stats(ids,meta);independent=independent_stats(ids,meta)
            assert all(s[f]==independent[f] for f in independent)
            details.append(dict(signature_sha256=hashlib.sha256(signature).hexdigest(),indices=ids,**s))
        for signature,ids in extended.items():
            s=stats(ids,meta);independent=independent_stats(ids,meta)
            assert all(s[f]==independent[f] for f in independent)
            extension_details.append(dict(indices=ids,**s))
        conflict=[r for r in details if r['conflict']]
        extended_conflict=[r for r in extension_details if r['conflict']]
        lower=sum((F(r['minimum_total_regret']) for r in details),F())
        errors=sum(r['minimum_deterministic_errors'] for r in details)
        summary=dict(states=len(rows),exact_input_groups=len(groups),conflicting_groups=len(conflict),
            conflicting_rows=sum(r['rows'] for r in conflict),minimum_total_structural_regret=str(lower),
            minimum_mean_structural_regret=str(lower/len(rows)),minimum_deterministic_errors=errors,
            minimum_deterministic_error_fraction=errors/len(rows),augmented_groups=len(extended),
            augmented_conflicting_groups=len(extended_conflict),all_288_reference_checks_passed=True,
            optimized_queries=optimized_queries,reference_queries=reference_queries,
            execution_seconds=monotonic()-start,finite_burst_public_model_only=True,
            extra_information_relative_to_full_public_state=False,new_network_forwards=0,
            new_parameter_positions=0,new_training=0,new_environment_rollouts=0,
            G8_original=False,G8_claims_closure=True)
        write_at(OUT,'rows.json',rows);write_at(OUT,'groups.json',details)
        write_at(OUT,'augmented_groups.json',extension_details);write_at(OUT,'analysis.json',summary)
        write_at(OUT,'decision.json',dict(passed=True,complete=True,
            actual_input_conflict_found=bool(conflict),augmentation_removes_finite_grid_conflicts=not extended_conflict,
            G8_original=False,new_training_permission=False))
        verify(entry['bindings'],entry['external'])
        print(summary,flush=True)
    except BaseException as exc:
        write_at(OUT,'partial_rows.json',rows)
        write_at(OUT,'failure.json',dict(error=repr(exc),completed_states=len(rows),optimized_queries=optimized_queries,
                                       reference_queries=reference_queries,seconds=monotonic()-start))
        raise
    finally:seal(OUT,entry)


if __name__=='__main__':main()
