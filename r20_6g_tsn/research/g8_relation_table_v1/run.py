from dataclasses import asdict,replace
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
from itertools import product
import hashlib,json
import numpy as np
import torch
from .encoder import encode,action_signature
from .model import Policy,Value,pack,COUNTS
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal
from ..g8_public_relation_stress_v2.encoder import encode as old_encode
from ..g8_online_lineage_admission_v1.model import Policy as OldPolicy,pack as old_pack
from ..stage8c4n.structure import safety
from ..stage8c4g.exact import calendar_after,ExactOpportunity
from ...structured_rl.opportunity import JointOpportunity
from ...structured_rl.observer import CausalObserver,PublicPacket,Outcome,ReleasedReport
from ...structured_rl.receiver import ReceiverMonitor
from ...structured_rl.contracts import make_contract
from ...model.config import load_model_config
from ...baselines.base_scheduler import Candidate,Context
from ..g8_public_state_intervention_v1.run import MATCH,serialize

OUT=BASE/'artifacts/g8_relation_table_counterexample_v1'
PARENT=BASE/'artifacts/g8_online_safe_admission_close_v1'
PROTO=BASE/'docs/G8_RELATION_TABLE_COUNTEREXAMPLE_V1_PROTOCOL.md'

def state(model,owners,counts):
    contracts=[make_contract(i,'B') for i in ('X','Y')];observer=CausalObserver(contracts,model);receiver=ReceiverMonitor(contracts)
    old=[]
    for fid,n in zip(('X','Y'),counts):
        for j in range(n):
            p=PublicPacket(f'old{fid}{j}',fid,0,30720,model.preparation_ticks);old.append(p);observer.register_generated(p,0);receiver.register(p)
    op=next(calendar_after(model,4*model.calendar_period_ticks,5*model.calendar_period_ticks));now=op.start_tick
    cycle=observer.settings['receiver_cycle_ticks'];watermark=(now-observer.settings['receiver_delay_ticks'])//cycle*cycle
    reports=[]
    for end in range(cycle,watermark+1,cycle):
        if end==30720:
            for p in old:receiver.deadline(p.packet_id,30720)
        for report in receiver.measure(end):observer.accept_released(report,report.release);reports.append(report)
    packets=[]
    for pid,fid in zip(('a','b','c'),owners):
        generation=4*model.calendar_period_ticks;p=PublicPacket(pid,fid,generation,generation+30720,generation+model.preparation_ticks)
        observer.register_generated(p,now);packets.append(p)
    candidates=tuple(Candidate(p.packet_id,p.flow_id,p.flow_id,p.generation,p.deadline,p.ready,p.attempts,model.pdu_bits(p.payload)) for p in packets)
    ctx=Context(now,op.opportunity_id,op.end_tick,op.rb_indices,op.budget_bits,candidates,(),3,());obs=observer.refresh(ctx)
    assert [v.Z for v in obs.flows]==[F(4*n,5) for n in counts] and all(v.Y is None for v in obs.flows)
    return obs,ctx,reports

def main():
    if OUT.exists():raise FileExistsError('one frozen three-candidate counterexample')
    parent=read(PARENT/'delivery_manifest.json');verify(parent['bindings'],parent['external'])
    entry=dict(bindings=dict(parent['bindings']),external=parent['external'],states=12,new_parameter_positions=2,
               new_solver_calls=0,new_training=False,old_heldout_semantic_access=False,automatic_retries=0)
    planned=BASE/'research/g8_safe_online_window_v1'
    for p in (PARENT/'delivery_manifest.json',PROTO,BASE/'docs/G8_SAFE_ONLINE_WINDOW_V1_PROTOCOL.md',*sorted(planned.glob('*.py')),*sorted(Path(__file__).parent.glob('*.py'))):entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);start=monotonic();torch.set_num_threads(1)
    try:
        model=load_model_config(require_verified_gates=False);optimized=ExactOpportunity(model);reference=JointOpportunity(model)
        grid=list(product(('XXY','XYX','XYY','YXX','YXY','YYX'),((1,2),(2,1))));assert len(grid)==12
        write_at(OUT,'grid.json',grid);rows=[];tables=[];old_rows=[];cases=[]
        for index,(owners,counts) in enumerate(grid):
            if monotonic()-start>180:raise TimeoutError('relation table diagnostic clock')
            obs,ctx,reports=state(model,owners,counts);view=safety(model,obs,ctx);old,mask=old_encode(model,obs,ctx,view)
            o=optimized.calculate(obs,ctx);ref=reference.calculate(obs,ctx);assert all(getattr(o,k)==getattr(ref,k) for k in MATCH)
            g=[sum(v.Z*x for v,x in zip(obs.flows,dx)) for dx in o.delta_X]
            legal=[j for j,ok in enumerate(mask) if ok];best=max(g[j] for j in legal);classes={}
            for j in legal:classes.setdefault(np.asarray(old[j],dtype='<f8').tobytes(),[]).append(j)
            reps=[min(v,key=lambda j:(ctx.candidates[j].deadline_tick,view.actions[j])) for v in classes.values()]
            greedy_bound=best-max(g[j] for j in reps);random_bound=best-max(sum((g[j] for j in v),F())/len(v) for v in classes.values())
            table=encode(model,obs,ctx,view);signature=[action_signature(table,j) for j in legal]
            assert len(set(signature))==len(legal)
            tables.append(table);old_rows.append(dict(features=old,mask=list(mask)))
            rows.append(dict(index=index,owners=owners,counts=counts,public_observation=serialize(asdict(obs)),context=serialize(asdict(ctx)),
                reports=serialize([asdict(r) for r in reports]),H=serialize(view.H),mask=list(mask),old_features=old,guidance=list(map(str,g)),
                score_equivalence_classes=list(classes.values()),reachable_greedy_representatives=reps,
                ideal_greedy_regret_lower_bound=str(greedy_bound),ideal_random_regret_lower_bound=str(random_bound),
                actual_float_all_theta_equality_certified=False,full_table_action_signatures_distinct=True,independent_O_passed=True))
            cases.append((obs,ctx,view))
        counter=[r for r in rows if F(r['ideal_greedy_regret_lower_bound'])>0]
        target=next(r for r in rows if r['owners']=='XYX' and r['counts']==(2,1));assert target['guidance']==['99/125','18/25','36/25','0']
        assert target['score_equivalence_classes']==[[0,2],[1]] and target['ideal_greedy_regret_lower_bound']=='81/125' and target['ideal_random_regret_lower_bound']=='81/250'
        original=OldPolicy();ox,op,om=old_pack(old_rows)
        with torch.no_grad():old_logits=original(ox,op,om).numpy()
        assert all(old_logits[r['index'],v[0]]==old_logits[r['index'],v[-1]] for r in rows for v in r['score_equivalence_classes'])
        policy=Policy();value=Value();assert sum(p.numel() for p in policy.parameters())==4529 and sum(p.numel() for p in value.parameters())==3665
        data=pack(tables)
        with torch.no_grad():initial=policy(data).numpy();initial_value=value(data).numpy()
        initial_params={f'initial_policy_{k}':v.detach().numpy().copy() for k,v in policy.state_dict().items()}
        initial_params.update({f'initial_value_{k}':v.detach().numpy().copy() for k,v in value.state_dict().items()})
        with torch.no_grad():
            for p in policy.parameters():p.zero_()
            policy.packet[0].weight[0,10]=1;policy.packet[0].weight[0,16]=1;policy.packet[2].weight[0,0]=1
            policy.head[0].weight[0,54]=-1;policy.head[2].weight[0,0]=1;policy.head[4].weight[0,0]=1
            witness=policy(data).numpy()
        i=target['index'];assert witness[i,2]>witness[i,0] and witness[i,2]>witness[i,1]
        # Structural controls on actual current-state encoding.
        obs,ctx,view=cases[i];baseline=tables[i]
        renamed=replace(obs,flows=tuple(replace(v,contract=replace(v.contract,flow_id={'X':'R','Y':'S'}[v.contract.flow_id])) for v in obs.flows),
            packets=tuple(replace(p,flow_id={'X':'R','Y':'S'}[p.flow_id]) for p in obs.packets))
        rc=replace(ctx,candidates=tuple(replace(p,flow_id={'X':'R','Y':'S'}[p.flow_id]) for p in ctx.candidates))
        new=encode(model,renamed,rc,safety(model,renamed,rc));assert all(np.array_equal(new[k],baseline[k]) for k in baseline)
        swapped=replace(ctx,candidates=tuple(reversed(ctx.candidates)));sv=safety(model,obs,swapped);permuted=encode(model,obs,swapped,sv)
        with torch.no_grad():permuted_logits=policy(pack([permuted]))[0].numpy()
        assert np.allclose(permuted_logits[:3],witness[i,:3][::-1],atol=1e-14,rtol=0) and np.isneginf(permuted_logits[3:]).all()
        control=Policy(mode='original_information');control.load_state_dict(policy.state_dict())
        with torch.no_grad():control_z=control(data).numpy()
        assert np.isfinite(control_z[:,:3]).all()
        initial_params.update({f'witness_policy_{k}':v.detach().numpy().copy() for k,v in policy.state_dict().items()})
        initial_params.update({f'witness_value_{k}':v.detach().numpy().copy() for k,v in value.state_dict().items()})
        save_at(OUT,'untrained_parameters_and_logits.npz',dict(**initial_params,old_initial_logits=old_logits,table_initial_logits=initial,
            table_initial_value=initial_value,table_witness_logits=witness,original_information_control_logits=control_z))
        save_at(OUT,'public_table_inputs.npz',{k:np.stack([v[k] for v in tables]) for k in tables[0]})
        write_at(OUT,'rows.json',rows)
        analysis=dict(states=12,ideal_architectural_counterexamples=len(counter),counterexample_indices=[r['index'] for r in counter],
            reference_case=target,table_policy_parameters=4529,table_value_parameters=3665,
            complete_public_action_table_signatures_distinct=True,flow_renaming_invariant=True,candidate_permutation_equivariant=True,
            witness_correct_action=2,witness_margin_c_minus_a=float(witness[i,2]-witness[i,0]),witness_margin_c_minus_b=float(witness[i,2]-witness[i,1]),
            witness_is_not_trained_or_safe_adopted=True,counters=COUNTS,old_policy_forward_batches=1,old_policy_forward_states=12,
            new_parameter_positions=2,new_optimized_O_queries=12,new_reference_O_queries=12,new_autograd_calls=0,
            new_solver_calls=0,new_optimizer_steps=0,new_adoptions=0,new_environment_rollouts=0,
            unexecuted_29_window_superseded_before_first_run=True,arbitrary_float_parameters_excluded=False,
            actual_CPU_initial_equal_rows_verified=True,global_raw_table_sufficiency_proven=False,performance_increment_verified=False,
            G8_original=False,G8_claims_closure=True,execution_seconds=monotonic()-start)
        write_at(OUT,'analysis.json',analysis);write_at(OUT,'decision.json',dict(passed=True,status='DUPLICATE_CURRENT_FLOW_COUNTEREXAMPLE_AND_PUBLIC_TABLE_IMPLEMENTED',
            fixed_29_summary_diagnostic_not_globally_sufficient=True,do_not_run_superseded_29_native_window=True,
            public_table_architecture_breaks_forced_action_identity=True,new_training=False,G8_original=False))
        verify(entry['bindings'],entry['external']);print({k:analysis[k] for k in ('states','ideal_architectural_counterexamples','witness_margin_c_minus_a','execution_seconds')},flush=True)
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,entry)

if __name__=='__main__':main()
