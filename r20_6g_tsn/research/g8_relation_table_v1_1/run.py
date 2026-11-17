from collections import defaultdict,Counter
from dataclasses import asdict,replace
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
import hashlib,struct,json
import numpy as np
import torch
from .model import Policy,Value,pack,COUNTS,fingerprint
from ..g8_relation_table_v1.encoder import encode
from ..g8_relation_table_v1.model import Value as MeanValue
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal
from ..stage8c4n.structure import safety
from ..stage8c4g.exact import calendar_after
from ...structured_rl.observer import Observation,FlowView,PublicPacket,CausalObserver
from ...structured_rl.contracts import FlowContract,make_contract
from ...baselines.base_scheduler import Context,Candidate,FeedbackObservation
from ...model.config import load_model_config
from ..mainline_behavior_repair_trial_v1.constructor import workspace_bytes

OUT=BASE/'artifacts/g8_relation_table_cross_v1_1'
PARENT=BASE/'artifacts/g8_relation_table_counterexample_v1'
PROTO=BASE/'docs/G8_RELATION_TABLE_CROSS_V1_1_PROTOCOL.md'

def restore(ob,context):
    flows=[]
    for raw in ob['flows']:
        contract=dict(raw['contract']);contract['epsilon']=F(contract['epsilon'])
        contract['eta']=None if contract['eta'] is None else F(contract['eta'])
        v=dict(raw);v['contract']=FlowContract(**contract);v['Z']=F(v['Z']);v['Y']=None if v['Y'] is None else F(v['Y']);v['ewma']=F(v['ewma'])
        flows.append(FlowView(**v))
    obs=Observation(ob['tick'],tuple(flows),tuple(PublicPacket(**p) for p in ob['packets']),tuple(ob['candidate_ids']),ob['cqf_phase_ticks'],ob['local_queue_count'])
    ctx=Context(context['tick'],context['opportunity_id'],context['end_tick'],tuple(context['rb_indices']),context['budget_bits'],
        tuple(Candidate(**p) for p in context['candidates']),tuple(FeedbackObservation(**f) for f in context['feedback_history']),
        context['local_queue_packets'],tuple(tuple(v) for v in context['service_history']))
    return obs,ctx

def sources():
    rows=[]
    for r in read(BASE/'artifacts/g8_public_relation_coverage_v3/rows.json'):
        rows.append(dict(family='v3',index=r['index'],obs=r['observation'],ctx=r['context'],guidance=r['guidance'],mask=r['mask'],H=r['H'],time_masks=r['time_masks']))
    for r in read(BASE/'artifacts/g8_online_public_capture_v1/teacher_development_rows.json'):
        s=r['safety'];rows.append(dict(family='online',index=r['index'],obs=r['observation'],ctx=r['context'],guidance=r['guidance'],mask=s['mask'],H=s['H'],time_masks=s['time_masks']))
    for r in read(PARENT/'rows.json'):
        rows.append(dict(family='triple',index=r['index'],obs=r['public_observation'],ctx=r['context'],guidance=r['guidance'],mask=r['mask'],H=r['H']))
    assert len(rows)==7020;return rows

def buffers(data):
    primary=[];reference=[]
    for key in sorted(data):
        a=data[key];prefix=(key+'|'+str((a.dtype.str,a.shape))).encode()
        primary.append(prefix+a.tobytes())
        fmt='d' if a.dtype.kind=='f' else 'q' if a.dtype.kind=='i' else '?'
        reference.append(prefix+b''.join(struct.pack('<'+fmt,value) for value in a.ravel().tolist()))
    answer=b''.join(primary);assert answer==b''.join(reference);return answer

def query(data,index):
    own=int(data['candidate_packet'][index]);fid=int(data['candidate_flow'][index])
    pp=[];ff=[]
    for j in np.flatnonzero(data['packet_present']):
        pp.append(tuple(data['packet_base'][j])+ (float(j==own and own>=0),float(data['packet_flow'][j]==fid and fid>=0)))
    for j in np.flatnonzero(data['flow_present']):ff.append(tuple(data['flow_base'][j])+(float(j==fid and fid>=0),))
    return (tuple(data['x'][index]),tuple(data['x'][data['present']].mean(0)),tuple(sorted(pp)),tuple(sorted(ff)))

def fields(model,obs,ctx,view,data):
    packets=sorted(obs.packets,key=lambda p:(p.deadline,p.packet_id))
    assert int(data['packet_present'].sum())==len(packets) and int(data['flow_present'].sum())==len(obs.flows)
    flow_lookup={}
    for rank,packet in enumerate(packets):
        row=data['packet_base'][rank]
        assert round(row[0]*model.ticks_per_ms)==ctx.tick-packet.generation
        assert round(row[1]*model.ticks_per_ms)==packet.deadline-ctx.tick and round(row[2]*model.ticks_per_ms)==packet.ready-ctx.tick
        assert round(row[3]*ctx.budget_bits)==model.pdu_bits(packet.payload) and row[4]*model.max_attempts==packet.attempts
        assert row[5]==packet.acknowledged and row[6]==packet.feedback_pending and row[8]==(packet.predicted_delivery is not None)
        if packet.predicted_delivery is not None:assert round(row[7]*model.ticks_per_ms)==packet.predicted_delivery-ctx.tick
        assert row[9]==(packet.packet_id in obs.candidate_ids) and row[10]==rank/16
        flow_lookup[packet.flow_id]=int(data['packet_flow'][rank])
        windows=[o for o in model.opportunities(ctx.tick+2*model.calendar_period_ticks) if o.start_tick>=ctx.tick][:4]
        for k,o in enumerate(windows):
            expected=not packet.acknowledged and not packet.feedback_pending and packet.attempts<model.max_attempts and packet.ready<=o.start_tick and model.pdu_bits(packet.payload)<=o.budget_bits and model.optimistic_delivery(o.end_tick)<=packet.deadline
            assert row[12+k]==expected
    # All 7020 source flows have a current known packet; inactive-flow controls below are separate.
    for v,safe in zip(obs.flows,view.time_masks):
        index=flow_lookup[v.contract.flow_id];row=data['flow_base'][index];c=v.contract
        assert row[0]==c.has_time and round(row[1]*model.ticks_per_ms)==c.period and round(row[2]*model.ticks_per_ms)==c.deadline
        assert row[3]==c.payload/20 and row[4]==float(c.epsilon) and row[5]==(c.survival/c.period if c.survival is not None else 0)
        assert row[6]==(float(c.eta) if c.eta is not None else 0) and row[7]==float(v.Z) and row[8]==(float(v.Y/c.period) if v.Y is not None else 0)
        assert row[9]==safe and round(row[10]*c.period)==ctx.tick-v.watermark
        assert row[12]==(v.first_missed_deadline is not None) and row[14]==(v.last_timely_delivery is not None)
        if v.first_missed_deadline is not None:assert round(row[11]*c.period)==ctx.tick-v.first_missed_deadline
        if v.last_timely_delivery is not None:assert round(row[13]*c.period)==ctx.tick-v.last_timely_delivery
        assert row[15]==v.N and row[16]==v.M and round(row[17]*c.period)==v.U and row[18]==v.pending_intervals and row[19]==float(v.ewma)
    for j,p in enumerate(ctx.candidates):
        assert data['candidate_packet'][j]==next(k for k,q in enumerate(packets) if q.packet_id==p.packet_id)
        assert data['candidate_flow'][j]==flow_lookup[p.flow_id]

def main():
    if OUT.exists():raise FileExistsError('one full relation cross check')
    parent=read(PARENT/'delivery_manifest.json');verify(parent['bindings'],parent['external'])
    entry=dict(bindings=dict(parent['bindings']),external=parent['external'],states=7020,
        inherited_parameter_positions=2,new_value_witness_positions=1,new_O_queries=0,new_training=False,automatic_retries=0)
    for p in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);start=monotonic();torch.set_num_threads(1)
    try:
        model=load_model_config(require_verified_gates=False);rows=sources();groups=defaultdict(list);stored=[];checks=[];within=[]
        full_proxy_rows=0;two_margin_rows=0;legal_actions=0;point_errors=[]
        for index,r in enumerate(rows):
            if monotonic()-start>180:raise TimeoutError('complete public table clock')
            obs,ctx=restore(r['obs'],r['ctx']);view=safety(model,obs,ctx)
            assert list(view.mask)==r['mask'] and [list(h) for h in view.H]==r['H']
            if 'time_masks' in r:assert list(view.time_masks)==r['time_masks']
            data=encode(model,obs,ctx,view);fields(model,obs,ctx,view,data);key=buffers(data);stored.append(data)
            legal=[j for j,ok in enumerate(r['mask']) if ok];legal_actions+=len(legal);g=list(map(F,r['guidance']));best=max(g[j] for j in legal)
            current_classes=defaultdict(list)
            for j in legal:current_classes[query(data,j)].append(j)
            reps=[min(v,key=lambda j:(ctx.candidates[j].deadline_tick if j<len(ctx.candidates) else 10**30,view.actions[j])) for v in current_classes.values()]
            greedy_bound=best-max(g[j] for j in reps);random_bound=best-max(sum((g[j] for j in v),F())/len(v) for v in current_classes.values())
            if greedy_bound>0 or random_bound>0:within.append(dict(index=index,greedy_bound=str(greedy_bound),random_bound=str(random_bound)))
            groups[(key,tuple(sorted(legal,key=lambda j:(ctx.candidates[j].deadline_tick if j<len(ctx.candidates) else 10**30,view.actions[j]))))].append(index)
            if len({g[j] for j in legal})>1:
                # Original zero-logit current greedy tie; full raw proxy row count, excluding target/loss/norm.
                a=min(legal,key=lambda j:(ctx.candidates[j].deadline_tick if j<len(ctx.candidates) else 10**30,view.actions[j]))
                regret={j:best-g[j] for j in legal};witness=sum(regret[j]>regret[a] for j in legal)
                high=int(any(regret[j]>F(1,20) for j in legal))
                full_proxy_rows+=witness+int(view.critical)*(1+high)
                two_margin_rows+=1 if len(legal)==2 and view.critical else witness+int(view.critical)*(1+high)
            checks.append(dict(index=index,family=r['family'],source_index=r['index'],public_fields_verified=True,
                packet_nodes=int(data['packet_present'].sum()),flow_nodes=int(data['flow_present'].sum()),query_classes=len(current_classes),legal=len(legal)))
        aliases=[]
        for ids in groups.values():
            common=None
            for i in ids:
                r=rows[i];g=list(map(F,r['guidance']));legal=[j for j,ok in enumerate(r['mask']) if ok];best=max(g[j] for j in legal)
                optimal={j for j in legal if g[j]==best};common=optimal if common is None else common&optimal
            if not common:aliases.append(ids)
        with np.load(PARENT/'untrained_parameters_and_logits.npz',allow_pickle=False) as h:params={k:h[k].copy() for k in h.files}
        policy=Policy();value=Value();assert sum(p.numel() for p in policy.parameters())==4529 and sum(p.numel() for p in value.parameters())==3665
        forward_hashes={}
        for position in ('initial','witness'):
            policy.load_state_dict({k:torch.tensor(params[position+'_policy_'+k]) for k in policy.state_dict()})
            value.load_state_dict({k:torch.tensor(params[position+'_value_'+k]) for k in value.state_dict()})
            ph=hashlib.sha256();vh=hashlib.sha256()
            for first in range(0,len(stored),64):
                data=pack(stored[first:first+64])
                with torch.no_grad():z=policy(data).numpy();v=value(data).numpy()
                assert np.isfinite(z[data['mask'].numpy()]).all() and np.isfinite(v).all()
                ph.update(z.tobytes());vh.update(v.tobytes())
            forward_hashes[position]=dict(policy=ph.hexdigest(),value=vh.hexdigest())
        # Count preservation: one/two identical inactive public flows, no known packets.
        empty=[]
        op=next(model.opportunities(model.calendar_period_ticks));ctx=Context(op.start_tick,op.opportunity_id,op.end_tick,op.rb_indices,op.budget_bits,(),(),0,())
        for number in (1,2):
            observer=CausalObserver([make_contract('F'+str(i),'B') for i in range(number)],model);obs=observer.refresh(ctx)
            empty.append(encode(model,obs,ctx,safety(model,obs,ctx)))
        mean=MeanValue();sumvalue=Value()
        with torch.no_grad():
            for p in sumvalue.parameters():p.zero_()
            sumvalue.flow[0].bias[0]=1;sumvalue.flow[2].weight[0,0]=1
            sumvalue.head[0].weight[0,43]=1;sumvalue.head[2].weight[0,0]=1;sumvalue.head[4].weight[0,0]=1
        mean.load_state_dict(sumvalue.state_dict())
        with torch.no_grad():mean_values=mean(pack(empty)).numpy();sum_values=sumvalue(pack(empty)).numpy()
        assert mean_values[0]==mean_values[1] and sum_values[0]!=sum_values[1]
        save_at(OUT,'value_count_witness.npz',dict(**{k:v.detach().numpy() for k,v in sumvalue.state_dict().items()},mean=mean_values,sum=sum_values))
        obs,ctx=restore(rows[-3]['obs'],rows[-3]['ctx']);view=safety(model,obs,ctx);data=encode(model,obs,ctx,view)
        reversed_obs=replace(obs,packets=tuple(reversed(obs.packets)))
        assert buffers(data)==buffers(encode(model,reversed_obs,ctx,safety(model,reversed_obs,ctx)))
        negative=[]
        for label,wrong in (
            ('stale_tick',replace(obs,tick=obs.tick-1)),
            ('over_packet_budget',replace(obs,packets=tuple(replace(obs.packets[0],packet_id='extra'+str(i)) for i in range(17)))),
            ('over_flow_budget',replace(obs,flows=tuple(replace(obs.flows[0],contract=replace(obs.flows[0].contract,flow_id='extra'+str(i))) for i in range(9))))):
            try:encode(model,wrong,ctx,view)
            except ValueError:negative.append(label)
            else:raise AssertionError('unsupported public table accepted')
        save_at(OUT,'public_table_7020.npz',{k:np.stack([r[k] for r in stored]) for k in stored[0]})
        exact=workspace_bytes(4530,full_proxy_rows+7);reduced=workspace_bytes(4530,two_margin_rows+7)
        write_at(OUT,'checks.json',checks)
        analysis=dict(states=7020,legal_action_queries=legal_actions,query_architecture_forced_regret_cases=within,
            exact_table_input_groups=len(groups),conflicting_table_groups=aliases,standard_struct_buffer_checks=7020,
            independent_public_field_checks=7020,all_source_H_masks_reproduced=True,
            policy_parameters=4529,value_parameters=3665,forward_hashes=forward_hashes,counters=COUNTS,
            value_mean_count_witness=mean_values.tolist(),value_sum_count_witness=sum_values.tolist(),
            controls=negative+['public_packet_order_invariance'],raw_proxy_structural_rows=full_proxy_rows,
            proposed_two_action_margin_rows=two_margin_rows,full_raw_workspace_estimate=exact,two_margin_workspace_estimate=reduced,
            worker_memory_limit=3221225472,workspace_does_not_include_full_process=True,
            total_positions_evaluated=3,inherited_numeric_positions=2,new_value_parameter_positions=1,
            new_O_queries=0,new_autograd_calls=0,new_solver_calls=0,new_optimizer_steps=0,new_environment_rollouts=0,new_adoptions=0,
            old_29_window_executed=False,new_architecture_all_column_derivatives_verified=False,
            global_float_identifiability_proven=False,method_increment_verified=False,G8_original=False,G8_claims_closure=True,
            execution_seconds=monotonic()-start)
        write_at(OUT,'analysis.json',analysis);write_at(OUT,'decision.json',dict(passed=True,status='FULL_PUBLIC_TABLE_7020_SOURCE_CROSS_CHECKED',
            finite_query_forced_regret_cases=len(within),finite_table_alias_groups=len(aliases),sum_preserves_flow_count_witness=True,
            native_budget_needs_representation_admission=True,G8_original=False))
        assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<128*1024**2
        verify(entry['bindings'],entry['external']);print({k:analysis[k] for k in ('states','legal_action_queries','exact_table_input_groups','raw_proxy_structural_rows','proposed_two_action_margin_rows','execution_seconds')},flush=True)
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,entry)

if __name__=='__main__':main()
