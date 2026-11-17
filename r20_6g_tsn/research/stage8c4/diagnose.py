"""Post-run read-only diagnosis. No optimizer steps or certification reads."""
from fractions import Fraction as F
from statistics import mean
from time import perf_counter_ns
from rl_training.stage8c4_runtime import VectorLearner,torch,finite_stats
from r20_6g_tsn.research.stage8c3c.test_structured import fixture
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.adapters.scheduler_adapter import ScheduledSimulator
from r20_6g_tsn.baselines.base_scheduler import choose
from .common import ROOT,OUT,PRE,read,write,public_scenario,canonical

def main():
    data=read(OUT/'development_results.json');scenarios={s['id']:s for s in read(PRE/'development_traces.json')};reports=[];kernel=[]
    definitions={
        'A_Z_vs_Y':dict(deadlines=(92160,80640),classes=('B','A'),z=(2,1),y=(0,491520),generations=(61440,49920),first=(None,19200),origin=61440,L=1),
        'B_unrepayable':dict(deadlines=(7687,19200),z=(5,2),L=1),
        'C_survival_vs_avg':dict(deadlines=(80640,92160),classes=('A','B'),z=(F(1,2),F(3,5)),y=(61440,0),generations=(49920,61440),first=(19200,None),origin=61440,L=1),
        'D_joint_two_UL':dict(deadlines=(30720,)*3,z=(F(11,10),1,1),L=2),
        'E_externality':dict(deadlines=(61440,56400,56400),z=(F(11,10),1,1))}
    expected=('B','B','A','A','B')
    for run in data['runs']:
        if run['variant']!='A5':continue
        seed=run['seed'];learner=VectorLearner.load(OUT/f'checkpoints/A5_{seed}_last.pt')
        allsteps=[];costpositions=[];ylog=[];cpur=[];encodergrad=[]
        release_account=dict(growth=0,decline=0,positive_U_reports=0,reports=0);td_rows=[]
        for num in range(1,7):
            episode=read(OUT/f'runs/A5/{seed}/episode_{num}.json');scenario=scenarios[episode['trace']]
            flows=episode['decisions'][0]['observation']['flows'];index={v['contract']['flow_id']:j for j,v in enumerate(flows)}
            size=(len(episode['transitions']),len(flows));zs=torch.zeros(size,dtype=torch.float64);ys=torch.zeros_like(zs)
            rs=torch.tensor([s['on_time_reward'] for s in episode['transitions']],dtype=torch.float64)
            for t,step in enumerate(episode['transitions']):
                for label in step['vector_costs']:
                    j=index[label['flow_id']];zs[t,j]+=float(F(label['average_channel']))
                    if label['time_normalized'] is not None:ys[t,j]+=float(F(label['time_normalized']))
            value_r=torch.tensor([r['critic']['reward'] for r in episode['decisions']],dtype=torch.float64)
            value_z=torch.tensor([r['critic']['average'] for r in episode['decisions']],dtype=torch.float64)
            value_y=torch.tensor([r['critic']['availability'] for r in episode['decisions']],dtype=torch.float64)
            mask=torch.tensor(episode['decisions'][0]['critic']['time_mask'],dtype=torch.bool)
            one_step=lambda signal,value:signal+.9*torch.cat((value[1:],torch.zeros_like(value[:1])),0)-value
            td_rows.append(dict(episode=num,reward=finite_stats(one_step(rs,value_r)),
                average=finite_stats(one_step(zs,value_z)),availability=finite_stats(one_step(ys,value_y)[:,mask]),
                terminal_bootstrap=0,scope='actual one-step pre-update TD, gamma=.9; separate from GAE-target fitting residual'))
            raw_time={}
            for label in episode['vector_costs']:
                if not label['time_channel_mask']:continue
                fid=label['flow_id'];old=raw_time.get(fid,F(0));g=F(label['time_channel']);new=max(F(0),old+g)
                release_account['growth']+=new>old;release_account['decline']+=new<old
                release_account['positive_U_reports']+=g>0;release_account['reports']+=1;raw_time[fid]=new
            if any(raw_time.get(v['flow'],F(0))!=F(v['Y']) for v in episode['metrics']['flows'] if v['traffic_class']=='A'):
                raise ValueError('raw release Y integral differs from final reported debt')
            for row,step in zip(episode['decisions'],episode['transitions']):
                mask=row['O']['legal_mask'];available=sum(mask);packets=sum(a!='idle' and ok for a,ok in zip(row['O']['action_ids'],mask))
                allsteps.append(dict(available=available,packets=packets,mask=mask,u=row['actor']['utility'],G=row['actor']['guidance']))
                for label in step['vector_costs']:
                    if F(label['average_channel'])>0 or (label['time_normalized'] is not None and F(label['time_normalized'])>0):
                        costpositions.append(dict(tick=row['tick'],flow=label['flow_id'],free_actions=available,
                            nonempty_candidates=packets,avg=F(label['average_channel']),Y=F(label['time_normalized']) if label['time_normalized'] is not None else None,
                            release_delay=label['release_tick']-step['action_tick']))
            previous={}
            for row in episode['debt_trajectory']:
                for flow in row['flows']:
                    y=F(flow['Y']) if flow['Y'] is not None else None
                    if y is None:continue
                    old=previous.get(flow['id'],F(0));ylog.append(dict(nonzero=y>0,grow=y>old,decline=y<old));previous[flow['id']]=y
            steps=episode['decisions'];actions={r['tick']:r['action'] for r in steps}
            class Replay:
                name='offline frozen action physical-kernel timing';complexity='O(1)'
                def select(self,ctx):return choose(ctx,next((p for p in ctx.candidates if p.packet_id==actions[ctx.tick]),None),'fixed action replay')
            model=load_model_config(require_verified_gates=False);_,packets=public_scenario(scenario)
            sim=ScheduledSimulator(model,Replay(),scenario['private_TB_outcomes']);sim.add_trace(packets)
            start=perf_counter_ns();sim.run();ns=perf_counter_ns()-start
            original={r['packet_id']:r for r in episode['physical_events'] if r['event']=='packet_delivered'}
            # Original event details carry delivery ticks in the common log.
            identical=sum(p.on_time for p in sim.packets.values())==episode['metrics']['on_time']
            # Compare physical event subsequence completely, excluding wrapper-only monitors (not in sim.log).
            physical_events_equal=canonical(sim.log)==canonical(episode['physical_events'])
            kernel.append(dict(seed=seed,episode=num,G4_replay_ns=ns,packet_metrics_equal=identical,
                physical_events_equal=physical_events_equal,report_events_excluded=True))
            cpur.append(episode['CPU'])
            encodergrad+= [sum(v['norm'] for k,v in g['actor'].items() if k.startswith('physical_encoder')) for g in episode['update']['gradients']]
        spans=[]
        for r in allsteps:
            us=[u for u,ok in zip(r['u'],r['mask']) if ok];gs=[g for g,ok in zip(r['G'],r['mask']) if ok]
            if len(us)>1:spans.append((max(us)-min(us),max(gs)-min(gs)))
        conflicts=[]
        with torch.no_grad():
            for (name,kw),target in zip(definitions.items(),expected):
                obs,ctx,O=fixture(**kw);out=learner.actor(obs,O,ctx);action=learner.actor.action(out,O,greedy=True)
                conflicts.append(dict(name=name,action=action,expected=target,direction_preserved=action==target,
                    guidance=out['guidance'].tolist(),utility=out['utility'].tolist(),H_legal=O.legal_mask[O.action_ids.index(action)]))
        elapsed=sum(c['collection_ns'] for c in cpur);ons=sum(c['O_ns'] for c in cpur);forward=sum(c['actor_ns'] for c in cpur)
        roles={k:sum(e['causal_roles']['summary'][k]['action_changed'] for e in run['evaluation']) for k in ('Z','Y','O')}
        replay_effects=[]
        for e in run['evaluation']:
            for cf in e['causal_outcome_replays']:
                yes=cf['with_guidance'];no=cf['without_at_tick']
                replay_effects.append(dict(trace=e['id'],role=cf['role'],tick=cf['tick'],
                    ontime_delta=yes['on_time']-no['on_time'],avg_excess_delta=yes['average_excess']-no['average_excess'],
                    time_excess_delta=yes['time_excess']-no['time_excess'],worst_delta=yes['worst_flow_miss']-no['worst_flow_miss']))
        reports.append(dict(seed=seed,decisions=len(allsteps),decision_classes=dict(empty=sum(r['packets']==0 for r in allsteps),
            single_legal_action=sum(r['available']==1 for r in allsteps),multiple_legal_actions=sum(r['available']>1 for r in allsteps)),
            positive_cost_placements=dict(total=len(costpositions),forced=sum(r['free_actions']==1 for r in costpositions),
                empty=sum(r['nonempty_candidates']==0 for r in costpositions),free=sum(r['free_actions']>1 for r in costpositions),rows=costpositions),
            Y=dict(nonzero_views=sum(x['nonzero'] for x in ylog),views=len(ylog),growth_observed=sum(x['grow'] for x in ylog),
                decline_observed=sum(x['decline'] for x in ylog),true_U=sum(e['update']['cost_labels']['true_unavailability_ticks'] for e in run['episodes']),
                positive_time_batches=sum(e['update']['cost_labels']['nonzero_time_batches'] for e in run['episodes']),
                release_updates=release_account),
            scale=dict(multiple_windows=len(spans),mean_utility_span=mean(x for x,y in spans),mean_guidance_span=mean(y for x,y in spans),
                G_over_10x_u=sum(y>10*x and y>0 for x,y in spans),u_over_10x_G=sum(x>10*y and x>0 for x,y in spans)),
            CPU=dict(collection_seconds=elapsed/1e9,O_seconds=ons/1e9,actor_seconds=forward/1e9,
                O_fraction_collection=ons/elapsed,update_seconds=sum(e['update']['update_ns'] for e in run['episodes'])/1e9,
                O_fraction_collection_plus_update=ons/(elapsed+sum(e['update']['update_ns'] for e in run['episodes'])),
                G4_offline_replay_seconds=sum(k['G4_replay_ns'] for k in kernel if k['seed']==seed)/1e9,
                residual_scope='original collection residual includes public observer, critic forward, monitor and Python dispatch; G4 measured separately'),
            encoder_nonzero_update_batches=sum(x>0 for x in encodergrad),total_batches=len(encodergrad),
            one_step_TD_before_updates=td_rows,
            role_counts=roles,matched_action_outcome_tests=replay_effects,conflicts=conflicts,
            rule_extra_ontime=sum(e['metrics']['on_time']-e['rule_metrics']['on_time'] for e in run['evaluation']),
            rule_action_changes=sum(e['different_from_rule'] for e in run['evaluation'])))
    write('mechanism_diagnosis.json',dict(training_steps_added=0,certification_executed=False,seeds=reports,
        G4_replays=kernel,post_outcome_counterfactual_scope='fixed executor trace after decision only; not online oracle action',
        role_overlap='Z and O effects are coupled and overlapping; counts cannot be added as independent benefits',
        residual_naming='Frozen update logs TD_residual_before/after are GAE-target-minus-value fitting residuals, not one-step TD. Actual one-step pre-update TD is independently computed here; old logs and code remain byte-for-byte.',
        evidence_boundary='small fixed development; no parameter search or held-out diagnosis'))
    print('Diagnosis complete; added optimizer steps 0; certification 0',flush=True)
if __name__=='__main__':main()
