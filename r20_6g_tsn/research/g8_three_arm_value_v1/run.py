from pathlib import Path
from time import monotonic
from unittest.mock import patch
from dataclasses import replace
from fractions import Fraction as F
import sys
import numpy as np
import torch
from .core import OUT,PRE,CONFIG,PROTO,Learner,numerical,ORIGINAL_NUMERICAL
from ..g8_three_arm_mvp_v1 import core as engine
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha,parameter_hash,pack
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..g8_three_arm_mvp_v2.run import scenario
from ..g8_three_arm_mvp_review_v1.run import independent,KEYS
from ..g8_bc_continuation_v1.run import paired
from ..g8_stop_calibration_v1.run import content_hash
from ..stage8c4n.runtime import teacher_label
from ..stage8c4h.runtime import rule_action
from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
from ...structured_rl.opportunity import JointOpportunity

PARENT=BASE/'artifacts/g8_legal_choice_delivery_v1'


def bindings():
    parent=read(PARENT/'delivery_manifest.json');verify(parent['bindings'])
    result=dict(parent['bindings'])
    for p in (PARENT/'delivery_manifest.json',CONFIG,PROTO,*sorted(Path(__file__).parent.glob('*.py'))):
        result[p.relative_to(ROOT).as_posix()]=sha(p)
    return result


def fit(learner,demos):
    correct=total=0;multi_correct=multi_total=0;cross_correct=cross_total=0
    with torch.no_grad():
        for first in range(0,len(demos['target']),64):
            data={k:v[first:first+64] for k,v in demos['data'].items()}
            target=demos['target'][first:first+64]
            ok=learner.policy(data).argmax(-1)==target
            multi=data['mask'].sum(-1)>1
            cross=torch.tensor([len(set(row[row>=0].tolist()))>1 for row in data['candidate_flow']])
            correct+=int(ok.sum());total+=len(ok)
            multi_correct+=int(ok[multi].sum());multi_total+=int(multi.sum())
            cross_correct+=int(ok[cross].sum());cross_total+=int(cross.sum())
    return dict(rows=total,accuracy=correct/total,multiple_physical_choices=multi_total,
        multiple_choice_accuracy=multi_correct/multi_total if multi_total else None,
        cross_flow_choices=cross_total,cross_flow_accuracy=cross_correct/cross_total if cross_total else None)


def annotate(model,records):
    calc=OptimizedJointOpportunity(model);targets=[]
    for r in records:
        target,_,_,_,_=teacher_label(model,r['obs'],r['ctx'],r['view'],calc)
        assert r['table']['mask'][target]
        targets.append(target)
    return targets


def preflight():
    assert not PRE.exists()
    frozen=bindings();config=read(CONFIG);c=dict(config,seed=config['seeds'][0])
    write(PRE/'entry.json',dict(bindings=frozen,formal_training=False,input_arms=['A','B','C']))
    try:
        learners={a:Learner(a,c) for a in ('A','B','C')}
        assert len({parameter_hash(l.policy) for l in learners.values()})==1
        assert parameter_hash(learners['A'].value)==parameter_hash(learners['B'].value)
        assert all(l.policy.mode=='public_table' and sum(p.numel() for p in l.policy.parameters())==4529 for l in learners.values())
        tape=scenario(c,'g8_three_arm_value_v1_preflight',0)
        with patch.object(engine,'numerical',numerical):
            sim_a,ra,ta=engine.run(tape,learners['A'])
            sim_b,rb,tb=engine.run(tape,learners['B'])
        assert all(ta[k]==tb[k] for k in ('actions','metrics','packet_outcomes'))
        probe=Learner('B',c).policy
        with torch.no_grad():probe.head[-1].weight.copy_(torch.linspace(-.02,.02,16,dtype=torch.float64)[None,:])
        permutation_error=0.
        for r in rb:
            altered=replace(r['obs'],flows=tuple(replace(v,Z=v.Z+7,
                Y=v.Y+v.contract.period if v.Y is not None else None) for v in r['obs'].flows))
            a,_=numerical(sim_b.config,r['obs'],r['ctx'],'A')
            changed_a,_=numerical(sim_b.config,altered,r['ctx'],'A')
            b,_=numerical(sim_b.config,r['obs'],r['ctx'],'B')
            changed_b,_=numerical(sim_b.config,altered,r['ctx'],'B')
            assert all(np.array_equal(a[k],changed_a[k]) for k in a)
            assert any(not np.array_equal(b[k],changed_b[k]) for k in b)
            for key in a:
                aa,bb=a[key].copy(),b[key].copy()
                if key=='x':bb[:,18:22]=0.
                if key=='flow_base':bb[:,7:9]=0.
                assert np.array_equal(aa,bb),f'non-VQ difference: {key}'
            old,_=ORIGINAL_NUMERICAL(sim_b.config,r['obs'],r['ctx'],'B')
            with torch.no_grad():
                before,after=probe(pack([old]))[0],probe(pack([b]))[0]
                mask=b['mask'];err=float((before[mask]-after[mask]).abs().max())
                permutation_error=max(permutation_error,err)
                assert err<1e-12
        targets=annotate(sim_b.config,rb)
        reference=JointOpportunity(sim_b.config)
        reference_indices=sorted({0,max(range(128),key=lambda i:len(rb[i]['ctx'].candidates))})
        for index in reference_indices:
            r=rb[index];o=reference.calculate(r['obs'],r['ctx'])
            assert rule_action('B4',r['obs'],o,r['ctx'])==r['view'].actions[targets[index]]
        write(PRE/'A_trajectory.json',ta);write(PRE/'B_trajectory.json',tb)
        for arm,records,sim in (('A',ra,sim_a),('B',rb,sim_b)):
            u=learners[arm].update(records,sim)
            assert abs(u['signal_diagnostics']['terminal_business_J']-ta['metrics']['average_excess']-ta['metrics']['time_excess'])<1e-14
            write(PRE/f'{arm}_update.json',u)
        demos=dict(data=pack([r['table'] for r in rb]),target=torch.tensor(targets))
        write(PRE/'C_update.json',learners['C'].update(demos=demos,selected=torch.arange(128)))
        assert all(l.policy_steps==4 for l in learners.values())
        assert torch.equal(learners['B'].rng.get_state(),learners['C'].rng.get_state())
        write(PRE/'decision.json',dict(passed=True,A_explicit_debt_invariant=True,
            only_explicit_debt_fields_differ=True,shared_initial_policy_and_critic=True,
            original_full_table_semantic_parity_max_logit_error=permutation_error,
            actual_updates_all_arms=True,matched_B_C_permutations=True,
            teacher_labels=128,independent_teacher_reference_calls=len(reference_indices),formal_training=False))
        print(read(PRE/'decision.json'),flush=True)
    except BaseException as exc:
        write(PRE/'failure.json',dict(error=repr(exc)));raise
    finally:seal(PRE,frozen)


def checked_values(trace):
    v,_=independent(trace);v['business_J']=v['average_excess']+v['time_excess'];return v


def evaluate(learner,tapes,folder,clock):
    anchor=parameter_hash(learner.policy);rows=[]
    for i,tape in enumerate(tapes):
        clock();_,_,trace=engine.run(tape,learner,greedy=True)
        write(folder/f'tape{i}.json',trace);rows.append(checked_values(trace))
        assert trace['exact_O_calls']==0
    assert parameter_hash(learner.policy)==anchor
    return rows


def training():
    assert not OUT.exists() and read(PRE/'decision.json')['passed']
    verify(read(PRE/'delivery_manifest.json')['bindings'])
    frozen=bindings();frozen[(PRE/'delivery_manifest.json').relative_to(ROOT).as_posix()]=sha(PRE/'delivery_manifest.json')
    config=read(CONFIG)
    write(OUT/'entry.json',dict(bindings=frozen,config=config,authorisation='user: 继续推进三臂方案，检验本项目研究价值',
        test_checkpoint=100,student_teacher_access=False,SLSQP=0,per_state_protection=False,rollback=False,
        new_initialization=True,old_continuation_zero_stop_unchanged=True,G8_original=False))
    begin=monotonic();costs=dict(RL_training=0.,teacher_labels=0.,BC_training=0.,curves=0.,testing=0.,teacher_reference=0.)
    def clock():
        assert monotonic()-begin<=config['wall_seconds'],'one registered wall cap; no restart'
    try:
        c0=dict(config,seed=config['seeds'][0])
        train=[scenario(c0,config['phases'][0],i) for i in range(config['episodes'])]
        curves=[scenario(c0,config['phases'][1],i) for i in range(config['curve_tapes'])]
        write(OUT/'development_tapes.json',dict(training=train,curve=curves))
        old=[]
        oldpaths=['g8_three_arm_mvp_v1/development_tapes.json','g8_three_arm_mvp_v2/development_tapes.json',
            'g8_bc_reward_contrast_v1/development_tapes.json','g8_bc_reward_recheck_v1/development_tapes.json',
            'g8_stop_calibration_v1/calibration_tapes.json']
        for name in oldpaths:
            raw=read(BASE/'artifacts'/name)
            if isinstance(raw,list):old.extend(raw)
            else:
                for key in ('training','evaluation'):old.extend(raw.get(key,[]))
        prior={content_hash(t) for t in old}
        fresh=[content_hash(t) for t in train+curves]
        assert len(set(fresh))==110 and not prior.intersection(fresh)
        final_models={};budgets={};curve_rows={};teacher_fits={};training_label_count=0
        with patch.object(engine,'numerical',numerical):
            for seed in config['seeds']:
                c=dict(config,seed=seed)
                learners={a:Learner(a,c) for a in ('A','B','C')}
                assert len({parameter_hash(l.policy) for l in learners.values()})==1
                assert parameter_hash(learners['A'].value)==parameter_hash(learners['B'].value)
                curve_rows[str(seed)]={};demo_data=[];targets=[]
                for arm,l in learners.items():
                    l.save(OUT/f'seed{seed}'/arm/'checkpoint0.pt',0)
                    start=monotonic()
                    curve_rows[str(seed)][arm]=[dict(episode=0,values=evaluate(l,curves,OUT/f'seed{seed}'/arm/'curve0',clock))]
                    costs['curves']+=monotonic()-start
                for arm in ('A','B'):
                    l=learners[arm]
                    for ep,tape in enumerate(train,1):
                        clock();start=monotonic()
                        sim,records,trace=engine.run(tape,l)
                        update=l.update(records,sim)
                        costs['RL_training']+=monotonic()-start
                        assert update['teacher_exposures']==0 and not update['teacher_used']
                        assert abs(update['signal_diagnostics']['terminal_business_J']-trace['metrics']['average_excess']-trace['metrics']['time_excess'])<1e-14
                        write(OUT/f'seed{seed}'/arm/'training'/f'episode{ep}.json',dict(episode=ep,update=update,trajectory=trace))
                        if arm=='B':
                            start=monotonic();label=annotate(sim.config,records);costs['teacher_labels']+=monotonic()-start
                            training_label_count+=128;demo_data.extend(r['table'] for r in records);targets.extend(label)
                            data=pack([r['table'] for r in records]);folder=OUT/f'seed{seed}'/'B_states';folder.mkdir(parents=True,exist_ok=True)
                            with (folder/f'episode{ep}.npz').open('xb') as stream:
                                np.savez_compressed(stream,**{k:v.numpy() for k,v in data.items()},target=np.asarray(label))
                        if ep in config['checkpoints']:l.save(OUT/f'seed{seed}'/arm/f'checkpoint{ep}.pt',ep)
                        if ep in (50,100):
                            start=monotonic();v=evaluate(l,curves,OUT/f'seed{seed}'/arm/f'curve{ep}',clock)
                            curve_rows[str(seed)][arm].append(dict(episode=ep,values=v));costs['curves']+=monotonic()-start
                        if ep%25==0:print(dict(seed=seed,arm=arm,episodes=ep,seconds=monotonic()-begin),flush=True)
                    budgets[f'{seed}/{arm}']=dict(policy_steps=l.policy_steps,value_steps=l.value_steps,
                        training_decisions=12800,teacher_labels=0,sample_exposures=25600)
                demos=dict(data=pack(demo_data),target=torch.tensor(targets));del demo_data
                assert len(targets)==12800
                l=learners['C']
                for ep in range(1,101):
                    clock();start=monotonic()
                    selected=torch.arange((ep-1)*128,ep*128)
                    u=l.update(demos=demos,selected=selected);costs['BC_training']+=monotonic()-start
                    write(OUT/f'seed{seed}'/'C'/'training'/f'episode{ep}.json',dict(episode=ep,update=u,
                        B_state_episode=ep,selected_start=(ep-1)*128,selected_stop=ep*128,new_environment_decisions=0))
                    if ep in config['checkpoints']:
                        l.save(OUT/f'seed{seed}'/'C'/f'checkpoint{ep}.pt',ep)
                        b=torch.load(OUT/f'seed{seed}'/'B'/f'checkpoint{ep}.pt',map_location='cpu',weights_only=True)
                        assert torch.equal(b['rng'],l.rng.get_state())
                    if ep in (50,100):
                        start=monotonic();v=evaluate(l,curves,OUT/f'seed{seed}'/'C'/f'curve{ep}',clock)
                        curve_rows[str(seed)]['C'].append(dict(episode=ep,values=v));costs['curves']+=monotonic()-start
                teacher_fits[str(seed)]=dict(training_B_states=fit(l,demos));del demos
                budgets[f'{seed}/C']=dict(policy_steps=l.policy_steps,value_steps=0,training_decisions=0,
                    teacher_labels=12800,teacher_exposures=l.teacher_exposures,sample_exposures=25600)
                for arm,l in learners.items():final_models[f'{seed}/{arm}']=l
            assert training_label_count==38400 and all(b['policy_steps']==400 for b in budgets.values())
            write(OUT/'pre_test_freeze.json',dict(main_checkpoint=100,
                final_policies={name:dict(policy_hash=parameter_hash(l.policy),checkpoint_hash=sha(OUT/f'seed{name.split("/")[0]}'/name.split('/')[1]/'checkpoint100.pt'))
                    for name,l in final_models.items()},all_training_completed=True,checkpoint_selection=False))
            test=[scenario(c0,config['phases'][2],i) for i in range(config['test_tapes'])]
            test_hashes=[content_hash(t) for t in test]
            assert len(set(test_hashes))==100 and not set(test_hashes).intersection(prior.union(fresh))
            write(OUT/'heldout_test_tapes.json',test)
            write(OUT/'partition_check.json',dict(old_tapes_compared=len(old),training_tapes=100,curve_tapes=10,
                heldout_test_tapes=100,all_contents_disjoint=True,test_generated_after_nine_final_policy_freeze=True,
                no_legacy_certification_access=True))
            rows={}
            for name,l in final_models.items():
                start=monotonic();rows[name]=evaluate(l,test,OUT/'test'/name,clock);costs['testing']+=monotonic()-start
                print(dict(test_policy=name,tapes=100,mean_J=float(np.mean([v['business_J'] for v in rows[name]])),seconds=monotonic()-begin),flush=True)
            initial=Learner('B',c0);start=monotonic()
            rows['initial']=evaluate(initial,test,OUT/'test/initial',clock);costs['testing']+=monotonic()-start
            ref_data=[];ref_targets=[];rows['teacher']=[];start=monotonic()
            for i,tape in enumerate(test):
                clock();_,records,trace=engine.run(tape,teacher=True)
                assert trace['exact_O_calls']==128
                write(OUT/'test/teacher'/f'tape{i}.json',trace)
                rows['teacher'].append(checked_values(trace));ref_data.extend(r['table'] for r in records)
                ref_targets.extend(r['target'] for r in records)
            costs['teacher_reference']+=monotonic()-start
            reference=dict(data=pack(ref_data),target=torch.tensor(ref_targets));del ref_data
            for seed in config['seeds']:teacher_fits[str(seed)]['heldout_teacher_states']=fit(final_models[f'{seed}/C'],reference)
            with (OUT/'heldout_teacher_states.npz').open('xb') as stream:
                np.savez_compressed(stream,**{k:v.numpy() for k,v in reference['data'].items()},target=reference['target'].numpy())
        means={name:{k:float(np.mean([v[k] for v in rr])) for k in (*KEYS,'business_J')} for name,rr in rows.items()}
        comparisons={}
        for seed in config['seeds']:
            s=str(seed);comparisons[s]={}
            for left,right in (('B','A'),('B','C'),('B','initial'),('C','initial')):
                name_left=f'{s}/{left}';name_right='initial' if right=='initial' else f'{s}/{right}'
                comparisons[s][f'{left}_minus_{right}']=paired(rows[name_left],rows[name_right])
        arm_means={arm:{key:float(np.mean([means[f'{s}/{arm}'][key] for s in config['seeds']])) for key in (*KEYS,'business_J')} for arm in ('A','B','C')}
        directions={}
        for pair in ('B_minus_A','B_minus_C','B_minus_initial','C_minus_initial'):
            effects=[comparisons[str(seed)][pair]['business_J']['mean'] for seed in config['seeds']]
            directions[pair]=dict(mean=float(np.mean(effects)),seed_effects=effects,
                negative_seeds=sum(d < -1e-14 for d in effects),positive_seeds=sum(d>1e-14 for d in effects),equal_seeds=sum(abs(d)<=1e-14 for d in effects))
        write(OUT/'analysis.json',dict(completed=True,means=means,arm_means=arm_means,paired_by_seed=comparisons,
            directions=directions,budgets=budgets,curve_values=curve_rows,C_teacher_fit=teacher_fits,
            teacher_training_labels=38400,teacher_test_reference_calls=12800,student_O_calls=0,
            final_test_environment_executions=1100,RL_training_environment_executions=600,
            curve_environment_executions=270,policy_training_steps_total=3600,costs_seconds=costs,
            seconds=monotonic()-begin,three_learning_seeds=True,single_load=True,G8_original=False))
        write(OUT/'decision.json',dict(execution_passed=True,completed_arms=3,learning_seeds=config['seeds'],
            explicit_VQ_J_direction_all_seeds=directions['B_minus_A']['negative_seeds']==3,
            RL_over_BC_J_direction_all_seeds=directions['B_minus_C']['negative_seeds']==3,
            RL_over_initial_J_direction_all_seeds=directions['B_minus_initial']['negative_seeds']==3,
            RL_necessity_certified=False,G8_original=False))
        print(dict(arm_means=arm_means,directions=directions,teacher_fit=teacher_fits,seconds=monotonic()-begin),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc),seconds=monotonic()-begin));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1:]==['--preflight']:preflight()
    elif sys.argv[1:]==['--train']:training()
    else:raise ValueError('choose --preflight or --train')
