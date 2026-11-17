from pathlib import Path
from time import monotonic
from unittest.mock import patch
import shutil
import sys
import numpy as np
import torch
from .core import OUT,PRE,OLD,CONFIG,PROTO,Learner,aligned_signal,ORIGINAL_SIGNAL,restore
from ..g8_three_arm_mvp_v1 import core as engine
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha,pack,parameter_hash
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..g8_three_arm_value_v1.core import numerical
from ..g8_three_arm_value_v1.run import annotate,evaluate,fit,checked_values
from ..g8_three_arm_mvp_v2.run import scenario
from ..g8_bc_continuation_v1.run import paired
from ..g8_three_arm_mvp_review_v1.run import KEYS


def bindings():
    parent=read(OLD/'delivery_manifest.json');verify(parent['bindings'])
    result=dict(parent['bindings'])
    for p in (OLD/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):result[p.relative_to(ROOT).as_posix()]=sha(p)
    return result


def preflight():
    assert not PRE.exists();frozen=bindings();start=monotonic()
    write(PRE/'entry.json',dict(bindings=frozen,recovery_from=50,last_completed=65,new_formal_training=False))
    try:
        config=read(CONFIG);c=dict(config,seed=43);train=read(OLD/'development_tapes.json')['training']
        l=restore(Learner('B',c),OLD/'seed43/B/checkpoint50.pt')
        with patch.object(engine,'numerical',numerical):
            for ep in range(51,66):
                sim,records,trace=engine.run(train[ep-1],l);old=read(OLD/f'seed43/B/training/episode{ep}.json')
                assert sim.tail_accounting_tick==c['accounting_horizon_ticks']
                a,ad=ORIGINAL_SIGNAL(sim,c['gamma'],c['accounting_horizon_ticks']);b,bd=aligned_signal(sim,c['gamma'],c['accounting_horizon_ticks'])
                assert torch.equal(a,b) and ad==bd
                for key in ('metrics','actions','packet_outcomes'):assert trace[key]==old['trajectory'][key]
                update=l.update(records,sim);assert update==old['update']
            l.save(PRE/'checkpoint65.pt',65)
            sim,records,trace=engine.run(train[65],l)
            assert sim.tail_accounting_tick>c['accounting_horizon_ticks']
            try:ORIGINAL_SIGNAL(sim,c['gamma'],c['accounting_horizon_ticks'])
            except AssertionError:pass
            else:raise AssertionError('original tail guard not reproduced')
            _,diag=aligned_signal(sim,c['gamma'],c['accounting_horizon_ticks'])
            assert abs(diag['terminal_business_J']-trace['metrics']['average_excess']-trace['metrics']['time_excess'])<1e-14
            write(PRE/'tail_episode66.json',dict(trajectory=trace,diagnostics=diag,
                physical_tail_events=[e for e in sim.log if e['tick']>=c['accounting_horizon_ticks']]))
            write(PRE/'tail_update66.json',l.update(records,sim))
        write(PRE/'decision.json',dict(passed=True,recovered_episode=65,normal_signals_bitwise_equal=True,
            fifteen_source_updates_identical=True,old_guard_reproduced=True,
            nominal_horizon=c['accounting_horizon_ticks'],actual_tail=sim.tail_accounting_tick,
            terminal_business_identity=True,extra_recovery_actor_updates=64,extra_recovery_critic_updates=64,
            extra_environment_executions=16,teacher_queries=0,seconds=monotonic()-start))
        print(read(PRE/'decision.json'),flush=True)
    except BaseException as exc:write(PRE/'failure.json',dict(error=repr(exc)));raise
    finally:seal(PRE,frozen)


def copy_tree(source,target):
    assert source.resolve().is_relative_to((BASE/'artifacts').resolve())
    assert target.resolve().is_relative_to(OUT.resolve()) and not target.exists()
    shutil.copytree(source,target)


def main():
    assert not OUT.exists() and read(PRE/'decision.json')['passed'];verify(read(PRE/'delivery_manifest.json')['bindings'])
    frozen=bindings();frozen[(PRE/'delivery_manifest.json').relative_to(ROOT).as_posix()]=sha(PRE/'delivery_manifest.json')
    config=read(CONFIG);write(OUT/'entry.json',dict(bindings=frozen,config=config,
        predecessor_failure_preserved=True,terminal_tail_reward_fix_only=True,new_initialization_family=True,
        carried_complete_policies=['42/A','42/B','42/C','43/A'],main_checkpoint=100,G8_original=False))
    begin=monotonic();costs=dict(RL_training=0.,teacher_labels=0.,BC_training=0.,curves=0.,testing=0.,teacher_reference=0.)
    def clock():assert monotonic()-begin<=config['wall_seconds']
    try:
        for seed in (42,43):
            for arm in ('A','B','C'):copy_tree(OLD/f'seed{seed}'/arm,OUT/f'seed{seed}'/arm)
            copy_tree(OLD/f'seed{seed}'/'B_states',OUT/f'seed{seed}'/'B_states')
        train=read(OLD/'development_tapes.json')['training'];curves=read(OLD/'development_tapes.json')['curve']
        write(OUT/'development_tapes.json',dict(training=train,curve=curves))
        models={};new_rl=0;new_c_rounds=0;new_labels=0;tail_updates=0
        with patch.object(engine,'numerical',numerical):
            for seed in config['seeds']:
                c=dict(config,seed=seed)
                for arm in ('A','B','C'):
                    folder=OUT/f'seed{seed}'/arm;l=Learner(arm,c)
                    if (folder/'checkpoint100.pt').exists():restore(l,folder/'checkpoint100.pt');models[f'{seed}/{arm}']=l;continue
                    if seed==43 and arm=='B':restore(l,PRE/'checkpoint65.pt');first=66
                    else:
                        first=1
                        if not (folder/'checkpoint0.pt').exists():l.save(folder/'checkpoint0.pt',0)
                        if not (folder/'curve0').exists():
                            start=monotonic();evaluate(l,curves,folder/'curve0',clock);costs['curves']+=monotonic()-start
                    if arm=='C':
                        data=[];target=[]
                        for ep in range(1,101):
                            with np.load(OUT/f'seed{seed}'/'B_states'/f'episode{ep}.npz',allow_pickle=False) as z:
                                data.append({k:torch.from_numpy(z[k]) for k in z.files if k!='target'});target.append(torch.from_numpy(z['target']))
                        demos=dict(data={k:torch.cat([x[k] for x in data]) for k in data[0]},target=torch.cat(target));del data
                    for ep in range(first,101):
                        clock();start=monotonic()
                        if arm=='C':
                            u=l.update(demos=demos,selected=torch.arange((ep-1)*128,ep*128));new_c_rounds+=1;costs['BC_training']+=monotonic()-start
                            record=dict(episode=ep,update=u,B_state_episode=ep,selected_start=(ep-1)*128,selected_stop=ep*128,new_environment_decisions=0)
                        else:
                            sim,records,trace=engine.run(train[ep-1],l);u=l.update(records,sim);new_rl+=1;costs['RL_training']+=monotonic()-start
                            tail_updates+=sim.tail_accounting_tick!=c['accounting_horizon_ticks']
                            assert abs(u['signal_diagnostics']['terminal_business_J']-trace['metrics']['average_excess']-trace['metrics']['time_excess'])<1e-14
                            record=dict(episode=ep,update=u,trajectory=trace)
                            if arm=='B':
                                start=monotonic();target=annotate(sim.config,records);new_labels+=128;costs['teacher_labels']+=monotonic()-start
                                states=pack([r['table'] for r in records]);statefolder=OUT/f'seed{seed}'/'B_states';statefolder.mkdir(parents=True,exist_ok=True)
                                with (statefolder/f'episode{ep}.npz').open('xb') as stream:np.savez_compressed(stream,**{k:v.numpy() for k,v in states.items()},target=np.asarray(target))
                        write(folder/'training'/f'episode{ep}.json',record)
                        if ep in config['checkpoints']:l.save(folder/f'checkpoint{ep}.pt',ep)
                        if arm=='C' and ep in config['checkpoints']:
                            bs=torch.load(OUT/f'seed{seed}'/'B'/f'checkpoint{ep}.pt',map_location='cpu',weights_only=True)
                            assert torch.equal(bs['rng'],l.rng.get_state())
                        if ep in (50,100):
                            start=monotonic();evaluate(l,curves,folder/f'curve{ep}',clock);costs['curves']+=monotonic()-start
                        if ep%25==0:print(dict(seed=seed,arm=arm,episode=ep,new_RL_episodes=new_rl,seconds=monotonic()-begin),flush=True)
                    models[f'{seed}/{arm}']=l
                assert len({parameter_hash(torch_policy(seed,a)) for a in ('A','B','C')})==1
            write(OUT/'pre_test_freeze.json',dict(main_checkpoint=100,all_training_completed=True,checkpoint_selection=False,
                final_policies={name:dict(policy_hash=parameter_hash(l.policy),checkpoint_hash=sha(OUT/f'seed{name.split("/")[0]}'/name.split('/')[1]/'checkpoint100.pt')) for name,l in models.items()}))
            c0=dict(config,seed=42);test=[scenario(c0,config['phases'][2],i) for i in range(100)]
            write(OUT/'heldout_test_tapes.json',test)
            from ..g8_stop_calibration_v1.run import content_hash
            old=[]
            for name in ('g8_three_arm_mvp_v1/development_tapes.json','g8_three_arm_mvp_v2/development_tapes.json','g8_bc_reward_contrast_v1/development_tapes.json','g8_bc_reward_recheck_v1/development_tapes.json','g8_stop_calibration_v1/calibration_tapes.json'):
                raw=read(BASE/'artifacts'/name);old.extend(raw if isinstance(raw,list) else raw.get('training',[])+raw.get('evaluation',[]))
            hashes=[content_hash(t) for t in test];prior={content_hash(t) for t in old+train+curves}
            assert len(set(hashes))==100 and not set(hashes).intersection(prior)
            write(OUT/'partition_check.json',dict(all_contents_disjoint=True,test_generated_after_nine_final_policy_freeze=True,
                old_tapes_compared=len(old),inherited_training_tapes=100,inherited_curve_tapes=10,heldout_test_tapes=100,no_legacy_certification_access=True))
            rows={}
            for name,l in models.items():
                start=monotonic();rows[name]=evaluate(l,test,OUT/'test'/name,clock);costs['testing']+=monotonic()-start
                print(dict(test_policy=name,tapes=100,J=float(np.mean([v['business_J'] for v in rows[name]])),seconds=monotonic()-begin),flush=True)
            start=monotonic();rows['initial']=evaluate(Learner('B',c0),test,OUT/'test/initial',clock);costs['testing']+=monotonic()-start
            data=[];target=[];rows['teacher']=[];start=monotonic()
            for i,tape in enumerate(test):
                clock();_,rr,tr=engine.run(tape,teacher=True);write(OUT/'test/teacher'/f'tape{i}.json',tr)
                rows['teacher'].append(checked_values(tr));data.extend(r['table'] for r in rr);target.extend(r['target'] for r in rr)
            costs['teacher_reference']+=monotonic()-start;held=dict(data=pack(data),target=torch.tensor(target));del data
            with (OUT/'heldout_teacher_states.npz').open('xb') as stream:np.savez_compressed(stream,**{k:v.numpy() for k,v in held['data'].items()},target=held['target'].numpy())
            fits={};curve_values={};budgets={}
            for seed in config['seeds']:
                data=[];target=[];curve_values[str(seed)]={}
                for ep in range(1,101):
                    with np.load(OUT/f'seed{seed}'/'B_states'/f'episode{ep}.npz',allow_pickle=False) as z:
                        data.append({k:torch.from_numpy(z[k]) for k in z.files if k!='target'});target.append(torch.from_numpy(z['target']))
                demos=dict(data={k:torch.cat([x[k] for x in data]) for k in data[0]},target=torch.cat(target));del data
                fits[str(seed)]=dict(training_B_states=fit(models[f'{seed}/C'],demos),heldout_teacher_states=fit(models[f'{seed}/C'],held))
                for arm in ('A','B','C'):
                    l=models[f'{seed}/{arm}'];assert l.policy_steps==400
                    budgets[f'{seed}/{arm}']=dict(policy_steps=400,value_steps=l.value_steps,sample_exposures=25600,teacher_labels=12800 if arm=='C' else 0)
                    curve_values[str(seed)][arm]=[dict(episode=ep,values=[checked_values(read(OUT/f'seed{seed}'/arm/f'curve{ep}'/f'tape{i}.json')) for i in range(10)]) for ep in (0,50,100)]
        means={name:{k:float(np.mean([r[k] for r in rr])) for k in (*KEYS,'business_J')} for name,rr in rows.items()};comparisons={}
        for seed in config['seeds']:
            comparisons[str(seed)]={}
            for left,right in (('B','A'),('B','C'),('B','initial'),('C','initial')):
                comparisons[str(seed)][f'{left}_minus_{right}']=paired(rows[f'{seed}/{left}'],rows['initial' if right=='initial' else f'{seed}/{right}'])
        arm_means={a:{k:float(np.mean([means[f'{s}/{a}'][k] for s in config['seeds']])) for k in (*KEYS,'business_J')} for a in ('A','B','C')};directions={}
        for key in ('B_minus_A','B_minus_C','B_minus_initial','C_minus_initial'):
            effects=[comparisons[str(s)][key]['business_J']['mean'] for s in config['seeds']]
            directions[key]=dict(mean=float(np.mean(effects)),seed_effects=effects,negative_seeds=sum(d < -1e-14 for d in effects),positive_seeds=sum(d>1e-14 for d in effects),equal_seeds=sum(abs(d)<=1e-14 for d in effects))
        write(OUT/'analysis.json',dict(completed=True,means=means,arm_means=arm_means,paired_by_seed=comparisons,directions=directions,
            budgets=budgets,curve_values=curve_values,C_teacher_fit=fits,teacher_training_labels=38400,teacher_test_reference_calls=12800,
            student_O_calls=0,RL_training_environment_executions=600,curve_environment_executions=270,final_test_environment_executions=1100,
            policy_training_steps_total=3600,new_RL_episodes=new_rl,inherited_RL_episodes=365,new_BC_rounds=new_c_rounds,inherited_BC_rounds=100,
            new_teacher_training_labels=new_labels,inherited_teacher_training_labels=21120,terminal_tail_updates=tail_updates,
            extra_recovery_actor_updates=64,extra_recovery_critic_updates=64,source_failed_trial_seconds=read(OLD/'failure.json')['seconds'],
            recovery_preflight_seconds=read(PRE/'decision.json')['seconds'],costs_seconds=costs,seconds=monotonic()-begin,
            G8_original=False,three_learning_seeds=True,single_load=True))
        write(OUT/'decision.json',dict(execution_passed=True,completed_arms=3,learning_seeds=config['seeds'],
            predecessor_failure_preserved=True,original_G8_passed=False,RL_necessity_certified=False))
        print(dict(arm_means=arm_means,directions=directions,teacher_fit=fits,seconds=monotonic()-begin),flush=True)
    except BaseException as exc:write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,frozen)


def torch_policy(seed,arm):
    l=Learner(arm,dict(read(CONFIG),seed=seed));l.policy.load_state_dict(torch.load(OUT/f'seed{seed}'/arm/'checkpoint0.pt',map_location='cpu',weights_only=True)['policy']);return l.policy


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1:]==['--preflight']:preflight()
    elif sys.argv[1:]==['--train']:main()
    else:raise ValueError('choose --preflight or --train')
