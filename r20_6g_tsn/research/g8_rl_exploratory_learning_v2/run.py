from pathlib import Path
from time import monotonic
import threading
import os
import traceback
import numpy as np
import torch
from .common import *
from .runtime import trial
from .learn import Learner,load_networks
from .preflight import run as integration
from .audit import audit_trace
from .finish import finish
from ..g8_load_drift_v1.runtime import trial as recent_trial
from ...model.config import load_model_config

OLD=BASE/'artifacts/g8_rl_exploratory_learning_v1'


def main():
    assert not OUT.exists();torch.set_num_threads(1)
    preparation_started=monotonic()
    parent=OLD/'delivery_manifest.json';bindings=dict(read(parent)['bindings'])
    for name,digest in bindings.items():assert sha(ROOT/name)==digest
    prior=read(OLD/'decision.json');assert prior['started_executions']==33 and prior['optimizer_updates']==0
    assert read(BASE/'artifacts/g8_readonly_closure_v1/decision.json')['stop_condition_triggered']
    assert not (OLD/'private_validation_tapes.json').exists()
    for p in (parent,PROTO,*Path(__file__).parent.glob('*.py')):bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'entry.json',dict(bindings=bindings,prior_count=33,prior_elapsed_seconds=prior['run_elapsed_seconds'],
        source_version='v2 repaired public serialization; unchanged learner',seeds=SEEDS,arms=ARMS,
        max_executions=580,max_cumulative_seconds=1800,train_episodes_per_model=64,
        validation_indices=list(range(16)),train_retest_indices=list(range(8)),
        replay_spec=[['noVQ',42,0],['VQ',42,0],['VQ',44,15]],old_branch_remains_stopped=True,
        preparation_seconds=monotonic()-preparation_started))
    budget=Budget(prior['run_elapsed_seconds'])
    write(OUT/'clock.json',dict(started_monotonic=budget.started,prior_seconds=budget.prior_seconds))
    def hard_timeout():
        p=OUT/'watchdog_stop.json'
        p.write_text(__import__('json').dumps(dict(started_executions=budget.count,elapsed_seconds=budget.elapsed(),hard_stop=True)),encoding='utf-8')
        os._exit(124)
    timer=threading.Timer(max(.001,1800-budget.elapsed()),hard_timeout);timer.daemon=True;timer.start()
    learners={};records=[];failure=None;stage='interface_integration'
    model=load_model_config(require_verified_gates=False)
    trains=read(OLD/'private_train_tapes.json');baseline={int(i):{k:F(v) for k,v in vals.items()} for i,vals in read(OLD/'training_baselines.json').items()}
    template=read(BASE/'artifacts/g8_load_drift_preflight_v1/tapes.json')[0]
    assert trains==[scenario(template,'train',i) for i in range(32)]
    def execute(label,path,tape,nets=None,arm=None,greedy=True,metadata=None):
        budget.begin(label)
        tr=recent_trial(tape,'recent') if nets is None else trial(tape,nets,arm,greedy)
        values,checks=audit_trace(tr,tape,model,arm);budget.check()
        if metadata:tr['learning_metadata']=metadata
        store(path,tr)
        row=dict(label=label,path=path.relative_to(ROOT).as_posix(),sha256=sha(path),
            values={k:values[k] for k in KEYS},metadata=metadata or {},seconds=tr['seconds'],checks=checks)
        write(OUT/'completed'/f'{budget.count:03d}.json',rational(row));records.append(row)
        return tr,values
    try:
        integration(budget)
        # Baseline provenance is rechecked without executing it again.
        for i,tape in enumerate(trains):
            budget.check();tr=load(OLD/'runs/baseline/train'/f'tape{i}.json.gz')
            vals,_=audit_trace(tr,tape,model)
            assert all(vals[k]==baseline[i][k] for k in KEYS)
        write(OUT/'reused_baseline_review.json',dict(passed=True,traces=32,new_executions=0))
        learners={(arm,seed):Learner(seed,arm) for seed in SEEDS for arm in ARMS}
        for seed in SEEDS:
            assert learners['noVQ',seed].initial_actor==learners['VQ',seed].initial_actor
            assert learners['noVQ',seed].initial_critic==learners['VQ',seed].initial_critic
        def train_segment(learner,last):
            batch=[]
            for episode in range(learner.episodes+1,last+1):
                i=(episode-1)%32
                tr,v=execute(f'train/{learner.arm}/{learner.seed}/{episode}',
                    OUT/'runs/training'/learner.arm/f'seed{learner.seed}'/f'episode{episode}.json.gz',
                    trains[i],learner.nets,learner.arm,False,
                    dict(kind='training',split='train',index=i,episode=episode,arm=learner.arm,seed=learner.seed))
                batch.append(dict(costs=costs(v,baseline[i]),learning=tr['learning']));learner.episodes=episode
                if len(batch)==8:
                    budget.check();learner.update(batch);batch=[];budget.check()
                    print(dict(phase='training',arm=learner.arm,seed=learner.seed,episode=episode,
                        cumulative_executions=budget.count,cumulative_seconds=budget.elapsed(),
                        accepted=learner.logs[-1]['accepted'],actor_changed=learner.logs[-1]['actor_changed']),flush=True)
        stage='mechanism16'
        for seed in SEEDS:
            for arm in ARMS:train_segment(learners[arm,seed],16)
        mechanisms=[]
        for (arm,seed),learner in learners.items():
            p=learner.save('episode16')
            changed=parameter_hash(learner.nets.actor)!=learner.initial_actor
            cchanged=parameter_hash(learner.nets.critic)!=learner.initial_critic
            passed=learner.episodes==16 and len(learner.logs)==2 and changed and cchanged and all(
                np.isfinite(r[k]) for r in learner.logs for k in ('actor_gradient_norm','critic_gradient_norm','loss','critic_mse'))
            mechanisms.append(dict(arm=arm,seed=seed,passed=passed,actor_changed=changed,critic_changed=cchanged,
                checkpoint_sha256=sha(p),accepted_updates=sum(r['accepted'] for r in learner.logs),logs=learner.logs))
        gate=all(r['passed'] for r in mechanisms)
        write(OUT/'mechanism_gate.json',dict(passed=gate,models=mechanisms,executions=budget.count,
            validation_used=False,feature_difference_only_explicit_VQ=True,cumulative_seconds=budget.elapsed()))
        print(dict(MECHANISM_GATE=gate,cumulative_executions=budget.count,cumulative_seconds=budget.elapsed()),flush=True)
        if not gate:raise RuntimeError('mechanism16 failed; no continuation')
        stage='training64'
        for seed in SEEDS:
            for arm in ARMS:train_segment(learners[arm,seed],64)
        seals=[]
        for (arm,seed),learner in learners.items():
            p=learner.save('final64');seals.append(dict(arm=arm,seed=seed,path=p.relative_to(ROOT).as_posix(),sha256=sha(p)))
        assert budget.count==417
        write(OUT/'weights_seal.json',dict(models=seals,all_final_weights_sealed=True,executions=budget.count,validation_used=False))
        stage='validation_baselines'
        validations=[scenario(template,'validation',i) for i in range(16)]
        write(OUT/'private_validation_tapes.json',validations)
        for i,tape in enumerate(validations):
            execute(f'validation_recent/{i}',OUT/'runs/baseline/validation'/f'tape{i}.json.gz',tape,
                metadata=dict(kind='baseline',split='validation',index=i))
        stage='final_evaluation'
        for seed in SEEDS:
            for arm in ARMS:
                nets,_=load_networks(OUT/'weights'/f'{arm}_seed{seed}_final64.pt')
                before=parameter_hash(nets.actor)
                for split,tt,ids in (('train',trains,range(8)),('validation',validations,range(16))):
                    for i in ids:
                        execute(f'final/{split}/{arm}/{seed}/{i}',OUT/'runs/final'/arm/f'seed{seed}'/split/f'tape{i}.json.gz',
                            tt[i],nets,arm,True,dict(kind='final',split=split,index=i,arm=arm,seed=seed))
                assert before==parameter_hash(nets.actor)
                print(dict(phase='final_evaluation',arm=arm,seed=seed,cumulative_executions=budget.count,cumulative_seconds=budget.elapsed()),flush=True)
        assert budget.count==577
        stage='fixed_replays'
        for arm,seed,i in (('noVQ',42,0),('VQ',42,0),('VQ',44,15)):
            nets,_=load_networks(OUT/'weights'/f'{arm}_seed{seed}_final64.pt')
            again,_=execute(f'replay/{arm}/{seed}/{i}',OUT/'replays'/arm/f'seed{seed}'/f'tape{i}.json.gz',
                validations[i],nets,arm,True,dict(kind='replay',split='validation',index=i,arm=arm,seed=seed))
            original=load(OUT/'runs/final'/arm/f'seed{seed}'/'validation'/f'tape{i}.json.gz')
            assert all(again[k]==original[k] for k in ('metrics','packet_outcomes','actual_decodes','radio_attempts','learning'))
            assert [{k:v for k,v in r.items() if k!='online_ns'} for r in again['actions']]==[
                {k:v for k,v in r.items() if k!='online_ns'} for r in original['actions']]
        assert budget.count==580
        stage='completed'
    except BaseException as exc:
        failure=dict(stage=stage,error=repr(exc),traceback=traceback.format_exc(),started_executions=budget.count,
            cumulative_seconds=budget.elapsed(),stop_entire_experiment=True,automatic_retry=False)
        write(OUT/'failure.json',failure);print(failure,flush=True)
        for learner in learners.values():learner.save('stopped')
    try:
        finish(budget,bindings,learners,records,stage,failure)
    finally:timer.cancel()


if __name__=='__main__':main()
