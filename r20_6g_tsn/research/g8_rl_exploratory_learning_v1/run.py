from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from .common import *
from .runtime import trial
from .learn import Learner,algebra_checks,load_networks
from ..g8_load_drift_v1.runtime import trial as recent_trial
from ..g8_legal_choice_review_v1.run import from_packets
from ..g8_relation_table_v1_2.run import restore
from ..stage8c4n.structure import safety
from ...model.config import load_model_config


def main():
    assert not OUT.exists();torch.set_num_threads(1)
    parent=BASE/'artifacts/g8_rl_public_expansion_v1/delivery_manifest.json'
    bindings=dict(read(parent)['bindings'])
    for name,digest in bindings.items():assert sha(ROOT/name)==digest
    for p in (parent,PROTO,*Path(__file__).parent.glob('*.py')):bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    assert read(BASE/'artifacts/g8_readonly_closure_v1/decision.json')['stop_condition_triggered']
    assert read(BASE/'artifacts/g8_rl_public_expansion_v1/decision.json')['exploratory_small_learning_recommended']
    write(OUT/'entry.json',dict(bindings=bindings,seeds=SEEDS,arms=ARMS,max_episodes=64,max_executions=580,
        wall_seconds=1800,old_branch_remains_stopped=True,validation_labels_used_for_training=False,
        primary_deployment='final greedy',F_alias='initial final-layer-zero plus unique recent prior proves greedy equivalence',
        final_training_retest_indices=list(range(8))))
    write(OUT/'algebra_checks.json',algebra_checks())
    learners={(a,s):Learner(s,a) for s in SEEDS for a in ARMS}
    for s in SEEDS:
        assert learners['noVQ',s].initial_actor==learners['VQ',s].initial_actor
        assert learners['noVQ',s].initial_critic==learners['VQ',s].initial_critic
    template=read(BASE/'artifacts/g8_load_drift_preflight_v1/tapes.json')[0]
    trains=[scenario(template,'train',i) for i in range(32)];write(OUT/'private_train_tapes.json',trains)
    budget=Budget();write(OUT/'clock.json',dict(started_monotonic=budget.started))
    records=[];baseline={}
    def execute(label,path,tape,nets=None,arm=None,greedy=True,metadata=None):
        budget.begin(label)
        trace=recent_trial(tape,'recent') if nets is None else trial(tape,nets,arm,greedy)
        values=from_packets(trace['packet_outcomes'],trace['metrics'])
        if metadata:trace['learning_metadata']=metadata
        store(path,trace)
        row=dict(label=label,path=path.relative_to(ROOT).as_posix(),sha256=sha(path),
            values={k:values[k] for k in KEYS},metadata=metadata or {},seconds=trace['seconds'])
        records.append(row)
        write(OUT/'completed'/f'{budget.count:03d}.json',rational(row))
        return trace,values
    try:
        for i,tape in enumerate(trains):
            _,v=execute(f'train_recent/{i}',OUT/'runs/baseline/train'/f'tape{i}.json.gz',tape,metadata=dict(split='train',index=i,kind='baseline'))
            baseline[i]=v
            if (i+1)%8==0:print(dict(phase='train_baseline',done=i+1,executions=budget.count,elapsed=budget.elapsed()),flush=True)
        write(OUT/'training_baselines.json',rational(baseline))
        def train_segment(learner,last):
            batch=[]
            for episode in range(learner.episodes+1,last+1):
                i=(episode-1)%32
                tr,v=execute(f'train/{learner.arm}/{learner.seed}/{episode}',
                    OUT/'runs/training'/learner.arm/f'seed{learner.seed}'/f'episode{episode}.json.gz',
                    trains[i],learner.nets,learner.arm,False,
                    dict(kind='training',split='train',index=i,episode=episode,arm=learner.arm,seed=learner.seed))
                delta=costs(v,baseline[i]);batch.append(dict(costs=delta,learning=tr['learning']))
                learner.episodes=episode
                if len(batch)==8:
                    learner.update(batch);batch=[]
                    print(dict(phase='training',arm=learner.arm,seed=learner.seed,episode=episode,
                        executions=budget.count,elapsed=budget.elapsed(),update=learner.logs[-1]['update'],
                        actor_changed=learner.logs[-1]['actor_changed'],accepted=learner.logs[-1]['accepted']),flush=True)
        for seed in SEEDS:
            for arm in ARMS:train_segment(learners[arm,seed],16)
        mechanism=[]
        for (arm,seed),learner in learners.items():
            path=learner.save('episode16')
            passed=(learner.episodes==16 and len(learner.logs)==2
                and parameter_hash(learner.nets.actor)!=learner.initial_actor
                and parameter_hash(learner.nets.critic)!=learner.initial_critic
                and all(np.isfinite(r[k]) for r in learner.logs for k in ('actor_gradient_norm','critic_gradient_norm','loss','critic_mse')))
            mechanism.append(dict(arm=arm,seed=seed,passed=passed,actor_changed=parameter_hash(learner.nets.actor)!=learner.initial_actor,
                critic_changed=parameter_hash(learner.nets.critic)!=learner.initial_critic,checkpoint_sha256=sha(path),logs=learner.logs))
        sample=load(OUT/'runs/training/noVQ/seed42/episode1.json.gz')
        model=load_model_config(require_verified_gates=False)
        for r in sample['learning']:
            row=sample['actions'][r['decision']];obs,ctx=restore(row['observation'],row['context']);view=safety(model,obs,ctx,use_dominance=False)
            x0,s0=features(obs,ctx,view,row['history'],row['baseline_action'],r['decision']-sample['intervention_start'],'noVQ')
            x1,s1=features(obs,ctx,view,row['history'],row['baseline_action'],r['decision']-sample['intervention_start'],'VQ')
            keep=[i for i in range(50) if i not in (*range(25,33),48,49)]
            assert np.array_equal(x0[:,keep],x1[:,keep]) and np.array_equal(s0[:25],s1[:25])
        gate=all(r['passed'] for r in mechanism)
        write(OUT/'mechanism_gate.json',dict(passed=gate,models=mechanism,executions=budget.count,
            feature_difference_only_explicit_VQ=True,gradient_algebra_passed=True,validation_labels_decoded=False,
            elapsed_seconds=budget.elapsed()))
        print(dict(MECHANISM_GATE=gate,executions=budget.count,elapsed=budget.elapsed()),flush=True)
        if not gate:
            write(OUT/'execution.json',dict(completed=False,stopped_at='mechanism16',started_executions=budget.count,
                training_executions=96,elapsed_seconds=budget.elapsed(),no_automatic_retry=True));return
        for seed in SEEDS:
            for arm in ARMS:train_segment(learners[arm,seed],64)
        seals=[]
        for (arm,seed),learner in learners.items():
            path=learner.save('final64');seals.append(dict(arm=arm,seed=seed,path=path.relative_to(ROOT).as_posix(),sha256=sha(path)))
        write(OUT/'weights_seal.json',dict(models=seals,all_final_weights_sealed=True,executions=budget.count,
            validation_labels_decoded=False))
        assert budget.count==416
        validations=[scenario(template,'validation',i) for i in range(16)];write(OUT/'private_validation_tapes.json',validations)
        for i,tape in enumerate(validations):
            execute(f'validation_recent/{i}',OUT/'runs/baseline/validation'/f'tape{i}.json.gz',tape,
                metadata=dict(kind='baseline',split='validation',index=i))
        for seed in SEEDS:
            for arm in ARMS:
                nets,saved=load_networks(OUT/'weights'/f'{arm}_seed{seed}_final64.pt')
                for split,tt,ids in (('train',trains,range(8)),('validation',validations,range(16))):
                    before=parameter_hash(nets.actor)
                    for i in ids:
                        execute(f'final/{split}/{arm}/{seed}/{i}',OUT/'runs/final'/arm/f'seed{seed}'/split/f'tape{i}.json.gz',
                            tt[i],nets,arm,True,dict(kind='final',split=split,index=i,arm=arm,seed=seed))
                    assert before==parameter_hash(nets.actor)
                print(dict(phase='final_evaluation',arm=arm,seed=seed,executions=budget.count,elapsed=budget.elapsed()),flush=True)
        assert budget.count==576
        for name,digest in bindings.items():assert sha(ROOT/name)==digest
        write(OUT/'execution.json',dict(completed=True,started_executions=budget.count,training_executions=384,
            final_training_retests=48,final_validation_evaluations=96,fixed_review_replays_remaining=4,
            final_weights_unchanged=True,elapsed_seconds=budget.elapsed(),confirmation_access=False))
        print(read(OUT/'execution.json'),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc),started_executions=budget.count,elapsed_seconds=budget.elapsed(),
            stop_entire_experiment=True,no_automatic_retry=True));raise


if __name__=='__main__':main()
