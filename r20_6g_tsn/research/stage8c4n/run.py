"""Fixed-budget execution, no checkpoint selection or hyperparameter search."""
import sys
from rl_training.stage8c4n_learning import torch
from .common import *
from .runtime import run, summary, annotate
from ...model.config import load_model_config
from rl_training.stage8c4n_learning import Learner, phash

def compact(records):
    return [dict(features=r['features'],mask=r['mask'],target=r['target'],weight=r['weight']) for r in records]

def main():
    if integrity(): raise ValueError('frozen inputs changed')
    n1=read(OUT/'N1_review.json');assert n1['passed'] and n1['policy_optimizer_steps']==0
    c=read(CONFIG);torch.set_num_threads(c['torch_threads'])
    traces={s['id']:s for s in read(TRACES)};model=load_model_config(require_verified_gates=False)
    demopath=OUT/'teacher_data.pt'
    demos=[]; perconfig={}
    for sid in c['train']+c['validation']:
        name=sid.split('/')[-1];p=OUT/'teacher'/f'{name}.json'
        if not p.exists() or not demopath.exists():
            sim,records,elapsed=run(traces[sid],'B0')
            result=summary(sim,records,elapsed)
            write('teacher/'+name+'.json',dict(config=sid,**result))
            if sid in c['train']:perconfig[sid]=compact(records);demos.extend(perconfig[sid])
            print('teacher',name,'OT',result['metrics']['on_time_ratio'],flush=True)
        else:print('teacher cache',name,flush=True)
    if not demopath.exists():
        torch.save(dict(demos=demos,perconfig=perconfig,config_sha=sha(CONFIG)),demopath)
    data=torch.load(demopath,map_location='cpu',weights_only=False);assert data['config_sha']==sha(CONFIG)
    demos=data['demos'];perconfig=data['perconfig'];demo_steps=len(demos)
    write('teacher_dataset_manifest.json',dict(sha=sha(demopath),states=demo_steps,configs=c['train'],
        validation_labels_in_training=False,shared_B4_B5_B6_data=True,teacher_collection_env_steps=demo_steps))
    subset=sys.argv[sys.argv.index('--variant')+1] if '--variant' in sys.argv else None
    for variant in c['variants']:
        if subset and subset!=variant:continue
        for seed in c['seeds']:
            prefix=f'{variant}/seed{seed}'
            if (OUT/prefix/'complete.json').exists():continue
            learner=Learner(variant,seed,c);training_steps=0;teacher_queries=0;logs=[]
            for episode in range(c['episodes']+1):
                if episode in c['evaluation_episodes']:
                    checkpoint=OUT/prefix/f'checkpoint{episode}.pt'
                    checkpoint_sha=learner.save(checkpoint)
                    for sid in c['train']+c['validation']:
                        sim,records,elapsed=run(traces[sid],variant,learner,greedy=True)
                        result=summary(sim,records,elapsed)
                        write(prefix+f'/eval{episode}_{sid.split("/")[-1]}.json',dict(
                            variant=variant,seed=seed,episode=episode,config=sid,
                            split='train' if sid in c['train'] else 'validation',checkpoint_sha=checkpoint_sha,
                            policy_hash=phash(learner.policy),own_training_env_steps=training_steps,
                            total_training_env_steps=training_steps+(demo_steps if variant in ('B4','B5','B6') else 0),
                            on_policy_teacher_queries=teacher_queries,**result))
                    print(variant,seed,'checkpoint',episode,'own training steps',training_steps,flush=True)
                if episode==c['episodes']:break
                sid=c['train'][episode%len(c['train'])]
                if variant=='B5':
                    records=perconfig[sid];sim=None;result=None
                else:
                    sim,records,elapsed=run(traces[sid],variant,learner,greedy=False)
                    training_steps+=len(records)
                    if variant in ('B4','B6'):
                        annotate(records,model,variant);teacher_queries+=len(records)
                    elif variant=='B3':annotate(records,model,variant,full=False)
                    result=summary(sim,records,elapsed,audit=False)
                    write(prefix+f'/trajectory{episode+1}.json',dict(variant=variant,seed=seed,episode=episode+1,config=sid,**result))
                update=learner.update(records,sim,demos if variant in ('B4','B5','B6') else None,episode)
                log=dict(variant=variant,seed=seed,episode=episode+1,config=sid,update=update,
                         own_training_env_steps=training_steps,on_policy_teacher_queries=teacher_queries)
                logs.append(log);write(prefix+'/training.json',logs)
            restored=Learner.load(OUT/prefix/f"checkpoint{c['episodes']}.pt")
            assert phash(restored.policy)==phash(learner.policy)
            assert torch.equal(restored.action_rng.get_state(),learner.action_rng.get_state())
            write(prefix+'/complete.json',dict(variant=variant,seed=seed,episodes=c['episodes'],
                own_training_env_steps=training_steps,teacher_collection_env_steps=demo_steps if variant in ('B4','B5','B6') else 0,
                on_policy_teacher_queries=teacher_queries,optimizer_steps=learner.optimizer_steps,
                teacher_exposures=learner.teacher_exposures,checkpoint_roundtrip=True,
                policy_hash=phash(learner.policy),development_only=True,held_out_semantic_access=False))
    print('Registered N2 execution finished',flush=True)

if __name__=='__main__':main()
