"""Matched finite ablations. Frozen PPO numerical update is inherited verbatim."""
import json
import math
from pathlib import Path
from r20_6g_tsn.experiments.stage8_protocol import PACK,DATA,scenarios,settings,runtime_bindings
from r20_6g_tsn.mechanisms.vq_environment import VQEnvironment
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.verification.stage7_integrity import write,sha
from .stage8_vq_runtime import Stage8PPO


def train(variant,seed,output,*,episodes=None,overrides=None):
    output.mkdir(parents=True,exist_ok=True)
    recipe=settings();recipe.update(overrides or {})
    c=load_model_config();actor=Stage8PPO(variant,seed=seed);env=VQEnvironment(c,variant,recipe)
    bound=runtime_bindings();bound['variant_settings']={k:recipe[k] for k in
        ('epsilon','update_weight','service_coefficient','initial_debt','penalty_coefficient','calibrated_confidence')}
    initial=actor.parameter_digest();initial_sha=actor.save(output/'initial.pt',bound)
    logs=[]
    for s in scenarios(DATA)[:episodes]:
        obs,info=env.reset(s,seed=recipe['training_trace_seed']);trajectory=[];rollout=[]
        while not info['terminated']:
            action,logp,value=actor.act(obs)
            nxt,reward,done,truncated,_=env.step(action)
            if truncated:raise ValueError('full episode drain required')
            trajectory.append({'observation':obs,'action':action,'log_prob':logp,'value':value,'reward':reward,'terminated':done})
            rollout.append({'tick':obs.tick,'features':list(obs.features),'action':action,'mask':list(obs.action_mask),
                'reward':reward,'old_value':value,'old_log_probability':logp,'terminated':done})
            obs=nxt;info={'terminated':done}
        report=env.report();updates=actor.update(trajectory)
        if any(not math.isfinite(v) for u in updates for v in u.values()):raise ValueError('NaN update')
        logs.append({'scenario':s.name,'decision_steps':len(trajectory),'metrics':report['metrics'],
            'training_return':report['mechanism_reward_sum'],'base_return':report['rl_reward_sum'],
            'vq_trajectory':report['vq_trajectory'],'settlements':report['proxy_settlements'],
            'reward_components':report['reward_components'],'action_trace':rollout,'update_log':updates,
            'invalid_actions':report['invalid_rl_actions']})
    last_sha=actor.save(output/'last.pt',bound);write(output/'logs.json',logs)
    manifest={'variant':variant,'seed':seed,'episodes':len(logs),'decision_steps':sum(r['decision_steps'] for r in logs),
        'updates':actor.updates,'initial_parameter_sha256':initial,'final_parameter_sha256':actor.parameter_digest(),
        'initial_sha256':initial_sha,'last_sha256':last_sha,'logs_sha256':sha(output/'logs.json'),'bindings':bound,
        'all_actions_legal':all(not r['invalid_actions'] for r in logs),
        'all_episodes_drained':all(r['metrics']['pending']==0 for r in logs),
        'all_numeric_updates_finite':all(math.isfinite(v) for r in logs for u in r['update_log'] for v in u.values()),
        'base_reward_matches_metrics':all(r['base_return']==r['metrics']['on_time'] for r in logs),
        'all_steps_26':all(r['decision_steps']==26 for r in logs),
        'proxy_miss_signal':sum(sum(s['M'] for s in r['settlements']) for r in logs),
        'pressure_signal_nonzero':any(c['pressure']!='0' for r in logs for c in r['reward_components']),
        'checkpoint_selection':'last_not_best','old_artifacts_modified':False}
    write(output/'manifest.json',manifest);return manifest


def main():
    recipe=settings();sanity=[]
    # Sanity first, independently initialized, then fresh full runs.
    for variant in recipe['variants']:
        path=PACK/'sanity'/variant
        result=train(variant,42,path,episodes=2)
        if not result['all_numeric_updates_finite'] or not result['all_actions_legal']:raise ValueError('failed sanity')
        sanity.append(result)
    results=[]
    for seed in recipe['training_seeds']:
        for variant in recipe['variants']:
            directory=PACK/'training'/variant/f'seed{seed}'
            if (directory/'manifest.json').exists():
                r=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
                if r['bindings']['stage8_runtime_hashes']!=runtime_bindings()['stage8_runtime_hashes']:
                    raise ValueError('existing run source changed; explicit new run version required')
            else:r=train(variant,seed,directory)
            results.append(r);print('trained '+variant+' seed '+str(seed),flush=True)
    repeats=[]
    for variant in recipe['variants']:
        directory=PACK/'training'/variant/'seed42_repeat'
        r=train(variant,42,directory);repeats.append(r)
        original=PACK/'training'/variant/'seed42'
        if any(sha(directory/f)!=sha(original/f) for f in ('initial.pt','last.pt','logs.json','manifest.json')):
            raise ValueError('same-seed bytes differ')
    sensitivity=[]
    for beta in recipe['sensitivity']['penalty_coefficient']:
        sensitivity.append(train('C',42,PACK/'sensitivity'/('beta_'+beta),overrides={'penalty_coefficient':beta}))
    summary={'results':results,'sanity':sanity,'repeats':repeats,'same_seed42_bytes_identical':True,
        'sensitivity':sensitivity,'matched_dataset_sha256':sha(DATA),
        'passed':all(r['all_actions_legal'] and r['all_episodes_drained'] and r['all_numeric_updates_finite'] and r['all_steps_26'] for r in results)}
    write(PACK/'training/review.json',summary)
    print(json.dumps({'passed':summary['passed'],'runs':len(results),'seeds':recipe['training_seeds']},indent=2))
    return 0 if summary['passed'] else 2


if __name__=='__main__':raise SystemExit(main())
