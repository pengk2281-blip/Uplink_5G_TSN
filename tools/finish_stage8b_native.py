"""Successor raw-count audit and final record. Does not train/select a method."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from collections import defaultdict,Counter
from fractions import Fraction
import math
import re
import statistics as st
from tools.stage8b_common import OUT,WS,read,write,sha
from tools.run_stage8b_native import protected,bindings,protocol
from r20_6g_tsn.verification.stage7_readiness import verified_stage7


def raw_summary(r):
    f=defaultdict(lambda:[0,0]);n=o=0
    for p in r['packets'].values():
        n+=1;o+=int(p['on_time']);f[p['spec']['flow_id']][0]+=1;f[p['spec']['flow_id']][1]+=int(p['on_time'])
    if (n,o)!=(r['metrics']['generated'],r['metrics']['on_time']):raise ValueError('packet denominator disagreement')
    miss=[(N-O)/N for N,O in f.values()]
    excess=[max(0.,(N-O)/N-float(Fraction(r['active_targets'][flow]))) for flow,(N,O) in f.items()]
    return dict(primary=st.mean(excess),worst_flow_miss=max(miss),satisfied_fraction=sum(e<=1e-12 for e in excess)/len(excess),
        generated=n,on_time=o,flows={flow:dict(N=N,O=O,miss=(N-O)/N,epsilon=r['active_targets'][flow]) for flow,(N,O) in f.items()})


def analyze():
    planned=read(OUT/'development_review.json');p=protocol();records=defaultdict(dict);effects=defaultdict(Counter)
    components=defaultdict(lambda:dict(gain=[],slow=[],fast=[],changed_on_time=0,changed_miss=0))
    behavior=defaultdict(Counter)
    for path in sorted((OUT/'development/replays').glob('*.json')):
        r=read(path);key=f'{r["variant"]}:{r["policy_seed"]}';v=raw_summary(r)
        name=r['template']+':'+str(r['trace_seed']);records[name][key]=v
        bh=behavior[key]
        for obs,step in zip(r['active_observations'][:-1],r['active_cost_steps']):
            candidates=sum(obs['mask'][1:]);bh['windows']+=1;bh['with_candidates']+=candidates>0
            bh['idle_with_candidates']+=candidates>0 and step['action']==0
        for packet in r['packets'].values():
            bh['attempts']+=len(packet['attempts']);bh['packets']+=1;bh['never_sent']+=not packet['attempts']
            bh['undelivered']+=not packet['delivered'];bh['miss']+=not packet['on_time']
        if r['variant']=='NEW':
            seed=str(r['policy_seed']);effects[seed].update(r['native_effects']);co=components[seed]
            for obs,step,parts in zip(r['active_observations'][:-1],r['active_cost_steps'],r['policy_components']):
                for j,b in enumerate(obs['mask'][1:]):
                    if b:co['gain'].append(parts['k'][j]);co['slow'].append(parts['v'][j+1]);co['fast'].append(parts['u'][j+1])
                if parts['argmax_changed']:
                    pid=obs['candidates'][step['action']-1]['packet_id']
                    co['changed_on_time' if r['packets'][pid]['on_time'] else 'changed_miss']+=1
    avg={}
    for seed in p['training_seeds']:
        avg[str(seed)]={}
        for arm in p['arms']:
            rows=[d[f'{arm}:{seed}'] for d in records.values()]
            d={k:st.mean(r[k] for r in rows) for k in ['primary','worst_flow_miss','satisfied_fraction']}
            d['on_time_ratio']=sum(r['on_time'] for r in rows)/sum(r['generated'] for r in rows)
            if any(not math.isclose(v,planned['averages'][str(seed)][arm][k],abs_tol=1e-12) for k,v in d.items()):
                raise ValueError('independent primary/flow aggregate disagreement')
            avg[str(seed)][arm]=d
    training={}
    for seed in p['training_seeds']:
        m=read(OUT/'development/training/NEW'/f'seed{seed}'/'manifest.json');rows=[]
        for ep in m['rows']:
            fast=[u for u in ep['updates'] if u['branch']=='fast'];slow=[u for u in ep['updates'] if u['branch']=='slow']
            rows.append(dict(episode=ep['episode'],template=ep['template'],fast_updates=len(fast),slow_updates=len(slow),
                reward_value_loss=st.mean(u['value_loss'] for u in fast),cost_value_loss=st.mean(u['value_loss'] for u in slow),
                slow_surrogate=st.mean(u['policy_loss'] for u in slow),entropy=st.mean(u['entropy'] for u in fast),
                cost_advantage_sd=slow[0]['cost_advantage_sd'],max_abs_cost_advantage=slow[0]['max_abs_cost_advantage']))
        training[str(seed)]=rows
    component_stats={}
    for seed,co in components.items():
        stats={k:dict(mean=st.mean(co[k]),min=min(co[k]),max=max(co[k]),sd=st.pstdev(co[k])) for k in ['gain','slow','fast']}
        stats.update(changed_selected_eventually_on_time=co['changed_on_time'],changed_selected_eventually_miss=co['changed_miss'],
            meaning='outcome association; no unchosen-action potential outcome was observed')
        component_stats[seed]=stats
    value=dict(raw_counts_agree=True,cases=len(records),replays=len(list((OUT/'development/replays').glob('*.json'))),
        averages=avg,per_case=records,effects={k:dict(v) for k,v in effects.items()},training=training,
        component_stats=component_stats,
        behavior={k:dict(v) for k,v in behavior.items()},
        cause_scope='fixed instantaneous actor interventions prove a Z-to-logit path, not counterfactual performance attribution',
        PPO_architecture_root_cause_proved=False,cost_critic_convergence_proved=False,
        structured_Z_vs_E_C_tested=False,capacity_matched_to_old_MLP=False)
    write(OUT/'development_analysis.json',value);return value


def recovery():
    result=defaultdict(dict);p=protocol();h=p['training_horizon_ms']*30720
    for path in sorted((OUT/'recovery/replays').glob('*.json')):
        r=read(path);phases={}
        for phase in range(3):
            start=phase*h//3;end=(phase+1)*h//3;flows=defaultdict(lambda:[0,0]);n=on=0
            for packet in r['packets'].values():
                if start<=packet['spec']['generation_tick']<end:
                    n+=1;on+=int(packet['on_time']);f=packet['spec']['flow_id'];flows[f][0]+=1;flows[f][1]+=int(packet['on_time'])
            debt={};peak=0.
            for row in r['proxy_settlements']:
                if row['reported_at_tick']<=end:
                    debt[row['flow_id']]=float(Fraction(row['Z_after']));peak=max(peak,sum(debt.values()))
            excess=[max(0.,(N-O)/N-float(Fraction(r['active_targets'][f]))) for f,(N,O) in flows.items()]
            phases[str(phase)]=dict(N=n,O=on,on_time=on/n if n else None,primary=st.mean(excess) if excess else 0.,
                debt_at_phase_end=sum(debt.values()),cumulative_peak_debt=peak)
        result[r['template']][f'{r["variant"]}:{r["policy_seed"]}']=dict(summary=raw_summary(r),phases=phases,final_debt=r['final_debt'])
    value=dict(scope='already-seen 128ms training recovery traces; post-decision diagnostic, not held-out or selector',
        replays=sum(len(d) for d in result.values()),results=result)
    write(OUT/'recovery_analysis.json',value);return value


def final_review():
    n=protected();p=protocol();pre=read(OUT/'precommit.json');d=read(OUT/'development_review.json')
    train=read(OUT/'development/training_review.json');ev=read(OUT/'development/evaluation_review.json')
    rr=read(OUT/'recovery/evaluation_review.json');analysis=read(OUT/'development_analysis.json')
    tests={}
    for label in ['ordinary','formal']:
        text=(OUT/(label+'_tests.txt')).read_text(encoding='utf8')
        match=re.search(r'Ran (\d+) tests?',text)
        tests[label]=dict(passed=bool(re.search(r'^OK\s*$',text,re.M)),tests=int(match.group(1)) if match else None)
    no_cert=not any((OUT/s).exists() for s in ['held_out_dataset.json','freeze.json','certification_training_started.json','certification_review.json'])
    manifests=list((OUT/'development/training/NEW').glob('seed*/manifest.json'))
    valid_models=True
    for path in manifests:
        m=read(path)
        valid_models &= m['bindings']==bindings() and sha(path.parent/'last.pt')==m['checkpoint_sha256'] and m['episodes']==6
    g7=verified_stage7()
    checks=dict(protection=True,G1_G7=g7,precommit=pre['Go'] and pre['bindings']==bindings(),
        mechanism=read(OUT/'mechanism_tests.json')['passed'] and read(OUT/'counterfactuals.json')['passed'],
        finite_training=train['completed'] and len(train['runs'])==2 and valid_models and d['finite'],
        old_training_untouched=not train['old_training_performed'],fair_replay=ev['passed'] and ev['replays']==72 and rr['passed'] and rr['replays']==12,
        reload_exact=all(ev['reloads']) and all(rr['reloads']),raw_counts=analysis['raw_counts_agree'],
        ordinary_tests=tests['ordinary']['passed'],formal_tests=tests['formal']['passed'],no_certification_after_NoGo=d['Go'] or no_cert)
    files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='review.json')
    files+=list(WS.glob('docs/*STAGE8B*.md'))+[WS/'docs/VQ_NATIVE_RL_DESIGN_RATIONALE.md',WS/'configs/stage8b_vq_native.json']
    files += [ROOT/'tools/finish_stage8b_native.py']+[ROOT/s for s in pre['bindings']['sources']]
    value=dict(id=p['id'],valid=all(checks.values()),checks=checks,G1_G7=g7,G8=False,
        protected_files=n,tests=tests,new_tests=read(OUT/'mechanism_tests.json')['tests'],development_Go=d['Go'],
        held_out_executed=not no_cert,VQ_independent_performance_verified=False,
        stop_more_architectures=not d['Go'],old_routes='VQ-augmented PPO baselines',
        input_hashes={f.relative_to(ROOT).as_posix():sha(f) for f in files})
    write(OUT/'review.json',value)
    print(__import__('json').dumps({k:v for k,v in value.items() if k!='input_hashes'},ensure_ascii=False,indent=2))
    return value


if __name__=='__main__':
    if sys.argv[1]=='analyze':analyze();recovery()
    elif sys.argv[1]=='review':
        r=final_review();raise SystemExit(0 if r['valid'] else 2)
