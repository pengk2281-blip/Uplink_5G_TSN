"""Independent raw-count development audit, recovery diagnostic, immutable review.

Does not train or select a new variant; never opens a held-out trace after NoGo.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from collections import Counter,defaultdict
from fractions import Fraction
import json
import math
import re
import statistics as st
from tools.audit_vq_interface import OUT,WS,read,write,sha
from tools.run_vq_interface import protocol,bindings,case,rollout,averages
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.rl.interfaces import Observation
from r20_6g_tsn.verification.stage7_readiness import verified_stage7
from rl_training.vq_interface_runtime import InterfacePPO
from rl_training.constraint_active_runtime import ActivePPO


def raw_summary(report):
    flows=defaultdict(lambda:[0,0]);n=on=0
    for packet in report['packets'].values():
        flow=packet['spec']['flow_id'];n+=1;on+=int(packet['on_time'])
        flows[flow][0]+=1;flows[flow][1]+=int(packet['on_time'])
    if (n,on)!=(report['metrics']['generated'],report['metrics']['on_time']): raise ValueError('denominator mismatch')
    excess=[];miss=[]
    for f,(N,O) in flows.items():
        epsilon=float(Fraction(report['active_targets'].get(f,'.1')))
        miss.append((N-O)/N);excess.append(max(0.,(N-O)/N-epsilon))
    return dict(primary=st.mean(excess),worst_flow_miss=max(miss),
        satisfied_fraction=sum(x<=1e-12 for x in excess)/len(excess),generated=n,on_time=on)


def summarize_development():
    p=protocol();records={};classes=defaultdict(Counter);actors={};replays=OUT/'development/replays'
    for seed in p['development_seeds']:
        folder=OUT/'development/training/L2_Z'/f'seed{seed}'
        actors[seed]=InterfacePPO.load(folder/'last.pt',expected_bindings=bindings('L2_Z'))
    for path in sorted(replays.glob('*.json')):
        r=read(path);arm=r['active_arm'] if 'interface' in r else 'Z0';seed=r['policy_seed'];raw=raw_summary(r)
        scenario=path.name.rsplit('_'+('L2_Z' if arm=='L2_Z' else arm)+'_'+str(seed),1)[0] if arm!='Z0' else path.name.rsplit('_Z0_',1)[0]
        # Use exact metadata rather than parsing ambiguous arm underscores.
        name='interface_active_'+r['template']+'_trace'+str(r['trace_seed'])
        records.setdefault(name,{})[f'{arm}:{seed}']=raw
        if arm!='L2_Z' or 'interface' not in r:continue
        actor=actors[seed]
        for obs,ps,step in zip(r['active_observations'][:-1],r['policy_probabilities'],r['active_cost_steps']):
            group=obs['decision_class'];counts=classes[str(seed),group];counts['windows']+=1
            features=tuple(obs['features'][:31]+[0.]*4+obs['features'][35:])
            probe=actor.probabilities(Observation(obs['tick'],features,tuple(obs['mask']),(),None))
            counts['history_argmax_changes']+=max(range(5),key=lambda j:ps[j])!=max(range(5),key=lambda j:probe[j])
            legal=[j for j,x in enumerate(obs['mask']) if x];q=obs['q_actions'];spread=max(q[j] for j in legal)-min(q[j] for j in legal)
            if spread>1e-12:
                counts['action_dependent_q_windows']+=1
                counts['selected_minimum_proxy_cost']+=q[step['action']]<=min(q[j] for j in legal)+1e-12
        for credit in r['packet_credit']:
            # Associations only: stochastic outcomes not unique scheduler causes.
            for exposure in credit['exposure_chain']:
                if exposure['reserve_lost_if_skipped']:
                    classes[str(seed),'exposure_associations']['reserve_exposures']+=1
                    classes[str(seed),'exposure_associations']['chosen_exposures']+=exposure['selected']
                    classes[str(seed),'exposure_associations']['miss_exposures']+=credit['miss']
    avg={}
    for seed in p['development_seeds']:
        avg[str(seed)]={}
        for arm in p['development_arms']:
            rows=[value[f'{arm}:{seed}'] for value in records.values()]
            avg[str(seed)][arm]=dict(primary=st.mean(x['primary'] for x in rows),
                worst_flow_miss=st.mean(x['worst_flow_miss'] for x in rows),
                satisfied_fraction=st.mean(x['satisfied_fraction'] for x in rows),
                on_time_ratio=sum(x['on_time'] for x in rows)/sum(x['generated'] for x in rows))
    planned=read(OUT/'development_review.json')
    for seed in p['development_seeds']:
        for arm in p['development_arms']:
            for key,value in avg[str(seed)][arm].items():
                if not math.isclose(value,planned['averages'][str(seed)][arm][key],abs_tol=1e-12):raise ValueError('independent metric disagreement')
    logs={}
    for seed in p['development_seeds']:
        logs[str(seed)]={}
        for arm in p['development_arms']:
            m=read(OUT/'development/training'/arm/f'seed{seed}/manifest.json');updates=[u for row in m['rows'] for u in row['updates']]
            keys=['gradient_norm','constraint_loss','max_abs_cost_advantage','entropy']
            if arm=='L2_Z':keys+=['raw_cost_sd','residual_cost_sd','correction']
            logs[str(seed)][arm]={k:dict(mean=st.mean(u[k] for u in updates),max=max(u[k] for u in updates)) for k in keys if k in updates[0]}
    value=dict(raw_counts_agree=True,cases=len(records),replays=len(list(replays.glob('*.json'))),
        averages=avg,decision_classes={f'{s}:{g}':dict(v) for (s,g),v in classes.items()},training_logs=logs,
        causality_scope='history-slot interventions and exposure associations, not exact counterfactual performance attribution',
        gradient_variance_proved=False)
    write(OUT/'development_analysis.json',value);return value


def recovery_development():
    """Use already-generated TRAINING traces only, no held-out/no selection."""
    p=protocol();results={};c=load_model_config()
    definitions=read(OUT/'development_training.json')['records']
    for d in definitions[:p['development_episodes']]:
        name=d['template']
        if not name.startswith('recovery_'):continue
        s,targets=case(name,p['training_horizon_ms'],d['trace_seed']);results[name]={}
        for seed in p['development_seeds']:
            for arm in p['development_arms']:
                folder=OUT/'development/training'/arm/f'seed{seed}'
                actor=(ActivePPO if arm=='Z0' else InterfacePPO).load(folder/'last.pt',expected_bindings=bindings(arm))
                r,_=rollout(s,c,targets,arm,actor);write(OUT/'recovery_development/replays'/f'{s.name}_{arm}_{seed}.json',r)
                phase_rows={}
                for phase in range(3):
                    n=on=0;flows=defaultdict(lambda:[0,0]);end=(phase+1)*p['training_horizon_ms']*30720//3
                    start=phase*p['training_horizon_ms']*30720//3
                    for packet in r['packets'].values():
                        if start<=packet['spec']['generation_tick']<end:
                            n+=1;on+=int(packet['on_time']);f=packet['spec']['flow_id'];flows[f][0]+=1;flows[f][1]+=int(packet['on_time'])
                    excess=[max(0.,(N-O)/N-float(Fraction(targets[f]))) for f,(N,O) in flows.items()]
                    z={};peak=0.
                    for row in r['proxy_settlements']:
                        if row['reported_at_tick']<=end:
                            z[row['flow_id']]=float(Fraction(row['Z_after']));peak=max(peak,sum(z.values()))
                    phase_rows[str(phase)]=dict(generated=n,on_time=on,on_time_ratio=on/n if n else None,
                        primary=st.mean(excess) if excess else 0.,debt_at_phase_end=sum(z.values()),cumulative_peak_debt=peak)
                results[name][f'{arm}:{seed}']=dict(summary=raw_summary(r),phases=phase_rows,
                    final_raw_debt=r['final_debt'])
    value=dict(scope='post-Go-decision diagnostic on already-seen training traces; NOT held-out; not used to change candidate or acceptance',
        results=results,replays=sum(len(v) for v in results.values()))
    write(OUT/'recovery_development/review.json',value);return value


def final_review():
    p=protocol();entry=read(OUT/'entry.json');mismatches=[path for path,h in entry['hashes'].items() if sha(ROOT/path)!=h]
    development=read(OUT/'development_review.json');analysis=read(OUT/'development_analysis.json')
    ordinary=(OUT/'ordinary_tests.txt').read_text(encoding='utf-16' if (OUT/'ordinary_tests.txt').read_bytes().startswith(b'\xff\xfe') else 'utf8')
    formal=(OUT/'formal_tests.txt').read_text(encoding='utf-16' if (OUT/'formal_tests.txt').read_bytes().startswith(b'\xff\xfe') else 'utf8')
    counts=[int(re.search(r'Ran (\d+) tests?',text).group(1)) for text in [ordinary,formal]]
    tests_passed=all(re.search(r'^OK\s*$',text,re.M) for text in [ordinary,formal])
    certification_path=OUT/'certification_review.json';cert=read(certification_path) if certification_path.exists() else None
    attempted=cert is not None
    no_unapproved=development['Go'] or not any((OUT/n).exists() for n in ['held_out_dataset.json','freeze.json','certification_training_started.json'])
    protected=not mismatches;g7=verified_stage7()
    precommit=read(OUT/'precommit.json');trained=read(OUT/'development/training_review.json');evaluated=read(OUT/'development/evaluation_review.json')
    checks=dict(protection=protected,G1_G7=g7,tests=bool(tests_passed),
        precommit_unchanged=precommit['bindings']==bindings('matched'),
        matched_training=trained['completed'] and trained['matched_initialization'] and len(trained['runs'])==6,
        complete_development_replay=evaluated['passed'] and evaluated['replays']==72 and len(evaluated['reloads'])==6,
        raw_counts_agree=analysis['raw_counts_agree'],no_certification_after_NoGo=no_unapproved)
    value=dict(id='G8-VQ-INTERFACE-v1',valid=all(checks.values()),checks=checks,
        G1_G7=g7,G8=False,protected_files=len(entry['hashes']),mismatches=mismatches,
        ordinary_tests=dict(passed=tests_passed,tests=counts[0]),formal_tests=dict(passed=tests_passed,tests=counts[1]),
        development_Go=development['Go'],certification_executed=attempted,
        independent_VQ_supported=cert['independent_VQ_supported'] if cert else False,
        stop_independent_VQ_performance_search=not development['Go'] or (cert is not None and not cert['independent_VQ_supported']),
        remaining_gate='scientific claim/acceptance-definition closure; no independent-performance claim permitted',
        candidate='Z2 corrected causal control-variate interface; raw debt/H unchanged',
        input_hashes={path.relative_to(ROOT).as_posix():sha(path) for path in OUT.rglob('*') if path.is_file() and path.name!='review.json' and '__pycache__' not in str(path)})
    for folder in ['mechanisms/vq_interface.py','configs/stage8_vq_interface.json','tests/test_stage8_vq_interface.py',
                   'docs/STAGE8_VQ_INTERFACE_DIAGNOSIS.md','docs/STAGE8_VQ_INTERFACE_CONTRACT.md','docs/STAGE8_VQ_INTERFACE_RESULTS.md','docs/STAGE8_VQ_INTERFACE_EXECUTION_INDEX.md']:
        path=WS/folder
        if path.exists():value['input_hashes'][path.relative_to(ROOT).as_posix()]=sha(path)
    for name in ['tools/run_vq_interface.py','tools/audit_vq_interface.py','tools/finish_vq_interface.py','rl_training/vq_interface_runtime.py']:
        value['input_hashes'][name]=sha(ROOT/name)
    write(OUT/'review.json',value)
    return {k:v for k,v in value.items() if k!='input_hashes'}


if __name__=='__main__':
    result={'analyze':summarize_development,'recovery':recovery_development,'review':final_review}[sys.argv[1]]()
    print(json.dumps(result,ensure_ascii=False,indent=2))
