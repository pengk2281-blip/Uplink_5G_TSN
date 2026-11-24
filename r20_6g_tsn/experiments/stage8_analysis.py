"""Report all paired changes, including costs and null/negative mechanisms."""
from fractions import Fraction
import json
from .stage8_protocol import PACK,settings
from .stage7_suite import load_suite
from .run_stage8 import replay,normalized
from ..mechanisms.virtual_service import VirtualService,KnownPacket,CausalSnapshot
from ..baselines.base_scheduler import FeedbackObservation
from ..model.config import load_model_config
from ..verification.stage7_integrity import sha,write
from rl_training.train_stage8 import train


def arithmetic_sensitivity():
    c=load_model_config();rows=[]
    for w in ('0.5','1','2'):
        for service in ('0.5','1','2'):
            for initial in ('0','1'):
                v=VirtualService(c,weight=w,service_coefficient=service,initial=initial)
                known=[];reports=[]
                for i,success in enumerate((False,False,True,True,False)):
                    generation=i*30720;pid=str(i)
                    known.append(KnownPacket(pid,'f',generation,generation+30720,20))
                    if success:reports.append(FeedbackObservation(pid,generation+13168,1,True))
                    v.advance(CausalSnapshot(generation+30720,tuple(known),tuple(reports)))
                rows.append({'weight':w,'service_coefficient':service,'initial':initial,
                    'Z_trajectory':[r['Z'] for r in v.trajectory],'final_debt':str(v.debts['f']),
                    'effective_violation_target':float(v.epsilon*v.service_coefficient)})
    return {'cases':rows,'scope':'Arithmetic same-history replay only; not retrained-policy robustness or stability proof.'}


def analysis():
    recipe=settings();review=json.loads((PACK/'evaluation/review.json').read_text(encoding='utf-8'))
    _,suite=load_suite();by_definition={s.name:d for s,_,d,_,_ in suite}
    totals={};grouped={};paired={};mechanism_counts={}
    for seed in recipe['training_seeds']:
        for variant in recipe['variants']:
            key=variant+':'+str(seed);values=[case[key] for case in review['metrics'].values()]
            generated=sum(v['actual']['generated'] for v in values);ontime=sum(v['actual']['on_time'] for v in values)
            totals[key]={'generated':generated,'on_time':ontime,'on_time_ratio':ontime/generated,
                'deadline_miss_ratio':sum(v['actual']['deadline_missed'] for v in values)/generated,
                'undelivered_ratio':sum(v['actual']['undelivered'] for v in values)/generated,
                'max_debt':max(v['maximum_debt'] for v in values),
                'proxy_disagreements':sum(len(v['proxy']['disagreements']) for v in values),
                'scope':'Descriptive pooled fixed suite; overlapping definitions are not independent trials'}
    for name,case in review['metrics'].items():
        definition=by_definition[name];grouped.setdefault(definition,{})
        paired[name]={}
        for seed in recipe['training_seeds']:
            base=case['A:'+str(seed)]['actual'];pad=case['A_pad:'+str(seed)]['actual']
            for variant in ('B','C','C_calibrated'):
                v=case[variant+':'+str(seed)]['actual'];key=variant+':'+str(seed)
                delta=v['on_time']-base['on_time'];pad_delta=v['on_time']-pad['on_time']
                paired[name][key]={'delta_on_time_vs_A':delta,'delta_on_time_vs_A_pad':pad_delta,
                    'delta_miss_vs_A':v['deadline_missed']-base['deadline_missed'],
                    'delta_undelivered_vs_A':v['undelivered']-base['undelivered'],
                    'generated':v['generated'],'delta_ontime_ratio_vs_A':delta/v['generated']}
                group=grouped[definition].setdefault(variant,{'delta_on_time_vs_A':[],'delta_on_time_vs_A_pad':[]})
                group['delta_on_time_vs_A'].append(delta);group['delta_on_time_vs_A_pad'].append(pad_delta)
    for variant in ('B','C','C_calibrated'):
        changes=[values[variant+':'+str(seed)]['delta_on_time_vs_A'] for values in paired.values() for seed in recipe['training_seeds']]
        mechanism_counts[variant]={'positive_pairs':sum(v>0 for v in changes),'negative_pairs':sum(v<0 for v in changes),
            'equal_pairs':sum(v==0 for v in changes),'total_packet_change':sum(changes)}
    # Additional constant-beta equivalence control, defined by calibration,
    # not selected using any evaluation performance.
    q=recipe['calibrated_confidence'];eqdir=PACK/'sensitivity/calibrated_as_constant_beta'
    if not (eqdir/'manifest.json').exists():train('C',42,eqdir,overrides={'penalty_coefficient':q})
    eq=json.loads((eqdir/'manifest.json').read_text(encoding='utf-8'))
    cal=json.loads((PACK/'training/C_calibrated/seed42/manifest.json').read_text(encoding='utf-8'))
    beta0=json.loads((PACK/'sensitivity/beta_0/manifest.json').read_text(encoding='utf-8'))
    b=json.loads((PACK/'training/B/seed42/manifest.json').read_text(encoding='utf-8'))
    beta1=json.loads((PACK/'sensitivity/beta_1/manifest.json').read_text(encoding='utf-8'))
    cc=json.loads((PACK/'training/C/seed42/manifest.json').read_text(encoding='utf-8'))
    invariants={'beta0_model_exactly_B':beta0['final_parameter_sha256']==b['final_parameter_sha256'],
        'beta1_checkpoint_exactly_C':beta1['last_sha256']==cc['last_sha256'],
        'constant_calibration_model_equals_fixed_beta':eq['final_parameter_sha256']==cal['final_parameter_sha256']}
    sensitivity={};eq_replays=[]
    for s,c,definition,seed,overlay in suite:
        sensitivity[s.name]={}
        for beta in recipe['sensitivity']['penalty_coefficient']:
            directory=PACK/'sensitivity'/('beta_'+beta)
            report=replay(s,c,directory);again=replay(s,c,directory)
            if normalized(report)!=normalized(again):raise ValueError('beta replay is not reproducible')
            sensitivity[s.name][beta]=report['metrics']
        a=replay(s,c,eqdir)
        reference=json.loads((PACK/'evaluation/replays'/(s.name+'_C_calibrated_42.json')).read_text(encoding='utf-8'))
        same=all(a[k]==reference[k] for k in ('events','packets','metrics','mechanism_observations','proxy_settlements','reward_components'))
        eq_replays.append({'scenario':s.name,'equal_constant_scaled_beta':same})
    invariants['constant_beta_equals_calibrated_all_83_traces']=all(r['equal_constant_scaled_beta'] for r in eq_replays)
    if not all(invariants.values()):raise ValueError('algebraic-equivalence experiment mismatch')
    # Stable increment: require positive paired mean across all policy seeds
    # against both A and width-control, and no pooled harm in any seed.
    increment_checks={}
    for variant in ('B','C','C_calibrated'):
        seed_diff=[totals[variant+':'+str(seed)]['on_time']-totals['A:'+str(seed)]['on_time'] for seed in recipe['training_seeds']]
        pad_diff=[totals[variant+':'+str(seed)]['on_time']-totals['A_pad:'+str(seed)]['on_time'] for seed in recipe['training_seeds']]
        increment_checks[variant]={'paired_packet_diff_vs_A':seed_diff,'paired_packet_diff_vs_A_pad':pad_diff,
            'stable_attributable_increment':min(seed_diff)>0 and min(pad_diff)>0}
    result={'totals':totals,'paired_scenarios':paired,'by_definition':grouped,'pair_counts':mechanism_counts,
        'invariants':invariants,'sensitivity_beta':sensitivity,'arithmetic_sensitivity':arithmetic_sensitivity(),
        'increment_checks':increment_checks,'software_results_valid':review['passed'] and all(invariants.values()),
        'predictive_confidence_method_increment_verified':False,
        'interpretation':['Report all negative/zero pairs; no best-beta or best-seed selection.',
            'Debt and derived slack change information/representation; A_pad controls width but does not separate each appended feature.',
            'Constant calibrated coefficient is experimentally identical to a smaller fixed beta, not reliability-adaptive novelty.',
            'Physical phase/deadline impossibility cannot be repaired by queue pressure.',
            'Per-flow proxy mean-rate target and pooled throughput may conflict; no queue stability has been proved.']}
    write(PACK/'analysis/review.json',result);return result


if __name__=='__main__':
    r=analysis();print(json.dumps({k:r[k] for k in ('pair_counts','increment_checks','invariants','software_results_valid')},indent=2))
