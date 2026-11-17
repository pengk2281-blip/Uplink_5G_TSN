from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .run import BASE,ROOT,OUT as SOURCE,read,write,sha,values,KEYS
from .review import independent_cost
from .paired_root import OUT as PARENT
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..g8_relation_table_v1_2.run import restore
from ..g8_drift_sensitivity_v1.core import OUT as DRIFT

OUT=BASE/'artifacts/g8_public_contract_rule_delivery_v1'
FINDINGS=BASE/'docs/G8_PUBLIC_CONTRACT_RULE_FINDINGS_20261015.md'


def paired_trace(arm,i):
    tr=read(PARENT/'runs'/arm/f'tape{i}.json')
    if 'reused_from' in tr:
        path=ROOT/tr['reused_from'];assert path.resolve().is_relative_to(SOURCE.resolve())
        assert sha(path)==tr['source_sha256'];tr=read(path)
    return tr


def main():
    assert not OUT.exists() and read(PARENT/'decision.json')['passed']
    frozen=dict(read(PARENT/'delivery_manifest.json')['bindings']);verify(frozen)
    for p in (PARENT/'delivery_manifest.json',FINDINGS,Path(__file__)):
        frozen[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'entry.json',dict(bindings=frozen,new_training=False,new_executions=0,
        primary_results_unchanged=True,posthoc_explanatory_audit=True,G8_original=False))
    try:
        answer=read(SOURCE/'analysis.json');root=read(PARENT/'analysis.json')
        pair_rows={a:[] for a in ('A0_first','B1_first')};query_checks=0
        for arm in pair_rows:
            for i in range(40):
                tr=paired_trace(arm,i);pair_rows[arm].append(values(tr))
                for r in tr['actions']:
                    if r['distribution'] is None:continue
                    obs,_=restore(r['observation'],r['context'])
                    assert independent_cost(obs,r['distribution'])==list(map(F,r['expected_cohort_costs']))
                    query_checks+=1
        for key in KEYS:
            da=[a[key]-b[key] for a,b in zip(pair_rows['A0_first'],pair_rows['B1_first'])]
            report=root['A0_minus_B1'][key]
            assert abs(sum(da)/40-report['mean'])<1e-14
            assert sum(v>1e-14 for v in da)==report['positive']
            assert sum(v < -1e-14 for v in da)==report['negative']
            assert sum(abs(v)<=1e-14 for v in da)==report['equal']
        totals={};risk_cases=[];first_differences=Counter()
        for probability in ('1/10','1/5'):
            totals[probability]={m:Counter() for m in ('stale','EC','margin')}
            for i in range(40):
                old=read(DRIFT/'runs'/probability.replace('/','_')/'stale'/f'tape{i}.json')
                ec=read(SOURCE/'runs'/probability.replace('/','_')/'EC'/f'tape{i}.json')
                margin=read(SOURCE/'runs'/probability.replace('/','_')/'margin'/f'tape{i}.json')
                for m,tr in (('stale',old),('EC',ec),('margin',margin)):
                    for f in tr['metrics']['flows']:totals[probability][m][f['flow']]+=f['M']
                if probability!='1/5' or ec['metrics']['time_excess']<=old['metrics']['time_excess']+1e-14:continue
                changed=[dict(flow=a['flow'],old_U=b['U_ticks'],EC_U=a['U_ticks'])
                    for a,b in zip(ec['metrics']['flows'],old['metrics']['flows']) if a['U_ticks']>b['U_ticks']]
                first=next(j for j,(a,b) in enumerate(zip(ec['actions'],old['actions'])) if a['action']!=b['action'])
                first_differences[first]+=1
                root_A=pair_rows['A0_first'][i]['time_excess'];root_B=pair_rows['B1_first'][i]['time_excess']
                risk_cases.append(dict(tape=i,changed_flows=changed,first_sequence_difference=first,
                    first_EC_action=ec['actions'][first]['action'],first_old_action=old['actions'][first]['action'],
                    A0_first_time=root_A,B1_first_time=root_B))
        assert len(risk_cases)==14 and all(r['changed_flows'][0]['flow']=='A0' for r in risk_cases)
        write(OUT/'risk_attribution.json',dict(time_regression_cases=risk_cases,
            first_sequence_difference_counts=dict(first_differences),miss_totals={p:{m:dict(v) for m,v in mm.items()} for p,mm in totals.items()},
            common_root_pair_independent_query_checks=query_checks,
            initial_single_action_general_cause_not_supported=True,
            distribution_shift_is_not_online_learning_evidence=True))
        write(OUT/'decision.json',dict(passed=True,EC_development_J_gain_at_p02=True,
            relative_to_teacher_J_gain=1-answer['means']['1/5']['EC']['business_J']/answer['means']['1/5']['stale']['business_J'],
            EC_p01_beats_margin=False,EC_full_metric_dominance=False,EC_time_regressions_vs_teacher=14,
            common_root_mean_time_gain=False,safety_passed=False,RL_independent_gain_verified=False,
            next_priority='locate controllable windows before A0 consecutive-deadline failures; '
                          'distinguish report gaps, finite forecast horizon, and business allocation tradeoffs',
            new_training=False,G8_original=False))
        means=answer['means'];fig,axes=plt.subplots(1,2,figsize=(11,4))
        methods=('stale','margin','EC');labels=('O teacher','Margin+H','Public contract expectation')
        x=np.arange(3)
        for offset,p,color in ((-.18,'1/10','#377eb8'),(.18,'1/5','#e89c38')):
            axes[0].bar(x+offset,[means[p][m]['business_J']*100 for m in methods],width=.36,label=f'p={float(F(p))}',color=color)
        axes[0].set_xticks(x,labels,rotation=12);axes[0].set_ylabel('Business J (%) - lower is better')
        axes[0].set_title('40 development tapes; no learning');axes[0].legend();axes[0].grid(axis='y',alpha=.2)
        for offset,key,color in ((-.18,'average_excess','#6a9e57'),(.18,'time_excess','#c76060')):
            axes[1].bar(x+offset,[means['1/5'][m][key]*100 for m in methods],width=.36,
                label='Mean SLA excess' if key=='average_excess' else 'Time excess',color=color)
        axes[1].set_xticks(x,labels,rotation=12);axes[1].set_ylabel('Excess (%) - lower is better')
        axes[1].set_title('p=0.2: better average SLA, higher time risk')
        axes[1].legend();axes[1].grid(axis='y',alpha=.2);fig.tight_layout()
        fig.savefig(OUT/'public_contract_rule.png',dpi=160);plt.close(fig)
        print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()
