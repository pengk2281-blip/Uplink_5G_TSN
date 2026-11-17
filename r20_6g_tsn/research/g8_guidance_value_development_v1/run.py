from pathlib import Path
from time import monotonic
from fractions import Fraction as F
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,seal

OUT=BASE/'artifacts/g8_guidance_value_development_v1'
PARENT=BASE/'artifacts/g8_table_constructor_v1_2'
PROTO=BASE/'docs/G8_GUIDANCE_VALUE_DEVELOPMENT_V1_PROTOCOL.md'
OLD=BASE/'artifacts/g8_table_primary_target_v1'
DOWN=('mean_positive_excess','worst_flow','mean_time_excess')
UP=('on_time_total','satisfied_fraction')

def event(teacher,baseline):
    t={k:F(v) for k,v in teacher.items()};b={k:F(v) for k,v in baseline.items()}
    weak=all(t[k]<=b[k] for k in DOWN) and all(t[k]>=b[k] for k in UP)
    strict=any(t[k]<b[k] for k in DOWN) or any(t[k]>b[k] for k in UP)
    return weak and strict

def check(values,teacher):
    result=[]
    for t,b in zip(values[teacher]['outcomes'],values[0]['outcomes']):
        assert t['bits']==b['bits'] and t['weight']==b['weight']
        e=event(t['metrics'],b['metrics']);result.append(dict(bits=t['bits'],event=e,original_weight=t['weight']))
    q=sum((F(r['original_weight']) for r in result if r['event']),F());return q,result

def main():
    if OUT.exists():raise FileExistsError('one frozen old-development guidance-value check')
    m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    entry=dict(bindings=dict(m['bindings']),external=m['external'],states=13,new_calibration=False,new_training=False,new_O_queries=0)
    for p in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);start=monotonic()
    try:
        rows=[]
        for r in read(OLD/'old_twelve_primary.json'):
            g=list(map(F,r['guidance']));teacher=max(range(3),key=lambda j:(g[j],-j));q,events=check(r['primary'],teacher);rows.append(dict(index=r['index'],owners=r['owners'],counts=r['counts'],teacher=teacher,EDF=0,q=str(q),events=events))
        new=read(OLD/'new_primary.json');q,positive=check(new['values'],2);assert q==F(9,10)
        negative=next(r for r in rows if r['owners']=='XYX' and r['counts']==[2,1]);assert negative['q']=='9/100'
        curves=[]
        for text in ('0','0.1','0.25','0.5','0.75','0.9','1'):
            p=F(text);qa=qb=F()
            for a,b in zip(positive,negative['events']):
                assert a['bits']==b['bits'];bits=a['bits'];weight=p**sum(bits)*(1-p)**(4-sum(bits))
                if a['event']:qa+=weight
                if b['event']:qb+=weight
                a0,a1,b0,c0=bits
                # Derived event criteria independently of metric table comparison.
                positive_condition=bool(c0)
                negative_condition=(a0 and not b0 and c0) or (not a0 and not a1 and c0)
                assert a['event']==positive_condition and b['event']==negative_condition
            assert qa==p and qb==p*(1-p) and qa-qb==p*p
            curves.append(dict(p=text,positive_q=str(qa),negative_q=str(qb),difference=str(qa-qb)))
        write_at(OUT,'rows.json',rows);write_at(OUT,'curves.json',curves)
        analysis=dict(used_development_states=13,positive_q='9/10',negative_q='9/100',same_channel_probability=True,increment_probability_varies_by_public_history=True,
            weak_noop_excluded=True,strict_Pareto_event_definition=True,matched_potential_TB_results=True,formula_positive='p',formula_negative='p(1-p)',formula_difference='p^2',sensitivity_points=7,
            independent_calibration=False,learning_increment_verified=False,analysis_originality_adjudicated=False,new_network_positions=0,new_optimizer_calls=0,new_environment_rollouts=0,new_O_queries=0,new_adoptions=0,G8_original=False,execution_seconds=monotonic()-start)
        write_at(OUT,'analysis.json',analysis);write_at(OUT,'decision.json',dict(passed=True,status='CONDITIONAL_TEACHER_DEVIATION_BUSINESS_VALUE_DEVELOPMENT_DEFINITION_CHECKED',G8_original=False));assert monotonic()-start<30;verify(entry['bindings'],entry['external']);print(analysis,flush=True)
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,entry)

if __name__=='__main__':main()
