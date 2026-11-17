from collections import Counter
from itertools import combinations
from fractions import Fraction as F
from .common import *

KEYS=('on_time_ratio','average_excess','satisfied_ratio','worst_flow_miss','time_excess')
CORE=KEYS[1:];LOW={'average_excess','worst_flow_miss','time_excess'}
def delta(before,after,k):
    if before[k] is None or after[k] is None:return None
    return (F(after[k])-F(before[k]))*(-1 if k in LOW else 1)
def equal(a,b):return all(a[k]==b[k] or (a[k] is not None and b[k] is not None and F(a[k])==F(b[k])) for k in KEYS)
def beneficial(by,a,b,c):
    # Candidate a improves b in a consistent primary SLA coordinate, with no other SLA harm.
    ds=[{k:delta(by[t,b],by[t,a],k) for k in KEYS} for t in range(3)]
    safe=all(d['on_time_ratio']>=-F(c['actionable']['on_time_loss_cap']) and
        all(d[k] is None or d[k]>=0 for k in CORE) for d in ds)
    improvements=[k for k in CORE if all(d[k] is not None and d[k]>=F(c['actionable']['core_SLA_improvement']) for d in ds)]
    return bool(safe and improvements),improvements,ds

def classify(r,c):
    by={(b['tape'],b['action']):b['metrics'] for b in r['branches']};allowed=r['allowed']
    differences=[];signed=[];winners=[];sameflow=[];tail=[]
    ff={v['action']:v for v in r['features']}
    branch={(b['tape'],b['action']):b for b in r['branches']}
    for a,b in combinations(allowed,2):
        dd=[{k:delta(by[t,b],by[t,a],k) for k in KEYS} for t in range(3)]
        stable=[k for k in KEYS if all(d[k] is not None and d[k]>=F(c['stable_difference'][k]) for d in dd) or
            all(d[k] is not None and d[k]<=-F(c['stable_difference'][k]) for d in dd)]
        if stable:differences.append(dict(a=a,b=b,metrics=stable,deltas=dd))
        gooda,ka,_=beneficial(by,a,b,c);goodb,kb,_=beneficial(by,b,a,c)
        if gooda!=goodb:signed.append(dict(a=a,b=b,label=1 if gooda else -1,metrics=ka if gooda else kb))
        same=all(by[t,a]['on_time']==by[t,b]['on_time'] for t in range(3))
        moved=all(any(F(x['miss_rate'])!=F(y['miss_rate']) for x,y in zip(by[t,a]['flows'],by[t,b]['flows'])) for t in range(3))
        if same and moved:sameflow.append(dict(a=a,b=b,stable_SLA=bool(stable)))
        if 'packet_outcomes' in branch[0,a]:
            counts=[];future=[];delivery=[]
            for t in range(3):
                aa=branch[t,a]['packet_outcomes'];bb=branch[t,b]['packet_outcomes']
                counts.append(sum(aa[p]['on_time']!=bb[p]['on_time'] for p in aa if aa[p]['deadline']>r['O_end']))
                future.append(sum(aa[p]['on_time']!=bb[p]['on_time'] for p in aa if p not in r['known_ids']))
                delivery.append(sum(aa[p]['delivery']!=bb[p]['delivery'] for p in aa if aa[p]['deadline']>r['O_end']))
            if any(counts) or any(future):tail.append(dict(a=a,b=b,on_time_outside_O=counts,future_arrival_on_time=future,delivery_outside_O=delivery,
                all_3_have_outside_O_error_propagation=all(n>0 for n in counts)))
    for a in allowed:
        if all(a==b or all(equal(by[t,a],by[t,b]) for t in range(3)) or beneficial(by,a,b,c)[0] for b in allowed):winners.append(a)
    if len(winners)==len(allowed):winners=[]
    tags=[]
    fs=[ff[a] for a in allowed if ff[a]['flow'] is not None]
    if len({v['Z'] for v in fs})>1:tags.append('debt_conflict')
    if len({v['traffic_class'] for v in fs})>1:tags.append('class_conflict')
    if any(v['Y'] is not None and F(v['Y'])>0 for v in fs):tags.append('positive_Y')
    if any(v['retry'] for v in fs):tags.append('retry_conflict')
    if any(v['boundary_crossing'] for v in fs):tags.append('boundary_crossing')
    if len({v['N'] for v in fs})>1:tags.append('exposure_conflict')
    Zmargin=any((F(x['Z'])-F(y['Z']))*(F(x['margin'])-F(y['margin']))>0 for x,y in combinations(fs,2)
        if x['margin'] is not None and y['margin'] is not None)
    # Larger Z conflicts with smaller remaining SLA margin when the product is positive.
    if Zmargin:tags.append('Z_vs_margin')
    zy=any((F(x['Z'])-F(y['Z']))*(F(x['Y'] or 0)-F(y['Y'] or 0))<0 for x,y in combinations(fs,2))
    return dict(root=r['root'],scenario=r['scenario'],tick=r['tick'],allowed=allowed,winners=winners,
        stable_differences=differences,stable_signed_pairs=signed,same_throughput_flow_reallocation=sameflow,
        tail_propagation=tail,tags=tags,Z_Y_priority_conflict=zy,choices=r['choices'],features=r['features'],
        all_free_long_equivalent=all(all(equal(by[t,a],by[t,b]) for t in range(3)) for a,b in combinations(allowed,2)))

def predict(rows,c):
    menu=c['predictability']['fixed_menu'];samples=[]
    def values(x,k):
        if k=='EWMA':return x.get('EWMA')
        return x.get(k)
    for r in rows:
        ff={x['action']:x for x in r['features']}
        for p in r['stable_signed_pairs']:
            a,b=ff[p['a']],ff[p['b']];pv={}
            for k in menu:
                x,y=values(a,k),values(b,k)
                if x is None or y is None:pv[k]=0;continue
                diff=(F(x)-F(y))*(-1 if k in ('margin','slack') else 1)
                pv[k]=1 if diff>0 else -1 if diff<0 else 0
            samples.append(dict(config=r['scenario'],root=r['root'],label=p['label'],pred=pv))
    folds=[];allpred=[];rootcorrect={}
    for cfg in sorted({r['config'] for r in samples}):
        train=[r for r in samples if r['config']!=cfg];test=[r for r in samples if r['config']==cfg]
        if not train:continue
        majority=1 if sum(r['label']==1 for r in train)*2>=len(train) else -1
        pred=lambda r,k:r['pred'][k] or majority
        best=max(menu,key=lambda k:(sum(pred(r,k)==r['label'] for r in train),-menu.index(k)))
        outputs=[(pred(r,best),r['label'],majority) for r in test];allpred+=outputs
        for r,(p,l,_) in zip(test,outputs):rootcorrect.setdefault(r['root'],[]).append(p==l)
        folds.append(dict(config=cfg,train=len(train),test=len(test),selected=best,correct=sum(p==l for p,l,_ in outputs),majority_correct=sum(m==l for p,l,m in outputs)))
    n=len(allpred);accuracy=F(sum(p==l for p,l,_ in allpred),n) if n else None
    majority=F(sum(m==l for _,l,m in allpred),n) if n else None
    recall=[F(sum(p==l for p,l,_ in allpred if l==v),sum(l==v for _,l,_ in allpred)) for v in (1,-1) if any(l==v for _,l,_ in allpred)]
    balanced=sum(recall)/2 if len(recall)==2 else None
    counts=Counter(r['label'] for r in samples);pc=c['predictability']
    support=len(samples)>=pc['minimum_pairs'] and len({r['config'] for r in samples})>=pc['minimum_configs'] and min(counts.get(1,0),counts.get(-1,0))>=pc['minimum_each_sign']
    passed=bool(support and accuracy is not None and accuracy>=F(pc['accuracy']) and balanced is not None and balanced>=F(pc['balanced_accuracy']) and accuracy-majority>=F(pc['majority_advantage']))
    return dict(pairs=len(samples),configs=len({r['config'] for r in samples}),positive=counts.get(1,0),negative=counts.get(-1,0),
        support=support,accuracy=accuracy,majority=majority,balanced_accuracy=balanced,passed=passed,folds=folds,
        correct_roots=[root for root,v in rootcorrect.items() if all(v)] if passed else [],
        note='EWMA archived feature unavailable means abstention; no fabricated value; no model fitting or policy training')

def summarize(rows,populations,c):
    prediction=predict(rows,c);good=[r for r in rows if r['winners']];confirmed=[r for r in good if r['root'] in prediction['correct_roots']]
    simple={}
    for name in ('F1','F2','F3','F4_archived_BC_42','F4_archived_BC_7','F4_archived_BC_19','F5_archived_RL_42','F5_archived_RL_7','F5_archived_RL_19'):
        simple[name]=dict(solved=sum(r['choices'].get(name) in r['winners'] for r in good),denominator=len(good))
    simple['F0']=dict(expected_solved=sum((F(len(r['winners']),len(r['allowed'])) for r in good),F(0)),denominator=len(good))
    regional={};regions={s['id']:s['region'] for s in configurations()}
    for cls in ('F','B','all'):
        ids=[sid for sid in populations if cls=='all' or regions[sid]==cls]
        pop=sum(populations[sid] for sid in ids);rr=[r for r in rows if r['scenario'] in ids]
        gc=[r for r in confirmed if r['scenario'] in ids];n=len(rr)
        unresolved_prediction=sum(r['scenario'] in ids for r in good)-len(gc)
        weighted=sum((F(populations[sid]*sum(r['scenario']==sid for r in gc),sum(r['scenario']==sid for r in rr)) for sid in ids if any(r['scenario']==sid for r in rr)),F(0))
        regional[cls]=dict(free_population=pop,sampled=n,actionable=sum(r['scenario'] in ids for r in good),confirmed_RFR_count=len(gc),
            confirmed_lower=F(len(gc),pop) if pop else None,
            confirmed_sample_density=F(len(gc),n) if n else None,
            sample_RFR=F(len(gc),n) if n and prediction['passed'] else None,
            stratified_estimate=weighted/pop if pop and prediction['passed'] else None,
            unlabelled_upper=F(len(gc)+pop-n+unresolved_prediction,pop) if pop else None,
            sampled_actionable_but_prediction_unknown=unresolved_prediction,
            exact_population_RFR=None,
            bound_scope='registered three-CRN finite actionability; no claim about latent infinite-horizon or unknown predictive information')
    repeated=[]
    for tag in sorted({t for r in good for t in r['tags']}):
        rr=[r for r in good if tag in r['tags']];cfg={r['scenario'] for r in rr}
        if len(rr)>=c['freedom_gate']['repeat_type_roots'] and len(cfg)>=c['freedom_gate']['repeat_type_configs'] and any(regions[s]=='F' for s in cfg):repeated.append(tag)
    return dict(roots=len(rows),long_difference_roots=sum(bool(r['stable_differences']) for r in rows),
        actionable_roots=len(good),actionable_configs=sorted({r['scenario'] for r in good}),
        confirmed_RFR_roots=len(confirmed),equivalent_roots=sum(r['all_free_long_equivalent'] for r in rows),
        same_throughput_reallocation_roots=sum(bool(r['same_throughput_flow_reallocation']) for r in rows),
        same_throughput_stable_SLA_roots=sum(any(p['stable_SLA'] for p in r['same_throughput_flow_reallocation']) for r in rows),
        tail_propagation_roots=sum(bool(r['tail_propagation']) for r in rows),
        stable_outside_O_propagation_roots=sum(any(p['all_3_have_outside_O_error_propagation'] for p in r['tail_propagation']) for r in rows),
        Z_Y_conflict_roots=sum(r['Z_Y_priority_conflict'] for r in rows),tag_counts=dict(Counter(t for r in rows for t in r['tags'])),
        stable_metric_root_counts={k:sum(any(k in p['metrics'] for p in r['stable_differences']) for r in rows) for k in KEYS},
        baseline_resolution=simple,predictability=prediction,regional=regional,repeated_types=repeated,
        simple_unresolved_actionable=sum(not any(r['choices'][k] in r['winners'] for k in ('F1','F2','F3')) for r in good),rows=rows)

def main():
    assert not integrity();c=read(CONFIG);ss=configurations();census=[read(OUT/'census'/f"{s['id']}_r{t}.json") for s in ss for t in c['census_CRN']]
    counts=Counter()
    for r in census:counts.update(r['counts'])
    summary=dict(counts=dict(counts),HFR=F(counts['H_multi'],counts['decisions']),SFR=F(counts['ND_multi'],counts['decisions']),
        HFR_nonempty=F(counts['H_multi'],counts['nonempty']),SFR_nonempty=F(counts['ND_multi'],counts['nonempty']),
        mean_free_candidates=F(counts['free_slots'],counts['ND_multi']) if counts['ND_multi'] else None,
        mean_all_candidates=F(counts['ND_slots'],counts['decisions']),legacy_DFR=F(1175,15360),
        rows=[dict(scenario=r['scenario'],tape=r['tape'],region=r['region'],**r['counts']) for r in census])
    write('freedom.json',summary)
    pop={s['id']:read(OUT/'census'/f"{s['id']}_r0.json")['counts']['ND_multi'] for s in ss}
    rr=[classify(read(p),c) for p in sorted((OUT/'pairs').glob('*.json'))]
    prospective=summarize(rr,pop,c);write('prospective_analysis.json',prospective)
    old={r['root']:r for r in read(ARCHIVE/'paired_summary.json')['rows']};retro=[]
    for r in read(OUT/'archived_reclassification.json')['rows']:
        if r['ND_count']<2:continue
        source=old[r['root']];retro.append(classify(dict(source,allowed=r['allowed'],choices=r['choices'],features=r['features']),c))
    strictpop={s['id']:read(OUT/'census'/f"{s['id']}_r0.json")['counts']['ND_multi'] for s in ss if s['id'] in {r['scenario'] for r in retro}}
    retrospective=summarize(retro,strictpop,c);retrospective.update(retrospective=True,new_suffix_runs=0,sampling_scope='old 1/8 H-multi frame, reclassified; bounds/estimates are descriptive secondary only')
    write('retrospective_analysis.json',retrospective)
    core=read(OUT/'core_C1.json');fg=c['freedom_gate'];good=[r for r in rr if r['winners']]
    gates=dict(H_safety=counts['H_errors']==0,C1_safety=core['C1_all_retained_actions_safe'],
        sufficient_SFR=summary['SFR']>=F(fg['min_SFR']) and counts['ND_multi']>=fg['min_free_windows'],
        actionable_support=len(good)>=fg['min_actionable_roots'] and len(prospective['actionable_configs'])>=fg['min_configs'] and any(s['region']=='F' and s['id'] in prospective['actionable_configs'] for s in ss),
        repetition=bool(prospective['repeated_types']),predictability=prospective['predictability']['passed'],
        unresolved_by_simple=prospective['simple_unresolved_actionable']>=fg['repeat_type_roots'])
    admitted=all(gates.values())
    decision=dict(gates=gates,training_admitted=admitted,policy_updates=0,Gated_RL_trained=False,Gated_BC_trained=False,
        Conditional_RL_Necessity=False,G8=False,Stage8C5_allowed=False,Final_Method_Freeze_v2_allowed=False,V3_created=False,
        held_out_semantic_access=False,prior_NoGo_preserved=True,
        outcome='diagnostic gate failed' if not admitted else 'gate passed, training required',
        historical_4N_BC_RL_not_formal_Gated_results=True,stop_new_RL_routes=not admitted,
        caveat='Nonzero structural freedom or endpoint differences do not establish RL necessity; finite sampled RFR is not population zero.')
    write('decision.json',decision);print(decision,flush=True)
