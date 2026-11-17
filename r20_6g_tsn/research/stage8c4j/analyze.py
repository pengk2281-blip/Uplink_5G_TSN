"""Vector ALW, survey bounds, interpretable held-configuration sign checks and admission."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from .common import *
from .analyze_rules import improvement

PRIMARY=('worst_flow_miss','average_excess','satisfied_ratio','time_excess')

def stable(r):
    by={(b['tape'],b['action']):b['metrics'] for b in r['branches']};out=[]
    if r['strict_O_dominance']:return out
    for a in r['legal']:
        if a==r['original']:continue
        delta=[{k:improvement(by[t,r['original']],by[t,a],k) for k in ('on_time_ratio',*PRIMARY)} for t in range(3)]
        common=[k for k in PRIMARY if all(d[k] is not None and d[k]>=F(1,1000) for d in delta)]
        safe=all(d['on_time_ratio']>=-F(1,100) and all(d[k] is None or d[k]>=0 for k in PRIMARY) for d in delta)
        if common and safe:out.append(dict(action=a,primary=common,deltas=delta))
    return out

def taxonomy(r):
    ff=[v for v in r['features'] if v['flow'] is not None];tags=[]
    if len({v['Z'] for v in ff})>1 and sum(F(v['Z'])>0 for v in ff)>1:tags.append('debt_conflict')
    if len({v['traffic_class'] for v in ff})>1:tags.append('class_conflict')
    if len({tuple(v['O_X']) for v in ff})>1:tags.append('joint_opportunity_conflict')
    if any(v['margin'] is not None and abs(F(v['margin']))<=F(1,20) for v in ff):tags.append('near_SLA_boundary')
    if len({v['N'] for v in ff})>1:tags.append('unequal_released_exposure')
    if any(v['retry']>0 for v in ff):tags.append('retry_conflict')
    return tags or ['other']

def sign_probe(rows):
    # Fixed interpretable comparator menu. Choose only on other configurations.
    predictors=('margin','Z','Y','class','N','slack')
    labels=defaultdict(list)
    for r in rows:
        by={(b['tape'],b['action']):b['metrics'] for b in r['branches']};feat={v['action']:v for v in r['features']}
        for a in r['legal']:
            if a==r['original']:continue
            for k in PRIMARY:
                dd=[improvement(by[t,r['original']],by[t,a],k) for t in range(3)]
                if any(x is None for x in dd) or not (all(x>=F(1,1000) for x in dd) or all(x<=-F(1,1000) for x in dd)):continue
                fa,fb=feat[a],feat[r['original']];pred={}
                for key in predictors:
                    x,y=fa.get(key),fb.get(key)
                    if key=='class':x=int(fa['traffic_class']=='A');y=int(fb['traffic_class']=='A')
                    x=F(x) if x is not None else F(0);y=F(y) if y is not None else F(0)
                    d=x-y
                    if key in ('margin','N','slack'):d=-d
                    pred[key]=1 if d>0 else -1 if d<0 else 0
                labels[k].append(dict(config=r['scenario'],root=r['root'],label=1 if dd[0]>0 else -1,pred=pred))
    result={}
    for k,vv in labels.items():
        predictions=[];folds=[]
        for cfg in sorted({v['config'] for v in vv}):
            train=[v for v in vv if v['config']!=cfg];test=[v for v in vv if v['config']==cfg]
            if not train:continue
            major=1 if sum(v['label']==1 for v in train)>=len(train)/2 else -1
            def pred(v,key):return v['pred'][key] or major
            best=max(predictors,key=lambda key:(sum(pred(v,key)==v['label'] for v in train),-predictors.index(key)))
            correct=sum(pred(v,best)==v['label'] for v in test);baseline=sum(v['label']==major for v in test)
            predictions.extend([(pred(v,best)==v['label'],v['label']==major) for v in test])
            folds.append(dict(config=cfg,train=len(train),test=len(test),selected=best,correct=correct,majority_correct=baseline))
        n=len(predictions);acc=F(sum(a for a,b in predictions),n) if n else None;maj=F(sum(b for a,b in predictions),n) if n else None
        result[k]=dict(labels=len(vv),configs=len({v['config'] for v in vv}),cross_config_samples=n,accuracy=acc,majority=maj,
            pass_threshold=acc is not None and acc>=F(7,10) and acc-maj>=F(1,10),folds=folds,
            caveat='three-tape stable sign subpopulation; no claim about unlabeled decisions, no predictive certainty')
    return result

def main():
    rules=read(OUT/'rule_analysis.json');pairs=read(OUT/'paired_summary.json');rows=pairs['rows'];regions={v['id']:v['region'] for v in read(OUT/'feasibility.json')['rows']}
    alw=[];all_sensitive=[];verified=0
    originals={(v['scenario'],v['rule'],v['tape']):v for v in read(OUT/'rule_summary.json')}
    for r in rows:
        met=next(b['metrics'] for b in r['branches'] if b['tape']==0 and b['action']==r['original'])
        reference=originals[r['scenario'],'B4',0]['metrics']
        assert all(met[k]==reference[k] for k in met if k!='decisions'),'tape0 root must exactly reproduce baseline business endpoint'
        # Snapshots intentionally discard diagnostic prefix logs, so decisions
        # is a suffix execution count; packet/debt/time denominators are retained.
        verified+=1;aa=stable(r)
        if aa:alw.append(dict(root=r['root'],scenario=r['scenario'],region=regions[r['scenario']],tick=r['tick'],taxonomy=taxonomy(r),alternatives=aa))
        by={(b['tape'],b['action']):b['metrics'] for b in r['branches']}
        for a in r['legal']:
            if a==r['original']:continue
            ds=[{k:improvement(by[t,r['original']],by[t,a],k) for k in ('on_time_ratio',*PRIMARY)} for t in range(3)]
            strong=[k for k in PRIMARY if all(d[k] is not None and abs(d[k])>=F(1,1000) for d in ds)]
            consistent=[k for k in strong if all(d[k]>0 for d in ds) or all(d[k]<0 for d in ds)]
            if consistent:all_sensitive.append(dict(root=r['root'],scenario=r['scenario'],action=a,metrics=consistent,deltas=ds,taxonomy=taxonomy(r)))
    regional={}
    census=read(OUT/'freedom_summary.json') if (OUT/'freedom_summary.json').exists() else None
    for cls,v in rules['regional'].items():
        n=v['decisions'];frame=v['structural_tied'];sample=v['sample_roots'];nn=sum(a['region']==cls for a in alw)
        broad=sum(r['no_vector_dominance'] for r in census['rows'] if r['region']==cls) if census else None
        regional[cls]=dict(**v,confirmed_ALW=nn if cls!='I' else None,
            ELR_lower=F(nn,n) if cls!='I' else F(0),
            ELR_sample_HT=F(8*nn,n) if cls!='I' else None,
            ELR_tied_subset_upper=F(nn+frame-sample,n) if cls!='I' else F(frame,n),
            vector_nondominant_candidates=broad,
            candidate_freedom_ratio=F(broad,n) if broad is not None else None,
            ELR_unlabelled_upper=F(nn+broad-sample,n) if cls!='I' and broad is not None else F(broad,n) if broad is not None else None,
            exact_population_ELR=None,
            scope='confirmed lower; HT estimates only tied-G contribution; broad upper includes unlabelled strict-G/vector-tradeoff states; effective controllability not a census')
    simple=[]
    if (OUT/'simple_summary.json').exists():
        ss=read(OUT/'simple_summary.json');by={(v['scenario'],v['tape']):v for v in ss}
        for c in rules['redistribution_cases']:
            sid=c['scenario'];bb=[by[sid,t]['metrics'] for t in range(3)];aa=[originals[sid,'B4',t]['metrics'] for t in range(3)]
            simple.append(dict(scenario=sid,region=regions[sid],all_flows_satisfied=[m['satisfied_ratio']=='1' for m in bb],
                deltas={k:[improvement(a,b,k) for a,b in zip(aa,bb)] for k in ('on_time_ratio',*PRIMARY)},
                before=aa,after=bb))
    types=Counter(t for a in alw for t in a['taxonomy']);configs={a['scenario'] for a in alw}
    repeated=any(sum(t in a['taxonomy'] for a in alw)>=8 and len({a['scenario'] for a in alw if t in a['taxonomy']})>=2 for t in types)
    probe=sign_probe(rows);predictable=any(v['pass_threshold'] for v in probe.values())
    need=bool(alw) and bool(rules['FNT_configs'])
    # If a rule addresses the only repeated exposed failure, RL necessity still unproven.
    simple_solves=bool(simple) and all(all(r['all_flows_satisfied']) for r in simple if r['region']=='F')
    admissibility=dict(Need=need and not simple_solves,Freedom=rules['regional']['F']['multi_H']+rules['regional']['B']['multi_H']>0,
        Controllability=repeated,Predictability=predictable,Scale=None)
    go=all(v is True for v in admissibility.values())
    write('analysis.json',dict(regional=regional,ALW=alw,ALW_count=len(alw),stable_sensitive=all_sensitive,
        sensitive_pairs=len(all_sensitive),paired_roots=verified,suffix_runs=pairs['suffix_runs'],original_endpoint_verified=verified,
        no_strict_O_dominance=sum(not r['strict_O_dominance'] for r in rows),taxonomy=dict(types),
        sign_probe=probe,repeated_ALW_gate=repeated,simple_rule_cases=simple,simple_solves_all_F_cases=simple_solves,
        admissibility=admissibility,learning_region_confirmed=go,Stage8C5_allowed=go,V3_allowed=go,
        need_caveat='ALW or complete policy separation alone does not establish that RL is necessary or scalable',
        survey_scope_limit='131 paired roots sample only top-two scalar G ties; strict scalar G is not vector O dominance. Complete structural census added without changing protocol or result-based resampling. Broad causal actionability remains unresolved.',
        scale_caveat='grid contains at most four F/B flows and at most three simultaneous contenders; scalable necessity beyond rules/exact cohort mixtures not established',
        decision='No policy training; '+('problem finalization admissible' if go else 'RL Learning Region not yet certified'),
        policy_updates=0,held_out_access=False,G8=False))
    print('Roots',verified,'suffix',pairs['suffix_runs'],'ALW',len(alw),'sensitive',len(all_sensitive),flush=True)
    print('Simple F solves',simple_solves,'admissibility',admissibility,flush=True)
    print('Sign probes',encode(probe),flush=True)

if __name__=='__main__':main()
