"""Predeclared vector DAW, exposure attribution, startup audit and legal probe."""
from fractions import Fraction as F
from collections import Counter,defaultdict
from .common import *
from ..stage8c4j.analyze_rules import improvement

KEYS=('on_time_ratio','worst_flow_miss','average_excess','satisfied_ratio','time_excess')
PRIMARY=KEYS[1:]
def comparison(r,a):
    by={(b['tape'],b['action']):b['metrics'] for b in r['branches']}
    delta=[{k:improvement(by[t,r['original']],by[t,a],k) for k in KEYS} for t in range(3)]
    ot=[by[t,a]['on_time']-by[t,r['original']]['on_time'] for t in range(3)]
    sameprimary=[k for k in PRIMARY if all(d[k] is not None and d[k]>=F(1,1000) for d in delta)]
    safe=all(d['on_time_ratio']>=-F(1,100) and all(d[k] is None or d[k]>=0 for k in PRIMARY) for d in delta)
    return dict(action=a,deltas=delta,on_time_packets=ot,ALW=bool(sameprimary) and safe,
        DAW=bool(sameprimary) and safe and all(abs(n)<=1 for n in ot),
        same_throughput=bool(sameprimary) and safe and all(n==0 for n in ot),primary=sameprimary)

def tags(r,scenario):
    ff=[v for v in r['features'] if v['flow'] is not None];out=[]
    if len({v['Z'] for v in ff})>1:out.append('debt_conflict')
    if len({v['traffic_class'] for v in ff})>1:out.append('class_conflict')
    if len({tuple(v['O_X']) for v in ff})>1:out.append('joint_opportunity_conflict')
    if len({v['N'] for v in ff})>1:out.append('exposure_conflict')
    if any(v['boundary_crossing'] for v in ff):out.append('boundary_crossing')
    if any(v['retry'] for v in ff):out.append('retransmission_conflict')
    if scenario['activation']!='continuous' and any(v['flow']=='B2' for v in ff):
        out.append('finite_vs_always_on')
        q=scenario['sessions']['B2'];left,right=q['start_tick'],q['end_tick'];span=right-left
        part='early' if r['tick']<left+span/3 else 'late' if r['tick']>=right-span/3 else 'middle'
        out.append('session_'+part)
    return out

def probe(rows):
    menu=('margin','Z','S1','G','G6','retry','slack');labels=defaultdict(list)
    for r in rows:
        ff={v['action']:v for v in r['features']}
        for a in r['legal']:
            if a==r['original']:continue
            c=comparison(r,a);x,y=ff[a],ff[r['original']]
            pred={}
            for key in menu:
                if x.get(key) is None or y.get(key) is None:
                    pred[key]=0;continue  # public unknown is abstention, never a fabricated ratio
                v=(F(x[key]) if x.get(key) is not None else F(0))-(F(y[key]) if y.get(key) is not None else F(0))
                if key in ('margin','slack'):v=-v
                pred[key]=1 if v>0 else -1 if v<0 else 0
            for k in PRIMARY:
                dd=[d[k] for d in c['deltas']]
                if any(d is None for d in dd):continue
                if all(d>=F(1,1000) for d in dd) or all(d<=-F(1,1000) for d in dd):
                    labels[k].append(dict(config=r['scenario'],root=r['root'],label=1 if dd[0]>0 else -1,pred=pred))
    result={}
    for k,ll in labels.items():
        folds=[];allp=[]
        for cfg in sorted({r['config'] for r in ll}):
            tr=[r for r in ll if r['config']!=cfg];ts=[r for r in ll if r['config']==cfg]
            if not tr:continue
            major=1 if sum(r['label']==1 for r in tr)*2>=len(tr) else -1
            predict=lambda r,key:r['pred'][key] or major
            key=max(menu,key=lambda x:(sum(predict(r,x)==r['label'] for r in tr),-menu.index(x)))
            fold=[(predict(r,key),r['label'],major) for r in ts];allp+=fold
            folds.append(dict(config=cfg,train=len(tr),test=len(ts),selected=key,
                correct=sum(a==b for a,b,m in fold),majority_correct=sum(m==b for a,b,m in fold)))
        n=len(allp);acc=F(sum(a==b for a,b,m in allp),n) if n else None
        baseline=F(sum(m==b for a,b,m in allp),n) if n else None
        recalls=[F(sum(a==b for a,b,m in allp if b==v),sum(b==v for a,b,m in allp)) for v in (1,-1) if any(b==v for a,b,m in allp)]
        result[k]=dict(labels=len(ll),configs=len({r['config'] for r in ll}),positive=sum(r['label']==1 for r in ll),
            cross_config_samples=n,accuracy=acc,majority=baseline,balanced_accuracy=sum(recalls)/len(recalls) if len(recalls)==2 else None,
            pass_threshold=acc is not None and acc>=F(7,10) and acc-baseline>=F(1,10),folds=folds,
            label_scope='only three-CRN stable-sign metric pairs; not certification, not all windows')
    return result

def startup_audit(grid):
    out=[]
    for s in grid:
        if s['activation']=='continuous':continue
        i='B2';session=s['sessions'][i];packets=[p for p in s['packets'] if p['flow_id']==i]
        for tape in range(3):
            audit=read(PRE/'audits'/f"{s['id']}_B4_r{tape}.json")
            old=read(PRE/'rules'/f"{s['id']}_B4_r{tape}.json")
            ids=sorted(s['packet_counts']);index=ids.index(i)
            windows=[]
            for row in audit:
                legal=[a for a,ok in zip(row['actions'],row['mask']) if ok]
                if len(legal)<2 or not any('/B2/' in a for a in legal):continue
                peers={a.split('/')[-2] for a in legal if a!='idle'}
                z=F(row['Z'][index]);mx=max(F(row['Z'][ids.index(j)]) for j in peers)
                windows.append(dict(tick=row['tick'],Z=z,N=row['N'][index],M=row['M'][index],
                    maximal=z==mx,strict_max=z>max((F(row['Z'][ids.index(j)]) for j in peers if j!=i),default=F(-1)),
                    chosen='/B2/' in row['action']))
            first=windows[0] if windows else None;high=next((w for w in windows if w['maximal']),None)
            strict=next((w for w in windows if w['strict_max']),None);served=next((w for w in windows if w['chosen']),None)
            early=[w for w in windows if w['N']<=8]
            lag=bool(first and not any(w['maximal'] for w in early) and (high is None or high['tick']>=session['start_tick']+(session['end_tick']-session['start_tick'])/2))
            def detail(w):
                if w is None:return None
                return dict(**w,elapsed_ms=F(w['tick']-session['start_tick'],30720),
                    remaining_packets_private_analysis=sum(p['generation_tick']>w['tick'] for p in packets))
            result=next(v for v in old['metrics']['flows'] if v['flow']==i)
            out.append(dict(scenario=s['id'],tape=tape,first_conflict=detail(first),first_max_Z=detail(high),
                first_strict_max_Z=detail(strict),first_service=detail(served),first_8_outcomes_windows=len(early),
                early_not_max=sum(not w['maximal'] for w in early),all_conflict_windows=len(windows),
                never_max=high is None,startup_lag=lag,final_miss=result['miss_rate'],terminal_Z=result['Z']))
    return dict(rows=out,session_tapes=len(out),lag_count=sum(r['startup_lag'] for r in out),
        hypothesis_not_presupposed=True,remaining_counts_offline_only=True,
        definition='no maximal raw-Z in first <=8 released outcomes, then first max at/after session midpoint')

def rule_comparisons(grid):
    out=[];flow_moves=[]
    for s in grid:
        sid=s['id'];bb=[read(OUT/'rules'/f'{sid}_B6_r{t}.json') for t in range(3)]
        contrasts=[]
        for old in ('B1','B2','B4','B5'):
            aa=[read(PRE/'rules'/f'{sid}_{old}_r{t}.json') for t in range(3)]
            dd={k:[improvement(a['metrics'],b['metrics'],k) for a,b in zip(aa,bb)] for k in KEYS}
            safe=all(x>=-F(1,100) for x in dd['on_time_ratio']) and all(x is None or x>=0 for x in dd['time_excess'])
            stable=safe and all(x>=0 for k in ('worst_flow_miss','average_excess') for x in dd[k]) and any(all(x>0 for x in dd[k]) for k in ('worst_flow_miss','average_excess'))
            contrasts.append(dict(old=old,new='B6',deltas=dd,stable_continuous_SLA_improvement=stable,
                before=[a['metrics'] for a in aa],after=[b['metrics'] for b in bb]))
            if old=='B4':
                for t,(a,b) in enumerate(zip(aa,bb)):
                    assert a['trace_hash']==b['trace_hash'] and a['outcome_hash']==b['outcome_hash']
                    for x,y in zip(a['metrics']['flows'],b['metrics']['flows']):
                        flow_moves.append(dict(scenario=sid,tape=t,flow=x['flow'],short=x['flow']=='B2' and s['activation']!='continuous',
                            miss_before=x['miss_rate'],miss_after=y['miss_rate'],delta_miss=F(x['miss_rate'])-F(y['miss_rate']),
                            satisfied_before=x['satisfied'],satisfied_after=y['satisfied'],Z_before=x['Z'],Z_after=y['Z']))
        out.append(dict(scenario=sid,contrasts=contrasts))
    return dict(rows=out,flow_moves=flow_moves)

def main():
    grid=strict_configs();gg={s['id']:s for s in grid};regions={r['id']:r['region'] for r in read(PRE/'feasibility.json')['rows']}
    pairs=read(OUT/'paired_summary.json');summ=read(OUT/'rule_summary.json');alw=[];daw=[];sensitive=[]
    attribution=[]
    for r in pairs['rows']:
        alt=[comparison(r,a) for a in r['legal'] if a!=r['original']];tt=tags(r,gg[r['scenario']])
        base=dict(root=r['root'],scenario=r['scenario'],region=regions[r['scenario']],tick=r['tick'],tags=tt,
            G_gap=r['G_gap'],margin_action=r['margin_action'],sensitivity_action=r['sensitivity_action'])
        good=[v for v in alt if v['ALW']];dist=[v for v in alt if v['DAW']]
        if good:alw.append(dict(**base,alternatives=good))
        if dist:daw.append(dict(**base,alternatives=dist,
            margin_solves=any(v['action']==r['margin_action'] for v in dist),
            sensitivity_solves=any(v['action']==r['sensitivity_action'] for v in dist)))
        if r['margin_action']!=r['original']:
            attribution.append(dict(**base,comparison=next(v for v in alt if v['action']==r['margin_action'])))
        for v in alt:
            if any(all(d[k] is not None and d[k]>0 for d in v['deltas']) or all(d[k] is not None and d[k]<0 for d in v['deltas']) for k in PRIMARY):
                sensitive.append(dict(**base,comparison=v))
    regional={}
    for cls in ('F','B'):
        rr=[r for r in summ['rows'] if r['rule']=='B4' and regions[r['scenario']]==cls]
        n=sum(r['metrics']['decisions'] for r in rr);multi=sum(r['multi'] for r in rr);sample=sum(len(r['roots']) for r in rr)
        nd=sum(v['region']==cls for v in daw);na=sum(v['region']==cls for v in alw)
        regional[cls]=dict(configs=len(rr),decisions=n,multi=multi,sample=sample,ALW=na,DAW=nd,
            DER_confirmed_lower=F(nd,n),DER_multi_confirmed_lower=F(nd,multi),DER_HT=F(8*nd,n),
            DER_multi_HT=F(8*nd,multi),DER_unlabelled_upper=F(nd+multi-sample,n),exact_population_DER=None)
    types=Counter(t for d in daw for t in d['tags']);configs=Counter(d['scenario'] for d in daw)
    repeated=[t for t,n in types.items() if n>=8 and len({d['scenario'] for d in daw if t in d['tags']})>=2 and any(d['region']=='F' and t in d['tags'] for d in daw)]
    rc=rule_comparisons(grid);startup=startup_audit(grid);predict=probe(pairs['rows'])
    window_attribution=Counter();bias=Counter()
    for r in summ['rows']:
        if r['rule']!='B4':continue
        for row in read(OUT/'audits'/f"{r['scenario']}_B4_r0.json"):
            if row['legal']<2:continue
            f={v['action']:v for v in row['features']};a,b=row['action'],row['menu']['margin']
            if a!=b:
                window_attribution['margin_changes']+=1;window_attribution['boundary_protection']+=int(f[b]['boundary_crossing'])
                window_attribution['H_critical_interaction']+=int(any(n>sk for n,sk in (v['H'] for v in row['features'])))
                window_attribution['higher_empirical_sensitivity']+=int(F(f[b]['S1'])>F(f[a]['S1']))
                if gg[r['scenario']]['activation']!='continuous':
                    window_attribution['switch_to_short']+=int(f[b]['flow']=='B2' and f[a]['flow']!='B2')
                    window_attribution['switch_from_short']+=int(f[a]['flow']=='B2' and f[b]['flow']!='B2')
            if gg[r['scenario']]['activation']!='continuous' and any(v['flow']=='B2' for v in row['features']):
                bias['short_competition']+=1;bias['long_chosen']+=int(f[a]['flow']!='B2')
                bias['short_chosen']+=int(f[a]['flow']=='B2')
                if f[a]['flow']!='B2':
                    sh=next(v for v in row['features'] if v['flow']=='B2')
                    bias['long_raw_Z_strictly_higher']+=int(F(f[a]['Z'])>F(sh['Z']))
                    bias['long_Z_tie']+=int(F(f[a]['Z'])==F(sh['Z']))
    improvements=[r['scenario'] for r in rc['rows'] if next(v for v in r['contrasts'] if v['old']=='B4')['stable_continuous_SLA_improvement']]
    residual=[d for d in daw if not d['sensitivity_solves']]
    local_residual=[]
    local_rows=[dict(r,original=r['sensitivity_action']) for r in pairs['rows']]
    for r in local_rows:
        aa=[comparison(r,a) for a in r['legal'] if a!=r['original']]
        good=[v for v in aa if v['DAW']]
        if good:local_residual.append(dict(root=r['root'],scenario=r['scenario'],region=regions[r['scenario']],tick=r['tick'],
            chosen_B6=r['original'],alternatives=good,tags=tags(r,gg[r['scenario']])))
    residual_probe=probe(local_rows)
    repeated_residual=[t for t in {t for r in local_residual for t in r['tags']} if
        sum(t in r['tags'] for r in local_residual)>=8 and len({r['scenario'] for r in local_residual if t in r['tags']})>=2
        and any(r['region']=='F' and t in r['tags'] for r in local_residual)]
    admission=dict(Need=bool(local_residual),Freedom=summ['multi']>0,Controllability=bool(repeated_residual),
        Predictability=any(p['pass_threshold'] for p in residual_probe.values()),Scale=None,
        Repetition=bool(repeated_residual),Relevance=any(any(k in ('average_excess','satisfied_ratio','time_excess') for v in r['alternatives'] for k in v['primary']) for r in local_residual))
    result=dict(ALW_count=len(alw),DAW_count=len(daw),same_throughput_DAW=sum(any(v['same_throughput'] for v in d['alternatives']) for d in daw),
        ALW=alw,DAW=daw,regional=regional,configs_with_DAW=dict(configs),taxonomy=dict(types),repeated_types=repeated,
        strict_G_DAW=sum(F(d['G_gap'])>0 for d in daw),
        margin_root_solves=sum(d['margin_solves'] for d in daw),sensitivity_root_solves=sum(d['sensitivity_solves'] for d in daw),
        remaining_baseline_DAW_not_selected_by_B6=len(residual),
        local_B6_residual_DAW=local_residual,local_B6_residual_count=len(local_residual),
        local_B6_residual_probe=residual_probe,local_B6_repeated_types=repeated_residual,RL_admissibility=admission,
        residual_scope='B4-root counterfactual alternatives under B4 continuation; not a residual census under full B6 control',
        margin_action_attribution=attribution,full_window_attribution=dict(window_attribution),raw_Z_exposure_association=dict(bias),
        rule_comparisons=rc,startup=startup,predictability=predict,stable_rule_improvement_configs=improvements,
        paired_roots=pairs['roots'],suffix_runs=pairs['suffix_runs'],
        Route_S_supported=len(improvements)>=2,Route_R_admitted=False,Scale_proven=False,
        B6_gap_closed=False,Learning_Region_certified=False,V3_allowed=False,policy_updates=0,held_out_access=False,G8=False)
    write('analysis.json',result)
    print('4K ALW',len(alw),'DAW',len(daw),'same OT',result['same_throughput_DAW'],'configs',dict(configs),flush=True)
    print('Regional',encode(regional),'B6 stable configs',len(improvements),'startup',startup['lag_count'],'/',startup['session_tapes'],flush=True)
    print('Predictability',encode(predict),flush=True)
if __name__=='__main__':main()
