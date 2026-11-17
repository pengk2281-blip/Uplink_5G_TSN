"""Whole-law contrasts and fresh P2 residual scope; cannot train a policy."""
from fractions import Fraction as F
from collections import Counter
from .common import *
from ..stage8c4k.analyze import comparison,tags,KEYS,PRIMARY
from ..stage8c4j.analyze_rules import improvement

def rule_analysis():
    rows=[];moves=[]
    for s in strict_configs():
        for new in ('P1','P2'):
            bb=[read(OUT/'rules'/f"{s['id']}_{new}_r{t}.json") for t in range(3)]
            contrasts=[]
            for old in ('B1','B4','B5'):
                aa=[read(J/'rules'/f"{s['id']}_{old}_r{t}.json") for t in range(3)]
                dd={k:[improvement(a['metrics'],b['metrics'],k) for a,b in zip(aa,bb)] for k in KEYS}
                safe=all(x>=-F(1,100) for x in dd['on_time_ratio']) and all(x is None or x>=0 for x in dd['time_excess'])
                stable=safe and all(x>=0 for k in ('worst_flow_miss','average_excess') for x in dd[k]) and any(all(x>=F(1,1000) for x in dd[k]) for k in ('worst_flow_miss','average_excess','satisfied_ratio'))
                contrasts.append(dict(old=old,new=new,deltas=dd,stable_SLA_gain=stable,
                    before=[a['metrics'] for a in aa],after=[b['metrics'] for b in bb]))
                for t,(a,b) in enumerate(zip(aa,bb)):
                    assert a['trace_hash']==b['trace_hash'] and a['outcome_hash']==b['outcome_hash']
                    for x,y in zip(a['metrics']['flows'],b['metrics']['flows']):
                        moves.append(dict(scenario=s['id'],tape=t,flow=x['flow'],old=old,new=new,
                            short=x['flow']=='B2' and s['activation']!='continuous',miss_before=x['miss_rate'],
                            miss_after=y['miss_rate'],delta_miss=F(x['miss_rate'])-F(y['miss_rate']),
                            satisfied_before=x['satisfied'],satisfied_after=y['satisfied'],
                            avg_margin_before=x['avg_margin'],avg_margin_after=y['avg_margin'],
                            time_before=x['time_ratio'],time_after=y['time_ratio']))
            rows.append(dict(scenario=s['id'],new=new,contrasts=contrasts))
    p2=[r for r in rows if r['new']=='P2'];m0=[v for v in moves if v['new']=='P2' and v['old']=='B4']
    short=[v for v in m0 if v['short']];long=[v for v in m0 if not v['short']]
    c0=[next(c for c in r['contrasts'] if c['old']=='B4') for r in p2]
    c5=[next(c for c in r['contrasts'] if c['old']=='B5') for r in p2]
    loss=max(-d for c in c0 for d in c['deltas']['on_time_ratio'])
    harmed=[v for v in long if v['satisfied_before'] and not v['satisfied_after']]
    numeric=dict(repeated_gain=sum(v['stable_SLA_gain'] for v in c0)>=2,
        short_all_improve=len(short)==18 and all(v['delta_miss']>0 for v in short),
        long_harm_halved=len(harmed)<=1,
        OT_safe=loss<=F(1,100),availability_safe=all(d is None or d>=0 for c in c0 for d in c['deltas']['time_excess']),
        new_value_vs_margin=sum(v['stable_SLA_gain'] for v in c5)>=2)
    return dict(rows=rows,flow_moves=moves,P2_short=dict(n=len(short),improved=sum(v['delta_miss']>0 for v in short),
        mean=sum(v['delta_miss'] for v in short)/len(short),minimum=min(v['delta_miss'] for v in short),maximum=max(v['delta_miss'] for v in short)),
        P2_always_on=dict(n=len(long),improved=sum(v['delta_miss']>0 for v in long),worsened=sum(v['delta_miss']<0 for v in long),
            satisfied_to_violated=harmed,violated_to_satisfied=[v for v in long if not v['satisfied_before'] and v['satisfied_after']]),
        max_OT_loss=loss,stable_configs_vs_P0=sum(v['stable_SLA_gain'] for v in c0),
        stable_configs_vs_B5=sum(v['stable_SLA_gain'] for v in c5),Route_S_numeric_checks=numeric,
        numeric_Go=all(numeric.values()))

def taxonomy(r,scenario):
    base=tags(r,scenario);out=[]
    cc=r['CC'];co=cc['cohort']
    if any(v['Y'] is not None and F(v['Y'])>0 for v in co) and any(F(v['Z'])>0 for v in co):out.append('R1_multi_constraint')
    if scenario['activation']!='continuous' and r['tick']>=scenario['sessions']['B2']['end_tick']:out.append('R2_post_session_recovery')
    out.append('R3_O_window_exceeded_possible')  # possibility; not a proved missing feature
    if 'exposure_conflict' in base or 'boundary_crossing' in base:out.append('R4_contract_tradeoff')
    return base,out

def main():
    p=read(OUT/'paired_summary.json');s=read(OUT/'rule_summary.json');grid={v['id']:v for v in strict_configs()}
    regions={r['id']:r['region'] for r in read(J/'feasibility.json')['rows']}
    alw=[];daw=[];unstable=[];identical=0;alternatives=0;stable_pairs=0
    for r in p['rows']:
        assert r['root_policy']==r['continuation']=='P2'
        tt,rr=taxonomy(r,grid[r['scenario']]);vv=[]
        for a in r['legal']:
            if a==r['original']:continue
            c=comparison(r,a);vv.append(c);alternatives+=1
            if all(all(d[k] is None or d[k]==0 for k in KEYS) for d in c['deltas']):identical+=1
            stable=any(all(d[k] is not None and d[k]>=F(1,1000) for d in c['deltas']) or
                all(d[k] is not None and d[k]<=-F(1,1000) for d in c['deltas']) for k in PRIMARY)
            stable_pairs+=stable
            if any(any(d[k] is not None and d[k]>0 for d in c['deltas']) and any(d[k] is not None and d[k]<0 for d in c['deltas']) for k in PRIMARY):unstable.append(dict(root=r['root'],action=a))
        base=dict(root=r['root'],scenario=r['scenario'],tick=r['tick'],region=regions[r['scenario']],tags=tt,taxonomy=rr)
        if any(v['ALW'] for v in vv):alw.append(dict(**base,alternatives=[v for v in vv if v['ALW']]))
        if any(v['DAW'] for v in vv):daw.append(dict(**base,alternatives=[v for v in vv if v['DAW']],
            margin_solves=any(v['DAW'] and v['action']==r['margin_action'] for v in vv),
            P1_solves=any(v['DAW'] and v['action']==r['P1_action'] for v in vv)))
    regional={}
    for cls in ('F','B'):
        rows=[v for v in s['rows'] if v['rule']=='P2' and v['tape']==0 and regions[v['scenario']]==cls]
        n=sum(v['metrics']['decisions'] for v in rows);multi=sum(v['multi'] for v in rows);sample=sum(len(v['roots']) for v in rows)
        na=sum(v['region']==cls for v in alw);nd=sum(v['region']==cls for v in daw)
        regional[cls]=dict(decisions=n,multi=multi,sample=sample,ALW=na,DAW=nd,
            ELR_confirmed_lower=F(na,n),ELR_HT=F(8*na,n),ELR_unlabelled_upper=F(na+multi-sample,n),
            DER_confirmed_lower=F(nd,n),DER_HT=F(8*nd,n),DER_unlabelled_upper=F(nd+multi-sample,n),
            exact_population_ELR=None,exact_population_DER=None)
    repeated=[t for t in {t for r in daw for t in r['tags']} if sum(t in r['tags'] for r in daw)>=8 and
        len({r['scenario'] for r in daw if t in r['tags']})>=2 and any(r['region']=='F' and t in r['tags'] for r in daw)]
    ra=rule_analysis()
    write('analysis.json',dict(rule_analysis=ra,roots=p['roots'],suffix_runs=p['suffix_runs'],
        ALW_count=len(alw),DAW_count=len(daw),ALW=alw,DAW=daw,regional=regional,
        repeated_types=repeated,DAW_taxonomy=dict(Counter(t for r in daw for t in r['taxonomy'])),
        alternative_pairs=alternatives,identical_vector_pairs=identical,stable_sign_pairs=stable_pairs,unstable_pairs=len(unstable),
        action_causality_verified=True,causality_scope='fixed natural P2 prefix, one action intervention, same future CRN and P2 continuation; not a universal effect',
        Route_S_Go=False,Route_S_numeric_Go=ra['numeric_Go'],Route_R_Go=False,
        RL_target='RL-D pending/insufficient evidence',V3_allowed=False,policy_updates=0,held_out_access=False,G8=False))
    print('4L ALW/DAW',len(alw),len(daw),'short',ra['P2_short'],'long crosses',len(ra['P2_always_on']['satisfied_to_violated']),flush=True)
    print('Route S numeric',ra['Route_S_numeric_checks'],'identical',identical,'/',alternatives,flush=True)
if __name__=='__main__':main()
