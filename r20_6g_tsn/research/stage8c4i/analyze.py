"""Vector oracle headroom and labelled-sample learning windows; no scalar reward invention."""
from collections import defaultdict
from fractions import Fraction as F
from statistics import mean
from .common import *
from .terminal import vector_metrics
from ..stage8c4g.exact import ExactOpportunity
import gzip,pickle

PRIMARY=('average_excess','worst_flow_miss','satisfied_ratio','time_excess')
METRICS=('on_time_ratio',*PRIMARY)

def benefit(base,other,key):
    # Positive means other improves; counts and ratios retain their own units.
    return F(other[key])-F(base[key]) if key in ('on_time_ratio','satisfied_ratio') else F(base[key])-F(other[key])

def stable_alternative(rows,key='metrics'):
    first=rows[0];base=first['short_action'];legal=first['legal_actions'];out=[]
    for a in legal:
        if a==base:continue
        ds=[]
        for r in rows:
            bm=next(v for v in r['branches'] if v['action']==base)[key]
            am=next(v for v in r['branches'] if v['action']==a)[key]
            ds.append({k:benefit(bm,am,k) for k in METRICS})
        common=[k for k in PRIMARY if all(d[k]>0 for d in ds)]
        safe=all(all(d[k]>=0 for k in PRIMARY) and d['on_time_ratio']>=-F(1,100) for d in ds)
        if common and safe:out.append(dict(action=a,common_metrics=common,deltas=ds))
    return out

def ranges(values):
    return dict(n=len(values),mean=sum(values,F(0))/len(values) if values else None,
                max=max(values) if values else None,min=min(values) if values else None)

def main():
    feas=read(OUT/'feasibility.json');horizon=read(OUT/'horizon_summary.json')
    roots=read(OUT/'root_horizons.json');rh={r['root']:r for r in roots}
    original=read(OUT/'terminal_summary.json');rows=[]
    # Add deterministic public metadata to any snapshots collected by the initial executor load.
    for path in sorted((OUT/'terminals').glob('*.json')):
        rr=read(path)
        with gzip.open(PRE/'private_roots'/path.name.replace('.json','.pkl.gz'),'rb') as stream:
            sim,event,ctx,rejected,last,decision=pickle.load(stream)
        obs,O,_=last;matched=ExactOpportunity(sim.config).calculate(obs,ctx,end_override=rr[0]['cut'])
        for r in rr:
            r['horizon_natural_actions']=[v['natural_action'] for v in rh[r['root']]['rows']]
            r['horizon_common_actions']=[v['common_end_action'] for v in rh[r['root']]['rows']]
            for b in r['branches']:
                j=O.action_ids.index(b['action']);hh=[]
                for i,v in enumerate(obs.flows):
                    c=v.contract;fid=c.flow_id;met=next(f for f in b['metrics']['flows'] if f['flow']==fid)
                    tail=next(f for f in b['perfect_tail'] if f['flow']==fid)
                    nshort=sum(p.flow_id==fid and not p.feedback_pending and p.route=='radio' and
                        obs.tick<p.deadline<=r['cut'] for p in obs.packets)
                    assert tail['short_new_unmodelled_packets']==0,'hybrid completion cannot infer unmodelled short outcomes'
                    sm=F(tail['short_Z'])+c.epsilon*nshort
                    hm=F(met['M'])-sm+nshort-O.X[j][i]
                    su=F(tail['short_Y'])*c.period+c.eta_time*(r['cut']-obs.tick) if c.has_time else F(0)
                    hu=F(met['U_ticks'])-su+matched.U[j][i] if c.has_time and O.time_masks[i] else F(met['U_ticks']) if c.has_time else None
                    hh.append(dict(N=met['N'],M=hm,epsilon=c.epsilon,U_ticks=hu,eta=c.eta_time))
                b['hybrid_known_O_plus_realized_remainder']=vector_metrics(hh,b['metrics']['accounting_tick'])
                b['short_U_accounting_end']=r['cut']
        write('terminals/'+path.name,rr);rows.extend(rr)
    original['rows']=rows;write('terminal_summary.json',original)
    classes={r['scenario']:r['classification'] for r in feas['rows']}
    groups=defaultdict(list)
    for r in rows:groups[r['root']].append(r)
    stable=[];hybrid=[];learning=[];horizon_pairs=[];headroom=[];tail_sensitive=[]
    for name,rr in groups.items():
        rr=sorted(rr,key=lambda r:r['replica']);a=rr[0];cls=classes[a['scenario']]
        sa=stable_alternative(rr);sh=stable_alternative(rr,'hybrid_known_O_plus_realized_remainder')
        if sa:stable.append(dict(root=name,scenario=a['scenario'],classification=cls,alternatives=sa))
        if sh:hybrid.append(dict(root=name,scenario=a['scenario'],classification=cls,alternatives=sh))
        if cls!='Infeasible' and F(a['short_gap'])==0 and sa:
            learning.append(dict(root=name,scenario=a['scenario'],alternatives=sa))
        for r in rr:
            baseline=next(v for v in r['branches'] if v['action']==r['short_action'])['metrics']
            bv=next(v for v in r['branches'] if v['action']==r['short_action'])['perfect_tail']
            ta=[v['action'] for v in r['branches'] if any(x[k]!=y[k] for x,y in zip(bv,v['perfect_tail'])
                 for k in ('future_Z','future_Y','future_reward'))]
            tail_sensitive.append(dict(root=name,scenario=a['scenario'],classification=cls,replica=r['replica'],tail_sensitive_actions=ta))
            th={k:max(benefit(baseline,v['metrics'],k) for v in r['branches']) for k in METRICS}
            headroom.append(dict(root=name,scenario=a['scenario'],classification=cls,replica=r['replica'],TH=th,
                per_metric_different_oracle_actions=True))
            short,long=r['horizon_natural_actions'][1],r['horizon_natural_actions'][3]
            if short!=long:
                sm=next(v for v in r['branches'] if v['action']==short)['metrics']
                lm=next(v for v in r['branches'] if v['action']==long)['metrics']
                horizon_pairs.append(dict(root=name,scenario=r['scenario'],replica=r['replica'],short=short,long=long,
                    delta_long_minus_short={k:F(lm[k])-F(sm[k]) for k in METRICS},
                    benefits={k:benefit(sm,lm,k) for k in METRICS}))
    hr={}
    for label in ('all','Boundary','Infeasible'):
        ss=[r for r in headroom if label=='all' or r['classification']==label]
        hr[label]={k:ranges([F(r['TH'][k]) for r in ss]) for k in METRICS}
    principal=[g for g in groups.values() if classes[g[0]['scenario']]!='Infeasible']
    principal_stable=[r for r in stable if r['classification']!='Infeasible']
    frac=F(len(principal_stable),len(principal)) if principal else F(0)
    families=len({r['scenario'] for r in principal_stable})
    oracle_go=frac>=F(1,5) and families>=2
    if oracle_go:
        # Do not silently create a probe configuration after seeing targets.
        raise RuntimeError('Oracle gate passed: execute preregistered A/B/C cross-trace diagnostic, do not seal without it')
    bypair=defaultdict(list)
    for r in horizon_pairs:bypair[r['root']].append(r)
    stable_horizon=[name for name,rr in bypair.items() if len(rr)==2 and
        any(all(F(v['benefits'][k])>0 for v in rr) for k in PRIMARY) and
        all(F(v['benefits']['on_time_ratio'])>=-F(1,100) for v in rr)]
    n=horizon['all_decisions'];upper=sum(r['structural_learning_upper'] for r in feas['rows'])
    profiles={}
    for depth in (2,4,6,8):
        vv=[d for s in horizon['scenarios'] for r in read(OUT/'horizons'/f"{s['scenario'].split('/')[-1]}.json")['states']
            for d in r['rows'] if d['depth']==depth]
        profiles[depth]=dict(states=len(vv),mean_ns=sum(v['ns'] for v in vv)/len(vv),max_ns=max(v['ns'] for v in vv),
            mean_nodes=sum(v['nodes'] for v in vv)/len(vv),max_nodes=max(v['nodes'] for v in vv),
            mean_branches=sum(v['branches'] for v in vv)/len(vv))
    principal_tail=[v for v in tail_sensitive if v['classification']!='Infeasible']
    hybrid_same_tail=[]
    for v in hybrid:
        rr=groups[v['root']];different=False
        for alt in v['alternatives']:
            for r in rr:
                base=next(b for b in r['branches'] if b['action']==r['short_action'])['perfect_tail']
                other=next(b for b in r['branches'] if b['action']==alt['action'])['perfect_tail']
                different|=any(x[k]!=y[k] for x,y in zip(base,other) for k in ('future_Z','future_Y','future_reward'))
        if not different:hybrid_same_tail.append(v['root'])
    result=dict(classes=feas['by_class'],DFR_total=F(1175,n),
        horizon_disagreement=dict(natural=horizon['natural_disagreement'],natural_fraction=F(horizon['natural_disagreement'],horizon['states']),
            common_end=horizon['common_end_disagreement'],root_states=len(bypair),root_paired_labels=len(horizon_pairs),
            stable_longer_roots=stable_horizon,pairs=horizon_pairs),
        profiles=profiles,TH=hr,headroom_rows=headroom,
        terminal_incremental=dict(tail_sensitive_rows=tail_sensitive,
            primary_label_count=len(principal_tail),primary_tail_sensitive=sum(bool(v['tail_sensitive_actions']) for v in principal_tail),
            primary_tail_only_TH_zero=not any(v['tail_sensitive_actions'] for v in principal_tail),
            hybrid_stable_roots=len(hybrid),hybrid_stable_primary_roots=sum(v['classification']!='Infeasible' for v in hybrid),
            hybrid_stable_same_tail_roots=hybrid_same_tail,
            caveat='Hybrid improvements with an identical tail are short expectation/threshold-geometry effects; they do not prove terminal-value headroom or paired realized improvement.'),
        all_action_oracle=dict(roots=len(groups),suffix_runs=original['suffix_runs'],stable_roots=stable,
            stable_hybrid_roots=hybrid,primary_roots=len(principal),primary_stable_roots=len(principal_stable),
            primary_stable_fraction=frac,primary_stable_families=families,predictor_gate=oracle_go),
        ELW=dict(preregistered_root_confirmed=len(learning),roots=len(groups),primary_roots=len(principal),
            states=learning,all_decision_ELR=None,global_lower=F(0),global_upper=F(upper,n),
            structural_candidate_count=upper,unlabelled_structural_candidates_not_extrapolated=True,
            root_sample_ELR=F(len(learning),len(groups))),
        terminal_probe=dict(executed=False,reason='perfect-terminal principal stable headroom gate failed',
            A_physical_EV=None,B_physical_Z_EV=None,C_physical_Z_Y_EV=None,
            Z_incremental_information='not empirically evaluated',Y_incremental_information='not empirically evaluated',
            terminal_Y_predictability='unknown; not an observed failure',policy_updates=0),
        reopening=dict(feasibility_certified=True,effective_windows_demonstrated=bool(learning),
            stable_harmful_truncation=False,perfect_terminal_stable_gap_repair=False,
            legal_predictability=False,VQ_nonredundant_terminal_prediction=False,
            paired_stable_principal_direction=bool(principal_stable),
            offline_exact_budget=max(s['runtime_ns']-s['isolated_diagnostic_ns'] for s in horizon['scenarios'])<120e9),
        policy_reopening='No-Go',Stage8C5_allowed=False,G8=False,held_out_used=False,policy_updates=0,
        limitations=['Expected SLA witnesses do not guarantee every iid realization.',
            'Only original 36 roots have all-action long labels; global ELR is bounded, not exactly identified.',
            'Two common tapes cannot establish expected infinite-horizon oracle optimality or statistical significance.',
            'Perfect terminal uses hindsight outcomes, and per-objective maximizers can differ.',
            'Natural-horizon U accounting changes are not search-depth truncation.',
            'Mixed O expectation plus realized future arrivals is diagnostic only, not a deployable terminal architecture.',
            'No predictor was fitted after oracle No-Go; predictability is unknown, not disproved.'])
    write('analysis.json',result)
    print('4I all-action principal oracle:',len(principal_stable),'/',len(principal),
        'ELW sampled',len(learning),'global upper',upper,'/',n,'predictor skipped',not oracle_go,flush=True)

if __name__=='__main__':main()
