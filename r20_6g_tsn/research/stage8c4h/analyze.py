from collections import Counter,defaultdict
from fractions import Fraction as F
from math import ceil
from .common import *
from ...model.config import load_model_config
from ..stage8c4g.exact import calendar_after

def numeric(x):return F(x) if isinstance(x,str) else F(x)

def category(m,n):
    step=F(1,n)
    return 'safe' if m>step else 'near_boundary' if abs(m)<=step else 'violating' if m>=-2*step else 'severe_violating'

def main():
    summary=read(OUT/'rule_summary.json');traces=read(OUT/'development_V2_traces.json');rows=[];flows=[];bounds=[]
    model=load_model_config(require_verified_gates=False)
    for s in traces:
        capacity_groups=defaultdict(list)
        # Perfect radio relaxation: each packet needs one current legal UL, ignore
        # UE/retry constraints. V2 deadlines form disjoint 1ms arrival cohorts.
        for p in s['packets']:
            g=p['generation_tick'];d=g+p['deadline_duration_ticks'];ready=g+model.preparation_ticks
            ops=[op.opportunity_id for op in calendar_after(model,ready,d) if model.optimistic_delivery(op.end_tick)<=d]
            capacity_groups[g].append(ops)
        upper=0;isolated=0
        for group in capacity_groups.values():
            ops=set(op for choices in group for op in choices)
            upper+=min(len(group),len(ops));isolated+=sum(not choices for choices in group)
        contracts={v['flow_id']:read(V2)['class_'+v['contract']] for v in s['contracts']}
        required=sum(ceil((1-numeric(contracts[i]['epsilon']))*n) for i,n in s['packet_counts'].items())
        bounds.append(dict(scenario=s['id'],perfect_radio_on_time_upper=upper,minimum_OT_for_all_average_SLAs=required,
            all_average_SLAs_simultaneously_possible_by_bound=required<=upper,
            individually_no_path_packets=isolated,
            meaning='Relaxed deterministic ceiling, not expected-p oracle; no future result used. Disjoint arrival-cohort legal-window unions.'))
        for kind in ('B0','B1','B2','B3','B4'):
            run=next(r for r in summary if r['scenario']==s['id'] and r['rule']==kind)
            audit=read(OUT/'audits'/f"{s['id'].split('/')[-1]}_{kind}.json")
            many=[a for a in audit if a['legal']>1];nonempty=[a for a in audit if a['candidates']>0]
            positive=[a for a in audit if a['Y_positive']]
            trajectory=[]
            for j,c in enumerate(s['contracts']):
                zs=[numeric(a['Z'][j]) for a in audit];ys=[numeric(a['Y'][j]) for a in audit if a['Y'][j] is not None]
                def motion(values):return dict(growth=sum(b>a for a,b in zip(values,values[1:])),decline=sum(b<a for a,b in zip(values,values[1:])),
                    constant=sum(b==a for a,b in zip(values,values[1:])),max=max(values,default=F(0)),last=values[-1] if values else None)
                trajectory.append(dict(flow=c['flow_id'],Z=motion(zs),Y=motion(ys) if ys else None))
            n=len(audit); reasonable=sum(a['reasonable']>1 for a in audit)
            row=dict(scenario=s['id'],rule=kind,metrics=run['metrics'],collection_ms=run['collection_ns']/1e6,
                O_fraction=run['O_ns']/run['collection_ns'],decisions=n,empty=sum(a['candidates']==0 for a in audit),
                H_unique=sum(a['candidates']>0 and a['legal']==1 for a in audit),multiple=len(many),
                O_clear_winner=sum(numeric(a['gap'])>F(1,20) for a in many),near_tie=sum(numeric(a['gap'])<=F(1,20) for a in many),
                DFR=F(reasonable,n),DFR_nonempty=F(reasonable,len(nonempty)) if nonempty else None,
                DFR_multiple=F(reasonable,len(many)) if many else None,
                O_action_changes=sum(a['O_change'] for a in audit),
                Z_overlap_tags=sum(a['O_change'] and a['Z_tag'] for a in audit),
                Y_overlap_tags=sum(a['O_change'] and a['Y_tag'] for a in audit),
                externality_windows=sum(a['cross_flow_externality'] for a in audit),
                cross_flow_competition_windows=sum(len({pid.split('/')[-2] for pid,ok in zip(a['actions'],a['mask'])
                    if ok and pid!='idle'})>1 for a in audit),
                externality_action_changes=sum(a['O_change'] and a['cross_flow_externality'] for a in audit),
                last_opportunity_changes=sum(a['O_change'] and a['H_critical'] for a in audit),
                positive_Y=len(positive),positive_Y_sensitive=sum(a['Y_action_sensitive'] for a in positive),
                positive_Y_H_locked=sum(a['legal']==1 for a in positive),positive_Y_masked=sum(not a['Y_safe'] for a in positive),
                positive_Y_multi_no_difference=sum(a['legal']>1 and not a['Y_action_sensitive'] for a in positive),
                trajectories=trajectory)
            rows.append(row)
            for v in run['metrics']['flows']:
                flows.append(dict(scenario=s['id'],rule=kind,**v,
                    avg_category=category(numeric(v['avg_margin']),v['N']),
                    time_category=category(numeric(v['time_margin']),run['metrics']['accounting_tick']//3840)
                    if v['time_margin'] is not None else None))
            assert run['metrics']['on_time']<=upper
    migrations=[]
    for s in traces:
        for before,after in (('B1','B4'),('B3','B4')):
            a={v['flow']:v for v in flows if v['scenario']==s['id'] and v['rule']==before}
            b={v['flow']:v for v in flows if v['scenario']==s['id'] and v['rule']==after}
            changes_flow=[dict(flow=i,avg_before=a[i]['avg_margin'],avg_after=b[i]['avg_margin'],
                satisfied_before=a[i]['satisfied'],satisfied_after=b[i]['satisfied'],
                M_delta=b[i]['M']-a[i]['M']) for i in a]
            migrations.append(dict(scenario=s['id'],before=before,after=after,
                satisfied_to_violated=sum(a[i]['satisfied'] and not b[i]['satisfied'] for i in a),
                violated_to_satisfied=sum(not a[i]['satisfied'] and b[i]['satisfied'] for i in a),flows=changes_flow))
    pair=read(OUT/'paired_summary.json')['rows'];rootgroup=defaultdict(list)
    for r in pair:rootgroup[r['root']].append(r)
    stable=[];count=Counter();per=defaultdict(Counter)
    for r in pair:
        key=r['scenario'];d={k:numeric(v) for k,v in r['delta_long'].items()}
        primary=any(d[k]!=0 for k in ('average_excess','time_excess','satisfied_ratio','worst_flow_miss'))
        labels=dict(primary_long_nonzero=primary,any_additive_residual=any(numeric(x)!=0 for x in r['residual_M']+r['residual_U']),
            any_beyond_O_tail=any(numeric(x)!=0 for x in r['tail_only_M']+r['tail_only_U']),
            service_redistribution=sum(numeric(v) for v in r['deltaM'])==0 and any(numeric(v)!=0 for v in r['deltaM']),
            boundary_crossing=d['satisfied_ratio']!=0,B_beneficial=r['B_beneficial_primary'])
        for k,v in labels.items():count[k]+=v;per[key][k]+=v
    for name,rr in rootgroup.items():
        good=lambda r,k:numeric(r['delta_long'][k])<0 if k=='satisfied_ratio' else numeric(r['delta_long'][k])>0
        common=[k for k in ('average_excess','time_excess','satisfied_ratio','worst_flow_miss') if all(good(r,k) for r in rr)]
        if len(rr)==2 and common and all(numeric(r['delta_long']['on_time_ratio'])<=F(1,100) for r in rr):
            stable.append(dict(root=name,scenario=rr[0]['scenario'],common_beneficial_metrics=common))
    b4=[r for r in rows if r['rule']=='B4'];alln=sum(r['decisions'] for r in b4)
    result=dict(rule_results=rows,flow_boundaries=flows,boundary_migrations=migrations,physical_bounds=bounds,
        B4_aggregate=dict(decisions=alln,O_action_changes=sum(r['O_action_changes'] for r in b4),
            externality_windows=sum(r['externality_windows'] for r in b4),
            cross_flow_competition_windows=sum(r['cross_flow_competition_windows'] for r in b4),
            DFR=sum((r['DFR']*r['decisions'] for r in b4),F(0))/alln,
            positive_Y=sum(r['positive_Y'] for r in b4),positive_Y_sensitive=sum(r['positive_Y_sensitive'] for r in b4),
            collection_ns=sum(r['collection_ms']*1e6 for r in b4),O_fraction=sum(next(q for q in summary if q['scenario']==r['scenario'] and q['rule']=='B4')['O_ns'] for r in b4)/sum(r['collection_ms']*1e6 for r in b4)),
        runtime=dict(five_rule_collection_ns=sum(r['collection_ns'] for r in summary),
            five_rule_O_ns=sum(r['O_ns'] for r in summary),
            O_fraction_of_five_rule_collection=sum(r['O_ns'] for r in summary)/sum(r['collection_ns'] for r in summary),
            paired_suffix_ns=sum(sum(r['cpu_ns']) for r in pair),
            paired_O_breakdown='not separately recorded; no invented full-study O fraction'),
        long_diagnostics=dict(roots=len(rootgroup),paired_labels=len(pair),counts=dict(count),per_trace={k:dict(v) for k,v in per.items()},
            stable_beneficial_roots=stable,stable_beneficial_fraction=F(len(stable),len(rootgroup)) if rootgroup else F(0),
            stable_beneficial_families=len(set(r['scenario'] for r in stable)),
            caveats=['Any long-O residual includes finite-tape radio noise; tail-only labels separately remove realized known-cohort short outcomes.',
                'Only current action changes; all downstream B4 actions remain closed loop, so labels are continuation-specific.',
                'Nonlinear SLA ratios/counts have no canonical additive O subtraction. Long paired effects are reported without invalid unit subtraction.',
                'Availability accounting start/end is whole V2 interval; one receiver cycle/horizon is a conservative band, not minimum physical tick resolution.',
                'Two replicas and 36 developer roots are not independent expected-return certification.']))
    write('analysis.json',result)
    print('4H B4 aggregate',encode(result['B4_aggregate']),flush=True)
    print('Long diagnostics',encode(result['long_diagnostics']),flush=True)

if __name__=='__main__':main()
