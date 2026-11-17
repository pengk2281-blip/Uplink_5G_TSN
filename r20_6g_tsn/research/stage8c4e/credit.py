"""Known-information potential ancestors and actual paired interval ancestors.

Original stochastic training controllers cannot be reconstructed from their
last checkpoint. We do not call new deterministic continuations their causes.
"""
from collections import defaultdict
from fractions import Fraction as F
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.research.stage8c4_analysis.exact import Window
from r20_6g_tsn.research.stage8c4e.replay import U_between
from .common import *

def horizon_stats(rows):
    result={}
    for which in ('first','last'):
        active=[r for r in rows if r['ancestors']]
        for clock in ('measurement','release'):
            tick_delays=[];dec_delays=[]
            for r in active:
                a=r['ancestors'][0 if which=='first' else -1];target=r[clock]
                tick_delays.append(target-a['tick'])
                target_step=r.get('measurement_step',r['settlement_step']) if clock=='measurement' else r['settlement_step']
                dec_delays.append(target_step-a['step'])
            result[f'{which}_{clock}_ticks']=stats(tick_delays)
            result[f'{which}_{clock}_decision_steps']=stats(dec_delays)
            result[f'{which}_{clock}_GAE_mass']=stats(.855**d for d in dec_delays)
    return result

def potential():
    model=load_model_config(require_verified_gates=False);rows=[];zrows=[]
    for seed in (42,7):
        for n in range(1,7):
            ep=read(OLD/f'runs/A5/{seed}/episode_{n}.json');snap=[restore(r) for r in ep['decisions']]
            for settlement,step in enumerate(ep['transitions']):
                for label in step['vector_costs']:
                    fid=label['flow_id'];start,end=label['measurement_interval'];yt=label['time_normalized']
                    zp=F(label['average_channel'])>0;yp=yt is not None and F(yt)>0
                    if not (zp or yp):continue
                    common=dict(seed=seed,trace=ep['trace'],flow=fid,measurement=end,release=label['release_tick'],
                        interval=[start,end],settlement_step=settlement,
                        measurement_step=sum(ct.tick<end for _,ct,_ in snap)-1,ancestors=[])
                    yr=dict(common);yr['ancestors']=[];zr=dict(common);zr['ancestors']=[]
                    unknown=0
                    for j,(obs,ctx,O) in enumerate(snap[:settlement+1]):
                        if ctx.tick>=end or sum(O.legal_mask)<2:continue
                        flow_index=next(k for k,v in enumerate(obs.flows) if v.contract.flow_id==fid)
                        w=Window(model,obs,ctx,O);qz=None;qy=None
                        # The report interval can outlast the four-opportunity
                        # window; extend reference ONLY for this diagnostic.
                        ops=tuple(o for o in model.opportunities(end) if ctx.tick<=o.start_tick<=end)
                        if not ops:continue
                        w=Window(model,obs,ctx,O,depth=len(ops),ops_override=ops)
                        if zp and all(pid in w.lookup for pid in label['packet_ids']):
                            qz=w.expected_target(lambda s: F(sum(not s[w.lookup[pid]][2] for pid in label['packet_ids'])))
                        if yp and O.time_masks[flow_index] and model.optimistic_delivery(ctx.end_tick)<end:
                            qy=w.expected_target(lambda s:w.unavailable_interval(s,fid,max(start,ctx.tick),end))
                        elif yp:unknown+=1
                        for result,q in ((zr,qz),(yr,qy)):
                            if q and max(q.values())>min(q.values()):
                                result['ancestors'].append(dict(step=j,tick=ctx.tick,leverage=max(q.values())-min(q.values())))
                    if zp:zrows.append(zr)
                    if yp:yr['excluded_unknown_or_before_effect_windows']=unknown;rows.append(yr)
            print('Credit known-cohort audit',seed,n,flush=True)
    summary=[]
    for seed in (42,7):
        for ch,rs in (('Z',zrows),('Y',rows)):
            rr=[r for r in rs if r['seed']==seed]
            summary.append(dict(seed=seed,channel=ch,positive_labels=len(rr),labels_with_potential_ancestor=sum(bool(r['ancestors']) for r in rr),
                potential_batches=len(set((r['trace'],r['settlement_step']) for r in rr if r['ancestors'])),
                delays=horizon_stats(rr)))
    write('credit_potential.json',dict(summary=summary,Y=rows,Z=zrows,
        semantics='Known-cohort expected-effect potential ancestors; full original stochastic policy causal genealogy is NOT identified. No future labels in inputs. Unknown observer timer excluded.',
        cost_clock='measurement=end; training settlement=report release in latest occurred UL transition'))

def actual_intervals():
    rows=[];genealogy=defaultdict(list);baseline_u={}
    for file in sorted((OUT/'replays').glob('*.json')):
        # In this experiment only the current root is intervened on. Pooling
        # different conditioned roots does not create one joint trajectory.
        for root in read(file):
            rr=root['root'];tick=rr['tick'];by=defaultdict(list)
            for r in root['outcomes']:by[(r['replica'],r['continuation'])].append(r)
            for (replica,kind),forks in by.items():
                for fid in forks[0]['unavailable_segments']:
                    c=next(v['contract'] for v in rr['observation']['flows'] if v['contract']['flow_id']==fid)
                    if c['traffic_class']!='A':continue
                    for right in range(3840,rr['horizon']+1,3840):
                        if right<=tick:continue
                        vals=[U_between(r['unavailable_segments'][fid],right-3840,right) for r in forks]
                        if replica==0 and kind=='P1_rule':
                            base=next(r for r in forks if r['action']==rr['rule_action'])
                            ubase=U_between(base['unavailable_segments'][fid],right-3840,right)
                            key=(rr['trace'],fid,right)
                            if key in baseline_u and baseline_u[key]!=ubase:raise ValueError('rule baseline interval differs across roots')
                            baseline_u[key]=ubase
                            if max(vals)>min(vals) and F(ubase)>F(c['eta'])*3840:
                                genealogy[key].append(tick)
                        if max(vals)==min(vals):continue
                        rows.append(dict(trace=rr['trace'],root_tick=tick,flow=fid,replica=replica,continuation=kind,
                            measurement=right,release=right+3840,leverage_ticks=max(vals)-min(vals),
                            measurement_delay_ticks=right-tick,release_delay_ticks=right+3840-tick,
                            scope='Actual root intervention under stated deterministic continuation and CRN, not original training behavior'))
    actual=[]
    for (trace,fid,right),ticks in genealogy.items():
        actual.append(dict(trace=trace,flow=fid,measurement=right,release=right+3840,
            first_control_tick=min(ticks),last_control_tick=max(ticks),ancestors=sorted(set(ticks)),
            first_delay_ticks=right+3840-min(ticks),last_delay_ticks=right+3840-max(ticks),baseline_U_ticks=baseline_u[(trace,fid,right)]))
    write('credit_closed_loop.json',dict(Y_sensitive_interval_roots=rows,actual_rule_genealogy=actual,
        actual_rule_delays={k:stats(r[k] for r in actual) for k in ('first_delay_ticks','last_delay_ticks')},
        summary={k:stats(r[k] for r in rows) for k in ('measurement_delay_ticks','release_delay_ticks','leverage_ticks')},
        limitation='Original tape + rule continuation share the same baseline and admit pooled first/last ancestors among the 35 tested multi roots. Other tapes/controllers are independently conditioned forks. This is NOT original stochastic training genealogy, nor exhaustive over single/H-locked decisions.'))

if __name__=='__main__':potential();actual_intervals()
