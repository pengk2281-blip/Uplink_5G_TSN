"""Signed vector contrasts, estimator history value and recovery diagnostics."""
from fractions import Fraction as F
from statistics import mean,median
from math import ceil
from .common import *
from .grid import E,H
from ..stage8c4h.replay import between

KEYS=('on_time_ratio','average_excess','satisfied_ratio','worst_flow_miss','time_excess')
PRIMARY=KEYS[1:]
def numbers(value):
    if isinstance(value,dict):return {k:numbers(v) for k,v in value.items()}
    if isinstance(value,list):return [numbers(v) for v in value]
    if isinstance(value,str):
        try:return F(value)
        except (ValueError,ZeroDivisionError):return value
    return value
def effect(a,b,k):
    if a[k] is None or b[k] is None:return None
    return b[k]-a[k] if k in ('on_time_ratio','satisfied_ratio') else a[k]-b[k]
def stable_keys(dd):
    safe=all(x>=-F(1,100) for x in dd['on_time_ratio'])
    return [k for k in PRIMARY if all(x is not None and x>=F(1,1000) for x in dd[k]) and safe
        and all(x is None or x>=-F(1,1000) for other in PRIMARY if other!=k for x in dd[other])]
def aggregate(xs):
    xs=[float(x) for x in xs if x is not None]
    return dict(n=len(xs),mean=mean(xs) if xs else None,median=median(xs) if xs else None,
        P90=sorted(xs)[max(0,ceil(.9*len(xs))-1)] if xs else None,
        maximum=max(xs) if xs else None)
def classify(p):
    return min((F(1,20),F(1,10),F(1,5)),key=lambda q:(abs(q-p),q))

def bins(row,s):
    cc={c['flow_id']:c['contract'] for c in s['contracts']};ans=[]
    for left in range(0,H,64*30720):
        right=min(H,left+64*30720);fs=[];good=n=0
        for fid,contract in cc.items():
            ps=[p for p in row['packet_outcomes'] if p['flow']==fid and left<p['deadline']<=right]
            if not ps:continue
            N=len(ps);M=sum(not p['on_time'] for p in ps);n+=N;good+=N-M
            fs.append((F(M,N),max(F(0),F(M,N)-(F(1,10) if contract=='A' else F(1,5)))))
        ans.append(dict(left=left,right=right,on_time_ratio=F(good,n) if n else None,
            worst_flow_miss=max((m for m,e in fs),default=None),average_excess=sum(e for m,e in fs)/len(fs) if fs else None,
            unavailable_ticks={fid:between(sg,left,right) for fid,sg in row['unavailable_segments'].items()}))
    return ans

def recovery(row,ref,s):
    rows=row['audit'];rr=[];bb=bins(row,s);ob=bins(ref,s)
    for j,t0 in enumerate(E[1:-1],1):
        end=E[j+1];segment=[r for r in rows if t0<=r['tick']<end]
        prior=next((r for r in reversed(rows) if r['tick']<t0),None)
        if not prior or not segment:continue
        hit=None
        # Eight successive decisions, with at least one new released observation.
        for index in range(len(segment)-7):
            win=segment[index:index+8]
            if win[-1]['released_feedback']>prior['released_feedback'] and all(abs(r['p_hat']-r['p_true'])<=F(3,100) for r in win):
                hit=win[0]['tick']-t0;break
        hS=None;flags=[]
        for a,b in zip(bb,ob):
            if a['left']<t0 or a['right']>end:continue
            ok=a['on_time_ratio'] is not None and b['on_time_ratio'] is not None
            if ok:
                ok=(b['on_time_ratio']-a['on_time_ratio']<=F(1,100) and
                    a['worst_flow_miss']-b['worst_flow_miss']<=F(1,1000) and
                    a['average_excess']-b['average_excess']<=F(1,1000))
            flags.append((a['right'],ok))
            if len(flags)>=3 and all(z for t,z in flags[-3:]):hS=a['right']-t0;break
        lags={};overs={}
        for field in ('Z','Y'):
            values=[];delay=[]
            for i,v0 in enumerate(prior[field]):
                if v0 is None:continue
                peak=max(r[field][i] for r in segment)
                values.append(max(F(0),peak-v0));prev=v0;first=None
                for r in segment:
                    if r[field][i]>prev and first is None:first=r['tick']-t0
                    prev=r[field][i]
                if first is not None:delay.append(first/30720)
            lags[field]=aggregate(delay);overs[field]=aggregate(values)
        rr.append(dict(switch_tick=t0,regime_index=j,estimation_recovery_ms=hit/30720 if hit is not None else None,
            relative_SLA_recovery_ms=hS/30720 if hS is not None else None,SLA_right_censored=hS is None,
            estimation_right_censored=hit is None,lag_ms=lags,overshoot=overs,
            debt_already_positive=any(v and v>0 for v in prior['Z']) or any(v and v>0 for v in prior['Y'])))
    return rr

def main():
    grid=read(OUT/'grid.json');summary=numbers(read(OUT/'run_summary.json'))
    by={(r['scenario'],r['CRN'],r['controller']):r for r in summary['rows']}
    comparisons=[];behavior=[];history=[];recoveries=[];vq=[];matrix=[]
    for s in grid:
        sid=s['id'];raw={(t,k):numbers(read(OUT/f'runs/{sid}_{k}_{t}.json')) for t in (0,1,2) for k in ('C0','C1','C2W','C2E','H')}
        for old in ('C0','C2W','C2E','H'):
            dd={k:[effect(raw[t,old]['metrics'],raw[t,'C1']['metrics'],k) for t in (0,1,2)] for k in KEYS}
            comparisons.append(dict(scenario=sid,factor=s['factor'],old=old,new='C1',deltas=dd,stable_primary=stable_keys(dd)))
        for t in (0,1,2):
            for k in ('C0','C1','C2W','C2E','H'):
                r=raw[t,k];audit=r['audit'];truth=[z['p_true'] for z in audit]
                history.append(dict(scenario=sid,CRN=t,controller=k,
                    nominal_MAE=aggregate(abs(F(1,10)-p) for p in truth),
                    window_MAE=aggregate(abs(z['p_window']-z['p_true']) for z in audit),
                    EWMA_MAE=aggregate(abs(z['p_ewma']-z['p_true']) for z in audit),
                    nominal_class_accuracy=mean(classify(F(1,10))==p for p in truth),
                    window_class_accuracy=mean(classify(z['p_window'])==z['p_true'] for z in audit),
                    EWMA_class_accuracy=mean(classify(z['p_ewma'])==z['p_true'] for z in audit)))
                recoveries.append(dict(scenario=sid,factor=s['factor'],CRN=t,controller=k,rows=recovery(r,raw[t,'C1'],s)))
                a,b=raw[t,'C0']['audit'],audit
                assert len(a)==len(b) and all(x['tick']==y['tick'] for x,y in zip(a,b))
                behavior.append(dict(scenario=sid,CRN=t,controller=k,
                    action_changes_vs_C0=sum(x['action']!=y['action'] for x,y in zip(a,b)),
                    multi=sum(z['legal']>1 for z in b),decisions=len(b),
                    Z_ranking_events=sum(z['Z_changes_ranking'] for z in b),Y_ranking_events=sum(z['Y_changes_ranking'] for z in b),
                    Y_sensitive=sum(len({y for y,ok in zip(z['gy'],z['mask']) if ok})>1 for z in b),
                    H_violations=sum(not z['mask'][z['actions'].index(z['action'])] for z in b),
                    identical_trace_uniforms=r['trace_sha']==raw[t,'C0']['trace_sha'] and r['uniform_sha']==raw[t,'C0']['uniform_sha']))
                matrix.append(dict(scenario=sid,factor=s['factor'],CRN=t,controller=k,metrics=r['metrics']))
            vq.append(dict(scenario=sid,CRN=t,
                deltas={key:effect(raw[t,'H']['metrics'],raw[t,'C0']['metrics'],key) for key in KEYS}))
    ALR=[];AG=[]
    for s in grid:
        cc={c['old']:c for c in comparisons if c['scenario']==s['id']}
        if cc['C0']['stable_primary']:AG.append(s['id'])
        shared=set(cc['C0']['stable_primary'])&set(cc['C2W']['stable_primary'])&set(cc['C2E']['stable_primary'])
        if shared:ALR.append(dict(scenario=s['id'],primary=sorted(shared)))
    repeated=len([x for x in ALR if 'nominal' not in x['scenario']])>=2
    # No coefficient oracle or target learning is admitted without reference AH.
    admission=dict(stable_AG=bool(AG),remaining_after_both_simple=bool(ALR),repeated_regimes=repeated,
        adaptive_target_predictability_verified=False,nontrivial_control_scale_verified=False)
    out=dict(comparisons=comparisons,behavior=behavior,history=history,recovery=recoveries,
        VQ_vs_H=vq,matrix=matrix,stable_AG_configs=AG,ALR=ALR,admission=admission,
        RL_role='E4' if not all(admission.values()) else 'E1',V3_allowed=False,Stage8C5_allowed=False,
        coefficient_probe_started=False,adaptive_target_probe_started=False,
        oracle_is_global_upper_bound=False,policy_updates=0,held_out_access=False,G8=False)
    write('analysis.json',out)
    print('AG',len(AG),'ALR',len(ALR),'role',out['RL_role'],flush=True)
if __name__=='__main__': main()
