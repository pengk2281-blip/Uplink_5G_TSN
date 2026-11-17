import cProfile,pstats,tracemalloc
from copy import deepcopy
from time import perf_counter_ns
from statistics import median,mean
from fractions import Fraction as F
from r20_6g_tsn.structured_rl.opportunity import JointOpportunity
from r20_6g_tsn.structured_rl.contracts import load_settings
from r20_6g_tsn.research.stage8c3c.test_structured import fixture
from rl_training.stage8c4f_approximator import MODEL,public_state,guidance
from rl_training.stage8c4g_residual import Fit,np
from .common import *
from .exact import ExactOpportunity,identical
from .structure import graph,isolated,analytical,coordinate_bounds,certified_action,calendar
from .data import source_states

def elapsed(fn,reps):
    times=[];v=None
    fn()  # identical one warmup per interface
    for _ in range(reps):
        t=perf_counter_ns();v=fn();times.append(perf_counter_ns()-t)
    return v,stats(times)

def inferred_row(ob,ct,fit,override=None):
    """Forward-only inference DTO. No exact labels/DP/trace/G fields."""
    ops=calendar(MODEL,ob,ct,override)
    s=public_state(ob,ct,window_override=ops);s['graph']=graph(MODEL,ob,ct,s['depth'],ops)['closure']
    ana=analytical(MODEL,ob,ct,s,override)
    local=isolated(MODEL,ob,ct,s,override) if fit.residual and ana is None else tuple(tuple((F(0),F(0)) for v in ob.flows) for _ in s['action_ids'])
    r=dict(id='online',group='online',tick=ct.tick,features=s,local=[[[float(x),float(u)] for x,u in rr] for rr in local],
        analytic_exact=ana is not None,analytic_output=[[[float(x),float(u/v.contract.period)] for x,u,v in zip(xx,uu,ob.flows)] for xx,uu in zip(ana.X,ana.U)] if ana else None)
    return r

def decide(ob,ct,fit,ex,eu,override=None):
    ops=calendar(MODEL,ob,ct,override)
    s=public_state(ob,ct,window_override=ops);legal=[a for a,k in enumerate(s['mask']) if k]
    if len(legal)==1:return legal[0],'sole_H'
    ana=analytical(MODEL,ob,ct,s,override)
    if ana is not None:
        score=[sum(v.Z*x-(v.Y or 0)*u/v.contract.period**2 for x,u,v in zip(xx,uu,ob.flows)) for xx,uu in zip(ana.X,ana.U)]
        return max(legal,key=score.__getitem__),'exact_analytic'
    a,bounds=certified_action(ob,s,coordinate_bounds(MODEL,ob,ct,s))
    if a is not None:return a,'interval_certificate'
    s['graph']=graph(MODEL,ob,ct,s['depth'],override)['closure']
    local=isolated(MODEL,ob,ct,s,override) if fit.residual else tuple(tuple((0,0) for v in ob.flows) for _ in s['action_ids'])
    r=dict(id='online',group='online',tick=ct.tick,features=s,local=[[[float(x),float(u)] for x,u in rr] for rr in local],analytic_exact=False,analytic_output=None)
    p=fit.predict([r])['online'];g=guidance(r,p,'O1');order=sorted(legal,key=lambda a:-g[a])
    env=ex*sum(s['Z'])+eu*sum(s['Y_T'])
    uncertain=any(v.contract.has_time and not ok for v,ok in zip(ob.flows,s['time_masks']))
    if g[order[0]]-g[order[1]]>2*env and not uncertain:return order[0],'empirical_model'
    op=ExactOpportunity(MODEL).calculate(ob,ct,window_override=override)
    score=[sum(v.Z*x-(v.Y or 0)*u/v.contract.period**2 for x,u,v in zip(xx,uu,ob.flows)) for xx,uu in zip(op.X,op.U)]
    return max(legal,key=score.__getitem__),'optimized_exact_fallback'

def main(suffix=''):
    # This module runs after supervised fits end. No competing background work.
    d=read(OUT/'dataset.json');scaling=[]
    for nf in (2,4,6,8):
        for dep in (2,4,6):
            for attempts in (1,2):
                ob,ct,_=fixture(deadlines=(245760,)*nf,z=(1,)*nf);m=__import__('dataclasses').replace(MODEL,max_attempts=attempts)
                settings=deepcopy(load_settings());settings['opportunity']['depth']=dep
                ref=JointOpportunity(m,settings);fast=ExactOpportunity(m,settings)
                ro,rtime=elapsed(lambda:ref.calculate(ob,ct),5);fo,ftime=elapsed(lambda:fast.calculate(ob,ct),5)
                if not identical(ro,fo):raise ValueError('scaling exact mismatch')
                fast_profile=deepcopy(fast.profile)  # capture OUTSIDE tracemalloc overhead
                tracemalloc.start();fast.calculate(ob,ct);peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
                prof=cProfile.Profile();prof.enable();ref.calculate(ob,ct);prof.disable();ps=pstats.Stats(prof)
                functions=[dict(file=k[0],line=k[1],name=k[2],primitive_calls=v[0],calls=v[1],exclusive_sec=v[2],cumulative_sec=v[3]) for k,v in ps.stats.items()]
                functions.sort(key=lambda f:-f['exclusive_sec'])
                scaling.append(dict(flows=nf,depth=dep,attempts=attempts,reference_ns=rtime,optimized_ns=ftime,
                    speedup=rtime['median']/ftime['median'],nodes=fo.nodes,branches=fo.branches,peak_optimized_bytes=peak,
                    optimized_profile=fast_profile,reference_profile_top=functions[:20],reference_profile_total_sec=ps.total_tt))
                print('4G profile',nf,dep,attempts,'ms',round(rtime['median']/1e6,3),'->',round(ftime['median']/1e6,3),flush=True)
    write('scaling'+suffix+'.json',dict(rows=scaling,CPU_threads=1,batch=1,warmup=1,repeats=5,memory_separate=True))
    # Both fixed full/residual algorithms are timed; no result-driven refit.
    runtime=[]
    for name in ('full','residual'):
        record=read(OUT/f'models/{name}.json');ex=max(f['calibration']['eX'] for f in record['fits']);eu=max(f['calibration']['eU'] for f in record['fits'])
        fit=Fit.load(OUT/(name+'_supervised_diagnostic.pt'),d['core'][:1]);times=[]
        for corpus,rid,group,ob,ct,ref,override in source_states():
            if corpus!='development':continue
            re,rt=elapsed(lambda:JointOpportunity(MODEL).calculate(ob,ct),3)
            opt,ot=elapsed(lambda:ExactOpportunity(MODEL).calculate(ob,ct),3)
            pick,ht=elapsed(lambda:decide(ob,ct,fit,ex,eu),3)
            action,level=pick;row=next(r for r in d['development'] if r['id']==rid)
            regret=max(row['G'][a] for a in row['legal'])-row['G'][action]
            times.append(dict(id=rid,reference_ns=rt['median'],optimized_ns=ot['median'],hybrid_ns=ht['median'],level=level,
                in_sample_diagnostic_regret=regret,actual_forward_labels_absent=True))
        runtime.append(dict(target=name,rows=times,reference_ns=stats(t['reference_ns'] for t in times),optimized_ns=stats(t['optimized_ns'] for t in times),
            hybrid_ns=stats(t['hybrid_ns'] for t in times),optimized_exact_speedup=sum(t['reference_ns'] for t in times)/sum(t['optimized_ns'] for t in times),
            hybrid_saving_vs_optimized=1-sum(t['hybrid_ns'] for t in times)/sum(t['optimized_ns'] for t in times),
            fallback_rate=mean(t['level']=='optimized_exact_fallback' for t in times),levels={l:sum(t['level']==l for t in times) for l in sorted({t['level'] for t in times})},
            parameters=fit.params,calibration_type='training-only empirical maxima; not a guarantee',
            accuracy_scope='final diagnostic fits, not out-of-trace certification; CV ranking separate'))
    write('timing'+suffix+'.json',dict(results=runtime,interface='H/features+analytic+bounds+graph+local(if residual)+inference+exact fallback',
        CPU_threads=1,batch=1,warmup=1,repeats=3,real_time_claim=False))

if __name__=='__main__':
    import sys
    main('_calendar_optimized' if '--calendar' in sys.argv else '')
