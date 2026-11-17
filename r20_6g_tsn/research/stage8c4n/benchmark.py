"""Matched causal DTO timing and open/closed-distribution structural checks."""
from time import perf_counter_ns
import tracemalloc
import statistics
from rl_training.stage8c4n_reporting import np
from rl_training.stage8c4n_learning import torch
from .common import *
from .runtime import run,annotate,teacher_label
from .structure import safety,features
from ..stage8c4h.runtime import rule_action
from ..stage8c3c.test_structured import fixture,MODEL
from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
from rl_training.stage8c4n_learning import Learner,pack

def student_forward(policy,model,ob,ctx,variant='B4'):
    view=safety(model,ob,ctx,use_dominance=variant not in ('B1','B2'))
    ff,mask=features(model,ob,ctx,view,variant);x,p,m=pack([dict(features=ff,mask=mask)])
    with torch.no_grad(): logits=policy(x,p,m)[0,:len(mask)]
    cp={p.packet_id:p for p in ctx.candidates};top=logits.max()
    j=min([j for j,q in enumerate(logits) if q==top],key=lambda j:(cp[view.actions[j]].deadline_tick if view.actions[j]!='idle' else 10**30,view.actions[j]))
    return j,logits

def main():
    if integrity():raise ValueError('frozen inputs changed')
    c=read(CONFIG);torch.set_num_threads(1)
    learners={(v,s):Learner.load(OUT/v/f'seed{s}'/f"checkpoint{c['episodes']}.pt")
              for v in c['variants'] for s in c['seeds']}
    traces={s['id']:s for s in read(TRACES)};rows=[];openloop=[];samples=[]
    calc=OptimizedJointOpportunity(MODEL)
    for sid in c['train']+c['validation']:
        sim,records,_=run(traces[sid],'B0');annotate(records,MODEL,'B0')
        active=[r for r in records if r['ctx'].candidates]
        indices=np.linspace(0,len(active)-1,c['timing_states_per_config'],dtype=int)
        selected=[active[int(i)] for i in indices];samples.extend(selected)
        tt=[];sts={(v,s):[] for v in ('B4','B5','B6') for s in c['seeds']}
        # Equal warm-up and same states; report observed public extraction cost.
        for r in selected:
            ob,ctx=r['obs'],r['ctx'];calc.calculate(ob,ctx)
            for key in sts:student_forward(learners[key].policy,MODEL,ob,ctx,key[0])
        for repeat in range(c['timing_repetitions']):
            for r in selected:
                ob,ctx=r['obs'],r['ctx'];begin=perf_counter_ns()
                O=calc.calculate(ob,ctx);rule_action('B4',ob,O,ctx)
                tt.append(perf_counter_ns()-begin+r['refresh_ns'])
                for key in sts:
                    begin=perf_counter_ns();student_forward(learners[key].policy,MODEL,ob,ctx,key[0])
                    sts[key].append(perf_counter_ns()-begin+r['refresh_ns'])
        stats=lambda x:dict(mean_ns=statistics.mean(x),p50_ns=float(np.percentile(x,50)),p95_ns=float(np.percentile(x,95)),n=len(x))
        for (v,seed),st in sts.items():
            rows.append(dict(config=sid,variant=v,seed=seed,teacher=stats(tt),student=stats(st),
                mean_speedup=statistics.mean(tt)/statistics.mean(st),p95_speedup=float(np.percentile(tt,95)/np.percentile(st,95))))
        for (v,seed),l in learners.items():
            tested=[];errors=higherr=highn=criticalerr=0
            for r in active:
                j,_=student_forward(l.policy,MODEL,r['obs'],r['ctx'],v)
                errors+=j!=r['target'];highn+=r['gap']>F(1,20)
                higherr+=j!=r['target'] and r['gap']>F(1,20)
                criticalerr+=r['view'].critical and not r['view'].mask[j]
            openloop.append(dict(config=sid,variant=v,seed=seed,states=len(active),
                teacher_distribution_disagreements=errors,high_confidence_states=highn,
                high_confidence_disagreements=higherr,critical_errors=criticalerr))
    memory=[]
    r=samples[0]
    for name in ('teacher','B4','B5'):
        if name=='teacher':fn=lambda:calc.calculate(r['obs'],r['ctx']);params=0;parambytes=0
        else:
            l=learners[name,c['seeds'][0]]
            fn=lambda:student_forward(l.policy,MODEL,r['obs'],r['ctx'],name)
            params=sum(p.numel() for p in l.policy.parameters());parambytes=sum(p.numel()*p.element_size() for p in l.policy.parameters())
        tracemalloc.start();fn();current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
        memory.append(dict(controller=name,parameters=params,parameter_bytes=parambytes,
                           Python_call_peak_bytes=peak,native_allocator_memory_measured=False))
    # Original C1 counterexample is a fixed diagnostic, never added to training.
    ob,ctx,_=fixture(deadlines=(61440,56400,56400),z=(F(11,5),2,2))
    view=safety(MODEL,ob,ctx);t,w,region,gap,O=teacher_label(MODEL,ob,ctx,view)
    core=[]
    for (v,seed),l in learners.items():
        j,_=student_forward(l.policy,MODEL,ob,ctx,v)
        core.append(dict(variant=v,seed=seed,action=view.actions[j],teacher=view.actions[t],
            teacher_disagreement=j!=t,strict_structured_regret=float(__import__(__package__+'.runtime',fromlist=['guidance']).guidance(ob,O)[t]-
                __import__(__package__+'.runtime',fromlist=['guidance']).guidance(ob,O)[j]),H_violation=not view.h_mask[j]))
    write('benchmark.json',dict(rows=rows,memory=memory,core_C1=core,openloop=openloop,
        scope='single CPU, matched immutable public states, measured common observer extraction added equally',
        student_includes='H, conservative dominance, features, tensor assembly, network, masked greedy selection',
        exact_O_online_student_calls=0,teacher_label_time_in_student_measurement=False,
        native_memory_limitation='Python peak and parameter bytes only; not total process/device peak',
        C1_scope='original finite diagnostic, outside V2 training/validation; teacher fixed H-EDF continuation, not DP oracle',
        deployment_guarantee=False))
    print('Matched timing, memory and distribution audit finished',flush=True)

from fractions import Fraction as F
if __name__=='__main__':main()
