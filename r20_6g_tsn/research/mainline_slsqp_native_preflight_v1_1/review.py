"""Independent analytic output and complete telemetry review; no solver calls."""
from fractions import Fraction as F
import json
from time import monotonic
import numpy as np
from .common import *


def truth(name):
    if name=='unconstrained':return [F(1),F(-2)],[F(1),F(-2)]
    if name=='bounds':return [F(1),F(-1)],[F(2),F(-2)]
    if name=='equality':
        goal=[F(2),F(0)];lam=(sum(goal)-1)/2;return [q-lam for q in goal],goal
    if name in ('inequality','redundant'):return [F(1,2),F(1,2)],[F(0),F(0)]
    if name=='mixed':
        goal=[F(1),F(2),F(-1)];eq=(sum(goal)-1)/3;active=(goal[0]-goal[1])/2
        return [goal[0]-eq-active,goal[1]-eq+active,goal[2]-eq],goal
    if name=='disk':return [F(1),F(0)],[F(2),F(0)]
    if name=='large':return None,None
    return None,[F(0)]


def feasible(name,x):
    if name=='bounds':return min(x[0],1-x[0],x[1]+1,2-x[1])>=-1e-8
    if name in ('equality','mixed'):
        return abs(sum(x)-1)<=1e-8 and (name!='mixed' or x[0]-x[1]>=-1e-8)
    if name in ('inequality','redundant'):return min(sum(x)-1,x[0],x[1])>=-1e-8
    if name=='disk':return 1-sum(float(q)**2 for q in x)>=-1e-8
    return True


def review_log(tag,result):
    rows=[json.loads(s) for s in (OUT/(tag+'.jsonl')).read_text().splitlines()]
    assert len(rows)==2*result['native_calls'];times=[];modes=[]
    for i in range(result['native_calls']):
        a,b=rows[2*i:2*i+2]
        assert a['event']=='enter' and b['event']=='return' and a['call']==b['call']==i+1
        assert b['time']>=a['time'] and abs((b['time']-a['time'])-b['seconds'])<=1e-9
        assert b['immutable_inputs_and_types_preserved'] and b['int64_states_after'][0]==b['major']
        assert b['int64_states_after'][1]==b['mode']
        if i:assert a['mode']==rows[2*i-1]['mode'] and a['major']==rows[2*i-1]['major']
        times.append(b['seconds']);modes.append(b['mode'])
    assert modes[-1]==result['status'] and abs(sum(times)-result['native_seconds'])<1e-9
    assert result['native_seconds']<=result['minimize_seconds'] and result['context_restored']
    return dict(returned_calls=len(times),modes=modes,native_seconds=sum(times))


def main():
    start=monotonic();cfg=read(PLAN);end=start+cfg['review_seconds'];entry=read(OUT/'entry.json')
    verify_until(entry,end);execution=read(OUT/'execution.json');assert read(OUT/'signature_checks.json')['passed'];checks=1;solves=[];primitive=[];apis=[];failure=None
    try:
        for task in ['small_installed',*cfg['order']]:
            if not (OUT/(task+'.json')).exists():continue
            result=read(OUT/(task+'.json'));assert result['passed'];checks+=1
            superv=read(OUT/('supervision_'+task+'.json'))
            assert superv['attempt']==1 and superv['retries']==0 and superv['exit_code']==0 and not superv['stop_reason'];checks+=1
            assert superv['sampled_peak_working_set_bytes']<=cfg['worker_memory_bytes'];checks+=1
            for s in result['solves']:
                tag=s['variant']+'_'+s['case'];v=read(OUT/(tag+'.json'));assert v==s;checks+=1
                with np.load(OUT/(tag+'.npz'),allow_pickle=False) as a:x=a['x'].copy()
                assert np.isfinite(x).all() and digest_array(x)==s['x_hash'];checks+=1
                expected,goal=truth(s['case'])
                if s['case']=='infeasible':
                    assert not s['success'] and s['status'] in cfg['failed_statuses'];checks+=1
                    # x>=1 and x<=0 is analytically infeasible, independent of output.
                elif s['case']=='large':
                    assert s['success'] and s['status']==0 and s['fun']==0 and np.array_equal(x,np.zeros(cfg['large_shape'][1]));checks+=1
                else:
                    assert s['success'] and s['status']==0 and max(abs(float(q)-r) for q,r in zip(expected,x))<=cfg['solution_absolute_tolerance'];checks+=1
                    assert feasible(s['case'],x);checks+=1
                    independent_fun=.5*sum((float(q)-float(g))**2 for q,g in zip(x,goal))
                    assert abs(independent_fun-s['fun'])<=1e-8;checks+=1
                telemetry=review_log(tag,s);checks+=1
                solves.append(dict(**s,telemetry=telemetry))
            if result['api']:
                a=result['api'];assert len(a['rejections'])==9 and all(r['rejected_before_native'] for r in a['rejections']);checks+=1
                n1=3;m=0;meq=0;mineq=m-meq+2*n1
                length=(3*n1+m)*(n1+1)+(n1-meq+1)*(mineq+2)+2*mineq+(n1+mineq)*(n1-meq)+2*meq+n1+(n1*2)//2+2*m+6+3*n1+1
                expected_code=1000*max(10,length)+max(10,mineq)
                assert a['short_workspace_mode']==expected_code and a['n1_after']==n1 and a['short_workspace_native_calls']==1;checks+=1
                apis.append(dict(variant=task.split('_')[1],**a))
            for p in result['primitive']:
                variant=task.split('_')[1];name=p['id']
                with np.load(OUT/f'primitive_{variant}_{name}.npz',allow_pickle=False) as a:d={k:a[k].copy() for k in a.files}
                mg=0 if name=='zero_rows' else 3
                assert np.array_equal(d['G'][mg:],d['G0'][mg:]) and np.array_equal(d['h'][mg:],d['h0'][mg:]);checks+=1
                fail=name in ('singular','tiny_pivot','nan_pivot');assert p['mode']==(5 if fail else 1);checks+=1
                if not fail:
                    expected=[2.,2.] if name=='zero_rows' else [0.,0.] if name=='exact_threshold' else [.5,.5]
                    assert np.max(np.abs(d['x']-expected))<=1e-8;checks+=1
                primitive.append(dict(variant=variant,**p))
        # Record actual failed-buffer differences rather than require a false bitwise claim.
        differences=[]
        for name in cfg['primitive_cases']:
            a=OUT/f'primitive_original_{name}.npz';b=OUT/f'primitive_batched_{name}.npz'
            if not a.exists() or not b.exists():continue
            with np.load(a,allow_pickle=False) as aa,np.load(b,allow_pickle=False) as bb:
                differences.append(dict(id=name,G_same=bool(np.array_equal(aa['G'],bb['G'],equal_nan=True)),
                                         x_same=bool(np.array_equal(aa['x'],bb['x'],equal_nan=True))))
        verify_until(entry,end)
    except Exception as e:failure=type(e).__name__+': '+str(e);differences=[]
    full=execution['status']=='COMPLETED' and failure is None and len(solves)==26 and len(primitive)==12 and len(apis)==2
    write_at(OUT,'review.json',dict(passed=full,failure=failure,checks=checks,solves=solves,primitive=primitive,api=apis,
        actual_primitive_buffer_comparison=differences,seconds=monotonic()-start,budget_seconds=cfg['review_seconds'],
        new_numeric_solver_calls=0,research_solver_calls=0,training_updates=0,full_research_certificate_cells=0,
        partial_or_unexecuted_tasks=execution['unexecuted']))
    print(dict(passed=full,failure=failure,checks=checks,solves=len(solves)))


if __name__=='__main__':main()
