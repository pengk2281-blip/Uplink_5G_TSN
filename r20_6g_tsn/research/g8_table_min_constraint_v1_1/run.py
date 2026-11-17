from fractions import Fraction as F
from decimal import Context,Decimal
from pathlib import Path
from time import monotonic
from collections import Counter,defaultdict
from itertools import product
import math,hashlib,subprocess,sys
import numpy as np
import torch
from ..g8_table_min_constraint_v1.core import layout,compress,validate_groups
from ..g8_table_min_constraint_v1.data import pool,positions
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,seal
from ..g8_relation_table_v1_1.model import Policy,Value,COUNTS
from ..g8_table_derivative_v1.math_core import named,jacobian
from ..g8_table_derivative_v1.run import flatten
from ..mainline_signed_risk_difference_v1.core import difference
from ..mainline_signed_risk_adapter_v1.constructor import coefficients
from ..mainline_interior_guard_v1.constructor import allowance,inward
from ..mainline_behavior_repair_trial_v1.constructor import workspace_bytes

OUT=BASE/'artifacts/g8_table_min_constraint_v1_1'
PARENT=BASE/'artifacts/g8_table_min_constraint_v1'
PROTO=BASE/'docs/G8_TABLE_MIN_CONSTRAINT_V1_1_PROTOCOL.md'

def values(rows,meta,old,new,guard):
    result=[];cache={}
    for kind,i,q,j in rows:
        if kind=='gap':result.append(float(new[i,q]-new[i,j]));continue
        m=meta[i];n=len(m['mask']);key=(old[i,:n].tobytes(),new[i,:n].tobytes(),tuple(m['guidance']),tuple(m['mask']))
        if key not in cache:cache[key]=difference(old[i,:n].tolist(),new[i,:n].tolist(),m['guidance'],m['mask'])
        result.append(cache[key][kind]['value'])
    a=np.array(result,dtype=np.float64);return a,inward(a,np.arange(len(a),dtype=np.int64),guard)

def numeric_derivative(row,meta,new,J):
    kind,i,q,j=row
    if kind=='gap':return J[q]-J[j]
    c=coefficients(new,meta)[0 if kind=='expected' else 1]
    result=-np.sum(c[:,None]*J,axis=0);result[-1]=0.;return result

def boundary_controls(guard):
    count=0;ties=0;selection=Counter();max_error=0.;ctx=Context(prec=70)
    for gap,m0,change in product(('0.01','0.05','0.050000001','0.5','1','2','100','1000000'),(-100.,-1.,0.,1.,100.),(0.,1e-12,-1e-12,1e-7,-1e-7,1.,-1.,100.,-100.)):
        m1=m0+change;meta=[dict(mask=[True,True],guidance=[gap,'0'],actions=['good','bad'],deadlines={},critical=True)]
        old=np.array([[m0,0.]]);new=np.array([[m1,0.]]);rows,groups=layout(meta,old);raw,full=values(rows,meta,old,new,guard);compact,ids=compress(full,groups)
        assert bool((compact>=0).all())==all(float(v)>=0 for v in full)
        assert len(groups)==1
        expected=[F(gap)*(F(1)/(1+F(str(ctx.exp(Decimal(str(m0))))))-F(1)/(1+F(str(ctx.exp(Decimal(str(m1))))))),F(1)/(1+F(str(ctx.exp(Decimal(str(m0))))))-F(1)/(1+F(str(ctx.exp(Decimal(str(m1))))))]
        for at,(kind,_,_,_) in enumerate(rows):
            if kind!='gap':
                err=abs(float(expected[0 if kind=='expected' else 1])-raw[at]);max_error=max(max_error,err)
                assert err<=2e-10*max(1.,float(gap))
        selected=rows[int(ids[0])][0];selection[selected]+=1;ties+=int(sum(full==compact[0])>1)
        # All underlying two-action protected gradients point along increasing good/bad margin.
        for row in rows:
            if row[0]=='gap':assert row[2:]==(0,1)
            else:
                c=coefficients(np.r_[new[0],np.full(7,-np.inf)],meta[0])[0 if row[0]=='expected' else 1]
                assert c[0]<=0 and c[1]>=0
        count+=1
    failures=[]
    for label,bad in [('empty',[[]]),('missing',[[0]]),('duplicate',[[0,1],[1]]),('out_of_range',[[0,2]])]:
        try:validate_groups(bad,2)
        except ValueError:failures.append(label)
        else:raise AssertionError('invalid group accepted')
    for label,x in [('NaN',np.nan),('positive_inf',np.inf),('negative_inf',-np.inf)]:
        try:compress(np.array([0.,x]),((0,1),))
        except ValueError:failures.append(label)
        else:raise AssertionError('nonfinite accepted')
    for row in ([0.,-1.],[-1.,0.],[0.,0.],[-0.,0.]):
        v=np.array(row,dtype=np.float64);out,_=compress(v,((0,1),));assert bool((out>=0).all())==all(v>=0)
    return dict(cases=count,ties=ties,selected_branches=dict(selection),independent_decimal_max_error=max_error,rejections=failures)

def main():
    if OUT.exists():raise FileExistsError('one registered min-constraint admission')
    parent=read(PARENT/'delivery_manifest.json');verify(parent['bindings'],parent['external']);assert 'FileNotFoundError' in read(PARENT/'failure.json')['error'] and 'ModuleNotFoundError' in (PARENT/'resource_worker.err').read_text(encoding='utf-8')
    entry=dict(bindings=dict(parent['bindings']),external=parent['external'],states=7021,inherited_policy_positions=3,new_network_positions=0,new_solver_calls=0,new_training=False,automatic_retries=0)
    for p in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);start=monotonic();torch.set_num_threads(1);ordinary=0;reviewed=0
    try:
        data,meta=pool();policy=Policy();value=Value();params=positions(policy,value);old=np.full((7021,9),-np.inf)
        old[data['mask'].numpy()]=0.;rows,groups=layout(meta,old);guard=allowance(1e-9)
        original_by_state=defaultdict(list)
        for at,row in enumerate(rows):original_by_state[row[1]].append(at)
        by_state=defaultdict(list)
        for group_index,group in enumerate(groups):
            i=rows[group[0]][1];assert all(rows[at][1]==i for at in group);by_state[i].append(group_index)
        write_at(OUT,'layout.json',dict(rows=rows,groups=groups,original_rows=len(rows),represented_rows=len(groups),all_original_rows_once=True,guard=guard))
        answers=[]
        for position,p in params.items():
            policy.load_state_dict(p);theta=flatten(policy,{k:v.numpy() for k,v in p.items()});new=[]
            for first in range(0,7021,64):
                with torch.no_grad():new.append(policy({k:v[first:first+64] for k,v in data.items()}).numpy())
            new=np.concatenate(new);raw,full=values(rows,meta,old,new,guard);compact,selected=compress(full,groups)
            assert bool((compact>=0).all())==all(float(x)>=0 for x in full)
            # Independent conjunction checks each group against every original row.
            assert all(bool(compact[k]>=0)==all(float(full[j])>=0 for j in g) for k,g in enumerate(groups))
            digest=hashlib.sha256();selections=Counter(rows[int(at)][0] for at in selected);ties=sum(sum(full[j]==compact[k] for j in g)>1 for k,g in enumerate(groups))
            for first in range(0,7021,16):
                if monotonic()-start>1200:raise TimeoutError('registered full min-constraint clock')
                block={k:v[first:first+16] for k,v in data.items()}
                with torch.no_grad():J=jacobian(policy,theta,block).numpy()
                for local,i in enumerate(range(first,min(first+16,7021))):
                    for k in by_state[i]:
                        row=rows[int(selected[k])];d=numeric_derivative(row,meta[i],new[i],J[local]);assert np.isfinite(d).all();digest.update(d.tobytes());reviewed+=1
            checks=[];selection=[]
            for family in ('v3','online','triple','primary'):
                candidates=[i for i,m in enumerate(meta) if m['family']==family and i in by_state]
                assert candidates;selection.append(candidates[0])
            sd={k:v[selection] for k,v in data.items()};t=theta.clone().requires_grad_(True);z=torch.func.functional_call(policy,named(policy,t),(sd,));prob=z.softmax(-1)
            with torch.no_grad():sj=jacobian(policy,theta,sd).numpy()
            for local,i in enumerate(selection):
                legal=[j for j,ok in enumerate(meta[i]['mask']) if ok];g=list(map(F,meta[i]['guidance']));best=max(g[j] for j in legal);regret=np.zeros(9);high=np.zeros(9)
                for j in legal:regret[j]=float(best-g[j]);high[j]=int(best-g[j]>F(1,20))
                for k in by_state[i]:
                    row=rows[int(selected[k])];kind,_,q,j=row
                    target=z[local,q]-z[local,j] if kind=='gap' else -(prob[local]*torch.tensor(regret if kind=='expected' else high)).sum()
                    actual=torch.autograd.grad(target,t,retain_graph=True)[0].detach().numpy();ordinary+=1
                    predicted=numeric_derivative(row,meta[i],new[i],sj[local]);err=float(np.max(np.abs(actual-predicted)));assert err<=2e-11
                    checks.append(dict(state=i,represented_row=k,kind=kind,error=err,columns=4529))
            answers.append(dict(position=position,original_rows=len(rows),represented_rows=len(groups),negative_original=int((full<0).sum()),negative_represented=int((compact<0).sum()),ties=ties,selected_branches=dict(selections),full_activity_gradient_sha256=digest.hexdigest(),ordinary_checks=checks))
            write_at(OUT,'position_'+position+'.json',answers[-1])
            print(dict(position=position,rows=len(groups),original_rows=len(rows),negative_original=int((full<0).sum()),ordinary_calls=ordinary),flush=True)
        boundary=boundary_controls(guard);write_at(OUT,'boundary_controls.json',boundary)
        maximum=len(groups)+3+16*8+64*10+4;bytes_=workspace_bytes(4530,maximum)
        write_at(OUT,'resource_plan.json',dict(initial_structural_rows=len(groups),maximum_represented_rows=maximum,bytes=bytes_,limit=3221225472,
            target_reserve=128,future_two_batch_max64_state_reserve=640,loss_norm_rows=3,auxiliary_reserve=4,scope_excess_reject_without_truncation=True))
        with (OUT/'resource_worker.out').open('w',encoding='utf-8') as stdout,(OUT/'resource_worker.err').open('w',encoding='utf-8') as stderr:
            completed=subprocess.run([sys.executable,'-u','-m','r20_6g_tsn.research.g8_table_min_constraint_v1_1.resource_worker',str(OUT)],stdout=stdout,stderr=stderr,cwd=ROOT,timeout=180)
        write_at(OUT,'resource_exit.json',dict(exit_code=completed.returncode,stderr=(OUT/'resource_worker.err').read_text(encoding='utf-8')))
        if not (OUT/'resource_result.json').exists():raise RuntimeError('resource worker exited without result: '+str(completed.returncode))
        resource=read(OUT/'resource_result.json');assert completed.returncode==0 and resource['passed'],(completed.returncode,resource)
        analysis=dict(states=7021,positions=3,original_structural_rows=len(rows),represented_structural_rows=len(groups),results=answers,boundary_controls=boundary,ordinary_autograd_calls=ordinary,all_column_selected_gradient_rows=reviewed,
            exact_finite_full_and_min_feasibility_verified=True,min_ties_nonsmooth=True,solver_convergence_verified=False,resource=resource,forward_counters=COUNTS,
            new_network_positions=0,new_O_queries=0,new_environment_rollouts=0,new_solver_calls=0,new_optimizer_steps=0,new_adoptions=0,full_safe_constructor_integrated=False,G8_original=False,execution_seconds=monotonic()-start)
        write_at(OUT,'analysis.json',analysis);write_at(OUT,'decision.json',dict(passed=True,status='FINITE_MIN_PROTECTION_AND_RESERVED_WORKSPACE_ADMISSION_PASSED',G8_original=False,complete_source_constructor_admission_required=True))
        assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<128*1024**2
        verify(entry['bindings'],entry['external'])
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc),ordinary_autograd_calls=ordinary,reviewed_gradient_rows=reviewed,seconds=monotonic()-start));raise
    finally:seal(OUT,entry)

if __name__=='__main__':main()
