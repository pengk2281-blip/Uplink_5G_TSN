"""Read-only attribution of all 18 sealed final points; never a solver/admission."""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
import gzip
import json
import math
import numpy as np
import torch
from .mainline_behavior_contract_review_20261008.common import load_metadata
from .mainline_signed_risk_trial_v1.common import ROOT, BASE, RUN, read, sha, verify

OUT = BASE/'artifacts/mainline_signed_action_diagnostic_v1'
SOURCE = Path(__file__)
PROTOCOL = BASE/'docs/MAINLINE_SIGNED_ACTION_DIAGNOSTIC_V1_PROTOCOL.md'

def write(name, value):
    with (OUT/name).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')

def guard(end):
    if monotonic() >= end: raise TimeoutError('fixed 300-second arithmetic phase budget')

def pick(z, m):
    legal = [j for j, ok in enumerate(m['mask']) if ok]
    top = max(float(z[j]) for j in legal)
    return min((j for j in legal if float(z[j]) == top),
               key=lambda j: (m['deadlines'].get(m['actions'][j], 10**30), m['actions'][j]))

def independent(z, weights, m):
    # Separate selection and exact weighted-reduction implementation.
    domain = tuple(j for j in range(len(m['mask'])) if m['mask'][j])
    selected = sorted(domain, key=lambda j: (-float(z[j]),
        m['deadlines'].get(m['actions'][j], 10**30), m['actions'][j]))[0]
    best = max(F(m['guidance'][j]) for j in domain)
    denominator = sum((F.from_float(float(weights[j])) for j in domain), F())
    expected = sum((F.from_float(float(weights[j]))*(best-F(m['guidance'][j]))
                    for j in domain), F())/denominator
    high = sum((F.from_float(float(weights[j])) for j in domain
                if best-F(m['guidance'][j]) > F(1,20)), F())/denominator
    return selected, best-F(m['guidance'][selected]), expected, high

def weighted(weights, r, legal):
    den=F(); e=F(); h=F()
    for j in legal:
        w=F(float(weights[j])); den+=w; e+=w*r[j]
        if r[j]>F(1,20): h+=w
    return e/den,h/den

def cell_arithmetic(cell, meta, end):
    bound = BASE/'artifacts/mainline_boundary_attribution_v1/bundles'/f'{cell}.npz'
    with np.load(bound, allow_pickle=False) as a:
        before=a['logits_before'].copy(); theta=a['theta_before'].copy(); delta=a['delta_predicted'].copy()
        features=a['dx'].copy()
    with np.load(RUN/'signed'/f'{cell}.npz',allow_pickle=False) as a:
        after=a['logits'].copy(); weights=a['weights'].copy(); signed=a['full_signed'].copy(); stored=a['stored_parameters'].copy()
    with np.load(RUN/'screen'/f'{cell}.npz',allow_pickle=False) as a:
        u=a['raw_final_x'].copy(); oldproxy=a['full_proxy'].copy()
    # Arithmetic only: baseline binary softmax, no policy/model loading or forward.
    bw=torch.tensor(before).softmax(-1).numpy()
    radius=float(torch.tensor(delta).norm())
    tn=(torch.tensor(theta)+radius*torch.tensor(u)).numpy()
    nn=theta+radius*u
    assert np.array_equal(tn,stored)
    actual=sum(((F(float(a))-F(float(b)))**2 for a,b in zip(stored,theta)),F())
    original=sum((F(float(x))**2 for x in delta),F())
    counts=Counter(); witness=[]; expected=[]; high=[]; rows=[]; groups={}
    risk_details=[]; wb=[]
    for i,m in enumerate(meta):
        if i%64==0: guard(end)
        legal=[j for j,v in enumerate(m['mask']) if v]
        top=max(F(m['guidance'][j]) for j in legal)
        r={j:top-F(m['guidance'][j]) for j in legal}
        a=pick(before[i],m); b=pick(after[i],m)
        eb,hb=weighted(bw[i],r,legal); ea,ha=weighted(weights[i],r,legal)
        flags=dict(action_changed=a!=b,corrected=r[a]>0 and r[b]==0,
            greedy_regression=r[b]>r[a],greedy_improvement=r[b]<r[a],
            mask_error=not m['mask'][b],H_error=not m['h_mask'][b],
            last_error=bool(m['last']) and not m['h_mask'][b],retry_error=bool(m['retry']) and not m['h_mask'][b],
            binary_expected_increase=bool(m['critical']) and ea>eb,
            binary_high_increase=bool(m['critical']) and ha>hb)
        safe=[j for j in legal if r[j]<=r[a]]; q=pick(before[i],{**m,'mask':[j in safe for j in range(len(m['mask']))]})
        if len(set(r.values()))>1:
            for j in legal:
                if j not in safe: witness.append((i,q,j))
            if m['critical']:
                expected.append(i)
                if len(set(int(r[j]>F(1,20)) for j in legal))>1: high.append(i)
        row=dict(global_index=i,config=m['config'],record_index=m['record_index'],input_hash=m['input_hash'],
            critical=m['critical'],before_action=a,after_action=b,before_regret=str(r[a]),after_regret=str(r[b]),
            binary_before=dict(expected=str(eb),high=str(hb)),binary_after=dict(expected=str(ea),high=str(ha)),flags=flags)
        rows.append(row);counts.update({k:int(v) for k,v in flags.items()})
        for key in ('all',m['config'],'critical:'+str(m['critical'])):
            g=groups.setdefault(key,dict(states=0,counts=Counter()));g['states']+=1;g['counts'].update({k:int(v) for k,v in flags.items()})
    setup=read(RUN/'setup'/f'{cell}.json')
    assert (len(witness),len(expected),len(high))==(setup['witness'],setup['expected'],setup['high'])
    at=0
    for i,q,j in witness:
        m=meta[i]; row=rows[i]; value=float(oldproxy[at]); deployed=float(after[i,q])-float(after[i,j])
        if value<0:
            detail=dict(row=at,global_index=i,witness=q,unsafe=j,old_proxy=value,full_deployment_margin=deployed,
                actual_greedy_regression=row['flags']['greedy_regression'],winner=row['after_action'])
            wb.append(detail); counts['negative_witness_rows']+=1
            counts['negative_witness_rows_with_greedy_regression']+=row['flags']['greedy_regression']
            counts['negative_witness_rows_without_greedy_regression']+=not row['flags']['greedy_regression']
            counts['negative_witness_active_full_disagreement']+=not (value<0 and deployed<0)
        at+=1
    for kind, states in (('expected',expected),('high',high)):
        for i in states:
            if signed[at]<0:
                m=meta[i]; legal=[j for j,v in enumerate(m['mask']) if v];base=legal[0]
                relative_changes=[(F(float(after[i,j]))-F(float(after[i,base]))) -
                    (F(float(before[i,j]))-F(float(before[i,base]))) for j in legal]
                feature_equal_pairs=sum(np.array_equal(features[i,a],features[i,b]) for n,a in enumerate(legal) for b in legal[n+1:])
                binary_increase=rows[i]['flags']['binary_'+kind+'_increase']
                d=dict(row=at,global_index=i,config=m['config'],record_index=m['record_index'],kind=kind,
                    signed_difference_lower=float(signed[at]),binary_increase=binary_increase,
                    maximum_relative_logit_change=str(max(map(abs,relative_changes))),
                    feature_equal_legal_pairs=feature_equal_pairs,actual_greedy_regression=rows[i]['flags']['greedy_regression'])
                risk_details.append(d);counts['signed_negative_'+kind]+=1
                counts['signed_negative_'+kind+'_binary_increase']+=binary_increase
            at+=1
    assert at+3==len(signed)==len(oldproxy)
    for g in groups.values():g['counts']=dict(g['counts'])
    return dict(cell=cell,counts=dict(counts),groups=groups,negative_witness_rows=wb,negative_risk_rows=risk_details,
        actual_stored_norm_safe=original/400<=actual<=original,
        NumPy_Torch_parameter_expression_equal=np.array_equal(nn,tn),
        stored_Torch_parameter_binding=True,old_proxy_loss_nonnegative=float(oldproxy[-3])>=0,
        actual_policy_and_value_objective_not_newly_certified=True,
        actual_greedy_safe=counts['greedy_regression']==0,
        binary_critical_risk_safe=counts['binary_expected_increase']==counts['binary_high_increase']==0,
        witness_rows=len(witness),critical_expected_rows=len(expected),critical_high_rows=len(high)), rows, before,after,bw,weights

def main():
    if OUT.exists():raise FileExistsError('no overwrite or resume')
    OUT.mkdir();start=monotonic();end=start+300
    parent=read(RUN/'delivery_manifest.json');verify(parent['bindings'],parent['external'])
    assert read(RUN/'signed_review.json')['passed'] and read(RUN/'review.json')['passed']
    scope=read(RUN/'execution.json')['completed'];assert len(scope)==18
    files=[SOURCE,PROTOCOL,RUN/'delivery_manifest.json',BASE/'artifacts/mainline_sorting_audit_v1_1/inputs.jsonl.gz',
        BASE/'artifacts/innovation_guard_feasibility/pairs.json']
    for cell in scope:
        files.extend([RUN/k/f'{cell}.npz' for k in ('signed','screen')])
        files.extend([RUN/'setup'/f'{cell}.json',BASE/'artifacts/mainline_boundary_attribution_v1/bundles'/f'{cell}.npz'])
    bindings={p.relative_to(ROOT).as_posix():sha(p) for p in files}
    write('entry.json',dict(stage='POSTREGISTERED_READ_ONLY_DIAGNOSTIC',cells=scope,phase_seconds=300,input_bindings=bindings,
        network_forwards=0,new_points=0,solver_calls=0,training_updates=0,retroactive_admission=False))
    meta,_=load_metadata();results=[];total=Counter()
    try:
        for cell in scope:
            result,rows,*unused=cell_arithmetic(cell,meta,end)
            with gzip.open(OUT/f'{cell}.jsonl.gz','xt',encoding='utf-8') as stream:
                for row in rows:stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            results.append(result);total.update(result['counts'])
            print(dict(cell=cell,counts=result['counts']),flush=True)
        write('execution.json',dict(complete=True,cells=results,totals=dict(total),seconds=monotonic()-start,
            baseline_softmax_arithmetic_batches=18,network_forwards=0,new_points=0,solver_calls=0,training_updates=0))
        # Independent scalar re-read of persisted output; no primary per-state selection/reduction reuse.
        review_start=monotonic();review_end=review_start+300;comparisons=0
        for cell in scope:
            with np.load(BASE/'artifacts/mainline_boundary_attribution_v1/bundles'/f'{cell}.npz',allow_pickle=False) as a:before=a['logits_before'].copy()
            with np.load(RUN/'signed'/f'{cell}.npz',allow_pickle=False) as a:after=a['logits'].copy();aw=a['weights'].copy()
            bw=torch.tensor(before).softmax(-1).numpy();flags=Counter()
            with gzip.open(OUT/f'{cell}.jsonl.gz','rt',encoding='utf-8') as stream:
                for i,line in enumerate(stream):
                    if i%64==0:guard(review_end)
                    row=json.loads(line);m=meta[i]
                    ob,rb,eb,hb=independent(before[i],bw[i],m);oa,ra,ea,ha=independent(after[i],aw[i],m)
                    assert (ob,oa,str(rb),str(ra))==(row['before_action'],row['after_action'],row['before_regret'],row['after_regret'])
                    assert dict(expected=str(eb),high=str(hb))==row['binary_before']
                    assert dict(expected=str(ea),high=str(ha))==row['binary_after']
                    flags['greedy_regression']+=ra>rb;flags['corrected']+=rb>0 and ra==0
                    flags['binary_expected_increase']+=bool(m['critical']) and ea>eb
                    flags['binary_high_increase']+=bool(m['critical']) and ha>hb
                    comparisons+=1
            primary=next(v for v in results if v['cell']==cell)
            assert all(flags[k]==primary['counts'][k] for k in flags)
        assert comparisons==18*7680
        for p,h in bindings.items():assert sha(ROOT/p)==h
        verify(parent['bindings'],parent['external'])
        write('review.json',dict(passed=True,states=comparisons,seconds=monotonic()-review_start,
            separate_scalar_selection_and_Fraction_reduction=True,shared_Torch_baseline_softmax_disclosed=True,
            new_full_ideal_intervals_not_recomputed=True,new_objective_and_value_certificate_not_claimed=True))
        lines=['# 已封存更新的动作与风险归因','',
            '**全18点只读分析与独立标量复核；不追认任何旧更新，也不运行新求解或训练。**','',
            f'累计状态比较{comparisons}；greedy退化{total["greedy_regression"]}，纠正旧错误{total["corrected"]}。关键二进制期望风险增加{total["binary_expected_increase"]}、高风险概率增加{total["binary_high_increase"]}。这些是相关固定状态比较，不能当作闭环SLA收益。','',
            f'负排序行{total["negative_witness_rows"]}，其中关联实际greedy退化{total["negative_witness_rows_with_greedy_regression"]}行，无greedy退化{total["negative_witness_rows_without_greedy_regression"]}行。这是充分排序条件与实际动作条件的差别，不是取消保护的理由。','',
            '|边界|greedy退化|纠错|二进制期望增加|二进制高风险增加|负排序行|负排序但动作不退化|','|---|---:|---:|---:|---:|---:|---:|']
        for r in results:
            c=r['counts'];lines.append('|'+r['cell']+'|'+'|'.join(str(c.get(k,0)) for k in ('greedy_regression','corrected','binary_expected_increase','binary_high_increase','negative_witness_rows','negative_witness_rows_without_greedy_regression'))+'|')
        lines+=['','实际stored位移范数、NumPy/Torch参数表达一致性单独核查；policy/value目标未在本诊断重新认证。原理想风险113行增加使用已独立复核的有符号结果，未重新扩展区间计算。新点、网络前向、求解、训练、保存扰动checkpoint均0；G8原口径及所有训练权限保持。','']
        with (OUT/'RESULTS.md').open('x',encoding='utf-8') as stream:stream.write('\n'.join(lines))
        write('delivery_manifest.json',dict(status='READ_ONLY_ACTION_DIAGNOSTIC_COMPLETE',input_bindings=bindings,
            output_bindings={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()},
            parent_manifest_hash=sha(RUN/'delivery_manifest.json')))
        print(dict(complete=True,review_states=comparisons,totals=dict(total)),flush=True)
    except BaseException as exc:
        write('failure.json',dict(error=repr(exc),seconds=monotonic()-start,completed=len(results),no_retry=True))
        raise

if __name__=='__main__':main()
