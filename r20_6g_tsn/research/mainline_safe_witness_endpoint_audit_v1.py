"""Audit existing endpoint arrays only; explicitly exclude unknown value storage."""
from pathlib import Path
from time import monotonic
from fractions import Fraction as F
from unittest.mock import patch
import numpy as np
import torch
from .mainline_safe_witness_trial_v1.common import ROOT,BASE,RUN,REPRESENTATIVES,read,sha,verify,write_at,seal,deadline
from .mainline_behavior_repair_trial_v1.common import BOUND
from .mainline_behavior_repair_trial_v1 import worker
from .mainline_behavior_contract_review_20261008.common import load_metadata
from .mainline_explicit_correction_target_audit_v1.spec import state,margins

OUT=BASE/'artifacts/mainline_safe_witness_endpoint_audit_v1'
REVIEW=BASE/'artifacts/mainline_safe_witness_review_repair_v1'
PROTO=BASE/'docs/MAINLINE_SAFE_WITNESS_ENDPOINT_AUDIT_V1_PROTOCOL.md'


def main():
    if OUT.exists():raise FileExistsError('one readonly endpoint registration')
    begin=monotonic();end=begin+300;m=read(REVIEW/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(REVIEW/'decision.json')['status']=='SAFE_WITNESS_REVIEW_REPAIR_CLOSED'
    assert len(read(RUN/'execution.json')['attempted'])==6
    files=[Path(__file__),PROTO,REVIEW/'delivery_manifest.json']
    entry=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        new_solver_calls=0,new_model_forward_calls=0,new_J_evaluations=0,value_storage_not_verified=True)
    write_at(OUT,'entry.json',entry);rows=[]
    try:
        meta,pairs=load_metadata();torch.set_num_threads(1)
        for cell in REPRESENTATIVES:
            deadline(end)
            if not (RUN/'cells'/f'{cell}.json').exists():
                rows.append(dict(cell=cell,endpoint_available=False));continue
            result=read(RUN/'cells'/f'{cell}.json');method=read(RUN/'restoration'/f'{cell}.json')
            plan=read(RUN/'representation'/f'{cell}.json');setup=result['setup']
            with np.load(RUN/'signed'/f'{cell}.npz',allow_pickle=False) as z:
                vector=z['full_signed'];theta=z['stored_parameters'];new=z['logits'];neww=z['weights']
            with np.load(BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as z:
                before=z['theta_before'];delta=z['delta_predicted'];old=z['logits_before']
            original2=sum((F(float(v))**2 for v in delta),F())
            actual2=sum(((F(float(a))-F(float(b)))**2 for a,b in zip(theta,before)),F())
            w=plan['joint_correction']['original_witness_count'];tw=setup['witness'];ex=setup['expected'];n=setup['constraints']
            spans=[('action',0,w),('target',w,tw),('expected',tw,tw+ex),('high',tw+ex,n-3),('loss',n-3,n-2),('norm',n-2,n)]
            groups={name:dict(rows=b-a,negative=int((vector[a:b]<0).sum()),minimum=float(vector[a:b].min()) if b>a else None) for name,a,b in spans}
            positions=sorted((RUN/'accepted_positions'/cell).glob('*.json'));last=read(positions[-1])
            with np.load(RUN/'accepted_arrays'/cell/f"position{last['index']:03d}.npz",allow_pickle=False) as z:guarded=z['represented']
            ids=np.array(plan['retained_row_ids'])
            guarded_groups={name:dict(negative=int((guarded[(ids>=a)&(ids<b)]<0).sum()),
                minimum=float(guarded[(ids>=a)&(ids<b)].min()) if ((ids>=a)&(ids<b)).any() else None) for name,a,b in spans}
            oldw=torch.tensor(old).softmax(-1).numpy();errors=[]
            for i,mm in enumerate(meta):
                if F(state(old[i],mm)['regret'])>0:errors.append(i)
            baseline=read(BOUND/'cells'/f'{cell}.json')['finite_objective_before']['total']
            with patch.object(worker,'OUT',OUT):
                finite=worker.certificate(cell,old,new,oldw,neww,meta,pairs,errors,before,theta,delta,baseline,
                    baseline-float(vector[n-3]),None,None,end)
            target=plan['joint_correction']['target'];i=target['global_index']
            target_proof=margins(new[i],target,plan['joint_correction']['positive_margin'])
            target_ok=F(state(new[i],meta[i])['regret'])==0 and target_proof['satisfied']
            independent=next(r for r in read(RUN/'signed_review.json')['cells'] if r['cell']==cell)
            rows.append(dict(cell=cell,endpoint_available=True,original_experiment_status=result['status'],
                iterations=method['total_iterations'],parameters=result['counts']['parameter_evaluations'],J=result['counts']['jacobian_evaluations'],
                stages=method['stages'],exact_stored_norm_safe=original2/400<=actual2<=original2,
                exact_squared_norm_ratio=str(actual2/original2),norm_ratio=float(actual2/original2),
                full_signed_groups=groups,guarded_groups=guarded_groups,independent_risk_directions=independent['signed_directions'],
                policy_scope_certificate=finite,original_target_pass=bool(target_ok),target_proof=target_proof,
                value_storage_verified=False,full_safe_correction_certified=False,new_solver_or_model_calls=0))
        write_at(OUT,'analysis.json',dict(cells=rows,new_solver_calls=0,new_model_forward_calls=0,new_J_evaluations=0,
            value_storage_not_verified=True,original_trial_not_reclassified=True))
        lines=['# 安全见证修复：六困难点末次缓存审查','',
            '**本报告只读审查政策侧实际条件；B4价值存储未在此重建，不能替代完整安全纠错认证。** 原实验不改判，不提交缓存点。','',
            '|边界|迭代|参数/J|政策侧审查|实际纠错|贪心退化|风险增加行|原目标|精确范数|','|---|---:|---:|---|---:|---:|---:|---|---|']
        for row in rows:
            if not row['endpoint_available']:lines.append(f"|{row['cell']}||||无末点|||||");continue
            f=row['policy_scope_certificate'];c=f['counts']
            lines.append(f"|{row['cell']}|{row['iterations']}|{row['parameters']}/{row['J']}|{f['status']}|{c['corrected']}|{c['greedy_regression']}|{c['expected_increase']+c['high_increase']}|{row['original_target_pass']}|{row['exact_stored_norm_safe']}|")
        lines+=['','辅助变量为正不单独证明原实际安全条件失败；同时也不证明全部实际条件通过。完整signed代理、二进制风险、固定目标、范数及价值目标须分别核对。数值局部停止不构成全局不可行性证明。','',
            '若政策侧通过而仅内部余量不通过，应修复内部阶段准入并保留最终证书；若实际风险或固定目标仍失败，应继续针对联合可行性分析，不能删除失败行或原样提高预算。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
        verify(entry['bindings'],entry['external']);deadline(end)
        write_at(OUT,'decision.json',dict(status='READ_ONLY_SAFE_WITNESS_ENDPOINT_AUDIT_CLOSED',cells=len(rows),
            policy_scope_pass=sum(r.get('policy_scope_certificate',{}).get('status')=='SAFE_CORRECTION' and r.get('original_target_pass',False) for r in rows),
            full_safe_correction_certified=0,value_storage_not_verified=True,new_solver_or_model_calls=0,seconds=monotonic()-begin))
    except BaseException as exc:
        write_at(OUT,'failure.json',dict(error=repr(exc),no_scientific_retry=True));raise
    finally:seal(OUT,entry)
    sealed=read(OUT/'delivery_manifest.json');verify(sealed['bindings'],sealed['external']);print(read(OUT/'decision.json'),flush=True)


if __name__=='__main__':main()
