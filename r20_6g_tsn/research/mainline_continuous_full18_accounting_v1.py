"""Reconstruct archived positions and clarify inherited uninstrumented counters."""
from pathlib import Path
from time import monotonic
import json
import numpy as np,torch
from .mainline_continuous_full18_v1.common import ROOT,BASE,OUT,CONTROL,CELLS,read,sha,verify,write_at,seal
from .mainline_behavior_repair_trial_v1.transaction import digest
COST=BASE/'artifacts/mainline_continuous_full18_accounting_v1'

def arrays(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

def native_profile(cell,supervised):
    path=OUT/'telemetry'/f'{cell}.jsonl';opened={};finished=[];major={}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            a=json.loads(line)
            if a.get('stage')!='slsqp_backend':continue
            if a['kind']=='enter':
                opened[a['id']]=a
                d=a['details'];major[a['parent']]=max(major.get(a['parent'],0),d['major_iteration_before'])
            elif a['kind']=='exit':
                before=opened.pop(a['id']);d=before['details'];after=a['after']
                major[before['parent']]=max(major.get(before['parent'],0),after['major_iteration_after'])
                finished.append(dict(seconds=a['seconds'],phase=d['restoration_stage'],
                    major_before=d['major_iteration_before'],major_after=after['major_iteration_after'],
                    mode_before=d['mode_before'],mode_after=after['mode_after']))
    return dict(native_completed_calls=len(finished),native_completed_seconds=sum(a['seconds'] for a in finished),
        longest_completed_calls=sorted(finished,key=lambda a:a['seconds'],reverse=True)[:10],
        largest_logged_major_index_each_step=list(major.values()),
        unmatched_native_calls=[dict(phase=a['details']['restoration_stage'],since=a['since'],
            seconds_lower_bound=max(0.,supervised['stop_observed_at']-a['since'])) for a in opened.values()],
        wrapper_timing_does_not_identify_exact_internal_QP_routine=True)

def main():
    if COST.exists():raise FileExistsError('one read-only accounting addendum')
    begin=monotonic();torch.set_num_threads(1);manifest=OUT/'delivery_manifest.json';m=read(manifest)
    files=[manifest,Path(__file__),CONTROL/'launcher.json',CONTROL/'pipeline_complete.json',*sorted(CONTROL.glob('native_cpu*.json'))]
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        read_only=True,new_solver_calls=0,new_forwards=0,new_autograd_calls=0)
    verify(e['bindings'],e['external']);write_at(COST,'entry.json',e);rows=[]
    for cell in read(OUT/'execution.json')['attempted']:
        file=OUT/'cells'/f'{cell}.json';r=read(file) if file.exists() else None
        supervised=read(OUT/'supervision'/f'{cell}.json')
        journal=supervised.get('journal');counts=r['counts'] if r else journal['last_state']['counts'] if journal else None
        bootstrap=OUT/'bootstrap'/f'{cell}.npz';boot=arrays(bootstrap) if bootstrap.exists() else None
        seen={digest(boot['theta'])} if boot else set();evaluations=0;proposal_archives=0;certificates=0
        before=boot['theta'] if boot else None
        for leaf in sorted((OUT/'origins'/cell).glob('path*')):
            plan_file=leaf/'solver/plan.json'
            if not plan_file.exists():continue
            plan=read(plan_file);radius=plan['norm_reserve']['radius']
            assert before is not None and digest(before)==plan['norm_reserve']['theta_hash']
            points=sorted((leaf/'solver/diagnostic_arrays'/cell).glob('*.npz'));evaluations+=len(points)
            for file in points:
                a=arrays(file);theta=before+radius*a['u'];seen.add(digest(theta))
            if (leaf/'record.json').exists():certificates+=1
            prop_file=leaf/'proposals'/f'{cell}.npz'
            if prop_file.exists():
                prop=arrays(prop_file);proposal_archives+=1;seen.add(digest(prop['stored_parameters']))
                if (leaf/'adoption.json').exists() and read(leaf/'adoption.json')['adopted']:before=prop['stored_parameters']
        rows.append(dict(cell=cell,completed=r is not None,complete_candidate_certificates=certificates,
            actual_candidate_proposal_archives=proposal_archives,archived_evaluation_positions=evaluations,
            unique_absolute_policy_positions_observed=len(seen),
            position_scope='per boundary, archived native oracle calls plus root and certified candidates; not all-history novelty',
            scientific_parameter_evaluations=counts['parameter_evaluations'] if counts else None,
            scientific_counts=counts,counts_are_lower_bounds=journal['counts_are_lower_bounds'] if journal else True,
            inherited_uninstrumented_fields={k:counts[k] for k in ['diagnostic_policy_positions','final_parameter_proposals','candidate_vector_archives']} if counts else None,
            validation_counts=r['validation_counts'] if r else None,native_profile=native_profile(cell,supervised),
            stop_reason=supervised['stop_reason'],supervised_seconds=supervised['seconds']))
    checked=sum(r['complete_candidate_certificates'] for r in rows)
    write_at(COST,'accounting.json',dict(rows=rows,complete_candidate_certificates=checked,
        actual_candidate_proposal_archives=sum(r['actual_candidate_proposal_archives'] for r in rows),
        inherited_default_zero_does_not_mean_zero_proposals_or_positions=True,
        position_reconstruction_new_network_or_gradient_calls=0,
        independent_selection_autodiff_action_rows=read(OUT/'review.json')['selection_review']['autodiff_action_rows']))
    lines=['# 全18成本计量补充','',
        f"**现场完整候选证书{checked}份，真实候选参数归档{checked}份；旧默认0字段不代表没有候选或参数位置。** 公共接口更新本轮parameter_evaluations、jacobian_evaluations、current_origin_certificates和shadow_origin_advances等实际计数；旧接口的diagnostic_policy_positions、final_parameter_proposals、candidate_vector_archives未由公共接口更新。原记录不覆盖。",'',
        '本补充只读取已存u、当前theta和Adam_delta，以相同半径和存储运算恢复已观察绝对参数位置，逐边界去重；包含原始位置和认证候选。它不是跨全部历史的新位置计数，也不把每次重复评价称为新增物理位置。新增网络前向、求解及梯度均0。','',
        '被外部监督停止的边界仍计实际监督耗时，并保留日志中的评价次数下界、原生调用最大外层迭代索引及未返回调用的时间下界。continuous_iterations仅在完整步骤返回时累加，未返回步骤的默认值不能解释为零迭代。原生调用耗时不等于已定位其具体内部二次规划子程序。','',
        '政策/价值前向、完整约束J、原生调用、逐步认证、累计认证及独立复核分别保留。独立目标选择使用向量化自动微分，动作行数单列，不遗漏为零，也不与普通autograd.grad调用次数混为同一种计量。','']
    (COST/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    write_at(COST,'decision.json',dict(status='FULL18_ARCHIVED_COST_ACCOUNTING_CLOSED',coverage=len(rows),
        complete_candidate_certificates=checked,training_permission=False,new_solver_calls=0,new_forwards=0,new_autograd_calls=0,seconds=monotonic()-begin))
    verify(e['bindings'],e['external']);seal(COST,e);print(read(COST/'decision.json'),flush=True)

if __name__=='__main__':main()
