"""Single old-position derivative scan and archive-only state conflict analysis."""
from collections import Counter,defaultdict
from fractions import Fraction as F
import hashlib
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from .mainline_behavior_repair_timed_trial_v1.common import ROOT,BASE,read,sha,verify,write_at,deadline
from .mainline_behavior_repair_trial_v1.common import BOUND
from .mainline_behavior_contract_review_20261008.common import load_metadata
from .mainline_behavior_repair_trial_v1.math_core import action_inputs,legal_action_jacobian
from .mainline_feasibility_restoration_trial_v1_1.oracle import joint_layout

PARENT=BASE/'artifacts/mainline_restoration_representative_interpretation_v1'
OLD=BASE/'artifacts/mainline_convergence_cost_trial_v1_1'
RESTORE=BASE/'artifacts/mainline_feasibility_restoration_trial_v1_1'
OUT=BASE/'artifacts/mainline_joint_conflict_diagnostic_v1'
PROTO=BASE/'docs/MAINLINE_JOINT_CONFLICT_DIAGNOSTIC_V1_PROTOCOL.md'
HARD=['B4_seed19_cp0','B5_seed19_cp0','B6_seed19_cp0','B4_seed7_cp3','B5_seed42_cp3','B5_seed7_cp3']


def pick(z,m,domain):
    return min(domain,key=lambda j:(-float(z[j]),m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))


def status(z,m):
    legal=[j for j,ok in enumerate(m['mask']) if ok];g=[F(v) for v in m['guidance']];top=max(g[j] for j in legal)
    a=pick(z,m,legal)
    return a,top-g[a],[j for j in legal if g[j]==top],[j for j in legal if g[j]<top]


def score(gap,dn,radius,margin):
    need=max(F(),F(float(margin))-F(gap))
    return 0. if not need else None if dn==0 else float(need)/(radius*dn)


def aliases(inputs,meta):
    groups=defaultdict(list);signatures=[];means=[]
    for i,m in enumerate(meta):
        legal=[j for j,ok in enumerate(m['mask']) if ok]
        sig=[hashlib.sha256(inputs[i,j].numpy().tobytes()).hexdigest() for j in legal]
        key=tuple(sorted(sig));groups[key].append(i);signatures.append(key)
        r=[F(v) for v in m['guidance']];top=max(r[j] for j in legal);cls=sorted(set(sig))
        coeff=[];high=[]
        for s in cls:
            js=[j for j,h in zip(legal,sig) if h==s]
            coeff.append(sum((top-r[j] for j in js),F())/len(js))
            high.append(F(sum(top-r[j]>F(1,20) for j in js),len(js)))
        means.append((coeff,high))
    findings=[]
    for key,indices in groups.items():
        for kind,k in [('expected',0),('high',1)]:
            seen={}
            for i in indices:
                if not meta[i]['critical']:continue
                vec=means[i][k];diff=tuple(v-vec[0] for v in vec)
                if not any(diff):
                    # Constants only matter if this kind has distinct per-action coefficients.
                    legal=[j for j,ok in enumerate(meta[i]['mask']) if ok];gg=[F(v) for v in meta[i]['guidance']];top=max(gg[j] for j in legal)
                    per=[top-gg[j] if kind=='expected' else F(top-gg[j]>F(1,20)) for j in legal]
                    if len(set(per))>1:findings.append(dict(kind=kind,states=[i],reason='constant class-average risk despite distinct action coefficients'))
                opposite=tuple(-v for v in diff)
                if any(diff) and opposite in seen:
                    j=seen[opposite];other=means[j][k]
                    sums=[a+b for a,b in zip(vec,other)];assert len(set(sums))==1
                    findings.append(dict(kind=kind,states=[j,i],reason='complementary risk coefficients in shared logit classes',constant_sum=str(sums[0])))
                seen.setdefault(diff,i)
    return groups,signatures,findings


def scan(cell,arrays,inputs,meta,plan,end):
    deadline(end);theta=torch.from_numpy(arrays['theta_before'].copy());radius=float(torch.from_numpy(arrays['delta_predicted'].copy()).norm())
    old=arrays['logits_before'];errors=[];eligible=[]
    for i,m in enumerate(meta):
        a,regret,good,bad=status(old[i],m)
        if regret:
            legal=[j for j,ok in enumerate(m['mask']) if ok]
            errors.append(dict(i=i,q=pick(old[i],m,good),good=good,bad=bad,legal=legal,regret=str(regret)))
            eligible.extend((i,j) for j in legal)
    assert len(eligible)<=10000
    derivatives={};local_end=min(end,monotonic()+120)
    # A single scan uses the same old-position analytic action derivatives as the sealed selector.
    for start in range(0,len(eligible),128):
        deadline(local_end);part=eligible[start:start+128];batch=torch.stack([inputs[i,j] for i,j in part])
        J=legal_action_jacobian(theta,batch).numpy()
        for (i,j),v in zip(part,J):derivatives[i,j]=v.copy()
    candidates=[];margin=plan['joint_correction']['positive_margin'];old_table=read(OLD/'selection'/f'{cell}.json')['table'];old_by={r['global_index']:r for r in old_table}
    assert len(errors)==len(old_table)
    for e in errors:
        i=e['i'];oldq=e['q'];oldr=old_by[i];assert oldq==oldr['q']
        for q in e['good']:
            pair=[]
            for j in e['bad']:
                gap=F(float(old[i,q]))-F(float(old[i,j]));dn=float(np.linalg.norm(derivatives[i,q]-derivatives[i,j]))
                effective=score(gap,dn,radius,2*margin);pair.append(dict(action=j,gap=str(gap),derivative_norm=dn,effective_rho=effective))
                if q==oldq:
                    previous=next(r for r in oldr['single_pair_bounds'] if r['action']==j)
                    assert np.isclose(dn,previous['derivative_norm'],rtol=1e-13,atol=2e-15)
                    rho=score(gap,dn,radius,margin)
                    assert (rho is None)==previous['infinite_linear_requirement']
                    if rho is not None:assert np.isclose(rho,previous['required_norm'],rtol=1e-13,atol=2e-15)
            worst=None if any(p['effective_rho'] is None for p in pair) else max(p['effective_rho'] for p in pair)
            candidates.append(dict(global_index=i,q=q,old_preferred_q=oldq,good=e['good'],bad=e['bad'],pair_bounds=pair,effective_rho=worst))
    finite=[r for r in candidates if r['effective_rho'] is not None]
    selected=min(finite,key=lambda r:(r['effective_rho'],r['global_index'],r['q'])) if finite else None
    old_target=plan['joint_correction']['target'];same=next(r for r in candidates if (r['global_index'],r['q'])==(old_target['global_index'],old_target['q']))
    return dict(cell=cell,old_target=old_target,new_all_optimal_choice=selected,old_target_effective_rho=same['effective_rho'],
        changed_choice=selected is not None and (selected['global_index'],selected['q'])!=(old_target['global_index'],old_target['q']),
        candidates_with_rho_below_one=sum(r['effective_rho']<=1 for r in finite),candidate_q_count=len(candidates),
        derivative_actions=len(eligible),parameter_positions=1,analytic_derivative_scans=1,full_constraint_J_evaluations=0,
        independent_old_score_crosscheck=True,nonlinear_feasibility='UNKNOWN'),candidates


def archived_failures(cell,arrays,meta,plan,signatures,groupmap):
    if not (RESTORE/'cells'/f'{cell}.json').exists():return dict(new_restoration_executed=False)
    with np.load(RESTORE/'signed'/f'{cell}.npz',allow_pickle=False) as z:v=z['full_signed'];after=z['logits']
    lay=joint_layout(cell,meta,arrays['logits_before'],plan);w=lay['witness'];rows=[]
    for row,(i,k,q,j) in enumerate(w):
        if v[row]<0:rows.append(dict(kind='action',row=row,state=i,q=q,j=j,minimum=float(v[row])))
    offset=len(w)
    for kind in ['expected','high']:
        for row,(i,k) in enumerate(lay[kind],offset):
            if v[row]<0:rows.append(dict(kind=kind,row=row,state=i,minimum=float(v[row])))
        offset+=len(lay[kind])
    counts=Counter();changed=[]
    for i,m in enumerate(meta):
        ab,rb,_,_=status(arrays['logits_before'][i],m);aa,ra,_,_=status(after[i],m)
        counts['corrected']+=bool(rb>0 and ra==0);counts['greedy_regression']+=bool(ra>rb)
        if ra>rb:changed.append(dict(state=i,before=ab,after=aa,before_regret=str(rb),after_regret=str(ra)))
    target=plan['joint_correction']['target']['global_index'];target_group=set(groupmap[signatures[target]])
    for r in rows:
        i=r['state'];m=meta[i]
        r.update(config=m['config'],record_index=m['record_index'],critical=m['critical'],guidance=m['guidance'],
            same_policy_observation_as_target=i in target_group)
    return dict(new_restoration_executed=True,existing_cached_endpoint_only=True,certificate_not_created=True,
        negative_rows=rows,counts=dict(counts),actual_greedy_regressions=changed,
        target_observation_equivalence_class=sorted(target_group),negative_rows_in_target_class=sum(r['same_policy_observation_as_target'] for r in rows))


def main():
    if OUT.exists():raise FileExistsError('one new diagnostic; no overwrite')
    begin=monotonic();end=begin+600;torch.set_num_threads(1)
    pm=PARENT/'delivery_manifest.json';m=read(pm);verify(m['bindings'],m['external']);deadline(end)
    files=[Path(__file__),PROTO,pm]
    entry=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        stage='OLD_POSITION_ALL_OPTIMAL_TARGET_DIAGNOSTIC',authorization='用户：继续分析修复六个困难点',
        old_position_derivative_scans_per_cell=1,new_candidate_solvers=0,training_permission=False)
    write_at(OUT,'entry.json',entry)
    try:
        # Counterexample: choosing highest old logit need not minimize required movement.
        assert score(F(-1,10),1.,1.,.01)>score(F(-1,5),10.,1.,.01)
        write_at(OUT,'controls.json',dict(passed=True,highest_logit_is_not_minimum_linear_requirement=True))
        meta,_=load_metadata();answers=[];all_candidates={};all_failures={};all_aliases={}
        for cell in HARD:
            deadline(end)
            with np.load(BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as z:
                arrays={k:z[k] for k in ['theta_before','delta_predicted','dx','dp','logits_before']}
            inputs=action_inputs(torch.from_numpy(arrays['dx']),torch.from_numpy(arrays['dp']))
            groupmap,signatures,findings=aliases(inputs,meta)
            plan=read(OLD/'representation'/f'{cell}.json')
            answer,candidates=scan(cell,arrays,inputs,meta,plan,end)
            answer.update(policy_observation_classes=len(groupmap),conditional_alias_conflicts=len(findings))
            failures=archived_failures(cell,arrays,meta,plan,signatures,groupmap)
            answers.append(answer);all_candidates[cell]=candidates;all_failures[cell]=failures;all_aliases[cell]=findings
            print(dict(cell=cell,old_rho=answer['old_target_effective_rho'],new_choice=answer['new_all_optimal_choice'],
                changed=answer['changed_choice'],alias_conflicts=len(findings),failure_counts=failures.get('counts')),flush=True)
        write_at(OUT,'analysis.json',dict(cells=answers,hard_cells=HARD,new_candidate_solvers=0,old_position_derivative_scans=6))
        write_at(OUT,'all_optimal_candidates.json',all_candidates);write_at(OUT,'state_failures.json',all_failures);write_at(OUT,'conditional_alias_conflicts.json',all_aliases)
        verify(entry['bindings'],entry['external']);deadline(end)
        write_at(OUT,'decision.json',dict(status='SIX_CELL_JOINT_CONFLICT_TARGET_DIAGNOSTIC_CLOSED',cells=6,
            changed_all_optimal_choices=sum(r['changed_choice'] for r in answers),new_candidate_solver_calls=0,
            derivative_scans=6,full_constraint_J_evaluations=0,nonlinear_feasibility='UNKNOWN'))
        lines=['# 六个困难点：状态冲突与全部最优动作见证诊断','',
            '**六点更新前各一次解析动作导数扫描完成；未执行候选求解。** 旧选择分数均交叉核对；新分数包含原显式纠错与内缩两个余量，不改变任何原安全条件。','',
            '|边界|旧目标含完整余量的线性需求|全部最优动作的最小需求|目标是否变化|需求≤1的候选数|',
            '|---|---:|---:|---|---:|']
        for r in answers:
            best=r['new_all_optimal_choice'];lines.append(f"|{r['cell']}|{r['old_target_effective_rho']:.9g}|{best['effective_rho']:.9g}|{r['changed_choice']}|{r['candidates_with_rho_below_one']}|")
        lines+=['','分数只描述单对约束的局部线性需求，不证明联合非线性可行性。状态负行与实际贪心遗憾变化分别记录，固定见证失败不等于实际动作退化；风险原门槛保持。','',
            'policy输入byte等价类的互补/常数风险关系是关于共享logit模型的条件诊断，不能未经binary64核对升级为全局实际不可行证明。若未发现关系，不等于没有其他冲突。','',
            f'一次诊断总耗时{monotonic()-begin:.3f}秒。原两个恢复点0/2及旧12/18证据保持；其余四点没有重跑恢复。训练、实际提交、模型保存、环境、新O及heldout开发均0。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    except BaseException as exc:
        write_at(OUT,'failure.json',dict(error=repr(exc),new_candidate_solver_calls=0));raise
    finally:
        seal(OUT,entry)
    sealed=read(OUT/'delivery_manifest.json');verify(sealed['bindings'],sealed['external']);print(read(OUT/'decision.json'),flush=True)


if __name__=='__main__':main()
