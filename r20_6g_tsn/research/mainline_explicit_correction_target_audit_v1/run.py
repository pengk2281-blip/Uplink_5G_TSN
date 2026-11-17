"""One registered target/radius diagnostic across all original boundaries."""
import os
import json
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from rl_training.stage8c4n_learning import Learner
from ..mainline_behavior_contract_review_20261008.common import load_metadata
from ..mainline_behavior_repair_trial_v1.common import BOUND, OLD
from ..mainline_behavior_repair_trial_v1.math_core import flat, forward, policy_loss, action_inputs, legal_action_jacobian
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from ..mainline_behavior_repair_trial_v1.resource_guard import working_set
from ..mainline_behavior_repair_design_v1.gate_spec import displacement_safe
from ..mainline_full_coverage_trial_v1.common import ROOT, BASE, RUN, read, sha, verify, write_at, save_at, seal, deadline, settings
from .spec import state, select, margins, rows, jacobian

OUT = BASE/'artifacts/mainline_explicit_correction_target_audit_v1'
CONFIG = BASE/'configs/mainline_explicit_correction_target_audit_v1.json'
PROTO = BASE/'docs/MAINLINE_EXPLICIT_CORRECTION_TARGET_AUDIT_V1_PROTOCOL.md'


def limit(cfg, end):
    deadline(end)
    if working_set(os.getpid()) > cfg['worker_memory_bytes']:
        raise MemoryError('target diagnostic memory cap')
    if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) > cfg['output_bytes']:
        raise MemoryError('target diagnostic output cap')


def changes(old, new, meta):
    counts = dict(entry_errors=0, corrected=0, regression=0, remaining_errors=0,
                  entry_gap_improved=0, entry_gap_unchanged=0, entry_gap_worsened=0)
    before_gaps = []; after_gaps = []
    nearest = None
    for i, m in enumerate(meta):
        a, b = state(old[i], m), state(new[i], m)
        rb, ra = F(a['regret']), F(b['regret'])
        counts['regression'] += ra > rb
        counts['remaining_errors'] += ra > 0
        if rb > 0:
            counts['entry_errors'] += 1
            counts['corrected'] += ra == 0
            ga, gb = F(a['gap']), F(b['gap'])
            counts['entry_gap_improved'] += gb > ga
            counts['entry_gap_unchanged'] += gb == ga
            counts['entry_gap_worsened'] += gb < ga
            before_gaps.append(float(ga)); after_gaps.append(float(gb))
            if ra > 0 and (nearest is None or gb > F(nearest['gap'])):
                nearest = dict(global_index=i, gap=str(gb))
    stats = lambda a: dict(minimum=min(a), median=float(np.median(a)), maximum=max(a)) if a else None
    return dict(counts=counts, entry_gap_before=stats(before_gaps), entry_gap_after=stats(after_gaps),
                nearest_remaining_error=nearest)


def controls(margin):
    def m(g, mask=None):
        n=len(g)
        return dict(mask=mask or [True]*n, guidance=list(map(str,g)), actions=list(range(n)), deadlines={})
    checks=[]
    def check(name, value):
        assert value, name
        checks.append(name)
    mm=m([0,1,1]); z=np.array([1.,0.,0.])
    t=select(z[None,:],[mm]); check('multiple optimal retained',t['good']==[1,2] and t['q']==1)
    check('negative margin rejected',not margins(z,t,margin)['satisfied'])
    check('exact tie insufficient',not margins(np.zeros(3),t,margin)['satisfied'])
    corrected=np.array([0.,4*margin,0.])
    check('positive margin implies exact zero regret',margins(corrected,t,margin)['satisfied'] and F(state(corrected,mm)['regret'])==0)
    check('fixed witness conservatism exposed',not margins(np.array([1.,0.,2.]),t,margin)['satisfied'] and F(state(np.array([1.,0.,2.]),mm)['regret'])==0)
    check('masked high teacher score excluded',select(np.array([[1.,0.,100.]]),[m([0,1,100],[True,True,False])])['good']==[1])
    check('all G tied has no target',select(np.array([[1.,0.]]),[m([1,1])]) is None)
    check('already correct has no target',select(np.array([[0.,1.]]),[m([0,1])]) is None)
    check('deadline tie respected',state(np.zeros(2),m([0,1]))['action']==0)
    tt=select(np.array([[2.,0.],[1.,0.]]),[m([0,1]),m([0,1])])
    check('closest old error selected',tt['global_index']==1)
    check('deterministic state tie',select(np.array([[1.,0.],[1.,0.]]),[m([0,1]),m([0,1])])['global_index']==0)
    exact=F(float(corrected[1]))-F(float(corrected[0]))-F(float(margin))
    check('directed target row lower bound',F(float(rows(corrected,t,margin)[0]))<=exact)
    jj=np.arange(3*2305,dtype=float).reshape(3,2305)
    check('all parameter columns preserved',np.array_equal(jacobian(jj,t,.5),.5*(jj[1]-jj[0])[None,:]))
    # Independent autograd on nonzero deterministic synthetic parameters.
    theta=torch.linspace(-.035,.04,2305,dtype=torch.float64,requires_grad=True)
    inp=torch.cos(torch.arange(3*54,dtype=torch.float64).reshape(3,54)/11)
    def manual(v):
        h1=torch.tanh(inp@v[:1728].reshape(32,54).T+v[1728:1760])
        h2=torch.tanh(h1@v[1760:2272].reshape(16,32).T+v[2272:2288])
        return h2@v[2288:2304]+v[2304]
    grad=torch.autograd.grad(manual(theta)[1]-manual(theta)[0],theta)[0].detach().numpy()
    analytic=legal_action_jacobian(theta.detach(),inp).numpy()
    err=float(np.max(np.abs(grad-(analytic[1]-analytic[0]))))
    check('synthetic all2305 autograd columns',err<=2e-13)
    check('common output bias cancels',grad[-1]==0 and analytic[1,-1]-analytic[0,-1]==0)
    return dict(passed=True,count=len(checks),checks=checks,maximum_derivative_error=err)


def main():
    if OUT.exists():
        raise FileExistsError('one target diagnostic; no overwrite or retry')
    begin=monotonic();cfg=read(CONFIG);end=begin+cfg['execute_seconds']
    torch.set_num_threads(cfg['torch_threads'])
    parent=BASE/cfg['parent'].split('r20_6g_tsn/')[1]/'delivery_manifest.json'
    pm=read(parent);verify(pm['bindings'],pm['external'])
    assert read(parent.parent/'decision.json')['status']=='READ_ONLY_FULL_COVERAGE_INTERPRETATION_PASSED'
    files=[CONFIG,PROTO,parent,*sorted(Path(__file__).parent.glob('*.py'))]
    entry=dict(bindings={**pm['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=pm['external'],
               stage='EXPLICIT_TARGET_RADIUS_DIAGNOSTIC',authorization=cfg['authorization'],training_permission=False)
    write_at(OUT,'entry.json',entry)
    margin=float(np.nextafter(20*settings()['ftol'],np.inf))
    write_at(OUT,'controls.json',controls(margin))
    meta,_=load_metadata();assert len(meta)==cfg['states']
    execution=read(RUN/'execution.json');allcells=execution['attempted'];assert len(allcells)==18
    counts=dict(policy_forward_batches=0,policy_forward_states=0,value_forward_batches=0,value_forward_states=0,
                analytic_action_derivative_rows=0,analytic_target_derivative_calls=0,new_probe_positions=0,
                solver_calls=0,optimizer_steps=0,live_commits=0,checkpoint_saves=0,environment_replays=0,
                new_teacher_O_queries=0,held_out_semantic_reads=0)
    results=[]
    for cell in allcells:
        limit(cfg,end)
        v,s,cp=cell.split('_');checkpoint=int(cp[2:])
        learner=Learner.load(OLD/v/s/f'checkpoint{checkpoint}.pt');fingerprint=snapshot(learner).fingerprint()
        with np.load(BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as f:
            z={k:f[k] for k in f.files}
        theta=flat(learner.policy);assert np.array_equal(theta.numpy(),z['theta_before'])
        delta=z['delta_predicted'];radius=float(torch.from_numpy(delta).norm())
        b={k:torch.from_numpy(a.copy()) for k,a in z.items() if k in ('dx','dp','dm','dt','dw','x','p','mask','t','w','idx','ids','second','adv','targetv','action','oldlogp')}
        b['lam']=learner.config['guide_schedule']['start']+(learner.config['guide_schedule']['end']-learner.config['guide_schedule']['start'])*checkpoint/(learner.config['episodes']-1)
        with torch.no_grad():
            before=forward(learner.policy,theta,b['dx'],b['dp'],b['dm'],counts).numpy()
            loss0=float(policy_loss(learner,b,theta,counts))
        assert np.array_equal(before,z['logits_before'])
        source_loss=read(BOUND/'cells'/f'{cell}.json')['finite_objective_before']['total']
        assert abs(loss0-source_loss)<=1e-10+1e-8*abs(source_loss)
        target=select(before,meta);assert target is not None
        i=target['global_index'];inp=action_inputs(b['dx'][i:i+1],b['dp'][i:i+1])[0]
        with torch.no_grad():
            aj=legal_action_jacobian(theta,inp).numpy()
        counts['analytic_action_derivative_rows']+=len(inp)
        counts['analytic_target_derivative_calls']+=1
        d=aj[target['q']]-aj[target['b']];dn=float(np.linalg.norm(d))
        local_need=float((F(margin)-F(target['gap'])))/ (radius*dn) if dn else None
        row=dict(cell=cell,parent_status=read(RUN/'budget_review.json')['cells'][allcells.index(cell)]['certificate_status'],
                 target=target,margin=margin,radius=radius,gradient_norm=dn,single_pair_linear_required_norm=local_need,
                 local_linear_joint_feasibility='UNKNOWN',nonlinear_joint_feasibility='UNKNOWN',
                 loss_config=dict(clip=learner.config['clip'],entropy=learner.config['entropy'],lam=b['lam'],variant=v))
        archive=dict(theta_before=theta.numpy(),delta=delta,logits_before=before,selected_inputs=inp.numpy(),action_jacobian=aj)
        if dn:
            probe=theta+radius*cfg['fixed_probe_normalized_length']*torch.from_numpy(d/dn)
            with torch.no_grad():
                after=forward(learner.policy,probe,b['dx'],b['dp'],b['dm'],counts).numpy()
                loss1=float(policy_loss(learner,b,probe,counts))
            counts['new_probe_positions']+=1
            stats=changes(before,after,meta);tm=margins(after[i],target,margin)
            norm=displacement_safe(theta.tolist(),probe.tolist(),delta.tolist())
            necessary=norm and loss1<=loss0 and stats['counts']['regression']==0
            row['probe']=dict(**stats,target_margin=tm,target_action=state(after[i],meta[i]),
                             original_norm_safe=bool(norm),policy_loss_before=loss0,policy_loss_after=loss1,
                             policy_objective_safe=bool(loss1<=loss0),necessary_checked_gates_passed=bool(necessary),
                             full_certificate='UNKNOWN' if necessary else 'REJECTED_BY_NECESSARY_CONDITION',
                             normalized_actual_norm=float(torch.norm(probe-theta))/radius)
            archive.update(theta_probe=probe.numpy(),logits_probe=after)
        else:
            row['probe']=None
        p=RUN/'proposals'/f'{cell}.npz'
        if p.exists():
            with np.load(p,allow_pickle=False) as f:old_candidate=f['logits_after'];u=f['u']
            inherited=changes(before,old_candidate,meta)
            cert=read(RUN/'cells'/f'{cell}.json')['finite']
            assert inherited['counts']['corrected']==cert['counts']['corrected']
            assert inherited['counts']['regression']==cert['counts']['greedy_regression']
            row['parent_candidate']=dict(**inherited,target_margin=margins(old_candidate[i],target,margin),normalized_norm=float(np.linalg.norm(u)))
        else:
            row['parent_candidate']=None
        assert snapshot(learner).fingerprint()==fingerprint
        save_at(OUT,'arrays/'+cell+'.npz',archive)
        write_at(OUT,'cells/'+cell+'.json',row);results.append(row)
        print(cell,row['parent_status'],'target',i,'rho',local_need,'probe_corrected',row['probe']['counts']['corrected'] if row['probe'] else None,'probe_regression',row['probe']['counts']['regression'] if row['probe'] else None,flush=True)
    write_at(OUT,'analysis.json',dict(cells=results,counts=counts,margin=margin,attempted=len(results),seconds=monotonic()-begin,
                                  original_reliable_correction=False,joint_feasibility='UNKNOWN'))
    from .review import main as review
    review(cfg,meta)
    verify(entry['bindings'],entry['external']);limit(cfg,end)
    report(results,counts)
    write_at(OUT,'decision.json',dict(status='EXPLICIT_CORRECTION_TARGET_DIAGNOSTIC_PASSED',attempted=18,
                                    reliable_correction_verified=False,joint_feasibility='UNKNOWN',new_solver_calls=0,
                                    training_permission=False,old_trials_resumed=False))
    seal(OUT,entry);sealed=read(OUT/'delivery_manifest.json');verify(sealed['bindings'],sealed['external'])
    print('EXPLICIT_CORRECTION_TARGET_DIAGNOSTIC_PASSED',flush=True)


def report(results,counts):
    lines=['# 显式纠错目标与原半径诊断','',
           '**18个原边界均已完成目标和固定探针诊断；本轮没有联合求解，整体可靠纠错仍未通过。** 所有目标只依据更新前数据选择。固定探针是新诊断点，不是旧求解器候选，也不替代完整安全证书。','',
           '新增目标要求选定合法教师最优动作严格超过所有合法非最优动作；正间隔按原20×ftol保护尺度取界。多个最优动作仍全部承认为正确；固定见证是保守充分条件。原目标、风险、范数与18/18判据保持。','',
           '|边界|父证书|固定目标状态|旧间隔|单对线性所需归一化位移|旧候选满足目标|探针满足目标|探针纠错/退化|原目标安全|','|---|---|---:|---:|---:|---|---|---:|---|']
    for r in results:
        p=r['probe'];a=r['parent_candidate']
        lines.append(f"|{r['cell']}|{r['parent_status']}|{r['target']['global_index']}|{float(F(r['target']['gap'])):.6g}|{r['single_pair_linear_required_norm'] if r['single_pair_linear_required_norm'] is not None else '零梯度'}|{a['target_margin']['satisfied'] if a else '无候选'}|{p['target_margin']['satisfied'] if p else '无探针'}|{str(p['counts']['corrected'])+'/'+str(p['counts']['regression']) if p else '—'}|{p['policy_objective_safe'] if p else '—'}|")
    focus=[r for r in results if r['parent_status']=='SAFE_PROGRESS']
    crossing=sum(r['probe']['target_margin']['satisfied'] for r in focus if r['probe'])
    rejected=sum(r['probe']['full_certificate']=='REJECTED_BY_NECESSARY_CONDITION' for r in focus if r['probe'])
    lines.extend(['',f'八个原零纠错边界：固定探针中{crossing}/8跨过选定状态的全部非最优动作，{rejected}/8违反至少一项已检查的必要安全条件。跨过目标只证明对应固定点能完成这个局部离散纠错；不能证明原全部安全约束下存在纠错点。',
                  '', 'rho只针对原位置的一对动作线性近似。它不含非线性余项和全状态风险条件；不得把rho<1解释为安全可行，或把rho>1解释为真实不可行。固定探针逐点记录实际参数范数和原完整policy目标；未补测风险证书，也未通过探针获得提交权限。',
                  '',f"新探针{counts['new_probe_positions']}个，解析目标导数{counts['analytic_target_derivative_calls']}次；研究求解/训练/提交/保存/环境重放/新O/held-out访问均0。独立复核采用NumPy网络与原位自动微分全部2305列，容差只用于交叉实现核对；安全比较无新增容忍。",
                  '', '下一步：将冻结的显式目标行与全部原风险、行动保护、原policy目标及范数约束联合接入；先完成值/J、目标数值保护与最终stored证书的合成控制，再另登记一次原18边界求解。优先判断八个正常收敛边界能否取得SAFE_CORRECTION；三个检查点0种子19的预算问题保留单独归因。不得重用本诊断探针作为正式成功点。',''])
    (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    main()
