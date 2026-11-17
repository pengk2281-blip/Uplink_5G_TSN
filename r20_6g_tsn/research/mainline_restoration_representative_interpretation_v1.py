"""Explain frozen recovery failures using existing caches, without new oracles."""
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
import numpy as np
from .mainline_feasibility_restoration_trial_v1_1.common import ROOT,BASE,read,sha,verify,write_at,seal,deadline,REPRESENTATIVES
from .mainline_behavior_repair_trial_v1.common import BOUND

SOURCE=BASE/'artifacts/mainline_feasibility_restoration_trial_v1_1'
OUT=BASE/'artifacts/mainline_restoration_representative_interpretation_v1'
PROTO=BASE/'docs/MAINLINE_RESTORATION_REPRESENTATIVE_INTERPRETATION_V1_PROTOCOL.md'


def main():
    if OUT.exists():raise FileExistsError('one independent read-only interpretation')
    begin=monotonic();end=begin+300;m=read(SOURCE/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(SOURCE/'decision.json')['status']=='FEASIBILITY_RESTORATION_REPRESENTATIVE_TRIAL_CLOSED'
    files=[Path(__file__),PROTO,SOURCE/'delivery_manifest.json']
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        new_solver_calls=0,new_forward_or_J_evaluations=0,authorization='按建议执行并解释原门槛下的代表点验证')
    write_at(OUT,'entry.json',e);rows=[]
    for cell in REPRESENTATIVES:
        deadline(end);result=read(SOURCE/'cells'/f'{cell}.json');method=read(SOURCE/'restoration'/f'{cell}.json')
        rep=read(SOURCE/'representation'/f'{cell}.json');setup=result['setup']
        with np.load(SOURCE/'signed'/f'{cell}.npz',allow_pickle=False) as z:vector=z['full_signed'];theta=z['stored_parameters']
        with np.load(BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as z:before=z['theta_before'];delta=z['delta_predicted']
        original2=sum((F(float(v))**2 for v in delta),F())
        actual2=sum(((F(float(a))-F(float(b)))**2 for a,b in zip(theta,before)),F())
        w=rep['joint_correction']['original_witness_count'];tw=setup['witness'];expected=setup['expected'];n=setup['constraints']
        intervals=[('action_preservation',0,w),('explicit_correction',w,tw),('expected_risk',tw,tw+expected),
            ('high_risk_probability',tw+expected,n-3),('policy_loss',n-3,n-2),('upper_norm',n-2,n-1),('lower_norm',n-1,n)]
        groups={g:dict(minimum=float(vector[a:b].min()),negative_rows=int((vector[a:b]<0).sum()),rows=b-a) for g,a,b in intervals}
        assert original2/400<=actual2<=original2
        independent=next(r for r in read(SOURCE/'signed_review.json')['cells'] if r['cell']==cell)
        assert result['status']=='SOLVER_NO_CERTIFIED_CANDIDATE' and result['finite'] is None
        assert result['counts']['final_parameter_proposals']==0 and not (SOURCE/'proposals'/f'{cell}.npz').exists()
        assert len(method['stages'])==1 and method['stages'][0]['stage']=='restoration' and method['stages'][0]['success']
        assert method['stages'][0]['slack']>1e-9 and method['total_iterations']<200
        rows.append(dict(cell=cell,stages=method['stages'],iterations=method['total_iterations'],
            parameter_evaluations=result['counts']['parameter_evaluations'],J=result['counts']['jacobian_evaluations'],
            scalar_objective_calls=result['counts']['restoration_objective_calls']+result['counts']['distance_objective_calls'],
            original_safe_candidate=False,iteration_or_evaluation_budget_triggered=False,distance_stage_entered=False,
            final_cached_original_constraints=groups,independent_risk_directions=independent['signed_directions'],
            exact_cached_actual_displacement_safe=True,exact_squared_norm_ratio=str(actual2/original2),
            squared_norm_ratio_float=float(actual2/original2),finite_certificate_not_created=True))
    ex=read(SOURCE/'execution.json');review=read(SOURCE/'review_supervision.json')
    write_at(OUT,'analysis.json',dict(cells=rows,actual_caps=[200,1000,1000],execution_seconds=ex['seconds'],review_seconds=review['seconds'],
        new_solver_calls=0,new_forward_or_J_evaluations=0,global_feasibility='UNKNOWN',original18_reverified=False))
    lines=['# 可行性恢复试验：范数改善与安全拒绝原因','',
        '**两个预定代表边界均完成执行和独立审查，安全纠错0/2。** 增加到200次迭代后，两个恢复阶段仍分别在63次、10次迭代自行停止；没有触及迭代、参数或导数预算。距离阶段均未进入，未生成可认证候选。','',
        '|边界|迭代|参数/J|末次辅助变量|独立认证的风险增加行|末点实际范数平方/原上限|',
        '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"|{r['cell']}|{r['iterations']}|{r['parameter_evaluations']}/{r['J']}|{r['stages'][0]['slack']:.9g}|{r['independent_risk_directions'].get('CERTIFIED_INCREASE',0)}|{r['squared_norm_ratio_float']:.12g}|")
    lines+=['','**恢复阶段改善了范数位置，但没有解决原安全纠错。** 两个末点实际存储参数的精确位移范数均满足原上下界；首点固定纠错行满足，但12条原行动保护、7条期望风险和7条高风险概率行仍为负。第二点固定纠错行、621条期望风险、498条高风险概率和政策损失行仍为负。','',
        '独立signed风险方向审查确认首点14条、第二点1119条风险行增加；拒绝并非仅因为额外内缩余量或辅助变量阈值。行动保护负行是固定见证充分条件失败，未单独证明实际贪心动作已退化；不得混淆二者。','',
        '原生求解器数值成功是对“最小化辅助变量”问题的成功终止，不能替代辅助变量归零与原约束通过。正辅助变量说明本次局部恢复没有得到可行点，不证明全局无解。相对于旧方法100次迭代截断，本轮改变了方法且使用200次上限；不能将全部差异单独归因于预算增加。','',
        '**本轮没有支持继续统一提高迭代上限。** 两个自然停止点不受200次上限约束；其余四个困难点在新方法下尚未测试，不能外推为同样失败。按预定的两个代表点均通过条件，尚不推进其余困难点和全量验证，也不重复旧12个通过点。','',
        '下一步研究目标应转为原半径内的联合约束冲突和固定见证保守性。首点优先定位行动保护与14条风险增加行的关系；第二点核查固定最优动作见证是否存在更合适的预定选择。局部线性冲突只能诊断局部模型，不能直接宣布非线性无解。所有原风险、实际范数、政策损失和stored门槛继续保持，不能删除失败行或采用事后裁剪。','',
        f"执行含准备{ex['seconds']:.3f}秒，独立监督复核{review['seconds']:.3f}秒。只读解释没有新求解、前向或导数。原12/18基线不合并；训练、提交、模型保存、G8和四项收益继续关闭。",'']
    (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    verify(e['bindings'],e['external']);deadline(end)
    write_at(OUT,'decision.json',dict(status='READ_ONLY_RESTORATION_REPRESENTATIVE_INTERPRETATION_CLOSED',reviewed_cells=2,
        correction=0,exact_final_cached_norms_safe=2,budget_exhausted=0,original_safe_candidate=0,
        new_solver_calls=0,new_forward_or_J_evaluations=0,additional_experiment_started=False))
    seal(OUT,e);sealed=read(OUT/'delivery_manifest.json');verify(sealed['bindings'],sealed['external'])
    print(read(OUT/'decision.json'),flush=True)


if __name__=='__main__':main()
