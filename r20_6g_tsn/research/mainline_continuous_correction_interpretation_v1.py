"""Frozen-result interpretation; no solver, NN, gradients or new candidates."""
from pathlib import Path
from fractions import Fraction as F
from time import monotonic
from math import sqrt
import numpy as np
from .mainline_continuous_correction_trial_v1.common import ROOT,BASE,OUT as PARENT,PREP,CELLS,read,sha,verify,write_at,seal
OUT=BASE/'artifacts/mainline_continuous_correction_interpretation_v1'

def main():
    if OUT.exists():raise FileExistsError('one interpretation of continuous correction trial')
    begin=monotonic();m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    decision=read(PARENT/'decision.json');review=read(PARENT/'review.json');assert review['passed']
    e=dict(bindings={**m['bindings'],(PARENT/'delivery_manifest.json').relative_to(ROOT).as_posix():sha(PARENT/'delivery_manifest.json'),
        Path(__file__).relative_to(ROOT).as_posix():sha(Path(__file__))},external=m['external'],
        new_forwards=0,new_autograd=0,new_solver_calls=0,new_parameter_positions=0,original_acceptance_changed=False)
    write_at(OUT,'entry.json',e);rows=[]
    for cell in read(PARENT/'execution.json')['completed']:
        r=read(PARENT/'cells'/f'{cell}.json');steps=[]
        for role in r['path_attempted']:
            leaf=PARENT/'origins'/cell/role;rec=read(leaf/'record.json');a=read(leaf/'adoption.json');solver=read(leaf/'solver/solver.json');plan=read(leaf/'solver/plan.json')
            with np.load(leaf/'origin.npz',allow_pickle=False) as z:before=z['theta_before'].copy();delta=z['Adam_delta'].copy()
            with np.load(leaf/'proposals'/f'{cell}.npz',allow_pickle=False) as z:after=z['stored_parameters'].copy()
            s=sum(((F(float(x))-F(float(y)))**2 for x,y in zip(after,before)),F());q=sum((F(float(x))**2 for x in delta),F())
            assert (q/400<=s<=q)==rec['finite']['norm_safe']
            steps.append(dict(role=role,status=rec['status'],adopted=a['adopted'],target_gap_before=a['target_gap_before'],
                target_gap_after=a['target_gap_after'],target_gain=a['target_gain'],norm_ratio=sqrt(float(s/q)),
                norm_safe=rec['finite']['norm_safe'],objectives_safe=rec['finite']['objectives_safe'],
                finite_counts=rec['finite']['counts'],structural_gate_pass=a['structural_gate_pass'],solver=solver,
                current_Adam_radius=plan['norm_reserve']['radius']))
        original_gap=F(steps[0]['target_gap_before']) if steps else None
        accepted=[s for s in steps if s['adopted']]
        last_gap=F(accepted[-1]['target_gap_after']) if accepted else original_gap
        gain=last_gap-original_gap if original_gap is not None else F()
        fraction=float(gain/(-original_gap)) if original_gap is not None and original_gap<0 else None
        rows.append(dict(cell=cell,success=r['finite_step_shadow_correction_verified'],attempted_steps=len(steps),adopted_steps=len(accepted),
            stop=r['path_stop'],original_gap=str(original_gap),last_adopted_gap=str(last_gap),gap_gain=str(gain),
            fraction_initial_negative_gap_closed=fraction,steps=steps,counts=r['counts'],cumulative=r['cumulative'],
            cumulative_non_norm_correction_pass=r['cumulative_non_norm_correction_pass'],original_single_step_checkpoint_pass=False,
            restoration_iterations=sum(s['iterations'] for step in steps for s in step['solver']['stages'] if s['stage']=='restoration'),
            target_progress_iterations=sum(s['iterations'] for step in steps for s in step['solver']['stages'] if s['stage']=='target_progress'),
            current_Adam_radii=[s['current_Adam_radius'] for s in steps],
            seconds=r['seconds'],supervised_seconds=read(PARENT/'supervision'/f'{cell}.json')['seconds']))
    write_at(OUT,'analysis.json',dict(rows=rows,review=review,decision=decision,scientific_source=read(PARENT/'entry.json')['scientific_settings']))
    count=sum(x['success'] for x in rows);adopted=sum(x['adopted_steps'] for x in rows)
    lines=['# 连续安全纠错功能修复：结果及适用范围','',
        f'**当前基准→联合安全方向求解→完整证书→复制体参数/矩状态采用→下一步重新求解的功能已接通。本轮三个边界完成{len(rows)}/3，有限步累计纠错见证{count}/3，获准步骤合计{adopted}。**','',
        '|边界|采用/认证步骤|原负目标间隔缩小|共享迭代|参数/完整J|最终纠错|停止原因|',
        '|---|---:|---:|---:|---|---|---|']
    for r in rows:
        c=r['counts'];fraction='未定义' if r['fraction_initial_negative_gap_closed'] is None else f"{100*r['fraction_initial_negative_gap_closed']:.4f}%"
        lines.append(f"|{r['cell']}|{r['adopted_steps']}/{r['attempted_steps']}|{fraction}|{c['continuous_iterations']}|{c['parameter_evaluations']}/{c['jacobian_evaluations']}|{r['success']}|{r['stop'] or '达到固定目标'}|")
    lines+=['','中间步以固定目标q相对全部bad动作的最小得分间隔为进展指标。缩小负间隔表示接近当前固定纠错目标，不能单独当作纠错；还必须原完整实际证书通过。末点必须正间隔、实际贪心正确、原累计非范数保护与纠错通过，且每段原精确范数和相邻矩状态传递合格，才计本轮有限步影子见证。','',
        '当前Adam半径随参数、梯度及矩状态变化，旧末点相对初始半径的倍数不能直接换算成固定步数。每步实际半径及恢复/目标优化的迭代消耗在analysis.json单独保留；本轮路径步数与成本不当作最短或最小必要值。','',
        '各边界所有步骤和两阶段共享200次迭代、1000参数评价、1000完整J及1000标量目标调用。没有逐步开新预算，没有外部缩段、回溯、多起点、事后换目标或重试。原严格范数、风险、policy/B4 value损失及实际动作门槛保留；只为本累计诊断前瞻区分中间进展和终点纠错。','',
        f"独立复核逐步证书{len(review['checks'])}份、累计证书{len(review['cumulative_checks'])}份，每份7680状态；每步当前政策梯度2305列、目标行全部列、NumPy Adam方程与实际矩状态连接独立核对。复核新增autograd {review['new_independent_autograd_calls']}次，实际前向计数为{review['actual_forward_counts']}，耗时{review['seconds']:.3f}秒。主执行实际计数逐点保存在analysis.json，不能称新增研究计算为零。",'']
    for r in rows:
        if not r['success']:
            last=r['steps'][-1] if r['steps'] else None
            if last:
                lines.append(f"{r['cell']}的末个认证候选：原范数{last['norm_safe']}、损失{last['objectives_safe']}、完整结构门槛{last['structural_gate_pass']}、状态{last['status']}；关键期望风险增加{last['finite_counts']['binary_expected_increase']}条，高风险概率增加{last['finite_counts']['binary_high_increase']}条。获准前缀单独保留，未采用的末点不当作累计末点。")
            else:lines.append(f"{r['cell']}在生成完整认证候选前停止；停止类型{r['stop']}，不计纠错。")
    lines+=['','**研究边界：** 固定原批次、教师和oldlogp重复使用，是有限参数路径诊断；尚不是实际训练窗口、环境轨迹或部署闭环。本轮结果不证明最短步骤、全局可行/无解、全部错误消除或全18可靠性。原六点正式3/6、原18/G8未通过保持，未执行实际训练、发布或模型保存。','']
    if count==3:
        lines+=['下一步按同一连续规格新登记全18有限验证，随后再独立设计实际训练窗口；不得将本三点与历史12点拼接为全18通过。','']
    elif adopted:
        lines+=['下一步优先依据末个停止原因修复已验证安全前缀之后的障碍，保留前缀及共享成本。若为共享迭代停止，先分析恢复/目标最大化的分段消耗及原目标间隔改善，再决定预算；若为安全/结构失败，定位具体风险行和充分条件保守性，不能直接增加次数。','']
    else:
        lines+=['下一步优先检查首步完整安全域的可行性与恢复目标冲突。当前失败只说明这次局部求解未找到获准进展，不能证明连续安全纠错无解；应检查失败行及导数，避免原样重跑或统一加预算。','']
    (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    write_at(OUT,'decision.json',dict(status='CONTINUOUS_CORRECTION_INTERPRETATION_CLOSED',coverage=len(rows),finite_step_corrections=count,
        adopted_steps=adopted,new_forwards=0,new_autograd_calls=0,new_solver_calls=0,original_acceptance_changed=False,seconds=monotonic()-begin))
    verify(e['bindings'],e['external']);seal(OUT,e);print(read(OUT/'decision.json'),flush=True)

if __name__=='__main__':main()
