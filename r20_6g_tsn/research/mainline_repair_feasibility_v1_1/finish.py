"""Seal both positive and blocked outcomes, without moving to another gate."""
from .common import *


def main():
    check_bindings()
    execution = read(OUT / 'execution_complete.json')
    review = read(OUT / 'review.json')
    assert review['passed'] and not (OUT / 'completion.json').exists()
    cells = {r['cell']: r for r in review['cells']}
    feasible = sum(r['classification'] == 'numerically_feasible_positive_rho' for r in cells.values())
    strict = sum(r['classification'].startswith('certified_infeasible') for r in cells.values())
    blocked = 18 - feasible - strict
    gate = bool(execution['complete'] and review['complete'] and review['first_gate_passed']
                and execution['preliminary_first_gate_passed'] and feasible == 18)
    write('decision.json', dict(computational_review_passed=True,
        execution_complete=execution['complete'], first_gate_passed=gate,
        numerically_feasible_cells=feasible, blocked_or_missing_cells=blocked,
        strictly_infeasible_cells=strict, second_gate_executed=False,
        next_action='prepare_second_gate_only' if gate else 'stop_at_first_gate_no_further_scaling_or_solver_retry',
        training_permission=False, original_G8=False, G8_claims_closure=True,
        Learning_Benefit=False, Amortization_Benefit=False, Closed_loop_Benefit=False,
        RL_independent_necessity=False, V3=False, Stage8C5=False,
        prior_v1_decision_unchanged=True))
    entry = read(OUT / 'entry.json')
    tests = read(OUT / 'design_checks.json')
    lines = [f'# 唯一修复第一道门v1.1：{feasible}个数值可行、{blocked}个阻断、{strict}个严格矛盾', '',
        '2026-10-08。按用户“按顺序推进”执行一次归一化表达核查。旧v1与历史No-Go保留。', '',
        '**计算复核通过不等于科学准入。** 本次只复用原局部J/g/Adam与状态，改变求解输入的行尺度；没有最终位移、有限网络动作或训练结果。', '',
        '|方法/seed|cp0|cp3|cp3独立最小保护值|cp3独立最小错误值|',
        '|---|---|---|---:|---:|']
    def label(r):
        if r is None: return '未完成'
        c = r['classification']
        if c == 'numerically_feasible_positive_rho': return '数值可行'
        if c.startswith('certified_infeasible'): return '严格矛盾'
        return '阻断'
    for method in ('B4', 'B5', 'B6'):
        for seed in (42, 7, 19):
            a = cells.get(f'{method}_seed{seed}_cp0'); b = cells.get(f'{method}_seed{seed}_cp3')
            p = b['primal'] if b else None
            lo = 'N/A' if p is None else format(p['min_normalized_protection'], '.12g')
            le = 'N/A' if p is None or p['min_normalized_error'] is None else format(p['min_normalized_error'], '.16g')
            lines.append(f'|{method}/{seed}|{label(a)}|{label(b)}|{lo}|{le}|')
    lines += ['', '## 每个未通过边界与旧版本对照', '',
              '|边界|旧v1|本次独立分类|原始LP状态|条件对偶LP状态|',
              '|---|---|---|---|---|']
    for key, r in sorted(cells.items()):
        result = read(OUT / f'cells/{key}.json')
        old = read(PREVIOUS / f'cells/{key}.json')
        def status(info): return '未调用' if info is None else str(info['status']) + ': ' + info['message'].replace('|', '/')
        lines.append(f"|{key}|{old['classification']}|{r['classification']}|{status(result['primal_solver'])}|{status(result['dual_solver'])}|")
    lines += ['', '## 复核与预算', '',
        f"- 实际覆盖{execution['cells_completed']}/18个边界、{review['pair_rows']}条动作对；独立返回点{review['independent_primal_points']}组、对偶权重{review['independent_dual_vectors']}组、原矩阵精确null证书{review['independent_exact_null_certificates']}组。没有返回的证据不算已复核。",
        f"- 正式原始LP {execution['primal_LP_calls']}次、条件对偶LP {execution['dual_LP_calls']}次；计数完整性{execution['LP_call_counts_complete']}。未完成工作进程的未知次数见execution_complete.json。科学运行1次、重试0次、solver轮换0次。",
        f"- 合成设计检查{tests['synthetic_cases']}项另计原始LP {tests['synthetic_primal_LP_calls']}次、对偶LP {tests['synthetic_dual_LP_calls']}次；与真实数据求解分开。",
        f"- 正式执行{execution['seconds']:.3f}秒、独立复核{review['seconds']:.3f}秒，原各2160秒上限；每边界120秒、原始LP至多60秒。未因结果追加预算。",
        '- 原固定条件：归一化保护值≥−1e−10，错误值≥1−1e−10，原目标归一化点积≤1e−10，rho点估计>1e−10。独立完整原矩阵math.fsum验收，不能以归一化矩阵或Optimal文字替代。',
        f"- 求解与独立primal判定分歧{len(review['independent_primal_disagreements'])}组，全部登记；分歧不升级为通过。HiGHS转交threads选项的warning如实保存，未擅改微系数处理。",
        '- policy前向、autograd、环境重放、exact O计算、optimizer.step、Learner.update、参数更新、checkpoint保存、认证开发语义读取均为0。只对认证字节作封存hash核对。',
        '- 原输入、源代码、策略/优化器/历史凭证绑定前后保持；v1不重跑、不覆盖。4N N2_tests.json历史例外继续单列，不修复，不作为关键主张唯一依据。', '',
        '## 解释与停止条件', '',
        '数值可行仅说明此局部位置具有可确认方向证据，不是严格数学可行证明、最大rho、最近原Adam更新、真实动作纠错或闭环SLA收益。LP点范数不等于实际参数更新。',
        '原始或对偶求解状态文字、浮点近零残差与超时均不能证明严格不可行。只有完整原矩阵精确null且正错误质量，或原错误零J/精确相反pair，才支持该冻结局部系统的严格矛盾；不得泛化为RL绝对无价值。',
        'E由原margin负或精确平局选错恢复；初始化779个错误pair不等同于旧原更新后402～407个新恶化状态。状态跨方法/seed重复，不能当独立traffic样本。本轮只覆盖18/2160局部边界。', '',
        '**全部第一道门通过，才准备第二道门。**' if gate else '**第一道门仍未整体通过，按协议停止。** 不进行第二次缩放、换solver、加预算、缩小保护集合或挑成功边界继续。',
        '第二道门与训练均未执行；训练停止锁继续。Learning/Amortization/Closed-loop Benefit及RL独立必要性仍false；G1～G7=true，G8_original=false（G8仍false），G8_claims_closure=true。无V3、正式8C-5。数值实现优化不是第四项创新，也不认证三项独立原创。', '',
        '依据：entry.json（冻结输入、配置、库与历史例外）、review.json、review_coverage.json、decision.json、execution_complete.json、逐cell及rows/vectors。']
    path = OUT / 'RESULTS.md'
    with path.open('x', encoding='utf-8') as f: f.write('\n'.join(lines) + '\n')
    check_bindings()
    write('completion.json', dict(sealed=True, complete=bool(execution['complete'] and review['complete']),
          independent_review_passed=True, cells_completed=execution['cells_completed'],
          pair_rows=review['pair_rows'], first_gate_passed=gate, second_gate_executed=False,
          new_policy_forwards=0, new_autograd_calls=0, parameter_updates=0, optimizer_step_calls=0,
          checkpoint_saves=0, training_permission=False, original_G8=False, G8_claims_closure=True))
    size = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    assert size < read(CONFIG)['output_bytes_limit']
    files = {p.relative_to(REPO).as_posix(): sha(p) for p in OUT.rglob('*') if p.is_file()}
    write('evidence_manifest.json', dict(files=files, entry_sha=sha(OUT / 'entry.json'),
          bytes_before_manifest=size, first_gate_passed=gate, original_G8=False, G8_claims_closure=True))
    from .run import verify
    verify()


if __name__ == '__main__':
    main()
