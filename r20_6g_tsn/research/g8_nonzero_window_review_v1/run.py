from pathlib import Path
from time import monotonic
from fractions import Fraction as F
import numpy as np
import torch
from ..mainline_warm_transfer_v1.common import ROOT, BASE, read, sha, verify, write_at, seal
from ..g8_relation_table_v1_1.model import Policy
from ..g8_table_derivative_v1.math_core import named
from ..g8_table_source_admission_v1.interface import forward
from ..g8_table_window_review_v1.run import numpy_forward
from ..mainline_behavior_repair_design_v1.numeric_spec import compare, greedy, binary_weight_risks
from ..mainline_behavior_repair_design_v1.gate_spec import displacement_safe, objective_safe
from ..mainline_explicit_correction_target_audit_v1.spec import margins
from ..mainline_interior_guard_v1.constructor import allowance

OUT = BASE / 'artifacts/g8_nonzero_window_review_v1'
PARENT = BASE / 'artifacts/g8_nonzero_online_window_v1'


def main():
    if OUT.exists():
        raise FileExistsError('one completed-window review; never overwrite evidence')
    manifest = read(PARENT / 'delivery_manifest.json')
    verify(manifest['bindings'], manifest['external'])
    result = read(PARENT / 'result.json')
    supervision = read(PARENT / 'supervision.json')
    assert result['executed_batches'] == 2
    assert supervision['owned_exited'] and supervision['exit_code'] == 0
    assert supervision['stop_reason'] is None
    bindings = dict(manifest['bindings'])
    for p in (PARENT / 'delivery_manifest.json', Path(__file__),
              Path(__file__).with_name('__init__.py'),
              BASE / 'research/g8_table_window_review_v1/run.py',
              BASE / 'docs/G8_THREE_ARM_MVP_ASSESSMENT_20261014.md'):
        bindings[p.relative_to(ROOT).as_posix()] = sha(p)
    entry = dict(bindings=bindings, external=manifest['external'],
                 new_solver_calls=0, new_training=False, new_environment_rollouts=0)
    write_at(OUT, 'entry.json', entry)
    start = monotonic()
    try:
        torch.set_num_threads(1)
        module = Policy()
        with np.load(PARENT / 'initial.npz', allow_pickle=False) as h:
            expected_theta = h['theta'].copy()
            expected_value = h['value'].copy()
        generation = 0
        completed_targets = []
        answers = []
        comparisons = 0
        first_batch_adoptions = 0
        first_batch_theta = None
        adopted = set(result['adoptions'])
        for attempt in result['attempts']:
            leaf = PARENT / attempt
            epoch = int(leaf.parent.name[5:])
            meta = read(leaf.parent / 'metadata.json')
            plan = read(leaf / 'plan.json')
            assert plan['current_generation'] == generation
            with np.load(leaf / 'origin.npz', allow_pickle=False) as h:
                theta = h['theta'].copy()
                value = h['value'].copy()
                delta = h['delta'].copy()
            assert np.array_equal(theta, expected_theta)
            assert np.array_equal(value, expected_value)
            if not (leaf / 'candidate.npz').exists():
                assert attempt not in adopted and (leaf / 'budget_stop.json').exists()
                answers.append(dict(attempt=attempt, stored_candidate=False,
                                    budget_stop=read(leaf / 'budget_stop.json')))
                continue
            with np.load(leaf.parent / 'batch.npz', allow_pickle=False) as h:
                data = {k[6:]: h[k].copy() for k in h.files if k.startswith('guard_')}
            with np.load(leaf / 'candidate.npz', allow_pickle=False) as h:
                after = h['theta'].copy()
                after_value = h['value'].copy()
                new = h['logits'].copy()
                weights = h['weights'].copy()
            tensor_data = {k: torch.from_numpy(v) for k, v in data.items()}
            with torch.no_grad():
                old = forward(module, torch.tensor(theta), tensor_data, 64).numpy()
                old_weights = torch.tensor(old).softmax(-1).numpy()
                actual_new = forward(module, torch.tensor(after), tensor_data, 64).numpy()
            assert np.array_equal(actual_new, new)
            assert np.array_equal(torch.tensor(new).softmax(-1).numpy(), weights)
            maximum = 0.
            for parameters, logits in ((theta, old), (after, new)):
                arrays = {k: v.numpy() for k, v in named(module, torch.tensor(parameters)).items()}
                for first in range(0, len(meta), 64):
                    block = {k: v[first:first + 64] for k, v in data.items()}
                    alternative = numpy_forward(arrays, block)
                    error = float(np.max(np.abs(alternative[block['mask']] -
                                               logits[first:first + 64][block['mask']])))
                    maximum = max(maximum, error)
                    assert error <= 2e-12
            counts = dict(greedy_regression=0, corrected=0, mask_errors=0,
                          expected_increase=0, high_increase=0, unresolved=0,
                          binary_expected_increase=0, binary_high_increase=0)
            for i, record in enumerate(meta):
                n = len(record['mask'])
                keys = [(record['deadlines'].get(a, 10**30), a) for a in record['actions']]
                _, before_regret = greedy(old[i, :n].tolist(), record['guidance'], record['mask'], keys)
                action, after_regret = greedy(new[i, :n].tolist(), record['guidance'], record['mask'], keys)
                counts['greedy_regression'] += int(after_regret > before_regret)
                counts['corrected'] += int(before_regret > 0 and after_regret == 0)
                counts['mask_errors'] += int(not record['mask'][action])
                if record['critical']:
                    proof = compare(old[i, :n].tolist(), new[i, :n].tolist(), record['guidance'], record['mask'])
                    wb = binary_weight_risks(old_weights[i, :n], record['guidance'], record['mask'])
                    wa = binary_weight_risks(weights[i, :n], record['guidance'], record['mask'])
                    counts['expected_increase'] += int(proof['expected']['status'] == 'CERTIFIED_INCREASE')
                    counts['high_increase'] += int(proof['high']['status'] == 'CERTIFIED_INCREASE')
                    counts['unresolved'] += int(any(q['status'] == 'UNRESOLVED_REJECT' for q in proof.values()))
                    counts['binary_expected_increase'] += int(wa['expected'] > wb['expected'])
                    counts['binary_high_increase'] += int(wa['high'] > wb['high'])
            certificate = read(leaf / 'certificate.json')
            reported = certificate['finite']
            assert all(counts[k] == reported['counts'][k] for k in counts)
            norm = displacement_safe(theta.tolist(), after.tolist(), delta.tolist())
            assert norm == reported['norm_safe']
            assert objective_safe(reported['policy_objective_before'], reported['policy_objective_after'],
                                  reported['value_objective_before'], reported['value_objective_after']) == reported['objectives_safe']
            target = plan['target']
            i, q = target['global_index'], target['q']
            before_gap = min(F(float(old[i, q])) - F(float(old[i, j])) for j in target['bad'])
            after_gap = min(F(float(new[i, q])) - F(float(new[i, j])) for j in target['bad'])
            assert str(before_gap) == certificate['before_gap']
            assert str(after_gap) == certificate['after_gap']
            kept = all(margins(new[t['global_index']], t, allowance(1e-9))['satisfied']
                       for t in completed_targets)
            reached = margins(new[i], target, allowance(1e-9))['satisfied']
            solver = read(leaf / 'solver.json')
            if attempt in adopted:
                adoption = read(leaf / 'adoption.json')
                assert certificate['permission'] and solver['permission']
                assert reported['status'] in ('SAFE_CORRECTION', 'SAFE_PROGRESS')
                assert norm and reported['objectives_safe'] and after_gap > before_gap and kept
                assert not any(counts[k] for k in counts if k != 'corrected')
                assert all(adoption[k] for k in ('fake_approval_rejected', 'repackaged_rejected',
                                               'rollback_checked', 'reuse_rejected'))
                generation += 1
                assert adoption['generation'] == generation and adoption['target_reached'] == reached
                expected_theta, expected_value = after.copy(), after_value.copy()
                if reached:
                    completed_targets.append(target)
                if epoch == 0:
                    first_batch_adoptions += 1
                    first_batch_theta = after.copy()
            else:
                assert not certificate['permission']
            comparisons += len(meta)
            answer = dict(attempt=attempt, states=len(meta), counts=counts,
                          independent_numpy_forward_error=maximum, norm_safe=norm,
                          adopted=attempt in adopted, retained_targets_safe=kept,
                          target_reached=reached, before_gap=str(before_gap), after_gap=str(after_gap),
                          stages=solver['stages'], current_generation=plan['current_generation'],
                          rollout_generation=plan['rollout_generation'])
            answers.append(answer)
            write_at(OUT, f'attempt{len(answers) - 1}_review.json', answer)
        with np.load(PARENT / 'final.npz', allow_pickle=False) as h:
            assert np.array_equal(h['theta'], expected_theta)
            assert np.array_equal(h['value'], expected_value)
        assert generation == len(result['adoptions']) == result['counts']['certified_adoptions']
        rollout = read(PARENT / 'next_rollout.json')
        assert first_batch_theta is not None
        assert rollout['collection_generation'] == first_batch_adoptions
        assert rollout['full_FLUSH'] and rollout['exact_online_O_queries'] == 0
        assert len(rollout['records']) == 32
        # Every probability is checked at its collection position, rather than a later update.
        with np.load(PARENT / 'batch1/batch.npz', allow_pickle=False) as h:
            own = {k[4:]: torch.from_numpy(h[k].copy()) for k in h.files if k.startswith('own_')}
        logp_maximum = 0.
        with torch.no_grad():
            for i, record in enumerate(rollout['records']):
                logits = forward(module, torch.tensor(first_batch_theta), {k: v[i:i + 1] for k, v in own.items()})[0]
                actual = float(torch.distributions.Categorical(logits=logits).log_prob(torch.tensor(record['action_index'])))
                logp_maximum = max(logp_maximum, abs(actual - record['oldlogp']))
                assert actual == record['oldlogp']
                assert record['generation'] == first_batch_adoptions
        assert result['counts']['continuous_iterations'] <= 200
        for key in ('parameter_evaluations', 'jacobian_evaluations', 'scalar_objective_calls'):
            assert result['counts'][key] <= 1000
        assert supervision['peak_working_set'] <= 3221225472
        analysis = dict(attempts=answers, complete_candidate_state_comparisons=comparisons,
                        actual_adoptions=generation, final_parameter_chain_verified=True,
                        actual_post_adoption_rollout_generation=rollout['collection_generation'],
                        actual_collection_logp_error=logp_maximum,
                        window_success=result['window_success'], counts=result['counts'], supervision=supervision,
                        all_original_budgets_respected=True, new_solver_calls=0, new_adoptions=0,
                        H_DTO_review_inherited_not_independently_repeated=True,
                        objective_values_inherited_only_comparison_rechecked=True,
                        closed_loop_SLA_benefit_established=False, G8_original=False,
                        execution_seconds=monotonic() - start)
        write_at(OUT, 'analysis.json', analysis)
        write_at(OUT, 'decision.json', dict(passed=True, status='COMPLETED_WINDOW_INDEPENDENTLY_REVIEWED',
                                          window_success=result['window_success'], G8_original=False))
        rows = '\n'.join(
            f"|{a['attempt']}|{a['states']}|{a['counts']['corrected']}|{a['counts']['greedy_regression']}|"
            f"{a['counts']['expected_increase']}|{a['target_reached']}|"
            for a in answers if a.get('stored_candidate', True))
        report = f'''# 非零初始化连续窗口收尾与研究优先级

日期：2026-10-14。**两批完成目标，实际采用{generation}次；原G8仍未通过。**

|候选|完整保护状态|本次纠正数|greedy退化|受保护期望风险增加|目标达到|
|---|---:|---:|---:|---:|---|
{rows}

共享消耗：{result['counts']['continuous_iterations']}/200迭代、{result['counts']['parameter_evaluations']}/1000参数评价、{result['counts']['jacobian_evaluations']}/1000完整导数、{result['counts']['scalar_objective_calls']}/1000标量目标、{result['counts']['solver_calls']}个求解阶段。Worker {result['seconds']:.3f}秒，监督含准备{supervision['seconds']:.3f}秒；峰值working set {supervision['peak_working_set']:,}字节。监督退出0，资源停止原因为空。未增加预算、未截断状态。

**已实现“采用—新轨迹—后续采用”的实际传递。** 首批后generation{rollout['collection_generation']}重新采样32决策并完整结算；其实际采样概率逐条重算完全一致。第二批最终generation{generation}，两个完整目标都达到，先前完成的目标保持。末批完成后未采样第三条轨迹，不将其描述为无限连续保证。

只读复核完成{comparisons}次候选状态比较。候选前后全部公开关系网络前向与独立NumPy实现核对，最大差{max(a.get('independent_numpy_forward_error', 0.) for a in answers):.3e}；重新计算greedy、关键状态理想概率风险、实际存储概率风险、精确范数和目标/保留余量。最终policy/value逐位等于最后实际采用的存储向量，参数代际链闭合。证书中的H/最后机会/重传零错误与loss值继承原完整构造器核验，本次未重复原DTO或独立重算loss；不把它们冒充新的独立证明。

这证明在冻结的开发范围内，新模型已有一个可执行、有限预算的连续安全纠错窗口。与零读出窗口0次采用的负面结果相比，它提供全非线性更新可行的正面证据；初始化、梯度有效半径和实际轨迹一起改变，不能把它当作独立性能消融或全域收敛证明。

**纠错对象是教师代理分数和有限保护池，尚未证明端到端SLA收益、VQ独立贡献或RL必要性。** 原零窗口失败及旧G8审定不修改。当前window_success=true与G8_original=false同时成立。

下一步选择：优先实现并预登记三臂轻量开发实验，暂停新增安全求解工程。A为无VQ/新增关系通道的原信息PPO，B为当前完整公开关系表PPO，C为同B输入的静态BC；不用已被反例否证的29维计数/顺序摘要。单种子、单负载、固定100 episode，匹配政策容量和更新预算，明确教师采样成本与物理动作域，保留检查点曲线及SLA超额/最差流指标。B>A先解释为信息组合收益，C接近B先解释为未观察到RL额外价值；两者都不直接作普遍结论。

详细评估：[三臂方案评估](../../docs/G8_THREE_ARM_MVP_ASSESSMENT_20261014.md)。本轮未启动三臂训练，不读取认证数据，也不将开发评价称为独立校准或确认。
'''
        (OUT / 'RESULTS.md').write_text(report, encoding='utf-8')
        verify(entry['bindings'], entry['external'])
        print(dict(window_success=result['window_success'], adoptions=generation,
                   comparisons=comparisons, counts=result['counts']), flush=True)
    except BaseException as exc:
        write_at(OUT, 'failure.json', dict(error=repr(exc)))
        raise
    finally:
        seal(OUT, entry)


if __name__ == '__main__':
    main()
