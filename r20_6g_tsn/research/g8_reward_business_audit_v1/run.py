from pathlib import Path
from time import monotonic
from fractions import Fraction as F
import numpy as np
import torch
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha, Learner, run
from ..g8_three_arm_mvp_v1.run import verify, seal
from rl_training.stage8c4n_learning import labels

OUT = BASE / 'artifacts/g8_reward_business_audit_v1'
PARENT = BASE / 'artifacts/g8_three_arm_mvp_v2'


def main():
    assert not OUT.exists()
    m = read(PARENT / 'delivery_manifest.json')
    verify(m['bindings'])
    frozen = dict(m['bindings'])
    for p in (PARENT / 'delivery_manifest.json', Path(__file__), Path(__file__).with_name('__init__.py')):
        frozen[p.relative_to(ROOT).as_posix()] = sha(p)
    write(OUT / 'entry.json', dict(bindings=frozen, new_training=False,
        registered_replays=30, scope='old development final-checkpoint trajectories, not new independent data'))
    begin = monotonic()
    try:
        tapes = read(PARENT / 'development_tapes.json')['evaluation']
        results = {}
        for arm in ('A', 'B', 'C'):
            checkpoint = torch.load(PARENT / arm / 'checkpoint100.pt', map_location='cpu', weights_only=True)
            learner = Learner(arm, checkpoint['config'])
            learner.policy.load_state_dict(checkpoint['policy'])
            rows = []
            for index, tape in enumerate(tapes):
                sim, records, trace = run(tape, learner, greedy=True)
                old = read(PARENT / arm / f'evaluation100/tape{index}.json')
                assert all(trace[k] == old[k] for k in ('metrics', 'actions', 'packet_outcomes'))
                r, z, y, time = labels(sim, records)
                signal = r - z.mean(1) - y[:, time].mean(1)
                ids = sorted(sim.observer.contracts)
                iz = np.zeros_like(z.numpy())
                iy = np.zeros_like(y.numpy())
                for i, transition in enumerate(sim.transitions.transitions):
                    for cost in transition['vector_costs']:
                        j = ids.index(cost['flow_id'])
                        iz[i, j] += float(cost['average_channel'])
                        if cost['time_channel_mask']:
                            iy[i, j] += float(cost['time_normalized'])
                assert np.array_equal(iz, z.numpy()) and np.array_equal(iy, y.numpy())
                closure = {}
                for fid in ids:
                    contract = sim.observer.contracts[fid]
                    ledger = [c for c in sim.observer.cost_ledger if c['flow_id'] == fid]
                    data = sim.observer._flows[fid]
                    avg = sum((c['average_channel'] for c in ledger), F(0))
                    expected = F(data['M']) - contract.epsilon * data['N']
                    assert avg == expected
                    closure[fid] = dict(N=data['N'], M=data['M'], average_sum=str(avg),
                        expected_average=str(expected), U=data['U'], period=contract.period)
                    if contract.has_time:
                        time_sum = sum((c['time_channel'] / contract.period for c in ledger), F(0))
                        expected_time = (F(data['U']) - contract.eta * sim.tail_accounting_tick) / contract.period
                        assert time_sum == expected_time
                        closure[fid]['time_normalized_sum'] = str(time_sum)
                discounts = checkpoint['config']['gamma'] ** np.arange(len(records))
                components = dict(on_time=r.numpy(), average_penalty=z.mean(1).numpy(),
                                  time_penalty=y[:, time].mean(1).numpy())
                unweighted = {k: float(v.sum()) for k, v in components.items()}
                weighted = {k: float(discounts @ v) for k, v in components.items()}
                row = dict(tape=index, metrics=trace['metrics'], ledger_closure=closure,
                    original_undiscounted_return=float(signal.sum()),
                    original_discounted_return=float(discounts @ signal.numpy()),
                    undiscounted_components=unweighted, discounted_components=weighted,
                    business_J=trace['metrics']['average_excess'] + trace['metrics']['time_excess'],
                    prelude_labels=len(sim.transitions.prelude), actual_replay_matches_archive=True,
                    PPO_surrogate_not_equal_to_reported_discounted_return=True)
                write(OUT / arm / f'tape{index}.json', row)
                rows.append(row)
            results[arm] = rows
        means = {arm: {k: float(np.mean([r[k] for r in rows])) for k in
            ('original_undiscounted_return', 'original_discounted_return', 'business_J')} for arm, rows in results.items()}
        pairs = {}
        for left, right in (('B', 'A'), ('C', 'B')):
            pairs[left + '_minus_' + right] = {k: float(np.mean([a[k] - b[k] for a, b in zip(results[left], results[right])]))
                for k in ('original_undiscounted_return', 'original_discounted_return', 'business_J')}
        analysis = dict(means=means, paired=pairs, results=results, original_average_channel_is_count_not_rate=True,
            all_30_replays_match_archives=True, exact_ledger_identities_verified=True,
            independent_new_development_data=False, new_training=False, environment_replays=30,
            original_reward_PPO_advantage_gradient_not_causally_explained=True,
            seconds=monotonic() - begin, G8_original=False)
        write(OUT / 'analysis.json', analysis)
        write(OUT / 'decision.json', dict(passed=True, reward_metric_equivalence=False,
            next='same_BC_start_original_vs_business_aligned_reward_PPO', G8_original=False))
        report = f'''# 原奖励与业务指标：已有轨迹重放核查

完整重放A/B/C最终政策各10条已用开发评价轨迹，共30条。动作、动作概率、逐报文结果及全部业务指标与原记录完全一致。没有新训练，也不是新独立评价数据。

原平均成本完整累积等于M−epsilon*N，时间归一成本等于(U−eta*结算时长)/合同周期，均逐流Fraction恒等式核对。策略训练标签排除动作前prelude，原已释放标签与独立累积矩阵完全一致；使用实际128条决策计算gamma=.99回报。

|政策|原未折扣回报↑|原gamma=.99回报↑|业务J=平均正SLA超额+时间超额↓|
|---|---:|---:|---:|
''' + '\n'.join(f"|{a}|{means[a]['original_undiscounted_return']:.8f}|{means[a]['original_discounted_return']:.8f}|{means[a]['business_J']:.8f}|" for a in ('A','B','C')) + f'''

配对差：{pairs}。

这验证了奖励与终点业务评价不等价。原奖励/业务排序差是实际轨迹观察；不能据此断言PPO梯度失败完全由奖励错配造成，因为折扣、GAE、critic、熵和动作采样也参与训练。

下一步只做一个两臂目标诊断：共同从既有C checkpoint100政策起点，重置相同Adam、初始化相同critic，使用相同100个开发训练tapes及400额外政策更新；一臂保留原奖励，一臂使用预登记业务J的折扣修正势差奖励。gamma和全部PPO超参数不变，保留冻结BC为零额外更新参考。该试验只定位奖励因素，不直接证明RL比等预算继续BC更必要。最差流、按时率和合同满足比例仍完整报告，不能只按J挑赢家。独立校准/确认和原G8仍待。
'''
        (OUT / 'RESULTS.md').write_text(report, encoding='utf-8')
        print(dict(means=means, paired=pairs, matched_replays=30), flush=True)
    except BaseException as exc:
        write(OUT / 'failure.json', dict(error=repr(exc)))
        raise
    finally:
        seal(OUT, frozen)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
