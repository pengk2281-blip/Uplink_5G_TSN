from pathlib import Path
from time import monotonic
from collections import Counter
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, OUT as PARENT, read, write, sha, plain, parameter_hash, Learner
from ..g8_three_arm_mvp_v1.run import verify, seal
from ...model.config import load_model_config
from ...structured_rl.contracts import make_contract

OUT = BASE / 'artifacts/g8_three_arm_mvp_review_v1'
KEYS = ('on_time_ratio', 'average_excess', 'worst_flow_miss', 'time_excess', 'satisfied_ratio')


def independent(trace):
    packets = trace['packet_outcomes']
    assert len({p['packet_id'] for p in packets}) == len(packets)
    success = [p['delivery'] is not None and p['delivery'] <= p['deadline'] for p in packets]
    assert all(bool(p['on_time']) == ok and bool(p['delivered']) == (p['delivery'] is not None)
               for p, ok in zip(packets, success))
    flows, excess, rates, time, satisfied = {}, [], [], [], []
    horizon = trace['metrics']['accounting_tick']
    for fid in ('A0', 'A1', 'B0', 'B1'):
        rows = [p for p in packets if p['flow'] == fid]
        contract = make_contract(fid, fid[0])
        rate = sum(not p['on_time'] for p in rows) / len(rows)
        row = next(r for r in trace['metrics']['flows'] if r['flow'] == fid)
        assert row['N'] == len(rows) and row['M'] == sum(not p['on_time'] for p in rows)
        assert abs(row['miss_rate'] - rate) < 1e-14
        ex = max(0., rate - float(contract.epsilon))
        rates.append(rate)
        excess.append(ex)
        ok = rate <= float(contract.epsilon)
        if contract.has_time:
            time_ex = max(0., row['U_ticks'] / horizon - float(contract.eta))
            assert abs(time_ex - max(0., -row['time_margin'])) < 1e-14
            time.append(time_ex)
            ok = ok and row['U_ticks'] / horizon <= float(contract.eta)
        satisfied.append(ok)
        flows[fid] = dict(generated=len(rows), on_time=sum(p['on_time'] for p in rows), miss_rate=rate)
    values = dict(on_time_ratio=sum(success) / len(packets), average_excess=float(np.mean(excess)),
                  worst_flow_miss=max(rates), time_excess=float(np.mean(time)),
                  satisfied_ratio=float(np.mean(satisfied)))
    assert all(abs(values[k] - trace['metrics'][k]) < 1e-14 for k in KEYS)
    assert trace['metrics']['on_time'] == sum(success)
    assert trace['metrics']['undelivered'] == sum(p['delivery'] is None for p in packets)
    assert trace['metrics']['late'] == sum(p['delivery'] is not None and not p['on_time'] for p in packets)
    assert trace['full_FLUSH'] and trace['decisions'] == 128
    return values, flows


def main():
    assert not OUT.exists()
    source = read(PARENT / 'delivery_manifest.json')
    verify(source['bindings'])
    frozen = dict(source['bindings'])
    for p in (PARENT / 'delivery_manifest.json', Path(__file__), Path(__file__).with_name('__init__.py')):
        frozen[p.relative_to(ROOT).as_posix()] = sha(p)
    write(OUT / 'entry.json', dict(bindings=frozen, new_training=False, new_environment_rollouts=0))
    begin = monotonic()
    try:
        analysis = read(PARENT / 'analysis.json')
        config = read(BASE / 'configs/g8_three_arm_mvp_v1.json')
        finals, flow_means, checked, gradients = {}, {}, 0, {}
        final_actions, plateau = {}, {}
        initial_hashes = []
        for arm in ('A', 'B', 'C'):
            learner = Learner(arm, config)
            previous = parameter_hash(learner.policy)
            initial_hashes.append(previous)
            norms = []
            for ep in range(1, 101):
                row = read(PARENT / arm / 'training' / f'episode{ep}.json')
                u = row['update']
                assert u['before'] == previous and u['after'] != previous
                assert u['policy_steps'] == ep * 4
                assert u['reward_used'] == (arm != 'C') and u['teacher_used'] == (arm == 'C')
                assert u['teacher_exposures'] == (ep * 256 if arm == 'C' else 0)
                previous = u['after']
                norms.append(u['max_unclipped_gradient_norm'])
                if arm != 'C':
                    independent(row['trajectory'])
                    assert row['trajectory']['exact_O_calls'] == 0
                    checked += 1
            gradients[arm] = dict(min=float(min(norms)), max=float(max(norms)), median=float(np.median(norms)))
            actions_at = {}
            for position, ep in enumerate(config['checkpoints']):
                snapshot = torch.load(PARENT / arm / f'checkpoint{ep}.pt', map_location='cpu', weights_only=True)
                learner.policy.load_state_dict(snapshot['policy'])
                assert snapshot['policy_steps'] == ep * 4
                assert parameter_hash(learner.policy) == analysis['arms'][arm][position]['policy_hash']
                if ep == 100:
                    assert parameter_hash(learner.policy) == previous
                values, flow_rows, action_rows = [], [], []
                for tape in range(10):
                    trace = read(PARENT / arm / f'evaluation{ep}/tape{tape}.json')
                    v, f = independent(trace)
                    assert trace['exact_O_calls'] == 0
                    values.append(v)
                    flow_rows.append(f)
                    action_rows.append([(a['tick'], a['action']) for a in trace['actions']])
                    checked += 1
                mean = {k: float(np.mean([v[k] for v in values])) for k in KEYS}
                assert all(abs(mean[k] - analysis['arms'][arm][position]['mean'][k]) < 1e-14 for k in KEYS)
                actions_at[ep] = action_rows
                if ep == 100:
                    finals[arm] = dict(mean=mean, paired_tapes=values)
                    flow_means[arm] = {fid: {key: float(np.mean([r[fid][key] for r in flow_rows]))
                        for key in ('generated', 'on_time', 'miss_rate')} for fid in ('A0', 'A1', 'B0', 'B1')}
                    final_actions[arm] = action_rows
            plateau[arm] = {f'{a}_to_{b}': sum(x != y for ta, tb in zip(actions_at[a], actions_at[b])
                for x, y in zip(ta, tb)) for a, b in zip(config['checkpoints'][:-1], config['checkpoints'][1:])}
        assert len(set(initial_hashes)) == 1
        for kind, count in (('training', 100), ('evaluation', 10)):
            for i in range(count):
                trace = read(PARENT / 'teacher' / kind / f'{"episode" if kind == "training" else "tape"}{i}.json')
                independent(trace)
                assert trace['exact_O_calls'] == 128
                checked += 1
        tapes = read(PARENT / 'development_tapes.json')
        assert len(tapes['training']) == 100 and len(tapes['evaluation']) == 10
        assert all(s['classification'].startswith('development') for s in tapes['training'] + tapes['evaluation'])
        # A hindsight-free physical upper bound: earliest ready, optimistic
        # delivery, and one packet per UL opportunity. Ignore TB/CQF contention.
        s = tapes['training'][0]
        model = load_model_config(require_verified_gates=False)
        ops = list(model.opportunities(s['horizon_ticks'] - 1))
        matrix = np.zeros((len(s['packets']), len(ops)), dtype=np.int8)
        by_role = {}
        for i, p in enumerate(s['packets']):
            ready = p['generation_tick'] + model.preparation_ticks
            deadline = p['generation_tick'] + p['deadline_duration_ticks']
            for j, op in enumerate(ops):
                matrix[i, j] = (ready <= op.start_tick and model.pdu_bits(p['payload_bytes']) <= op.budget_bits
                                 and model.optimistic_delivery(op.end_tick) <= deadline)
            role = p['packet_id'].split('/')[-1]
            key = p['flow_id'][0] + '/' + role
            by_role.setdefault(key, Counter())['packets'] += 1
            by_role[key]['no_eligible_opportunity'] += int(not matrix[i].any())
        matching = maximum_bipartite_matching(csr_matrix(matrix), perm_type='column')
        maximum = int(np.sum(matching >= 0))
        capacity = dict(generated=len(matrix), calendar_opportunities=len(ops),
            usable_opportunities=int(np.any(matrix, axis=0).sum()),
            packets_with_no_eligible_opportunity=int(np.sum(~matrix.any(axis=1))),
            packets_with_one_eligible_opportunity=int(np.sum(matrix.sum(1) == 1)),
            optimistic_radio_matching_upper_bound=maximum,
            optimistic_on_time_ratio_upper_bound=maximum / len(matrix),
            role_counts={k: dict(v) for k, v in by_role.items()},
            ignores_wireless_failure_and_CQF_contention=True,
            required_successes_for_joint_average_SLA=sum((1 - float(make_contract(e['flow_id'], e['contract']).epsilon)) *
                sum(p['flow_id'] == e['flow_id'] for p in s['packets']) for e in s['contracts']))
        paired = {}
        for left, right in (('B', 'A'), ('C', 'B')):
            paired[left + '_minus_' + right] = {}
            for k in KEYS:
                diffs = [a[k] - b[k] for a, b in zip(finals[left]['paired_tapes'], finals[right]['paired_tapes'])]
                paired[left + '_minus_' + right][k] = dict(mean=float(np.mean(diffs)),
                    min=min(diffs), max=max(diffs), positive=sum(d > 1e-14 for d in diffs),
                    negative=sum(d < -1e-14 for d in diffs), zero=sum(abs(d) <= 1e-14 for d in diffs))
        answer = dict(finals=finals, paired=paired, flow_means=flow_means,
            unchanged_greedy_actions_between_checkpoints=plateau,
            C_B_final_action_differences=sum(x != y for a, b in zip(final_actions['C'], final_actions['B']) for x, y in zip(a, b)),
            gradient_norms=gradients, physical_capacity=capacity, trajectories_reviewed=checked,
            initial_weights_and_400_policy_updates_verified=True,
            time_unavailability_numerator_inherited_not_rebuilt=True,
            new_training=False, new_environment_rollouts=0, G8_original=False,
            seconds=monotonic() - begin)
        write(OUT / 'analysis.json', answer)
        write(OUT / 'decision.json', dict(review_passed=True, B_uniform_primary_benefit=False,
             RL_increment_over_BC_observed=False, physical_scope_limited=True, G8_original=False))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
        names = {'on_time_ratio': 'Deadline success (%)', 'average_excess': 'Mean positive SLA excess (%)',
                 'worst_flow_miss': 'Worst-flow miss (%)', 'time_excess': 'Time unavailability excess (%)'}
        for ax, k in zip(axes.flat, names):
            for arm, color in (('A', '#555555'), ('B', '#2474b5'), ('C', '#e58a21')):
                ax.plot([r['episode'] * 4 for r in analysis['arms'][arm]],
                        [r['mean'][k] * 100 for r in analysis['arms'][arm]],
                        marker='o', color=color, label=arm, linestyle='--' if arm == 'C' else '-')
            ax.axhline(analysis['teacher_reference'][k] * 100, color='#875ca6', linestyle=':', label='Teacher')
            ax.set_title(names[k])
            ax.set_xlabel('Policy optimizer steps')
            ax.grid(alpha=.25)
        axes[0, 0].legend()
        fig.suptitle('Three-arm development pilot: one policy seed, one load, 10 paired evaluation tapes')
        fig.tight_layout()
        fig.savefig(OUT / 'learning_curves.png', dpi=160)
        plt.close(fig)
        table = '\n'.join(f"|{arm}|{finals[arm]['mean']['on_time_ratio']*100:.4f}%|"
            f"{finals[arm]['mean']['average_excess']*100:.4f}%|{finals[arm]['mean']['worst_flow_miss']*100:.4f}%|"
            f"{finals[arm]['mean']['time_excess']*100:.4f}%|{finals[arm]['mean']['satisfied_ratio']*100:.2f}%|" for arm in ('A','B','C'))
        report = f'''# 三臂MVP：结果、物理范围与投入判断

**三臂100轮全部完成；未发现B的一致主要指标收益，也未观察B相对BC的额外业务效果。原G8仍未通过。**

单seed42、单alternating_peer_burst负载，每episode64日历周期、128决策/128生成报文。A/B各12800自身决策；C先12800教师决策，再100静态训练轮。三臂各400政策梯度步、25600样本曝光。学习种子只有一个，10条配对评价tape不能替代独立训练种子。预检额外更新单列，不混入训练。

全部正式执行约{analysis['seconds']:.3f}秒，学生O调用0，SLSQP调用0，无逐状态保护和回滚。教师训练O12800、参考O1280次。保留0/25/50/75/100检查点，主比较为100，没有挑最好checkpoint。

|臂|按时率↑|平均正SLA超额↓|最差流失期率↓|时间可用性超额↓|合同满足比例↑|
|---|---:|---:|---:|---:|---:|
{table}

B相对A：按时率差0；平均正SLA超额增加{paired['B_minus_A']['average_excess']['mean']*100:.4f}个百分点，最差流失期率增加{paired['B_minus_A']['worst_flow_miss']['mean']*100:.4f}个百分点，时间超额下降{-paired['B_minus_A']['time_excess']['mean']*100:.4f}个百分点。这是合同间取舍，不是全面有效或所有指标都无用。最终B/C配对指标相同，greedy行动差{answer['C_B_final_action_differences']}，不把单种子相同称为统计等价或普遍RL不必要。

BC教师训练/开发评价目标准确率为{analysis['C_teacher_fit']['static_train']['target_accuracy']*100:.2f}%/{analysis['C_teacher_fit']['development_teacher_evaluation']['target_accuracy']*100:.2f}%，其拟合并非完全失败；教师参考也没有满足全部合同。各轮实际参数改变、更新计数和最终权重已复核。后续注册检查点的greedy动作变化见analysis.json，不能把动作平台期误称为没有训练。

## 物理容量反例检查

**“中等竞争负载”的初始描述缺乏充分依据。** 本轮冻结负载没有修改或补跑。按公开生成/准备延迟/期限/日历及乐观交付，建立报文—UL机会二分图，最大匹配为{maximum}/{len(matrix)}，即忽略无线失败和下游竞争后的按时率上界{maximum/len(matrix)*100:.2f}%。可用UL机会{capacity['usable_opportunities']}/{len(ops)}，无可服务机会报文{capacity['packets_with_no_eligible_opportunity']}；角色明细见analysis.json。这一检查不读取未来无线结果，也不是新环境实验。

同时满足各流平均SLA至少需{capacity['required_successes_for_joint_average_SLA']:.1f}个及时成功，超过上述上界。因此这是平均SLA联合不可行的开发负载。评价按时率接近容量上界，不适合用来强力否证总体吞吐增量；但各流服务分配及超额差仍是有效的相对观察。

这里只对本轮静态业务建立容量上界，不外推其他负载。原协议仅检查竞争/非零债务/非全成败，未在训练前完成这一容量核查，这是本轮设计限制，不能回溯改名为可行负载。所有结果保留，不按收益重新挑负载。

## 复核及下一步

只读复核{checked}条训练/评价轨迹的全生成分母、逐报文及时/迟到/失败、逐流N/M和主要汇总，全部一致。时间不可用U由原接收器及原逐轨迹可用性核验继承，本次未独立重建全部时间段。原初权重、全部400梯度步的参数链、各checkpoint权重与评价绑定核对通过。

**下一步先做负载的公开机会与容量诊断，暂停新增安全护栏工程。** 若继续三臂方向检验，应先登记一个留有合同容量余量且存在真实竞争的开发业务，确认指标有可改善空间，再运行；不能把本轮负面直接写成VQ机制普遍失败，也不能仅增加episode解释当前平台期。C近B说明本轮未发现RL增量；是否转向学习型调度，仍需更有辨识力的负载或在线变化证据。

![学习曲线](learning_curves.png)
'''
        (OUT / 'RESULTS.md').write_text(report, encoding='utf-8')
        print(dict(finals={k: v['mean'] for k,v in finals.items()}, physical_capacity=capacity,
                   C_B_action_differences=answer['C_B_final_action_differences'], trajectories_reviewed=checked), flush=True)
    except BaseException as exc:
        write(OUT / 'failure.json', dict(error=repr(exc)))
        raise
    finally:
        seal(OUT, frozen)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
