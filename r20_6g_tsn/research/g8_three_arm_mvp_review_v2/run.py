from pathlib import Path
from time import monotonic
import numpy as np
import torch
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha, parameter_hash, Learner
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_three_arm_mvp_review_v1.run import independent, KEYS

PARENT = BASE / 'artifacts/g8_three_arm_mvp_v2'
OUT = BASE / 'artifacts/g8_three_arm_mvp_review_v2'


def main():
    assert not OUT.exists()
    manifest = read(PARENT / 'delivery_manifest.json')
    verify(manifest['bindings'])
    frozen = dict(manifest['bindings'])
    for p in (PARENT / 'delivery_manifest.json', Path(__file__), Path(__file__).with_name('__init__.py'),
              BASE / 'research/g8_three_arm_mvp_review_v1/run.py'):
        frozen[p.relative_to(ROOT).as_posix()] = sha(p)
    write(OUT / 'entry.json', dict(bindings=frozen, new_training=False, new_environment_rollouts=0))
    begin = monotonic()
    try:
        source = read(PARENT / 'analysis.json')
        config = read(BASE / 'configs/g8_three_arm_mvp_v2.json')
        finals, flows, actions, plateau = {}, {}, {}, {}
        checked, hashes = 0, []
        for arm in ('A', 'B', 'C'):
            learner = Learner(arm, config)
            previous = parameter_hash(learner.policy)
            hashes.append(previous)
            for ep in range(1, 101):
                row = read(PARENT / arm / 'training' / f'episode{ep}.json')
                u = row['update']
                assert u['before'] == previous and previous != u['after'] and u['policy_steps'] == 4 * ep
                assert u['reward_used'] == (arm != 'C') and u['teacher_used'] == (arm == 'C')
                previous = u['after']
                if arm != 'C':
                    independent(row['trajectory'])
                    assert row['trajectory']['exact_O_calls'] == 0
                    checked += 1
            earlier = None
            plateau[arm] = []
            for position, ep in enumerate(config['checkpoints']):
                cp = torch.load(PARENT / arm / f'checkpoint{ep}.pt', map_location='cpu', weights_only=True)
                assert cp['config'] == config and cp['policy_steps'] == ep * 4
                learner.policy.load_state_dict(cp['policy'])
                assert parameter_hash(learner.policy) == source['arms'][arm][position]['policy_hash']
                if ep == 100:
                    assert parameter_hash(learner.policy) == previous
                values, flow_rows, current = [], [], []
                for tape in range(10):
                    trace = read(PARENT / arm / f'evaluation{ep}/tape{tape}.json')
                    v, f = independent(trace)
                    assert trace['metrics']['generated'] == 104 and trace['exact_O_calls'] == 0
                    values.append(v)
                    flow_rows.append(f)
                    current.append([(a['tick'], a['action']) for a in trace['actions']])
                    checked += 1
                mean = {k: float(np.mean([v[k] for v in values])) for k in KEYS}
                assert all(abs(mean[k] - source['arms'][arm][position]['mean'][k]) < 1e-14 for k in KEYS)
                if earlier is not None:
                    plateau[arm].append(dict(checkpoint=ep, action_changes=sum(x != y for a, b in zip(earlier, current) for x, y in zip(a, b))))
                earlier = current
                if ep == 100:
                    finals[arm] = dict(mean=mean, paired_tapes=values)
                    flows[arm] = {fid: {k: float(np.mean([r[fid][k] for r in flow_rows]))
                        for k in ('generated', 'on_time', 'miss_rate')} for fid in ('A0', 'A1', 'B0', 'B1')}
                    actions[arm] = current
        assert len(set(hashes)) == 1
        for kind, count in (('training', 100), ('evaluation', 10)):
            for i in range(count):
                trace = read(PARENT / 'teacher' / kind / f'{"episode" if kind == "training" else "tape"}{i}.json')
                independent(trace)
                assert trace['exact_O_calls'] == 128 and trace['metrics']['generated'] == 104
                checked += 1
        paired = {}
        for left, right in (('B', 'A'), ('C', 'B')):
            paired[left + '_minus_' + right] = {}
            for k in KEYS:
                delta = [a[k] - b[k] for a, b in zip(finals[left]['paired_tapes'], finals[right]['paired_tapes'])]
                paired[left + '_minus_' + right][k] = dict(mean=float(np.mean(delta)),
                    min=min(delta), max=max(delta), positive=sum(d > 1e-14 for d in delta),
                    negative=sum(d < -1e-14 for d in delta), equal=sum(abs(d) <= 1e-14 for d in delta))
        capacity = read(BASE / 'artifacts/g8_three_arm_mvp_capacity_v2/analysis.json')
        assert capacity['matching_count'] == 104 and capacity['usable_opportunities'] == 128
        b = paired['B_minus_A']
        uniform = (b['on_time_ratio']['mean'] >= -1e-14 and b['satisfied_ratio']['mean'] >= -1e-14
            and all(b[k]['mean'] <= 1e-14 for k in ('average_excess', 'worst_flow_miss', 'time_excess'))
            and any(abs(v['mean']) > 1e-14 for v in b.values()))
        answer = dict(finals=finals, paired=paired, flow_means=flows, capacity=capacity,
            action_changes_between_checkpoints=plateau,
            C_B_final_action_differences=sum(x != y for a, b in zip(actions['C'], actions['B']) for x, y in zip(a, b)),
            B_A_final_action_differences=sum(x != y for a, b in zip(actions['B'], actions['A']) for x, y in zip(a, b)),
            B_aggregate_primary_Pareto_improvement=uniform, trajectories_reviewed=checked,
            initial_weights_and_update_chain_verified=True, development_only=True,
            time_U_numerator_inherited_not_reconstructed=True, G8_original=False,
            new_training=False, new_environment_rollouts=0, seconds=monotonic() - begin)
        write(OUT / 'analysis.json', answer)
        write(OUT / 'decision.json', dict(review_passed=True, B_aggregate_primary_Pareto_improvement=uniform,
            independently_calibrated_or_confirmed=False, G8_original=False))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
        names = {'on_time_ratio': 'Deadline success (%)', 'average_excess': 'Mean positive SLA excess (%)',
                 'worst_flow_miss': 'Worst-flow miss (%)', 'time_excess': 'Time unavailability excess (%)'}
        for ax, k in zip(axes.flat, names):
            for arm, color in (('A', '#555555'), ('B', '#2474b5'), ('C', '#e58a21')):
                ax.plot([r['episode'] * 4 for r in source['arms'][arm]],
                        [r['mean'][k] * 100 for r in source['arms'][arm]],
                        marker='o', color=color, label=arm, linestyle='--' if arm == 'C' else '-')
            ax.axhline(source['teacher_reference'][k] * 100, color='#875ca6', linestyle=':', label='Teacher')
            ax.set_title(names[k])
            ax.set_xlabel('Policy optimizer steps')
            ax.grid(alpha=.25)
        axes[0, 0].legend()
        fig.suptitle('Capacity-admitted three-arm pilot: one seed, one load, 10 paired development tapes')
        fig.tight_layout()
        fig.savefig(OUT / 'learning_curves.png', dpi=160)
        plt.close(fig)
        table = '\n'.join(f"|{arm}|{finals[arm]['mean']['on_time_ratio']*100:.4f}%|"
            f"{finals[arm]['mean']['average_excess']*100:.4f}%|{finals[arm]['mean']['worst_flow_miss']*100:.4f}%|"
            f"{finals[arm]['mean']['time_excess']*100:.4f}%|{finals[arm]['mean']['satisfied_ratio']*100:.2f}%|" for arm in ('A','B','C'))
        report = f'''# 三臂MVP容量修正版：完整结果

**三臂全部完成100轮，采用最终checkpoint100评价；原G8仍未通过。** 本版本基于公开物理容量反例修正业务，v1过载结果原地保留，不以训练收益选择场景。完成本轮后不再调负载补跑找正号。

业务：A0/A1生成相位相差一个日历周期，B0/B1相差两个周期；A1每第四个周期追加peer。每episode64日历周期、128决策、104生成报文。训练前104报文可完整匹配独立UL机会，128机会均可用，平均SLA至少90.4成功的必要条件有余量；这不是无线失败/CQF下充分可行性证明。单学习seed42、10配对开发评价tapes，不宣称跨种子稳定。

A为原物理/合同/H信息PPO，B为完整公开关系表PPO，C为同B输入的静态BC。政策参数4529且初始权重逐位相同；A/B critic3665，C不训练critic。三臂各400政策梯度步及25600样本曝光。A/B各12800自身决策，C12800教师采样决策，100静态训练轮；额外教师参考1280决策单列。正式执行{source['seconds']:.3f}秒，学生O0、SLSQP0，无逐状态保护和回滚。

|臂|按时率↑|平均正SLA超额↓|最差流失期率↓|时间超额↓|合同满足比例↑|
|---|---:|---:|---:|---:|---:|
{table}

B−A绝对百分点差：按时率{b['on_time_ratio']['mean']*100:+.4f}；平均正SLA超额{b['average_excess']['mean']*100:+.4f}；最差流失期率{b['worst_flow_miss']['mean']*100:+.4f}；时间超额{b['time_excess']['mean']*100:+.4f}；合同满足比例{b['satisfied_ratio']['mean']*100:+.4f}。汇总主要指标Pareto改进={uniform}；必须一起解释全部指标，不能只选正向项。

C−B绝对百分点差：按时率{paired['C_minus_B']['on_time_ratio']['mean']*100:+.4f}；平均正超额{paired['C_minus_B']['average_excess']['mean']*100:+.4f}；最差流{paired['C_minus_B']['worst_flow_miss']['mean']*100:+.4f}；时间超额{paired['C_minus_B']['time_excess']['mean']*100:+.4f}。最终B/C共1280决策中的行动差{answer['C_B_final_action_differences']}；B/A行动差{answer['B_A_final_action_differences']}。教师参考主要指标为{source['teacher_reference']}。

BC目标准确率训练{source['C_teacher_fit']['static_train']['target_accuracy']*100:.2f}%、开发教师轨迹{source['C_teacher_fit']['development_teacher_evaluation']['target_accuracy']*100:.2f}%；包含唯一合法idle状态，不等同于竞争状态准确率。教师本身是代理规则而非SLA全局oracle，BC的拟合和教师业务表现都需结合解释。

只读复核{checked}条轨迹，全生成分母、及时/迟到/未交付、逐流N/M与主要汇总一致；原初权重、逐轮真实更新和checkpoint绑定通过。时间不可用U继承原接收器及逐轨迹时间段核验，本次未重建其全部时间段。所有原始packet outcome、配对差与逐流分配见analysis.json及原执行目录。

结果范围：B>A至多支持此信息组合在本负载、种子和预算的收益，不认证VQ单独有效。C近B只能说明本轮未显示RL额外价值，不认证统计等价或普遍不必要。开发评价不充当独立校准/确认；信息、预算、分析原创性仍须满足原G8。

![学习曲线](learning_curves.png)
'''
        (OUT / 'RESULTS.md').write_text(report, encoding='utf-8')
        print(dict(finals={a: r['mean'] for a,r in finals.items()}, paired=paired,
                   C_B_action_differences=answer['C_B_final_action_differences'], trajectories_reviewed=checked), flush=True)
    except BaseException as exc:
        write(OUT / 'failure.json', dict(error=repr(exc)))
        raise
    finally:
        seal(OUT, frozen)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
