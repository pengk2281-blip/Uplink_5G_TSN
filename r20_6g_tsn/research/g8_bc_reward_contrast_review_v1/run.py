from pathlib import Path
from time import monotonic
import numpy as np
import torch
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha, parameter_hash
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_three_arm_mvp_review_v1.run import independent, KEYS
from ..g8_bc_reward_contrast_v1.core import OUT as PARENT, CONFIG, Learner

OUT = BASE / 'artifacts/g8_bc_reward_contrast_review_v1'


def main():
    assert not OUT.exists()
    manifest = read(PARENT / 'delivery_manifest.json')
    verify(manifest['bindings'])
    frozen = dict(manifest['bindings'])
    for p in (PARENT / 'delivery_manifest.json', Path(__file__), Path(__file__).with_name('__init__.py'),
              BASE / 'research/g8_three_arm_mvp_review_v1/run.py'):
        frozen[p.relative_to(ROOT).as_posix()] = sha(p)
    write(OUT / 'entry.json', dict(bindings=frozen, new_training=False, environment_replays=0))
    begin = monotonic()
    try:
        config, source = read(CONFIG), read(PARENT / 'analysis.json')
        refs, ref_actions = [], []
        for i in range(10):
            trace = read(PARENT / 'BC_reference/evaluation0' / f'tape{i}.json')
            value, _ = independent(trace)
            value['business_J'] = value['average_excess'] + value['time_excess']
            refs.append(value)
            ref_actions.append([(a['tick'], a['action']) for a in trace['actions']])
        means = {'BC': {k: float(np.mean([r[k] for r in refs])) for k in (*KEYS, 'business_J')}}
        result_rows, all_values, all_actions = {}, {}, {}
        reviewed, maximum_error = 10, 0.
        for name in ('original', 'aligned'):
            learner = Learner(name, config)
            previous = parameter_hash(learner.policy)
            for episode in range(1, 101):
                row = read(PARENT / name / 'training' / f'episode{episode}.json')
                independent(row['trajectory'])
                update = row['update']
                assert update['before'] == previous and update['after'] != previous
                assert update['policy_steps'] == update['value_steps'] == episode * 4
                assert update['teacher_exposures'] == 0 and update['teacher_used'] is False
                assert row['trajectory']['exact_O_calls'] == 0
                previous = update['after']
                if name == 'aligned':
                    diag = update['signal_diagnostics']
                    phi = np.asarray(diag['potentials'])
                    assert len(phi) == 129
                    scalar = row['trajectory']['metrics']['average_excess'] + row['trajectory']['metrics']['time_excess']
                    assert abs(phi[-1] + scalar) < 1e-14
                    rewards = config['gamma'] * phi[1:] - phi[:-1]
                    discounted = float(config['gamma'] ** np.arange(128) @ rewards)
                    expected = -config['gamma'] ** 128 * scalar - phi[0]
                    err = abs(discounted - expected)
                    maximum_error = max(maximum_error, err)
                    assert err <= 1e-12 and abs(discounted - diag['discounted_return']) <= 1e-12
                reviewed += 1
            result_rows[name], all_values[name], all_actions[name] = [], {}, {}
            for position, ep in enumerate(config['checkpoints']):
                checkpoint = torch.load(PARENT / name / f'checkpoint{ep}.pt', map_location='cpu', weights_only=True)
                learner.policy.load_state_dict(checkpoint['policy'])
                assert checkpoint['reward_mode'] == name and checkpoint['config'] == config
                assert checkpoint['policy_steps'] == checkpoint['value_steps'] == ep * 4
                assert parameter_hash(learner.policy) == source['curves'][name][position]['policy_hash']
                if ep == 100:
                    assert parameter_hash(learner.policy) == previous
                vals, acts = [], []
                for i in range(10):
                    trace = read(PARENT / name / f'evaluation{ep}/tape{i}.json')
                    v, _ = independent(trace)
                    v['business_J'] = v['average_excess'] + v['time_excess']
                    vals.append(v)
                    acts.append([(a['tick'], a['action']) for a in trace['actions']])
                    assert trace['exact_O_calls'] == 0
                    reviewed += 1
                mean = {k: float(np.mean([v[k] for v in vals])) for k in (*KEYS, 'business_J')}
                assert all(abs(mean[k] - source['curves'][name][position]['mean'][k]) < 1e-14 for k in mean)
                changes = sum(x != y for a, b in zip(acts, ref_actions) for x, y in zip(a, b))
                result_rows[name].append(dict(checkpoint=ep, mean=mean, actions_different_from_BC=changes))
                all_values[name][ep], all_actions[name][ep] = vals, acts
                if ep == 100:
                    means[name] = mean
        pairs = {}
        for left, right in (('aligned', 'original'), ('aligned', 'BC'), ('original', 'BC')):
            a = all_values[left][100]
            b = refs if right == 'BC' else all_values[right][100]
            pairs[left + '_minus_' + right] = {k: dict(mean=float(np.mean([x[k] - y[k] for x,y in zip(a,b)])),
                positive=sum(x[k] - y[k] > 1e-14 for x,y in zip(a,b)),
                negative=sum(x[k] - y[k] < -1e-14 for x,y in zip(a,b)),
                equal=sum(abs(x[k] - y[k]) <= 1e-14 for x,y in zip(a,b))) for k in (*KEYS, 'business_J')}
        regressions = []
        for i in range(10):
            earlier = read(PARENT / 'aligned/evaluation50' / f'tape{i}.json')
            later = read(PARENT / 'aligned/evaluation100' / f'tape{i}.json')
            if earlier['metrics'] != later['metrics']:
                diffs = [dict(index=j, tick=a['tick'], before=a['action'], after=b['action'])
                    for j,(a,b) in enumerate(zip(earlier['actions'], later['actions'])) if a['action'] != b['action']]
                outcomes = []
                latter = {p['packet_id']: p for p in later['packet_outcomes']}
                for p in earlier['packet_outcomes']:
                    q = latter[p['packet_id']]
                    if p['on_time'] != q['on_time']:
                        outcomes.append(dict(packet=p['packet_id'], flow=p['flow'],
                            before_on_time=p['on_time'], after_on_time=q['on_time']))
                regressions.append(dict(tape=i, action_differences=diffs, changed_packet_outcomes=outcomes,
                    business_J_before=earlier['metrics']['average_excess'] + earlier['metrics']['time_excess'],
                    business_J_after=later['metrics']['average_excess'] + later['metrics']['time_excess']))
        analysis = dict(final_means=means, paired=pairs, checkpoints=result_rows,
            aligned_50_to_100_changes=regressions, trajectories_reviewed=reviewed,
            all_100_aligned_reward_identities_verified=True, maximum_discount_identity_error=maximum_error,
            same_source_and_actual_update_chain_verified=True,
            final_aligned_BC_primary_metric_difference=means['aligned']['business_J'] - means['BC']['business_J'],
            final_BC_action_differences=result_rows['aligned'][-1]['actions_different_from_BC'],
            time_U_inherited_not_reconstructed=True, new_training=False, environment_replays=0,
            independent_calibration=False, G8_original=False, seconds=monotonic() - begin)
        write(OUT / 'analysis.json', analysis)
        write(OUT / 'decision.json', dict(review_passed=True, final_aligned_BC_gain=False,
              transient_gain_not_used_for_checkpoint_selection=True, G8_original=False))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2,2,figsize=(10,6.4))
        names = {'business_J':'Business J (%)', 'on_time_ratio':'Deadline success (%)',
                 'worst_flow_miss':'Worst-flow miss (%)','time_excess':'Time excess (%)'}
        for ax,k in zip(axes.flat,names):
            for name,color in (('original','#d16b39'),('aligned','#2474b5')):
                ax.plot([r['checkpoint']*4 for r in result_rows[name]],
                        [100*r['mean'][k] for r in result_rows[name]], marker='o',color=color,label=name)
            ax.axhline(means['BC'][k]*100,linestyle=':',color='#555555',label='frozen BC')
            ax.set_title(names[k]);ax.set_xlabel('Additional policy optimizer steps');ax.grid(alpha=.25)
        axes[0,0].legend()
        fig.suptitle('Same BC start: reward-only PPO contrast, one seed, 10 new development tapes')
        fig.tight_layout();fig.savefig(OUT/'learning_curves.png',dpi=160);plt.close(fig)
        table = '\n'.join(f"|{name}|{m['on_time_ratio']*100:.4f}%|{m['average_excess']*100:.4f}%|"
            f"{m['worst_flow_miss']*100:.4f}%|{m['time_excess']*100:.4f}%|{m['satisfied_ratio']*100:.2f}%|" for name,m in means.items())
        report = f'''# 同BC起点奖励诊断：最终结果与短暂改善

**两臂各100轮完成并复核通过。目标对齐相对原奖励减少退化，但最终没有超越冻结BC，原G8仍未通过。** 单seed42、相同容量核查负载，100个新开发训练tapes、10个新开发评价tapes；不与上一轮旧tapes均值直接比较。各400额外policy和critic更新，12800自身决策，无新教师/O标签、SLSQP或逐状态保护。

两臂从相同BC policy起点，空Adam及相同critic；同信号时两种实现的参数和Adam逐位相同，因此实现差异未混入奖励对照。正式执行{source['seconds']:.3f}秒。BC参考没有额外更新，不能据此认证RL优于等预算继续BC。

|方法|按时率↑|平均正SLA超额↓|最差流失期率↓|时间超额↓|合同满足比例↑|
|---|---:|---:|---:|---:|---:|
{table}

原奖励最终平均超额比BC增加{(means['original']['average_excess']-means['BC']['average_excess'])*100:.4f}个百分点；aligned比original降低{(means['original']['average_excess']-means['aligned']['average_excess'])*100:.4f}个百分点。aligned最终各主要指标与BC参考相同，贪婪行动差{analysis['final_BC_action_differences']}。奖励不等价已由旧轨迹核查确认，但纠正目标没有产生最终新增业务收益，不能把错配说成唯一原因。

aligned在25和50轮J为0.1875%，相对初始/冻结BC0.3125%短暂降低40%；75和100轮恢复0.3125%。原奖励在50轮也有小幅改善，最终却退化。保留所有检查点，仍按事先冻结100轮作主比较，不选择最好点替代验收。

50→100的配对动作及报文改变见analysis.json，共{len(regressions)}条tape指标发生变化。这些是已存开发轨迹上的定位，不是新独立证明。下一步应优先分析这些改变及actor/critic更新方向，若登记早停或保持规则，需在独立开发校准数据选定后再验证；不要事后把25/50轮改称正式通过，也不增加轮数寻找新收益。

只读复核{reviewed}条训练/评价轨迹、逐报文分母及逐流N/M、全部更新链与checkpoint绑定；100条aligned奖励的折扣望远镜恒等式及终点J全部核对，最大误差{maximum_error:.3e}。时间U继承原接收器和逐轨迹时间段核验，本次未另重建。开发评价不称独立校准/确认，不直接证明RL必要性或原G8。

![学习曲线](learning_curves.png)
'''
        (OUT/'RESULTS.md').write_text(report,encoding='utf-8')
        print(dict(final_means=means, paired=pairs, final_BC_action_differences=analysis['final_BC_action_differences'],
              changes=regressions, reviewed=reviewed),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:
        seal(OUT,frozen)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
