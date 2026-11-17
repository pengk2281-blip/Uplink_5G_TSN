from pathlib import Path
import hashlib
import numpy as np
import torch
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha, Learner, parameter_hash
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_three_arm_mvp_review_v1.run import independent, KEYS
from ..g8_bc_continuation_v1.run import OUT as PARENT, SOURCE, RECHECK, BC, CONFIG, paired, values

OUT = BASE / 'artifacts/g8_bc_continuation_review_v1'


def main():
    assert not OUT.exists()
    parent = read(PARENT / 'delivery_manifest.json')
    verify(parent['bindings'])
    frozen = dict(parent['bindings'])
    for p in (PARENT / 'delivery_manifest.json', *sorted(Path(__file__).parent.glob('*.py'))):
        frozen[p.relative_to(ROOT).as_posix()] = sha(p)
    write(OUT / 'entry.json', dict(bindings=frozen, read_only=True, new_rollouts=0,
        new_gradient_updates=0, new_teacher_queries=0, main_checkpoint=100))
    try:
        c = read(CONFIG)
        analysis = read(PARENT / 'analysis.json')
        assert read(PARENT / 'decision.json')['execution_passed']
        assert analysis['teacher_labels'] == 12800 and analysis['policy_steps'] == 400
        assert analysis['teacher_exposures'] == 25600 and analysis['value_steps'] == 0
        assert read(PARENT / 'development_tapes.json')['training'] == read(SOURCE / 'development_tapes.json')['training']
        assert read(PARENT / 'development_tapes.json')['evaluation'] == read(RECHECK / 'development_tapes.json')
        rng = torch.Generator().manual_seed(c['seed'] + 840400)
        source = torch.load(BC, map_location='cpu', weights_only=True)
        initial = Learner('C', c)
        initial.policy.load_state_dict(source['policy'])
        previous = parameter_hash(initial.policy)
        start = torch.load(PARENT / 'checkpoint0.pt', map_location='cpu', weights_only=True)
        assert all(torch.equal(v, start['policy'][k]) for k,v in source['policy'].items())
        assert not start['optimizer']['state'] and start['value'] is None and start['policy_steps'] == 0
        models = {'BC': initial}
        for ep in (50,100):
            model = Learner('C', c)
            model.policy.load_state_dict(torch.load(PARENT / f'checkpoint{ep}.pt', map_location='cpu', weights_only=True)['policy'])
            models[f'continuedBC{ep}'] = model
        teacher_matches = {name:0 for name in models}
        reference_checks = 0
        for ep in range(1,101):
            record = read(PARENT / 'training' / f'episode{ep}.json')
            update = record['update']
            assert update['before'] == previous and update['after'] != previous
            previous = update['after']
            assert update['policy_steps'] == ep*4 and update['teacher_exposures'] == ep*256
            assert not update['reward_used'] and update['teacher_used'] and update['value_steps'] == 0
            old = read(SOURCE / 'aligned/training' / f'episode{ep}.json')['trajectory']
            for k in ('scenario_id','metrics','actions','packet_outcomes','decisions','full_FLUSH'):
                assert old[k] == record['trajectory'][k]
            independent(record['trajectory'])
            dataset = PARENT / 'data' / f'episode{ep}.npz'
            assert sha(dataset) == record['dataset_hash']
            with np.load(dataset, allow_pickle=False) as npz:
                target = torch.from_numpy(npz['target'])
                data = {k:torch.from_numpy(npz[k]) for k in npz.files if k != 'target'}
            assert len(target) == 128 and target.tolist() == record['teacher_targets']
            assert data['mask'][torch.arange(128),target].all()
            for name, model in models.items():
                with torch.no_grad():
                    teacher_matches[name] += int((model.policy(data).argmax(-1) == target).sum())
            for reference in record['independent_reference']:
                assert reference['target'] == int(target[reference['row']])
                reference_checks += 1
            orders = [torch.randperm(128, generator=rng) for _ in range(2)]
            assert record['permutation_hashes'] == [hashlib.sha256(o.numpy().tobytes()).hexdigest() for o in orders]
            if ep in c['checkpoints']:
                checkpoint = torch.load(PARENT / f'checkpoint{ep}.pt', map_location='cpu', weights_only=True)
                model = Learner('C', c)
                model.policy.load_state_dict(checkpoint['policy'])
                assert parameter_hash(model.policy) == previous
                assert checkpoint['policy_steps'] == ep*4 and checkpoint['teacher_exposures'] == ep*256
                assert torch.equal(checkpoint['rng'],rng.get_state())
                rl = torch.load(SOURCE / 'aligned' / f'checkpoint{ep}.pt', map_location='cpu', weights_only=True)
                assert torch.equal(rl['rng'],checkpoint['rng']) and rl['policy_steps'] == ep*4
                assert all(float(state['step']) == ep*4 for state in checkpoint['optimizer']['state'].values())
        assert reference_checks == analysis['independent_teacher_reference_calls']
        names = ('BC','aligned50','aligned100','continuedBC50','continuedBC100')
        rows, flow_totals, actions, changed = {}, {}, {}, {}
        for name in names:
            folder = RECHECK if name in names[:3] else PARENT
            rows[name], actions[name] = [], []
            flows = {fid:dict(N=0,M=0,U_ticks=0) for fid in ('A0','A1','B0','B1')}
            for i in range(100):
                trace = read(folder / name / f'tape{i}.json')
                assert trace['exact_O_calls'] == 0
                assert trace['scenario_id'] == read(RECHECK / 'BC' / f'tape{i}.json')['scenario_id']
                rows[name].append(values(trace))
                actions[name].append([(a['tick'],a['action']) for a in trace['actions']])
                for f in trace['metrics']['flows']:
                    for k in flows[f['flow']]:
                        flows[f['flow']][k] += f[k]
            flow_totals[name] = flows
            for key in (*KEYS,'business_J'):
                assert abs(float(np.mean([r[key] for r in rows[name]]))-analysis['means'][name][key]) < 1e-14
            assert rows[name] == analysis['paired_values'][name]
        for label, expected in analysis['paired'].items():
            a,b = label.split('_minus_')
            assert paired(rows[a],rows[b]) == expected
            changed[label] = sum(x != y for ta,tb in zip(actions[a],actions[b]) for x,y in zip(ta,tb))
        report = dict(passed=True, training_trajectories_checked=100, evaluation_trajectories_checked=500,
            numerical_states_checked=12800, reference_checks_inherited=reference_checks,
            teacher_fit_on_matched_training_states={k:v/12800 for k,v in teacher_matches.items()},
            flow_totals=flow_totals, paired=analysis['paired'], changed_actions=changed,
            means=analysis['means'], costs_seconds=analysis['costs_seconds'], trial_seconds=analysis['seconds'],
            new_teacher_queries=0, new_gradient_updates=0, new_rollouts=0,
            main_checkpoint=100, G8_original=False, RL_necessity_certified=False)
        write(OUT / 'analysis.json', report)
        write(OUT / 'decision.json', dict(read_only_review_passed=True, G8_original=False,
            equal_policy_update_and_state_budget=True, equal_total_compute_or_supervision=False))
        means, pairs = analysis['means'], analysis['paired']
        table = '\n'.join(f"|{name}|{means[name]['on_time_ratio']*100:.4f}%|{means[name]['average_excess']*100:.4f}%|"
            f"{means[name]['worst_flow_miss']*100:.4f}%|{means[name]['time_excess']*100:.4f}%|"
            f"{means[name]['business_J']*100:.6f}%|{means[name]['satisfied_ratio']*100:.2f}%|" for name in names)
        main = pairs['aligned100_minus_continuedBC100']['business_J']
        diagnostic = pairs['aligned50_minus_continuedBC50']['business_J']
        if main['mean'] < -1e-14:
            interpretation = '主终点RL的J优于等更新量继续BC，支持本固定业务和政策种子的条件性增量。是否所有业务指标同步改善，须同时查看按时率和最差流；它尚不足以证明RL必要性。'
        elif main['mean'] > 1e-14:
            interpretation = '主终点继续BC的J优于等更新量RL。此前RL相对冻结BC的有限增量不能作为RL独立优势；本对照表明继续模仿固定教师即可取得更好的该业务目标表现。它不证明所有负载下RL都不必要。'
        else:
            interpretation = '主终点RL与等更新量继续BC的平均J相同。尚未显示RL独立业务增量；平均相同不构成统计等价，也不排除逐轨迹和其他指标的差别。'
        text = f'''# 等追加公开状态与策略更新的BC对照

**100轮主比较：RL−继续BC的J差为{main['mean']*100:.6f}个百分点。** 100条配对开发轨迹中，RL的J更好{main['negative']}条、更差{main['positive']}条、相同{main['equal']}条。

{interpretation}

|政策|按时率↑|平均正SLA超额↓|最差流失期率↓|时间超额↓|业务J↓|合同满足比例↑|
|---|---:|---:|---:|---:|---:|---:|
{table}

业务J=平均正SLA超额+Class A时间超额。表中最差流指标是每条轨迹内最大流失期率再取100条均值，不是100条中的总体最大值。业务指标都在完整结算后计算。

## 方法与成本

两者从同一BC政策出发、重置空Adam、使用同一4529参数政策和物理动作掩码。继续BC沿用固定H/O教师的无权重交叉熵，100条已有RL训练轨迹强制动作重放，12800个完整公开状态全部标注；每轨迹2轮、64批大小，共400次政策更新、25600次样本曝光。每次随机排列及所有保存检查点的生成器状态与RL一致。BC没有critic更新、奖励或安全求解。

**预算匹配限于公开状态、政策更新和样本曝光。** BC新增12800次教师标注；RL已有12800次在线决策和400次critic更新。BC重放和标注成本单列，不能称总算力或监督信息严格等价。状态分布由RL行为产生，并非BC自身探索形成。

实测阶段秒数：{analysis['costs_seconds']}。正式运行{analysis['seconds']:.3f}秒；教师独立参考复算{reference_checks}次，不增加训练标签或样本曝光。概率logp继承封存记录，中间政策未全部保存，因此只独立重建动作、公开状态路径及结果，未独立重建这些概率。

## 辅助诊断与核验

50轮双方各200追加政策更新，RL−继续BC的J差为{diagnostic['mean']*100:.6f}个百分点；RL更好{diagnostic['negative']}条、更差{diagnostic['positive']}条、相同{diagnostic['equal']}条。50轮仅诊断，不能按本结果改选主终点。

匹配训练状态上的教师分类准确率：{report['teacher_fit_on_matched_training_states']}。这只衡量固定教师模仿，不能单独证明业务改善，也不是独立评价集准确率。

只读核验100条训练重放、500条政策评价、12800个保存数值状态、全部更新链、检查点参数及排列、逐流报文指标与配对差通过；没有新增训练、环境执行或教师查询。逐流总N/M/U、动作差及配对全部明细见analysis.json。

## 对整体研究的意义

这100条评价轨迹此前已用于开发复核，本轮属于开发对照，不作独立校准/确认。单训练种子、单负载，不能作普遍RL必要性或无效结论。**原G8仍未通过。** 暂不增加护栏工程或训练轮数；下一步先据本比较确定是否存在需要跨学习种子验证的RL增量，再独立冻结停止规则与确认集。若主终点没有独立增量，需优先收敛方法主张，而非靠挑选中期最优点维持RL必要性。
'''
        (OUT / 'RESULTS.md').write_text(text, encoding='utf-8')
        print(dict(passed=True, main=main, diagnostic=diagnostic, teacher_fit=report['teacher_fit_on_matched_training_states'], flow_totals=flow_totals),flush=True)
    except BaseException as exc:
        write(OUT / 'failure.json',dict(error=repr(exc)))
        raise
    finally:
        seal(OUT,frozen)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
