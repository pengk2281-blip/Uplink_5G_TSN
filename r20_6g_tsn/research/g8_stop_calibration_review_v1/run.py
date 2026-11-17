from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_three_arm_mvp_review_v1.run import independent, KEYS
from ...structured_rl.contracts import make_contract

PARENT = BASE / 'artifacts/g8_stop_calibration_v1'
OUT = BASE / 'artifacts/g8_stop_calibration_review_v1'


def tape_digest(tape):
    fields = ('contracts','packets','private_TB_outcomes','horizon_ticks')
    return hashlib.sha256(json.dumps({k:tape[k] for k in fields},sort_keys=True).encode()).hexdigest()


def independently_compute(trace):
    horizon = trace['metrics']['accounting_tick']
    loss = F(0)
    flow_summary = trace['metrics']['flows']
    time_flows = [r for r in flow_summary if r['traffic_class'] == 'A']
    for r in flow_summary:
        c = make_contract(r['flow'], r['traffic_class'])
        pp = [p for p in trace['packet_outcomes'] if p['flow'] == r['flow']]
        timely = sum(p['delivery'] is not None and p['delivery'] <= p['deadline'] for p in pp)
        shortfall = F(len(pp)-timely, len(pp)) - c.epsilon
        if shortfall > 0:
            loss += shortfall/len(flow_summary)
        if c.has_time:
            time_shortfall = F(r['U_ticks'])/horizon - c.eta
            if time_shortfall > 0:
                loss += time_shortfall/len(time_flows)
    return loss


def find_minimum(scores):
    # Enumerate all exact minima, then apply the chronological tie rule.
    minimum = min(scores.values())
    return min(k for k,v in scores.items() if v == minimum)


def main():
    assert not OUT.exists()
    parent = read(PARENT / 'delivery_manifest.json')
    verify(parent['bindings'])
    frozen = dict(parent['bindings'])
    for p in (PARENT / 'delivery_manifest.json', *sorted(Path(__file__).parent.glob('*.py'))):
        frozen[p.relative_to(ROOT).as_posix()] = sha(p)
    write(OUT / 'entry.json',dict(bindings=frozen,new_training=False,new_environment_executions=0,
        new_teacher_queries=0,independent_selection_arithmetic=True))
    try:
        entry, answer = read(PARENT / 'entry.json'), read(PARENT / 'analysis.json')
        config = entry['config']
        episodes = config['candidate_episodes']
        tapes = read(PARENT / 'calibration_tapes.json')
        partition = read(PARENT / 'partition_check.json')
        digests = [tape_digest(t) for t in tapes]
        assert digests == partition['new_content_hashes'] and len(set(digests)) == 100
        legacy = read(BASE / 'artifacts/g8_bc_reward_contrast_v1/development_tapes.json')
        old = legacy['training']+legacy['evaluation']+read(BASE / 'artifacts/g8_bc_continuation_v1/development_tapes.json')['evaluation']
        assert not set(digests).intersection(tape_digest(t) for t in old)
        assert all(t['id'].startswith('calibration/') and t['horizon_ticks']==1966080 for t in tapes)
        assert not config['new_training'] and config['confirmation_generated'] is False
        assert answer['new_policy_updates']==0 and answer['new_teacher_queries']==0
        exact, means, total = {}, {}, 0
        flow_totals, traces = {}, {}
        for name,source in entry['model_sources'].items():
            assert sha(ROOT / source['path']) == source['sha256']
            exact[name], rows, traces[name] = [], [], []
            totals = {fid:dict(N=0,M=0,U_ticks=0) for fid in ('A0','A1','B0','B1')}
            for i,tape in enumerate(tapes):
                trace = read(PARENT / name / f'tape{i}.json')
                assert trace['scenario_id'] == tape['id'] and trace['exact_O_calls']==0
                values, _ = independent(trace)
                j = independently_compute(trace)
                expected = answer['exact_J'][name][i]
                assert j == F(expected['numerator'],expected['denominator'])
                assert abs(float(j)-expected['decimal'])<1e-14
                values['business_J'] = float(j)
                exact[name].append(j)
                rows.append(values)
                traces[name].append(trace)
                total += 1
                assert {p['packet_id'] for p in tape['packets']} == {p['packet_id'] for p in trace['packet_outcomes']}
                for f in trace['metrics']['flows']:
                    for key in totals[f['flow']]:
                        totals[f['flow']][key] += f[key]
            means[name] = {key:float(np.mean([v[key] for v in rows])) for key in (*KEYS,'business_J')}
            assert all(abs(means[name][k]-answer['means'][name][k])<1e-14 for k in means[name])
            flow_totals[name] = totals
        assert total == answer['environment_executions'] == 900
        for folder in ('g8_bc_reward_contrast_v1/aligned','g8_bc_continuation_v1'):
            baseline = torch.load(BASE / 'artifacts' / folder / 'checkpoint0.pt',map_location='cpu',weights_only=True)
            bc = torch.load(ROOT / entry['model_sources']['common0']['path'],map_location='cpu',weights_only=True)
            assert all(torch.equal(v,baseline['policy'][k]) for k,v in bc['policy'].items())
        pooled = {}
        for ep in episodes:
            a = exact['common0' if ep==0 else f'RL{ep}']
            b = exact['common0' if ep==0 else f'BC{ep}']
            pooled[ep] = sum((x+y for x,y in zip(a,b)),F(0))/200
            reference = answer['pooled_scores'][str(ep)]
            assert pooled[ep] == F(reference['numerator'],reference['denominator'])
        selected = find_minimum(pooled)
        halves = {}
        for start,end in config['split_diagnostic']:
            scores = {}
            for ep in episodes:
                a = exact['common0' if ep==0 else f'RL{ep}'][start:end]
                b = exact['common0' if ep==0 else f'BC{ep}'][start:end]
                scores[ep] = sum(a+b,F(0))/(2*(end-start))
            halves[f'{start}:{end}'] = find_minimum(scores)
        assert halves == answer['split_selected_episodes']
        assert selected == answer['selected_common_episode']
        stop = read(PARENT / 'frozen_stop.json')
        assert stop['episode']==selected and stop['additional_policy_updates']==selected*4
        assert stop['additional_states']==selected*128 and stop['sample_exposures']==selected*256
        own = {}
        for arm in ('RL','BC'):
            own[arm] = find_minimum({ep:sum(exact['common0' if ep==0 else f'{arm}{ep}'],F(0))/100 for ep in episodes})
        assert own == answer['own_minimum_episodes']
        paired_to_start, sparse = {}, {}
        for name, rr in exact.items():
            deltas = [a-b for a,b in zip(rr,exact['common0'])]
            paired_to_start[name] = dict(mean_J_delta=float(sum(deltas,F(0))/100),
                better=sum(d<0 for d in deltas),worse=sum(d>0 for d in deltas),equal=sum(d==0 for d in deltas),
                average_excess_delta=means[name]['average_excess']-means['common0']['average_excess'],
                time_excess_delta=means[name]['time_excess']-means['common0']['time_excess'])
            sparse[name] = []
            for i,d in enumerate(deltas):
                if d == 0:
                    continue
                current, base = traces[name][i],traces['common0'][i]
                avg = current['metrics']['average_excess']-base['metrics']['average_excess']
                time = current['metrics']['time_excess']-base['metrics']['time_excess']
                assert abs(float(d)-avg-time)<1e-14
                before = {r['flow']:r for r in base['metrics']['flows']}
                sparse[name].append(dict(tape=i,exact_J_delta=dict(numerator=d.numerator,denominator=d.denominator),
                    average_excess_delta=avg,time_excess_delta=time,flows=[dict(flow=r['flow'],
                        M_delta=r['M']-before[r['flow']]['M'],U_ticks_delta=r['U_ticks']-before[r['flow']]['U_ticks'])
                        for r in current['metrics']['flows']]))
        write(OUT / 'sparse_J_differences.json',sparse)
        write(OUT / 'analysis.json',dict(passed=True,environment_traces_checked=total,
            new_environment_executions=0,new_training=False,new_teacher_queries=0,
            selected_common_episode=selected,split_selected_episodes=halves,own_minimum_episodes=own,
            exact_pooled_scores=answer['pooled_scores'],means=means,flow_totals=flow_totals,
            paired_to_frozen_start=paired_to_start,
            current_policy_seed_only=True,confirmation_data_access=False,G8_original=False))
        write(OUT / 'decision.json',dict(read_only_review_passed=True,stop_rule_frozen=True,
            selected_common_episode=selected,stability_or_RL_necessity_certified=False,G8_original=False))
        table = '\n'.join(f"|{ep}|{ep*4}|{means['common0' if ep==0 else f'RL{ep}']['business_J']*100:.6f}%|"
            f"{means['common0' if ep==0 else f'BC{ep}']['business_J']*100:.6f}%|{float(pooled[ep])*100:.6f}%|" for ep in episodes)
        if selected==0:
            explanation = '全样本选择0个追加轮次，即保留此前已完成100轮训练的BC起点，本次共同停止准则未支持追加训练。两臂各自最优也同时为0，因此不是共同选择规则偏向某臂造成。这个新样本观察不证明所有学习种子、负载或未登记轮数都不会改善。' if own['RL']==own['BC']==0 else '全样本选择0个追加轮次，即保留已训练BC起点。两臂各自最优可能不同，需同时报告共同预算与单独调优的取舍。'
        else:
            explanation = f'全样本选择{selected}轮，共同追加{selected*4}次策略更新。这个选择是当前固定政策种子上的校准结果，不能解释成普遍最优收敛成本，也不修改此前100轮开发主终点。'
        stability = ('前后半集选择相同，但这不是跨训练种子稳定性证明。' if len(set(halves.values()))==1 else
                     '前后半集选择不一致，说明当前停止点对校准样本存在敏感性。仍按全样本规则冻结，不能声称停止轮数已经稳定。')
        ep_rl = 'common0' if selected==0 else f'RL{selected}'
        ep_bc = 'common0' if selected==0 else f'BC{selected}'
        selected_table = '\n'.join(f"|{name}|{means[name]['on_time_ratio']*100:.4f}%|{means[name]['average_excess']*100:.6f}%|"
            f"{means[name]['worst_flow_miss']*100:.4f}%|{means[name]['time_excess']*100:.6f}%|"
            f"{means[name]['satisfied_ratio']*100:.2f}%|" for name in dict.fromkeys((ep_rl,ep_bc)))
        case50 = paired_to_start['RL50']
        text = f'''# 共同停止轮数的隔离校准及只读复核

**已冻结共同停止点：{selected}轮，追加{selected*4}次策略更新。原G8仍未通过。**

{explanation}

预先冻结0/25/50/75/100候选、两臂对称的合并平均J最小准则、有理数平局规则及100条新轨迹。新环境种子2026101402和新phase，不增加训练或教师查询。基线执行100条、另外8个政策各100条，共900次完整结算，实测{answer['seconds']:.3f}秒。所有政策保持，已有源文件及权重绑定通过。

|共同轮数|每臂追加政策更新|RL业务J↓|继续BC业务J↓|合并平均J↓|
|---|---:|---:|---:|---:|
{table}

J=平均正SLA超额+Class A时间超额。本规则选择两臂平均J，并非选择RL−BC差最大；允许不训练。它是为了冻结共同预算而设定的对称规则，并非唯一合理或理论最优的停止策略。其结果只用于未来停止决定，不授予部署或安全认证。

## 校准点的业务权衡

|政策|按时成功率↑|平均正SLA超额↓|最差流失期率↓|时间超额↓|合同满足比例↑|
|---|---:|---:|---:|---:|---:|
{selected_table}

选中点的配对J差与计数：{answer['selected_calibration_comparison']}。这些数据参与了选点，因此不能用该差证明独立方法收益。最差流指标先取每条轨迹内最大，再取100条均值。

RL50相对冻结BC起点的配对诊断：{case50}。平均正超额与时间超额的变化应合并解释，不能仅凭按时率或最差流下降推断J改善。全部非零J差的轨迹编号、精确差值及逐流失期/不可用时间变化见sparse_J_differences.json。

## 选择敏感性与研究意义

前/后50条选择：{halves}。{stability} 两臂各自最低J轮数：{own}；各臂单独调优可能使用不同预算，因此不把那些点作为等预算增量证明。

本轮完成的是停止规则的校准。900条执行的报文N/M、指标、精确J、合并值、平局、两个半集和固定停止预算均通过单独只读核验。该复核没有新增环境执行、训练或教师查询。新轨迹内容与已登记的210条训练/开发轨迹无重复；确认轨迹未生成或读取，旧G8认证集未访问。

**独立性限于新校准轨迹分区；学习政策仍只有seed42。** 候选模型及规则设计参考了此前开发结果，不能把此阶段当成独立确认；校准后这些数据永久退出确认用途。本次结果不认证纯VQ增量、RL必要性或分析原创性。

下一步若继续做方法稳定性验证，须先固定新的继续学习随机种子、完全隔离的确认轨迹、共同停止{selected}轮及评价解释。确认时不挑检查点，不以J一项掩盖按时率/最差流/时间权衡。若停止选择或RL−BC方向不能跨种子重复，应收敛方法收益主张，不增加训练预算寻找正号。

若共同停止为0，按该预算改变继续学习随机种子仍得到同一个已有BC政策，无法开展有意义的学习稳定性比较。因此不自动启动原拟的非零训练确认；先核查跨轨迹的阈值与时间事件、明确是否仍有可验证的独立方法增量，再决定研究范围。

冻结政策规则见../g8_stop_calibration_v1/frozen_stop.json；完整候选、逐流及配对数据见本目录analysis.json及原执行analysis.json。
'''
        (OUT / 'RESULTS.md').write_text(text,encoding='utf-8')
        fig, axes = plt.subplots(1,2,figsize=(10,3.9),constrained_layout=True)
        for ax,key,label in ((axes[0],'business_J','Business J (%)'),(axes[1],'worst_flow_miss','Mean worst-flow miss rate (%)')):
            for arm,color in (('RL','#2068ac'),('BC','#e28b26')):
                yy = [means['common0' if ep==0 else f'{arm}{ep}'][key]*100 for ep in episodes]
                ax.plot(episodes,yy,'o-',label=arm,color=color)
            ax.axvline(selected,color='#555555',linestyle=':',label=f'Common stop: {selected}')
            ax.set_xlabel('Additional training episodes')
            ax.set_ylabel(label)
            ax.set_xticks(episodes)
            ax.grid(alpha=.2)
        axes[0].plot(episodes,[float(pooled[ep])*100 for ep in episodes],'s--',color='#279667',label='Pooled J')
        axes[0].legend(fontsize=8)
        axes[1].legend(fontsize=8)
        fig.suptitle('Fresh stopping calibration | fixed learning seed 42 | 100 paired tapes',fontsize=11)
        fig.savefig(OUT / 'calibration_curves.png',dpi=180)
        plt.close(fig)
        print(dict(review_passed=True,selected_common_episode=selected,halves=halves,own=own,means=means),flush=True)
    except BaseException as exc:
        write(OUT / 'failure.json',dict(error=repr(exc)))
        raise
    finally:
        seal(OUT,frozen)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
