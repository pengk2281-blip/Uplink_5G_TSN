"""Post-experiment evidence synthesis; no policy search or environment executions."""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

from .finalize import OUT as DELIVERY
from .run import OUT as SOURCE, LOAD_PRE, trace, baseline_trace
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha
from ..g8_three_arm_mvp_v1.run import seal, verify
from ..g8_load_drift_v1.runtime import scenario
from ..g8_public_contract_rule_v1 import run as ec
from ..g8_legal_choice_review_v1.run import from_packets

OUT = BASE/'artifacts/g8_causal_planning_interpretation_v1'
REPORT = BASE/'docs/G8_RL_VALUE_SYNTHESIS_20261015.md'


def main():
    assert not OUT.exists() and not REPORT.exists()
    manifest = read(DELIVERY/'delivery_manifest.json')
    verify(manifest['bindings'])
    inputs = (DELIVERY/'delivery_manifest.json', SOURCE/'analysis.json',
              SOURCE/'planning_and_fallbacks.json', LOAD_PRE/'tapes.json',
              ec.DRIFT/'private_tapes.json', Path(__file__),
              BASE/'research/g8_load_drift_v1/runtime.py',
              BASE/'artifacts/g8_planning_value_delivery_v1/research_summary.json')
    frozen = {p.relative_to(ROOT).as_posix(): sha(p) for p in inputs}
    write(OUT/'entry.json', dict(bindings=frozen, posthoc_diagnostic=True,
                               new_environment_executions=0, training=False))
    try:
        phases = Counter(); statuses = Counter(); reasons = Counter()
        ready = []; unresolved = []; differences = []
        metric_keys = ('business_J', 'average_excess', 'time_excess',
                       'worst_flow_miss', 'on_time_ratio', 'satisfied_ratio')
        for i in range(40):
            tr = trace('causal_joint12', i); old = baseline_trace('recent', i)
            pth = SOURCE/'runs/causal_joint12'/f'tape{i}.json'
            frozen[pth.relative_to(ROOT).as_posix()] = sha(pth)
            for p in tr['planning_records']:
                result = p['joint']; status = result['status']
                phases[p['decision']-tr['intervention_start'], status] += 1
                statuses[status] += 1
                if p['status'] == 'joint_ready':
                    assert result['candidate_exact_joint']
                    ready.append(dict(index=i, decision=p['decision'], tick=p['tick'],
                                      candidate_time_gain=result['candidate_time_gain']))
                if status.startswith('unknown'):
                    unresolved.append(dict(index=i, decision=p['decision'], status=status,
                                           solver_status=result.get('solver_status'),
                                           message=result.get('message')))
            reasons.update(r['selection_reason'] for r in tr['actions'] if r['intervention'])
            a = from_packets(tr['packet_outcomes'], tr['metrics'])
            b = from_packets(old['packet_outcomes'], old['metrics'])
            diff = {k: dict(baseline=str(b[k]), candidate=str(a[k]))
                    for k in metric_keys if a[k] != b[k]}
            if diff: differences.append(dict(index=i, metrics=diff))
        assert sum(statuses.values()) == 120 and len(ready) == 9
        assert reasons == Counter(no_verified_plan=444, planned=36)
        assert all(q['decision'] == 72 for q in ready)
        assert [q['index'] for q in differences] == [30, 38]
        # Compare generation metadata only. No future decode is consulted.
        bundles = read(ec.DRIFT/'private_tapes.json'); tapes = read(LOAD_PRE/'tapes.json')
        arrival_checks = []
        for i, (bundle, tape) in enumerate(zip(bundles, tapes)):
            base = bundle['worlds']['1/10']
            assert scenario(base) == tape
            static = scenario(base, static=True)
            def rows(ss):
                return {(p['packet_id'], p['flow_id'], p['generation_tick'],
                         p['deadline_duration_ticks'], p['payload_bytes']) for p in ss['packets']}
            a, b = rows(tape), rows(static)
            first = min(q[2] for q in a ^ b)
            assert {q for q in a if q[2] < first} == {q for q in b if q[2] < first}
            root = trace('causal_joint12', i)['planning_records'][0]['tick']
            assert root < first and first == 34*30720
            arrival_checks.append(dict(index=i, first_different_generation_tick=first,
                                       audit_root_tick=root, same_metadata_before_first=True))
        facts = dict(status_counts=dict(statuses),
                     status_by_refresh_offset=[dict(offset=k[0], status=k[1], count=v)
                                               for k,v in sorted(phases.items())],
                     ready_plans=ready, unresolved_plans=unresolved,
                     execution_selection_counts=dict(reasons),
                     full_business_differences=differences, arrival_checks=arrival_checks,
                     new_environment_executions=0, training=False, G8_original=False)
        write(OUT/'facts.json', facts)
        analysis = read(SOURCE/'analysis.json')
        rows = []
        baseline = analysis['vs_recent']['causal_joint12']['all']
        rows.append('|近期规则8机会|'+'|'.join(f"{baseline[k]['baseline_mean']*100:.6f}" for k in metric_keys)+'|')
        for method,label in (('causal_EDF12','因果EDF12'),('causal_joint12','因果联合规划12')):
            z = analysis['vs_recent'][method]['all']
            rows.append('|'+label+'|'+'|'.join(f"{z[k]['candidate_mean']*100:.6f}" for k in metric_keys)+'|')
        table = '\n'.join(rows)
        gain = float(F(ready[0]['candidate_time_gain']))*100
        doc = f'''# RL研究价值：长期联合空间与因果执行之间的差距

2026-10-15。**同一负载漂移机制的规划与完整执行检验已收尾，当前没有新增RL独立优势证据，不启动RL训练。** 原G8及连续安全纠错仍未通过。本报告是对冻结结果的事后解释，不是新实验协议；未增加环境执行、训练或认证集访问。

## 已经得到什么

上一阶段在共同12机会终点评价，40个旧开发根中有27个精确联合见证，其余13个有严格不能改善时间的有限模型证书。正例的时间超额改善约0.001964–0.001969个百分点。**这推翻了“这些根上所有时间—合同交换都不可避免”的过强判断，但仅适用于含离线未来生成信息的有限模型。** 它不是整段业务收益，更不是RL贡献。

本轮固定同40坐标和负载，只用过去到达、发送和ACK信息。两种新规则分别完整执行40条64ms轨迹，均只在32ms公开审计起点之后的12次上行机会干预，第0/4/8机会刷新，其他时刻沿用近期规则。基准40条旧轨迹复用；另有2次禁用包装核对和4次固定重放，共86次新增完整执行，零失败。该实验检验一个明确的局部滚动实现，并非全64ms最优控制。

## 完整会话结果

以下均为百分比，J为平均合同超额与时间超额之和；各列方向见箭头。

|方法|J↓|平均合同超额↓|时间超额↓|最差流失期率↓|按时率↑|合同满足率↑|
|---|---:|---:|---:|---:|---:|---:|
{table}

**因果联合规划的时间超额、按时率和合同满足率均与基准相同，平均合同超额和最差流指标变差。** 总体与预先固定的前/后20坐标都未通过联合判据。坐标30的最差流失期率由2/15升至1/6；坐标38的平均合同超额由0升至1/160，J相应增加。其他坐标这六项最终指标均相同。动作、报文归属或重传次数仍可能变化，不应把指标相同写成轨迹完全相同。

因果EDF12降低时间超额约0.031613个百分点，但平均合同超额、最差流和按时率变差，仍是业务指标交换。后32ms结果也未通过联合标准，因此完整结果的负号不能只解释为“漂移前损失无法追回”。

## 为什么局部正号尚未兑现

**第一，两个信息条件不同。** 所有40坐标中，漂移场景与“始终半负载”场景的生成元数据在34ms以前完全相同，首个差异到达发生于34ms。原选根为32.250260ms。控制器未得到新负载参数，仅凭这些到达历史不能提前确认已切换。离线未来参照则知道后续到达；32ms公开审计起点本身不应冒充普适变化检测器。这是信息下界，不排除基于先验的稳健决策，也不证明任何RL都不可能改善。

**第二，预测模型中可验证的联合计划很少且出现较晚。** 120次刷新中，74次有精确无严格时间改善证书，18次只能证改善上界极小，9次有精确联合见证，另19次保持未知。9个见证均在36.250260ms出现，条件预测时间收益约{gain:.6f}个百分点；不能把这些不同起点、不同信息和不同参照的收益直接与上一轮27个根相减归因。

19次未知中，18次为浮点候选未通过有理约束核对；1次是坐标19最后刷新，数值LP报告不可行。由于参考政策本身提供可行点，这个数值报告不能当作数学不可行证明，也不是本轮超时停止。固定控制器正确回退，未事后放宽约束或替换政策。要改变这些求解器行为，须作为新实现另行冻结，不能修改已完成主结果。

**第三，已经启用的计划并未被执行保护挡住。** 9个计划共执行36次计划选择，无实际H冲突、ACK未释放或状态失配回退。120次刷新对应480个干预决策，其余444次沿用近期规则。相对基准完整序列有9条轨迹、47处动作不同，但最终仍无联合收益。因此“只是保护太严没有真正运行”不符合证据。

有限预测终点、逐次刷新改变续策、模型与真实业务结算的差别，以及微小期望收益在40条样本中的体现，仍可能影响结果。**本轮没有把这些因素逐一作因果分解，不能指定其中一个为已证实主因。** 无约束DP-J在共同终点也未产生直接联合改善，说明仅换更强标量优化器不足以确保多指标安全。

## 对RL主线的判断及后续顺序

现有证据支持“公开信息、控制时域与联合约束共同决定可达空间”的研究贡献。它尚不支持“规则不能自适应”“规划成本高所以RL必要”或“RL自然能绕开信息与指标约束”。当前精确原型单次刷新平均约560ms，未扣入物理时钟；不能据此证明所有优化规则不可在线，也不能据此证明网络近似有可保持的业务收益。

**建议停止本预定分支的新训练投入，先收敛可证主张及适用边界。** 保留的RL假设只能是：在相同因果信息与在线预算下，学习长期终端价值或摊销规划，能产生超出低成本规则与BC的额外完整业务收益。目前它仍是待验证假设。

若要重新进入训练，应先具备三个条件：可重复的完整因果联合空间；公平的低成本自适应规则与BC/监督价值参照；在不改变场景或挑选检查点的前提下冻结的同初始化、同交互预算RL对照。当前第一项尚未满足。下一阶段以已有实验整理贡献—证据—边界表和论文论证，不用扩大轮数、种子或负载寻找正号。40个旧开发坐标、6ms干预及有限模型也不足以否定所有场景下RL的可能价值。

## 可复核证据

正式因果执行报告：G8_CAUSAL_PLANNING_FINDINGS_20261015.md。独立复核通过，核查6436次实际解码、10240份因果历史、240份计划、120张规划图及405360条转移；固定0/39坐标两方法的完整重放一致。原始结果与本次分层统计分别位于artifacts/g8_causal_planning_v1、g8_causal_planning_review_v1及g8_causal_planning_interpretation_v1。所有未知结果明确保留，主结果未事后更改。
'''
        REPORT.write_text(doc, encoding='utf-8')
        frozen[REPORT.relative_to(ROOT).as_posix()] = sha(REPORT)
        write(OUT/'decision.json', dict(completed=True, interpretation_only=True,
              new_environment_executions=0, RL_independent_gain_established=False,
              training=False, G8_original=False))
    finally:
        seal(OUT, frozen)
    verify(read(OUT/'delivery_manifest.json')['bindings'])
    print(REPORT, flush=True)


if __name__ == '__main__':
    main()
