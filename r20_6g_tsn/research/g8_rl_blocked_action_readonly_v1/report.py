"""Summarize exact matches from frozen logs, without evaluating a new policy."""
import json
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'r20_6g_tsn/artifacts/g8_rl_blocked_action_readonly_v1'
SOURCE = ROOT / 'r20_6g_tsn/artifacts/g8_rl_terminal_fair_v1'
REPORT = ROOT / 'r20_6g_tsn/docs/G8_RL_BLOCKED_ALTERNATIVE_EVIDENCE_20261016.md'


def write(p, d):
    with p.open('x', encoding='utf-8') as f:
        json.dump(d, f, ensure_ascii=False, indent=2)


def main():
    data = json.loads((OUT / 'analysis.json').read_text(encoding='utf-8'))
    targets = data['targets']; observed = {r['execution']: r for r in data['observed']}
    groups = {}
    for t in targets:
        key = (t['split'], t['index'], t['decision'], t['public_request_sha256'], t['full_action_prefix_sha256'], t['alternative'])
        if key not in groups:
            groups[key] = dict(split=t['split'], index=t['index'], decision=t['decision'],
                alternative=t['alternative'], recent=t['recent'], public_request_sha256=t['public_request_sha256'],
                full_action_prefix_sha256=t['full_action_prefix_sha256'], target_ids=[], execution_ids=set(), single_ids=set())
        group = groups[key]; group['target_ids'].append(t['id'])
        group['execution_ids'].update(t['observed_alternative_execution_ids'])
        group['single_ids'].update(t['single_switch_execution_ids'])
    key_rows = []
    for group in groups.values():
        group['execution_ids'] = sorted(group['execution_ids']); group['single_ids'] = sorted(group['single_ids'])
        if group['single_ids']:
            # With the same frozen exogenous realization, identical prefix and recent suffix,
            # duplicate executions must produce identical actual terminal costs.
            costs = {tuple(observed[eid]['complete_path_cost_delta_pp']) for eid in group['single_ids']}
            assert len(costs) == 1
            group['single_switch_cost_delta_pp'] = list(costs.pop())
            group['single_switch_category'] = observed[group['single_ids'][0]]['category']
        key_rows.append(group)
    summary = dict(unique_keys=len(groups), covered_keys=sum(bool(g['execution_ids']) for g in key_rows),
        single_switch_covered_keys=sum(bool(g['single_ids']) for g in key_rows),
        single_switch_unique_key_categories=dict(Counter(g['single_switch_category'] for g in key_rows if g['single_ids'])),
        new_executions=0, new_training_steps=0, new_paths=0, keys=key_rows)
    write(OUT / 'key_level_summary.json', summary)
    gains = [g for g in key_rows if g.get('single_switch_category') == 'time_gain_side_infeasible']
    assert len(gains) == 1
    assert not any(g.get('single_switch_category') == 'time_gain_side_feasible' for g in key_rows)
    gain = gains[0]; gain_cost = [float(F(v)) for v in gain['single_switch_cost_delta_pp']]
    text = '''# 被recent先验压住的替代动作：既有日志能证明什么

2026-10-16。只读分析。未新增环境路径、训练、重放、价值传播、策略重评分或局部修复。题目、物理场景、H、最终部署口径及全部旧停止记录保持。本轮只匹配和汇总已经封存的实际执行。

## 一、结论

现有日志不只包含网络偏好变化：一部分被先验压住的替代动作，已有同前缀实际执行可核对。其中存在一个“只切换这一次、其后执行recent”的真实时间正例，但同时损害最差流指标。因此可以证明局部排序变化在某个已知实现上对应真实时间收益，**仍没有证据证明这些替代动作形成时间改善且四旁非劣的可部署政策**。

不能把本轮结论简化为“替代动作全是噪声”，也不能写成“先验掩盖了已经学到的可行优势”。未覆盖情形、不同后继续策及总体期望价值仍未知。

## 二、如何只用冻结数据匹配

对象为修复臂最终贪心日志中，网络自身偏好替代动作、但加0.1先验后选择recent的记录。共131条模型—状态记录，跨有/无VQ、种子42/43及训练/确认两侧；种子44无此类记录。合并相同情形后为66个“外生实现—完整前缀—公开请求—替代动作”键，不能将131当作独立样本数。

匹配既有实际路径时同时要求：

1. 同一冻结训练/确认实现编号，绝不跨不同无线随机实现合并。
2. 到当前决策之前，全部已执行动作及业务时刻完全相同，而不只是压缩特征相近。
3. 当前公开请求哈希相同，实际执行的动作就是被压住的那个合法替代动作。
4. 对“单次切换”证据，额外要求此后所有已记录动作均等于其真实后继状态下的recent；不拼接其他轨迹、不重算新的后继。

完整前缀要求比“特征相同”更严格，避免部分可观测条件下隐藏历史不同。公共反馈、H和五成本沿用原核算。路径末端五成本直接读取既有独立审计记录，不读取未执行分支来补反事实标签。

'''
    text += f"本轮读取并验证{data['consulted_trace_hashes_verified']}份既有压缩轨迹的SHA256。66个键中，{summary['covered_keys']}个找到实际替代执行，19个没有；{summary['single_switch_covered_keys']}个找到单次切换后持续recent的路径，38个缺少该种对照。\n\n"
    text += '''## 三、逐种子覆盖情况

下表单位是模型对应的被压住记录；同一键可能同时属于有/无VQ，行间不能直接相加成独立样本量。

|修复臂|种子|分组|被压住记录|有同前缀实际替代执行|有单次切换路径|
|---|---:|---|---:|---:|---:|
'''
    for r in data['per_model']:
        text += f"|{'有VQ' if r['arm']=='VQ' else '无VQ'}|{r['seed']}|{'训练' if r['split']=='train' else '确认'}|{r['blocked_rows']}|{r['blocked_rows_with_actual_alternative']}|{r['blocked_rows_with_single_switch']}|\n"
    text += '''
这比仅分析概率更进一步，但覆盖仍不完整。例如主候选确认侧，种子42只有2/7条存在单次切换对照，种子43为17/40；不能用覆盖子集替代整个去先验策略。

## 四、匹配结果：有时间正例，没有已证联合正例

所有满足严格前缀匹配的实际执行共467次，其中358次时间持平且该实现四旁非劣，96次时间持平而有旁项退化，8次时间退化且有旁项退化，5次时间改善但有旁项退化；时间改善且该实现四旁非劣的记录为0。

这些次数包含跨模型、重复训练回合及共同随机数造成的重复轨迹。它们只是可追溯执行计数，不能作独立样本量、命中率估计或显著性检验。且多数路径还在后续执行了其他非recent动作，终端变化不能单独归于当前替代动作。

更有解释力的是单次切换子集：共131次实际执行，合并相同情形后为28个键，重复记录的终端成本逐项一致。

|单次切换后的实际终端结果|不同情形数|
|---|---:|
'''
    labels = {'time_equal_side_feasible': '时间持平，该实现四旁非劣',
              'time_equal_side_infeasible': '时间持平，该实现存在旁项退化',
              'time_gain_side_infeasible': '时间改善，该实现存在旁项退化',
              'time_gain_side_feasible': '时间改善，该实现四旁非劣'}
    for key, label in labels.items():
        text += f"|{label}|{summary['single_switch_unique_key_categories'].get(key,0)}|\n"
    text += '''
这里“四旁非劣/退化”专指该实现相对匹配recent的实际结果，容差沿用1e−8 pp，**不是给某个完整政策重新判定总体或确认集资格**。原协议在32个确认实现的均值上验收，某实现退化不等于任意跨实现政策都不可行。

### 一个可以核实的具体时间正例

'''
    text += f"确认实现{gain['index']}、决策{gain['decision']}（均为0起始），recent选择`{gain['recent']}`，替代动作为`{gain['alternative']}`。该动作同时被修复有/无VQ的种子43网络偏好。既有执行2655（BC种子44、确认16、sample2）恰好在同一完整前缀下执行此动作，后面始终执行真实状态下的recent。\n\n"
    text += '相对相同实现的recent，已实际发生的五成本差(T,A,W,−R,−S)，单位pp：\n\n'
    text += '`(' + ', '.join(f'{x:.8f}' for x in gain_cost) + ')`。\n\n'
    text += '''即时间超额减少1.26450582 pp，平均超额减少0.625 pp，合同满足率提高25 pp；但最差流丢失率增加4.16666667 pp，及时率不变。不能用其他指标改善抵消这项明确的非劣要求。

这是同一冻结外生实现下的实际单次替代见证，不是新运行的去先验政策，也不是该动作的条件期望价值。执行来自BC而非RL，说明此动作并非RL独占；不能把BC的一条采样结果算作RL已经实现的性能增量。

其余两个单次切换旁损失情形分别是训练实现2/决策67（及时率下降1.28205128 pp），以及确认实现25/决策69（平均超额上升1.04166667 pp），时间均未改善。25个持平非劣情形只证明这些已记录实现没有业务变化，不证明动作在总体上无效。

## 五、为什么已有分数和回报仍不足以证明动作价值

- **actor不是动作价值函数。** 网络输出决定概率，不带时间或旁成本单位。偏好变强不能直接解释为预计时间收益，也不能从0.1分数差换算成业务pp。
- **critic不是逐动作五成本Q。** 源码中critic只接收33维状态，输出五维状态价值；同一回合完整成本差被用于12个状态回归。现有critic日志没有“同状态recent与替代动作”的可靠价值差标签。
- **终端回报属于完整动作序列。** 若实际采样路径此后还多次偏离recent，时间改善和旁损失是整个序列的结果；不能把全部成本变化归于第一个匹配动作。
- **规则预测向量不是完整任务证书。** 轨迹中的vectors来自recent内部短时预测及其续策，预测到达和终点不同于完整64ms终端核算。不能用它补齐尚未执行分支的真实五成本。
- **去掉先验会改变访问分布。** 在原recent路径上的65条主候选偏好记录，不等于去先验策略会依次访问并执行这65次选择；第一次分叉以后，后继状态、H、后续评分和反馈都会变化。

因此，日志能从“偏好变化”推进到“部分具体动作在已知实现中的真实结果”，但不能推进到“已学得总体可行的更优政策”。

## 六、仍缺什么证据，以及为何本轮不补

|证据缺口|对结论的限制|
|---|---|
|19/66个键没有同前缀实际替代，38/66没有单次切换对照|不能判断全部被压住动作的真实代价|
|每个匹配实现的无线结果已冻结，重复执行不产生新的外生样本|不能估计这些动作在其他隐藏状态/无线结果下的条件期望收益及风险|
|没有最终去先验完整政策的固定闭环评价|不能确定去先验后是否有时间收益、确认均值四旁非劣或更好的泛化|
|没有替代续策的完整覆盖和同范围最优界|不能排除其他续策弥补旁成本，也不能证明收益空间为零|
|筛选对象来自已观察最终偏好与已查看确认集|属于事后归因，不能充当新的独立优势确认|

这些是结论边界，不是要求再启动实验或局部修复。按本轮授权和既有停止决定，保持未知，不补新路径，不构造或重新评价去先验政策。

## 七、论文结论如何更新

相较上轮，现已能补充：**先验确实压住了部分网络偏好；其中一个具体动作在冻结实现中有真实时间收益，同时付出旁成本代价；其余已覆盖单次切换未发现联合正收益。** 不应再把所有被压住动作都描述为“只有评分变化、没有任何实际结果”，也不能将这个有代价的正例包装为先验掩盖的可行优势。

总体结论不变：当前部署方法的RL独立增量、VQ独立增量和完整任务近最优性均未建立，终局停止仍成立。无VQ也偏好相同正例，BC也实际执行过，故本结果不能补强RL或VQ不可替代性的主张。

论文可以将此纳入“学习偏好与业务收益不等价”的机制边界：需要区分排序变化、已实现时间改善、四旁非劣和跨实现稳定政策优势。只主张第一个层次与这个具体实现的第二个层次，不能越级到后两个层次。

可直接使用的表述：

> 冻结日志显示，固定recent先验会覆盖修复策略在部分已访问状态中的替代偏好。已有单次替代记录中观察到一个时间改善实现，但伴随最差流指标退化；尚无证据证明被覆盖的偏好构成满足完整约束的稳定性能增量。因此，先验影响已获状态层证据，而“先验隐藏可部署优势”仍未证实。

## 主要证据

'''
    for label, path in [('逐情形匹配与覆盖', OUT / 'analysis.json'), ('去重后的单次切换结果', OUT / 'key_level_summary.json'),
                        ('具体时间正例原始轨迹', SOURCE / 'runs/2655.json.gz'),
                        ('具体时间正例完成审计', SOURCE / 'completed/2655.json'),
                        ('上轮先验分解', ROOT / 'r20_6g_tsn/artifacts/g8_rl_terminal_interpretation_v1/recorded_probability_decomposition.json'),
                        ('最终部署停止记录', SOURCE / 'decision.json')]:
        text += f'- [{label}]({path.as_posix()})。\n'
    with REPORT.open('x', encoding='utf-8') as f:
        f.write(text)
    paths = [REPORT, OUT / 'analysis.json', OUT / 'key_level_summary.json', Path(__file__), Path(__file__).with_name('audit.py')]
    manifest = dict(read_only_analysis=True, new_executions=0, new_updates=0, new_paths=0,
        original_stop_preserved=True, source_manifest_sha256=data['source_manifest_sha256'],
        bindings={p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths})
    write(OUT / 'delivery_manifest.json', manifest)
    print(json.dumps({k:v for k,v in summary.items() if k != 'keys'}))
    print(REPORT.as_posix())


if __name__ == '__main__':
    main()
