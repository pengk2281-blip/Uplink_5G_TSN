"""Summarize a completed artifact audit; never run an experiment."""
import json
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'r20_6g_tsn'
SOURCE = BASE / 'artifacts/g8_rl_terminal_fair_v1'
OUT = BASE / 'artifacts/g8_rl_terminal_fair_review_v1'
REPORT = BASE / 'docs/G8_RL_TERMINAL_FAIR_FINAL_REVIEW_20261016.md'


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def fmt(v):
    return f'{v:.8f}'


def vec(row):
    return '(' + ', '.join(fmt(x) for x in row) + ')'


def main():
    a = read(OUT / 'audit.json')
    models = a['models']; index = {m['id']: m for m in models}
    actions = {(r['id'], r['split'], r['mode']): r for r in a['action_counts']}
    original = {m['id']: m for m in read(SOURCE / 'model_results.json')}
    text = '''# 终局公平对照完成后的只读核验与研究结论

2026-10-16。本轮只读取冻结源码、结果、日志和已有轨迹，不运行环境、不更新参数、不生成路径。原执行包、协议、结果及旧停止记录均保留。本报告是后续审查记录，不回写已经封存的原报告。

## 结论先行

本次终局对照完整完成，技术接入与预算检查通过，但**RL与显式VQ的独立性能增量均未建立**。失败不仅是统计区间不显著：全部12个RL模型的实际贪心部署五成本都与recent相同；采样策略存在共同旁成本退化，且时间净收益只由一个确认实现支撑。原/修复及无VQ/有VQ四臂在同一种子的全部固定评价中，五成本结果相同；成本相同不等于动作序列相同，动作核对结果另列。

这增强了“在当前场景、H、12机会控制范围、策略类与64回合预算内，既有修复包没有产生可稳定部署收益”的负面证据。它**不证明一般RL无效、收益空间严格为零、真实任务已接近RL最优或优化已经收敛**。保持题目和场景，按预登记终局停止，本条分支不追加训练或局部修复。

## 预算、阶段与停止记录

'''
    text += f"新增启动、完成、独立审计均为2700次；新增失败及未完成均为0。历史578次启动（包含既往失败成本）保留，总启动3278次。原执行耗时{a['experiment_seconds']:.3f}秒，即{a['experiment_seconds']/60:.3f}分钟，低于7200秒上限；最后一次执行在{a['last_execution_started_seconds']:.3f}秒启动，早于7140秒启动截止。计数达到2700时，全部预定执行已完成，无预算截断造成的缺失。\n\n"
    text += '|项目|冻结预算|实际完成|\n|---|---:|---:|\n'
    for name, n in [('接入门', 4), ('recent训练参考', 32), ('EC4示范', 32), ('RL训练', 768), ('规则确认评价', 64), ('固定策略评价', 1800)]:
        text += f'|{name}|{n}|{n}|\n'
    text += f"\nRL actor候选96次、critic更新96次、BC actor更新768次，与冻结预算一致。实际代理回溯检查{a['backtracking_checks']}次，低于384次上限。BC为384个共同示范标签、每种子256步，三个种子总行暴露73728次；这些成本单列，不冒充环境交互次数。\n\n"
    text += f"独立重新核对原交付清单{a['independent_hash_bindings_verified']}项SHA256绑定，全部一致；原输入和执行源码未改。2700份启动计数、完成记录和压缩轨迹一一对应，编号连续。无failure.json、watchdog_stop.json或部分失败轨迹，decision.json的停止点为completed，最终回执passed=true。\n\n"
    text += '''四次公开接入门及全部12模型的16回合技术检查通过。2700份完成记录均报告78个公开报文登记、2048份释放报告、终端水位1966080和最终释放时刻1969920；训练回报来自公开DTO，独立私有裁判仅用于一致性核验。模型全部在第836次执行后封存，确认数据生成记录引用该封存哈希，之后才开始确认评价。每次固定评价actor哈希均与最终权重一致；每批承诺、公开回报哈希、拒绝回滚和最终actor链条核对通过。

上述结论验证的是既有公开报告假设下的仿真接入，不证明现实空口天然提供该信令。完整评价指64ms全终端核算和全部对照，学习控制范围仍只有12个机会；没有把结论推广为全128决策的RL结果。

## 逐种子可行性与采样、贪心表现

以下统一使用相对匹配recent的成本差，单位为百分点（pp）。五维有向成本为(T,A,W,−R,−S)：时间超额、平均超额、最差流丢失率、及时交付率取负、合同满足率取负。**所有维度正数均表示退化**；四旁成本均值须不大于1e−8 pp。该经验资格不是逐会话或总体硬约束保证。

O表示原算法，R表示预先登记的系数与逐项门修复包。采样值为每个外生实现两次独立动作随机执行先各算成本，再取平均；32个实现不被扩成64个独立样本。主候选始终为R+VQ，没有选择表现最好的变体。

|模型|确认贪心ΔT|确认采样ΔT|采样最大正旁残差|贪心/采样旁可行|双策略资格|
|---|---:|---:|---:|---|---|
'''
    for m in models:
        g = m['splits']['confirmation']['greedy']; s = m['splits']['confirmation']['sampled']
        text += f"|{m['id']}|{fmt(g['mean_cost_delta_pp'][0])}|{fmt(s['mean_cost_delta_pp'][0])}|{fmt(s['max_positive_side_residual_pp'])}|{'通过' if g['side_feasible'] else '失败'}/{'通过' if s['side_feasible'] else '失败'}|{'通过' if m['qualification']['deployment_qualified'] else '失败'}|\n"
    text += '''
12个RL模型的贪心五成本差全部为零，旁可行但无业务收益；采样12/12不通过，故双策略资格0/12通过。不能用贪心的可行性替代采样资格，也不能把“相对recent不退化”写成绝对合同满足。

主候选R+VQ各种子的完整采样向量与随机重复如下；其他三臂同种子结果相同。

|种子|确认采样五成本差(T,A,W,−R,−S)|采样重复1 ΔT|采样重复2 ΔT|
|---|---|---:|---:|
'''
    for seed in (42, 43, 44):
        m = index[f'R_VQ_seed{seed}']; c = m['splits']['confirmation']
        text += f"|{seed}|{vec(c['sampled']['mean_cost_delta_pp'])}|{fmt(c['sample1']['mean_cost_delta_pp'][0])}|{fmt(c['sample2']['mean_cost_delta_pp'][0])}|\n"
    text += '''
三个种子的最差流丢失率分别退化0.06510417、0.26041667、0.13020833 pp；42和43的平均超额也退化。因此即使采样时间改善超过0.01 pp，也不是原业务条件下的合格收益。种子42两个动作重复的时间符号相反，进一步说明不能只取有利重复。

公开EC4-W12在训练侧8实现与确认侧32实现的五成本差均为零，经验旁可行，但没有超越recent。BC种子42/43的贪心和采样均与recent五成本相同，双策略通过；BC种子44贪心相同，但采样ΔT=−0.01975790 pp，同时W退化0.06510417 pp，双策略失败。不能删除这个不合格BC后宣称RL打赢全部监督方法。

BC三种子在110个多合法动作示范上的top-1均为100%，从初始就已经达到；训练后交叉熵分别约0.000318、0.000339、0.000331。确认贪心在107个多动作状态上与教师全部吻合。该结果说明本次教师可被当前网络复现、BC没有被故意弱拟合；不说明学到了超越recent的新调度规律，也不能将其定义为不可部署的特权上界。

## 泛化差距：区分分布难度和相对退化

同一最终权重分别在固定训练子集0..7和新确认集0..31实际执行。训练侧只有8实现，不能称完整32训练实现的经验风险；两侧并非同一外生样本，差值也不是严格因果泛化估计。

全部贪心策略在两侧的相对recent五成本差均为零，所以相对泛化差距也全部为零。这是“训练侧和确认侧都没有学出部署增量”，不是“训练有收益、测试丢失”的典型过拟合。绝对成本可因确认实现更难而恶化，不能把基线也经历的难度变化全部归因于学习器。

|主候选种子|训练采样ΔT|确认采样ΔT|相对泛化差ΔT（确认−训练）|相对泛化差ΔW|
|---|---:|---:|---:|---:|
'''
    for seed in (42, 43, 44):
        m = index[f'R_VQ_seed{seed}']; gap = m['relative_generalization_gap_pp']['sampled']
        text += f"|{seed}|{fmt(m['splits']['train']['sampled']['mean_cost_delta_pp'][0])}|{fmt(m['splits']['confirmation']['sampled']['mean_cost_delta_pp'][0])}|{fmt(gap[0])}|{fmt(gap[2])}|\n"
    text += '\n完整相对泛化五维差分别为：\n\n'
    for seed in (42, 43, 44):
        m = index[f'R_VQ_seed{seed}']
        text += f"- 种子{seed}：{vec(m['relative_generalization_gap_pp']['sampled'])}。\n"
    ref = index['R_VQ_seed42']['splits']
    text += f"\n贪心绝对时间超额从训练侧{ref['train']['greedy']['absolute_metrics_percent'][0]:.8f}%变为确认侧{ref['confirmation']['greedy']['absolute_metrics_percent'][0]:.8f}%；recent具有相同变化。种子43采样时间的相对差转好，却伴随ΔW增加1.04166667 pp，不能据时间一维称泛化改善。BC42/43相对差为零，BC44仅确认采样出现上述单样本收益及旁损失。全部15模型、四种评价模式的原值、相对值及精确分数保存在audit.json及原model_results.json。\n\n"
    text += '''## 单样本依赖与实际动作核验

确认集索引采用0起始。三个RL种子的采样时间净收益均只来自**索引16（第17个实现）**，其净收益占比均为100%；删除该实现后，三个种子的ΔT均为0。其余31个实现没有独立支持时间收益。因此三个训练种子共享的有利实现，不能被解释成三个独立的收益样本。

|主候选种子|删除索引16后的采样五成本差|
|---|---|
'''
    for seed in (42, 43, 44):
        s = index[f'R_VQ_seed{seed}']['splits']['confirmation']['sampled']
        assert s['best_index'] == 16 and s['best_share'] == '1'
        text += f"|{seed}|{vec(s['delete_best_cost_vector_pp'])}|\n"
    text += '''
删除后仍有旁项退化，故并非简单“剔除异常样本后整体就合格”。BC44的采样时间收益也全部依赖索引16；删除后五成本差归零。贪心本来没有收益，不存在可供证明稳定性的正收益删除检验。

本轮另直接读取了1800份既有固定评价轨迹，无重新评分或环境执行：

'''
    for seed in (42, 43, 44):
        eq = a['four_arm_action_equality'][str(seed)]
        text += f"- 种子{seed}：原/修复×无VQ/有VQ共{eq['compared']}组对应完整动作轨迹，{eq['equal_four_arm_action_trajectories']}组完全相同。\n"
    text += '\n|主候选种子|训练贪心偏离recent动作/1024|确认贪心偏离recent动作/4096|确认采样两重复偏离recent动作/8192|\n|---|---:|---:|---:|\n'
    for seed in (42, 43, 44):
        sid = f'R_VQ_seed{seed}'
        sampled = sum(actions[sid, 'confirmation', mode]['different_from_actual_recent'] for mode in ('sample1', 'sample2'))
        text += f"|{seed}|{actions[sid, 'train', 'greedy']['different_from_actual_recent']}|{actions[sid, 'confirmation', 'greedy']['different_from_actual_recent']}|{sampled}|\n"
    text += '\n全部15个学习模型的贪心动作在训练侧及确认侧均逐步等同于当时真实状态下的recent，所有RL贪心偏离计数为0。种子43只有确认索引8、13的sample1出现原/修复动作差异，每个实现相差2个决策，但终端五成本不变；两臂有/无VQ在相应实际执行中未产生动作差异。不能把五成本相同写成所有采样动作相同。动作核对也不表示网络参数或完整随机策略分布严格一致。\n\n本结论只针对冻结随机源下实际执行的有限轨迹。无VQ的相应特征确实全为零；各VQ模型在1440个评价学习行中均有1194行VQ特征非零，未发现两臂因输入意外同化而失去消融意义。各模型实际非零VQ行数和动作不同的实现编号保存在audit.json。\n\n'
    text += '''## 修复效果与尚不能回答的问题

|模型|接受更新/8|直接时间非零回合数|最终actor相对初始改变|
|---|---:|---:|---|
'''
    for sid, u in a['updates'].items():
        text += f"|{sid}|{u['accepted']}|{u['direct_time_nonzero_episodes']}|{'是' if u['actor_final_differs_from_initial'] else '否'}|\n"
    text += '''
原算法总接受46/48次候选，修复包接受40/48次，不能把负结果归因为所有更新都遭拒绝。原算法直接时间非零标签数为0，修复包三种子每臂分别恢复1、2、2回合，说明采样前固定系数在本次训练中确实保留了一些时间信号；但这没有转化成贪心业务增量、合格收益或VQ成本差异。

该终局设计没有设置“相同初值、零更新随机策略”的完整评价控制，因而不能把采样出现的那一个有利实现因果归功于学习。训练只有每模型8个批更新，也没有真实任务上界、最优差距证书或收敛残差，无法区分“若有更强优化能改善多少”和“原任务剩余空间究竟多小”。这些未知应保留，不能事后用无限追加训练消除。

## RL与VQ独立增量的更新结论

1. **RL独立增量：本轮未建立。** 主候选相对recent、EC4及BC的确认贪心时间差均为0；未达到0.01 pp业务阈值，固定采样经验资格也未通过。五个预登记主比较的贪心差值及调整后单侧99%上界均为0，不支持时间改善。零宽区间来自本样本逐项相同，不是任务最优性的证明。
2. **VQ独立增量：本轮未建立。** 两算法行内有/无VQ的终端五成本均相同，R+VQ对R+无VQ的确认贪心比较、种子方向及删除样本比较均未显示正增量。不能用“VQ输入存在”或动作不同替代性能贡献证据；也不能把有限任务的成本零差异推广为VQ一般无价值。
3. **既有修复包：机制正确性进展成立，性能改进不成立。** 公开回报接通、系数预先固定和逐项门已按方案实施，原/修复比较没有产生最终业务差异；本次也不拆分门和系数的单独因果贡献。
4. **总体安全、真实任务近最优和原G8：均未建立。** 主候选采样旁成本95%近似区间的四项上端分别约0.08463542、0.93315972、0.09348291、0.52083333 pp，均允许退化。不能把经验门或原G8状态改写成总体保证。

与上一轮相比，结论由“尚缺完整修复后公平比较，不能据此拒绝检验”更新为“已完成该比较，获得没有稳定可行增量的直接负面证据”。因此不再用缺少实验作为继续局部修复的理由，也不以本结果宣称RL已经接近优化上限。

## 停止条件及论文表述

技术错误停止条件未触发，作业完整结束。**预登记科学停止条件4（固定采样不满足共同F）触发**，据此终止本候选分支。贪心收益不足、单样本删除失效及区间不支持也分别成立；但条件5的前提是经验可行，本轮没有满足，故不将条件5另记为触发。保持旧分支停止，不扩展局部机制、训练轮数、种子或场景。BC44不合格也保留，不改变监督基线的资格口径。

题目保留，不把论文主张写成已经证明VQ-RL优于可部署规则、BC或接近RL最优。当前可辩护的结论是：在指定公开反馈假设与物理场景下，完成了跨层状态、终端成本和部署资格一致的可复现验证；既有修复恢复部分时间反馈，但本预算内未形成RL/VQ稳定独立收益，并揭示随机采样收益的单实现依赖及旁成本代价。历史其他接口或指标下的有利数字需保留各自证据范围，不能拿来替代本轮消融和完整约束结果。

接下来只整理已完成证据、论文适用范围和负结果，不追加实验。更强优化是否可行、全决策控制是否有更大空间属于未回答的问题，本轮停止不自动授权这些新研究。

## 可追溯文件

'''
    links = [('本轮独立只读审查', OUT / 'audit.json'), ('冻结协议', BASE / 'docs/G8_RL_TERMINAL_FAIR_COMPARISON_V1_PROTOCOL.md'),
             ('原始自动报告', BASE / 'docs/G8_RL_TERMINAL_FAIR_COMPARISON_FINDINGS_20261016.md'),
             ('停止与预算记录', SOURCE / 'decision.json'), ('原始逐模型结果', SOURCE / 'model_results.json'),
             ('主比较与旁成本区间', SOURCE / 'contrasts.json'), ('原始封存回执', SOURCE / 'final_receipt.json')]
    for title, path in links:
        text += f'- [{title}]({path.as_posix()})。\n'
    with REPORT.open('x', encoding='utf-8') as stream:
        stream.write(text)
    paths = [REPORT, OUT / 'audit.json', Path(__file__), Path(__file__).with_name('audit.py')]
    delivery = dict(source_delivery_manifest_sha256=sha256((SOURCE / 'delivery_manifest.json').read_bytes()).hexdigest(),
        no_new_experiments=True, original_outputs_unchanged=True,
        bindings={p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths})
    with (OUT / 'delivery_manifest.json').open('x', encoding='utf-8') as stream:
        json.dump(delivery, stream, ensure_ascii=False, indent=2)
    print(REPORT.as_posix())


if __name__ == '__main__':
    main()
