from collections import defaultdict,Counter
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import torch

from ..g8_terminal_feedback_v1.common import (BASE,ROOT,DELIVERY,PRE,SEEDS,KEYS,SOURCE,
    bundle,checkpoint_path,train_file,eval_file,probability_units,expected,normalizer,read,write,sha)
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..g8_public_contract_rule_v1.run import rational

OUT=BASE/'artifacts/g8_terminal_feedback_interpretation_v1'
REPORT=BASE/'docs/G8_RL_INDEPENDENT_INCREMENT_EXECUTION_20261015.md'


def main():
    assert not OUT.exists() and not REPORT.exists() and (DELIVERY/'decision.json').exists()
    frozen=dict(read(DELIVERY/'delivery_manifest.json')['bindings']);verify(frozen)
    for p in (DELIVERY/'delivery_manifest.json',*Path(__file__).parent.glob('*.py')):
        frozen[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'entry.json',dict(bindings=frozen,analysis_only=True,new_training=False,new_environment_executions=0))
    torch.set_num_threads(1)
    rows=read(SOURCE/'outcomes.json')
    reference={r['index']:r['full'] for r in rows if r['reused']}
    time_changes=[]
    for r in rows:
        if r['kind']=='factorial' and r['tail']=='recent' and not r['reused']:
            delta=F(r['full']['time_excess'])-F(reference[r['index']]['time_excess'])
            if delta:
                time_changes.append(dict(index=r['index'],offset=r['offset'],time_delta_pp=delta*100))
    gain_coordinates=sorted({r['index'] for r in time_changes if r['time_delta_pp']<0})
    assert gain_coordinates==[5]
    generalization=[];classes=defaultdict(list)
    for arm in ('SV','RL'):
        for seed in SEEDS:
            for fold in (0,1):
                b=bundle(checkpoint_path(arm,seed,fold))
                only_training_mean,only_training_std=normalizer(read(train_file(fold)))
                assert np.array_equal(b['mean'],only_training_mean)
                assert np.array_equal(b['std'],only_training_std)
                rec=dict(arm=arm,seed=seed,fold=fold)
                for label,path in (('training',train_file(fold)),('cross_evaluation',eval_file(fold))):
                    data=read(path)['records'];deltas=[]
                    for r in data:
                        units=[probability_units(b['policy'],x,b['mean'],b['std']) for x in r['features']]
                        value=expected(r,units)
                        deltas.append({k:value[k]-F(r['values'][3][k]) for k in KEYS})
                    rec[label]={k:sum(v[k] for v in deltas)*100/len(deltas) for k in KEYS}
                    rec[label+'_joint_nonworse']=all(rec[label][k]<=0 for k in
                        ('business_J','average_excess','time_excess','worst_flow_miss')) and all(rec[label][k]>=0 for k in
                        ('on_time_ratio','satisfied_ratio'))
                generalization.append(rec)
    for fold in (0,1):
        for r in read(eval_file(fold))['records']:
            for slot,x in enumerate(r['features']):
                classes[tuple(x)].append((r['index'],slot))
    means={arm:{k:F(v) for k,v in vv.items()} for arm,vv in read(DELIVERY/'means.json').items()}
    comparisons=read(DELIVERY/'comparisons.json')['expected']
    rl_sv=comparisons['vs_SV']['RL']
    plan_reasons={}
    for length in (4,12):
        counts=Counter()
        for r in rows:
            if r['kind']=='plan' and r['length']==length:counts.update(r['reasons'])
        plan_reasons[str(length)]=dict(counts)
    facts=dict(time_changes=time_changes,time_gain_coordinate_ids=gain_coordinates,
               positive_time_coordinate_count=len(gain_coordinates),external_coordinates=40,
               training_positive_coordinate_counts={f'fold{fold}':len(set(gain_coordinates)&set(read(train_file(fold))['training_indices']))
                                                     for fold in (0,1)},
               current_feature_classes=len(classes),feature_rows=120,
               aliased_feature_classes=sum(len(v)>1 for v in classes.values()),
               positive_time_feature_classes=[classes[tuple(r['features'][j])]
                    for fold in (0,1) for r in read(eval_file(fold))['records'] if r['index']==5 for j in (0,1)],
               generalization=generalization,training_only_normalizer_checks=12,plan_reasons=plan_reasons,
               RL_vs_SV_mean_delta_pp={k:100*(means['RL'][k]-means['SV'][k]) for k in KEYS},
               RL_vs_recent_mean_delta_pp={k:100*(means['RL'][k]-means['recent'][k]) for k in KEYS},
               new_training=False,new_environment_executions=0,G8_original=False)
    write(OUT/'facts.json',rational(facts))
    gain=float(F(read(BASE/'artifacts/g8_actual_continuation_delivery_v1/optimistic_diagnostic.json')['lp']['time_gain_pp']))
    table=[]
    for arm,label in (('recent','近期规则'),('F','冻结共同起点'),('SV','完整代价监督'),('RL','终端回报RL')):
        table.append('|'+label+'|'+'|'.join(f'{float(means[arm][k])*100:.6f}' for k in
                 ('business_J','time_excess','average_excess','worst_flow_miss','on_time_ratio','satisfied_ratio'))+'|')
    seedlines=[]
    for seed in SEEDS:
        stat=rl_sv['per_seed'][str(seed)]
        seedlines.append(f'|{seed}|{stat["time_excess"]["delta_mean"]*100:+.6f}|'
                         f'{stat["business_J"]["delta_mean"]*100:+.6f}|{stat["all_metrics_nonworse"]}|')
    rl_time_delta=100*(means['RL']['time_excess']-means['SV']['time_excess'])
    rl_recent_delta=100*(means['RL']['time_excess']-means['recent']['time_excess'])
    text=f'''# RL研究价值与独立增量：本轮执行结果与解释

2026-10-15。**已执行真实续策归因及新的同预算学习对照。RL相对完整代价监督出现小幅平均增量，但没有稳定超过监督参照，更没有超过原近期规则，预设独立增量判据未通过。** 本报告为封存结果的事后分析，没有新增训练或环境执行。

## 研究目的与本轮进展

本轮回答两个问题：前次局部规划的参照及执行长度是否掩盖了真实收益；完整终端反馈能否带来超出监督学习的政策改善。保持既有40个开发坐标、四流/78报文、p=0.1和64ms完整结算，不换场景、不追加外生随机样本。

第一阶段覆盖120根×两首动作×两续策共480格，另重放9份既有计划的4/12步执行，共498格。360格新因果首动作分支、18格计划分支、2条基准核对和4条固定重放，共384次新增完整执行。

第二阶段把三个固定根组成“是否进行一次合法替代，随后持续近期规则”的因果停止政策。3种子×两折×两学习臂形成12个学习模型，另保留6个同初始化冻结模型；完成2400次更新及43200次逻辑终端回报访问。360条真实完整部署执行全部与对应缓存分支一致，加前检2条和固定重放4条，本阶段366次完整执行。**两阶段合计750次新增完整执行。** 43200次访问反复使用原40个外生坐标，不能当作新独立样本。

## 真实续策诊断得到什么

**参照和续策确实会改变结果，但延长计划没有救回收益。** 原联合认证参照是近期首动作+EDF后续，实际基准持续重算近期规则。因果实验对比同首动作的不同续策，证实完整指标可能变化；这支持参照错位的实际重要性，不证明它解释了原失败的全部原因。

9份旧计划执行4步时，40坐标的时间/平均合同超额为1.284697%/0.505208%；执行12步后为1.284697%/0.520833%。最差流由15.854167%升至16.062500%，合同满足率73.125%降至72.5%。延长后108个计划机会中91次执行计划、17次因实际H保护回退；不能把它描述为无偏地完整执行了全部名义计划，也不能说只要取消刷新即可修复。

同真实近期续策的乐观事后联合政策可降低时间约 **{gain:.9f}个百分点**，达到前轮冻结0.01pp学习投入门槛。因此本轮实际开展了学习，而非要求先有非学习政策全面获胜。

## 主结果：三种子的交叉开发均值

全部为%。先按完整会话计算各分支成本，再精确积分部署政策内部随机性，最后平均种子；不是对真实无线解码分布的精确期望。40坐标已用于项目开发，两折划分不是独立确认。

|政策|J↓|时间超额↓|平均合同超额↓|最差流失期↓|按时率↑|合同满足率↑|
|---|---:|---:|---:|---:|---:|---:|
'''+ '\n'.join(table)+f'''

**应保留RL的正面观察：** 相对监督政策，RL平均时间超额降低{abs(float(rl_time_delta)):.6f}个百分点，其他五项均值也改善。但时间增量小于冻结0.01pp门槛，且逐种子并非联合不劣。

|seed|RL−监督：时间，pp↓|RL−监督：J，pp↓|全部六项不劣|
|---|---:|---:|---|
'''+ '\n'.join(seedlines)+f'''

seed42的时间/J方向变差；seed43/44虽时间/J改善，平均合同或按时率仍有损失。不能把跨种子平均后的六项改善写成每个种子都联合获益，也不作统计显著性声明。**相对原近期规则，RL时间超额反而上升{float(rl_recent_delta):.6f}个百分点；监督政策也更差。** 因此没有建立可用于部署的RL独立优势。

## 为什么有乐观空间仍学不好

**第一，时间正例非常集中。** 120个替代分支中，仅索引5的0/4偏移降低时间，其余118个分支无时间改善或变差；这是同一条外生实现中的两个动作机会。整个0.031612645pp乐观时间收益都来自这一个坐标。另有索引5偏移8及索引11/23偏移4增加时间。事后选择器知道这些后果，因果模型部署时不知道。

两折中，0–19训练侧含唯一有利时间坐标，20–39训练侧没有有利时间坐标。反复访问缓存不能增加这种覆盖。它限制了本轮对泛化的判断，但不证明总体场景的信息不足，也不证明RL不可能学习。当前84维特征的120行形成96类，时间正例的两个特征类均只有一行；不能把正例归因于已证实的同特征标签冲突。

**第二，优化与泛化问题同时存在。** 在0–19训练的折内，SV/RL三个种子均取得训练内联合不劣及时间下降，交叉评价却未保持。20–39训练的折内，两方法最终训练政策自身仍增加时间，且个别约束未满足。因此不能把全部负号归于泛化，也不能因为使用了拉格朗日乘子就声称约束已解决。逐模型精确重算见facts.json的generalization。

以上是既有结果的分层观察，尚未因果分解样本覆盖、输入表示、有限优化和潜在业务冲突各自贡献；不据此追认某个网络或奖励修改必然有效。

## 对RL研究价值的更新

本轮比此前“RL独立增量未知”更具体：**在可完整核验的有限停止控制族内，终端回报RL相对完整代价监督有微小平均改善，但不稳定、达不到投入门槛，也未超过原强规则。** 这保留了反馈政策优化可能产生增量的研究假设，否定了本次实现已经获得独立优势的主张。

SV是付出反事实结果访问成本的完整代价监督，强于单纯模仿短期教师；两方法同初始化、网络、公开输入和结果访问预算，但实际状态覆盖与梯度方差不同。本轮不是只改变一个损失项的普通BC对照。停止政策只允许一次替代，不代表所有多动作长期规划。缓存等价性依赖“替代前后均为同一确定性近期规则”，不能推广到一般RL。

**按冻结规则停止该有限分支，不加轮数、挑检查点、换负载或扩大种子追正号。** 当前可交付的是完整续策比较、明确的可实施性边界和同预算学习结果。若未来另立新研究，应先解决具有业务依据的训练数据覆盖或明确的结构缺口；不能从这批事后正例直接推出下一种RL必胜。

## 复核与凭证

真实续策独立复核：498格、33636次解码、53504份因果决策、4次固定完整重放。学习评价独立复核：360条完整引擎轨迹、360份有理概率积分、训练/评价索引隔离及权重绑定、4次完整重放；具体计数见原review决策。前检验证监督梯度与RL梯度期望一致（最大差1.39e-17）、未来输入拒绝和同初始化。

本轮不作新原创算法、一般稳定性、总体不可改善或硬实时保证。网络保留原recent计算，缓存训练成本不是部署加速。未访问G8认证集，原G8及连续安全未通过状态保持。

主要报告：[真实续策实验](G8_ACTUAL_CONTINUATION_FINDINGS_20261015.md)、[完整终端反馈学习](G8_TERMINAL_FEEDBACK_FINDINGS_20261015.md)。本分析facts与输入绑定保存在artifacts/g8_terminal_feedback_interpretation_v1。
'''
    REPORT.write_text(text,encoding='utf-8')
    frozen[REPORT.relative_to(ROOT).as_posix()]=sha(REPORT)
    write(OUT/'decision.json',dict(analysis_passed=True,new_training=False,new_environment_executions=0,
                                 RL_independent_increment=read(DELIVERY/'decision.json')['RL_independent_increment'],G8_original=False))
    seal(OUT,frozen)
    print(REPORT,flush=True)


if __name__=='__main__':main()
