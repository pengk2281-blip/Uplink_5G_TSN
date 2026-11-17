from fractions import Fraction as F
import numpy as np

from .common import *
from ..g8_actual_continuation_v1.run import base
from ..g8_legal_choice_review_v1.run import from_packets
from ..g8_public_arrival_lookahead_v1.run import summarize
from ..g8_three_arm_mvp_v1.run import verify,seal

REPORT=BASE/'docs/G8_TERMINAL_FEEDBACK_FINDINGS_20261015.md'


def val(row,kind):return {k:F(v) for k,v in row[kind].items()}


def comparisons(values,anchor):
    out={}
    for arm in ARMS:
        out[arm]={}
        for part,ids in (('all',range(40)),('first_half',range(20)),('second_half',range(20,40))):
            aa=[anchor[seed][i] for seed in SEEDS for i in ids]
            bb=[values[arm][seed][i] for seed in SEEDS for i in ids]
            out[arm][part]=summarize(aa,bb)
        out[arm]['per_seed']={str(seed):summarize(anchor[seed],values[arm][seed]) for seed in SEEDS}
    return out


def admissible(stat,material=False):
    return stat['all_metrics_nonworse'] and stat['time_excess']['delta_mean']<0 and (
        not material or stat['time_excess']['delta_mean']<=-.0001)


def main():
    assert not DELIVERY.exists() and not REPORT.exists() and read(REVIEW/'decision.json')['review_passed']
    frozen=dict(read(REVIEW/'delivery_manifest.json')['bindings']);verify(frozen)
    write(DELIVERY/'entry.json',dict(bindings=frozen,old_development=True,G8_original=False))
    rows=read(EVAL/'evaluation.json')
    baseline=[from_packets(base(i)['packet_outcomes'],base(i)['metrics']) for i in range(40)]
    original={seed:baseline for seed in SEEDS}
    all_comparisons={}
    all_values={}
    for kind in ('expected','sampled_values','greedy_values'):
        values={arm:{seed:[val(next(r for r in rows if r['arm']==arm and r['seed']==seed and r['index']==i),kind)
                           for i in range(40)] for seed in SEEDS} for arm in ARMS}
        all_values[kind]=values
        all_comparisons[kind]={
            'vs_recent':comparisons(values,original),
            'vs_F':comparisons(values,values['F']),
            'vs_SV':comparisons(values,values['SV'])}
    primary=all_comparisons['expected']
    checks={}
    for anchor in ('recent','F','SV'):
        result=primary['vs_'+anchor]['RL']
        checks[anchor]=dict(overall=admissible(result['all'],True),
                            first_half=result['first_half']['all_metrics_nonworse'],
                            second_half=result['second_half']['all_metrics_nonworse'],
                            seeds_nonreversing=all(s['all_metrics_nonworse'] for s in result['per_seed'].values()))
    independent_increment=all(all(v.values()) for v in checks.values())
    records=read(OUT/'training_records.json')
    timings={arm:dict(training_seconds=sum(r['seconds'] for r in records if r['arm']==arm),
                      logical_terminal_queries=sum(r['queries'] for r in records if r['arm']==arm),
                      mean_inference_ms=float(np.mean([n/1e6 for r in rows if r['arm']==arm for n in r['inference_ns']])))
             for arm in ARMS}
    means={}
    for arm in ARMS:
        means[arm]={k:sum(all_values['expected'][arm][seed][i][k] for seed in SEEDS for i in range(40))/120 for k in KEYS}
    ref={k:sum(v[k] for v in baseline)/40 for k in KEYS}
    write(DELIVERY/'comparisons.json',all_comparisons)
    write(DELIVERY/'means.json',rational(dict(recent=ref,**means)))
    write(DELIVERY/'costs.json',timings)
    decision=dict(RL_independent_increment=independent_increment,checks=checks,training_completed=True,
                  seeds=list(SEEDS),folds=2,learning_updates=2400,logical_terminal_queries=43200,
                  external_coordinates=40,new_independent_confirmation=False,stop_this_finite_branch=not independent_increment,
                  G8_original=False)
    write(DELIVERY/'decision.json',decision)
    table=[]
    for arm,v in [('recent8',ref),*means.items()]:
        table.append('|'+arm+'|'+'|'.join(f'{float(v[k])*100:.6f}' for k in
               ('business_J','time_excess','average_excess','worst_flow_miss','on_time_ratio','satisfied_ratio'))+'|')
    seedtable=[]
    for seed in SEEDS:
        ss=primary['vs_SV']['RL']['per_seed'][str(seed)]
        seedtable.append('|'+str(seed)+'|'+'|'.join(f'{ss[k]["delta_mean"]*100:+.6f}' for k in
            ('business_J','time_excess','average_excess','worst_flow_miss','on_time_ratio','satisfied_ratio'))+'|')
    text='''# 完整终端反馈：监督政策与RL独立增量检验\n\n2026-10-15。**本轮RL独立增量通过：'''+str(independent_increment)+'''。** 两折交叉开发、三种子及两学习臂全部完成，完整引擎评价与独立复核通过；原G8及连续安全未通过状态保持。\n\n## 研究目的与前提\n\n真实续策诊断在旧40坐标中发现0.031612645pp的事后乐观联合空间，因此允许一次有限学习检验。它不能部署。前轮9计划延长执行仍未改善时间，平均合同超额反而上升；不能把局部参照错位或执行4/12步直接宣布为已修复的全部原因。\n\n本轮政策仅在三个既定公开根选择是否改选另一合法首动作；一旦改选，余下持续recent8，最多一次干预。其四个完整分支已由真实事件引擎执行。缓存训练在这个有限控制族内与重复完整确定性执行等价，不能推广为一般调度RL、在线权重更新或新无线数据。\n\n## 对照与预算\n\nF冻结共同起点；SV使用完整反事实终端代价监督，直接最小化政策分支的期望代价；RL只读取自身所选完整分支的终端回报，以策略梯度更新。SV是强于简单短期BC的完整代价监督参照，不是普通BC或新价值回归网络。共同初始政策、公开特征、网络、优化器、200更新、乘子及访问预算相同。每模型3600次逻辑终端访问；SV每状态支付3个替代结果，RL只支付实际选择结果，状态覆盖和梯度方差不同。\n\n0–19训练、20–39评价，再反向；所有最终权重封存后才解码评价标签。40条全为已用开发坐标，交叉结果不是独立确认。3种子×2折×2学习臂=12个学习模型，2400更新、43200次缓存回报访问，不能当作43200条独立数据。\n\n## 主结果：政策内部随机性的精确积分\n\n各值为%，先逐完整轨迹计算指标，再在量化随机政策四分支上精确加权，最后平均三个种子。它仅积分内部政策coin，外生解码仍固定为原40个实现。\n\n|政策|J↓|时间超额↓|平均合同超额↓|最差流失期↓|按时率↑|合同满足率↑|\n|---|---:|---:|---:|---:|---:|---:|\n'''+ '\n'.join(table)+'''\n\n### RL相对SV的逐种子差值（百分点）\n\n|seed|ΔJ|Δ时间|Δ平均合同|Δ最差流|Δ按时率|Δ合同满足率|\n|---|---:|---:|---:|---:|---:|---:|\n'''+ '\n'.join(seedtable)+'''\n\n前/后20、相对recent/F/SV、单次coin实际结果和贪心诊断全部见comparisons.json。随机最终200更新是预先冻结主结果，不能用贪心或中间检查点替换。\n\n## 能说明什么\n\nRL是否产生独立增量，按协议要求对recent/F/SV三者均取得至少0.01pp时间改善，其他完整指标不劣，种子不反转及固定两半同向。各项判定保存于decision.json；不以单一J或随机一次coin的正号宣布成功。\n\n若未通过，结论仅是：完整终端反馈在该单次干预族、该输入表示、三种子和固定预算下，没有建立达到门槛的RL独立收益。不能改写成所有长期RL不可能，也不能将乐观事后空间当作已可学习。监督与RL都若未兑现，尚可能涉及信息不足、样本稀疏、近似/优化和干预族限制，本轮未把这些原因逐一分离。\n\n## 复核与资源\n\n前检核对有限树上SV梯度与RL梯度期望一致、未来特征拒绝、目标/坐标排除、同初始化及2条完整重放。训练访问审计不含评价坐标；评价360条完整事件轨迹全部与其缓存分支的动作、交付和指标一致，另4条完整固定重放。全部366次新增完整执行；完整N/M/U和连续失期积分、概率质量与360个精确加权结果独立复算通过。\n\nCPU与新增网络推理成本见costs.json；网络仍依赖每窗口原recent计算，不宣称加速或硬实时保证。反复使用开发坐标与有限内部coin积分的结果不构成独立环境重复或总体统计显著性。\n\n证据：artifacts/g8_terminal_feedback_v1（训练与18份最终权重）、g8_terminal_feedback_evaluation_v1（原始完整评价）、g8_terminal_feedback_review_v1（独立复核）、g8_terminal_feedback_delivery_v1（主判定及完整比较）。未访问原认证集，不追加轮数、种子、负载或新场景。\n'''
    REPORT.write_text(text,encoding='utf-8')
    frozen[REPORT.relative_to(ROOT).as_posix()]=sha(REPORT)
    seal(DELIVERY,frozen)
    print(decision,flush=True)
    print(REPORT,flush=True)


if __name__=='__main__':main()
