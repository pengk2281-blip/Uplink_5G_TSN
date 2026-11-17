from collections import Counter
from dataclasses import asdict, replace
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
from .run import OUT as SOURCE
from .review_v1_1 import OUT as PARENT, load_intervention
from ..g8_public_contract_rule_v1 import run as engine
from ..g8_public_contract_rule_v1.review import independent_cost
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_relation_table_v1_2.run import restore
from ...model.config import load_model_config

OUT=BASE/'artifacts/g8_time_control_delivery_v1'
PROTO=BASE/'docs/G8_TIME_CONTROL_INTERPRETATION_V1_PROTOCOL.md'
FINDINGS=BASE/'docs/G8_TIME_CONTROL_FINDINGS_20261015.md'


def main():
    assert not OUT.exists() and read(PARENT/'decision.json')['review_passed']
    frozen=dict(read(PARENT/'delivery_manifest.json')['bindings']);verify(frozen)
    for path in (PARENT/'delivery_manifest.json',PROTO,Path(__file__)):
        frozen[path.relative_to(ROOT).as_posix()]=sha(path)
    write(OUT/'entry.json',dict(bindings=frozen,public_roots=24,probabilities=['1/10','1/5'],
        new_executions=0,new_training=False,G8_original=False))
    start=monotonic()
    try:
        roots=read(SOURCE/'public_roots.json');details=[];model=load_model_config(require_verified_gates=False)
        for world,rr in roots.items():
            for i,root in enumerate(rr):
                if root is None:continue
                obs,ctx=restore(root['observation'],root['context']);results={}
                old=read(engine.OUT/'runs'/world.replace('/','_')/'EC'/f'tape{i}.json')['actions'][root['index']]
                for p in ('1/10','1/5'):
                    m=replace(model,tb_failure_probability=F(p))
                    d=engine.calculate(m,obs,ctx);vv,means=engine.costs(obs,d)
                    engine.reference(obs,ctx,m,d,means)
                    assert list(vv)==independent_cost(obs,engine.rational(asdict(d)))
                    action=engine.select(obs,ctx,d,vv)
                    if p=='1/10':
                        assert list(map(str,vv))==old['expected_cohort_costs'] and action==root['old_action']
                    results[p]=dict(action=action,actions=d.actions,costs=list(map(str,vv)),
                        chosen_minus_warning=str(vv[d.actions.index(root['old_action'])]-vv[d.actions.index(root['target'])]))
                details.append(dict(world=world,tape=i,index=root['index'],warning_target=root['target'],
                    changed_by_probability=results['1/10']['action']!=results['1/5']['action'],results=results))
        assert len(details)==24
        changed={p:sum(r['changed_by_probability'] for r in details if r['world']==p) for p in roots}
        write(OUT/'probability_sensitivity.json',engine.rational(dict(cases=details,changed=changed,
            public_distribution_calls=48,independent_moment_references=48,independent_cost_checks=48,
            end_to_end_gain_tested=False,seconds=monotonic()-start)))
        counts={}
        for p in roots:
            c=Counter()
            for i in range(40):
                a=read(engine.OUT/'runs'/p.replace('/','_')/'EC'/f'tape{i}.json');b=load_intervention(p,i)
                for fid in ('A0','A1'):
                    au=next(f['U_ticks'] for f in a['metrics']['flows'] if f['flow']==fid)
                    bu=next(f['U_ticks'] for f in b['metrics']['flows'] if f['flow']==fid)
                    c['baseline_'+fid+'_risk']+=au>0;c['intervention_'+fid+'_risk']+=bu>0
                    c[fid+'_risk_eliminated']+=au>0 and bu==0;c[fid+'_U_improved']+=bu<au
            counts[p]=dict(c)
        write(OUT/'risk_counts.json',counts)
        answer=read(SOURCE/'analysis.json');mechanism=read(PARENT/'mechanism.json')
        high=sum(v for k,v in answer['missed_packet_categories'].items() if k.startswith('1/5/'))
        assert high==45 and answer['unique_chain_missed_packets']==49
        p02=answer['results']['1/5'];a=p02['baseline_mean'];b=p02['intervention_mean']
        table='\n'.join(f"|{label}|{a[key]*100:.6f}%|{b[key]*100:.6f}%|{(b[key]-a[key])*100:+.6f}百分点|"
            for label,key in [('总业务代价J↓','business_J'),('平均合同超额↓','average_excess'),('时间超额↓','time_excess'),
                              ('最差流失期率↓','worst_flow_miss'),('按时成功率↑','on_time_ratio'),('合同满足率↑','satisfied_ratio')])
        text=f'''# 连续失期的公开可控性：结果与研究判断

2026-10-15。**本轮发现了公开可控窗口，但没有打通连续安全纠错。** 研究目的，是区分EC时间退化中的机会分配、实际无线失败与信息延迟，避免将所有问题归为求解器或训练预算不足。全部为旧开发坐标的诊断，不访问G8认证集。

## 方法与覆盖

完整审查40坐标×两个恒定概率世界的80条EC轨迹，两个A类流都纳入。按交付与deadline事件核对不可用时间积分，得到24段风险区间、49个链内失期报文。这里的风险指U>0，不等于每条轨迹均超过时间合同阈值。

新执行前冻结公开选根：首次EC选择B类或空闲，同时存在H合法、已有重传或已报告first-miss的A类候选，且尚未超过恢复期限。没有用终点风险或未来解码挑根。0.1世界有2根，0.2世界有22根，其余56条复用原结果。每根只改一次动作，其后继续同一EC；新增24次完整执行，原80条作为共同随机坐标基线。

## 风险过程说明了什么

高失败概率世界有22段风险区间，涉及{high}个唯一失期报文。其中29个未用尽两次尝试，且曾放弃H合法窗口；14个两次实际尝试均失败；另2个未用尽尝试但没有额外放弃窗口。统计覆盖全部风险区间，不能据此推断无风险轨迹中没有放弃窗口。

低失败概率世界为2段、4个失期报文：3个曾放弃合法窗口，1个两次均失败。**实际两次失败只能说明该报文在现有重传上限下无额外机会，不能证明整条连续失期链不可预防。** 同样，存在未采用窗口不保证采用后一定改善业务；必须靠共同随机坐标干预确认。

0.2世界有35个未采用的合法窗口：26个H=(2,1)，9个H=(1,0)。前者表示立即服务可保留两次尝试而跳过后只剩一次；后者已是最后机会，但同层还可能有其他合法候选。H定义合法优先层，不保证每个流的连续合同。32个窗口若按H保护的最早deadline顺序会选择该A类报文；这只是后续策略差异的线索。

这35个窗口的time_opportunity_safe均为真，公开first-miss与离线实际值均一致。全部24个干预根也满足时间状态可信、预测终点覆盖风险起点。因此，在这些已检查窗口上，**“报告迟到”及“预测完全未看到风险开始”不是充分解释**；不外推至所有状态。

## 单次公开预警动作的真实效果

以下为0.2世界全部40条轨迹的均值，含18条无根复用，并非只算改善样本。

|指标|原EC|单次预警动作后|变化|
|---|---:|---:|---:|
{table}

时间超额6条下降、34条相同、0条升高，均值相对下降{(1-b['time_excess']/a['time_excess'])*100:.2f}%。A0出现U>0的轨迹由15降到10：5条消除，1条部分缓解。A1仍有4条风险轨迹。J为5改善、1恶化、34同；合同满足率1改善、4恶化、35同。0.1世界2次干预未改变终点指标。

**这支持公开预警窗口具有局部可控性，但反驳“只需加一次A类优先即可全面修复”。** 平均合同超额和满足率退化，说明当前干预存在业务分配代价。它不证明任何其他修复都必然付出同样代价，也不认证反复采用此规则安全。

## 局部目标与概率失配反例

独立分解24个根的期望目标：全部原B类首选都具有更高的预测时间代价，但更低的平均合同代价，二者相加后仍略优于A类首选。因此，EC并非完全未计算时间风险，而是在当前局部目标下接受了该风险。名义0.1下，0.2世界22根的原选减预警选的局部J平均约-0.000414百分点，优势很小；并非全程价值差或误差界。

按额外冻结协议，对24根分别用0.1与0.2计算同一公开状态的联合分布。48次局部计算、一阶矩独立参考与目标复算全通过。改概率后，原0.1世界{changed['1/10']}/2根、原0.2世界{changed['1/5']}/22根改变动作。这里只检验这些根的排序敏感性，不是新概率政策的端到端评价，更不能给在线控制器真实p。

## 研究决策与下一步

本轮的收益由非学习干预产生，**没有新增RL独立优势证据，原G8保持未通过**。旧EC在0.2世界相对教师的J优势仍保留，同时14条时间退化也保留；一次性干预不能追认旧EC或旧安全更新通过。

下一步优先检查预测后续与实际连续决策的一致性：当前局部分布假设后续按H保护的最早deadline规则，实际却每个窗口重新优化EC。先在已冻结公开预警根上构造固定共同根的对照，保持业务权重、概率、时域和随机坐标，检验这种后续差异是否影响时间尾部。它目前仍是待验证假设，35个窗口中的32个动作差异不是因果证明。若概率敏感性显示排序变化，则先做因果ACK估计的校准对照；不得直接使用真实p作为部署结论。

只有同时报告J、平均合同、时间、最差流及满足率，才能判断修复价值。若仍仅有平均收益与时间风险的交换，应收敛为多指标适用边界，而非继续调RL以寻找正号。当前数据已用于开发，不得重新标记为独立确认。

## 复核与资源

独立重建80条公开选根，完整复算160条逻辑结果的报文失期、时间积分和有理数配对，核对952个查询及唯一一次干预。固定索引0/39中2条有根重放全部动作、报文、指标一致；另2条无根不重复执行。

正式新增24次完整执行，约{answer['seconds']:.3f}秒；通过的复核含2次完整重放，约{read(PARENT/'decision.json')['seconds']:.3f}秒。概率检查只增加48次局部分布与48次独立参考，约{monotonic()-start:.3f}秒，无训练。首版复核将序列化合同字段误当对象属性读取，在任何新重放前失败；失败原样封存，后继修正字段后通过，正式结果未改、未重跑整批。
'''
        with FINDINGS.open('x',encoding='utf-8') as f:f.write(text)
        frozen[FINDINGS.relative_to(ROOT).as_posix()]=sha(FINDINGS)
        write(OUT/'decision.json',dict(passed=True,independent_review_passed=True,
            public_warning_locally_controllable=True,repeated_warning_policy_tested=False,
            report_lag_explains_checked_declines=False,forecast_excludes_onset_at_checked_roots=False,
            probability_changed_root_actions=changed,continuous_safety_passed=False,
            RL_independent_gain_verified=False,new_training=False,G8_original=False))
        print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()
