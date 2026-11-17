from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .run import PRE,PROBE,OUT as PRIMARY,MODES,engine
from .review import OUT as PRIMARY_REVIEW
from .factorial import OUT as FACTORIAL
from .factorial_review import OUT as PARENT
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_three_arm_mvp_v1.run import verify,seal

OUT=BASE/'artifacts/g8_public_arrival_lookahead_delivery_v1'
FINDINGS=BASE/'docs/G8_PUBLIC_ARRIVAL_LOOKAHEAD_FINDINGS_20261015.md'


def main():
    assert not OUT.exists() and read(PARENT/'decision.json')['review_passed']
    frozen=dict(read(PARENT/'delivery_manifest.json')['bindings']);verify(frozen)
    for path in (PARENT/'delivery_manifest.json',Path(__file__)):
        frozen[path.relative_to(ROOT).as_posix()]=sha(path)
    write(OUT/'entry.json',dict(bindings=frozen,new_executions=0,new_training=False,G8_original=False))
    try:
        answer=read(FACTORIAL/'analysis.json');dec=read(FACTORIAL/'decision.json');stats=read(PRIMARY_REVIEW/'timing.json')['summary']
        error=read(PRIMARY_REVIEW/'forecast_errors.json');selection=read(PROBE/'selections.json')
        shifts=[]
        for r in read(PRE/'public_inputs.json'):
            rows={m:next(s for s in selection if (s['world'],s['tape'],s['mode'])==(r['world'],r['tape'],m)) for m in MODES}
            vv={m:[sum(map(F,z[:2])) for z in s['expected_vectors']] for m,s in rows.items()}
            delta=[a-b for a,b,ok in zip(vv['A4'],vv['C4'],rows['C4']['legal']) if ok]
            shifts.append(dict(world=r['world'],tape=r['tape'],legal_cost_shifts=list(map(str,delta)),
                action_independent=len(set(delta))==1))
        totals={};identity={};paths={}
        for p in ('1/10','1/5'):
            totals[p]={};identity[p]=dict(action_differences_A4_vs_C4=0,packet_or_metric_differences_A4_vs_C4=0)
            paths[p]={}
            for mode in MODES:
                counter=Counter();risks=Counter();joint=[]
                for i in range(40):
                    if mode=='C4':path=engine.OUT/'runs'/p.replace('/','_')/'EC'/f'tape{i}.json'
                    elif mode=='A8':path=PRIMARY/'runs'/p.replace('/','_')/f'tape{i}.json'
                    else:path=FACTORIAL/'runs'/mode/p.replace('/','_')/f'tape{i}.json'
                    tr=read(path)
                    for flow in tr['metrics']['flows']:
                        counter[flow['flow']]+=flow['M'];risks[flow['flow']]+=flow['U_ticks']>0
                    if mode=='A4':
                        old=read(engine.OUT/'runs'/p.replace('/','_')/'EC'/f'tape{i}.json')
                        identity[p]['action_differences_A4_vs_C4']+=sum(a['action']!=b['action'] for a,b in zip(tr['actions'],old['actions']))
                        identity[p]['packet_or_metric_differences_A4_vs_C4']+=tr['metrics']!=old['metrics'] or tr['packet_outcomes']!=old['packet_outcomes']
                totals[p][mode]=dict(misses=dict(counter),risk_traces=dict(risks))
        write(OUT/'mechanism.json',dict(root_cost_shifts=shifts,short_horizon_identity=identity,flow_totals=totals,
            arrival_information_changes_A8_C8_on_A8_states=read(PRIMARY_REVIEW/'C8_shadows.json')['action_changes']))
        def mean(p,m,k):return answer['vs_C4'][p][m]['all'][k]['candidate_mean']
        table=lambda p:'\n'.join('|'+m+'|'+'|'.join(f'{mean(p,m,k)*100:.6f}%' for k in
            ('business_J','average_excess','time_excess','worst_flow_miss','on_time_ratio','satisfied_ratio'))+'|' for m in MODES)
        first=answer['vs_C4']['1/5']['A8']['first_half'];second=answer['vs_C4']['1/5']['A8']['second_half']
        root=read(PROBE/'analysis.json');counts=error['continuous_query_windows']
        main=answer['vs_C4']['1/5']['A8']['all'];relative=1-main['time_excess']['candidate_mean']/main['time_excess']['baseline_mean']
        info=answer['factor_pairs']['1/5']['A8_minus_C8']
        text=f'''# 到达预测与较长时域：联合收益和显式规则成本

2026-10-15。**因果到达信息在较长时域下有业务作用，但本轮没有得到可重复的联合收益，也没有新增RL独立优势。** 全程不训练、不访问G8认证或新确认集。原指标、物理模型和名义p=0.1保持。

## 研究目的与方法

前轮四机会局部DP不足以判断后续到达与较长时域的价值。本轮检验：更多可公开推断的信息能否改善时间，同时不损害合同指标；随后判断非学习规则能否利用信息及其计算代价。

四组固定方法为：C4原EC、A4到达预测＋四机会、C8无到达预测＋八机会、A8到达预测＋八机会。约从2ms延至4ms，足以覆盖当前2ms生存期与后续到达，但仍不是64ms全未来最优。当前H、固定H-EDF预测后续和合同平均正超额＋时间正超额目标相同。

预测器按流及生成相位分组，至少两个已发生样本、间隔一致且为公开合同周期整数倍时才外推。没有解析包ID序号，没有读取未来清单或真实解码。未来预测仅存在于内部模型，不是当前可发送候选。会话内预测误差与会话结束后无法验证的外推分列，在线政策没有获知未来终止时间。

先冻结全部24个公开根的四组选择，再关联已有原/预警完整分支，得到320个逻辑根探针结果，未增加环境执行。预先指定A8为主要连续规则，独立运行40坐标×两概率80条。主要结果出现后，因C8在A8的3054个多候选状态中改变997次动作，补跑原先已定义A4、C8各80条，补齐连续四组。**补充归因是开发分析，A8的主要失败不因补充结果被替换，也不追认为独立确认。**

## 1. 信息确实存在，但短时域下未改变排序

24个冻结根的A4/A8预测窗口中，共126项“窗口—未来报文”全部匹配，漏报和误报均0；它们存在重叠，不是126个独立样本。A8连续3054个查询中，会话内预测{counts['predicted']}项、匹配{counts['matched']}项、误报{counts['false_positive']}项、漏报{counts['missed']}项，另有{counts['unverified_beyond_session']}项越过会话终止后无法验证。连续窗口同样重叠，不作独立统计或全域准确率保证。

全部24根上，A4相对C4对两个H合法首动作的目标增量是相同常数，不能改变排序。完整连续80条中，A4/C4动作序列差异合计{sum(v['action_differences_A4_vs_C4'] for v in identity.values())}，报文或完整指标差异轨迹{sum(v['packet_or_metric_differences_A4_vs_C4'] for v in identity.values())}。因此这里的短时域零增量，不能解释为预测器没有输入或未来信息不存在；是在当前模型与竞争结构下没有改变选择。

根探针中C8与A8均选择既有预警动作，时间超额0.725125%→0.520675%，合同满足54.375%→51.875%；单次动作仍为时间换合同。其后完整规则结果必须另测，不能用根探针代替。

## 2. 四组完整连续结果

所有百分比为指标值，下降或上升按相应方向判断。J、平均超额、时间超额、最差流应下降；按时率、合同满足率应上升。每组每世界完整覆盖40个相同随机坐标。

### 失败概率0.2

|方法|J↓|平均合同超额↓|时间超额↓|最差流失期率↓|按时率↑|合同满足率↑|
|---|---:|---:|---:|---:|---:|---:|
{table('1/5')}

A8相对C4的时间超额下降{relative*100:.2f}%，9条下降、31条相同、0条升高；J为8改善、1恶化、31同。但平均合同超额增加0.117188个百分点、最差流增加0.234375个百分点，合同满足下降3.125个百分点。按时份数均值相同，说明仍有跨流分配权衡，不能只用吞吐或J判断安全。

固定前20坐标：时间改善{first['time_excess']['delta_mean']*100:.6f}个百分点，平均合同变化{first['average_excess']['delta_mean']*100:+.6f}个百分点，合同满足变化{first['satisfied_ratio']['delta_mean']*100:+.6f}个百分点。后20坐标相应为{second['time_excess']['delta_mean']*100:.6f}、{second['average_excess']['delta_mean']*100:+.6f}、{second['satisfied_ratio']['delta_mean']*100:+.6f}个百分点。**两个半批均未满足联合不劣，不是只被某一个坏样本否决。** 半批仍不是独立留出确认。

对比同一八机会时域，A8较C8的J下降约{(1-info['business_J']['candidate_mean']/info['business_J']['baseline_mean'])*100:.2f}%，平均合同和最差流明显改善，合同满足提高{info['satisfied_ratio']['delta_mean']*100:.3f}个百分点。但时间超额也增加{info['time_excess']['delta_mean']*100:.6f}个百分点。**到达预测纠正了“只延长时域而假设没有后续报文”的部分分配偏差，并未消除多指标权衡。** 这是这两个冻结实现的配对结果，不是所有显式规划器的最优性证明。

### 失败概率0.1

|方法|J↓|平均合同超额↓|时间超额↓|最差流失期率↓|按时率↑|合同满足率↑|
|---|---:|---:|---:|---:|---:|---:|
{table('1/10')}

A8在低失败概率世界只有1条时间及J严格改善、39条相同，其他指标逐条相同；前半批没有严格改善。因此这是有限正例，不足以支撑“可重复的联合收益”，更不能转成高失败概率下的主结论。C8更便宜，却造成平均合同与最差流退化。

## 3. 显式规则能利用信息，但当前精确实现不低成本

相同24个冻结公开状态，各重复5次、交替测量顺序，包含各自模型构造和动作选择，观察刷新与物理执行不计；不是120个独立状态。

|实现|平均耗时|中位耗时|95分位|
|---|---:|---:|---:|
|原EC|{stats['EC']['mean_ms']:.3f}ms|{stats['EC']['median_ms']:.3f}ms|{stats['EC']['p95_ms']:.3f}ms|
|C8|{stats['C8']['mean_ms']:.3f}ms|{stats['C8']['median_ms']:.3f}ms|{stats['C8']['p95_ms']:.3f}ms|
|A8|{stats['A8']['mean_ms']:.3f}ms|{stats['A8']['median_ms']:.3f}ms|{stats['A8']['p95_ms']:.3f}ms|

A8连续运行的3054次模型查询平均44.694ms，中位43.271ms；全部10240次决策包含H唯一的便宜分支，平均13.577ms、中位0.380ms、95分位54.034ms。完整分支没有被截断，最大1115节点，未触及20000节点上限。

这些是CPU单线程原型的实测成本，**不是“所有规则无法在线建模”的结构性证明**。精确有理数运算、缓存与近似实现仍有优化空间，其他硬件未测试。业务仿真没有将CPU耗时扣入无线时钟，也未认证实时部署。较便宜的C8已经能降低时间风险，但其业务退化使它不是满足本轮标准的替代方案。

## 4. 研究意义与下一步决定

**已验证：** 到达预测和较长时域存在交互作用；在本开发分布上，简单历史外推可以获得有用信息，非学习规划器能利用它。短时域未改排序，长时域省略到达会改变分配并显著损害合同；加入预测能够恢复相当部分业务表现。

**尚未验证：** 相对原EC的可重复全指标联合收益、低成本且达到该联合标准的强规则、全系统不可达或规则在线不可能。当前结果不支持将学习器的value视为已解决这些缺口，也没有本轮VQ或RL独立增量。

四组主要/补充方法均未通过预先定义的联合开发标准。原G8与连续安全保持未通过；不启动RL/BC训练，不因为本轮负号继续扫描更深时域、奖励系数或有利负载。较深预测只能换来不同分配，不保证消除约束冲突。

下一步优先整理“信息可预测性—预测时域—计算代价—合同权衡”的适用边界，收敛当前课题的可证主张。若后续明确接受某个业务权衡，才值得为相应规划器做低成本解析近似、缓存或监督压缩；那需要匹配强基线，不能自动宣称RL必要。若仍坚持全指标联合改善目标，应先有新的业务结构或可行性证据，再设计学习实验，避免为保留RL标题而继续投入。

## 验证与资源

预检96组联合分布质量严格1，C4所有首动作的联合终端分布与旧实现一致。独立接收器检查16组模型、1760个完整终端分支；全部新轨迹复算报文失期与不可用积分。A8的3054份因果历史及补充臂6113份因果历史通过，固定查询重算320+640次。

连续四组320条逻辑结果中，新增240条完整执行、复用旧C4的80条；另有固定完整重放4+8=12次，所有动作、报文、指标一致。根探针320条逻辑结果完全复用，无额外执行。在线无参考教师/O、真实p或未来解码访问。

主要A8执行{read(PRIMARY/'decision.json')['seconds']:.3f}秒，主要独立复核{read(PRIMARY_REVIEW/'decision.json')['seconds']:.3f}秒；补充160条执行{dec['seconds']:.3f}秒，补充复核{read(PARENT/'decision.json')['seconds']:.3f}秒。预检{read(PRE/'decision.json')['seconds']:.3f}秒、根探针{read(PROBE/'decision.json')['seconds']:.3f}秒另列。这些是阶段耗时，不能当作单步推理时间。本轮无运行失败、无训练或确认集访问，所有旧失败和未通过结论保持。
'''
        with FINDINGS.open('x',encoding='utf-8') as f:f.write(text)
        frozen[FINDINGS.relative_to(ROOT).as_posix()]=sha(FINDINGS)
        fig,axes=plt.subplots(1,2,figsize=(10,4.4))
        colors={'C4':'#444444','A4':'#444444','C8':'#258b8b','A8':'#dd8b2d'}
        for ax,p in zip(axes,('1/10','1/5')):
            for m in ('C4','C8','A8'):
                x=mean(p,m,'average_excess')*100;y=mean(p,m,'time_excess')*100
                ax.scatter([x],[y],s=75,color=colors[m]);ax.annotate('C4 = A4' if m=='C4' else m,(x,y),xytext=(7,6),textcoords='offset points')
            ax.set_xlabel('Mean contract excess (%)');ax.set_ylabel('Time excess (%)')
            ax.set_title(f'p = {float(F(p))}: lower-left is better');ax.grid(alpha=.2);ax.margins(.25)
        fig.suptitle('Causal arrival forecasts and horizon: 40 development coordinates / world')
        fig.tight_layout();fig.savefig(OUT/'arrival_horizon_tradeoff.png',dpi=170);plt.close(fig)
        write(OUT/'decision.json',dict(passed=True,independent_reviews_passed=True,primary_method='A8',
            primary_joint_development_criterion=False,all_joint_criteria=dec['joint_development_criteria'],
            public_arrivals_usable_in_longer_horizon=True,cheap_joint_rule_verified=False,
            rule_online_impossibility_proved=False,RL_independent_gain_verified=False,
            new_training=False,continuous_safety_passed=False,G8_original=False))
        print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()
