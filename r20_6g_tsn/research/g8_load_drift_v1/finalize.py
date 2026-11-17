"""Postprocessing successor: include EC4 query costs and its two law checks."""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from statistics import mean,median
from .run import OUT as SOURCE,PRE,PROTO,trace
from .review import OUT as REVIEW,integrate
from .runtime import METHODS,am,ec,metadata
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_three_arm_mvp_v1.run import seal,verify
from ..g8_relation_table_v1_2.run import restore
from ..g8_public_arrival_lookahead_v1.review import receiver_laws

OUT=BASE/'artifacts/g8_load_drift_delivery_v1'
FINDINGS=BASE/'docs/G8_LOAD_DRIFT_FINDINGS_20261015.md'
KEYS=('business_J','average_excess','time_excess','worst_flow_miss','on_time_ratio','satisfied_ratio')


def main():
    assert not OUT.exists() and read(REVIEW/'decision.json')['review_passed']
    frozen={p.relative_to(ROOT).as_posix():sha(p) for p in (REVIEW/'delivery_manifest.json',SOURCE/'delivery_manifest.json',PRE/'delivery_manifest.json',PROTO,Path(__file__))}
    for source in (PRE,SOURCE,REVIEW):
        for p,h in read(source/'delivery_manifest.json')['bindings'].items():
            if p.startswith(source.relative_to(ROOT).as_posix()+'/'):assert sha(ROOT/p)==h
    write(OUT/'entry.json',dict(bindings=frozen,transitive_manifest_ancestry=True,
          aggregation_successor='includes EC4 real model queries despite absent eight-opportunity vector log',G8_original=False))
    try:
        a=read(SOURCE/'analysis.json');d=read(SOURCE/'decision.json');r=read(REVIEW/'decision.json')
        ss=read(REVIEW/'common_state_summary.json');costs={};risks={};traces={}
        tapes=read(PRE/'tapes.json');m=ec.load_model_config(require_verified_gates=False)
        for method in METHODS:
            traces[method]=[trace(method,i) for i in range(40)]
            rows=[q for tr in traces[method] for q in tr['actions']]
            vv=[q['online_ns']/1e6 for q in rows]
            queryrows=[q for q in rows if sum(q['legal'])>1] if method=='EC4' else [q for q in rows if q['vectors'] is not None]
            queries=[q['online_ns']/1e6 for q in queryrows]
            costs[method]=dict(decisions=len(rows),model_queries=len(queries),mean_decision_ms=mean(vv),
                median_decision_ms=median(vv),mean_query_ms=mean(queries) if queries else None,maximum_decision_ms=max(vv))
            risks[method]={fid:dict(trajectories_with_U=sum(next(v for v in tr['metrics']['flows'] if v['flow']==fid)['U_ticks']>0 for tr in traces[method]),
                total_U_ticks=sum(next(v for v in tr['metrics']['flows'] if v['flow']==fid)['U_ticks'] for tr in traces[method])) for fid in ('A0','A1')}
        # EC4 does execute an exact four-opportunity model at multi-H states;
        # it intentionally has no eight-opportunity vector log. Audit it too.
        extra=[];extra_branches=0
        for i in (0,39):
            row=next(q for q in traces['EC4'][i]['actions'] if q['tick']>=32*m.ticks_per_ms and sum(q['legal'])>1)
            obs,ctx=restore(row['observation'],row['context']);p=am.Lookahead(m,obs,ctx,[],4,False)
            laws=p.calculate(keep_laws=True);ref,n=receiver_laws(p);assert laws==ref
            original=ec.calculate(m,obs,ctx);assert original.leaves==laws
            values,_=ec.costs(obs,original);assert ec.select(obs,ctx,original,values)==row['action']
            assert tuple(sum(integrate(p,law)[:2]) for law in ref)==values
            extra_branches+=n;extra.append(dict(index=i,tick=ctx.tick,terminal_branches=n,passed=True))
        write(OUT/'EC4_independent_distributions.json',extra)
        write(OUT/'costs_and_risks.json',dict(costs=costs,risks=risks,CPU_cost_not_deducted_from_simulated_clock=True))
        # Matched-state error counts remove the different-state-occupancy
        # ambiguity of comparing forecasts from different policy trajectories.
        matched={method:Counter() for method in ('history','recent','oracle')};joint_models={method:Counter() for method in ('recent','oracle')}
        for case in read(SOURCE/'common_state_shadows.json'):
            i=case['index'];row=traces['history'][i]['actions'][case['decision']]
            obs,ctx=restore(row['observation'],row['context']);p=am.Lookahead(m,obs,ctx,[],8,False)
            last=p.ops[7].start_tick
            actual={(q['flow_id'],q['generation_tick']) for q in tapes[i]['packets'] if ctx.tick<q['generation_tick']<=last}
            for method in matched:
                ff=row['forecasts'] if method=='history' else case['alternatives'][method]['forecasts']
                pred={(q['flow_id'],q['generation']) for q in ff};c=matched[method]
                part='post32/' if ctx.tick>=32*m.ticks_per_ms else 'pre32/'
                for k,v in dict(queries=1,predicted=len(pred),actual=len(actual),matched=len(pred&actual),false_positive=len(pred-actual),missed=len(actual-pred)).items():c[part+k]+=v
                if method!='history':
                    s=case['alternatives'][method]
                    if s['action']!=row['action']:
                        vv=s['vectors'];before=tuple(map(F,vv[s['actions'].index(row['action'])]));after=tuple(map(F,vv[s['actions'].index(s['action'])]))
                        joint_models[method]['changed']+=1
                        joint_models[method]['all_five_model_costs_nonworse']+=all(y<=x for x,y in zip(before,after))
                        joint_models[method]['time_better']+=after[1]<before[1]
                        joint_models[method]['time_worse']+=after[1]>before[1]
        write(OUT/'matched_state_diagnostics.json',dict(forecast_errors={k:dict(v) for k,v in matched.items()},model_tradeoffs={k:dict(v) for k,v in joint_models.items()},posthoc_explanatory_only=True))
        def table(part):
            s='|方法|J↓|平均合同超额↓|时间超额↓|最差流失期率↓|按时率↑|合同满足率↑|\n|---|---:|---:|---:|---:|---:|---:|\n'
            for method in METHODS:s+='|'+method+'|'+'|'.join(f"{a['vs_history'][method][part][k]['candidate_mean']*100:.6f}%" for k in KEYS)+'|\n'
            return s
        def errors_table():
            s='|同一history状态，32ms后|预测项|真实项|误报|漏报|\n|---|---:|---:|---:|---:|\n'
            for method,c in matched.items():s+=f"|{method}|{c['post32/predicted']}|{c['post32/actual']}|{c['post32/false_positive']}|{c['post32/missed']}|\n"
            return s
        decision=('近期因果规则满足预定开发批联合判据。收益应归为规则自适应贡献，尚不能证明RL必要。' if d['primary_repeatable_joint'] else
                  '近期因果规则未满足预定开发批联合判据，不启动本机制的在线RL训练。')
        observed=a['vs_history']['recent']['all']
        diagnosis=('旧预测时间超额为零，主判据中的严格时间改善没有空间；这属于本批指标下界，不能写成全部漂移或所有方法失效。' if observed['time_excess']['baseline_mean']==0 else
                   '旧预测具有非零时间风险，因此不能把未达联合标准一概解释为时间指标已经到底。具体权衡应以六项配对结果判断。')
        doc=f'''# 负载上升：资源可达性、因果预测与联合收益

2026-10-15。**{decision}** 原G8仍未通过。没有训练、参数搜索、认证集或新留出确认访问。

## 研究目的与固定机制

检验到达强度真正变化后，旧预测是否失配；近期因果预测能否恢复时间与合同的联合收益。前一轮只有同状态假设扫描，本轮补完整连续运行，不把排序敏感性当作业务效果。

先冻结一个机制：四已注册流、合同、报文大小/截止期、64ms会话和UL资源不变；32ms前为旧到达强度一半，之后恢复旧强度，26→52份/32ms，共78份。只删除旧报文，留下报文继续使用原40开发uniform64坐标及两次解码结果，真实/模型p均0.1。不是设备增减、周期/事件来源标签变化，也没有现场流量需求的真实性证明。本轮没有根据结果调整幅度或时刻。

## 资源可达性的含义

78份报文在128个UL窗口中全部完成二部匹配，条件包括准备时间、尺寸、TX窗口和乐观端到端交付截止期。随后在完整事件引擎的全成功分支执行匹配见证：全部78份按时，J=0、时间超额0、合同满足100%。**它排除了无故障下的硬容量冲突，不保证随机失败下全部SLA。** 双失败概率非零，平均资源余量不能代替局部重传机会和连续时间约束。

## 四臂公平性

history保留现有全历史同相位等间隔预测，间隔冲突则停止该组预测，不禁用其公开反馈。recent用最近两次同相位生成时间之差外推，对加速/减速对称更新，无真实漂移时刻或新分布参数。oracle仅离线读取真实未来生成元数据，重建规范ID，不知道未来解码/交付，也不是最优策略上界。三者均用八机会H保护EDF后续、同目标和p，前24ms统一history预热。

EC4保留原四机会已知cohort规则作为强规则锚点。全部方法都知道公开64ms会话终点，并同样裁剪预测清单。history/recent调度实例不持有未来清单，不解析包ID；生成历史只含已经发生的报文。纯静态半负载日程的128个公开决策时刻，两种因果预测列表完全相同，排除静态先验差异这一混杂。

## 完整会话主要结果

{table('all')}

预定联合判据要求时间超额严格下降，J/平均合同超额/最差流失期率不升，按时率/合同满足率不降；总体及固定前/后20坐标均成立。recent相对history：总体{a['vs_history']['recent']['all']['joint_mean']}、前半{a['vs_history']['recent']['first_half']['joint_mean']}、后半{a['vs_history']['recent']['second_half']['joint_mean']}。recent相对EC4三组联合判据：{d['recent_joint_vs_EC4']}；oracle相对history三组联合判据：{d['offline_reference_joint']}。

**{diagnosis}** 仅有J下降不等于联合收益，时间改善若以合同恶化换取也不通过。总体均值同时报告逐坐标配对和两个固定半批，不按结果挑种子或把后段替换为主要结果。

### 后32ms诊断

{table('post32ms')}

按截止期归属后段报文；连续时间积分使用完整历史并与后段区间相交，保留漂移前已开始的风险。完整会话包含既有FLUSH尾部；两表分母不同，不能直接横向解释为场景难度变化。

## 预测是否真的改善

在history真实经过的{d['common_states']}个多合法动作状态上配对重算，recent/oracle分别改变{ss['recent']['choice_changes']}/{ss['oracle']['choice_changes']}个首选，严格模型代价改善为{ss['recent']['strict_changes']}/{ss['oracle']['strict_changes']}次。以下在同一批状态比较预测误差，避免不同政策经过不同状态的混杂：

{errors_table()}

误报/漏报按(flow,generation)统计；重叠预测窗口不视为独立样本。近期预测更接近到达真相，也不自动保证业务联合收益：有限时域、固定EDF后续、终端正超额目标及合同分配仍可能产生交换。反之，某个预测器失败不等于所有自适应规则失败。oracle只隔离到达信息误差，不能提供所有未来策略或真实随机结果。

## 成本与复核

160条完整方法轨迹，加1条物理见证与8条固定重放，共169次完整执行。正式用时{d['seconds']:.3f}秒，主要复核{r['seconds']:.3f}秒。独立核查{r['actual_decodes_checked']}次解码、{r['causal_decision_histories']}个因果决策、{r['forecast_lists_checked']}份预测清单，全部完整/后段业务积分、三组锚点配对汇总及逐流连续失期。固定0/39×四臂重放一致。

三种八机会方法共{r['independent_distributions']}组完整分布，以及EC4补充2组，合计{r['independent_distributions']+len(extra)}组，经独立接收器{r['independent_receiver_branches']+extra_branches}个终端分支复核。EC4虽不记录八机会向量，仍在多合法状态调用四机会模型；成本汇总按实际分支计数，没有把它误记成零查询。旧输入和源文件绑定保持，无截断或运行失败。

单线程CPU的完整决策/模型查询成本见costs_and_risks.json。统计更新便宜不代表完整规划便宜；CPU耗时没有扣进物理仿真时钟，不能据此声称满足在线毫秒要求。真实无信令空口的生成/接收报告可得性仍未知，规则与学习器应同等约束。

## 对研究主线的决定

**{decision}** 本轮不将已观察排序变化提升成RL独立优势，不追加概率、负载、突变时刻、预测深度或训练轮数寻找正号。若规则能获益，先归为自适应规则贡献；若只改善单项或oracle也不能联合改善，则该预定分支不进入RL。任何负面结论都限定于该机制、接口、样本和有限规划策略，不等于全部漂移无价值。

下一步以这组结果收敛“公开信息×预测时域×合同权衡”的可证边界；只有新的现实需求或更强机制证据才另立协议。新留出确认未进入，原G8和连续安全未通过状态不变。

证据入口：冻结协议G8_LOAD_DRIFT_V1_PROTOCOL.md；artifacts/g8_load_drift_preflight_v1（输入/可达见证）；g8_load_drift_v1（160轨迹/配对/共同状态）；g8_load_drift_review_v1（预测误差/逐流风险/独立核查）；本交付（匹配状态误差/EC4分布/成本）。执行顺序：本包run模块preflight、run，再review、finalize。输出排他创建，禁止覆盖旧证据。close.py为未执行的早期汇总草稿，本交付以finalize.py为准。
'''
        assert not FINDINGS.exists();FINDINGS.write_text(doc,encoding='utf-8');frozen[FINDINGS.relative_to(ROOT).as_posix()]=sha(FINDINGS)
        write(OUT/'decision.json',dict(completed=True,primary_repeatable_joint=d['primary_repeatable_joint'],
             independent_distributions=r['independent_distributions']+len(extra),independent_receiver_branches=r['independent_receiver_branches']+extra_branches,
             new_training=False,G8_original=False))
    finally:seal(OUT,frozen)
    verify(read(OUT/'delivery_manifest.json')['bindings']);print(FINDINGS,flush=True)


if __name__=='__main__':main()
