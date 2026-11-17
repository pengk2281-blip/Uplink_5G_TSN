from collections import Counter
from fractions import Fraction as F
from time import monotonic
import numpy as np
from scipy.optimize import linprog

from .run import OUT as SOURCE, PRE, base, prior, load, specifications, KEYS
from .review import OUT as REVIEW
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha
from ..g8_three_arm_mvp_v1.run import seal,verify
from ..g8_legal_choice_review_v1.run import from_packets
from ..g8_public_arrival_lookahead_v1.run import summarize
from ..g8_public_contract_rule_v1.run import rational

OUT=BASE/'artifacts/g8_actual_continuation_delivery_v1'
REPORT=BASE/'docs/G8_ACTUAL_CONTINUATION_FINDINGS_20261015.md'


def converted(row,part='full'):
    return {k:F(v) for k,v in row[part].items()}


def parts(a,b):
    return {part:summarize(a[lo:hi],b[lo:hi]) for part,lo,hi in
            (('all',0,40),('first_half',0,20),('second_half',20,40))}


def optimistic_lp(options,baseline):
    # Diagnostic hindsight relaxation: each coordinate may randomize between
    # baseline and three pre-frozen single interventions after seeing all costs.
    side=('average_excess','worst_flow_miss','on_time_ratio','satisfied_ratio')
    sign=np.array([1.,1.,-1.,-1.])
    variables=[(i,j,v) for i,opts in enumerate(options) for j,v in enumerate(opts)]
    eq=np.zeros((40,len(variables)))
    ub=np.zeros((4,len(variables)))
    target=np.zeros(len(variables))
    for n,(i,j,v) in enumerate(variables):
        eq[i,n]=1
        ub[:,n]=sign*np.array([float(v[k]-baseline[i][k]) for k in side])*1e6
        target[n]=float(v['time_excess']-baseline[i]['time_excess'])*1e6
    result=linprog(target,A_ub=ub,b_ub=np.zeros(4),A_eq=eq,b_eq=np.ones(40),bounds=(0,None),
                   method='highs',options={'time_limit':3.})
    answer=dict(status=int(result.status),message=result.message,hindsight_only=True)
    if result.status!=0:return answer
    masses=[]
    for i,opts in enumerate(options):
        aa=[(j,F(float(result.x[n])).limit_denominator(10**9)) for n,(ii,j,v) in enumerate(variables)
            if ii==i and result.x[n]>0]
        total=sum(w for _,w in aa)
        assert total>0
        masses.append([(j,w/total) for j,w in aa])
    cost={k:sum(sum((w*options[i][j][k] for j,w in aa),F(0)) for i,aa in enumerate(masses))/40 for k in KEYS}
    reference={k:sum(v[k] for v in baseline)/40 for k in KEYS}
    exact=all(cost[k]<=reference[k] for k in ('average_excess','worst_flow_miss')) and all(
        cost[k]>=reference[k] for k in ('on_time_ratio','satisfied_ratio'))
    answer.update(exact_feasible=exact,time_gain_pp=100*(reference['time_excess']-cost['time_excess']),
                  masses=masses,metrics=cost,reference=reference)
    return answer


def main():
    assert not OUT.exists() and not REPORT.exists() and read(REVIEW/'decision.json')['review_passed']
    frozen=dict(read(REVIEW/'delivery_manifest.json')['bindings'])
    frozen[(REVIEW/'delivery_manifest.json').relative_to(ROOT).as_posix()]=sha(REVIEW/'delivery_manifest.json')
    verify(frozen)
    write(OUT/'entry.json',dict(bindings=frozen,training=False,G8_original=False))
    roots,specs,plans=specifications()
    rows=read(SOURCE/'outcomes.json')
    baseline=[from_packets(base(i)['packet_outcomes'],base(i)['metrics']) for i in range(40)]
    byid={r['id']:r for r in rows}
    groups={}
    for offset in (0,4,8):
        selected={}
        for label,tail,baseline_first in (('baseline_first_EDFtail','EDF12',True),
                                          ('alternative_first_recent','recent',False),
                                          ('alternative_first_EDFtail','EDF12',False)):
            ss=[next(s for s in specs if s['index']==i and s['offset']==offset and s['tail']==tail
                     and (s['first_action']==s['root']['action'])==baseline_first) for i in range(40)]
            selected[label]=[byid[s['id']] for s in ss]
            groups[f'offset{offset}/{label}']=parts(baseline,[converted(r) for r in selected[label]])
        # Same first action, only its real continuation is changed.
        groups[f'offset{offset}/same_alternative_first_tail_effect']=parts(
            [converted(r) for r in selected['alternative_first_recent']],
            [converted(r) for r in selected['alternative_first_EDFtail']])
        # Deployable fixed public EDF first action, followed by actual recent.
        edfrows=[]
        for i in range(40):
            ss=[s for s in specs if s['index']==i and s['offset']==offset and s['tail']=='recent']
            deadlines={q['packet_id']:q['deadline_tick'] for q in ss[0]['root']['context']['candidates']}
            chosen=min(ss,key=lambda s:(deadlines.get(s['first_action'],10**30),s['first_action']))
            edfrows.append(converted(byid[chosen['id']]))
        groups[f'offset{offset}/public_EDF_first_recent']=parts(baseline,edfrows)
    options=[]
    for i in range(40):
        alt=[r for r in rows if r['index']==i and r['kind']=='factorial' and r['tail']=='recent' and not r['reused']]
        assert len(alt)==3
        options.append([baseline[i]]+[converted(r) for r in alt])
    best=[min(vv,key=lambda v:(v['time_excess'],v['business_J'])) for vv in options]
    upper=100*sum(b['time_excess']-v['time_excess'] for b,v in zip(baseline,best))/40
    lp=optimistic_lp(options,baseline) if upper>0 else dict(status='exact_no_realized_time_improvement',
                                                         exact_time_gain_upper_bound_pp=F(0),hindsight_only=True)
    commit={}
    reasons={}
    for length in (4,12):
        vv=list(baseline)
        rr=Counter()
        for r in rows:
            if r['kind']=='plan' and r['length']==length:
                vv[r['index']]=converted(r)
                rr.update(r['reasons'])
        commit[length]=vv
        groups[f'commit{length}/vs_recent']=parts(baseline,vv)
        reasons[str(length)]=dict(rr)
    groups['commit12/vs_commit4']=parts(commit[4],commit[12])
    material_upper=upper>=F(1,100)
    joint_witness=lp.get('exact_feasible',False) and F(lp.get('time_gain_pp',0))>=F(1,100)
    decision=dict(training_admitted=bool(material_upper and joint_witness),
                  optimistic_unconstrained_time_upper_pp=upper,minimum_material_gain_pp='1/100',
                  optimistic_joint_witness_above_threshold=bool(joint_witness),
                  no_global_impossibility_claim=True,training=False,G8_original=False)
    write(OUT/'comparisons.json',groups)
    write(OUT/'optimistic_diagnostic.json',rational(dict(unconstrained_upper_pp=upper,lp=lp)))
    write(OUT/'plan_execution_reasons.json',reasons)
    write(OUT/'decision.json',rational(decision))
    table=[]
    ref={k:sum(v[k] for v in baseline)/40 for k in KEYS}
    table.append('|recent8原基准|'+ '|'.join(f'{float(ref[k])*100:.6f}' for k in ('time_excess','average_excess','worst_flow_miss','on_time_ratio','satisfied_ratio'))+'|')
    for name in ('offset0/public_EDF_first_recent','offset4/public_EDF_first_recent','offset8/public_EDF_first_recent',
                 'commit4/vs_recent','commit12/vs_recent'):
        stat=groups[name]['all']
        table.append('|'+name+'|'+'|'.join(f'{stat[k]["candidate_mean"]*100:.6f}' for k in
                                           ('time_excess','average_excess','worst_flow_miss','on_time_ratio','satisfied_ratio'))+'|')
    text='''# 真实续策与完整终点：RL研究价值有限诊断\n\n2026-10-15。所有结果是既有40坐标的开发诊断，未访问认证集，未改变场景、概率或业务合同。\n\n## 方法与研究边界\n\n120个冻结根，两个合法首动作分别接持续recent8或11机会H保护EDF后回recent8，共480格；120格引用原轨迹，360格完整新增。9份既有因果精确计划分别执行4/12步，再回recent8，共18格。2次基准重放及4次固定重放，共384次新增完整执行。实际完整FLUSH、原packet/attempt解码、根前缀与因果信息均核查。\n\n原局部认证参照是“recent当前首动作+EDF后续”，实际基准是持续recent；9份已启用计划原先均仅执行最后干预段4步。本实验隔离这些作用，但不将单次首动作诊断当作全部多动作协同的上界。\n\n## 完整会话均值\n\n全部数值为%。\n\n|政策|时间超额↓|平均合同超额↓|最差流失期↓|按时率↑|合同满足率↑|\n|---|---:|---:|---:|---:|---:|\n'''+ '\n'.join(table)+'''\n\n固定偏移EDF首动作只使用当时公开截止期和H合法集合；其余时刻持续recent。它是可执行政策。alternative_first使用原合法集合中的另一个动作，不读取结果；仅本诊断有每根双动作，不能推广成一般候选选择器。完整、前/后20及同首动作续策对照详见comparisons.json。\n\n## 乐观空间与学习准入\n\n每坐标从原基准和三个固定时点的单次替代中事后挑最小时间，得到时间改善上界 **'''+f'{float(upper):.9f}'+'''个百分点**。这是掌握完整未来结果的诊断，不能部署；仅约束此有限干预族在这些固定路径上的表现。它不覆盖多动作联合、其他时刻、其他随机实现或总体小期望改善。\n\n预先冻结的资源投入下限为0.01个百分点，不是SLA或统计显著性标准。联合LP的候选有理核查结果及未知状态见optimistic_diagnostic.json。**本轮学习准入：'''+str(decision['training_admitted'])+'''。** 没有把“先有非学习规则全面获胜”当作逻辑必要条件，而是先检查连乐观干预空间是否足以支持投入。\n\n若未准入，则不新增RL/监督价值训练、不扩坐标或场景，保留“完整长期价值可能有用，但本有限分支缺乏实质空间”的条件判断。若准入，仍须另行冻结同信息、同初始化与交互预算的监督价值/冻结政策/RL对照；不能把这个未来信息诊断当作RL优势。\n\n## 证据与限制\n\n正式源与原始轨迹：artifacts/g8_actual_continuation_v1；独立检查：g8_actual_continuation_review_v1。完整、后32ms和原计划终点前缀均独立事件扫描重算。CPU未扣物理时钟，不作在线时延认证。比较中的模型条件期望与单路径实际值是不同对象，不据二者差值单独归因预测误差。\n\n本轮没有训练或认证，原G8和连续安全未通过状态保持。结论不否定RL所有可能性；也不能用未知可能性替代已经失败的完整收益或独立增量要求。\n'''
    REPORT.write_text(text,encoding='utf-8')
    frozen[REPORT.relative_to(ROOT).as_posix()]=sha(REPORT)
    seal(OUT,frozen)
    print(rational(decision),flush=True)
    print(REPORT,flush=True)


if __name__=='__main__':main()
