"""Read saved evidence; never update learners or supply assessment to optimization."""
from collections import Counter
from fractions import Fraction as F
import math
import random
import numpy as np
import torch
from .common import *


def audit_paths(graphs,learners):
    files=sorted((OUT/'paths').glob('*.json'));states=Counter();actions=Counter();labels=Counter()
    relevant={k:set(read(OUT/f'coverage_graph{k}.json')['certificate_support_relevant_nodes']) for k in graphs}
    target={k:read(OUT/f'coverage_graph{k}.json')['relevant_actions'] for k in graphs}
    rngs={(k,s):random.Random(20261015+10007*k+s) for k in graphs for s in SEEDS}
    counts=Counter();negative=Counter();zero=Counter()
    for path in files:
        item=read(path);k,s,u=item['plan'],item['seed'],item['update'];g=graphs[k]
        learner=learners[k,'sampled',s];rng=rngs[k,s];node=g.root;key=k,s
        assert item['behavior_parameter_hash']==learner.logs[u-1]['before_hash']
        assert len(item['steps'])==g.depth
        for depth,step in enumerate(item['steps']):
            assert step['node']==node and step['row']==g.row[node] and g.nodes[node]['k']==depth
            aa=g.nodes[node]['actions'];p=np.array(step['behavior_probabilities'],dtype=np.float64)
            assert len(p)==len(aa) and min(p)>0 and abs(float(p.sum())-1)<1e-12
            assert rng.random()==step['action_uniform'] and rng.random()==step['transition_uniform']
            j=min(int(np.searchsorted(np.cumsum(p),step['action_uniform'],side='right')),len(p)-1)
            assert j==step['chosen'] and aa[j][0]==step['action']
            assert p[j]==step['behavior_probability'] and abs(float(np.log(p[j]))-step['behavior_logp'])<1e-12
            child=aa[j][1][-1][1];running=0.
            for probability,z in aa[j][1]:
                running+=float(probability)
                if step['transition_uniform']<running:child=z;break
            assert child==step['child'] and g.nodes[child]['k']==depth+1
            if node in relevant[k]:
                states[key]+=1
                if step['action']==target[k][str(node)]:actions[key]+=1
            node=child
        assert node==item['terminal_node'] and tuple(map(F,item['cost_delta_pp']))==g.costs[node]
        counts[key]+=1;negative[key]+=g.costs[node][0]<0;zero[key]+=g.costs[node][0]==0
        labels[k,s,u]+=1
    for (k,mode,s),l in learners.items():
        if mode=='sampled':
            assert counts[k,s]==l.paths
            for row in l.logs:assert labels[k,s,row['update']]==8
    return dict(paths_checked=len(files),causal_draws_and_H_checked=True,
        note='terminal deltas use expected root reference, not paired realizations; negative labels are not causal gains',
        models=[dict(plan=k,seed=s,paths=counts[k,s],visits_certificate_different_states=states[k,s],
            matching_certificate_actions=actions[k,s],negative_terminal_time_labels=negative[k,s],
            zero_terminal_time_labels=zero[k,s]) for k in graphs for s in SEEDS])


def summarize(l,evaluation):
    g=l.graph;rows=l.logs
    counts=dict(updates=len(rows),accepted=sum(x['accepted'] for x in rows),restoration=sum(x['restoration'] for x in rows),
        time_mode=sum(not x['restoration'] for x in rows),mode_switches=sum(a['restoration']!=b['restoration'] for a,b in zip(rows,rows[1:])),
        sampled_paths=l.paths,max_KL=max((t['KL'] for x in rows for t in x['trials']),default=0.),
        minimum_ESS=min((t['effective_sample_size'] for x in rows for t in x['trials'] if t['effective_sample_size'] is not None),default=None),
        initial_hash=l.initial_hash,final_hash=thash(l.theta),parameter_norm=float(l.theta.detach().norm()))
    multi=[i for i,aa in enumerate(g.actions) if len(aa)>1]
    if multi:
        theta=l.theta.detach();m=[float((theta+g.prior)[i,g.ref_index[i]]-max((theta+g.prior)[i,j] for j in range(len(g.actions[i])) if j!=g.ref_index[i])) for i in multi]
        counts['final_reference_score_margin_range']=[min(m),max(m)]
    result=dict(plan=g.plan,mode=l.mode,seed=l.seed,optimization=counts,final_assessed=evaluation is not None)
    if evaluation is not None:
        rr=evaluation['results'];result['deployment']={}
        for kind,v in rr.items():
            result['deployment'][kind]={k:value for k,value in v.items() if k!='policy'}
        policy=rr['greedy']['policy']
        result['greedy_changed_nodes_all_graph']=sum(policy[n]!=g.ref_policy[n] for n in g.nt)
        result['random_minus_greedy_time_pp']=rr['randomized']['cost_delta_pp'][0]-rr['greedy']['cost_delta_pp'][0]
    return result


def finish(budget,bindings,graphs,gates,learners,evaluations,stage,failure):
    checks=[];audit_failure=None
    final={(r['plan'],r['mode'],r['seed']):r for r in evaluations if r['label']=='final16'}
    try:
        for key,l in learners.items():
            previous=l.initial_hash
            for i,row in enumerate(l.logs,1):
                assert row['before_hash']==previous and row['update']==i
                assert row['accepted'] or row['after_hash']==row['before_hash']
                previous=row['after_hash']
            assert previous==thash(l.theta)
            label='final16' if key in final else ('stopped' if failure is not None else 'step2')
            saved=OUT/'weights'/f'graph{key[0]}_{key[1]}_seed{key[2]}_{label}.pt'
            if saved.exists():
                ck=torch.load(saved,map_location='cpu',weights_only=False)
                assert thash(ck['theta'])==thash(l.theta) and len(ck['logs'])==len(l.logs)
            if key in final:
                row=read(OUT/'evaluations'/f'graph{key[0]}_{key[1]}_seed{key[2]}_final16.json')
                assert row['parameter_hash']==thash(l.theta)
                for kind,v in row['results'].items():
                    policy={int(n):[(a,F(w)) for a,w in aa] for n,aa in v['policy'].items()}
                    raw,delta=l.graph.canonical_value(policy,budget,f'independent_backward/{key}/{kind}',backward=True)
                    assert raw==tuple(map(F,v['raw_costs'])) and delta==tuple(map(F,v['cost_delta_pp']))
                    assert all(x<=0 for x in delta[1:])==v['strictly_feasible']
                    checks.append(dict(plan=key[0],mode=key[1],seed=key[2],kind=kind,exact_match=True))
        path_audit=audit_paths(graphs,learners) if graphs and learners else dict(paths_checked=0)
        assert path_audit['paths_checked']==budget.paths
        full_repeated={str(k):len({thash(l.theta) for key,l in learners.items() if key[0]==k and key[1]=='full'})==1 for k in graphs}
        assert all(full_repeated.values())
        for n,h in bindings.items():assert sha(ROOT/n)==h
    except BaseException as exc:
        import traceback
        audit_failure=dict(error=repr(exc),traceback=traceback.format_exc(),automatic_retry=False)
        path_audit=locals().get('path_audit',dict(paths_checked=None));full_repeated=locals().get('full_repeated',{})
    models=[summarize(l,final.get(key)) for key,l in learners.items()]
    complete=stage=='completed' and failure is None and audit_failure is None and len(final)==12
    positive=[r for r in models if r['plan']==2 and r['final_assessed']]
    full=[r for r in positive if r['mode']=='full'];sampled=[r for r in positive if r['mode']=='sampled']
    fullnear=complete and len(full)==3 and all(r['deployment']['greedy']['near_certified_bound'] for r in full)
    samplenear=complete and len(sampled)==3 and all(r['deployment']['greedy']['near_certified_bound'] for r in sampled)
    if not complete:conclusion='incomplete_or_audit_failed; no performance conclusion beyond saved valid evaluations'
    elif not fullnear:conclusion='full_feedback_not_near_greedy_bound; fixed_budget_optimization_or_surrogate_projection_insufficient; sampling_not_isolated'
    elif not samplenear:conclusion='full_feedback_near_but_sampling_not_all_near; conditional_feedback_limitation; inspect_coverage_noise_and_mode_selection'
    else:conclusion='both_feedback_methods_near_local_bound; local_optimization_chain_only; no_real_RL_or_VQ_claim'
    decision=dict(completed=complete,stage=stage,failure=failure,audit_failure=audit_failure,conclusion=conclusion,
        positive_full_all_greedy_near=fullnear,positive_sampled_all_greedy_near=samplenear,
        stop=True,stop_reasons=['frozen_16_updates_per_model_and_768_model_paths' if complete else 'mechanism_or_budget_or_review_stop'],
        expand_real_task_training=False,new_real_task_executions=0,old_real_task_execution_count=578,
        old_branch_remains_stopped=True,old_v2_remains_stopped=True,G8_original=False,
        graph_passes=budget.passes,sampled_paths=budget.paths,optimizer_updates=budget.updates,
        seconds_before_delivery=budget.elapsed(),resource_limits=dict(graph_passes=540,sampled_paths=768,seconds=600),
        no_generalization_or_VQ_ablation=True,no_new_scenario_or_graph=True)
    write(OUT/'model_results.json',rational(models));write(OUT/'path_audit.json',path_audit)
    write(OUT/'review.json',dict(passed=audit_failure is None,exact_forward_backward_checks=checks,
        full_feedback_seed_bit_identity=full_repeated,path_count=budget.paths,review_failure=audit_failure))
    write(OUT/'decision.json',decision)
    report=['# 统一探索与贪心部署口径后的两图最小验证','',
        '2026-10-15。固定旧0/根1零空间、0/根2正空间图；不追加真实任务训练。旧题目、物理场景、分支与v2停止、G8未通过状态全部保持。','',
        '## 研究口径与执行','',
        '仿真探索必须满足H合法性与因果顺序，允许业务非劣指标暂时违反；主部署为固定末态贪心，四旁指标须精确非劣。随机政策成绩单列，不再以它逐图严格可行作为贪心学习准入。原随机类不可达证书及旧停止依然有效。',
        '两臂同一表格softmax、0.1参考先验、Adam学习率0.03，最多16更新，采样每批8路径。无critic、教师损失、VQ消融或真实任务调用。全反馈有精确期望/梯度，采样仅有路径终端反馈；两臂约束模式及代理误差也不同，不能把差别唯一归因梯度噪声。',
        '初始化、2更新机制点、16更新末态固定评价。所有末态权重先封存；未据贪心成绩选候选、挑检查点或调参。全反馈三种子为确定性重复核对，不是三次独立随机证据。',
        f'运行完整性：**{complete}**；阶段：{stage}。前2更新机制门：{(OUT/"mechanism_gate.json").exists()}。', '',
        '## 末态逐种子结果','',
        '成本为相对参照的百分点，越小越好；时间收益为参照减政策。参考是recent首动作+EDF尾，不是持续recent。正图认证空间约0.001776760472pp，近界须贪心严格可行且差距≤0.000177676047pp；零图空间0，不计算捕获率。','',
        '|图/反馈/种子|接受/16；修复更新|贪心严格可行|贪心时间收益pp|贪心认证差距pp|近界|随机严格可行|',
        '|---|---|---|---|---|---|---|']
    def fmt(x):return '未定义' if x is None else f'{float(x):.12g}'
    for r in models:
        o=r['optimization'];tag=f"{r['plan']}/{r['mode']}/{r['seed']}"
        if not r['final_assessed']:report.append(f'|{tag}|{o["accepted"]}/{o["updates"]}；{o["restoration"]}|未评价|—|—|—|—|');continue
        d=r['deployment']['greedy'];q=r['deployment']['randomized']
        report.append(f'|{tag}|{o["accepted"]}/{o["updates"]}；{o["restoration"]}|{d["strictly_feasible"]}|{fmt(d["time_gain_pp"])}|{fmt(d["certified_gap_pp"])}|{d["near_certified_bound"]}|{q["strictly_feasible"]}|')
    report+=['','随机政策若旁约束不可行，认证可行差距保持未定义；即使时间低于下界，也不能作为可行改进。完整五成本、残差、参数幅度、KL、接受率、模式切换与随机—贪心差保存在model_results.json及逐次日志。', '',
        '## 反馈覆盖与诊断','',
        '证书不同动作节点仅用于隔离的评价诊断，不提供给学习器；这些动作不各自构成严格正增益证据。路径终端相对的是期望参照，负标签可能来自信道运气，不能与此前真实小试的逐实现配对收益混用。','',
        '|图/种子|路径|访问证书不同状态|匹配证书动作|负/零时间标签|','|---|---|---|---|---|']
    for r in path_audit.get('models',[]):
        report.append(f'|{r["plan"]}/{r["seed"]}|{r["paths"]}|{r["visits_certificate_different_states"]}|{r["matching_certificate_actions"]}|{r["negative_terminal_time_labels"]}/{r["zero_terminal_time_labels"]}|')
    for k in graphs:
        c=read(OUT/f'coverage_graph{k}.json')
        report.append(f'\n图{k}初始命中证书不同状态概率{c["initial_probability_hit_certificate_different_state"]:.9g}，预计访问数{c["initial_expected_visits_certificate_different_states"]:.9g}，终端时间标签方差{c["initial_time_variance_pp2"]:.9g}pp²。此处是初始分布诊断，不是最终覆盖保证。')
    report+=['','## 停止与研究结论','',f'预登记分类：`{conclusion}`。',
        '零图的可行时间空间精确为0；正图存在固定局部空间。学习未近界时不能把失败当作空间不存在；全反馈未近界时，也不能单独把采样作为失败主因。随机政策与贪心投影要分开解释。',
        '两图没有留出场景或独立确认集，不能报告真实逐种子泛化或单样本稳健优势；正收益若仅出现在正图，本身就是局部实例结果。不能据此证明真实64ms任务接近RL上限，或VQ/RL相对公平强规则具有独立增量。',
        f'停止：{decision["stop_reasons"]}。累计模型路径{budget.paths}/768、优化候选更新{budget.updates}/192、全图传播{budget.passes}/540；写报告前{budget.elapsed():.3f}秒，最终交付耗时见manifest。新增真实执行0，旧累计578不变。所有数值失败/预算停止保留，不自动修补重跑或补足额度。',
        '下一步先依据本轮全反馈能否近界区分优化与反馈问题；本轮不自动扩训练、不换图、不改H或业务阈值，不把局部成功当真实训练准入。', '',
        '## 证据与复现','',
        '协议：G8_RL_GREEDY_DEPLOYMENT_V1_PROTOCOL.md；入口：`python -m r20_6g_tsn.research.g8_rl_greedy_deployment_v1.run`，输出目录已存在时拒绝覆盖。',
        '原图与上下游冻结文件哈希、源码、政策、权重、逐路径随机数、每次更新代理及精确前/后向核对见artifacts/g8_rl_greedy_deployment_v1；delivery_manifest.json绑定完整证据。']
    if failure or audit_failure:report+=['','原始异常（不重试）：', '```',str(failure or audit_failure),'```']
    assert not REPORT.exists();REPORT.write_text('\n'.join(report)+'\n',encoding='utf-8')
    for n,h in bindings.items():assert sha(ROOT/n)==h
    for p in (REPORT,*OUT.rglob('*')):
        if p.is_file():bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    seconds=budget.elapsed();respected=budget.paths<=768 and budget.passes<=540 and seconds<600
    write(OUT/'delivery_manifest.json',dict(bindings=bindings,completed=complete,budget_respected=respected,
        charged_seconds_at_delivery=seconds,sampled_paths=budget.paths,graph_passes=budget.passes,
        optimizer_updates=budget.updates,new_real_task_executions=0,old_branch_remains_stopped=True,G8_original=False))
    print(dict(completed=complete,conclusion=conclusion,paths=budget.paths,passes=budget.passes,
        updates=budget.updates,seconds=seconds,budget_respected=respected,report=str(REPORT)),flush=True)
