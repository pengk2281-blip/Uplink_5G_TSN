from collections import Counter
from fractions import Fraction as F
import numpy as np
from ..g8_rl_unified_acceptance_v1.core import (COST_KEYS,TAU,cost_delta,mean_cost,feasible,
    aggregate_assessment,deployment_eligibility)
from .common import OUT,REPORT,BASE,write,load,read,SEEDS,ARMS,METHODS

def sensitivity(deltas,indices):
    result=aggregate_assessment(deltas);best=min(range(len(deltas)),key=lambda j:deltas[j][0])
    total=-sum(r[0] for r in deltas)
    result.update(best_index=indices[best],best_absolute_time_benefit_pp=-deltas[best][0],
        best_share_of_net_benefit=(-deltas[best][0])/total if total>TAU else None,
        delete_best_cost_vector=result['deletion_cost_vectors'][best])
    return result

def complete_analysis(records,seals,learners,budget):
    budget.check();assert len(records)==2700
    refs={};rules={};evaluation={}
    for r in records:
        m=r['metadata']
        if m['kind'] in ('reference','demo','rule_evaluation'):
            rules[m['rule'],m['split'],m['index']]=r
            if m['rule']=='recent':refs[m['split'],m['index']]=r
        if m['kind']=='evaluation':evaluation[m['id'],m['split'],m['index'],m['mode']]=r
    models=[];vectors={};raw_metrics={}
    for seal in seals:
        budget.check();sid=seal['id'];splits={};teacher_counts=Counter()
        for split,size in (('train',8),('confirmation',32)):
            groups={};case_vectors={};mode_raw={}
            for mode in ('greedy','sample1','sample2'):
                deltas=[];absolute=[]
                for i in range(size):
                    r=evaluation[sid,split,i,mode];assert r['actor_hash']==seal['actor_hash']
                    v=r['values'];b=refs[split,i]['values'];d=cost_delta(v,b)
                    deltas.append(d);absolute.append(tuple(100*F(v[k]) for k in COST_KEYS))
                    if seal['method']=='BC':
                        for key,value in r['teacher_agreement'].items():teacher_counts[f'{split}_{mode}_{key}']+=value
                groups[mode]=sensitivity(deltas,list(range(size)));case_vectors[mode]=deltas;mode_raw[mode]=absolute
                vectors[sid,split,mode]=np.asarray([[float(x) for x in d] for d in deltas])
            combined=[tuple((a+b)/2 for a,b in zip(case_vectors['sample1'][i],case_vectors['sample2'][i])) for i in range(size)]
            groups['sampled']=sensitivity(combined,list(range(size)));case_vectors['sampled']=combined
            vectors[sid,split,'sampled']=np.asarray([[float(x) for x in d] for d in combined])
            sampled_raw=[tuple((a+b)/2 for a,b in zip(mode_raw['sample1'][i],mode_raw['sample2'][i])) for i in range(size)]
            for mode,values in (*mode_raw.items(),('sampled',sampled_raw)):
                groups[mode]['absolute_metrics_percent']=mean_cost(values)
            splits[split]=groups
        qual_args=dict(fixed_policy=True,actor_hash=seal['actor_hash'],scope='confirmation0..31;H1966080;recent',
            complete_scope=True,full_FLUSH=True)
        qualification=deployment_eligibility(dict(qual_args,mode='sampled',assessment=splits['confirmation']['sampled']),
            dict(qual_args,mode='greedy',assessment=splits['confirmation']['greedy']),True)
        gaps={mode:[b-a for a,b in zip(splits['train'][mode]['mean_cost_delta_pp'],splits['confirmation'][mode]['mean_cost_delta_pp'])]
            for mode in ('greedy','sampled','sample1','sample2')}
        logs=learners[sid].logs if sid in learners else []
        models.append(dict(id=sid,method=seal['method'],arm=seal['arm'],seed=seal['seed'],
            splits=splits,deployment_qualification=qualification,generalization_relative_cost_gap_pp=gaps,
            actor_updates=len(logs),accepted_updates=sum(r['accepted'] for r in logs),
            restoration_updates=sum(r['restoration'] for r in logs),
            time_signal_episodes=sum(r['direct_time_nonzero_episodes'] for r in logs),
            teacher_agreement=dict(teacher_counts),BC_fit_hint_passed=None if seal['method']!='BC' else seal['quality']['fit_hint_passed']))
    rule_results=[];rule_vectors={}
    for rule in ('recent','EC4'):
        splits={}
        for split,size in (('train',8),('confirmation',32)):
            dd=[cost_delta(rules[rule,split,i]['values'],refs[split,i]['values']) for i in range(size)]
            splits[split]=sensitivity(dd,list(range(size)));rule_vectors[rule,split]=np.asarray([[float(v) for v in d] for d in dd])
        rule_results.append(dict(rule=rule,splits=splits))
    index={m['id']:m for m in models}
    contrasts=[];data=[]
    main=np.stack([vectors[f'R_VQ_seed{s}','confirmation','greedy'] for s in SEEDS])
    others=[np.stack([rule_vectors['recent','confirmation']]*3),np.stack([rule_vectors['EC4','confirmation']]*3),
        np.stack([vectors[f'BC_VQ_seed{s}','confirmation','greedy'] for s in SEEDS]),
        np.stack([vectors[f'R_noVQ_seed{s}','confirmation','greedy'] for s in SEEDS]),
        np.stack([vectors[f'O_VQ_seed{s}','confirmation','greedy'] for s in SEEDS])]
    names=['R_VQ-recent','R_VQ-EC4-W12','R_VQ-BC_VQ','R_VQ-R_noVQ','R_VQ-O_VQ']
    time_data=np.stack([(main-other)[:,:,0] for other in others],axis=-1)
    rng=np.random.default_rng(2026101602);boot=np.empty((10000,5));side_boot=np.empty((10000,2,4))
    main_sample=np.stack([vectors[f'R_VQ_seed{s}','confirmation','sampled'] for s in SEEDS])
    for start in range(0,10000,250):
        budget.check();n=min(250,10000-start)
        ss=rng.integers(0,3,size=(n,3));cc=rng.integers(0,32,size=(n,32))
        boot[start:start+n]=time_data[ss[:,:,None],cc[:,None,:],:].mean(axis=(1,2))
        side_boot[start:start+n,0]=main[ss[:,:,None],cc[:,None,:],1:].mean(axis=(1,2))
        side_boot[start:start+n,1]=main_sample[ss[:,:,None],cc[:,None,:],1:].mean(axis=(1,2))
    for j,(name,other) in enumerate(zip(names,others)):
        dd=main-other;seed_means=dd.mean(axis=1)
        loo=(dd[:,:,0].sum(axis=1)[:,None]-dd[:,:,0])/31
        upper=float(np.quantile(boot[:,j],.99));interval=[float(v) for v in np.quantile(boot[:,j],[.025,.975])]
        contrasts.append(dict(name=name,seed_mean_cost_difference_pp=seed_means.tolist(),
            overall_time_difference_pp=float(seed_means[:,0].mean()),adjusted_one_sided_upper_99_pp=upper,
            unadjusted_two_sided_95_time_interval_pp=interval,
            all_seeds_time_improve=bool((seed_means[:,0]<-float(TAU)).all()),
            all_leave_one_external_time_improve=bool((loo<-float(TAU)).all()),
            interval_supports_time_improvement=upper<-float(TAU),
            leave_one_external_time_difference_pp=loo.tolist()))
    side_intervals=dict(greedy=np.quantile(side_boot[:,0], [.025,.975],axis=0).tolist(),
        sampled=np.quantile(side_boot[:,1],[.025,.975],axis=0).tolist(),
        population_nonregression_supported=bool((np.quantile(side_boot,.975,axis=0)<=float(TAU)).all()),
        intervals_are_approximate_unadjusted=True)
    primary=[index[f'R_VQ_seed{s}'] for s in SEEDS]
    empirical=all(m['deployment_qualification']['deployment_qualified'] for m in primary)
    sampled_leaveout_feasible=all(feasible(d) for m in primary for d in m['splits']['confirmation']['sampled']['deletion_cost_vectors'])
    point_business=empirical and sampled_leaveout_feasible and all(m['splits']['confirmation']['greedy']['business_screen'] for m in primary)
    recent_supported=contrasts[0]['interval_supports_time_improvement'] and contrasts[0]['all_seeds_time_improve']
    all_three_primary_baselines=all(c['interval_supports_time_improvement'] and c['all_seeds_time_improve']
        and c['all_leave_one_external_time_improve'] for c in contrasts[:3])
    bc_fit=all(index[f'BC_VQ_seed{s}']['BC_fit_hint_passed'] for s in SEEDS)
    bc_eligible=all(index[f'BC_VQ_seed{s}']['deployment_qualification']['deployment_qualified'] for s in SEEDS)
    ec_eligible=next(r for r in rule_results if r['rule']=='EC4')['splits']['confirmation']['side_feasible']
    rl_increment=point_business and recent_supported and all_three_primary_baselines and bc_fit and bc_eligible and ec_eligible
    vq_c=contrasts[3]
    noVQ_eligible=all(index[f'R_noVQ_seed{s}']['deployment_qualification']['deployment_qualified'] for s in SEEDS)
    vq_increment=point_business and noVQ_eligible and vq_c['all_seeds_time_improve'] and vq_c['interval_supports_time_improvement'] and vq_c['all_leave_one_external_time_improve']
    result=dict(comparison_completed=True,primary_method='R_VQ',primary_dual_policy_empirical_qualified=empirical,
        primary_point_business_screen=point_business,primary_sampled_leaveout_side_feasible=sampled_leaveout_feasible,
        R_noVQ_dual_policy_eligible=noVQ_eligible,primary_recent_interval_support=recent_supported,
        RL_independent_increment_in_this_study=bool(rl_increment),VQ_increment_in_this_study=bool(vq_increment),
        strong_combined_mainline_supported=bool(rl_increment and vq_increment),BC_fit_hint_all_passed=bc_fit,
        non_RL_comparator_qualification=dict(BC=bc_eligible,EC4=ec_eligible),
        real_task_near_optimality_established=False,population_or_absolute_SLA_certified=False,
        G8_original=False,stop_after_terminal_comparison=True,no_automatic_extension=True)
    write(OUT/'model_results.json',models);write(OUT/'rule_results.json',rule_results)
    write(OUT/'contrasts.json',dict(contrasts=contrasts,side_intervals=side_intervals,
        bootstrap=10000,seed_blocks=3,external_realization_blocks=32,MC_repeats_not_independent_cases=True))
    write(OUT/'scientific_decision.json',result)
    return result,models

def make_report(budget,records,stage,failure,result,models):
    counts=Counter(r['metadata']['kind'] for r in records)
    report=f'''# 已登记终局公平对照：执行与结论

2026-10-16。按用户明确授权执行。题目、物理场景、H、64ms完整FLUSH、12机会控制范围、旧分支/v2停止保持。旧累计578次启动保留，不恢复旧580次预算。

## 执行、接入与预算

阶段：**{stage}**；新增启动{budget.count}/2700次，新增完成并审计{len(records)}次；总历史启动{578+budget.count}次。运行耗时{budget.elapsed():.3f}秒/7200秒。失败调用计费，无自动重试。

分类计数：{dict(counts)}。优化器尝试/步数：{budget.optimizer_counts}。完成并审计的新轨迹保存实际序列化公开报文登记和ReleasedReport、末端水位及DTO哈希；回报来自独立消费者，不取私有裁判返回值。

'''
    if failure:
        report+=f"停止原因：`{failure['error']}`，阶段`{failure['stage']}`。已严格停止，未自动修补或补跑。缺失的训练、固定政策评价、泛化和独立增量均为未知；本次属于实施/接口未完成或预算未完成，不能据此否定RL。\n\n"
    if result is None:
        report+='## 科学结论\n\n完整对照未完成。RL/VQ收益、双政策资格及单样本依赖未作完整判定，保持未知。已完成资料仅作为部分执行证据，不用有利子集作胜负结论。\n\n'
    else:
        report+=f'''## 主要判定

R+VQ三个种子双政策经验资格：{result['primary_dual_policy_empirical_qualified']}；greedy原业务筛查：{result['primary_point_business_screen']}；相对recent调整后区间支持：{result['primary_recent_interval_support']}。

本研究内RL独立增量：**{result['RL_independent_increment_in_this_study']}**；VQ增量：**{result['VQ_increment_in_this_study']}**；两者共同支撑主线：**{result['strong_combined_mainline_supported']}**。BC拟合提示全部达标：{result['BC_fit_hint_all_passed']}。总体/绝对SLA与真实任务近最优均未建立，原G8保持未通过。

“未建立”包括违反资格、实质收益不足或统计证据不足，具体由逐项结果区分；不等于一般RL无效。原/修复差异只解释既有修复包整体，不拆分系数与门的单独因果效果。

## 逐种子完整政策结果

下表时间和旁残差均为相对匹配recent的pp；采样为同实现两次完整执行先分别算成本后平均。资格为有限确认32实现的双政策经验非劣，非总体安全证明。

|模型|确认greedy时间差|确认采样时间差|greedy最大旁残差|采样最大旁残差|双政策资格|greedy确认−训练相对差|删最有利后greedy时间差|
|---|---:|---:|---:|---:|---|---:|---:|
'''
        for m in models:
            g=m['splits']['confirmation']['greedy'];s=m['splits']['confirmation']['sampled']
            row=[m['id'],f"{float(g['mean_cost_delta_pp'][0]):.8f}",f"{float(s['mean_cost_delta_pp'][0]):.8f}",
                f"{float(g['max_positive_side_residual_pp']):.8f}",f"{float(s['max_positive_side_residual_pp']):.8f}",
                m['deployment_qualification']['status'],f"{float(m['generalization_relative_cost_gap_pp']['greedy'][0]):.8f}",
                f"{float(g['delete_best_cost_vector'][0]):.8f}"]
            report+='|'+'|'.join(row)+'|\n'
        report+='\n完整向量、随机重复波动、两种政策泛化、逐一删除样本、基线拟合与多重比较区间保存在JSON，不用表中单指标替代共同判据。\n\n'
    report+='''## 证据边界与停止

公开报告仍是原研究假设，本次验证代码接入，不证明现实空口自然具有该信令。所有对照均使用同一H和最终非劣要求；原算法内部门保留作为控制，不放宽最终资格。BC教师仅用公开状态，标签和拟合成本单列，不将BC自动视作不可部署上界。

确认实现晚于全部权重与源码封存生成，不能复用旧开发验证集冒充确认。三种子、32外生实现和两次动作重复不证明功效充分；分块bootstrap区间仅为近似，不把报文或MC重复当独立样本。

到此终止本次作业，不增加机制、超参数、场景、种子或训练轮数。原停止记录和失败成本保留；结果未达到条件时不改变题目目标或比较口径保住RL优势。

## 主要文件

协议：docs/G8_RL_TERMINAL_FAIR_COMPARISON_V1_PROTOCOL.md；执行包：research/g8_rl_terminal_fair_v1。

artifacts/g8_rl_terminal_fair_v1中的entry.json与source_seal.json记录开工前绑定；counter和completed逐次计费；每份runs/*.json.gz保留物理裁判、公开线缆消息、actor哈希及全部动作；public_ingress_gate.json记录4次技术门；commitments与updates保存采样前系数及全部已尝试回溯；weights_seal.json先于private_confirmation_tapes.json。

完整执行时model_results.json、rule_results.json、contrasts.json和scientific_decision.json分别记录完整政策、规则、预定比较和研究判定。失败时相应文件可以缺失，缺失不填0。decision.json、failure.json（如有）及交付清单/回执记录严格停止和历史输入未变。
'''
    report=report.replace('协议：docs/G8_RL_TERMINAL_FAIR_COMPARISON_V1_PROTOCOL.md；执行包：research/g8_rl_terminal_fair_v1。',
        f'协议：[冻结协议]({(BASE/"docs/G8_RL_TERMINAL_FAIR_COMPARISON_V1_PROTOCOL.md").as_posix()})；执行包：[入口]({(BASE/"research/g8_rl_terminal_fair_v1/run.py").as_posix()})。')
    with REPORT.open('x',encoding='utf-8') as stream:stream.write(report)
