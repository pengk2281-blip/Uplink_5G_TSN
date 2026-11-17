import csv
from .common import *


def summarize(case,full):
    d=case.data;root=d.root;chosen=case.choose(root);optimal=full['policy'][str(root)]
    names=('time','average','worst','missed','unsatisfied')
    decisive='same_as_full_control' if chosen==optimal else next((names[j] for j in range(5) if case.Q[root][chosen][j]!=case.Q[root][optimal][j]),'tie')
    return dict(label=case.label,plan=d.plan,seed=d.seed,init=case.init,method=case.method,censor=case.censor,
        reused=False,primary=case.init==1 and case.method=='M_seen' and not case.censor,
        root_action=chosen,root_decisive_component=decisive,policy_hash=digest(case.policy()),stats=dict(case.stats),
        roots=[dict(action=a,Q=case.Q[root][a],visits=case.N[root][a],initial_mass=case.B[root][a],event_weight=case.W[root][a],
            gap_below_common=d.common-case.Q[root][a][0]) for a in d.layout[root]])


def interactions(records):
    index={(r['plan'],r['seed'],r['init'],r['method'],r['censor']):r for r in records};rows=[]
    for k in (1,2):
        for seed in SEEDS:
            try:cells={(i,m):index[k,seed,i,m,False] for i in (0,1) for m in ('M_all','M_seen','A_log')}
            except KeyError:continue
            first=cells[0,'M_all'];values={(i,m):{x['action']:F(x['Q'][0]) for x in r['roots']} for (i,m),r in cells.items()}
            for a in values[0,'M_all']:
                init_all=values[1,'M_all'][a]-values[0,'M_all'][a]
                init_seen=values[1,'M_seen'][a]-values[0,'M_seen'][a]
                rows.append(dict(plan=k,seed=seed,action=a,initial_effect_M_all=init_all,initial_effect_M_seen=init_seen,
                    seen_effect_I0=values[0,'M_seen'][a]-values[0,'M_all'][a],
                    seen_effect_I1=values[1,'M_seen'][a]-values[1,'M_all'][a],
                    initial_support_interaction=init_seen-init_all,
                    A_log_minus_M_seen_I0=values[0,'A_log'][a]-values[0,'M_seen'][a],
                    A_log_minus_M_seen_I1=values[1,'A_log'][a]-values[1,'M_seen'][a]))
    rare=[]
    for method in ('M_all','A_log'):
        try:a=index[2,43,0,method,False];b=index[2,43,0,method,True]
        except KeyError:continue
        old={x['action']:x for x in a['roots']};new={x['action']:x for x in b['roots']}
        rare.append(dict(method=method,original_root_action=a['root_action'],censored_root_action=b['root_action'],
            roots=[dict(action=act,original_time=F(old[act]['Q'][0]),censored_time=F(new[act]['Q'][0]),
                original_minus_censored=F(old[act]['Q'][0])-F(new[act]['Q'][0]),
                original_event_weight=F(old[act]['event_weight']),censored_event_weight=F(new[act]['event_weight'])) for act in old]))
    return rows,rare


def deliver(budget,bindings,records,audits,stage,failure):
    done=failure is None and len(records)==44 and len(audits)==38 and budget.replays==38 and budget.passes==86
    primary=[r for r in records if r.get('primary')]
    primary_pass=done and len(primary)==6 and all(r.get('evaluation',{}).get('success',False) for r in primary)
    contrasts,rare=interactions(records)
    decision=dict(completed=done,stage=stage,failure=failure,primary_variant='I1_M_seen',primary_pass=primary_pass,
        primary_seed_results=[dict(plan=r['plan'],seed=r['seed'],success=r.get('evaluation',{}).get('success'),
            feasible=r.get('evaluation',{}).get('strictly_feasible'),time_gain_pp=r.get('evaluation',{}).get('time_gain_pp')) for r in primary],
        stop=True,stop_reason='correctness_or_budget_stop' if failure else 'frozen_matrix_complete',
        no_best_variant_substitution=True,expand_real_training=False,new_model_paths=0,new_real_task_executions=0,
        old_real_task_count=578,old_branch_stopped=True,old_v2_stopped=True,G8_original=False,
        replays=budget.replays,reused_baselines=6,estimator_backups=budget.backups,audit_backups=budget.audit_backups,
        graph_passes=budget.passes,seconds=budget.elapsed(),RL_independent_advantage_proven=False)
    write(OUT/'cell_results.json',rational(records));write(OUT/'factor_interactions.json',rational(contrasts))
    write(OUT/'rare_label_contrasts.json',rational(rare));write(OUT/'audit.json',dict(passed=done,cases=audits))
    write(OUT/'decision.json',rational(decision))
    with (OUT/'all_cells.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['label','plan','seed','init','method','censor','reused','primary','strict_feasible','gain_pp','gap_pp','success'])
        for r in records:
            e=r.get('evaluation',{});writer.writerow([r['label'],r['plan'],r['seed'],r['init'],r['method'],r['censor'],r['reused'],r['primary'],
                e.get('strictly_feasible'),e.get('time_gain_pp'),e.get('certified_gap_pp'),e.get('success')])
    def fmt(v):return '未定义' if v is None else f'{float(F(v)):.12g}'
    text=['# 冻结路径因素分离：预定主候选与逐种子交互','',
        '2026-10-16。严格执行2026-10-15冻结协议。固定六份128路径及原图/H/成本，不生成新路径，不运行真实任务训练；题目、旧分支/v2停止及真实累计578保持。','',
        '## 执行及判据','',
        '时间初值I0=0、I1=1个百分点，四旁初值均0；交叉M_all、M_seen、A_log，加I0/MC与两项第97事件时间标签控制。原I0/M_all六模型及评价直接复用，没有再训练。38个新增估计器各重放128条路径，所有末态先封存，再统一评价，再独立重建。',
        'M_seen仅限制当时备份目标的动作支持；最终贪心仍选全部H。A_log/MC依赖日志续策，不是最优Q真值。两项标签控制不删路径、不改四旁标签，不作为性能竞争者。精确图/最优Q只供隔离评价，没有回灌重放。',
        '预定主修复候选始终为I1/M_seen。正图三种子须原始贪心四旁精确非劣并捕获至少90%原空间；零图三种子须四旁非劣且时间不升。模型回退不算候选成功；不能从其余变体补选赢家。',
        f'执行完整：{done}；主候选全部达标：**{primary_pass}**。','',
        '## 主候选逐种子结果','',
        '|图/种子|四旁严格非劣|时间收益pp|可行认证差距pp|达标|','|---|---|---|---|---|']
    for r in primary:
        e=r.get('evaluation',{});text.append(f'|{r["plan"]}/{r["seed"]}|{e.get("strictly_feasible")}|{fmt(e.get("time_gain_pp"))}|{fmt(e.get("certified_gap_pp"))}|{e.get("success")}|')
    text+=['','## 各方法完整末态（全部保留）','',
        '|图/种子|I0/M_all复用|I1/M_all|I0/M_seen|I1/M_seen主候选|I0/A_log|I1/A_log|I0/MC|',
        '|---|---|---|---|---|---|---|---|']
    idx={(r['plan'],r['seed'],r['init'],r['method'],r['censor']):r for r in records}
    for k in (1,2):
        for seed in SEEDS:
            vals=[]
            for init,method in ((0,'M_all'),(1,'M_all'),(0,'M_seen'),(1,'M_seen'),(0,'A_log'),(1,'A_log'),(0,'MC')):
                e=idx.get((k,seed,init,method,False),{}).get('evaluation',{})
                vals.append('未知' if not e else f'{fmt(e["time_gain_pp"])} / {"可行" if e["strictly_feasible"] else "违约"}')
            text.append(f'|{k}/{seed}|'+ '|'.join(vals)+'|')
    text+=['','表中为时间收益pp/四旁可行性，越大的收益越好。完整五成本、有理残差、原始贪心政策及接受/回退条件见cell_results.json和evaluations。没有评价epsilon行为政策。','',
        '## 初值与后继支持的配对交互','',
        '以下为根时间Q差；精确有理结果保存在factor_interactions.json。交互定义为(I1−I0)在M_seen下的差，减去同差在M_all下的值。它是固定日志计算因素的配对差，不能拆成独立因果百分比或外推在线行为。','',
        '|图/种子/动作|初值效应M_all|初值效应M_seen|M_seen−M_all，I0|M_seen−M_all，I1|交互|','|---|---|---|---|---|---|']
    for r in contrasts:
        text.append(f'|{r["plan"]}/{r["seed"]}/{r["action"]}|{fmt(r["initial_effect_M_all"])}|{fmt(r["initial_effect_M_seen"])}|{fmt(r["seen_effect_I0"])}|{fmt(r["seen_effect_I1"])}|{fmt(r["initial_support_interaction"])}|')
    text+=['','## MC、日志续策与单事件控制','',
        'M_seen与A_log的根差在factor_interactions.json，根Q、初值来源权重和第97事件权重在cell_results.json。正的初值可改变估计，但不是新增时间反馈；MC/A_log能保留观测信息，也不意味着其日志续策成本优于最优控制。','',
        '|备份/根动作|原标签根时间Qpp|替换后根时间Qpp|原−替换|原事件权重|','|---|---|---|---|---|']
    for group in rare:
        for r in group['roots']:
            text.append(f'|{group["method"]}/{r["action"]}|{fmt(r["original_time"])}|{fmt(r["censored_time"])}|{fmt(r["original_minus_censored"])}|{fmt(r["original_event_weight"])}|')
    text+=['',
        '标签控制保留状态、动作、转移、计数与顺序；只改变一次终端时间。其他日志的操作本为恒等，按协议没有重复。该比较只能识别已发生事件的传播；不能从seed42/44没有事件的日志识别增加稀有样本会怎样，也不能把标签被屏蔽解释为稀有反馈不重要。',
        '未访问状态动作仍保留对应初值；所有候选贪心完成在原H上。原数据的行为随历史变化，A_log/MC估计对象与控制型min不同，不能把同精确最优Q的距离当同目标下的无偏误差排名。','',
        '## 研究决策与停止','']
    if not done:text+=['本次发生正确性或资源停止，已完成结果保留；未完成或未通过审计的部分不作成功结论，不修补重跑。']
    elif not primary_pass:text+=['预定主修复候选未满足全部逐种子标准，按协议停止升级。其他诊断变体即使局部更好，也不替换主候选或追认RL优势。']
    else:text+=['预定主修复候选在固定模型及日志上全部达标，仅支持此次局部修复机制；没有独立确认或新行为分布，不能自动升级真实训练。']
    text+=['',
        '本轮不证明真实64ms上限、跨实例泛化、在线样本效率、RL独立增量或VQ效应。所有新估计器复用原三份种子日志，不是38份新的独立环境证据。后续如需新数据，必须另立同场景固定行为/共同随机数协议；当前不执行。',
        f'本轮新增重放{budget.replays}/38，估计更新{budget.backups}/58368，独立审计复算{budget.audit_backups}/58368，全图传播{budget.passes}/96；写报告前{budget.elapsed():.3f}/600秒。包含输入核验、精确评价、独立审计及报告，最终时间见delivery_manifest。新模型路径0、真实任务0，旧累计578不变。','',
        '冻结协议G8_RL_FROZEN_REPLAY_FACTOR_V1_PROTOCOL.md保持原文；本报告记录已执行状态。源码research/g8_rl_frozen_replay_factor_v1；证据artifacts/g8_rl_frozen_replay_factor_v1，含输入、38表/痕迹、封存清单、评价、44单元CSV及配对交互。']
    if failure:text+=['','异常（不自动重试）：','```',str(failure),'```']
    assert not REPORT.exists();REPORT.write_text('\n'.join(text)+'\n',encoding='utf-8')
    for n,h in bindings.items():assert sha(ROOT/n)==h,n
    for p in (REPORT,*OUT.rglob('*')):
        if p.is_file():bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    seconds=budget.elapsed();assert seconds<600
    write(OUT/'delivery_manifest.json',dict(bindings=bindings,completed=done,budget_respected=True,
        charged_seconds_at_delivery=seconds,replays=budget.replays,graph_passes=budget.passes,backups=budget.backups,
        audit_backups=budget.audit_backups,new_model_paths=0,new_real_task_executions=0,primary_pass=primary_pass,old_stops_preserved=True))
    print(dict(completed=done,primary_pass=primary_pass,replays=budget.replays,passes=budget.passes,
        backups=budget.backups,audit_backups=budget.audit_backups,seconds=seconds,report=str(REPORT)),flush=True)
