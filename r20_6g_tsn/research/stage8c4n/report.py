"""Presentation only; reads registered analysis without choosing policies."""
from collections import defaultdict
import statistics as st
from .common import *
from .analyze import num,avg,adverse

NAMES={'B0':'Structured teacher','B1':'Vanilla RL','B2':'H-masked RL','B3F':'VQ feature-only RL',
       'B3':'VQ-guided RL','B4':'Full guided RL','B5':'Behavior Cloning','B6':'On-policy distillation'}

def main():
    a=read(OUT/'analysis.json');b=read(OUT/'benchmark.json');c=read(CONFIG)
    core=read(OUT/'C1_original_contract_check.json')
    percent=lambda x:'N/A' if x is None else f'{num(x)*100:.4f}%'
    dec=lambda x:'N/A' if x is None else f'{num(x):,.3f}'
    yes=lambda x:'通过' if x else '未通过'
    table=['|方法|OT|平均SLA excess|worst-flow miss|availability excess|SLA满足比例|逐seed/config观测NI|',
           '|---|---:|---:|---:|---:|---:|---|']
    teacher=a['teacher_all'];table.append('|B0 Teacher|'+'|'.join(percent(teacher[k]) for k in ('on_time_ratio','average_excess','worst_flow_miss','time_excess','satisfied_ratio'))+'|reference|')
    for r in a['methods']:
        m=r['all'];table.append('|'+r['variant']+' '+NAMES[r['variant']]+'|'+'|'.join(percent(m[k]) for k in ('on_time_ratio','average_excess','worst_flow_miss','time_excess','satisfied_ratio'))+'|'+yes(r['observed_NI_all_seed_config'])+'|')
    validtable=['|方法|validation OT|validation SLA excess|validation worst-flow|validation availability excess|OT seed std|worst seed OT|',
                '|---|---:|---:|---:|---:|---:|---:|']
    for r in a['methods']:
        s=next(q for q in a['seed_stability'] if q['variant']==r['variant'] and q['split']=='validation')['metrics']['on_time_ratio']
        validtable.append('|'+r['variant']+'|'+'|'.join(percent(r['validation'][k]) for k in ('on_time_ratio','average_excess','worst_flow_miss','time_excess'))+'|'+percent(s['std'])+'|'+percent(s['min'])+'|')
    sampletable=['|方法|seed42|seed7|seed19|','|---|---:|---:|---:|']
    for v in c['variants']:
        vals=[]
        for seed in c['seeds']:
            q=next(q for q in a['sample_efficiency'] if q['variant']==v and q['seed']==seed)
            vals.append(str(q['N_env'])+' @episode'+str(q['checkpoint_episode']) if q['achieved'] else '未达；右删失 '+str(q['censored_at']))
        sampletable.append('|'+v+'|'+'|'.join(vals)+'|')
    auctable=['|方法|validation OT AUC mean±seed std|SLA excess AUC|worst-flow AUC|availability excess AUC|',
              '|---|---:|---:|---:|---:|']
    for v in c['variants']:
        rr=[q['validation'] for q in a['AUC'] if q['variant']==v];oo=[q['on_time_ratio'] for q in rr]
        auctable.append('|'+v+'|'+percent(st.mean(oo))+' ± '+percent(st.stdev(oo))+'|'+
            '|'.join(percent(avg(q[k] for q in rr)) for k in ('average_excess','worst_flow_miss','time_excess'))+'|')
    costtable=['|方法（三seed均值）|own training steps|teacher collection steps|Σt Z|Σt Y ticks|positive avg exploration cost|positive time cost ticks|',
               '|---|---:|---:|---:|---:|---:|---:|']
    for v in c['variants']:
        rr=[q for q in a['training_costs'] if q['variant']==v]
        costtable.append('|'+v+'|'+'|'.join(dec(avg(q[k] for q in rr)) if v!='B5' or k in ('own_N_env','teacher_N_env') else 'N/A（无自身探索）'
            for k in ('own_N_env','teacher_N_env','sum_t_Z','sum_t_Y_ticks','positive_average_cost','positive_time_cost_ticks'))+'|')
    structural=['|方法（三seed×六配置合计）|非空决策|H error|last-opportunity error|retry error|critical mask error|joint disagreement / joint states|high-regret error / 非空决策|teacher top-gap>1/20状态数|',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for v in c['variants']:
        rr=[q for q in a['structural_errors'] if q['variant']==v]
        sm=lambda k:sum(q.get(k,0) for q in rr)
        structural.append('|'+v+'|'+'|'.join(str(sm(k)) for k in ('nonempty','H_errors','last_errors','retry_errors','critical_errors'))+
            f"|{sm('joint_disagreement')}/{sm('joint_states')}|{sm('high_regret_disagreement')}/{sm('nonempty')}|{sm('high_regret_states')}|")
    trainingstruct=['|方法（三seed全训练轨迹）|H error|last-opportunity error|retry preservation error|critical mask error|',
                    '|---|---:|---:|---:|---:|']
    for v in c['variants']:
        rr=[read(p)['structure'] for p in (OUT/v).glob('seed*/trajectory*.json')]
        trainingstruct.append('|'+v+'|'+'|'.join(str(sum(q.get(k,0) for q in rr)) if rr else 'N/A（无自身探索）'
            for k in ('H_errors','last_errors','retry_errors','critical_errors'))+'|')
    timing=['|controller|matched teacher mean ms|student mean ms|mean speedup（均值之比）|逐配置/seed最小P95 speedup|deployment NI|Amortization|',
            '|---|---:|---:|---:|---:|---|---|']
    for v in ('B4','B5','B6'):
        rr=[q for q in b['rows'] if q['variant']==v]
        tt=avg(q['teacher']['mean_ns'] for q in rr)/1e6;ss=avg(q['student']['mean_ns'] for q in rr)/1e6
        ni=all(q['upper_CI_pass'] for q in a['non_inferiority'] if q['variant']==v)
        timing.append(f'|{v}|{tt:.4f}|{ss:.4f}|{tt/ss:.3f}|{min(q["p95_speedup"] for q in rr):.3f}|{yes(ni)}|{yes(a["Amortization_Benefit"][v])}|')
    perconfig=['|配置|Teacher OT|B4 OT|BC OT|B6 OT|B4 mean SLA excess−teacher|B4 worst-flow−teacher|B4 availability excess−teacher|B4 seed配对NI上界|',
               '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for sid in c['train']+c['validation']:
        teacherrow=read(OUT/'teacher'/f'{sid.split("/")[-1]}.json')['metrics']
        rr={v:[read(OUT/v/f'seed{s}'/f'eval6_{sid.split("/")[-1]}.json') for s in c['seeds']] for v in ('B4','B5','B6')}
        delta=lambda k:avg(num(q['metrics'][k])-num(teacherrow[k]) for q in rr['B4'])
        nir=next(q for q in a['non_inferiority'] if q['variant']=='B4' and q['config']==sid)
        perconfig.append('|'+sid.split('/')[-1]+'|'+percent(teacherrow['on_time_ratio'])+'|'+
            '|'.join(percent(avg(q['metrics']['on_time_ratio'] for q in rr[v])) for v in ('B4','B5','B6'))+'|'+
            '|'.join(percent(delta(k)) for k in ('average_excess','worst_flow_miss','time_excess'))+'|'+yes(nir['upper_CI_pass'])+'|')
    bounds=read(ROOT/'artifacts/stage8c4h/analysis.json')['physical_bounds']
    boundtable=['|既有V2配置|无损无线OT容量上界|同时满足平均SLA所需OT|该必要容量条件|',
                '|---|---:|---:|---|']
    for q in bounds:
        boundtable.append(f"|{q['scenario'].split('/')[-1]}|{q['perfect_radio_on_time_upper']}|{q['minimum_OT_for_all_average_SLAs']}|"+
            ('满足必要条件，非可行性充分证明' if q['all_average_SLAs_simultaneously_possible_by_bound'] else '不满足，平均SLA联合不可行')+'|')
    closedtable=['|对照/validation配置|RL减少SLA excess（三seed均值）|自然shift/债务/错误修复（三seed）|注册closed-loop门槛|',
                 '|---|---:|---|---|']
    for q in a['RL_supervision_comparisons']:
        closedtable.append('|'+q['other']+'/'+q['config'].split('/')[-1]+'|'+percent(q['paired_SLA_excess_improvement']['mean'])+'|'+str(q['natural_shift_debt_error_correction'])+'|'+yes(q['qualified'])+'|')
    collapse=defaultdict(int);severe=defaultdict(int);trainingcat=defaultdict(int)
    for q in a['checkpoint_catastrophic_regressions']:collapse[q['variant']]+=1
    for q in a['severe_teacher_regressions']:severe[q['variant']]+=1
    for q in a['training_costs']:trainingcat[q['variant']]+=q['stochastic_training_catastrophes']
    catastrophe=['|方法|相邻checkpoint回退次数|相对teacher严重退化的eval cell|训练严重退化episode|',
                 '|---|---:|---:|---:|']
    catastrophe += [f'|{v}|{collapse[v]}|{severe[v]}|{trainingcat[v] if v!="B5" else "N/A"}|' for v in c['variants']]
    necessary=a['RL_independent_necessity'];admission=a['mechanism_admission']
    lines=[
        '# Stage 8C-4N结果：结构引导学习、策略摊销与RL必要性',
        '', '2026-10-06；课题《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。',
        '',f'**N1通过；N2注册预算完成；机制准入={admission}；RL独立必要性={yes(necessary)}；G8=false。**',
        'S/R/adaptive RL历史No-Go保持；不创建V3，不进入8C-5。所有结果限既有development V2六配置/固定TB tapes/三policy seed。',
        '', '六配置等权、三seed等权；availability按Class A正确计量。混合均值不代替逐配置/逐流验收。',
        '',*table,'',*validtable,'',*perconfig,'',
        '继承4H已有容量证据，以下不是训练结果产生的新分类，也未据此改split或gate。四个配置平均SLA联合不可行；本轮做相对teacher NI，不能据此宣称可行区样本复杂度或全SLA保障。',
        '',*boundtable,'',
        '### 1. RL目标为何从性能增量调整为学习机制？',
        '4系列尤其4M已关闭当前确定模型的稳定增量/adaptation准入。本轮独立检验结构能否减少学习错误和探索成本、将teacher决策摊销，以及回报是否提供纯模仿之外的价值；没有撤销旧No-Go。',
        '### 2. Teacher具体结构是什么？',
        '原异构Z/Y合同债务、公开deadline/重传/CQF可达性H、冻结四机会optimized exact O联合ΔX/ΔU，按Σ[ZΔX−YΔU/T²]选合法动作，EDF/ID tie。因果公开状态，无未来TB/arrival真值，不是全局DP oracle。',
        '### 3. Student在线输入有哪些？',
        '27维每候选物理/合同/H与有界Z、Y/T、Class A/time-safe/report状态特征，加27维候选均值池化。54→32→16→1共享网络，硬mask；没有exact O坐标、score或future/config ID。B1/B2分别删去H/VQ信息，B3F同信息仅feature。',
        '### 4. Exact O是否只在训练使用？',
        'Student部署调用0。O用于teacher训练数据、自身轨迹完成后的标签，以及评估轨迹完成后的离线结构审查；teacher参考部署仍计算O。因此“训练期privileged guidance”成立，需同时披露评估离线审查，不能说整个实验只训练阶段运行O。',
        '### 5. H如何成为hard safety mask？',
        '公开日历计算H_now/H_skip；最后成功机会tier0优先、重传保存tier1其次，再tier2。tier0/1禁idle，只允许对应tier；softmax前置−∞，网络无法覆盖。多个紧包冲突只能选保护集合内动作，不能保证同时保存全部包。',
        '### 6. VQ怎样显式引导而非普通feature？',
        'B3用异构Z/Y的明确排序标签产生CE梯度；B4用Z/Y×联合机会的teacher CE。B3F与B3/B4同student features/mask但没有引导loss，另有B2区分H作用。保守解析dominance mask计入结构，不将所有变化单独归于CE或VQ。',
        '### 7. Guidance loss是什么？',
        '仅加权action cross entropy w·(−logπ(aT))；关键/high-confidence权重1，free=.1。B4为PPO+λ/2·(自身标签CE+静态teacher CE)，λ固定线性1→.2，共六轮。B3无O；BC仅静态CE；B6有自身标签但无reward。固定环境reward和cost在报告后释放，G不充作reward。',
        '### 8. Critical/free区域如何定义？',
        'Critical=H最后/重传保存、唯一合法动作或解析区间strict dominance；High-confidence=其余teacher top gap>1/20；Free=其余near-tie。Critical mask永不anneal。teacher非唯一时允许合法不同选择；联合disagreement不是自动错误。',
    ]
    for i,v in ((9,'B1'),(10,'B2'),(11,'B3'),(12,'B4'),(13,'B5')):
        m=next(q for q in a['methods'] if q['variant']==v)
        lines += [f'### {i}. {NAMES[v]}表现？',
            f"六配置/三seed OT={percent(m['all']['on_time_ratio'])}，SLA excess={percent(m['all']['average_excess'])}，worst-flow={percent(m['all']['worst_flow_miss'])}，availability excess={percent(m['all']['time_excess'])}。最终逐seed/config观测NI{yes(m['observed_NI_all_seed_config'])}；其余完整表见上。"]
    lines += [
        '### 14. 各方法sample efficiency？','包含teacher collection成本，初始、三轮、六轮只在注册检查点检查所有validation配置NI：','',*sampletable,'',
        '未达为右删失；重复同TB tape不是独立环境样本。BC无自身环境交互，其7680 teacher样本重复训练不记成新增N_env。',
        '### 15. Learning curve AUC？',
        '归一化注册更新预算的0/3/6 trapezoid；以下是validation曲线，lower-is-better指标保留其原方向。BC的N_env恒定，因此不能解释成BC环境步数AUC。','',*auctable,'',
        '### 16. Seed stability？',
        'mean/std/worst seed按三policy seed、配置等权计算，上方validation表及analysis.seed_stability包含全部五指标和描述性95% t区间。三seed不能认证未知traffic的稳定性，0方差分母不记为改善。',
        '### 17. Catastrophic regression？','',*catastrophe,'',
        '回退相对前一注册checkpoint；严重teacher差距单列，训练stochastic episode单列。无额外seed、重启选择或最好checkpoint替换。',
        '### 18. 训练期间Z/Y债务？','',*costtable,'',
        'Z为packet债务、Y为ticks，分开累积，final/max/轨迹在各trajectory文件。BC没有自身探索，N/A不能写成BC的物理债务为0。',
        '### 19. SLA exploration cost？',
        '上表按实际released positive average/time channel核算；真实miss/U、mean training excess、availability、worst-flow、SLA满足比例保留在trajectory.metrics/探索原始字段。学习收益判定使用冻结25%门槛，没有按终点重新缩放或改reward。',
        '### 20. Critical结构错误率？','最终checkpoint完整closed-loop评估：','',*structural,'',
        '探索期间的硬结构违规另列：','',*trainingstruct,'',
        '高regret误选也可能发生在top两动作near-tie但选择了较差第三动作的状态，因此其分母使用全部非空决策，不能误用teacher top-gap状态数。训练轨迹H检查覆盖全探索；全O/regret审查覆盖注册checkpoint评估及B4/B6的自身标签轨迹，未宣称所有方法每个训练步都有O审查。',
        '所有采用mask的方法H/last/retry/critical违规均应为0；联合机会或teacher disagreement本身不能判为违反结构。C1原合同/历史反例作为固定诊断另报：','',
        '|方法|三seed C1 teacher-disagreement|strict高regret error|平均fixed-teacher regret|H违规|','|---|---:|---:|---:|---:|',
    ]
    for v in c['variants']:
        rr=[q for q in core['rows'] if q['variant']==v]
        lines.append(f'|{v}|{sum(q["teacher_disagreement"] for q in rr)}/3|{sum(q["strict_error"] for q in rr)}/3|{avg(q["teacher_regret"] for q in rr):.6f}|{sum(q["H_error"] for q in rr)}|')
    lines += [
        '', 'C1不加入训练/validation；fixed continuation teacher不等于DP最优策略。注册helper最初沿用了当前B epsilon=.2、N=M=0，故benchmark.core_C1只是原timing/Z几何，不是原历史的完整复现。最终发现此fixture身份错误，保留该结果，并在C1_original_contract_check恢复legacy epsilon=.1、原可实现历史和N/M；上表使用修正核对。policy更新0，业务场景/准入判据未改，明确标posthoc工程修正。',
        '### 21. RL是否比BC减少closed-loop compounding error？',
        f"注册Closed-loop Benefit {yes(a['Closed_loop_Benefit'])}。必须同时对B5和reward-free B6过门槛，排除仅on-policy标签优势；自然shift、三时段错误、debt drift均在analysis和benchmark.openloop保留。TV变化本身不是compounding error的证明。",'',*closedtable,'',
        '### 22. Cross-configuration generalization？',
        '完整normal/joint/stress训练，phase/availability/recovery验证，未随机拆窗口。上方validation表与逐配置表是实际跨配置结果；不是held-out认证。是否改善必须结合worst-flow和availability，不能以mean OT代替。',
        '### 23. Student能否不依赖exact O在线推理？',
        '已验证可以：policy数值接口无O，select不实例化O，每个evaluation online O调用0；离线审查和teacher标签隔离。其代价与性能是否合格是另一个必须通过的问题。',
        '### 24. Student与teacher推理成本？','',*timing,'',
        '单CPU单线程，同公开状态、相同实测observer提取成本，包含H/dominance/features/tensors/forward/greedy。实时RAN部署未认证。',
        '|controller|参数量|double参数bytes|Python每调用peak bytes|','|---|---:|---:|---:|',
    ]
    for q in b['memory']:lines.append(f"|{q['controller']}|{q['parameters']}|{q['parameter_bytes']}|{q['Python_call_peak_bytes']}|")
    lines += [
        '', 'Python peak与参数bytes分别报告，不是完整torch native/device/process内存。',
        '### 25. Student相对teacher是否满足NI？',
        f"B4逐seed/config观测NI={yes(a['observed_final_safety_B4'])}；每配置seed配对上95%界NI={yes(a['paired_seed_CI_NI_B4'])}。注册margin：OT 1pp、SLA excess .5pp、worst-flow 1pp、availability .01pp、SLA满足比例0。全部42方法/config检验原值在analysis.non_inferiority，未事后改margin。",
        '### 26. VQ guidance是否带来Learning Benefit？',
        f"冻结综合Learning Benefit={yes(a['Learning_Benefit'])}。相对B1/B2/B3F过程比较如下；B3及B3F另列，不将结构联合效果单独归于Z特征。",
        '', '|对照|三个seed OT AUC差(pp)|positive average cost减少比例|OT std减少比例|总样本减少比例|过程门槛|',
        '|---|---|---|---:|---|---|',
    ]
    for q in a['learning_comparisons']:
        vals=lambda xx:', '.join('N/A' if y is None else f'{y*100:.3f}%' for y in xx)
        lines.append('|'+q['other']+'|'+vals(q['OT_AUC_deltas'])+'|'+vals(q['average_exploration_reductions'])+'|'+percent(q['OT_seed_std_reduction'])+'|'+vals(q['total_sample_reductions'])+'|'+yes(q['process_gain'])+'|')
    lines += [
        '### 27. Amortization Benefit是否存在？',
        ', '.join(v+'='+yes(q) for v,q in a['Amortization_Benefit'].items())+'。O-free只证明消除了计算依赖；必须同时满足成本speedup和逐配置NI。BC即使满足也只能说明监督摊销足够，不能证明RL必要。',
        '### 28. Closed-loop Benefit是否存在？',
        yes(a['Closed_loop_Benefit'])+'。采用冻结双监督对照门槛；第21项给出逐config/seed差距和自然shift/debt/error条件。',
        '### 29. RL相对监督学习是否有独立必要性？',
        yes(necessary)+'。'+('仅在本次有限development证据下成立，不是一般理论。' if necessary else '本轮不能将网络学到teacher、on-policy标注或H mask收益包装成RL独有价值；不再启动新的RL角色搜索。'),
        '### 30. 是否进入Stage 8C-5？','否。本轮是有限学习机制审查，未授予8C-5准入，旧增量No-Go不撤销。',
        '### 31. 是否创建V3？','否。只重用既有development V2，不改变其生成配置、旧结果或认证集。',
        '### 32. 第二创新点如何表述？',
        '可表述为：“针对6G-TSN混合流异构SLA与反馈—重传—CQF联合机会耦合，利用虚拟队列、deadline可达性和联合服务机会构造可审计结构化调度引导，并分析其适用边界。”不能声称稳定击败所有结构/统计规则或RL显著提升。',
        '### 33. 第三创新点能否形成？',
        ('可提出有限development支持的结构引导学习机制，但需要独立后续认证才可作推广性能成果。' if necessary else '不能写成已经成功的“RL降低样本复杂度、闭环摊销并改善泛化”成果。可以写结构引导学习、监督对照、计算摊销和RL必要性边界分析的系统证据，明确正/负结果。'),
        '### 34. 当前题目是否仍有充分证据支撑？',
        ('本轮提供有限机制证据，仍缺held-out认证，题目不等于性能验收。' if necessary else '作为研究过程题目可以保留，但“强化学习”作为已成立的核心方法/性能创新关键词证据不足。应正式评估去除该核心关键词；候选题目为《面向6G-TSN混合流的虚拟队列与联合服务机会结构化调度研究》。这是命名建议，未改既定课题文件或历史记录。'),
        '### 35. G8为何状态？',
        '继续false。N1实施准入、完整预算和负结果证据闭合均不等于创新验收。G1～G7继承原凭证并复核受保护哈希；无held-out语义访问、无V3、无8C-5。',
        '', '## 凭证和限制',
        'entry/N1_review：训练前设计与历史保护；teacher_data及manifest：共享数据；各方法seed目录：三checkpoint、六update、完整evaluation；benchmark/analysis：成本和冻结判据；N1/N2 tests、review、evidence_manifest：独立检查与封存。',
        'B6不是完整DAgger复现；B4的λ退火相对无PPO监督loss的缩放并非完全相同，因此即使出现正差也需谨慎归因。本轮负结果不证明所有可选architecture/loss/RL均不可能，但按照预设失败边界不再搜索。',
        '固定teacher tapes和同tape重复限制样本复杂度及外部分布结论。三个policy seeds只作开发机制观察；teacher agreement、TV、训练mean变化均须结合系统多指标。内存未测完整native allocator，时延不认证RAN实时条件。',
        '封存首次回归在64+31个结构测试通过后，四个旧内核模块因本轮工具直接导入torch/numpy而被迁移依赖边界挡在setUpClass。原失败日志保留在engineering_import_repair/N2_tests_initial_failure.json；随后将库访问置于rl_training运行时接口，保留原源码snapshot，AST/文本审计确认执行代码只改import，common仅增加修复凭证核查。训练权重、数值证据、loss/H/O/features/配置/预算/margin不变；receipt记录原/修复sha和准备规则恢复。重新运行受影响检查后才封存。',
    ]
    import re
    report='\n'.join(lines)+'\n'
    report=re.sub(r'^(#{1,3} .+)$',r'\n\1\n',report,flags=re.M)
    (ROOT/'docs/STAGE8C4N_RESULTS.md').write_text(report,encoding='utf-8')
    index='''# Stage 8C-4N执行索引

独立后继；历史正式索引与凭证不回写。

- STAGE8C4N_PROTOCOL.md / configs/stage8c4n.json：训练前冻结设计。
- STAGE8C4N_RESULTS.md：35项回答、各配置与各方法结果。
- artifacts/stage8c4n/entry.json / N1_tests.json / N1_review.json：N1及历史保护。
- teacher/、teacher_data.pt、teacher_dataset_manifest.json：共享teacher数据。
- B1/B2/B3F/B3/B4/B5/B6各seed目录：训练与0/3/6checkpoint、eval、complete。
- benchmark.json / analysis.json：计算成本、结构和闭环审查、注册门槛。
- C1_original_contract_check.json：保留原helper诊断后的原合同/历史身份修正，无策略更新。
- learning_curves.png / training_debt.png：静态科学图，数字以analysis为准。
- N2_tests.json / review.json / evidence_manifest.json：验收证据。
- engineering_import_repair/：首轮依赖隔离失败、原源码、import-only修复和数值证据不变审计。

复现顺序：test_design → common.freeze（禁止重复覆盖）→ preflight
→ run（固定预算，唯一目录）→ benchmark → analyze → report → plots
→ test_evidence → review。已有完整run不能重复追加训练。

N2不是重新搜索RL性能增量；G8=false，held-out封存，不进8C-5，不建V3。
'''
    (ROOT/'docs/STAGE8C4N_EXECUTION_INDEX.md').write_text(index,encoding='utf-8')
    print('35 answers and execution index written',flush=True)

if __name__=='__main__':main()
