"""Claim-scoped review package; never adopts a new G8 definition."""
from .common import *

def catalog():
    def claim(i,layer,text,status,evidence,control,limit,wording):
        return dict(id=i,layer=layer,claim=text,status=status,evidence=evidence,control=control,
            counterexample_or_limit=limit,allowed_wording=wording)
    return [
        claim('M1','建模','跨域事件与合同实现','已支持',['docs/G2_MODEL_DECISIONS.md','model/event_engine.py','structured_rl/observer.py'],
            '整数时序路径与因果信息核查','理想同步、单无线域与固定合同；不代表完整6G标准','构建来源可追溯的跨域事件研究模型'),
        claim('M2','建模','相对充分既有时序摘要的新增可辨识信息','未知',['docs/MODEL_BOUNDARY.md','docs/STAGE8_FINAL_RL_RESULTS.md'],
            '同信息预算最近邻摘要','原shadow无独立动作分离；积压相同不是对充分时序摘要的反证','记录模型信息边界，不宣称独立新增状态创新已认证'),
        claim('M3','建模','公开状态充分Markov','未知',['docs/RL_PROBLEM_SUITABILITY.md'],
            '延迟报告/隐藏状态反例','有限相同输入无冲突不证明充分Markov','公开状态充分性未证明'),
        claim('V1','结构引导','Z/Y异构合同债务表达','已支持',['structured_rl/observer.py','docs/STAGE8C4L_RESULTS.md'],
            '经典反射债务与有限会话比例区分','有限episode/reset不能证明长期稳定；公式经典','使用经典VQ表达逐流异构SLA债务'),
        claim('V2','结构引导','H不可覆盖保护','已支持',['research/stage8c4n/structure.py','docs/STAGE8C4N_RESULTS.md'],
            'Vanilla与hard-mask对照','多个紧迫包仍冲突；不保证所有合同可满足','H保护名义合法可达候选，不等于硬SLA保证'),
        claim('V3','结构引导','VQ参与显式teacher CE而非普通feature','已支持',['rl_training/stage8c4n_learning.py','research/stage8c4n/runtime.py','docs/STAGE8_FINAL_RL_METHOD_FREEZE.md'],
            'B3F/B3/B4同信息指导对照','有梯度通道不等于学习收益；H/O联合效应不能全归VQ','Z/Y与O形成显式结构化训练指导，student在线不计算O'),
        claim('V4','结构引导','债务状态引起策略响应','有限支持',['docs/STAGE8_FINAL_RL_MECHANISM_BOUNDARIES.md','docs/STAGE8C4M_RESULTS.md'],
            '自然公开局部相似状态对','teacher已自适应；响应不证明最优或RL必要','在已测试状态存在债务条件化动作响应'),
        claim('V5','结构引导','VQ相对统计编码稳定独立系统收益','未支持',['docs/G8_ACCEPTANCE_DEFINITION_REVIEW.md','docs/STAGE8C4L_RESULTS.md','docs/STAGE8C4M_RESULTS.md'],
            'EWMA/累计率/margin与匹配预算','正条件均值不能替换失败主终点；整套条件化O消融不分离Z/Y','稳定独立优势未认证'),
        claim('V6','结构引导','Y独立动作和系统增量','未支持',['docs/STAGE8C4L_RESULTS.md'],
            '原Y非零与动作差异核查','Y非零不等于有边际动作价值；不推断Y永远无用','当前观测未取得Y独立增量证据'),
        claim('R1','学习机制','结构引导RL框架实现','已支持',['rl_training/stage8c4n_learning.py','docs/STAGE8C4N_RESULTS.md'],
            'Vanilla/H/feature-only/BC/B6','框架实现与方法增益分别验收','构建并检验VQ结构引导PPO框架'),
        claim('R2','学习机制','Learning/Amortization/Closed-loop及RL独立收益','未支持',['docs/STAGE8C4N_RESULTS.md','docs/STAGE8_FINAL_RL_RESULTS.md','docs/STAGE8_GATED_RESULTS.md'],
            'BC、无reward闭环蒸馏和统一结构规则','低entropy、零H错误及静态拟合不等于RL独立收益','当前模型和预算下各收益准入未通过'),
        claim('R3','学习机制','投影一阶可行性保证有限步和训练安全','未支持',['docs/EXPERIMENT_E5_A1_ADMISSIBILITY_REVIEW.md','artifacts/innovation_guard_admissibility/analysis.json'],
            '所有seed和固定倍率candidate/control','非线性曲率可使零一阶方向有限步下降；早期两seed未达门槛','保留S1一阶认证，E5-A1仍No-Go'),
        claim('R4','学习机制','margin到greedy和结构regret的传递','未知',['artifacts/innovation_behavior_risk/analysis.json','artifacts/innovation_behavior_risk/review.json'],
            'E6全部54探针与精确tie-break','静态teacher分布、G不是长期最优、无环境反馈','执行前待检验；结果仅支持静态机制诊断'),
        claim('N1','原创性','三项独立原创建模/方法/理论创新','未支持',['docs/STAGE8C4L_NEAREST_WORK_REVIEW.md','docs/G8_ACCEPTANCE_DEFINITION_REVIEW.md'],
            '已有debt/MaxWeight/结构指导与学习摊销近邻','经典部件高度已知；没有同式不证明首创','三层研究贡献，不宣称三项独立原创创新均已认证')]

def build_package():
    a=read(OUT/'analysis.json');review=read(OUT/'review.json');entry=read(OUT/'entry.json')
    assert review['passed'] and not integrity()
    claims=catalog()
    changed=[];worse=[];better=[];decline_only=[]
    rows=['# E6：结构margin到实际动作的风险传递','',
        '仅静态teacher分布行为诊断；无训练，无闭环SLA实验；G8=false，E5-A1仍No-Go。','',
        '|方法|seed|方向|倍率|margin下降pair|动作改变|regret增加|regret减少|零→正|正→零|',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for cell in a['cells']:
        for probe in cell['probes']:
            q=probe['groups']['all']['counts'];identity=(cell['variant'],cell['seed'],probe['direction'],probe['multiplier'])
            if probe['direction']=='projected':
                changed.append(q.get('action_changed',0));worse.append(q.get('regret_increase',0));better.append(q.get('regret_decrease',0))
                decline_only.append(sum(v for k,v in probe['groups']['all']['cross'].items() if k.startswith('margin=1|action=0|')))
            rows.append('|'+ '|'.join(map(str,[*identity,probe['protected_margin_decreases'],q.get('action_changed',0),
                q.get('regret_increase',0),q.get('regret_decrease',0),q.get('zero_to_positive',0),q.get('positive_to_zero',0)]))+'|')
    diagnostic=dict(projected_probe_count=27,projected_action_change_range=[min(changed),max(changed)],
        projected_regret_increase_range=[min(worse),max(worse)],projected_regret_decrease_range=[min(better),max(better)],
        projected_margin_decline_without_action_change_range=[min(decline_only),max(decline_only)],
        duplicated_state_observations_not_independent=True,closed_loop_benefit=False,learning_benefit=False,
        amortization_benefit=False,RL_independent_necessity=False)
    claims_by_id={c['id']:c for c in claims};claims_by_id['R4']['status']='有限支持'
    claims_by_id['R4']['allowed_wording']='E6全量复核得到静态margin/动作/regret传递计数；不认证学习或系统收益'
    write('diagnostic_conclusion.json',diagnostic);write('contribution_matrix.json',claims)
    original_quote='建模贡献由额外状态信息及其可识别性支持；方法贡献由等状态/等预算/独立校准消融支持；分析贡献只有形成独立的新性质后再判定。没有稳定独立增量时，保留可复核结果并修改贡献主张。'
    original=ROOT/'docs/R16到Rel20_分阶段执行计划_20260930.md'
    assert original_quote in original.read_text(encoding='utf-8')
    original_blockers=[dict(id='G8_MODEL_INFORMATION',reason='相对充分最近邻摘要的额外可辨识信息未认证',claims=['M2','M3']),
        dict(id='G8_METHOD_INCREMENT',reason='稳定独立VQ/RL学习与系统增益未认证',claims=['V5','V6','R2']),
        dict(id='G8_NEW_ANALYSIS_PROPERTY',reason='未形成已认证的独立新理论性质；E6是有限机制诊断',claims=['R4','N1'])]
    write('blockers.json',dict(submission_blockers=[],original_innovation_blockers=original_blockers,
        historical_exceptions=entry['historical_exceptions'],formal_scope_adoption_pending=True,
        no_automatic_experiment_extension=True))
    g8=dict(id='G8-CLAIM-SCOPED-REVIEW-PACKAGE-E6-v1',status='ready_for_formal_review',
        formal_adoption_status='not_adopted',G1_G7=True,G8=False,training_permission=False,V3=False,Stage8C5=False,
        original_G8_quote=original_quote,original_source=str(original.relative_to(REPO)),
        original_requirements=[dict(requirement='额外状态及可识别性',status='未认证',claim_ids=['M2']),
            dict(requirement='等状态/预算/独立校准消融',status='已有有界对照，独立收益未通过',claim_ids=['V3','V5','R2']),
            dict(requirement='独立的新分析性质',status='未认证',claim_ids=['N1','R4']),
            dict(requirement='无稳定增量时保留结果并修改贡献主张',status='本包落实，不自动完成G8',claim_ids=['V5','R2','R3'])],
        proposed_scope='来源可追溯的事件模型、已实现结构引导与有界机制/适用边界分析；不认证三项独立原创或稳定增益',
        evidence_pipeline_passed=True,original_innovation_passed=False,original_No_Go_preserved=True,
        known_historical_hash_exception_not_repaired=True,
        remaining_decision='正式接受或拒绝限缩贡献结项定义；接受后另建新凭证，拒绝则保留G8=false',
        forbidden_automatic_transitions=['G8=true','training','V3','Stage8C5','new_RL_search'])
    write('G8_review_package.json',g8)
    rows+=['',f'三个原teacher回放恢复7680条状态；9 baseline、54探针、414720条状态结果全部独立复核。',
        f'27个projected探针动作变化范围{diagnostic["projected_action_change_range"]}；regret恶化范围{diagnostic["projected_regret_increase_range"]}，改善范围{diagnostic["projected_regret_decrease_range"]}。',
        '这些是每探针计数，重复状态不得合并为独立样本；全部逐配置、合法候选数与原critical/region层见cells/和analysis.json。',
        'protected pair下降与动作变化不同；无动作变化不会回写E5成功，有动作改善也不构成闭环收益。',
        '原4N N2_tests.json绑定例外仍未修复；本轮用原checkpoint、teacher、数值前向与独立复核建立结果，不以该测试日志作为科学来源。',
        '认证此前已按授权使用，本轮无认证数值读取。未追加环境分支、训练或新架构。','']
    text_file('RESULTS.md','\n'.join(rows))
    matrix=['# 三项创新证据与允许主张','', '|ID|层次|主张|判定|允许表述|','|---|---|---|---|---|']
    for claim in claims:matrix.append('|'+ '|'.join(claim[k] for k in ('id','layer','claim','status','allowed_wording'))+'|')
    matrix+=['','逐条对照、来源和最强反例见contribution_matrix.json；未知和未支持不通过文字改写变成成果。','']
    text_file('CONTRIBUTION_MATRIX.md','\n'.join(matrix))
    package=['# G8限缩贡献结项审查包','', '**状态：可提交正式审查；G8=false；限缩结项定义尚未正式采用。**','',
        '用户授权的是执行有限实验并准备审查包；不是授权把历史门槛改判为成功。','',
        '本轮完成执行前冻结、原teacher恢复、全量有限行为探针、独立复核和封存。独立收益、原创新要求及原创性缺口保留。','',
        '## 可提交的限缩范围','',
        '1. 来源可追溯的无线—反馈—重传—CQF—deadline与异构合同事件研究模型；额外状态原创信息增量未认证。',
        '2. 经典Z/Y债务、H合法性保护和O联合机会组成的显式训练指导；不承诺VQ独立稳定优势或硬SLA保障。',
        '3. 已实现RL/BC/B6框架的机制与适用边界分析；E6只增加静态行为证据，不认证第三项独立理论创新。','',
        '## 正式决定选项','',
        '- 接受上述限缩结项范围：另建版本化结项凭证，旧G8与全部失败凭证保持；不自动允许训练、V3或8C-5。',
        '- 要求原正向独立创新：当前证据不足，保留G8=false并记录已停止，不追加无界搜索。','',
        '## 未关闭事项','',
        '相对充分时序摘要的新增可辨识信息、稳定独立VQ/RL收益、三项独立原创及新分析性质未认证；历史4N测试日志绑定例外未修复。',
        '这些不是本轮静态行为实验能够解决的问题，也不能把未发现静态动作伤害当作训练许可。','',
        '## 证据入口','',
        '- [完整E6结果](RESULTS.md)', '- [贡献矩阵](CONTRIBUTION_MATRIX.md)',
        '- [逐条G8机器审查](G8_review_package.json)', '- [阻断项与历史例外](blockers.json)',
        '- [独立复核](review.json)', '- [封存清单](evidence_manifest.json)','',
        '只读验证：python -m r20_6g_tsn.research.innovation_behavior.review --verify。封存后不原地重跑执行/复核。','']
    text_file('G8_REVIEW_PACKAGE.md','\n'.join(package))
