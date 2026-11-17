import sys
from datetime import datetime,timezone
from .common import *


def main():
    if '--verify' in sys.argv:
        check_bindings();m=read(OUT/'evidence_manifest.json')
        assert all(sha(REPO/p)==h for p,h in m['files'].items())
        assert read(OUT/'completion.json')['sealed'] and read(OUT/'review.json')['passed']
        print({'read_only':True,'mismatches':0,'review_complete':True,'method_development_ready':False,'training_permission':False,'G8_original':False});return
    assert not OUT.exists(),'Never overwrite old evidence.'
    e=read(TRIAL/'entry.json');m=read(TRIAL/'evidence_manifest.json');bound={**e['bindings'],**m['files']}
    own=list(Path(__file__).parent.glob('*.py'))+[PROTOCOL]
    for p in audit_sources()+own:
        key=p.relative_to(REPO).as_posix()
        if key in bound:assert sha(p)==bound[key],key
        else:bound[key]=sha(p)
    assert all(sha(REPO/p)==h for p,h in bound.items())
    assert all(sha(p)==h for p,h in e['external'].items())
    write('entry.json',{'utc':datetime.now(timezone.utc).isoformat(),'authorization':'按建议顺序推进',
        'scope':'read-only consolidation, contribution-gap review, and experiment-readiness decision',
        'bindings':bound,'external':e['external'],'historical_exceptions':e['historical_exceptions'],
        'frozen_before_audit':True,'new_method_authorized':False,'training_permission':False})
    execution=read(TRIAL/'execution_complete.json');review=read(TRIAL/'review.json');td=read(TRIAL/'decision.json');summary=read(TRIAL/'summary.json')
    assert execution['complete'] and review['passed'] and td['decision']=='No-Go'
    cells=[read(TRIAL/f'cells/{c}.json') for c in execution['cells']];assert len(cells)==18
    stages={}
    for cp in (0,3):
        cc=[c for c in cells if c['checkpoint']==cp]
        stages[str(cp)]={'boundaries':len(cc),'regret_increased':sum(c['state_groups']['all']['counts']['regret_increased'] for c in cc),
            'corrected_to_zero':sum(c['state_groups']['all']['counts']['corrected_to_zero'] for c in cc),
            'proposed_objective_nonincrease':sum(c['gates']['proposed_same_batch_total_nonincrease'] for c in cc),
            'all_margins_protected':sum(c['gates']['all_protected_margins'] for c in cc)}
    assert stages['0']['regret_increased']==summary['overall_counts']['regret_increased']
    assert sum(s['corrected_to_zero'] for s in stages.values())==summary['overall_counts']['corrected_to_zero']
    old=read(ROOT/'artifacts/mainline_boundary_attribution_v1/completion.json')
    sample=read(ROOT/'artifacts/mainline_sample_guidance_v1/summary.json')
    repair=read(ROOT/'artifacts/mainline_repair_feasibility_v1_1/decision.json')
    four=read(ROOT/'artifacts/stage8c4n/analysis.json');final=read(ROOT/'artifacts/stage8_final_rl/decision.json')
    closure=read(ROOT/'artifacts/g8_claims_adjudication/decision.json')
    chain=[
        {'link':'6G-TSN事件和异构合同→Z/Y','status':'已支持实现及来源绑定','source':['model/event_engine.py','structured_rl/observer.py','artifacts/mainline_boundary_attribution_v1/completion.json'],
         'limit':'实现正确与恢复输入一致，不证明相对充分已有表示的独立原创或公开状态充分Markov。'},
        {'link':'Z/Y-H/O→G→显式teacher指导','status':'已支持机制实现','source':['research/stage8c4n/structure.py','rl_training/stage8c4n_learning.py'],
         'limit':'H只保护名义合法域；G为有限机会及冻结续策略目标，非长期全局最优；H/O联合收益不能全归VQ。'},
        {'link':'指导→原完整梯度和Adam算子','status':'有限覆盖已复核','source':['artifacts/mainline_boundary_attribution_v1/completion.json','artifacts/mainline_sample_guidance_v1/summary.json'],
         'coverage':{'restored_boundaries':old['cells'],'unrestored_updates':old['unrestored_updates'],'original_updates':old['original_updates_partially_restored']},
         'sample_diagnosis':{'new_worse_pair_occurrences':sample['new_worse']['pair_occurrences'],'categories':sample['new_worse']['categories'],'teacher_records_union':sample['new_worse_teacher_records_union']},
         'limit':'18/2160个历史边界，预测有限位移非历史实存逐batch更新后参数；首步局部诊断已结束。'},
        {'link':'有限更新→关键排序和实际动作','status':'本次静态指导整改未通过','source':['artifacts/mainline_static_guidance_trial_v1/decision.json','artifacts/mainline_static_guidance_trial_v1/review.json'],
         'by_checkpoint':stages,'counts':summary['overall_counts'],'protected_margin_violations':summary['protected_margin_violations'],
         'limit':'归一化及监督信息利用改变，非纯优化几何隔离；cp3沿用原CE历史moment；静态G-regret非闭环SLA。'},
        {'link':'策略→闭环合同及RL额外价值','status':'既有收益准入未通过','source':['artifacts/stage8c4n/analysis.json','artifacts/stage8_final_rl/decision.json'],
         'Learning_Benefit':four['Learning_Benefit'],'Amortization_Benefit':four['Amortization_Benefit'],'Closed_loop_Benefit':four['Closed_loop_Benefit'],
         'RL_independent_necessity':four['RL_independent_necessity'],'conditional_RL_necessity':final['Conditional_RL_Necessity'],
         'limit':'不能把静态纠错、低entropy或H零违规升级为学习/系统收益。'}]
    write('evidence_chain.json',{'mainline':'6G-TSN→Z/Y→H/O→G→现有引导PPO→动作→闭环SLA','links':chain,
        'stopped_candidates':{'final_displacement':{'first_gate_passed':repair['first_gate_passed'],'numerically_feasible_cells':repair['numerically_feasible_cells'],
            'blocked_cells':repair['blocked_or_missing_cells'],'strict_infeasibility_proven':repair['strictly_infeasible_cells']>0},
            'static_G_cost_guidance':{'decision':td['decision'],'passing_boundaries':td['passing_boundaries']}},
        'version_distinction':{'canonical_current_method':'original Stage8C4N teacher CE/PPO, unchanged',
            'new_R_static':'one temporary static candidate, No-Go, not adopted into Learner',
            'B5_R_static':'cost-sensitive supervised distillation, not original BC',
            'earlier_cost_surrogate':'historical phase evidence, not interchangeable with Stage8C4N CE-guided PPO results'}})
    matrix=read(ROOT/'artifacts/innovation_behavior_risk/contribution_matrix.json');expanded=[]
    additions={
        'M1':'新试验仍绑定原事件/合同/合法域；没有新增建模原创证据。',
        'V3':'本次尝试将原全动作G加入静态指导；明确为临时候选，原CE主方法未改。',
        'R1':'原B4 PPO和原BC/B6保留；未进行本候选闭环训练。',
        'R2':'新静态行为准入失败，不能解锁原学习/摊销/闭环收益。',
        'R4':'新增18边界全量静态loss/margin/动作/regret核对；首次9边界新目标下降而均有实际恶化。',
        'N1':'诊断闭合不等于三项独立原创；原状态不升级。'}
    for row in matrix:
        expanded.append({'original_claim':row,'reviewed_status':row['status'],'status_changed':False,
            'resolved_evidence':[{'legacy_path':p,'repository_path':source(p).relative_to(REPO).as_posix(),'sha256':sha(source(p))} for p in row['evidence']],
            'incremental_evidence':additions.get(row['id'],'无改变原判定的新证据。')})
    layers=[{'innovation':'6G-TSN跨域事件与异构合同建模','claims':['M1','M2','M3'],'implemented':True,'independent_original_innovation_certified':False,
        'missing':'相对充分已有表示的非冗余耦合性质、原创差异和必要前提。','required_evidence':'同信息最近邻比较或严格耦合性质；已有粗摘要反例与实现正确不能替代。'},
        {'innovation':'虚拟队列显式结构引导','claims':['V1','V2','V3','V4','V5','V6'],'implemented':True,'independent_original_innovation_certified':False,
        'missing':'VQ可归因的稳定动作/合同收益；Y独立增量未支持。','required_evidence':'等信息、合法域及有效预算下的组件归因；分离H/O、监督尺度及VQ语义。'},
        {'innovation':'VQ引导强化学习闭环调度','claims':['R1','R2','R3','R4'],'implemented':True,'independent_original_innovation_certified':False,
        'missing':'相对BC及B6的额外学习/闭环价值与最终性能约束。','required_evidence':'通过行为准入后在原development预算内验证；保留BC/B6并明确lambda与entropy差别。'}]
    write('contribution_review.json',{'original_matrix_preserved':True,'claims':expanded,'layers':layers,
        'new_independent_innovation_routes':0,'new_originality_or_literature_certification':False,
        'current_originality_status':closure['three_independent_original_innovations_certified'],
        'formal_scope_closure_unchanged':closure['G8_claims_closure'],
        'literature_boundary':'复用已封存近邻定位，不进行新检索或据此认证全体文献中的首创。'})
    requirements=[
        {'id':'R_IDENTIFIED_DEFECT','status':'已支持限定范围','satisfied':True,'reason':'原及新静态指导目标下降仍可伴随实际结构排序恶化。'},
        {'id':'R_SPECIFIC_NEW_CANDIDATE','status':'未具备','satisfied':False,'reason':'两个候选均已停止，本轮未提交第三个候选。'},
        {'id':'R_NONREPEATED_CAUSAL_RATIONALE','status':'未具备','satisfied':False,'reason':'本次证明单一G代价替换不足，未证明另一项具体改变能修复。'},
        {'id':'R_UNIQUE_CHANGE_PROTOCOL','status':'未具备','satisfied':False,'reason':'上一授权只覆盖已完成的静态指导试验，本轮只授权顺序证据审查。'},
        {'id':'R_FAIR_COMPARISON','status':'原则已明确，具体候选未具备','satisfied':False,'reason':'BC/B6必须保留，监督信息、采样/系数/entropy须明示；没有新的可执行候选对照。'},
        {'id':'R_BEHAVIOR_ADMISSION','status':'未通过','satisfied':False,'reason':'最新临时候选0/18边界通过；旧位移候选未通过第一道门。'},
        {'id':'R_BOUNDED_CLOSED_LOOP_PROTOCOL','status':'条件未满足，未启动','satisfied':False,'reason':'无准入候选，不重复训练、增加seed或使用认证数据。'}]
    write('readiness.json',{'requirements':requirements,'method_development_ready':all(q['satisfied'] for q in requirements),
        'training_ready':False,'next_action':'stop_at_readiness_review_no_third_candidate_no_training',
        'unknown_is_not_impossibility':True,'full_training_attribution_unknown_updates':old['unrestored_updates']})
    state={'G1_G7':True,'G8_original':False,'G8_claims_closure':True,'Learning_Benefit':False,'Amortization_Benefit':False,
        'Closed_loop_Benefit':False,'RL_independent_necessity':False,'three_independent_original_innovations_certified':False,
        'training_permission':False,'V3':False,'Stage8C5':False,'held_out_development':False}
    write('decision.json',{'review_complete':True,'steps':[
        {'step':1,'task':'整改科学收束','status':'完成'},
        {'step':2,'task':'原三项创新证据缺口审查','status':'完成'},
        {'step':3,'task':'恢复方法开发前置审查','status':'完成；条件不满足'},
        {'step':4,'task':'行为准入后的闭环验证','status':'未启动；前置条件不成立'}],
        'scientific_result':'no_new_method_or_benefit_certified','state':state,
        'blockers':[q for q in requirements if not q['satisfied']],
        'current_frozen_method_unchanged':True,'old_formal_adjudication_unchanged':True})
    write('execution_accounting.json',{'new_experiments':0,'model_forward_calls':0,'gradient_calls':0,'environment_replays':0,
        'teacher_score_queries':0,'solver_calls':0,'parameter_updates':0,'optimizer_step_calls':0,'checkpoint_saves':0,
        'training_env_steps':0,'certification_semantic_reads':0,'old_file_writes':0,'audit_source_files':len(audit_sources()),
        'purpose':'read existing evidence and hash bindings only; not a new independent numerical experiment'})
    check_bindings();print('Evidence consolidation and readiness review complete; method development not ready; training false.')


if __name__=='__main__':main()
