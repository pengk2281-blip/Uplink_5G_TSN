"""Close the bounded audit and decide whether additional observation is needed."""
from .common import *


def main():
    check_bindings()
    assert read(OUT/'review.json')['passed']
    assert not (OUT/'completion.json').exists()
    source=list(read_rows('inputs.jsonl.gz'));summaries=[];bad_sets=[];examples=[]
    for variant in read(CONFIG)['variants']:
        for seed in read(CONFIG)['seeds']:
            for cp in read(CONFIG)['checkpoints']:
                cell=f'{variant}_seed{seed}_cp{cp}';rows=list(read_rows(f'rows/{cell}.jsonl.gz'))
                s=read(OUT/f'cells/{cell}.json');bad=[r for r in rows if r['regret_change']=='increase']
                categories={};zx=F(0);yu=F(0);other_flow=0;same_H=0;strict_margin=0;few_legal=0
                bad_local_z={k:0 for k in ('teacher_larger','equal','teacher_smaller')}
                for r in bad:
                    inp=source[r['global_index']];nf=len(inp['flowids'])
                    zdelta=sum((F(v['Z_X']) for v in r['regret_terms_after'].values()),F(0))
                    ydelta=sum((F(v['Y_U']) for v in r['regret_terms_after'].values()),F(0))
                    assert zdelta+ydelta==F(r['regret_after'])
                    zx+=zdelta;yu+=ydelta
                    if any(F(v['Z_X'])+F(v['Y_U'])!=0 for fid,v in r['regret_terms_after'].items()
                           if fid not in (r['teacher_flow'],r['after_flow'])):other_flow+=1
                    same_H+=int(inp['H'][r['teacher_index']]==inp['H'][r['after_index']])
                    strict_margin+=int(r['teacher_to_after_margin_after']<0)
                    few_legal+=int(sum(inp['mask'])<3 and r['CE_direction']=='decrease')
                    debts=dict(zip(inp['flowids'],inp['exact_debt']))
                    if r['teacher_flow']!='idle' and r['after_flow']!='idle':
                        t=F(debts[r['teacher_flow']]['Z']);a=F(debts[r['after_flow']]['Z'])
                        bad_local_z['teacher_larger' if t>a else 'teacher_smaller' if t<a else 'equal']+=1
                    key=r['before_flow']+'->'+r['after_flow']
                    categories[key]=categories.get(key,0)+1
                q=s['groups']['all'];w=s['groups'].get('behavior:increase')
                cross=w['cross'] if w else {}
                row=dict(cell=cell,variant=variant,seed=seed,checkpoint=cp,
                    changed=q['counts']['changed'],worse=len(bad),better=q['counts']['regret_decrease'],
                    zero_to_positive=q['counts']['zero_to_positive'],high_enter=q['counts']['high_enter'],
                    mean_CE_delta=q['mean_CE_delta'],
                    own_state_CE_down_but_regret_up=cross.get('decrease|regret=increase|action=True',0),
                    own_state_CE_up_and_regret_up=cross.get('increase|regret=increase|action=True',0),
                    bad_teacher_multiple_optima=sum(r['teacher_multiple_optima'] for r in bad),
                    bad_E2_overlap=sum(r['original_E2_core'] for r in bad),
                    bad_last_states=sum(r['last'] for r in bad),bad_same_H_as_teacher=same_H,
                    bad_strict_negative_teacher_to_selected_margin=strict_margin,
                    bad_point_CE_down_with_less_than_3_legal=few_legal,
                    bad_regret_ZX_sum=str(zx),bad_regret_YU_sum=str(yu),
                    bad_nonlocal_flow_nonzero_regret_terms=other_flow,
                    bad_local_Z_comparison=bad_local_z,bad_flow_transitions=categories,
                    mask_errors=q['counts']['mask_error'],H_errors=q['counts']['H_error'])
                summaries.append(row)
                if cp==0:bad_sets.append({r['global_index'] for r in bad})
                for kind,predicate in (
                    ('CE_down_regret_up',lambda r:r['regret_change']=='increase' and r['CE_direction']=='decrease'),
                    ('CE_up_regret_up',lambda r:r['regret_change']=='increase' and r['CE_direction']=='increase'),
                    ('improved',lambda r:r['regret_change']=='decrease'),
                    ('changed_same_regret',lambda r:r['changed'] and r['regret_change']=='unchanged'),
                    ('original_E2_unchanged',lambda r:r['original_E2_core'] and not r['changed'])):
                    found=next((r for r in rows if predicate(r)),None)
                    examples.append(dict(cell=cell,kind=kind,selection='first_by_original_global_index',row=found))
    initial=[r for r in summaries if r['checkpoint']==0]
    middle=[r for r in summaries if r['checkpoint']==3]
    intersection=set.intersection(*bad_sets);union=set.union(*bad_sets)
    assert all(r['bad_last_states']==r['worse']==r['high_enter']==r['zero_to_positive'] for r in initial)
    assert all(r['bad_same_H_as_teacher']==r['worse'] and r['bad_teacher_multiple_optima']==0 and
               r['bad_E2_overlap']==0 and r['bad_point_CE_down_with_less_than_3_legal']==0 for r in initial)
    write('mechanism_findings.json',dict(rows=summaries,initial_bad_union=len(union),initial_bad_intersection=len(intersection),
        initial_bad_union_distinct_original_input_hashes=len({source[i]['input_hash'] for i in union}),
        initial_bad_union_by_config={sid:sum(source[i]['config']==sid for i in union) for sid in read(CONFIG)['train_configs']},
        independent_samples_claimed=False,posthoc=True,
        main_observation='point CE descent can coexist with a strict teacher-vs-selected rank reversal in 3+ legal candidates',
        initial_teacher_label_ambiguity_explanation_supported=False,
        only_original_E2_core_failure_explanation_supported=False,
        full_training_cause_proved=False,RL_unique_failure_supported=False,
        new_policy_forwards=0,new_gradients=0,environment_replays=0,exact_O_calls=0,optimizer_step_calls=0))
    write('case_catalog.json',dict(examples=examples,full_results_retained=True,examples_not_used_for_selection_or_significance=True))
    decision=dict(
        local_failure_localized=True,
        localization='multiple last-opportunity candidates share the same H level; unique G teacher loses ranking within the legal set',
        point_CE_to_G_argmax_mismatch_supported=True,
        aggregate_CE_to_G_argmax_mismatch_supported=True,
        local_CE_down_regret_up_seen_in_all_9_initial_cells=all(r['own_state_CE_down_but_regret_up']>0 for r in initial),
        current_student_representation_insufficiency_proved=False,
        raw_public_causal_teacher_state_binding_supported=True,
        unseen_state_error_predictability_proved=False,
        unique_effective_repair_identified=False,
        historical_moment_caused_final_SLA_failure_proved=False,
        additional_full_replay_needed_to_reconfirm_local_mismatch=False,
        full_replay_needed_if_claiming_complete_failure_attribution=True,
        full_replay_adapter_implemented=False,
        execute_full_replay_now=False,
        next_permitted_work='design an observation-only adapter or a single mainline repair specification after defining which missing causal evidence it resolves',
        next_repair_target='preserve or improve original critical G-ranked actions while still correcting existing errors; do not freeze every action',
        candidate_changes_authorized=False,training_permission=False,
        forbidden_shortcuts=['retune loss weights','reset moment based on two cells','change initialization','reopen E5 projection','relax old margins','rename diagnosis as RL benefit'],
        Learning_Benefit=False,Amortization_Benefit=False,Closed_loop_Benefit=False,
        RL_independent_necessity=False,original_G8=False,G8_claims_closure=True,V3=False,Stage8C5=False)
    write('repairability_decision.json',decision)
    lines=['# 原VQ引导PPO排序损害定位：全量结果与后续决定','',
        '2026-10-08。完成18单元×7680条，共138240条已封存logits的逐状态定位；独立实现全量复核通过。新增策略前向、梯度、环境重放、exact O调用、训练更新及checkpoint保存均为0。','',
        '## 新确认的具体机制','',
        '初始化九个单元的402～407条恶化，全部是原零regret→高于1/20，全部位于多个最后机会候选之间，teacher与后选择H等级相同。H保护合法选择，不能在同时存在多个最后机会时决定哪个flow具有更高G。该计数不是“所有packet最后机会都被保障”。',
        '恶化记录的teacher均为G唯一最优，和原E2的72条类外错误没有重合；不是teacher等价标签切换或旧72条错误计数的重复。全部恶化均产生严格负的teacher对后选择logit margin。','',
        '每个初始化单元还存在153～156条**该状态自身CE下降、teacher概率上升，但G-regret恶化**的记录，均有至少3个合法候选。概率归一化允许teacher和竞争动作同时获益；另一候选概率更高后，greedy越过排序边界。因而不能把这些记录解释为只在其他状态上补偿平均CE。另一部分恶化的自身CE上升，聚合拟合仍下降；两类机制分开。','',
        '|方法|seed|恶化|自身CE下降但恶化|自身CE上升且恶化|改善|全teacher平均CE变化|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in initial:
        lines.append(f"|{r['variant']}|{r['seed']}|{r['worse']}|{r['own_state_CE_down_but_regret_up']}|{r['own_state_CE_up_and_regret_up']}|{r['better']}|{r['mean_CE_delta']:.6g}|")
    lines+=['',f"九组初始化的恶化原记录交集{len(intersection)}、并集{len(union)}；不是独立样本显著性。全部逐flow ZΔX与−YΔU/T²项及原合同特征已与输入绑定，可在rows及inputs逐条追溯。",'',
        'checkpoint3之后七组没有静态动作变化，B4 seed19及B6 seed19各改善1条、恶化0条。指导拟合与跨过正确动作边界仍分开；不能由九个边界推断全程。BC/B6也出现上述机制，无法归为RL独有失败或RL独立必要性。','',
        '## 按建议顺序的决定','',
        '1. 已完成排序损害定位和独立复核。具体目标收敛为原H合法域中，多最后机会flow之间的G排序传递。保持原6G-TSN、Z/Y、H/O和PPO研究主线。',
        '2. 为再次证明这一局部失配，不需要启动2160更新重放。若要证明它导致最终SLA失败，或定位joint/stress更新与历史moment，则完整原协议观测仍缺失。观测适配层尚未实现，完整重放未执行；不能假称已补全真实训练。',
        '3. 可修复目标已经明确，但唯一有效修复尚未确定。当前没有足够证据授权重加权、重置moment、修改初始化或恢复E5投影。修复必须同时保护原关键G排序并纠正已有错误，不能仅保持错误动作；应先形成唯一改变及最强反例的设计。',
        '4. 学习/闭环验证尚未进入。训练锁、旧非劣门槛和BC/B6对照继续有效。静态机制结果不能充作SLA改善、三项独立原创或RL必要性凭证。','',
        '## 范围、工程例外和正式状态','',
        '首轮在输入检查停止：tuple/list mask比较接口错误，0个单元。全量原数值及hash一致后用独立v1.1后继修正，保留旧源文件与失败记录，原600秒执行预算计入前次0.094秒。E2核心索引在计算前按原类外正regret记录明确为72条。复核另有重复NPZ解压的I/O中断，原实现保留；缓存后按相同公式完整重算18单元，前次411.5567241秒计入原600秒复核上限。工程过程不能称从未失败或仅一次进程执行；没有改变数据、指标或科学门槛。',
        '18边界的原有限delta为推导，非历史逐batch后参数实测。当前输入来自teacher访问分布；没有在临时策略闭环中测SLA，没有证明student对未见状态能识别风险。exact G是冻结teacher短期结构目标，非全局最优。历史4N绑定例外继续披露。',
        'G1～G7=true，G8_original=false，G8_claims_closure=true；Learning/Amortization/Closed-loop Benefit与RL独立必要性仍false。无新训练、V3、正式8C-5或认证开发读取。','',
        '凭证：repairability_decision.json、mechanism_findings.json、review.json、inputs.jsonl.gz、全部rows及cells、evidence_manifest.json。只读入口：python -m r20_6g_tsn.research.mainline_sorting_audit_v1_1.run --verify。']
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    complete=read(OUT/'execution_complete.json')
    complete.update(independent_review_passed=True,engineering_preparation_failure_retained=True,
                    full_training_failure_cause_proved=False,G8_claims_closure=True)
    write('completion.json',complete)
    check_bindings()
    files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()}
    files[Path(__file__).relative_to(REPO).as_posix()]=sha(Path(__file__))
    for path in (Path(__file__).parent/'review_cached.py',ROOT/'docs/MAINLINE_SORTING_REVIEW_IO_REPAIR.md'):
        files[path.relative_to(REPO).as_posix()]=sha(path)
    write('evidence_manifest.json',dict(files=files,posthoc=True,original_G8=False,training_permission=False))
    from .run import verify
    verify()


if __name__=='__main__':main()
