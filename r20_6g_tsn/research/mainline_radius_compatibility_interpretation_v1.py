"""Read-only interpretation of original versus shadow gates and stage costs."""
from pathlib import Path
from time import monotonic
import json
from .mainline_radius_compatibility_trial_v1_1.common import ROOT,BASE,read,sha,verify,write_at,seal,CELLS,settings

OUT=BASE/'artifacts/mainline_radius_compatibility_interpretation_v1'
PARENT=BASE/'artifacts/mainline_radius_compatibility_trial_v1_1'
PROTO=BASE/'docs/MAINLINE_RADIUS_COMPATIBILITY_INTERPRETATION_V1_PROTOCOL.md'

def main():
    if OUT.exists():raise FileExistsError('one additive read-only interpretation')
    start=monotonic();m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(PARENT/'decision.json')['normal_returns']==3 and read(PARENT/'review.json')['passed']
    files=[Path(__file__),PROTO,PARENT/'delivery_manifest.json']
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        new_solver_or_forward_or_J=0,original_acceptance_changed=False,training_permission=False)
    write_at(OUT,'entry.json',e);rows=[]
    try:
        for cell in CELLS:
            r=read(PARENT/'cells'/f'{cell}.json');s=read(PARENT/'supervision'/f'{cell}.json')
            assert s['owned_process_exited'] and not s['stop_reason'] and s['exit_code']==0
            stages=r['solver']['stages'];assert len(stages)==2 and all(x['success'] and x['status']==0 for x in stages)
            assert r['solver']['iterations']==sum(x['iterations'] for x in stages)
            assert r['status']=='UNSAFE' and r['all_other_original_protections_pass'] and r['other_protections_pass_but_original_norm_reject']
            assert not r['finite']['norm_safe'] and r['exact_norm']['pass_diagnostic'] and r['original_target_pass']
            assert r['finite']['counts']['corrected']==1
            # Link the phase-one native mode=0 record to the independent append-only event.
            positions=[read(p) for p in sorted((PARENT/'accepted_positions'/cell).glob('*.json'))]
            first=[p for p in positions if p['stage']=='restoration' and p['mode']==0]
            assert len(first)==1 and first[0]['iteration']==stages[0]['iterations']
            events=[json.loads(line) for line in (PARENT/'telemetry'/f'{cell}.jsonl').read_text().splitlines()]
            event=next(x for x in events if x['sequence']==first[0]['event_sequence'])
            assert event['kind']=='exit' and event['stage']=='slsqp_backend' and event['after']['mode_after']==0
            assert event['after']['restoration_stage']=='restoration'
            pc=event['counts']['parameter_evaluations'];jc=event['counts']['jacobian_evaluations']
            row=dict(cell=cell,factor=r['factor'],norm_ratio=r['exact_norm']['norm_ratio'],corrected=1,
                original_errors=r['finite']['entry_errors'],margin_declines=r['finite']['counts']['margin_declines'],
                restoration_iterations=stages[0]['iterations'],distance_iterations=stages[1]['iterations'],total_iterations=r['solver']['iterations'],
                parameters=r['counts']['parameter_evaluations'],J=r['counts']['jacobian_evaluations'],
                phase1_parameters_at_native_return=pc,phase1_J_at_native_return=jc,
                additional_parameter_points_after_phase1=r['counts']['parameter_evaluations']-pc,
                additional_J_after_phase1=r['counts']['jacobian_evaluations']-jc,
                objective_calls=r['solver']['objective_calls'],solver_stage_success=True,
                worker_seconds=s['seconds'],peak_MiB=s['sampled_peak_working_set_bytes']/2**20,
                full_diagnostic_safe_but_original_norm_reject=True,no_iteration_or_evaluation_or_time_stop=True)
            assert row['parameters']<1000 and row['J']<1000 and row['total_iterations']<200
            rows.append(row)
        write_at(OUT,'analysis.json',dict(cells=rows,
            measured_radius_is_witness_not_minimum=True,one_run_does_not_certify_budget_sufficiency=True,
            stage1_admission_is_not_independent_actual_certificate=True,new_solver_or_forward_or_J=0,
            recommendation='First resolve per-update correction and original-Adam upper-radius specification compatibility; separately calibrate restoration and distance budgets before a fresh original18 validation.'))
        lines=['# 三个困难点：诊断意义与分阶段成本','',
            '**三点均找到纠正1处原错误且其他原保护全部通过的实际末点；原证书全部仅因上范数超界而拒绝。** 原六点通过状态仍为3/6，不拼接整体18通过。','',
            '|边界|位移/原Adam半径|恢复/距离迭代|参数/J|原错误→剩余错误|',
            '|---|---:|---:|---:|---:|']
        for r in rows:lines.append(f"|{r['cell']}|{r['norm_ratio']:.9g}|{r['restoration_iterations']}/{r['distance_iterations']}|{r['parameters']}/{r['J']}|{r['original_errors']}→{r['original_errors']-1}|")
        lines+=['','**主要限制是规格兼容性，而非本轮资源停止。** 原球的理想全域排除和扩大域的实际安全见证相互一致，但实际原球全域不可达仍缺少浮点实现桥接证明。测得的位移倍数只是这些见证的成本，不是最小必要半径；不能直接据此认定2/4/8为正式合理上限。','',
            '恢复阶段分别15、19、28次迭代即达到诊断准入；距离阶段又耗33、45、120次。第三点超过100次的主要原因是后续距离优化，不能把148次都归因于找不到第一个可行位置。阶段一准入不等于独立完整实际证书；本轮正式复核的是最后选择的确定末点，未重新认证全部中间位置。','',
            '共享200/1000/1000对本轮三点足够：最高148迭代、333参数点、148次完整J，三个阶段均自行返回，无预算停止。这是单次实测，不构成未来种子、全18或部署预算充分性证明，也不应将三个上限一起继续提高。','',
            '下一步先解决“每单步必须离散纠错”与“单步总位移不超过原Adam更新”的规格冲突，再分别校准恢复和距离阶段预算。可研究最小安全位移诊断或保留原单步上限的有限步累积纠错；两者都须明确新研究问题、评价标准与边界，不能默改原通过规则。方法确定后再独立登记全18验证。','',
            '仍不能证明所有错误消除、未见状态泛化或闭环收益。目标间隔下降记录分别131、341、397条，保留原报告含义，不宣传所有间隔改善。无训练、提交或模型保存。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');verify(e['bindings'],e['external'])
        write_at(OUT,'decision.json',dict(status='READ_ONLY_RADIUS_INTERPRETATION_CLOSED',cases=3,new_solver_or_forward_or_J=0,
            original_acceptance_changed=False,seconds=monotonic()-start))
    except BaseException as exc:
        write_at(OUT,'failure.json',dict(error=repr(exc),research_not_repeated=True));raise
    finally:seal(OUT,e)
    print(read(OUT/'decision.json'),flush=True)

if __name__=='__main__':main()
