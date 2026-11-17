"""Complete only the unexecuted readonly review after a stale callback assertion."""
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import json
from .mainline_safe_witness_trial_v1.common import ROOT,BASE,RUN,read,sha,verify,write_at,seal,deadline,cells,settings
from .mainline_safe_witness_trial_v1 import review as parent_review,norm_review
from .mainline_full_coverage_trial_v1 import review as full,diagnostic_review
from .mainline_full_coverage_trial_v1.review import COUNTERS,inactive_archive
OUT=BASE/'artifacts/mainline_safe_witness_review_repair_v1'
PROTO=BASE/'docs/MAINLINE_SAFE_WITNESS_REVIEW_REPAIR_V1_PROTOCOL.md'

def guard_review(end):
    ex=read(RUN/'execution.json');complete=set(ex['completed']);rows=[]
    for p in sorted((RUN/'telemetry').glob('*.jsonl')):
        deadline(end);cell=p.stem;assert cell in cells();events=[]
        # Discard only an incomplete final line, already checked by audit_cell.
        raw=p.read_bytes().split(b'\n')[:-1]
        for line in raw:
            events.append(json.loads(line))
        starts={v['id']:v for v in events if v['kind']=='enter' and v['stage']=='slsqp_backend'}
        returns=[v for v in events if v['kind']=='exit' and v['stage']=='slsqp_backend']
        aggregate=dict.fromkeys(COUNTERS,0);last=dict.fromkeys(COUNTERS,0);returned_ids=set()
        for event in returns:
            start=starts[event['id']];before=start['details']['guard_counters_before'];after=event['after']
            assert start['details']['guard_read_only'] and event['error'] is None and after['guard_read_only']
            now=after['guard_counters_after'];delta=after['guard_counter_delta']
            assert set(before)==set(now)==set(delta)==set(COUNTERS) and before==last
            assert all(isinstance(now[k],int) and now[k]>=before[k] and delta[k]==now[k]-before[k] for k in COUNTERS)
            assert delta['qr_calls']==sum(delta[k] for k in ('eligible','reject_shape','reject_environment','reject_matrix'))
            for k in COUNTERS:aggregate[k]+=delta[k]
            last=now;returned_ids.add(event['id'])
        pending=[v for k,v in starts.items() if k not in returned_ids]
        assert len(pending)<=1
        if pending:assert pending[0]['details']['guard_counters_before']==last
        if not (RUN/'representation'/f'{cell}.json').exists():
            assert cell not in complete and not starts
            rows.append(dict(cell=cell,completed=False,preparation_only=True,guard_plan_verified=False));continue
        plan=read(RUN/'representation'/f'{cell}.json')['guarded_backend']
        assert plan['compute_variant']=='guarded_zero_tail' and plan['legacy_API_slot']=='batched'
        assert plan['legacy_slot_not_library_identity'] and plan['pointer_arity']==36
        assert not plan['all_parent_callbacks_and_final_gates_retained'] and plan['all_final_stored_gates_retained'] and not plan['floating_trajectory_bitwise_equivalent']
        envelope=read(RUN/'representation'/f'{cell}.json')['safe_witness_envelope']
        assert envelope['original_fixed_witness_replaced'] and envelope['actual_greedy_safety_unchanged']
        assert envelope['all_nonaction_values_and_J_unchanged'] and envelope['all_original_stored_gates_retained']
        if cell in complete:
            archive=read(RUN/'guard_runtime'/f'{cell}.json');native=read(RUN/'native'/f'{cell}.json')
            assert not pending and archive['counter_delta']==aggregate and not any(archive['counters_before'].values())
            assert archive['native_calls']==native['compiled_calls']==len(returns)>0
            assert archive['normal_return'] and archive['plan']==plan and archive['existing_counters_only']
            assert archive['environment_changes']==archive['counter_resets']==0 and archive['no_extra_policy_or_risk_calculation']
        else:inactive_archive(cell,RUN/'guard_runtime'/f'{cell}.json')
        rows.append(dict(cell=cell,completed=cell in complete,returned_native_calls=len(returns),pending_native_calls=len(pending),
            returned_counter_delta=aggregate,eligible_fraction=(aggregate['eligible']/aggregate['qr_calls'] if aggregate['qr_calls'] else None),
            missing_pending_delta='UNKNOWN' if pending else None,guarded_identity_and_aggregation_verified=True))
    assert complete=={r['cell'] for r in rows if r['completed']}
    return rows


def main():
    if OUT.exists():raise FileExistsError('one readonly review completion')
    begin=monotonic();end=begin+600;m=read(RUN/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(RUN/'failure.json')['stage']=='review'
    assert read(RUN/'execution.json')['completed']==read(RUN/'execution.json')['expected_cells']
    for name in ['review','representation_review','signed_review','telemetry_review']:
        assert read(RUN/(name+'.json'))['passed']
    files=[Path(__file__),PROTO,RUN/'delivery_manifest.json']
    entry=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        new_solver_calls=0,new_model_forward_calls=0,new_J_evaluations=0,old_failure_preserved=True)
    write_at(OUT,'entry.json',entry)
    try:
        with patch.object(full,'RUN',RUN):
            write_at(OUT,'guard_review.json',dict(passed=True,cells=guard_review(end),callbacks_claim_scope_corrected=True,new_solver_calls=0))
            for name,fn in [('marshal_review',full.marshal_review),('exp_review',full.exp_review),('cache_review',full.cache_review)]:
                write_at(OUT,name+'.json',dict(passed=True,cells=fn(end),new_solver_calls=0))
        def output(unused,name,value):return write_at(OUT,name,value)
        with patch.object(diagnostic_review,'RUN',RUN),patch.object(diagnostic_review,'settings',settings),patch.object(diagnostic_review,'write_at',output):
            diagnostic_review.review_diagnostics(end)
        with patch.object(norm_review,'write_at',output):norm_review.main(end)
        meta,_=parent_review.base_review.original.load_metadata()
        with patch.object(parent_review,'write_at',output):parent_review.reconstruction(meta,end)
        verify(entry['bindings'],entry['external']);deadline(end)
        write_at(OUT,'decision.json',dict(status='SAFE_WITNESS_REVIEW_REPAIR_CLOSED',reviewed_cells=6,source_correction=0,
            failed_assertion='all_parent_callbacks_and_final_gates_retained',actual_callback_change_declared=True,
            all_final_gates_retained=True,new_solver_calls=0,new_model_forward_calls=0,new_J_evaluations=0,seconds=monotonic()-begin))
        lines=['# 安全见证试验独立复核接口修复','',
            '**原六点正常返回；原试验准入安全纠错0/6。** 原继承审查错误地要求所有旧回调不变，实际动作保护条件已前瞻声明替换。失败及原输出封存保留；本附加审查只修正该断言的适用范围。','',
            '完整代理、signed风险缓存及来源的已通过审查不重复执行。原保护后端的计数、绑定与原缓冲验证全部保留；另完成尚未执行的marshal、exp、缓存、轨迹、范数证明及阶段/额外导数成本审查。实际最终安全证书不放宽，原实验不改判。','',
            '本修复无新研究求解、模型前向或导数；旧失败不覆盖。下一步可读取六末点并独立检查实际证书与内部辅助变量的区别。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    except BaseException as exc:
        write_at(OUT,'failure.json',dict(error=repr(exc),old_source_preserved=True,no_retry=True));raise
    finally:seal(OUT,entry)
    sealed=read(OUT/'delivery_manifest.json');verify(sealed['bindings'],sealed['external']);print(read(OUT/'decision.json'),flush=True)


if __name__=='__main__':main()
