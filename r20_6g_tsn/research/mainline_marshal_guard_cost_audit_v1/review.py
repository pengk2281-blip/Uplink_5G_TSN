"""Independent interval sweep over the same original clocks, not the primary tree."""
from collections import Counter,defaultdict
from time import monotonic
from .common import *
from ..mainline_zero_guard_cost_audit_v1.review import sweep,controls


def main():
    begin=monotonic();end=begin+read(PLAN)['review_seconds'];entry=read(OUT/'primary_manifest.json');verify(entry,end)
    if (OUT/'review.json').exists() or (OUT/'failure.json').exists():raise FileExistsError('no repeated review')
    try:
        names=controls();report=read(OUT/'analysis.json');rows=[]
        for row in report['cells']:
            check(end);ev=events(row['cell']);sup=read(RUN/'supervision'/(row['cell']+'.json'))
            starts={v['id']:v for v in ev if v['kind']=='enter'};ends={v['id']:v for v in ev if v['kind']=='exit'}
            root=next(v for v in starts.values() if v['stage']=='solver')
            a=sup['journal']['solver_since'];b=root['since']+ends[root['id']]['seconds'] if root['id'] in ends else sup['stop_observed_at']
            assert abs(a-row['window_start'])<1e-7 and abs(b-row['window_end'])<1e-7
            intervals=[];counts=Counter();inclusive=defaultdict(float);major=defaultdict(Counter)
            for key,start in starts.items():
                if key not in ends or start['stage']=='solver':continue
                stop=start['since']+ends[key]['seconds']
                if start['since']<a or stop>b+1e-7:continue
                intervals.append((key,start['stage'],start['since'],stop,start['depth']))
                counts[start['stage']]+=1;inclusive[start['stage']]+=stop-start['since']
                if start['stage']=='slsqp_backend':major[str(ends[key]['after']['major_iteration_after'])][str(ends[key]['after']['mode_after'])]+=1
            totals,residual=sweep(intervals,a,b)
            for stage,value in row['returned_stages'].items():
                assert counts[stage]==value['calls'] and abs(totals.get(stage,0.)-value['exclusive_seconds'])<1e-7
                assert abs(inclusive[stage]-value['inclusive_seconds'])<1e-7
            assert set(counts)==set(row['returned_stages']) and abs(residual-row['unassigned_observation_seconds'])<1e-7
            assert dict(major)=={k:v['modes'] for k,v in row['returned_major_requests'].items()}
            frozen=next(v for v in read(RUN/'telemetry_review.json')['cells'] if v['cell']==row['cell'])
            assert len(ev)==frozen['event_records'] and row['final_counts']==frozen['event_review']['last_counts']
            assert row['pending_native_calls']==sum(v['stage']=='slsqp_backend' for v in sup['last_phase']['stack'])
            initial=[v for v in starts.values() if v['stage']=='marshal_initial_builtin_control'];assert len(initial)==1
            assert initial[0]['id'] in ends and initial[0]['since']+ends[initial[0]['id']]['seconds']<a
            assert 'marshal_initial_builtin_control' not in counts
            rows.append(dict(cell=row['cell'],interval_sweep_matches=True,window_seconds=b-a,
                assigned_seconds=sum(totals.values()),unassigned_seconds=residual,counts_and_frozen_review_match=True,
                initial_builtin_control_excluded=True))
        verify(entry,end);check(end)
        write('review.json',dict(passed=True,synthetic_counterexamples=names,cells=rows,seconds=monotonic()-begin,
            primary_analyzer_imported=False,interval_sweep_implementation_inherited=True,
            shared_original_logs_and_hash_implementation=True,independent_original_clock_not_reconstructed=True,
            new_solver_calls=0,new_forward_calls=0,checkpoint_semantic_reads=0))
        selected=('slsqp_backend','binary_binding','binding_guard','signed_risk_values')
        lines=['# 完整绑定修复后：原预算停止的剩余成本','',
            '**新完整绑定在真实输入上接通，seed19仍超时；只读分解与独立时间轴复核通过。**','',
            '|边界|窗口秒|后端秒|完整二进制绑定秒|其他binding_guard秒|风险值秒|其余已返回秒|未分配秒|',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for row in report['cells']:
            values=[row['returned_stages'][key]['exclusive_seconds'] for key in selected]
            rest=row['returned_exclusive_seconds']-sum(values)
            lines.append('|'+row['cell']+'|'+'|'.join(f'{v:.3f}' for v in [row['window_seconds'],*values,rest,row['unassigned_observation_seconds']])+'|')
        seed=report['cells'][-1];s=seed['returned_stages'];window=seed['window_seconds']
        lines.extend(['','## 停止窗口的实际含义',''])
        for key in selected:
            value=s[key];lines.append(f'{key}：已返回{value["calls"]}次，专属观察{value["exclusive_seconds"]:.3f}秒，占窗口{100*value["exclusive_seconds"]/window:.2f}%。')
        c=seed['final_counts'];pending=', '.join(v['stage'] for v in seed['pending'])
        lines.extend(['',f'最后完整参数/J计数{c["parameter_evaluations"]}/{c["jacobian_evaluations"]}，仅为下界；开放栈{pending}，没有最终候选。开放观察含已返回子调用，不能与分项重复相加，不能从停止栈指认唯一根因。','',
            '本表以原solver起点和监督停止观察为边界，排除准备、一次初始builtin对照及最终证书。边界之后才结束的调用按事前规则保守排除，不补其裁剪成本。已返回次数与跨次轨迹可能不同，不能把总时间比或更多已完成工作当成稳定提速。','',
            '仍需保留每次完整字段和派生缓冲重读、17项ABI/方法来源、风险精度、全部2305参数/7680状态和原最终保护。日志没有binary_binding内部或风险区间/系数的分项时钟；binding_guard剩余也不是纯哈希。下一轮应依据这些已核对的实际成本审查可保持合同的计算复用，再单独登记合成验证；本审查未选新优化，不恢复此前前缀候选No-Go。','',
            '主分析复用封存树扣除代码，独立复核沿用不同的最深区间扫描，八项嵌套/范围/开放调用反例通过。二者共享原日志时钟和文件SHA工具，没有重建独立时钟。','',
            '**本审查无新前向、参数点、求解、训练或checkpoint语义读取，旧和本次停止试验均保持关闭。完整可靠纠错仍2/18，整体可行性未知；训练/窗口、8C-5/V3关闭，G8_original=false、G8_claims_closure=true。**',''])
        with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
        write('decision.json',dict(status='READ_ONLY_POST_MARSHAL_COST_AUDIT_PASSED',new_optimization_selected=False,
            real_timeout_resolved=False,reliable_correction_verified=False,global_feasibility='UNKNOWN',
            old_prefix_candidate_NoGo_preserved=True,training_permission=False,window_permission=False,
            G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
        seal(read(OUT/'entry.json'))
        print(dict(review_passed=True,synthetic_counterexamples=len(names),seed19_window_seconds=window),flush=True)
    except BaseException as exc:write('failure.json',dict(phase='review',error=repr(exc),no_retry=True));raise


if __name__=='__main__':main()
