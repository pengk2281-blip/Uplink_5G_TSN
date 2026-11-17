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
        selected=('slsqp_backend','binary_binding','binding_guard','signed_cache_binding','signed_risk_values')
        ex=read(RUN/'execution.json');d=read(RUN/'decision.json');er=read(RUN/'exp_review.json');assert er['passed']
        lines=['# 完整缓存序列化接入后：原预算实际成本复核','',
            f'**本登记完成{d["completed"]}/18，SAFE_CORRECTION={d["finite_correction_cells"]}，可靠纠错={d["reliable_correction_verified"]}。只读分解及八个反例复核通过。**','',
            '|边界|窗口秒|后端秒|完整绑定秒|其他绑定秒|完整缓存秒|风险值秒|其他已返回秒|未分配秒|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for row in report['cells']:
            values=[row['returned_stages'].get(key,{}).get('exclusive_seconds',0.) for key in selected]
            rest=row['returned_exclusive_seconds']-sum(values)
            lines.append('|'+row['cell']+'|'+'|'.join(f'{v:.3f}' for v in [row['window_seconds'],*values,rest,row['unassigned_observation_seconds']])+'|')
        lines.extend(['','原日志起点与结束/监督停止观察定义窗口；排除准备、一次初始builtin对照和最终证书。结束晚于窗口的调用保守排除，不杜撰部分耗时。开放父子调用不重复相加；停止栈不能指认唯一根因。',''])
        for row in report['cells']:
            if row['completed']:continue
            c=row['final_counts'];lines.append(f'{row["cell"]}：最后完整参数/J计数{c["parameter_evaluations"]}/{c["jacobian_evaluations"]}，仅为下界；开放栈'+', '.join(v['stage'] for v in row['pending'])+'。')
        lines.extend(['','## 实际指数复用与证据边界',''])
        for row in er['cells']:
            if row['returned_counts'] is None:
                lines.append(row['cell']+'：强制停止后指数计数UNKNOWN。');continue
            c=row['returned_counts'];lines.append(row['cell']+'：'+str(c)+f'；按请求减少exp调用{100*c["hits"]/c["requests"]:.2f}%。')
        lines.extend(['','指数计数包含正常返回构造器的全部当前风险评价，计数不是solver窗口的独立exp计时。不同运行的轨迹和工作量可能不同，不能以总时长比宣称稳定因果提速。父两个合成规模风险/系数中位数下降约21%，其余开销仍存在。','',
            '完整7680状态、2305参数、每次完整绑定/缓存/ABI核对、80/160位风险、原严格门槛和预算保持。新增完整缓存检查计时已单列；布局、固定表及其他binding_guard/pack残余仍不能视为纯哈希或复制。风险区间/系数/exp及marshal内部未细分。下一步依据实际最大开销检查保持原字节、浮点顺序与保护的计算改进；此审查未选新候选，不重测旧No-Go。','',
            '主分析复用封存树扣除，独立复核使用封存不同区间扫描，八个嵌套/范围/开放调用反例保留。共享原日志时钟与SHA工具；没有独立重建时钟。研究前向、参数点、求解、训练、checkpoint语义读取均0。旧与本登记均关闭，训练/窗口、8C-5/V3继续关闭。',''])
        with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
        write('decision.json',dict(status='READ_ONLY_POST_CACHE_MARSHAL_COST_AUDIT_PASSED',new_optimization_selected=False,
            trial_completed=d['completed'],finite_correction_cells=d['finite_correction_cells'],
            reliable_correction_verified=d['reliable_correction_verified'],global_feasibility='UNKNOWN',
            old_prefix_candidate_NoGo_preserved=True,training_permission=False,window_permission=False,
            G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
        window=report['cells'][-1]['window_seconds']
        seal(read(OUT/'entry.json'))
        print(dict(review_passed=True,synthetic_counterexamples=len(names),last_cell_window_seconds=window),flush=True)
    except BaseException as exc:write('failure.json',dict(phase='review',error=repr(exc),no_retry=True));raise


if __name__=='__main__':main()
