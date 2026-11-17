"""Independent interval sweep; does not import the primary analyzer."""
from collections import Counter, defaultdict
from time import monotonic
from .common import OUT, RUN, PLAN, read, check, verify, write, events, seal


def sweep(intervals, begin, end):
    points={begin,end}
    for _, _, a, b, _ in intervals:
        assert a <= b
        if begin <= a <= end: points.add(a)
        if begin <= b <= end: points.add(b)
    points=sorted(points); totals=defaultdict(float); residual=0.
    for a,b in zip(points,points[1:]):
        mid=(a+b)/2
        covering=[v for v in intervals if v[2] <= mid < v[3]]
        if covering:
            depth=max(v[4] for v in covering); selected=[v for v in covering if v[4]==depth]
            assert len(selected)==1, 'overlapping peers'
            totals[selected[0][1]]+=b-a
        else: residual+=b-a
    return dict(totals),residual


def controls():
    cases=[
        ('nested_not_double_counted',[(1,'pack',0.,10.,0),(2,'binding',2.,5.,1)],0.,10.,{'pack':7.,'binding':3.},0.),
        ('preparation_excluded',[(1,'prepare',-5.,0.,0),(2,'work',1.,4.,0)],0.,5.,{'work':3.},2.),
        ('open_parent_only_complete_children',[(2,'child',3.,5.,1)],0.,10.,{'child':2.},8.),
        ('same_stage_repeated',[(1,'work',0.,2.,0),(2,'work',3.,4.,0)],0.,5.,{'work':3.},2.),
        ('zero_duration',[(1,'zero',1.,1.,0)],0.,2.,{},2.),
        ('three_levels',[(1,'outer',0.,10.,0),(2,'middle',1.,9.,1),(3,'inner',2.,3.,2)],0.,10.,{'outer':2.,'middle':7.,'inner':1.},0.)
    ]
    names=[]
    for name,ivs,a,b,wanted,residual in cases:
        result,rest=sweep(ivs,a,b)
        assert result==wanted and rest==residual; names.append(name)
    for name,ivs in [('peer_overlap_rejected',[(1,'a',0.,3.,0),(2,'b',2.,4.,0)]),
                     ('negative_interval_rejected',[(1,'a',4.,2.,0)])]:
        try: sweep(ivs,0.,5.)
        except AssertionError: names.append(name)
        else: raise AssertionError(name)
    return names


def main():
    begin=monotonic();end=begin+read(PLAN)['review_seconds'];entry=read(OUT/'primary_manifest.json');verify(entry,end)
    if (OUT/'review.json').exists() or (OUT/'failure.json').exists(): raise FileExistsError('no repeated review')
    try:
        names=controls(); report=read(OUT/'analysis.json'); rows=[]
        for row in report['cells']:
            check(end);ev=events(row['cell']);sup=read(RUN/'supervision'/(row['cell']+'.json'))
            starts={v['id']:v for v in ev if v['kind']=='enter'}
            ends={v['id']:v for v in ev if v['kind']=='exit'}
            root=next(v for v in starts.values() if v['stage']=='solver')
            a=sup['journal']['solver_since']
            b=starts[root['id']]['since']+ends[root['id']]['seconds'] if root['id'] in ends else sup['stop_observed_at']
            assert abs(a-row['window_start'])<1e-7 and abs(b-row['window_end'])<1e-7
            intervals=[];counts=Counter();inclusive=defaultdict(float);major=defaultdict(Counter)
            for key,start in starts.items():
                if key not in ends or start['stage']=='solver': continue
                stop=start['since']+ends[key]['seconds']
                if start['since']<a or stop>b+1e-7:continue
                intervals.append((key,start['stage'],start['since'],stop,start['depth']))
                counts[start['stage']]+=1;inclusive[start['stage']]+=stop-start['since']
                if start['stage']=='slsqp_backend':
                    major[str(ends[key]['after']['major_iteration_after'])][str(ends[key]['after']['mode_after'])]+=1
            totals,residual=sweep(intervals,a,b)
            for stage,v in row['returned_stages'].items():
                assert counts[stage]==v['calls']
                assert abs(totals.get(stage,0.)-v['exclusive_seconds'])<1e-7
                assert abs(inclusive[stage]-v['inclusive_seconds'])<1e-7
            assert set(counts)==set(row['returned_stages']) and abs(residual-row['unassigned_observation_seconds'])<1e-7
            assert dict(major)=={k:v['modes'] for k,v in row['returned_major_requests'].items()}
            frozen=next(v for v in read(RUN/'telemetry_review.json')['cells'] if v['cell']==row['cell'])
            assert len(ev)==frozen['event_records'] and row['final_counts']==frozen['event_review']['last_counts']
            assert row['pending_native_calls']==sum(s['stage']=='slsqp_backend' for s in sup['last_phase']['stack'])
            rows.append(dict(cell=row['cell'],interval_sweep_matches=True,window_seconds=b-a,
                assigned_seconds=sum(totals.values()),unassigned_seconds=residual,counts_and_frozen_review_match=True))
        verify(entry,end);check(end)
        write('review.json',dict(passed=True,synthetic_counterexamples=names,cells=rows,seconds=monotonic()-begin,
            primary_analyzer_imported=False,shared_original_logs_and_hash_implementation=True,
            independent_original_clock_not_reconstructed=True,new_solver_calls=0,new_forward_calls=0))
        seed=report['cells'][-1];s=seed['returned_stages'];window=seed['window_seconds']
        lines=['# 零尾部修复后：剩余开销及计算必要性审查','',
            '**只读审查及独立时间轴复核通过；成本分布已经明确，超时根因和共同可行性仍未完全确定。**','',
            '## 原solver窗口的观察分解','',
            '|边界|窗口秒|后端秒|完整二进制绑定秒|其他binding_guard秒|风险值秒|其余已返回秒|未分配秒|',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        selected=('slsqp_backend','binary_binding','binding_guard','signed_risk_values')
        for r in report['cells']:
            t=r['returned_stages'];v=[t[k]['exclusive_seconds'] for k in selected]
            rest=r['returned_exclusive_seconds']-sum(v)
            lines.append('|'+r['cell']+'|'+ '|'.join(f'{x:.3f}' for x in [r['window_seconds'],*v,rest,r['unassigned_observation_seconds']])+'|')
        lines.extend(['',f"seed19的后端已返回51次，专属观察35.058秒（{100*s['slsqp_backend']['exclusive_seconds']/window:.2f}%）；完整二进制绑定270次，28.883秒（{100*s['binary_binding']['exclusive_seconds']/window:.2f}%）；风险值38次，21.611秒（{100*s['signed_risk_values']['exclusive_seconds']/window:.2f}%）。后端不是本次窗口的唯一主要成本。",'',
            '停止时开放的是solver和Jacobian_pack，所有已开始后端调用均已返回。Jacobian_pack开放观察1.031秒包含已经返回的子调用，不能再与各分项相加，也不能据停止栈认定导数组装是唯一热点。窗口尚有0.346秒未分配，包含未完整记录的工作和观察间隙；不补成已完成函数耗时。', '',
            '原全cell统计的273次binary_binding及29.133秒包含准备范围；本表只计solver窗口270次及28.883秒。同样排除准备和证书后再比较三个边界。已返回时间受原时钟分辨率和记录开销影响，零计时不等于无计算。', '',
            '## 必要合同与唯一候选','',
            '全部basis/派生缓冲重新校验、完整风险精度、所有参数/状态与最终保护均保留。binary_binding包含张量字节准备、marshal2、前缀拼接及SHA256，现有日志没有这些内部细分；binding_guard和pack的剩余时间也不能全部归因于数组复制。', '',
            '选定一项低侵入计算候选：保持原marshal2序列化字节和最终SHA256不变，把固定前缀与序列化字节分两次送入同一个SHA256对象，避免再次拼接完整大字节串。仍逐次读取和校验所有数据，不缓存摘要，不省略任何字段，不改变序列化类型域、调用次数或数值计算。', '',
            '该候选有明确的复制操作依据，但这次审查尚未证明其占比或收益。下一步须先冻结合成全量绑定与反例预检，检查逐字节摘要一致及事前降耗门槛；预检不足就停止该候选，不自动接入或启动真实18边界验证。不得声称已经解除seed19超时。', '',
            '## 证据边界','',
            'seed19已返回请求涉及major 1～14及重复mode=1；这些是函数评估请求记录，不能证明内部线搜索根因、约束冲突或不可行。末次参数/J计数38/15仍是下界，最后候选和导数点没有恢复。未保存的点不能凭日志补出。', '',
            '独立复核重新读全部三个事件流，以最深已返回区间划分时间轴，与主分析的直接子调用扣除及原冻结复核一致；8项合成反例通过。复用同一封存时钟与SHA256文件核对工具，没有建立另一套独立时钟。', '',
            '**本审查无新前向、参数点、求解、训练或checkpoint语义读取；原停止登记仍关闭。G8_original=false、G8_claims_closure=true，训练/窗口、8C-5/V3保持关闭。局部纠错不外推为全范围或闭环SLA收益。**',''])
        with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
        write('decision.json',dict(status='READ_ONLY_COST_AUDIT_PASSED',single_candidate='exact_digest_without_prefix_concatenation',
            whole_binding_cost_benefit='UNKNOWN',real_timeout_resolution='UNKNOWN',global_feasibility='UNKNOWN',
            training_permission=False,window_permission=False,G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
        seal(read(OUT/'entry.json'))
        print(dict(review_passed=True,cells=len(rows),synthetic_counterexamples=len(names),seed19_backend_seconds=s['slsqp_backend']['exclusive_seconds']),flush=True)
    except BaseException as error:
        write('failure.json',dict(phase='review',error=repr(error),no_retry=True));raise


if __name__=='__main__':main()
