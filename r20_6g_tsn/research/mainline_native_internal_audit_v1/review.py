from collections import defaultdict,Counter
from time import monotonic
import hashlib,json
import numpy as np
from .common import *
from .build import instrument

def mode_analysis():
    rows=[]
    for cell in ('B4_seed42_cp0','B4_seed7_cp0','B4_seed19_cp0'):
        data=(PARENT/'telemetry'/f'{cell}.jsonl').read_bytes();parts=data.split(b'\n');tail=parts.pop()
        if tail:raise ValueError('unexpected complete-event tail')
        events=[json.loads(s) for s in parts];ent={v['id']:v for v in events if v['kind']=='enter'}
        finished={v['id'] for v in events if v['kind']=='exit'};sums=defaultdict(float);counts=Counter();by_major=defaultdict(Counter)
        for v in events:
            if v['kind']=='exit' and v['stage']=='slsqp_backend':
                mode=ent[v['id']]['details']['mode_before'];sums[mode]+=v['seconds'];counts[mode]+=1
                by_major[str(v['after']['major_iteration_after'])][str(v['after']['mode_after'])]+=1
        pending=[v for v in events if v['kind']=='enter' and v['stage']=='slsqp_backend' and v['id'] not in finished]
        rows.append(dict(cell=cell,returned_seconds_by_entry_mode=dict(sums),returned_calls_by_entry_mode=dict(counts),
            request_modes_by_major={k:dict(v) for k,v in by_major.items()},pending=pending,
            no_saved_last_iterate_or_J=(cell=='B4_seed19_cp0')))
        # Independent pairing directly from event sequence and recorded durations.
        other=defaultdict(float);oc=Counter();stack=[]
        for ev in events:
            if ev['kind']=='enter':stack.append(ev)
            elif ev['kind']=='exit':
                before=stack.pop();assert before['id']==ev['id']
                assert abs(ev['seconds']-(ev['since']-before['since']))<.002
                if before['stage']=='slsqp_backend':
                    k=before['details']['mode_before'];other[k]+=max(0.,ev['since']-before['since']);oc[k]+=1
        assert counts==oc and all(abs(sums[k]-other[k])<.002*counts[k] for k in sums)
    source=(NATIVE/'slsqp_batched.f').read_text(encoding='utf-8')
    assert 'IF (mode) 260, 100, 220' in source and 'GO TO 130' in source and 'CALL lsq (m, meq, n , n3' in source
    result=dict(cells=rows,entry_mode0_or_minus1_enters_curvature_and_search_direction_chain=True,
        derivative_mode_does_not_identify_exact_hot_subroutine=True,mode1_follows_merit_linesearch_path=True,
        original_linear_feasibility_contract_not_current_full_interior_contract=True,current_global_feasibility='UNKNOWN',
        old_cp0_local_linear_witnesses_do_not_certify_current_joint_risk_norm_objective=True,
        new_solver_calls=0,new_policy_forwards=0,new_parameter_points=0,independent_sequence_pairing=True)
    write_at(OUT,'mode_audit.json',result);return result

def main():
    begin=monotonic();cfg=read(PLAN);e=read(OUT/'entry.json');verify(e['bindings'],e['external'])
    end=begin+cfg['review_seconds'];ex=read(OUT/'execution.json');s=read(OUT/'supervision.json')
    assert ex['passed'] and s['exit_code']==0 and s['stop_reason'] is None and len(ex['calls'])==12
    raw=(NATIVE/'slsqp_batched.f').read_text(encoding='utf-8');generated,restored,edits=instrument(raw)
    assert restored==raw and generated==(OUT/'slsqp_profile.f').read_text(encoding='utf-8')
    mode=mode_analysis();answers=[];hotspots=[]
    for j in range(0,12,2):
        if monotonic()>=end:raise TimeoutError('fixed review budget')
        a,b=ex['calls'][j:j+2];assert a['case']==b['case'] and a['large']==b['large'] and a['variant']=='sealed' and b['variant']=='profile'
        assert a['dimensions']==b['dimensions'] and a['before_hashes']==b['before_hashes']
        with np.load(OUT/a['file'],allow_pickle=False) as aa,np.load(OUT/b['file'],allow_pickle=False) as bb:
            assert aa.files==bb.files
            for key in aa.files:
                x=aa[key];y=bb[key];assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes(order='A')==y.tobytes(order='A')
                assert hashlib.sha256(x.tobytes(order='A')).hexdigest()==a['after_hashes'][key]==b['after_hashes'][key]
            assert int(aa['mode'])==(5 if a['case'] in ('singular','nan_pivot') else 1)
            if a['case']=='normal':assert np.max(np.abs(aa['x']-.5))<1e-8
            if a['case']=='zero_rows':assert np.array_equal(aa['x'],np.array([2.,2.]))
        stats=b['internal'];freq=stats['LSI']['frequency']
        assert all(v['frequency']==freq and 0<=v['exclusive_ticks']<=v['inclusive_ticks'] for v in stats.values())
        assert sum(v['exclusive_ticks'] for v in stats.values())==stats['LSI']['inclusive_ticks']
        assert stats['LSI']['calls']==1 and stats['QR']['calls']==1 and stats['H12']['calls']>=2*a['dimensions']['n']
        ratio=stats['QR']['inclusive_ticks']/stats['LSI']['inclusive_ticks']
        answers.append(dict(case=a['case'],all_mutable_buffers_bitwise=True,QR_fraction=ratio,profile_stats=stats))
        if a['large']:hotspots.append(dict(case=a['case'],QR_fraction=ratio,passes_frozen_fraction=ratio>=cfg['hotspot_fraction'],H12_calls=stats['H12']['calls']))
    assert len(hotspots)==cfg['hotspot_required_large_controls']==2
    chosen=all(v['passes_frozen_fraction'] for v in hotspots)
    if monotonic()>=end:raise TimeoutError('fixed review budget')
    verify(e['bindings'],e['external'])
    write_at(OUT,'review.json',dict(passed=True,buffer_comparisons=answers,native_LSI_calls_verified=12,
        exact_source_restoration=True,internal_ticks_partition_verified=True,mode_audit_independent=True,seconds=monotonic()-begin))
    write_at(OUT,'decision.json',dict(status='DATA_FREE_INTERNAL_AUDIT_PASSED',
        synthetic_QR_hotspot_supported=chosen,hotspot_cases=hotspots,
        selected_compute_block='Householder multi-vector application' if chosen else None,
        actual_seed19_internal_fraction='UNKNOWN',global_feasibility='UNKNOWN',
        repair_implemented=False,new_research_solver_calls=0,old_trials_resumed=False,training_permission=False,window_permission=False,
        G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
    lines=['# 原生内部成本与共同可行性边界','',
        '**已完成封存日志审查及数据无关内部定位；未续跑研究求解，也未解除可靠纠错阻断。**','',
        '|研究边界|初始化后端秒|导数返回后后端秒|函数返回后后端秒|','|---|---:|---:|---:|']
    for r in mode['cells']:
        q=r['returned_seconds_by_entry_mode'];lines.append(f"|{r['cell']}|{q.get(0,0):.3f}|{q.get(-1,0):.3f}|{q.get(1,0):.3f}|")
    lines.extend(['','源码将主要时间限定到曲率更新与搜索方向求解链。mode请求不等于主迭代数，尚未在真实seed19内部记录子程序占比，最后未返回区间不补算。','',
        '|合成大控制|QR/LSI比例|H12调用数|预注册50%热点门槛|','|---|---:|---:|---|'])
    for r in hotspots:lines.append(f"|{r['case']}|{r['QR_fraction']:.2%}|{r['H12_calls']}|{r['passes_frozen_fraction']}|")
    lines.extend(['',f'12次原生LSI调用全部可变缓冲与原冻结后端逐位相同，计时源去除后逐字节恢复原Fortran，计时栈及exclusive分解独立复核。构建、输入、原生函数、全量输出均绑定。选择计算块={"Householder多向量应用" if chosen else "未达到预注册门槛，停止于诊断"}。','',
        '计时插入会增加开销，两个合成控制不复制真实研究矩阵；这里只支持该固定计算形状上的热点定位，不能宣称seed19真实QR占比或唯一根因。修复尚未实现，任何后续向量化须保留rank阈值、padding及全保护门槛，并单独验证数值与接口。','',
        '旧九个cp0线性排序方向的工程证据不覆盖当前全状态风险、内部余量、有限网络、目标与范数。最新两个有限点只证明各自可行；seed19仍无最终点/J。当前共同可行性未知，不能由超时、旧LP状态或合成可行输入证明不可行/可行。','',
        '研究求解、策略前向、新研究点、训练、环境重放、新O、held-out语义开发读取均0；原模型/VQ/H/O/RL/Adam、所有旧No-Go及4N例外保持。G8_original=false、G8_claims_closure=true，训练/窗口/8C-5/V3关闭。计算定位不是RL独立作用或闭环收益。',''])
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    seal(OUT,e);m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    print(dict(review_passed=True,synthetic_hotspot=chosen,bindings=len(m['bindings']),research_solver_calls=0),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:write_at(OUT,'review_failure.json',dict(error=repr(exc),no_retry=True));raise
