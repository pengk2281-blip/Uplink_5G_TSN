import hashlib
from time import monotonic
import numpy as np
from .common import *
from .build import source
from .fixtures import make_qr,independent_qr,design_checks
from ..mainline_slsqp_native_preflight_v1_1.fixtures import make as make_solve

def parity(a,b,hashes):
    assert a.files==b.files
    for k in a.files:
        left=a[k];right=b[k]
        assert left.shape==right.shape and left.dtype==right.dtype
        assert left.tobytes(order='A')==right.tobytes(order='A'),k
        assert hashlib.sha256(left.tobytes(order='A')).hexdigest()==hashes[k]

def main():
    begin=monotonic();cfg=read(PLAN);e=read(OUT/'entry.json');verify(e['bindings'],e['external'])
    if (OUT/'review.json').exists() or (OUT/'review_failure.json').exists():raise FileExistsError('one review; no retry')
    def time_gate():
        if monotonic()-begin>=cfg['review_seconds']:raise TimeoutError('fixed review budget')
    ex=read(OUT/'execution.json');s=read(OUT/'supervision.json')
    assert ex['passed'] and s['exit_code']==0 and s['stop_reason'] is None
    assert len(ex['QR_calls'])==cfg['native_QR_calls']==48 and len(ex['LSI_calls'])==cfg['native_LSI_calls']==6
    assert len(ex['SLSQP_solves'])==cfg['synthetic_solves']==16
    generated,contract=source();assert generated==(OUT/'slsqp_zero_guard.f').read_text(encoding='utf-8')
    assert design_checks()==read(OUT/'design_checks.json')
    qr=[];scalar=[];large=[];solves=[]
    for i in range(0,48,2):
        time_gate();a,b=ex['QR_calls'][i:i+2]
        assert a['case']==b['case']==cfg['QR_cases'][i//2] and a['variant']=='sealed' and b['variant']=='guarded'
        data,d,env=make_qr(a['case']);assert d==a['dimensions']==b['dimensions'] and env==a['environment']==b['environment']
        assert a['before_hashes']==b['before_hashes']
        assert all(hashlib.sha256(v.tobytes(order='A')).hexdigest()==a['before_hashes'][k] for k,v in data.items())
        counts=b['counters'];active=data['E'][:d['me']];lower=active[np.tril_indices(d['me'],-1,d['n'])]
        eligible=np.isfinite(active).all() and not ((active==0)&np.signbit(active)).any() and np.all(lower==0)
        assert counts['qr_calls']==1 and counts['eligible']==int(env==0 and bool(eligible))
        assert counts['reject_environment']==int(env!=0)
        assert counts['reject_matrix']==int(env==0 and not eligible)
        assert 0<=counts['fast_columns']<=d['n']*(d['n']-1)//2
        if a['case'] in ('overflow_up','overflow_sm','mixed_qr','near_pivot'):assert counts['scalar_fallbacks']>0
        with np.load(OUT/a['file'],allow_pickle=False) as aa,np.load(OUT/b['file'],allow_pickle=False) as bb:
            assert a['after_hashes']==b['after_hashes'];parity(aa,bb,a['after_hashes'])
            if a['case'] in cfg['independent_QR_cases']:
                independent=independent_qr(data,d)
                for k,v in independent.items():assert v.tobytes(order='A')==aa[k].tobytes(order='A'),('SCALAR_QR_DIFFERENCE',a['case'],k)
                scalar.append(a['case'])
        qr.append(dict(case=a['case'],all_buffers_bitwise=True,expected_initial_eligible=bool(env==0 and eligible),counters=counts))
    assert len(scalar)==9 and set(scalar)==set(cfg['independent_QR_cases'])
    original={v['case']:v for v in read(AUDIT/'execution.json')['calls'] if v['variant']=='sealed'}
    for row in ex['LSI_calls']:
        time_gate();old=original[row['case']]
        assert row['before_hashes']==old['before_hashes'] and row['dimensions']==old['dimensions']
        assert row['inherited_sealed_seconds']==old['seconds'] and row['inherited_sealed_file']==old['file']
        with np.load(AUDIT/old['file'],allow_pickle=False) as aa,np.load(OUT/row['file'],allow_pickle=False) as bb:
            assert row['after_hashes']==old['after_hashes'];parity(aa,bb,old['after_hashes'])
        if row['large']:
            n=row['dimensions']['n'];c=row['counters']
            assert c['eligible']==1 and c['scalar_fallbacks']==0 and c['invalidations']==0
            assert c['fast_columns']==n*(n-1)//2 and c['skipped_sum_terms']==(n-1)*n*(2*n-1)//6
            ratio=row['seconds']/old['seconds']
            large.append(dict(case=row['case'],original_single_seconds=old['seconds'],candidate_single_seconds=row['seconds'],
                ratio=ratio,passes_frozen_cost_gate=ratio<=cfg['synthetic_large_cost_ratio_max'],counters=c))
    assert len(large)==cfg['required_large_controls']==2
    for i in range(0,16,2):
        time_gate();a,b=ex['SLSQP_solves'][i:i+2]
        assert a['case']==b['case']==cfg['SLSQP_cases'][i//2] and a['variant']=='sealed' and b['variant']=='guarded'
        assert a['calls']==b['calls'] and a['native_calls']==b['native_calls']<=cfg['max_native_calls_per_solve']
        assert a['status']==b['status'] and a['nit']==b['nit'] and a['success']==b['success']
        with np.load(OUT/a['file'],allow_pickle=False) as aa,np.load(OUT/b['file'],allow_pickle=False) as bb:
            assert len(aa.files)==a['native_calls']*64+5
            assert a['after_hashes']==b['after_hashes'];parity(aa,bb,a['after_hashes'])
            target=make_solve(a['case'])['expected']
            if target is None:assert not b['success'] and int(bb['final_status'])!=0
            else:assert np.max(np.abs(bb['final_x']-target))<=1e-8
        solves.append(dict(case=a['case'],whole_reverse_trace_bitwise=True,native_calls_per_variant=a['native_calls'],
            status=a['status'],success=a['success'],candidate_counters=b['counters']))
    assert sum(v['native_calls'] for v in ex['SLSQP_solves'])==ex['native_SLSQP_calls']
    cost_pass=all(v['passes_frozen_cost_gate'] for v in large)
    verify(e['bindings'],e['external']);time_gate()
    write_at(OUT,'review.json',dict(passed=True,QR_cases=qr,independent_scalar_QR_cases=scalar,LSI_cases=list(original),
        synthetic_SLSQP_cases=solves,large_cost_gate=large,full_mutable_buffers_bitwise=True,
        source_contract=contract,seconds=monotonic()-begin,new_native_calls=0))
    write_at(OUT,'decision.json',dict(status='ZERO_GUARD_PREFLIGHT_PASSED' if cost_pass else 'ZERO_GUARD_NUMERICAL_ONLY',
        guarded_elimination_implemented=True,synthetic_cost_benefit=cost_pass,
        synthetic_full_SLSQP_ABI_and_reverse_communication_passed=True,
        installed_in_research=False,stable_runtime_improvement='UNKNOWN',actual_seed19_internal_fraction='UNKNOWN',
        global_feasibility='UNKNOWN',new_research_solver_calls=0,policy_forwards=0,new_research_parameter_points=0,
        training_updates=0,old_trials_resumed=False,training_permission=False,window_permission=False,
        G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
    lines=['# Householder受保护零尾部消除：固定合成与完整接口检验','',
        '**同一计算块的受保护修复已实现，数值及完整合成接口通过。原研究的可靠纠错仍需全范围有限证书。**','',
        '先用负零和Inf×0反例否定无条件删零。快速路径要求活动E为有限、无负零的上三角矩阵，下三角为正零，最近偶数舍入、渐进下溢及异常掩码正常；其他域完整回退。每个标量中间量检查非有限值，出现问题时当前/余列以原H2应用，后续恢复原流程；负零结果保留后退出快速路径。','',
        '向量构造与f变换调用原H12，原乘加顺序、rank阈值、TRSM及研究保护合同保持。代码不在生产调用中修改浮点环境；诊断中的改变只用于固定回退对照，执行后恢复。','',
        '24个小QR控制各原/候选一次，共48次，全部E/f及padding逐位相同。初始资格、三种舍入与FTZ/DAZ回退、溢出/下溢边界及中途回退计数独立核对；九个预定有限控制另由Python标量QR逐位核对。六次候选LSI完整缓冲与父封存原输出逐位一致，原六次LSI未重复。','',
        '|固定大规模LSI控制|原封存单次秒|候选单次秒|候选/原|预注册≤0.5门槛|','|---|---:|---:|---:|---|']
    for v in large:lines.append(f"|{v['case']}|{v['original_single_seconds']:.3f}|{v['candidate_single_seconds']:.3f}|{v['ratio']:.3f}|{v['passes_frozen_cost_gate']}|")
    lines.extend(['',f'固定控制上的成本门槛={cost_pass}。每个大控制{large[0]["counters"]["fast_columns"]}个列应用，共省略{large[0]["counters"]["skipped_sum_terms"]}项零乘加；计数由原循环范围独立重建。时间为跨次单次观察，不能宣称稳定提速、真实seed19解除超时或复杂度意义的RL收益。','',
        '原既有八个小SLSQP问题各原/候选一次，共16次完整合成求解；每次原生调用前后全部32参数缓冲、mode/迭代请求序列及最终结果逐位相同。既有32参数Adapter与36指针ABI保持，infeasible失败保留。尚未覆盖研究2305变量的完整反向通信、实际更新事务或全部18边界。','',
        '后续仅允许形成同一后端的独立接入预检；任何研究验证需另行固定登记、保留原预算及完整证书，旧停止试验不恢复。资格不满足会回退，真实研究中快速路径覆盖和总成本仍未知。共同可行性仍未知。','',
        '原模型/VQ/H/O/RL/PPO/BC/B6/Adam、内部余量、全状态理想/二进制/greedy、范数/目标保护、所有旧No-Go和4N历史绑定例外保持。研究求解、策略前向、研究参数点、训练、发布/checkpoint、环境重放、新O及held-out语义开发读取均0。G8_original=false、G8_claims_closure=true，训练/40位置窗口、8C-5/V3关闭。计算修复不构成RL独立必要性或闭环SLA收益。',''])
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    seal(OUT,e);m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    print(dict(review_passed=True,synthetic_cost_gate=cost_pass,QR_cases=24,scalar_cases=9,LSI_cases=6,SLSQP_cases=8,bindings=len(m['bindings'])),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:write_at(OUT,'review_failure.json',dict(error=repr(exc),no_retry=True));raise
