import hashlib
from time import monotonic
import numpy as np
from .common import *
from .build import source
from .fixtures import fixture,scalar_reference

def buffers_equal(left,right,hashes):
    assert left.files==right.files
    for k in left.files:
        a=left[k];b=right[k]
        assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes(order='A')==b.tobytes(order='A'),k
        assert hashlib.sha256(a.tobytes(order='A')).hexdigest()==hashes[k]

def main():
    begin=monotonic();cfg=read(PLAN);e=read(OUT/'entry.json');verify(e['bindings'],e['external'])
    if (OUT/'review.json').exists() or (OUT/'review_failure.json').exists():raise FileExistsError('one review; no retry')
    ex=read(OUT/'execution.json');s=read(OUT/'supervision.json')
    assert ex['passed'] and s['exit_code']==0 and s['stop_reason'] is None
    assert len(ex['H12_calls'])==cfg['native_H12_calls']==48 and len(ex['LSI_calls'])==cfg['native_LSI_calls']==6
    generated,proof=source();assert generated==(OUT/'slsqp_block4.f').read_text(encoding='utf-8')
    hchecked=[];scalar_checked=[];lsi_checked=[]
    for i in range(0,48,2):
        a,b=ex['H12_calls'][i:i+2]
        assert a['case']==b['case']==cfg['H12_cases'][i//2] and a['variant']=='sealed' and b['variant']=='block4'
        data,dims=fixture(a['case']);assert dims==a['dimensions']==b['dimensions'] and a['before_hashes']==b['before_hashes']
        assert all(hashlib.sha256(v.tobytes(order='A')).hexdigest()==a['before_hashes'][k] for k,v in data.items())
        with np.load(OUT/a['file'],allow_pickle=False) as aa,np.load(OUT/b['file'],allow_pickle=False) as bb:
            assert a['after_hashes']==b['after_hashes'];buffers_equal(aa,bb,a['after_hashes'])
            if a['case'] in cfg['independent_finite_cases']:
                result=scalar_reference(data,dims)
                for k,v in result.items():assert v.tobytes(order='A')==aa[k].tobytes(order='A'),('SCALAR_REFERENCE_DIFFERENCE',a['case'],k)
                scalar_checked.append(a['case'])
        hchecked.append(a['case'])
        if monotonic()-begin>=cfg['review_seconds']:raise TimeoutError('fixed review budget')
    assert set(scalar_checked)==set(cfg['independent_finite_cases']) and len(scalar_checked)==8
    old=read(PARENT/'execution.json');oldrows={v['case']:v for v in old['calls'] if v['variant']=='sealed'}
    for row in ex['LSI_calls']:
        parent=oldrows[row['case']]
        assert row['before_hashes']==parent['before_hashes'] and row['dimensions']==parent['dimensions']
        assert row['inherited_sealed_seconds']==parent['seconds'] and row['inherited_sealed_file']==parent['file']
        with np.load(PARENT/parent['file'],allow_pickle=False) as aa,np.load(OUT/row['file'],allow_pickle=False) as bb:
            assert parent['after_hashes']==row['after_hashes'];buffers_equal(aa,bb,parent['after_hashes'])
        lsi_checked.append(row['case'])
    assert len(lsi_checked)==6 and len(set(lsi_checked))==6
    verify(e['bindings'],e['external'])
    assert monotonic()-begin<cfg['review_seconds']
    write_at(OUT,'review.json',dict(passed=True,H12_cases=hchecked,independent_scalar_cases=scalar_checked,LSI_cases=lsi_checked,
        whole_buffers_bitwise=True,source_contract=proof,seconds=monotonic()-begin,new_native_calls=0,
        aliasing_domain_limited_to_LSI_disjoint_columns=True,floating_exception_order_certified=False))
    write_at(OUT,'decision.json',dict(status='HOUSEHOLDER_BLOCK_DATA_FREE_PREFLIGHT_PASSED',implemented=True,
        installed_in_research=False,full_SLSQP_ABI_and_reverse_communication_tested=False,
        stable_runtime_improvement='UNKNOWN',actual_seed19_internal_fraction='UNKNOWN',global_feasibility='UNKNOWN',
        new_research_solver_calls=0,policy_forwards=0,new_research_parameter_points=0,training_updates=0,
        old_trials_resumed=False,training_permission=False,window_permission=False,
        G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
    lines=['# Householder多列计算修复：实现与固定合成检验','',
        '**唯一计算修复已实现；数据无关检验通过。尚未接入研究求解，可靠纠错仍未完成全范围验收。**','',
        '原内部诊断的两个大控制QR/LSI占比为84.82%、84.54%。新实现只替换LSI第一次h12调用位置，每组四列，保留每列乘加顺序、sm=0跳过、原向量构造和剩余列/跨步回退。rank阈值、TRSM、原研究合同及预算不改。','',
        '24个H12固定接口控制，各原/候选一次共48次：全部U、UP、C缓冲逐位相同；另八个预定有限控制用独立标量实现逐位复核。包括抵消、带符号零、NaN/Inf、下溢、跨步与列跨度重叠回退，负例/非有限值不以近似相等替代。','',
        '六次候选LSI与父六份封存输出完整逐位比较，包含E/f/G/h/x/xnorm/w/jw/mode及padding。父原调用未重复，所有输入/输出与DLL哈希绑定。','',
        '|大规模合成LSI控制|父原后端单次秒|候选单次秒|全部可变缓冲|','|---|---:|---:|---|']
    for row in ex['LSI_calls']:
        if row['large']:lines.append(f"|{row['case']}|{row['inherited_sealed_seconds']:.3f}|{row['seconds']:.3f}|逐位一致|")
    lines.extend(['','这些是跨次、顺序固定的一次测量，尚不证明稳定提速或真实seed19解除超时。新完整SLSQP接口及reverse communication尚未检查，不自动准入原构造器。非重叠是LSI调用域前提；单独接口的任意别名、异常标志触发顺序和任意输入均未认证。','',
        '下一步仅为同一计算块的完整后端接口预检和受控接入设计；通过前不登记研究验证，不恢复旧停止试验。原两个B4边界局部安全纠错证据保持，但共同可行性与全18边界可靠性仍未知。','',
        '研究求解、策略前向、参数点、训练、checkpoint、环境重放、新O及held-out语义开发读取均0。原RL/PPO/BC/B6、VQ/H/O、损失/范数/风险保护、所有旧No-Go及4N历史绑定例外保留。G8_original=false、G8_claims_closure=true，训练/窗口、8C-5/V3关闭。此处为计算可执行性修复，不是RL独立贡献或闭环SLA收益。',''])
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    seal(OUT,e);m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    print(dict(review_passed=True,H12_cases=24,scalar_cases=8,LSI_cases=6,bindings=len(m['bindings'])),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:write_at(OUT,'review_failure.json',dict(error=repr(exc),no_retry=True));raise
