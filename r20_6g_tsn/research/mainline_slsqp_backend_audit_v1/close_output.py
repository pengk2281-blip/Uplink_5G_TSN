"""Independent output-only closure after the frozen finalizer's duplicate key.

No numerical tasks, optimizer calls, or changes to the original frozen sources.
"""
from time import monotonic
from .common import OUT,PLAN,read,write_at,verify_until,seal


def main():
    entry=read(OUT/'closure_entry.json');end=monotonic()+120;verify_until(entry,end)
    cfg=read(PLAN);r=read(OUT/'review.json');e=read(OUT/'execution.json')
    assert r['passed'] and r['checks']==83 and e['status']=='COMPLETED'
    assert not (OUT/'decision.json').exists() and not (OUT/'delivery_manifest.json').exists()
    write_at(OUT,'output_failure.json',dict(phase='frozen finalize: decision output',
        error="TypeError: dict() got multiple values for keyword argument 'new_research_trial_registered'",
        affected='metadata output only',execution_or_review_repeated=False,original_source_changed=False,
        diagnosis_numeric_tasks=4,prototype_runs=1,independent_numeric_review_passed=True))
    # Keep closed values in one map; do not introduce duplicate keyword arguments.
    decision=dict(cfg['closed'])
    decision.update(status='BACKEND_DIAGNOSTIC_COMPLETED',complete_backend_repair=False,prototype_only=True,
        real_finite_correction='UNKNOWN',real_reliable_behavior_preservation='UNKNOWN',old_trial_resumed=False,
        backend_compiler_blocking=True,conditional_step='independent backend build and full safety preflight',
        G8_claims_closure=True,output_only_closure_repair=True,numeric_tasks_repeated=0)
    write_at(OUT,'decision.json',decision)
    lines=['# 数值审查限制与收尾记录','',
      '四组原编译SLSQP各一次，共4次数值诊断求解；研究边界solver为0，训练更新为0。这里的“研究checkpoint读取0”指未反序列化或解释研究checkpoint；完整性哈希仍读取父封存文件字节，不等于所有文件物理读取为0。','',
      '固定取消误差反例中，标量和批量输出逐位相同，两者均与Fraction真值相差1。这是“后向误差小不代表分量真值精确”的反例，不能说本轮实测发现两种实现输出不同。固定小型例相同，也不能证明对任意输入或完整SLSQP有限轨迹逐位等价。','',
      '0.5秒只覆盖独立批量变换及其输入复制/检查；13.734秒覆盖原完整SLSQP的编译调用。二者任务范围不同，不能相除作为实测提速倍率。没有内部LSI单独计时，也没有用新内核运行真实边界。','',
      '原finalize源文件冻结后出现decision字段重复错误，build_capability.json和RESULTS.md已经生成；未生成decision或manifest。原源文件与部分输出保留。另冻结close_output入口只补齐失败记录、解释限制、决定与封存，无优化器、原型或数值复核重跑。','',
      '实际作用链继续为：指导进入已有证据；可靠纠错未知；保持正确行为未知。原完整证书0/18。只有独立后端编译和完整接口预检完成后，才有依据考虑新的原预算有限验证。','']
    with (OUT/'LIMITATIONS_AND_CLOSURE.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    verify_until(entry,end);seal(entry)
    m=read(OUT/'delivery_manifest.json');verify_until(m,end)
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=cfg['output_bytes']
    print(dict(sealed=True,bindings=len(m['bindings']),mismatches=0,numeric_tasks_repeated=0))


if __name__=='__main__':main()
