import shutil
from time import monotonic
from .common import *
from .controls import initialization,main as controls
from ..mainline_constraint_representation_trial_v1.finalize import closed

def close_failed():
    if (OLD/'delivery_manifest.json').exists():raise FileExistsError('failed preflight already closed')
    entry=read(OLD/'entry.json');verify(entry['bindings'],entry['external'])
    diagnosis=initialization();write_at(OLD,'failure_diagnosis.json',diagnosis)
    r=read(OLD/'native_context/cells/B5_seed42_cp0.json');s=read(OLD/'native_supervision.json')
    assert s['exit_code']==1 and s['stop_reason'] is None and r['finite']['status']=='UNSAFE' and not r['finite']['norm_safe']
    write_at(OLD,'decision.json',dict(status='INTEGRATION_PREFLIGHT_NOT_PASSED',original_process_exit_code=1,
        primary_control_checks=read(OLD/'implementation_checks.json')['checks']+read(OLD/'binding_controls.json')['checks'],
        actual_native_synthetic_solves=1,native_numerical_branch_completed=True,actual_7680_certificate_cells=0,
        initialized_hook_check_failed=True,research_solver_calls=0,research_updates=0,**closed()))
    lines=['# 编译后端接入预检：失败及关闭','',
        '**预检未通过，研究试验未登记。原数值分支完成后，钩子基线断言失败；原进程exit=1保留。**','',
        '150+63原主检查完成。一次B5四状态真实编译求解正常返回，全代理通过；原实际存储证书纠正2个动作，但因精确位移范数上界不满足，判为UNSAFE。没有训练更新或发布。','',
        '独立无数值控制确认首次创建优化器包装Adam.step，原检查将初始化前钩子与初始化后钩子比较；全局随机状态不变。修正仅是检查基线，原断言及其失败凭证不删除。','',
        '不重复此数值求解。后续独立预检仅复核既有数值结果与初始化后上下文恢复；本版本保持未通过，不自动授予研究准入。G8_original=false，训练、V3、8C-5与认证开发访问关闭。','']
    with (OLD/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    bound=dict(entry,bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in own_files()}})
    seal(OLD,bound)

def main():
    begin=monotonic();end=begin+read(PLAN)['preflight_seconds']
    if PREP.exists() or RUN.exists():raise FileExistsError('one independent registration; no retry')
    close_failed();parent=OLD/'delivery_manifest.json';m=read(parent);verify(m['bindings'],m['external']);deadline(end)
    entry=dict(bindings={**m['bindings'],parent.relative_to(ROOT).as_posix():sha(parent)},external=m['external'],
        stage='SYNTHETIC_PREFLIGHT_ONLY',scientific_settings=settings())
    write_at(PREP,'entry.json',entry);copied=[]
    for name in ('implementation_checks.json','binding_controls.json','native_supervision.json'):
        src=OLD/name;dst=PREP/name;shutil.copyfile(src,dst);assert sha(src)==sha(dst);copied.append(name)
    for tree in ('synthetic_context','native_context'):
        for src in sorted((OLD/tree).rglob('*')):
            if src.is_file():
                rel=src.relative_to(OLD);dst=PREP/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
                assert sha(src)==sha(dst);copied.append(rel.as_posix())
    write_at(PREP,'inherited_evidence.json',dict(source=OLD.relative_to(ROOT).as_posix(),source_manifest_sha256=sha(parent),
        exact_copies=copied,original_native_process_exit_code=1,new_compiled_solver_calls=0,all_copies_byte_equal=True))
    controls(entry,end);verify(entry['bindings'],entry['external']);deadline(end)
    manifest(PREP,entry,'repair_primary_manifest.json')
    print(dict(initialized_controls_passed=True,new_compiled_solver_calls=0,seconds=monotonic()-begin),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as e:
        if (PREP/'entry.json').exists():write_at(PREP,'failure.json',dict(type=type(e).__name__,error=str(e)))
        raise
