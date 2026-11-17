"""Preserve the failed read-only parser; create a new read-only closure."""
from pathlib import Path
from .mainline_budget_sensitivity_trial_v1_1.common import ROOT,BASE,read,sha,verify,write_at,seal

def main():
    old=BASE/'artifacts/mainline_budget_boundary_audit_v1';entry=read(old/'entry.json')
    assert not (old/'delivery_manifest.json').exists() and not (old/'decision.json').exists()
    verify(entry['bindings'],entry['external'])
    write_at(old,'failure.json',dict(status='READ_ONLY_PARSER_FAILED_CLOSED',exception="KeyError: 'stage'",
        source='independent streaming filter checked stage on phase record',
        primary_available=True,independent_review_passed=False,new_solver_calls=0,new_parameter_points=0))
    seal(old,entry)
    source=BASE/'research/mainline_budget_boundary_audit_v1.py';target=BASE/'research/mainline_budget_boundary_audit_v1_1.py'
    assert not target.exists()
    s=source.read_text(encoding='utf-8').replace("artifacts/mainline_budget_boundary_audit_v1'","artifacts/mainline_budget_boundary_audit_v1_1'")
    s=s.replace("if v['stage']=='slsqp_backend' and v['kind']=='exit':","if v['kind']=='exit' and v.get('stage')=='slsqp_backend':")
    s=s.replace("if v['stage']=='solver':","if v['kind'] in ('enter','exit') and v.get('stage')=='solver':")
    s=s.replace("    e=dict(bindings=", "    failed=BASE/'artifacts/mainline_budget_boundary_audit_v1/delivery_manifest.json'\n    fm=read(failed);verify(fm['bindings'],fm['external']);m['bindings'].update(fm['bindings'])\n    m['bindings'][failed.relative_to(ROOT).as_posix()]=sha(failed)\n    bootstrap=BASE/'research/mainline_budget_boundary_audit_bootstrap_v1_1.py'\n    m['bindings'][bootstrap.relative_to(ROOT).as_posix()]=sha(bootstrap)\n    e=dict(bindings=")
    s=s.replace("    for terminal,n,cap,status,stop,want in tests:","    assert any(v['kind'] not in ('enter','exit') and 'stage' not in v for v in events)\n    for terminal,n,cap,status,stop,want in tests:")
    s=s.replace("'本审查只读封存日志、配置与源码", "'首版独立解析因阶段记录没有stage字段而停止，失败和源码已封存；本版只修正记录类型识别，不重跑真实求解。', '',\n        '本审查只读封存日志、配置与源码")
    target.write_text(s,encoding='utf-8')
    print(dict(old_parser_failure_preserved=True,new_read_only_version_created=True,new_solver_calls=0))

if __name__=='__main__':main()
