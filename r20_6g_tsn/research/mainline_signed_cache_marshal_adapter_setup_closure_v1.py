"""Close failed synthetic integration without modifying any old bytes."""
from pathlib import Path
from .mainline_zero_guard_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,seal

def main():
    old=BASE/'artifacts/mainline_signed_cache_marshal_adapter_v1'
    out=BASE/'artifacts/mainline_signed_cache_marshal_adapter_setup_closure_v1'
    if out.exists():raise FileExistsError('one closure, no overwrite')
    e=read(old/'entry.json');verify(e['bindings'],e['external'])
    failure=read(old/'implementation_failure.json')
    assert failure['error']=='''TypeError("'list' object is not callable")''' and failure['no_retry']
    assert not (old/'implementation_checks.json').exists()
    files=[Path(__file__),*sorted(p for p in old.rglob('*') if p.is_file())]
    e=dict(e,bindings={**e['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}})
    write_at(out,'entry.json',e)
    write_at(out,'decision.json',dict(status='SYNTHETIC_ADAPTER_SETUP_FAILURE_CLOSED',
        reason='imported controls callable shadowed by existing local controls list',
        next_source_change='rename imported controls callable only',numeric_candidate_changed=False,
        cost_remeasurement_allowed=False,research_reads=0,research_solves=0,training_permission=False,
        old_output_unchanged=True,old_retry_allowed=False))
    with (out/'RESULTS.md').open('x',encoding='utf-8') as f:f.write(
        '# 完整缓存适配器首版设置失败封存\n\n'
        '主预检在额外控制入口因同名controls列表覆盖导入函数而失败。无完整通过决定，无真实研究登记。原源码、数组、失败凭证保持。\n\n'
        '只允许新版本将导入函数改为明确别名；数值与继承路由不改，成本不重测。旧版本不续跑、不覆写。\n')
    seal(out,e);m=read(out/'delivery_manifest.json');verify(m['bindings'],m['external'])

if __name__=='__main__':main()
