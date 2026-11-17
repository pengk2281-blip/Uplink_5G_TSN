import ast
from pathlib import Path
from time import monotonic
from .common import *
from ..mainline_zero_guard_cost_audit_v1.run import analyze

def source_findings():
    targets=[('current_risk','mainline_exp_reuse_adapter_v1_1/constructor.py',('signed_values','exp_check')),
        ('same_operand_exp','mainline_exp_reuse_preflight_v1_1/numeric.py',('exp','risks','coefficients')),
        ('full_binding','mainline_marshal_guard_adapter_v1/constructor.py',('basis_hash','marshal_check')),
        ('full_cache_guard','mainline_signed_cache_marshal_adapter_v1_1/constructor.py',('bound','full_cache_hash','cache_check'))]
    rows=[]
    for label,relative,names in targets:
        path=BASE/'research'/relative;code=path.read_text(encoding='utf-8');tree=ast.parse(code)
        locations=[dict(name=v.name,start=v.lineno,end=v.end_lineno) for v in ast.walk(tree) if isinstance(v,ast.FunctionDef) and v.name in names]
        assert set(v['name'] for v in locations)==set(names)
        rows.append(dict(label=label,path=path.relative_to(ROOT).as_posix(),sha256=sha(path),locations=locations))
    return dict(sources=rows,new_optimization_selected=False,
        observations=['exp memo is local to a single state current evaluation; only counters survive',
        'risk stage still combines full forward, interval arithmetic, coefficient computation and cache token hashing',
        'complete basis marshal, full signed/cache/table guards, and protected native backend remain',
        'signed_cache_binding measures complete cache validation separately; exp/marshal internal and residual causes remain unknown'])

def main():
    if OUT.exists():raise FileExistsError('one read-only audit; no retry')
    begin=monotonic();cfg=read(PLAN);end=begin+cfg['primary_seconds'];parent=read(PARENT);verify(parent,end)
    files=[PLAN,PROTO,PARENT,BASE/'research/mainline_signed_cache_marshal_cost_bootstrap_v1.py',*sorted(Path(__file__).parent.glob('*.py'))]
    e=dict(bindings={**parent['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=parent['external'],
        stage='READ_ONLY_SEALED_LOG_AUDIT',authorization='2026-10-11 用户：继续推进打通整体可靠纠错的工作',no_old_trial_resume=True)
    write('entry.json',e)
    try:
        assert read(RUN/'decision.json')['status'] in ('FINITE_TRIAL_INCOMPLETE_STOPPED','FINITE_CERTIFICATE_NOT_PASSED','FINITE_CERTIFICATE_PASSED_TRAINING_CLOSED')
        rows=[analyze(cell,events(cell),read(RUN/'supervision'/(cell+'.json'))) for cell in [p.stem for p in sorted((RUN/'telemetry').glob('*.jsonl'))]]
        source=source_findings();verify(e,end);check(end)
        write('analysis.json',dict(cells=rows,source_review=source,primary_seconds=monotonic()-begin,
            new_forward_calls=0,new_parameter_points=0,new_solver_calls=0,training_updates=0,
            research_checkpoint_semantic_reads=0,held_out_semantic_reads=0))
        files=sorted(p for p in OUT.rglob('*') if p.is_file())
        write('primary_manifest.json',dict(bindings={**e['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=e['external']))
        print(dict(primary_completed=True,cells=len(rows)),flush=True)
    except BaseException as ex:write('failure.json',dict(phase='primary',error=repr(ex),no_retry=True));raise

if __name__=='__main__':main()
