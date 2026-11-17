import sys,traceback
from time import monotonic
from unittest.mock import patch
from .common import *
from ..mainline_full_coverage_trial_v1 import supervision

MODULE='r20_6g_tsn.research.mainline_radius_compatibility_trial_v1_1'

def bounded(argv,name,seconds,cell=None):
    # Retain the inherited owned-PID time, memory, output and journal watchdog.
    with patch.object(supervision,'settings',settings):return supervision.bounded(argv,OUT,name,seconds,cell)

def main():
    begin=monotonic();e=None;stage='registration'
    try:
        if OUT.exists():raise FileExistsError('one new diagnostic registration, no resume')
        m=read(PREP/'delivery_manifest.json');verify(m['bindings'],m['external']);assert read(PREP/'decision.json')['passed']
        e=dict(bindings={**m['bindings'],(PREP/'delivery_manifest.json').relative_to(ROOT).as_posix():sha(PREP/'delivery_manifest.json')},
            external=m['external'],cells=CELLS,scientific_settings=settings(),training_permission=False,original_acceptance_changed=False,
            direct_user_authorization='用户：继续（在收到2/4/8倍三点诊断设计之后）',preflight_hash=sha(PREP/'delivery_manifest.json'),automatic_retries=0)
        write_at(OUT,'entry.json',e);attempted=[];completed=[];stops=[];stop=None;stage='execute'
        for cell in CELLS:
            verify(e['bindings'],e['external']);attempted.append(cell)
            r=bounded([sys.executable,'-u','-m',MODULE+'.runtime',cell],cell,settings()['cell_seconds'],cell)
            write_at(OUT,f'supervision/{cell}.json',r)
            if r['exit_code'] or r['stop_reason']:
                stops.append(cell)
                failure=read(OUT/'cell_failures'/f'{cell}.json') if (OUT/'cell_failures'/f'{cell}.json').exists() else {}
                text=failure.get('error','')
                allowed=bool(r['stop_reason'] in ['HARD_SOLVER_TIME_LIMIT','HARD_PHASE_TIME_LIMIT','WORKING_SET_LIMIT','OUTPUT_LIMIT'] or
                    any(x in text for x in ['parameter evaluation cap','Jacobian evaluation cap','composite objective evaluation cap','registered phase deadline']))
                if not allowed or not r['owned_process_exited']:stop='INTEGRITY_OR_UNCLASSIFIED_WORKER_FAILURE';break
            else:completed.append(cell)
            print(dict(cell=cell,completed=len(completed),attempted=len(attempted),stop=r['stop_reason']),flush=True)
        write_at(OUT,'execution.json',dict(attempted=attempted,completed=completed,stopped=stops,expected=CELLS,
            stop_reason=stop,all_cells_attempted=len(attempted)==3,retries=0,seconds=monotonic()-begin))
        if stop:raise RuntimeError(stop)
        stage='review';r=bounded([sys.executable,'-u','-m',MODULE+'.review'],'review',settings()['review_seconds'])
        write_at(OUT,'review_supervision.json',r)
        if r['exit_code'] or r['stop_reason']:raise RuntimeError('INDEPENDENT_REVIEW_FAILURE')
        rows=[read(OUT/'cells'/f'{c}.json') for c in completed]
        d=dict(status='RADIUS_COMPATIBILITY_DIAGNOSTIC_CLOSED',attempted=len(attempted),normal_returns=len(completed),
            expanded_other_safe_witnesses=sum(r['expanded_safe_witness'] for r in rows),
            original_safe_corrections=sum(r['status']=='SAFE_CORRECTION' and r['original_target_pass'] for r in rows),
            original_acceptance_changed=False,overall18_verified=False,training_permission=False,seconds=monotonic()-begin)
        write_at(OUT,'decision.json',d)
        lines=['# 三个困难点：扩大诊断位移范围结果','',
            '**仅诊断允许域扩大；原实际范数证书及安全纠错标准不变。**','',
            '|边界|因子|迭代|参数/J|实际目标|其他保护全部通过|位移/原半径|原证书|',
            '|---|---:|---:|---:|---|---|---:|---|']
        for r in rows:lines.append(f"|{r['cell']}|{r['factor']}|{r['solver']['iterations']}|{r['counts']['parameter_evaluations']}/{r['counts']['jacobian_evaluations']}|{r['original_target_pass']}|{r['all_other_original_protections_pass']}|{r['exact_norm']['norm_ratio']:.9g}|{r['status']}|")
        lines+=['','完整原证书与独立实现核对全部7680状态、二进制和理想风险、贪心动作、政策目标及B4价值目标。原完整代理和signed行独立逐位复核；未重跑求解。扩大域中未找到合格点只说明本轮局部诊断失败，不能推出扩大域全局无解；即使其他保护全部通过，超原上半径也不得计为原安全纠错。','',
            '每点一次两阶段，共享200/1000/1000；不多起点、不裁剪、不训练、不保存模型。原18尚未重新验证，原六困难点的3/6认证不与旧12点拼接。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');verify(e['bindings'],e['external']);seal(OUT,e)
        write_at(CONTROL,'pipeline_complete.json',d);print(d,flush=True)
    except BaseException as exc:
        write_at(CONTROL,'pipeline_failure.json',dict(stage=stage,error=repr(exc),traceback=traceback.format_exc(),automatic_retries=0))
        if e is not None and not (OUT/'delivery_manifest.json').exists():
            write_at(OUT,'failure.json',dict(stage=stage,error=repr(exc),old_records_preserved=True));seal(OUT,e)
        raise

if __name__=='__main__':main()
