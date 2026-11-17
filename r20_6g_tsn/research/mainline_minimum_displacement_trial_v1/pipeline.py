import sys,traceback
from time import monotonic
from unittest.mock import patch
from .common import *
from ..mainline_full_coverage_trial_v1 import supervision

MODULE='r20_6g_tsn.research.mainline_minimum_displacement_trial_v1'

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
            direct_user_authorization='用户：继续（在收到三点安全见证及优先研究最小安全位移建议之后）',preflight_hash=sha(PREP/'delivery_manifest.json'),automatic_retries=0)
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
                    any(x in text for x in ['parameter evaluation cap','Jacobian evaluation cap','minimum norm objective evaluation cap','registered phase deadline']))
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
        d=dict(status='LOCAL_MINIMUM_DISPLACEMENT_DIAGNOSTIC_CLOSED',attempted=len(attempted),normal_returns=len(completed),
            expanded_other_safe_witnesses=sum(r['expanded_safe_witness'] for r in rows),
            new_lower_displacement_witnesses=sum(r['new_lower_displacement_witness'] for r in rows),
            original_safe_corrections=sum(r['status']=='SAFE_CORRECTION' and r['original_target_pass'] and r['solver']['raw_success'] for r in rows),
            global_minimum_certified=False,
            original_acceptance_changed=False,overall18_verified=False,training_permission=False,seconds=monotonic()-begin)
        write_at(OUT,'decision.json',d)
        lines=['# 三个困难点：局部最小安全位移诊断','',
            '**单次局部范数最小化，不证明全局最小；原实际上范数证书保持。**','',
            '|边界|原见证倍率|新末点倍率|新增较小安全见证|迭代|参数/J|raw状态|原证书|',
            '|---|---:|---:|---|---:|---:|---:|---|']
        for r in rows:lines.append(f"|{r['cell']}|{r['parent_norm_ratio']:.9g}|{r['exact_norm']['norm_ratio']:.9g}|{r['new_lower_displacement_witness']}|{r['solver']['iterations']}|{r['counts']['parameter_evaluations']}/{r['counts']['jacobian_evaluations']}|{r['solver']['raw_status']}|{r['status']}|")
        lines+=['','每点从上一轮已独立认证的唯一末点开始，只运行一次||v||²/2最小化；不重复恢复阶段，不恢复旧求解器状态、不多起点、不重试、不最终裁剪。全部原非范数条件与原实际证书保持。','',
            '独立完整复核全部7680状态的风险、动作、损失、固定目标与精确存储范数，并精确核对相对原见证的改善。raw返回、实际安全和范数下降分别报告；不改善或不安全时原认证见证保留，不将失败新末点冒充新通过。','',
            '200/1000/1000是单次诊断上限；局部未改善或达到上限不证明全局最小。超原半径仍不计原SAFE_CORRECTION，原六点3/6、全18尚未重验、训练/G8关闭状态保持。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');verify(e['bindings'],e['external']);seal(OUT,e)
        write_at(CONTROL,'pipeline_complete.json',d);print(d,flush=True)
    except BaseException as exc:
        write_at(CONTROL,'pipeline_failure.json',dict(stage=stage,error=repr(exc),traceback=traceback.format_exc(),automatic_retries=0))
        if e is not None and not (OUT/'delivery_manifest.json').exists():
            write_at(OUT,'failure.json',dict(stage=stage,error=repr(exc),old_records_preserved=True));seal(OUT,e)
        raise

if __name__=='__main__':main()
