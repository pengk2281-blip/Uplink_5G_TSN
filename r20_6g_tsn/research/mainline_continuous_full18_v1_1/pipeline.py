import sys,traceback
from time import monotonic
from unittest.mock import patch
from .common import *
from ..mainline_full_coverage_trial_v1 import supervision

MODULE='r20_6g_tsn.research.mainline_continuous_full18_v1_1'
RESOURCES={'HARD_SOLVER_TIME_LIMIT','HARD_PHASE_TIME_LIMIT','WORKING_SET_LIMIT','OUTPUT_LIMIT','PARAMETER_EVALUATION_CAP','JACOBIAN_EVALUATION_CAP'}

def bounded(argv,name,seconds,cell=None):
    with patch.object(supervision,'settings',settings):return supervision.bounded(argv,OUT,name,seconds,cell)

def main():
    begin=monotonic();e=None;stage='register'
    try:
        if OUT.exists():raise FileExistsError('one prospective continuous correction trial')
        m=read(PREP/'delivery_manifest.json');verify(m['bindings'],m['external']);assert read(PREP/'decision.json')['passed']
        e=dict(bindings={**m['bindings'],(PREP/'delivery_manifest.json').relative_to(ROOT).as_posix():sha(PREP/'delivery_manifest.json')},external=m['external'],
            cells=CELLS,recovered=RECOVERED,max_steps=MAX_STEPS,scientific_settings=settings(),preflight_hash=sha(PREP/'delivery_manifest.json'),
            shared_iterations_per_chain=200,automatic_retries=0,original_acceptance_changed=False,training_permission=False)
        write_at(OUT,'entry.json',e);attempted=[];completed=[];stopped=[];stage='execute'
        for cell in CELLS:
            verify(e['bindings'],e['external']);attempted.append(cell)
            result=bounded([sys.executable,'-u','-m',MODULE+'.runtime',cell],cell,settings()['cell_seconds'],cell)
            write_at(OUT,f'supervision/{cell}.json',result)
            if result['exit_code'] or result['stop_reason']:
                if result['stop_reason'] in RESOURCES:stopped.append(cell);continue
                raise RuntimeError('CONTINUOUS_CORRECTION_WORKER_INTEGRITY_OR_EXECUTION_FAILURE')
            completed.append(cell);print(dict(cell=cell,completed=len(completed)),flush=True)
        write_at(OUT,'execution.json',dict(attempted=attempted,completed=completed,resource_stopped=stopped,all_cells_attempted=len(attempted)==18,retries=0))
        stage='review';r=bounded([sys.executable,'-u','-m',MODULE+'.review'],'review',settings()['review_seconds'])
        write_at(OUT,'review_supervision.json',r)
        if r['exit_code'] or r['stop_reason']:raise RuntimeError('CONTINUOUS_CORRECTION_INDEPENDENT_REVIEW_FAILURE')
        rows=[read(OUT/'cells'/f'{c}.json') for c in completed]
        d=dict(status='FULL18_EARLY_TERMINAL_REPAIR_DIAGNOSIS_CLOSED',coverage=len(rows),all_cells_attempted=len(attempted)==18,
            resource_stopped=stopped,finite_step_shadow_corrections=sum(r['finite_step_shadow_correction_verified'] for r in rows),
            recovered_common_prefixes=RECOVERED,remaining15_first_execution=True,adapted_diagnostic=True,
            adopted_steps=sum(len(r['path_adopted']) for r in rows),original_acceptance_changed=False,
            original18_revalidated=False,full18_finite_step_validation_passed=len(rows)==18 and not stopped and all(r['finite_step_shadow_correction_verified'] for r in rows),training_permission=False,seconds=monotonic()-begin)
        write_at(OUT,'decision.json',d)
        lines=['# 全18边界当前联合安全域连续纠错验证','',
            '**已达终点后停止判断已修复；前三点恢复共同前缀复核及其余15点首次执行，属于修复覆盖诊断，不冒充未适配全18确认或改写原单步标准。**','',
            '|边界|获准步数|累计固定目标纠错|共享迭代|参数/完整J|停止原因|','|---|---:|---|---:|---|---|']
        for row in rows:
            c=row['counts'];lines.append(f"|{row['cell']}|{len(row['path_adopted'])}|{row['finite_step_shadow_correction_verified']}|{c['continuous_iterations']}|{c['parameter_evaluations']}/{c['jacobian_evaluations']}|{row['path_stop'] or '达到固定目标'}|")
        lines+=['',f"本轮尝试{len(attempted)}/18，完成{len(rows)}/18，有限步累计纠错{d['finite_step_shadow_corrections']}/18。全18有限步判定：{d['full18_finite_step_validation_passed']}。",'','原位置一次确定性导数扫描选择固定目标，原终点正余量保持。选择表所有动作独立自动微分核对。中间阈值为当前最小得分差，求解先恢复全部安全约束，再最大化目标共同间隔；每步完整实际证书、当前Adam、精确范数及矩状态连接独立复核。累计证书另外相对原检查点认证，超原单步总范数的拒绝仍如实保留。','',
            '18条链各一次，各自所有阶段共享200/1000/1000与1000标量调用，最多16步。首次失败/无进展/预算停止后不采用失败点，其余边界继续；无外部缩段、改目标、回溯、多起点或重试。正常数值返回和安全认证分别记录。','',
            '冻结原批次、oldlogp与教师重复使用；不推进实际训练窗口、环境或业务训练计数，不执行实际Learner.update/Adam.step/发布/模型保存。原六点单步正式3/6、原单步全18/G8状态保持；本轮有限步全18结果单独报告。结果不证明全部错误消除、全局无解、最短步数或部署可靠性。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');verify(e['bindings'],e['external']);seal(OUT,e)
        write_at(CONTROL,'pipeline_complete.json',d);print(d,flush=True)
    except BaseException as exc:
        write_at(CONTROL,'pipeline_failure.json',dict(stage=stage,error=repr(exc),traceback=traceback.format_exc(),automatic_retries=0))
        if e is not None and not (OUT/'delivery_manifest.json').exists():
            write_at(OUT,'failure.json',dict(stage=stage,error=repr(exc),old_records_preserved=True));seal(OUT,e)
        raise

if __name__=='__main__':main()
