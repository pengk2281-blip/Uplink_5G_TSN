import sys,traceback
from time import monotonic
from unittest.mock import patch
from .common import *
from ..mainline_full_coverage_trial_v1 import supervision

MODULE='r20_6g_tsn.research.mainline_current_origin_chain_v1_2'

def bounded(argv,name,seconds,cell=None):
    with patch.object(supervision,'settings',settings):return supervision.bounded(argv,OUT,name,seconds,cell)

def main():
    begin=monotonic();e=None;stage='register'
    try:
        if OUT.exists():raise FileExistsError('one independent origin-bound diagnosis')
        m=read(PREP/'delivery_manifest.json');verify(m['bindings'],m['external']);assert read(PREP/'decision.json')['passed']
        e=dict(bindings={**m['bindings'],(PREP/'delivery_manifest.json').relative_to(ROOT).as_posix():sha(PREP/'delivery_manifest.json')},external=m['external'],
            cells=CELLS,segments=16,scientific_settings=settings(),preflight_hash=sha(PREP/'delivery_manifest.json'),automatic_retries=0,
            training_permission=False,original_acceptance_changed=False,direct_user_authorization='用户：继续排查修复')
        write_at(OUT,'entry.json',e);completed=[];attempted=[];stage='execute'
        for cell in CELLS:
            verify(e['bindings'],e['external']);attempted.append(cell)
            worker_module=MODULE+('.recover' if cell==CELLS[0] else '.runtime')
            result=bounded([sys.executable,'-u','-m',worker_module,cell],cell,settings()['cell_seconds'],cell)
            write_at(OUT,f'supervision/{cell}.json',result)
            if result['exit_code'] or result['stop_reason']:raise RuntimeError('ORIGIN_DIAGNOSTIC_WORKER_FAILURE')
            completed.append(cell);print(dict(cell=cell,completed=len(completed)),flush=True)
        write_at(OUT,'execution.json',dict(attempted=attempted,completed=completed,all_cells_attempted=len(attempted)==3,retries=0))
        stage='review';r=bounded([sys.executable,'-u','-m',MODULE+'.review'],'review',settings()['review_seconds'])
        write_at(OUT,'review_supervision.json',r)
        if r['exit_code'] or r['stop_reason']:raise RuntimeError('CURRENT_ORIGIN_INDEPENDENT_REVIEW_FAILURE')
        rows=[read(OUT/'cells'/f'{c}.json') for c in completed]
        d=dict(status='CURRENT_ORIGIN_BINDING_AND_PATH_DIAGNOSIS_CLOSED',coverage=len(rows),
            stale_origins_rejected=sum(r['stale_origin_rejected'] for r in rows),completed_paths=sum(r['path_complete'] for r in rows),
            final_targets_reached=sum(r['path_complete'] and r['final_fixed_target_pass'] for r in rows),
            original_acceptance_changed=False,original18_revalidated=False,training_permission=False,seconds=monotonic()-begin)
        write_at(OUT,'decision.json',d)
        lines=['# 当前比较基准传递修复与有限步路径诊断','',
            '**新增绑定层从当前快照生成概率、损失、梯度与Adam提议；旧代次及假设性未认证父状态不能用于推进连续认证。**','',
            '|边界|旧基准拒绝|已认证采用步数/16|首停止原因|最终固定目标|',
            '|---|---|---:|---|---|']
        for r in rows:lines.append(f"|{r['cell']}|{r['stale_origin_rejected']}|{len(r['path_adopted'])}/16|{r['path_stop'] or '无'}|{r['final_fixed_target_pass']}|")
        lines+=['','首版B4因重复新增记录而在安全拒绝后归档失败；本版只读恢复该点已完成的两份证书，未重跑其网络/梯度/路径。v1.1恢复进程因缺失结束状态被监督器拒绝，无新增研究计算。v1.2补齐只读恢复的开始/结束状态，保留全部失败记录；其余两点首次执行。证书与采用决定各写一次，旧失败原地封存。B4最终未变状态由已执行验证、异常栈及拒绝前无写入分支证明，区别于正常退出后的直接观测。','','完整当前基准重判和每个已执行路径步均独立复核7680状态、policy/B4 value损失与精确当前Adam范数。当前梯度全部列及Adam方程另独立核对；父步参数、矩状态、快照与证明摘要按链关联，未重跑路径或求解。','',
            '每条路径预定16等分，只执行至首个不安全或无进展步，失败参数和Adam状态不采用；其余边界继续。未执行后缀不冒充已测试。直线路径失败不证明所有有限步纠错无解；需要逐步求解当前安全域中的方向。','',
            '中间SAFE_PROGRESS只允许本影子诊断采用，不修改原单步必须纠错规则。原六点3/6、原18/G8未通过状态保持；无真实学习器提交、训练、模型保存、新教师查询或环境更新。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');verify(e['bindings'],e['external']);seal(OUT,e)
        write_at(CONTROL,'pipeline_complete.json',d);print(d,flush=True)
    except BaseException as exc:
        write_at(CONTROL,'pipeline_failure.json',dict(stage=stage,error=repr(exc),traceback=traceback.format_exc(),automatic_retries=0))
        if e is not None and not (OUT/'delivery_manifest.json').exists():
            write_at(OUT,'failure.json',dict(stage=stage,error=repr(exc),old_records_preserved=True));seal(OUT,e)
        raise

if __name__=='__main__':main()
