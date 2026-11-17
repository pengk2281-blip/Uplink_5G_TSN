"""Persistent owned-PID representative experiment; no automatic research retry."""
import sys,traceback
from time import monotonic
from .common import *
from .supervision import bounded

CONTROL=BASE/'artifacts/mainline_feasibility_restoration_control_v1_1'
MODULE='r20_6g_tsn.research.mainline_feasibility_restoration_trial_v1_1.runtime'


def main():
    stage='freeze';e=None;begin=monotonic()
    try:
        e=freeze();cfg=settings();attempted=[];completed=[];limits=[];stop=None
        stage='execute'
        for cell in REPRESENTATIVES:
            verify(e['bindings'],e['external']);attempted.append(cell)
            result=bounded([sys.executable,'-m',MODULE,cell],RUN,cell,cfg['cell_seconds'],cell)
            write_at(RUN,'supervision/'+cell+'.json',result);verify(e['bindings'],e['external'])
            if result['exit_code'] or result['stop_reason']:
                limits.append(cell);stop=result['stop_reason'] or 'WORKER_ERROR'
                if stop not in ('PARAMETER_EVALUATION_CAP','JACOBIAN_EVALUATION_CAP','COMPOSITE_OBJECTIVE_EVALUATION_CAP','HARD_SOLVER_TIME_LIMIT','HARD_PHASE_TIME_LIMIT'):break
                if not result['owned_process_exited'] or result['journal'] is None:break
                stop=None
            else:completed.append(cell)
            print(dict(cell=cell,completed=len(completed),attempted=len(attempted),stop=result['stop_reason']),flush=True)
            if monotonic()-begin>=21600:stop='TOTAL_EXECUTION_TIME_LIMIT';break
        write_at(RUN,'execution.json',dict(attempted=attempted,completed=completed,limit_exhausted=limits,timed_out=[],
            expected_cells=REPRESENTATIVES,representatives_complete=len(completed)==2,complete=False,all_cells_attempted=False,
            stop_reason=stop,seconds=monotonic()-begin,attempts=1,retries=0,training_permission=False,
            original18_coverage_not_claimed=True))
        if stop:raise RuntimeError(stop)
        stage='review';r=bounded([sys.executable,'-m',MODULE,'review'],RUN,'review',cfg['review_seconds'])
        write_at(RUN,'review_supervision.json',r)
        if r['exit_code'] or r['stop_reason']:raise RuntimeError('INDEPENDENT_REVIEW_FAILURE')
        stage='finalize';rows=[read(RUN/'cells'/f'{c}.json') for c in completed]
        passed=[r['cell'] for r in rows if r['status']=='SAFE_CORRECTION']
        decision=dict(status='FEASIBILITY_RESTORATION_REPRESENTATIVE_TRIAL_CLOSED',attempted=len(attempted),normal_returns=len(completed),
            correction=len(passed),representatives=REPRESENTATIVES,passed=passed,
            ready_for_remaining_and_full_validation=len(passed)==2,overall18_verified=False,automatic_retries=0,training_permission=False)
        write_at(RUN,'decision.json',decision)
        lines=['# 可行性恢复代表边界试验','',f"**预定代表点已尝试{len(attempted)}/2，正常返回{len(completed)}/2，安全纠错通过{len(passed)}/2。** 整体18边界未重新验证，原12/18结论不合并。",'',
            '|边界|原安全证书|阶段|总迭代|参数/J|','|---|---|---|---:|---:|']
        for r in rows:
            recovery=read(RUN/'restoration'/f"{r['cell']}.json")
            lines.append(f"|{r['cell']}|{r['status']}|{recovery['chosen_stage'] or '无原安全候选'}|{recovery['total_iterations']}|{r['counts']['parameter_evaluations']}/{r['counts']['jacobian_evaluations']}|")
        lines+=['','全部原完整代理、signed风险、stored证书、固定纠错目标、实际精确范数、缓存和记录来源独立核对完成。共享200/1000/1000，辅助目标调用另计并共同限1000，原安全门槛和半径保持。','',
            '仅两个代表点均通过原安全纠错后才继续其余困难点及全量验证；未通过时不原样扩预算，不证明原半径无解。阶段一正辅助变量或局部最优不等于安全证书。','',
            '轨迹接受位置仅定义为绑定的native源码在线搜索结束后的mode=-1导数请求与mode=0收敛返回；独立事件关联通过。普通major callback与终止mode=9不冒充新的接受步。','',
            '无训练、live提交、checkpoint保存、环境重放、新O或heldout开发；原G8、四项收益、8C-5/V3仍关闭。','']
        (RUN/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
        verify(e['bindings'],e['external']);seal(RUN,e);m=read(RUN/'delivery_manifest.json');verify(m['bindings'],m['external'])
        write_at(CONTROL,'pipeline_complete.json',dict(completed=True,stage='closed',decision=decision))
        print(decision,flush=True)
    except BaseException as exc:
        write_at(CONTROL,'pipeline_failure.json',dict(stage=stage,error=repr(exc),traceback=traceback.format_exc(),automatic_retries=0))
        if e is not None and not (RUN/'delivery_manifest.json').exists():
            write_at(RUN,'failure.json',dict(stage=stage,error=repr(exc),scientific_records_preserved=True));seal(RUN,e)
        raise


if __name__=='__main__':main()
