import sys,traceback
from time import monotonic
from unittest.mock import patch
from .common import *
from ..mainline_full_coverage_trial_v1 import supervision
MODULE='r20_6g_tsn.research.mainline_batch_window_v1_3'

def bounded(argv,name,seconds,cell=None):
    with patch.object(supervision,'settings',settings):return supervision.bounded(argv,OUT,name,seconds,cell)

def main():
    begin=monotonic();e=None;stage='register'
    try:
        if OUT.exists():raise FileExistsError('one historical batch-window diagnostic')
        m=read(PREP/'delivery_manifest.json');verify(m['bindings'],m['external']);assert read(PREP/'decision.json')['passed']
        e=dict(bindings={**m['bindings'],(PREP/'delivery_manifest.json').relative_to(ROOT).as_posix():sha(PREP/'delivery_manifest.json')},
               external=m['external'],cells=CELLS,shared_iterations_per_window=200,preflight_hash=sha(PREP/'delivery_manifest.json'),
               historical_replay_only=True,training_permission=False,automatic_retries=0)
        write_at(OUT,'entry.json',e);attempted=[];completed=[];stopped=[];stage='execute'
        for cell in CELLS:
            verify(e['bindings'],e['external']);attempted.append(cell)
            result=bounded([sys.executable,'-u','-m',MODULE+'.runtime',cell],cell,settings()['cell_seconds'],cell)
            write_at(OUT,f'supervision/{cell}.json',result)
            if result['exit_code'] or result['stop_reason']:
                if result['stop_reason'] in {'HARD_SOLVER_TIME_LIMIT','HARD_PHASE_TIME_LIMIT','WORKING_SET_LIMIT','OUTPUT_LIMIT','PARAMETER_EVALUATION_CAP','JACOBIAN_EVALUATION_CAP'}:stopped.append(cell);continue
                raise RuntimeError('BATCH_WINDOW_WORKER_EXECUTION_FAILURE')
            completed.append(cell);print(dict(cell=cell,completed=len(completed)),flush=True)
        write_at(OUT,'execution.json',dict(attempted=attempted,completed=completed,resource_stopped=stopped,retries=0))
        stage='review';r=bounded([sys.executable,'-u','-m',MODULE+'.review'],'review',settings()['review_seconds'])
        write_at(OUT,'review_supervision.json',r)
        if r['exit_code'] or r['stop_reason']:raise RuntimeError('BATCH_WINDOW_INDEPENDENT_REVIEW_FAILURE')
        rows=[read(OUT/f'cells/{c}.json') for c in completed];review=read(OUT/'review.json')
        d=dict(status='HISTORICAL_BATCH_WINDOW_DIAGNOSTIC_CLOSED',coverage=len(rows),two_batch_successes=sum(r['two_batch_success'] for r in rows),
               completed_batches=sum(r['completed_batches'] for r in rows),registered_windows=3,registered_batches=6,resource_stopped=stopped,
               independent_review_passed=review['passed'],historical_replay_only=True,online_window_reliability_proven=False,
               original_acceptance_changed=False,training_permission=False,seconds=monotonic()-begin)
        write_at(OUT,'decision.json',d)
        lines=['# 历史样本双批次影子窗口诊断','',f"完成{d['coverage']}/3个窗口、{d['completed_batches']}/6个批次；两个批次依次成功的窗口{d['two_batch_successes']}/3。独立复核：{review['passed']}。",'',
               '批次代次与参数代次分离；关闭批次后，参数即使不变，旧基准仍被拒绝。无原错误时只保持参数与Adam状态，不伪造纠错或零位移范数认证。该分支合成预检通过，真实覆盖如实单列。','',
               '|窗口|批次|获准步数|成功|累计共享迭代|参数/完整J|停止原因|','|---|---:|---:|---|---:|---|---|']
        for row in rows:
            for b in row['batches']:
                c=b['counts_after'];lines.append(f"|{row['cell']}|{b['epoch']}|{len(b['path_adopted'])}|{b['success']}|{c['continuous_iterations']}|{c['parameter_evaluations']}/{c['jacobian_evaluations']}|{b.get('stop') or b['status']}|")
        lines+=['',f"独立状态比较{review['independent_state_comparisons']}条，初始目标动作导数{review['selection_action_rows']}行。主实验与复核前向、梯度、原生求解及完整基准验证分别记录。每窗口共享200/1000/1000及1000标量调用、最多16次采用，没有每批次重开预算。",'',
                '**意义与限制：** 这是历史样本与固定7680教师状态下的批次切换诊断。B4第二批次的oldlogp重新锚定当前参数，优势与价值目标仍来自历史数据；不代表新在线轨迹或实际训练窗口可靠性。每批次损失分别保护，不宣称不同目标函数跨窗口单调下降。未执行后缀不计通过，安全拒绝不解释为全局无解。原单步标准、原六点3/6及G8保持，无实际训练、发布、模型保存、新教师查询或环境推进。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');verify(e['bindings'],e['external']);seal(OUT,e)
        write_at(CONTROL,'pipeline_complete.json',d);print(d,flush=True)
    except BaseException as exc:
        write_at(CONTROL,'pipeline_failure.json',dict(stage=stage,error=repr(exc),traceback=traceback.format_exc(),retries=0))
        if e is not None and not (OUT/'delivery_manifest.json').exists():write_at(OUT,'failure.json',dict(stage=stage,error=repr(exc)));seal(OUT,e)
        raise

if __name__=='__main__':main()
