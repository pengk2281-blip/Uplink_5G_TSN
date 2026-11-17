"""Seal a pre-solver transport failure, without reopening its experiment."""
import json
from pathlib import Path
from .mainline_joint_correction_trial_v1.common import ROOT,RUN,read,sha,verify,write_at,seal
from .mainline_behavior_repair_append_log_v1.transport import StatusReader


def main():
    e=read(RUN/'entry.json');verify(e['bindings'],e['external'])
    ex=read(RUN/'execution.json');assert ex['stop_reason']=='STATUS_INTEGRITY_ERROR' and ex['completed']==[]
    cell=ex['attempted'][0];s=read(RUN/'supervision'/f'{cell}.json');assert s['owned_process_exited']
    path=RUN/'phases'/f'{cell}.jsonl';raw=path.read_bytes();states=[json.loads(line) for line in raw.split(b'\n')[:-1]]
    events=[json.loads(line) for line in (RUN/'telemetry'/f'{cell}.jsonl').read_bytes().split(b'\n')[:-1]]
    assert len(states)>=2 and states[0]['state']['solver_since'] is None
    first=states[0]['state']['counts'];last=states[1]['state']['counts']
    added=set(last)-set(first);assert added=={'target_selection_derivative_passes','target_selection_analytic_actions'}
    reader=StatusReader(path);reader.accept(states[0])
    try:reader.accept(states[1])
    except ValueError as error:assert str(error)=='counter changed illegally'
    else:raise AssertionError('schema change was not rejected')
    assert not any(v.get('stage') in ('solver','slsqp_backend') for v in events)
    assert all(v['counts']['solver_calls']==v['counts']['parameter_evaluations']==v['counts']['jacobian_evaluations']==0 for v in events)
    value=dict(status='JOINT_COUNTER_SCHEMA_SETUP_FAILURE_CLOSED',attempted=1,completed=0,solver_calls=0,
               last_complete_parameter_or_J_evaluations=0,final_candidates=0,added_keys=sorted(added),
               cause='new counters missing from initial preparation schema',reproduced_StatusReader_rejection=True,
               owned_process_exited=True,parent_counts_are_not_a_valid_status_journal=True,
               numerical_feasibility='UNKNOWN',trial_resumed=False,training_permission=False)
    write_at(RUN,'setup_failure_review.json',value);write_at(RUN,'decision.json',value)
    (RUN/'RESULTS.md').write_text('# 联合验证首启动的日志初始化失败\n\n'
        '**首个边界在准备阶段停止，求解调用、参数/J评价及最终候选均0；本登记关闭，不续跑。** '
        '新增目标选择计数在第一份日志中缺失，在后续完整记录中新增，原状态解码器因此正确拒绝计数项目集合变化。\n\n'
        '实际准备阶段已读取原输入并计算目标选择导数；不能称为没有研究数据读取。'
        '失败没有提供联合数值可行性或纠错效果证据。修复应在第一份状态之前将两项新增计数初始化为0，'
        '保持原解码器、完整性检查及全部数值方法，然后另行登记一次完整18边界验证。\n',encoding='utf-8')
    closure=dict(e);closure['bindings']={**e['bindings'],Path(__file__).resolve().relative_to(ROOT).as_posix():sha(Path(__file__).resolve())}
    verify(closure['bindings'],closure['external']);seal(RUN,closure)
    m=read(RUN/'delivery_manifest.json');verify(m['bindings'],m['external']);print(value,flush=True)


if __name__=='__main__':main()
