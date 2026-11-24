"""Read-only scientific closeout checks and current navigation update."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
RUN=ROOT/'r20_6g_tsn/artifacts/kj1_scenario_learning_efficiency_run_v2_1_20261103'
PREP=ROOT/'r20_6g_tsn/artifacts/kj1_scenario_learning_efficiency_v2_1_20261103'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    final=read(RUN/'run/FINAL_REVIEW.json');sup=read(RUN/'supervisor_final.json');protocol=read(PREP/'diagnostic_protocol.json')
    assert final['status']=='COMPLETE' and final['complete_collections']==14
    assert sup['return_code']==0 and sup['confirmed_exited'] and sup['forced_stop_reason'] is None
    assert sup['charged_seconds']<=protocol['budget']['total_wall_seconds']
    assert sha(PREP/'diagnostic_protocol.json')==read(RUN/'run/execution_binding.json')['protocol_sha256']
    assert not final['unknown_inflight_update_tail'] and not final['automatic_restart']
    rows=final['results'];assert len(rows)==14
    for i,r in enumerate(rows):
        episode=read(RUN/f'run/episode_{i}.json')
        assert r['timely']==episode['timely'] and r['classes']==episode['summary']['classes']
        assert r['generated']==11500 and sum(c['generated'] for c in r['classes'].values())==11500
        assert all(c['pending']==c['future']==0 and c['generated']==c['timely']+c['late']+c['expired_undelivered'] for c in r['classes'].values())
        assert (RUN/f'run/episode_{i}.pkl').exists()
    evals=[r for r in rows if r['role']=='EVAL'];trains=[r for r in rows if r['role']=='TRAIN']
    assert len(evals)==6 and len(trains)==8
    assert len({r['source_sha256'] for r in evals})==1
    assert {r['source_sha256'] for r in evals}.isdisjoint({r['source_sha256'] for r in trains})
    assert sum(read(RUN/f'run/update_{i}.json')['optimizer_steps'] for i in range(8))==final['committed_update_steps']==14116
    for r in evals:
        assert all(r['classes'][k]['timely']==n for k,n in {'A0':500,'A1':500,'B0':250,'B1':250}.items())
    table={phase:{r['arm']:r['timely'] for r in evals if r['phase']==phase} for phase in (0,1920)}
    for comparison in final['comparisons']:
        t=table[comparison['phase']]
        assert comparison['VQ_minus_DEADLINE']==t['VQ']-t['DEADLINE']
        assert comparison['VQ_minus_noVQ']==t['VQ']-t['noVQ']
    assert final['decision']=='NO_REGISTERED_JOINT_SIGNAL__STOP_THIS_RECIPE'
    launch=read(RUN/'launch_once.json')
    finished=datetime.fromtimestamp(launch['start_epoch']+sup['seconds'],timezone(timedelta(hours=8))).isoformat()
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in RUN.rglob('*') if p.is_file()}
    receipt={'passed':True,'scope':'JSON terminal accounting, source separation, update totals, budget, exit receipt and byte hashes; no replay or new scientific run.','finished_at_china_approx':finished,'status':final['status'],'decision':final['decision'],'full_collections':14,'updates':14116,'complete_timely_table':table,'periodic_all_delivered':1500,'charged_seconds':sup['charged_seconds'],'launched_wall_seconds':sup['seconds'],'hashes':hashes,'original_supervisor_final_write_tail_unmeasured':sup['unmeasured_final_write_tail']}
    (OUT/'run_closeout_check.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    p=ROOT/'ACTIVE_RESEARCH_STATE.md';text=p.read_text(encoding='utf-8')
    text=text.replace('更新：2026-11-03 10:04（北京时间）','更新：2026-11-03 10:12（北京时间）')
    start=text.index('**最近核验：');end=text.index('\n\n',start)
    text=text[:start]+'**已正常结束，当前配方按协议停止。** 8个训练和6个评价回合全部完成，共14116次优化器更新；监督确认退出码0、无强制停止。最终判定为`NO_REGISTERED_JOINT_SIGNAL__STOP_THIS_RECIPE`，不追加训练或自动进入E2。'+text[end:]
    text=text.replace('- [实时进度]', '- [最终结果](r20_6g_tsn/artifacts/kj1_scenario_learning_efficiency_run_v2_1_20261103/run/FINAL_REVIEW.json)与[监督退出](r20_6g_tsn/artifacts/kj1_scenario_learning_efficiency_run_v2_1_20261103/supervisor_final.json)\n- [最后进度]')
    text=text.replace('## 已完成与待判断','## 完整结果与边界')
    text=text.replace('- 完整评价后按原协议检查VQ相对DEADLINE的两相位增益、周期保护及相对无VQ关系；通过也至多是继续开发的E1信号。','- 完整按期交付：相位0的DEADLINE/无VQ/VQ为4851/1500/2259；相位1920为4098/1500/2087。六次评价均保护1500条周期业务。VQ优于无VQ，但两个相位都低于强规则，未达到预登记联合收益条件。\n- 本次启动实际墙钟约63.52分钟；含950秒继承/准备扣费的监督累计为4761.10秒（约79.35分钟），低于7200秒帽。原监督记录保留未测最终写出尾部，不把这些数值当项目全部成本。\n- [结算只读核验](archive/reorganization/20261103_project_cleanup/run_closeout_check.json)确认14回合完整分母/终态、共同评价源与训练隔离、更新数和退出。结果只约束当前场景、配方和预算，不证明所有RL无效。后续应先解释差距，再决定是否提出新方案。')
    p.write_text(text,encoding='utf-8')
    p=ROOT/'CURRENT_DELIVERY.md';text=p.read_text(encoding='utf-8').replace('待完整评价结算，实时状态见根状态页所列凭证','已正常结算，预登记联合收益条件未通过；见[最终结果](r20_6g_tsn/artifacts/kj1_scenario_learning_efficiency_run_v2_1_20261103/run/FINAL_REVIEW.json)及根状态页')
    p.write_text(text,encoding='utf-8')
    p=OUT/'README.md';text=p.read_text(encoding='utf-8').replace('- `validation.json`：','- [本轮运行结算核验](run_closeout_check.json)：14回合完整结束、原判据未通过；无自动续训。\n- `validation.json`：')
    p.write_text(text,encoding='utf-8')
    print(json.dumps({k:v for k,v in receipt.items() if k!='hashes'},ensure_ascii=False))


if __name__=='__main__':main()
