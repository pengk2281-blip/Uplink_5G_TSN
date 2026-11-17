import argparse
import sys
from time import monotonic
from .common import *
from ..mainline_behavior_repair_append_log_v1.supervision import bounded

def review():
    e=freeze();c=read(PLAN);r=bounded([sys.executable,'-m','r20_6g_tsn.research.mainline_exp_reuse_plan_review_v1.review'],OUT,'review',c['review_seconds'])
    write_at(OUT,'review_supervision.json',r)
    if r['exit_code'] or r['stop_reason']:raise RuntimeError('forensic review stopped')

def finalize():
    e=read(OUT/'entry.json');verify(e['bindings'],e['external']);supervision=read(OUT/'review_supervision.json')
    assert supervision['exit_code']==0 and supervision['stop_reason'] is None
    assert e['original_review_seconds']+supervision['seconds']<=settings()['review_seconds']
    for name in ('typed_plan_review','review','representation_review','signed_review','telemetry_review','guard_review','marshal_review','exp_review'):
        assert read(OUT/(name+'.json'))['passed']
    ex=read(RUN/'execution.json');safe=[read(RUN/'cells'/f'{v}.json') for v in ex['completed']]
    assert len(safe)==2 and all(v['status']=='SAFE_CORRECTION' for v in safe) and ex['stop_reason']=='HARD_SOLVER_TIME_LIMIT'
    write_at(OUT,'execution.json',ex)
    write_at(OUT,'decision.json',dict(status='FINITE_TRIAL_INCOMPLETE_STOPPED',completed=2,expected=18,finite_correction_cells=2,
        stop_reason=ex['stop_reason'],reliable_correction_verified=False,full_source_and_numeric_review_closed=True,
        original_review_failed=True,original_failure_preserved=True,new_forensic_review_independent_registration=True,
        original_trial_unchanged=True,scientific_attempts=1,automatic_retries=0,new_solver_calls=0,
        original_review_seconds=e['original_review_seconds'],forensic_review_seconds=supervision['seconds'],
        aggregate_review_seconds=e['original_review_seconds']+supervision['seconds'],training_permission=False,window_permission=False,
        G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
    stops=[]
    tr=read(OUT/'telemetry_review.json')
    for row in tr['cells']:
        cell=row['cell'];s=read(RUN/'supervision'/f'{cell}.json');last=row['last_state']
        stops.append(dict(cell=cell,completed=cell in ex['completed'],stop_reason=s['stop_reason'],
            solver_observed_seconds=s['stop_observed_at']-row['solver_since'],last_counts=last['counts'],
            execution_seconds=s['seconds'],sampled_peak_working_set_bytes=s['sampled_peak_working_set_bytes'],
            post_stop_live_memory_snapshot='normal_worker_snapshot_verified' if row['normal_return'] else 'UNKNOWN'))
    write_at(OUT,'stop_arithmetic.json',dict(cells=stops,new_solver_calls=0))
    sr=read(OUT/'signed_review.json');er=read(OUT/'exp_review.json');lines=['# 指数复用真实验证：计划来源与完整数值复核闭合','',
        '**完整独立来源/数值复核闭合；本真实登记仍2/18 SAFE_CORRECTION，整体可靠纠错未通过。**','',
        '原入口tuple→JSON list问题的影响此前判断不足。封存digest区分类型，因此原真实独立复核在完整plan摘要比较处失败；原review.json中的两个实际行为证书已独立通过，但当时来源审查尚未闭合。本轮不修改原文件，不重试求解，不追加参数点。新只读审查依据封存源码的precision=(80,160)仅还原这一类型，两个完整plan摘要与原screen.row_map_hash完全匹配；完整exp记录须与封存适配器一致，四类篡改均拒绝。','',
        f'原已通过的15360条实际stored行为证书直接引用，不重复。按原登记需要完成的两个最终/缓存参数点补全完整代理、有符号风险/系数、固定表、Fraction内部余量及来源检查，风险行{sr["full_cache_risk_rows"]}条；全部日志、停止与ABI/零尾部/指数计数核对。新求解、额外参数点、训练、live提交、模型保存、环境、新O及held-out开发读取均0。实际研究J未另做全列自动微分，合成2305列证据继承，审查原语共享明确披露。','']
    for cell in ex['completed']:
        v=read(RUN/'cells'/f'{cell}.json');n=v['finite']['counts'];lines.append(f'{cell}：纠错{n["corrected"]}，greedy退化{n["greedy_regression"]}，关键理想/二进制期望与高风险增加均0，H/mask/最后机会/重传违规和未决均0；margin下降{n["margin_declines"]}。范数与policy/value目标安全。')
    for v in stops:
        if not v['completed']:lines.append(f'{v["cell"]}：{v["stop_reason"]}，solver观察{v["solver_observed_seconds"]:.3f}秒，最后参数/J {v["last_counts"]["parameter_evaluations"]}/{v["last_counts"]["jacobian_evaluations"]}仅为下界，无最终候选，停止后live UNKNOWN。其余16个未完成，其中15个未启动；不补齐。')
    lines.extend(['',f'执行含准备{ex["seconds"]:.3f}秒；原独立复核{e["original_review_seconds"]:.3f}秒，新只读复核{supervision["seconds"]:.3f}秒，合计{e["original_review_seconds"]+supervision["seconds"]:.3f}秒，未重置或增加原5400秒复核预算。原120/300/5400秒、2GiB/256MiB及64/24/20门槛、全部数值/风险/余量冻结。',''])
    for v in er['cells']:lines.append(v['cell']+'：指数计数'+str(v['returned_counts'])+'。')
    lines.extend(['','合成风险/系数计算约21%降耗不代表真实稳定总耗时收益。新源码接入完成，但原seed19超时仍在；不支持全18可靠纠错，更不支持学习或闭环SLA收益。所有原/失败登记均保留关闭。未来接入应将plan直接写成JSON稳定列表并增加摘要往返检查，再另行预检；本轮不再启动同数值算法的研究求解。训练/窗口、8C-5/V3关闭。',''])
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    seal(OUT,e);m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external']);print(dict(closed=True,bindings=len(m['bindings'])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['review','finalize']);a=p.parse_args()
    if a.mode=='review':review()
    else:finalize()
