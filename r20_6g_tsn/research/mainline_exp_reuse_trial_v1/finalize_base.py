import argparse
import json
from collections import Counter
from time import monotonic
from .common import *


def seal(out,entry):
    files=sorted(p for p in out.rglob('*') if p.is_file())
    write_at(out,'delivery_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
                                                external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))


def closed():
    return dict(training_permission=False,window_permission=False,G8_original=False,G8_claims_closure=True,
                Learning_Benefit=False,Amortization_Benefit=False,Closed_loop_Benefit=False,RL_independent_necessity=False,
                V3=False,Stage8C5_allowed=False,historical4N_binding_exception_preserved=True)


def preflight():
    entry=read(PREP/'entry.json');p=read(PREP/'primary_manifest.json');verify(p['bindings'],p['external'])
    a=read(PREP/'checks.json');assert a['passed'] and not (PREP/'failure.json').exists() and not RUN.exists()
    assert a['research_solver_calls']==a['research_checkpoint_reads']==a['research_updates']==0
    write_at(PREP,'decision.json',dict(status='REPRESENTATION_TRIAL_ENTRANCE_PREFLIGHT_PASSED',checks=a['checks'],
               scope='new registration/proxy oracle controls, parent adapter225 checks inherited',research_executed=False,**closed()))
    seal(PREP,entry)
    assert sum(p.stat().st_size for p in PREP.rglob('*') if p.is_file())<=read(PLAN)['preflight_output_bytes']
    print(dict(preflight_passed=True,checks=a['checks'],bindings=len(read(PREP/'delivery_manifest.json')['bindings'])))


def trial():
    entry=read(RUN/'entry.json');verify(entry['bindings'],entry['external'])
    e=read(RUN/'execution.json');r=read(RUN/'review.json');pr=read(RUN/'representation_review.json')
    tr=read(RUN/'telemetry_review.json');supervision=read(RUN/'review_supervision.json')
    assert r['passed'] and pr['passed'] and tr['passed'] and supervision['exit_code']==0 and supervision['stop_reason'] is None
    assert r['complete_numeric_cells']==len(e['completed'])
    results=[read(RUN/'cells'/f'{cell}.json') for cell in e['completed']];statuses=Counter(c['status'] for c in results)
    safe=[v for v in results if v['status'] in ('SAFE_PROGRESS','SAFE_CORRECTION')]
    corrected=[v for v in results if v['status']=='SAFE_CORRECTION']
    complete=e['complete'] and e['stop_reason'] is None and len(results)==18
    passed=complete and len(safe)==18
    status='FINITE_CERTIFICATE_PASSED_TRAINING_CLOSED' if passed else 'FINITE_TRIAL_INCOMPLETE_STOPPED' if not complete else 'FINITE_CERTIFICATE_NOT_PASSED'
    files_partial=[p.relative_to(RUN).as_posix() for p in RUN.glob('proposals/*.npz')]
    d=dict(status=status,completed=len(results),expected=18,stop_reason=e['stop_reason'],statuses=dict(statuses),
       full_finite_certificate_passed=passed,finite_safe_cells=len(safe),finite_correction_cells=len(corrected),
       reliable_correction_verified=complete and len(corrected)==18,global_feasibility='UNKNOWN',
       runtime_speedup_not_established=True,scientific_attempts=1,automatic_retries=0,old_trials_resumed=False,
       proposal_vector_files=files_partial,finite_only=True,conditional_SLA_or_RL_necessity_proved=False,**closed())
    write_at(RUN,'decision.json',d)
    # Independently derive observation arithmetic from the reviewed full raw logs; no new solver.
    stop_rows=[]
    for item in tr['cells']:
        cell=item['cell'];s=read(RUN/'supervision'/f'{cell}.json');last=item['last_state'];events=[]
        raw=(RUN/'telemetry'/f'{cell}.jsonl').read_bytes().split(b'\n')[:-1]
        for line in raw:
            try:events.append(json.loads(line))
            except ValueError:break
        backend_enter={ev['id']:ev for ev in events if ev['kind']=='enter' and ev['stage']=='slsqp_backend'}
        returned=[]
        for ev in events:
            if ev['kind']=='exit' and ev['stage']=='slsqp_backend':
                original=backend_enter[ev['id']]
                returned.append(dict(id=ev['id'],seconds=ev['seconds'],before=original['details'],after=ev['after'],error=ev['error']))
        returned_ids={x['id'] for x in returned}
        pending=[dict(id=k,since=v['since'],details=v['details'],observed_seconds=max(0,s['stop_observed_at']-v['since']))
                 for k,v in backend_enter.items() if k not in returned_ids]
        record=dict(cell=cell,completed=cell in e['completed'],solver_since=item['solver_since'],
            stop_reason=s['stop_reason'],execution_seconds=s['seconds'],state_records=item['state_records'],event_records=item['event_records'],
            last_phase=last['phase'] if last else None,last_counts=last['counts'] if last else {},counts_are_lower_bounds=item['counts_are_lower_bounds'],
            sampled_peak_working_set_bytes=s['sampled_peak_working_set_bytes'],partial_state_tail=item['partial_state_tail_bytes'],
            partial_event_tail=item['partial_event_tail_bytes'],backend_returned=returned,backend_pending=pending,
            backend_returned_seconds=sum(x['seconds'] for x in returned),backend_pending_observed_seconds=sum(x['observed_seconds'] for x in pending),
            stop_observed_at=s['stop_observed_at'],solver_observed_seconds=(s['stop_observed_at']-item['solver_since']) if item['solver_since'] is not None else None,
            poll_largest_interval=s['largest_observed_poll_interval'],post_stop_live_memory_snapshot='UNKNOWN' if not item['normal_return'] else 'normal_worker_snapshot_verified')
        stop_rows.append(record)
    write_at(RUN,'stop_arithmetic.json',dict(cells=stop_rows,new_solver_calls=0,backend_times_are_observation_intervals_not_internal_trace=True))
    lines=['# 原VQ引导RL更新：完整绑定修复有限验证结果','',f"**{status}：完成{len(results)}/18边界；停止原因{e['stop_reason']}。**",'',
       '本轮独立登记一次，同一原RL更新/完整安全合同不变，未恢复旧试验。完整绑定序列化修复及一次准备期builtin摘要对照已预注册；保留原7680状态、2305参数、完整values/J及原实际存储证书。原teacher、模型、loss/reward/critic不改。','',
       f"有限安全单元{len(safe)}，其中SAFE_CORRECTION单元{len(corrected)}；结果分布{dict(statuses)}。全部18个通过才能算完整有限证书，全部18个SAFE_CORRECTION才支持本固定范围内可靠纠错。当前全局数学可行性未知。",'',
       '|已完成边界|结果|','|---|---|',*[f"|{v['cell']}|{v['status']}|" for v in results],'',
       '## 布局及独立复核','',
       *[f"- {v['cell']}：完整{v['original_rows']}行，表示{v['represented_rows']}行，省略expected {v['omitted_expected']}行；完整映射独立核对，完整代理重算={v['proxy_recomputed']}。" for v in pr['cells']],'',
       '原独立数值审查、新增映射/完整代理及全量事件/状态复核完成。存在最终screen才在同一最终x重算完整代理向量，并要求逐位与严格符号一致；没有最终候选则不能把映射复核当作候选通过。完整代理与原实际存储证书是两个必要门槛。','',
       '## 运行观察与边界','']
    for v in stop_rows:
        lines.extend([f"{v['cell']}：状态{v['state_records']}条、事件{v['event_records']}条，阶段{v['last_phase']}，边界执行{v['execution_seconds']:.3f}秒，采样峰值{v['sampled_peak_working_set_bytes']/2**20:.2f}MiB。",
            f"已返回后端{len(v['backend_returned'])}次，累计观察{v['backend_returned_seconds']:.3f}秒；未返回{len(v['backend_pending'])}次，观察{v['backend_pending_observed_seconds']:.3f}秒。计数为下界={v['counts_are_lower_bounds']}；不完整状态/事件尾部{v['partial_state_tail']}/{v['partial_event_tail']}字节。",''])
    lines.extend([f"总执行含准备{e['seconds']:.3f}秒，尝试1、重试0；{18-len(results)}个未完成边界不补齐。详见stop_arithmetic.json、原完整日志及监督文件。",'',
       '后端区间含包装/记录开销，不能指认内部子程序或把调用数当作主迭代数。父合成降耗不自动证明真实提速，跨次运行/轨迹不同不能据单次时间比认定稳定收益。超时/局部不收敛不是全局不可行，也不是可靠纠错无效的证明。','',
       '不完整计数为最后完整记录下界；异常后live内存快照未知，不以文件哈希替代回退证明。残留proposal/screen文件不能代替完成单元；只有完成名单和独立复核共同支持的结果可接纳。','',
       '原发布/训练/保存禁止入口保持；无新teacher查询、环境重放或认证语义开发访问。有限结构G风险不是长期最优值或闭环SLA，不建立RL独立必要性。历史4N绑定差异及全部旧No-Go公开保留。','',
       '**本次登记关闭，不续跑、不重试、不追加预算或切换solver。G8_original=false、G8_claims_closure=true；四项收益false，训练/40位置窗口、认证开发访问、V3及正式8C-5关闭。**',''])
    with (RUN/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    seal(RUN,entry)
    assert sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())<=settings()['output_bytes']
    print(dict(status=status,completed=len(results),expected=18,bindings=len(read(RUN/'delivery_manifest.json')['bindings']),stop_reason=e['stop_reason']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');p.add_argument('--verify',action='store_true');a=p.parse_args()
    out=PREP if a.preflight else RUN
    if a.verify:
        m=read(out/'delivery_manifest.json');verify(m['bindings'],m['external']);print(dict(read_only=True,bindings=len(m['bindings']),mismatches=0))
    elif a.preflight:preflight()
    else:trial()
