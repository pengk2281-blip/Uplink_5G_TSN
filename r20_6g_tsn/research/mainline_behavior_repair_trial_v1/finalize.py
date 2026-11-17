import argparse
from collections import Counter
from .common import *


def main(verify=False):
    if verify:
        manifest=read(OUT/'delivery_manifest.json');check_bindings(manifest['bindings'])
        for p,h in manifest['external'].items():assert sha(Path(p))==h
        print(dict(read_only=True,mismatches=0,bindings=len(manifest['bindings']),status=read(OUT/'decision.json')['status'],
                   training_permission=False,G8_original=False));return
    cfg=read(CONFIG);entry=read(OUT/'entry.json');check_bindings(entry['bindings'])
    assert read(OUT/'review.json')['passed']
    supervision=read(OUT/'review_supervision.json');assert supervision['exit_code']==0 and not supervision['stop_reason']
    execution=read(OUT/'execution.json');results=[read(OUT/'cells'/f'{cell}.json') for cell in execution['completed']]
    statuses=Counter(r['status'] for r in results)
    passed=execution['complete'] and all(r['status'] in ('SAFE_PROGRESS','SAFE_CORRECTION') for r in results)
    stopped=[(p.stem,read(p)) for p in (OUT/'supervision').glob('*.json') if read(p)['exit_code']!=0 or read(p)['stop_reason']]
    status=('FULL_FINITE_TRIAL_PASSED_WINDOW_STILL_CLOSED' if passed else
            'IMPLEMENTATION_CHECKS_PASSED_FINITE_TRIAL_BLOCKED' if not execution['complete'] else
            'FULL_FINITE_TRIAL_COMPLETED_NO_GO')
    counts=Counter()
    for result in results:counts.update(result['counts'])
    for _,s in stopped:
        if s['last_phase']:counts.update(s['last_phase']['counts'])
    decision=dict(status=status,implementation_checks_passed=True,
                  implementation_checks=read(OUT/'implementation_checks.json')['checks']+read(OUT/'constructor_checks.json')['checks'],
                  completed_numeric_cells=len(results),expected_numeric_cells=18,complete_finite_trial=execution['complete'],
                  full_finite_gate_passed=passed,cell_statuses=dict(statuses),stop_reason=execution['stop_reason'],
                  counts_complete=not stopped,counts_or_recorded_lower_bounds=dict(counts),
                  stopped_workers=[dict(cell=cell,**record) for cell,record in stopped],
                  shared_parameter_feasibility='certified local candidates only' if passed else 'UNRESOLVED_NO_GLOBAL_INFEASIBILITY_PROOF',
                  original_learner_modified=False,original_and_historical_bindings_unchanged=True,
                  historical4N_binding_exception_preserved=True,old_acceptance_changed=False,old_No_Go_preserved=True,
                  training_permission=False,window_permission=False,G8_original=False,G8_claims_closure=True,
                  Learning_Benefit=False,Amortization_Benefit=False,Closed_loop_Benefit=False,RL_independent_necessity=False,
                  V3=False,Stage8C5_allowed=False)
    write('decision.json',decision)
    lines=['# 原结构指导更新接口：实现与有限试验结果','',
           '**真实事务适配和固定构造器已实现；本轮有限试验结果必须与实现检查分开解读。**','',
           f"无研究数据实现检查{decision['implementation_checks']}项通过。真实原网络零/非零读出解析导数与autograd核对；最大绝对差{read(OUT/'implementation_checks.json')['max_analytic_autograd_absolute_error']:.3g}。",'',
           '最初实现检查因BC价值参数梯度缓存在deepcopy中丢失而失败，记录保留。逐字段证据确认变化是gradients；先前关于额外优化器配置字段的归因已纠正。另一次无研究数据构造器检查因fixture遗漏idx而未启动，补齐接口字段后完成；不是真实求解重试。复制后现按完整快照恢复grad、buffer、模式、精确optimizer状态/groups/defaults及RNG。','',
           '事务故障注入覆盖policy/value/两套optimizer/计数/RNG/全局RNG发布各阶段。原Learner未修改；适配为单worker、无并发读取的提交/回退语义，不声称跨线程原子发布。','',
           f"正式状态：{status}。完整数值单元{len(results)}/18；停止原因：{execution['stop_reason'] or '无'}。",'',
           '|边界|solver状态|有限行为证书|用时（秒）|','|---|---|---|---:|']
    for r in results:lines.append(f"|{r['cell']}|{r['solver']['status']}：{r['solver']['message']}|{r['status']}|{r['seconds']:.3f}|")
    for cell,s in stopped:
        lines.append(f"|{cell}|{s['stop_reason'] or 'WORKER_ERROR'}|未完成，不能当作负面数值证书|{s['seconds']:.3f}|")
    lines+=['',f"执行耗时{execution['seconds']:.3f}秒；独立复核{read(OUT/'review.json')['seconds']:.3f}秒。原注册顺序未改，零自动重试，无solver/精度/半径切换。",'']
    for cell,s in stopped:
        lines.append(f"{cell}实际峰值工作集{s['peak_working_set_bytes']/2**20:.2f}MiB；最后记录阶段{(s['last_phase'] or {}).get('phase','未知')}。触发停止及终止进程的墙钟时间原样保留，不宣称超时是预算内完成。")
    lines+=['','未执行的注册边界：'+(', '.join(cell for cell in cells(cfg) if cell not in execution['completed'] and cell not in [c for c,_ in stopped]) or '无')+'。','',
            'SLSQP正常非收敛或资源/时间停止都不证明数学不可行。停止时最后phase计数只是已记录下界，不能伪造完整前向/导数数量。独立复核不重跑solver，不补造未完成单元。','',
            '本轮只验证临时副本，研究live提交、optimizer.step、Learner.update、checkpoint保存、环境重放、新teacher/O和认证开发语义读取均为0。数值候选向量若存在仅为有限证书凭证，未保存可加载Learner checkpoint。','',
            '**可靠纠错、40位置窗口和闭环SLA收益尚未成立。** 原结构G是teacher有限目标，不能解释为全局长期最优。BC/B6完整保留；共同接口改善也不自动构成RL独有贡献。','',
            '**G8_original=false、G8_claims_closure=true；全部旧No-Go保持，训练和窗口关闭，无V3或正式8C-5。**','',
            '交付：implementation_checks.json、entry.json、setup/、cells/、proposals/、states/（后两者仅在正常最终候选存在时）、supervision/、logs/、execution.json、review.json、decision.json及delivery_manifest.json。','',
            '只读验证：`python -m r20_6g_tsn.research.mainline_behavior_repair_trial_v1.finalize --verify`。','']
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    files=[p for p in OUT.rglob('*') if p.is_file()];assert sum(p.stat().st_size for p in files)<=cfg['output_bytes']
    write('delivery_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
                                         external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md',training_permission=False))
    print(dict(status=status,complete_cells=len(results),stop_reason=execution['stop_reason'],bindings=len(read(OUT/'delivery_manifest.json')['bindings'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true');main(parser.parse_args().verify)
