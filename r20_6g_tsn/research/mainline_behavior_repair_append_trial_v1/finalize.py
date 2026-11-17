"""Separate design/execution sealing. No research execution from a finalize command."""
import argparse
from collections import Counter
from .common import *


def seal(out,entry):
    files=sorted(p for p in out.rglob('*') if p.is_file())
    write_at(out,'delivery_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))


def closed_state():
    return dict(training_permission=False,window_permission=False,G8_original=False,G8_claims_closure=True,
        Learning_Benefit=False,Amortization_Benefit=False,Closed_loop_Benefit=False,RL_independent_necessity=False,
        V3=False,Stage8C5_allowed=False,historical4N_binding_exception_preserved=True)


def design():
    entry=read(DESIGN/'entry.json');verify(entry['bindings'],entry['external'])
    assert not RUN.exists()
    p=read(DESIGN/'implementation_checks.json');r=read(DESIGN/'review.json')
    assert p['passed'] and r['passed'] and p['research_solver_calls']==r['research_solver_calls']==0
    assert not (DESIGN/'implementation_failure.json').exists() and not (DESIGN/'review_failure.json').exists()
    decision=dict(status='APPEND_TRIAL_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_EXECUTED',
        implementation_checks=p['checks'],independent_checks=r['checks'],frozen_runner_adapted=True,
        registered_future_cells=cells(),scientific_settings_inherited=True,
        research_solver_calls=0,research_checkpoint_reads=0,research_updates=0,
        old_attempt_resumed=False,future_trial_authorized_this_stage=False,
        reliable_correction_verified=False,shared_parameter_feasibility='UNKNOWN',**closed_state())
    write_at(DESIGN,'decision.json',decision)
    lines=['# 原VQ指导更新修复：追加式有限入口适配结果','',
        '**独立有限入口已适配，数据无关核对与独立复核通过；本轮研究求解未执行。**','',
        '仍完善同一条“VQ结构指导→原RL有限更新→可靠行为”的研究主线。追加式记录只处理此前Windows状态替换阻断，不是新算法、训练或正向研究成果。旧超时与I/O失败凭证保持。','',
        f"主检查{p['checks']}项、独立复核{r['checks']}项通过。固定B4/B5/B6、零/非零读出合成样例中，经过实际runtime适配上下文，目标、梯度、完整约束值/Jacobian、缓存计数与原计算一致。原函数被重定向的上下文全部恢复，policy/value、optimizer、RNG及计数快照保持。",'',
        '研究worker主体和数值复核主体均以明确合成函数替代；SLSQP与编译后端均是假函数。12次合成入口/后端不计入研究18边界。检查了禁止发布、训练、checkpoint保存及独立输出路径。研究checkpoint读取、真实solver、研究参数点和训练更新均为0。','',
        f"独立复核从原始日志重建全部6组合成状态与事件，另用不同合成样例和自动求导重建约束，最大导数差{r['max_independent_autograd_absolute_error']:.6g}。异常注入不生成完成边界、临时钩子恢复；损坏序号、事件计数不匹配、起点变化、提前取消solver及未换行的完整JSON均按协议拒绝。",'',
        '18边界编排仅作合成监督返回检查：正常不收敛走固定18单元；超时、完整性、资源和worker异常在首单元停止；总预算用完不启动child。这些不是数值证书结果。已封存接口的120.016秒真实时钟合成停止检查通过父manifest继承，本轮不重复等待或改原120秒上限。','',
        '未来入口直接调用原科学worker及原数值复核，保留全部7680状态/2305参数、原Adam起点、完整安全合同、SLSQP和原预算。正常完成需要执行器完成名单、closed/complete状态、数值文件及计时计数共同一致；失败后残留文件不代表完成。追加式状态不走旧.tmp替换。','',
        '下一步可以按后续直接工作指令独立登记一次有限研究试验，调用run execute并记录指令原文。独立空目录、设计manifest及原科学配置先绑定；不恢复任何旧试验。每边界solver120秒、cell300秒、执行/复核各5400秒、工作集2GiB、输出256MiB，正常不收敛记录，异常或超时全局停止；不追加预算或自动重试。','',
        '执行入口：`python -m r20_6g_tsn.research.mainline_behavior_repair_append_trial_v1.run execute --user-authorization <直接指令原文>`。随后同模块review作独立复核，finalize --trial封存。以上仅提供可执行入口，本轮没有运行。','',
        f"父{entry['parent_count']}项绑定全部保持，新源码、配置、协议、合成输入/输出及复核一起封存。CURRENT_DELIVERY.md仅为可更新导航，不在封存内。历史4N绑定例外保留，不宣称全部历史封存一致。",'',
        '**真实安全纠错、共享参数可行性和后端成本仍未知。** 固定合成条件通过不保证所有真实故障均排除。有限结构风险不是闭环SLA或RL独有收益；G8_original=false、G8_claims_closure=true，四项收益false，训练、40位置窗口、认证开发访问、V3及正式8C-5关闭。','',
        '只读验证：`python -m r20_6g_tsn.research.mainline_behavior_repair_append_trial_v1.finalize --verify`。','']
    with (DESIGN/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    seal(DESIGN,entry)
    assert sum(p.stat().st_size for p in DESIGN.rglob('*') if p.is_file())<=read(PLAN)['preflight_output_bytes']
    print(dict(status=decision['status'],checks=p['checks']+r['checks'],bindings=len(read(DESIGN/'delivery_manifest.json')['bindings'])))


def trial():
    entry=read(RUN/'entry.json');verify(entry['bindings'],entry['external'])
    e=read(RUN/'execution.json');r=read(RUN/'review.json');t=read(RUN/'telemetry_review.json');s=read(RUN/'review_supervision.json')
    assert r['passed'] and t['passed'] and s['exit_code']==0 and s['stop_reason'] is None
    assert r['complete_numeric_cells']==len(e['completed'])
    results=[read(RUN/'cells'/f'{cell}.json') for cell in e['completed']]
    statuses=Counter(v['status'] for v in results)
    passed=e['complete'] and not e['stop_reason'] and len(results)==18 and all(v['status'] in ['SAFE_PROGRESS','SAFE_CORRECTION'] for v in results)
    status='FINITE_CERTIFICATE_PASSED_TRAINING_CLOSED' if passed else 'FINITE_TRIAL_INCOMPLETE_STOPPED' if not e['complete'] else 'FINITE_CERTIFICATE_NOT_PASSED'
    d=dict(status=status,completed=len(results),expected=18,stop_reason=e['stop_reason'],statuses=dict(statuses),
        finite_only=True,scientific_attempts=1,automatic_retries=0,old_attempt_resumed=False,
        conditional_SLA_or_RL_necessity_proved=False,**closed_state())
    write_at(RUN,'decision.json',d)
    lines=['# 追加式观察的有限研究试验结果','',f"**{status}：完成边界{len(results)}/18。**",'',
        f"停止原因：{e['stop_reason']}；结果分布：{dict(statuses)}。旧No-Go、旧超时/I/O失败和历史4N绑定例外保留。",'',
        '完整数值证书沿用原独立Fraction/Decimal复核；事件、状态及停止记录另行复核。计数不完整时为下界；没有异常后live快照就不以文件哈希代替。局部不收敛或超时不是全局数学不可行证明。','',
        '|边界|结果|','|---|---|']
    lines += [f"|{v['cell']}|{v['status']}|" for v in results]
    for a in t['cells']:
        lines += ['',f"{a['cell']}：状态{a['state_records']}条，事件{a['event_records']}条，正常返回={a['normal_return']}。",
                  f"完整事件观察：{a['event_review']}；不完整状态/事件尾部={a['partial_state_tail_bytes']}/{a['partial_event_tail_bytes']}字节。"]
    lines += ['','包含时间不重复相加，未返回调用只给出已观察区间，不指认内部子程序。有限结构G风险不等于长期最优价值或闭环SLA；即使有限证书通过，也不自动建立RL独立必要性或开放训练。','',
              '**G8_original=false、G8_claims_closure=true；四项收益仍false。** 训练、40位置窗口、V3、认证开发访问及正式8C-5保持关闭。','']
    with (RUN/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    seal(RUN,entry)
    assert sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())<=settings()['output_bytes']
    print(d)


def verify_only(out):
    m=read(out/'delivery_manifest.json');verify(m['bindings'],m['external'])
    print(dict(read_only=True,bindings=len(m['bindings']),mismatches=0,status=read(out/'decision.json')['status']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');p.add_argument('--trial',action='store_true');a=p.parse_args()
    if a.verify:verify_only(RUN if a.trial else DESIGN)
    elif a.trial:trial()
    else:design()
