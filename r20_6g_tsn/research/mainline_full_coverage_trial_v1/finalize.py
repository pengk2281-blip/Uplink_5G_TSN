from collections import Counter
from .common import *
from ..mainline_signed_cache_marshal_trial_v1.finalize_base import closed

def main():
    e=entry();ex=read(RUN/'execution.json');b=read(RUN/'budget_review.json');rv=read(RUN/'review_supervision.json')
    assert not (RUN/'decision.json').exists() and rv['exit_code']==0 and rv['stop_reason'] is None
    for name in ('review','representation_review','signed_review','telemetry_review','guard_review','marshal_review','exp_review','cache_review','budget_review','diagnostic_review'):
        assert read(RUN/(name+'.json'))['passed'],name
    statuses=Counter(v['certificate_status'] for v in b['cells']);correction=statuses['SAFE_CORRECTION']
    safe=correction+statuses['SAFE_PROGRESS'];time_ok=all(v['classification']!='RETURNED_OVER180' for v in b['cells'])
    complete=ex['complete'] and ex['stop_reason'] is None and time_ok
    full=complete and safe==18;reliable=complete and correction==18
    status=('FINITE_CERTIFICATE_PASSED_TRAINING_CLOSED' if full else
        'FINITE_CERTIFICATE_NOT_PASSED' if ex['complete'] else
        'FULL_COVERAGE_DIAGNOSTIC_COMPLETED_CERTIFICATE_INCOMPLETE' if ex['all_cells_attempted'] else 'FINITE_TRIAL_INCOMPLETE_STOPPED')
    decision=dict(status=status,attempted=len(ex['attempted']),completed=len(ex['completed']),expected=18,
        stop_reason=ex['stop_reason'],statuses=dict(statuses),time_classifications=b['classifications'],
        full_finite_certificate_passed=full,finite_safe_cells=safe,finite_correction_cells=correction,
        reliable_correction_verified=reliable,scientific_attempts=1,automatic_retries=0,
        full_coverage_diagnostic_completed=ex['all_cells_attempted'],timed_out=len(ex['timed_out']),limit_exhausted=len(ex['limit_exhausted']),
        old_trials_resumed=False,old_results_merged=False,global_feasibility='UNKNOWN',finite_only=True,**closed())
    write_at(RUN,'decision.json',decision)
    diagnostic=read(RUN/'diagnostic_review.json')
    lines=['# 全部18边界覆盖诊断','',
        f"**{status}；尝试{len(ex['attempted'])}/18，正常返回{len(ex['completed'])}/18，SAFE_CORRECTION={correction}，可靠纠错={reliable}。**",'',
        '本轮根据用户明确指令前瞻登记。每边界求解180秒、单边界300秒、独立复核5400秒、2GiB内存；maxiter20、参数/J评价64/24、ftol1e-9及up(20*ftol)保持上一轮值。整批执行含准备7200秒，输出512MiB，为完整18边界及新增观察数组预留。数值构造器、计算候选及原完整安全门槛继承，不开展训练。', '',
        '超时、参数或J评价次数耗尽，均在所属进程退出、状态日志有效、源码完整性和资源上限核对后，继续下一个独立进程。完整性、全局资源或未分类错误仍停止整批。旧登记封存不改；每个边界本次仅执行一次，没有重试或合并旧通过点。','',
        '|边界|时间分类|正常求解返回秒数|独立证书|','|---|---|---:|---|']
    for row in b['cells']:
        t=row['solver_return_seconds'];lines.append(f"|{row['cell']}|{row['classification']}|{t:.3f}"+'|'+row['certificate_status']+'|' if t is not None else f"|{row['cell']}|{row['classification']}|未正常返回|{row['certificate_status']}|")
    lines.extend(['',f"时间分类：{b['classifications']}。证书分布：{dict(statuses)}。执行含准备{ex['seconds']:.3f}秒，独立复核{rv['seconds']:.3f}秒。",'',
        '求解时间由阶段时钟起点至solver事件正常退出重建，不包含随后证书和归档。超时观察为删失数据，没有最终候选即没有候选证书。120秒内返回的比例是本次180秒配置下的观察，不能证明另一次120秒运行必然得到相同结果；单次时间也不能证明稳定提速。','',
        '正常返回只是产生候选的前提。旧完整代理、有符号风险、实际存储的greedy/理想与二进制风险、H/mask/最后机会/重传、范数和目标门槛均需通过。18/18 SAFE_CORRECTION才支持本固定7680状态、2305参数、18边界范围的可靠纠错。有限静态证据不能扩展至连续更新保持、闭环SLA或RL独立必要性。','',
        '停止后的live内存快照UNKNOWN。进程退出证明隔离清理，不证明被终止进程的内存回退；每个后续边界从封存原输入创建新进程。真实研究J未新增全列独立自动微分；合成全2305列证据继承，实际证书按原独立实现复核，共享Decimal.exp和原证书实现如实保留。',''])
    lines.extend(['','逐次观察只复制已生成的参数位置及对应约束值，没有新增模型或J评价。独立复核从数组重算最小约束、违反数、目标和相邻位置距离；中间策略损失直接来自原回调缓存，未另做独立推理。相邻试探位置不是已接受的迭代步，最好的试探点也不是最终证书。','',
        '|边界|观察点数|最后主迭代|首→末最小约束|首→末负约束数|已观察可行点数|','|---|---:|---:|---|---|---:|'])
    for row in diagnostic['cells']:
        minimum=f"{row['first_minimum']:.6g} → {row['last_minimum']:.6g}" if 'first_minimum' in row else '无完整观察'
        negative=f"{row['first_negative']} → {row['last_negative']}" if 'first_negative' in row else '未知'
        lines.append(f"|{row['cell']}|{row['observed_distinct_points']}|{row['last_major_iteration']}|{minimum}|{negative}|{row.get('observed_feasible_points',0)}|")
    lines.extend(['','上述负约束表示本次数值构造中约束值小于零。其数量不能直接当作原始违规状态数；其最小值也混合不同量纲，不能单独评价纠错质量。观察到违反减少只支持局部搜索改善，未通过最终独立安全门槛仍计为失败。',''])
    for cell in ex['completed']:
        c=read(RUN/'cells'/f'{cell}.json');f=c['finite']
        if f is not None:
            n=f['counts'];lines.append(f"{cell}：原入场错误{f['entry_errors']}，纠错{n['corrected']}，greedy退化{n['greedy_regression']}；理想风险增加{n['expected_increase']}/{n['high_increase']}，二进制风险增加{n['binary_expected_increase']}/{n['binary_high_increase']}，未决{n['unresolved']}，margin下降{n['margin_declines']}，H/mask/最后机会/重传违规{n['H_errors']}/{n['mask_errors']}/{n['last_errors']}/{n['retry_errors']}；范数/目标安全={f['norm_safe']}/{f['objectives_safe']}。\n")
    lines.extend(['','本次登记关闭。无Learner.update、Adam.step、live提交、checkpoint保存、环境重放、新O或held-out语义开发读取；G8_original=false，G8_claims_closure=true，四项收益false，训练/窗口、8C-5/V3关闭。'])
    (RUN/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    verify(e['bindings'],e['external']);assert sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())<=settings()['output_bytes']
    seal(RUN,e);m=read(RUN/'delivery_manifest.json');verify(m['bindings'],m['external'])
    print(dict(status=status,attempted=len(ex['attempted']),completed=len(ex['completed']),safe=safe,correction=correction,reliable=reliable,bindings=len(m['bindings'])),flush=True)
