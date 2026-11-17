from collections import Counter
from .common import *
from ..mainline_signed_cache_marshal_trial_v1.finalize_base import closed


def main():
    e=entry();ex=read(RUN/'execution.json');rv=read(RUN/'review_supervision.json')
    assert not (RUN/'decision.json').exists() and rv['exit_code']==0 and rv['stop_reason'] is None
    for name in ('review','representation_review','signed_review','telemetry_review','guard_review','marshal_review',
                 'exp_review','cache_review','budget_review','diagnostic_review','joint_review','norm_review'):
        assert read(RUN/(name+'.json'))['passed'],name
    b=read(RUN/'budget_review.json');statuses=Counter(r['certificate_status'] for r in b['cells'])
    correction=statuses['SAFE_CORRECTION'];safe=correction+statuses['SAFE_PROGRESS']
    reliable=ex['complete'] and ex['stop_reason'] is None and correction==18
    decision=dict(status='NORM_RESERVE_TRIAL_CLOSED' if ex['all_cells_attempted'] else 'JOINT_TRIAL_INCOMPLETE_STOPPED',
                  attempted=len(ex['attempted']),normal_returns=len(ex['completed']),expected=18,statuses=dict(statuses),
                  finite_correction_cells=correction,finite_safe_cells=safe,reliable_correction_verified=reliable,
                  stop_reason=ex['stop_reason'],timeouts=len(ex['timed_out']),count_exhausted=len(ex['limit_exhausted']),
                  scientific_attempts=1,automatic_retries=0,old_trials_resumed=False,old_results_merged=False,
                  full_coverage_diagnostic_completed=ex['all_cells_attempted'],global_feasibility='UNKNOWN',**closed())
    write_at(RUN,'decision.json',decision)
    lines=['# 求解内部范数余量修复与18边界有限验证','',
           f"**本轮尝试{len(ex['attempted'])}/18，正常返回{len(ex['completed'])}/18；SAFE_CORRECTION={correction}，有限安全={safe}/18，可靠纠错={reliable}。** 这是独立新登记，旧结果不合并。",'',
           '本轮仅将上范数表示行加入原20*ftol内缩集合；独立输入舍入界证明及最终精确存储范数均保留。新增显式目标要求所选原错误状态的固定教师最优见证对全部合法非最优动作保留正间隔。目标按原位置单对线性位移需求排序，预先固定，无更新后挑点。原全部风险、行动保护、policy/value目标与范数门槛保留；目标margin与原内缩余量各计一次。','',
           '每边界仍180秒求解、300秒阶段、maxiter20、64参数点/24次求解J、2GiB内存；额外一次目标选择导数扫描计入完整阶段与解析动作计数。孤立超时或评价上限经过进程退出/日志/源码/资源核对后继续，完整性和全局资源错误停止整批。','',
           '|边界|返回/停止|证书|纠错/入口错误|所选目标|原线性需求|','|---|---|---|---:|---:|---:|']
    for r in b['cells']:
        cell=r['cell'];f=read(RUN/'cells'/f'{cell}.json')['finite'] if cell in ex['completed'] else None
        sel=read(RUN/'selection'/f'{cell}.json')['plan']['target'] if (RUN/'selection'/f'{cell}.json').exists() else None
        lines.append(f"|{cell}|{r['classification']}|{r['certificate_status']}|{str(f['counts']['corrected'])+'/'+str(f['entry_errors']) if f else '无认证候选'}|{sel['global_index'] if sel else '未完成'}|{sel['score'] if sel and not sel['infinite_score'] else '未知/无穷'}|")
    lines.extend(['',f"执行含准备{ex['seconds']:.3f}秒，受监督独立复核{rv['seconds']:.3f}秒。独立审定逐项核对完整旧代理、新目标映射、有符号缓存/系数、实际存储全状态证书、目标选择全错误集合导数需求、风险表/内缩、日志、时间与清理。",'',
                  '正常返回和raw success都不代表安全成功；实际stored门槛和所选状态纠错必须独立通过。SAFE_PROGRESS不替代纠错，未获得候选不证明数学不可行。单次证书只支持固定7680状态的有限证据，不能推及连续更新、未见状态、闭环SLA或RL独立收益。','',
                  '本登记关闭，无训练、实际提交、模型保存、环境重放、新O或held-out开发；原G8、四项收益、训练/40位置窗口、8C-5/V3保持关闭。',''])
    (RUN/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    verify(e['bindings'],e['external']);assert sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())<=settings()['output_bytes']
    seal(RUN,e);m=read(RUN/'delivery_manifest.json');verify(m['bindings'],m['external'])
    print(dict(status=decision['status'],attempted=len(ex['attempted']),correction=correction,safe=safe,reliable=reliable),flush=True)
