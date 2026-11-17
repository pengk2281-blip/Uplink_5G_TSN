"""Generate reviewed accounting in a fresh scope, after the trial closes."""
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
OLD=BASE/'research/mainline_marshal_guard_cost_audit_v1'

def main():
    for name in ('common.py',):
        t=(OLD/name).read_text(encoding='utf-8').replace('mainline_marshal_guard_cost_audit_v1','mainline_signed_cache_marshal_cost_audit_v1')
        t=t.replace('MAINLINE_MARSHAL_GUARD_COST_AUDIT_V1_PROTOCOL','MAINLINE_SIGNED_CACHE_MARSHAL_COST_AUDIT_V1_PROTOCOL')
        t=t.replace('mainline_marshal_guard_trial_v1','mainline_signed_cache_marshal_trial_v1')
        t+="\n_raw_read=read\nREVIEW=BASE/'artifacts/mainline_exp_reuse_plan_review_v1'\nPARENT=BASE/'artifacts/mainline_exp_reuse_adapter_v1_1/delivery_manifest.json'\ndef read(path):\n    p=Path(path)\n    if p.parent==RUN and p.name in ('decision.json','exp_review.json','telemetry_review.json','stop_arithmetic.json'):\n        p=REVIEW/p.name\n    return _raw_read(p)\n"
        with (HERE/name).open('x',encoding='utf-8') as f:f.write(t)
    t=(OLD/'review.py').read_text(encoding='utf-8')
    start=t.index("        selected=('slsqp_backend'");stop=t.index("        seal(read(OUT/'entry.json'))",start)
    t=t[:start]+"""        selected=('slsqp_backend','binary_binding','binding_guard','signed_risk_values')
        ex=read(RUN/'execution.json');d=read(RUN/'decision.json');er=read(RUN/'exp_review.json');assert er['passed']
        lines=['# 同参指数复用后：原预算实际成本复核','',
            f'**本登记完成{d["completed"]}/18，SAFE_CORRECTION={d["finite_correction_cells"]}，可靠纠错={d["reliable_correction_verified"]}。只读分解及八个反例复核通过。**','',
            '|边界|窗口秒|后端秒|完整绑定秒|其他绑定秒|风险值秒|其他已返回秒|未分配秒|',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for row in report['cells']:
            values=[row['returned_stages'].get(key,{}).get('exclusive_seconds',0.) for key in selected]
            rest=row['returned_exclusive_seconds']-sum(values)
            lines.append('|'+row['cell']+'|'+'|'.join(f'{v:.3f}' for v in [row['window_seconds'],*values,rest,row['unassigned_observation_seconds']])+'|')
        lines.extend(['','原日志起点与结束/监督停止观察定义窗口；排除准备、一次初始builtin对照和最终证书。结束晚于窗口的调用保守排除，不杜撰部分耗时。开放父子调用不重复相加；停止栈不能指认唯一根因。',''])
        for row in report['cells']:
            if row['completed']:continue
            c=row['final_counts'];lines.append(f'{row["cell"]}：最后完整参数/J计数{c["parameter_evaluations"]}/{c["jacobian_evaluations"]}，仅为下界；开放栈'+', '.join(v['stage'] for v in row['pending'])+'。')
        lines.extend(['','## 实际指数复用与证据边界',''])
        for row in er['cells']:
            if row['returned_counts'] is None:
                lines.append(row['cell']+'：强制停止后指数计数UNKNOWN。');continue
            c=row['returned_counts'];lines.append(row['cell']+'：'+str(c)+f'；按请求减少exp调用{100*c["hits"]/c["requests"]:.2f}%。')
        lines.extend(['','指数计数包含正常返回构造器的全部当前风险评价，计数不是solver窗口的独立exp计时。不同运行的轨迹和工作量可能不同，不能以总时长比宣称稳定因果提速。父两个合成规模风险/系数中位数下降约21%，其余开销仍存在。','',
            '完整7680状态、2305参数、每次完整绑定/缓存/ABI核对、80/160位风险、原严格门槛和预算保持。日志没有风险区间/系数/exp或marshal内部细分计时，其他binding_guard及pack残余也不能视为纯哈希或复制。下一步依据实际最大开销检查保持原字节、浮点顺序与保护的计算改进；此审查未选新候选，不重测旧No-Go。','',
            '主分析复用封存树扣除，独立复核使用封存不同区间扫描，八个嵌套/范围/开放调用反例保留。共享原日志时钟与SHA工具；没有独立重建时钟。研究前向、参数点、求解、训练、checkpoint语义读取均0。旧与本登记均关闭，训练/窗口、8C-5/V3继续关闭。',''])
        with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\\n'.join(lines))
        write('decision.json',dict(status='READ_ONLY_POST_EXP_REUSE_COST_AUDIT_PASSED',new_optimization_selected=False,
            trial_completed=d['completed'],finite_correction_cells=d['finite_correction_cells'],
            reliable_correction_verified=d['reliable_correction_verified'],global_feasibility='UNKNOWN',
            old_prefix_candidate_NoGo_preserved=True,training_permission=False,window_permission=False,
            G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
        window=report['cells'][-1]['window_seconds']
"""+t[stop:]
    t=t.replace('seed19_window_seconds=window','last_cell_window_seconds=window')
    with (HERE/'review.py').open('x',encoding='utf-8') as f:f.write(t)
    c=json.loads((BASE/'configs/mainline_marshal_guard_cost_audit_v1.json').read_text(encoding='utf-8'))
    run=BASE/'artifacts/mainline_signed_cache_marshal_trial_v1'
    assert (BASE/'artifacts/mainline_exp_reuse_adapter_v1_1/delivery_manifest.json').exists()
    assert (BASE/'artifacts/mainline_exp_reuse_plan_review_v1/delivery_manifest.json').exists()
    c.update(id='MAINLINE-EXP-REUSE-COST-AUDIT-v1',parent='r20_6g_tsn/artifacts/mainline_exp_reuse_adapter_v1_1/delivery_manifest.json',
        cells=[p.stem for p in sorted((run/'supervision').glob('*.json'))])
    # Preserve the prospectively fixed original cell order, never filename order.
    ex=json.loads((run/'execution.json').read_text(encoding='utf-8'))
    c['cells']=[v for v in ex['expected_cells'] if v in c['cells']]
    with (BASE/'configs/mainline_signed_cache_marshal_cost_audit_v1.json').open('x',encoding='utf-8') as f:json.dump(c,f,ensure_ascii=False,indent=2)

if __name__=='__main__':main()
