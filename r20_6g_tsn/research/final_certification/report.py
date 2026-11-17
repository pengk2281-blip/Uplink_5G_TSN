from fractions import Fraction as F
from .common import *

def val(x):return f'{float(F(x)):.6f}' if x is not None else 'N/A'
def main():
    r=read(OUT/'analysis.json');rows=[read(p) for p in sorted((OUT/'runs').glob('*.json'))]
    lines=['# 最终held-out封口认证','','本阶段在 Stage8C-Gated 完整封存且训练准入失败后，按用户明确授权执行。首次读取原六条认证trace，没有训练、参数调整、选seed/模型或新增场景。',
        '','**G8=false；RL条件性必要性仍未成立；8C-5/V3不开放；全部算法搜索结束。**',
        '',f"执行66个完整回放：六family×五冻结规则，加六family×两个冻结learned方法×三已有seed。证据检查={r['evidence_checks_passed']}。",
        '','本次为单独登记的最终证据封口认证，不是原3C成功开发后五训练seed的G8性能认证；没有替换历史失败门槛。',
        '','## 冻结Teacher与组件对照','',
        f"Teacher独立长期增量预注册判据={r['Teacher_increment_verified']}；通过同一核心终点={r['supported_teacher_primary']}；on-time相对H安全={r['teacher_OT_safety']}。",
        '','|比较|指标|等权效应均值（正=Teacher更好）|未调整95%|九比较调整区间|全部family非负|','|---|---|---:|---|---|---|']
    for q in r['contrasts']:
        a,b=q['unadjusted95'],q['adjusted'];lines.append(f"|{q['comparator']}|{q['metric']}|{a['mean']:.6f}|[{a['lower']:.6f}, {a['upper']:.6f}]|[{b['lower']:.6f}, {b['upper']:.6f}]|{q['all_families_nonnegative']}|")
    lines.extend(['','EWMA/Cumulative平均信号与累积Z尺度不同，保留相同Y/H/O信息；这不是纯表示贡献认证。固定六family、短trace和每family单TB磁带，只支持本认证范围的有限结果。Student-t区间依赖小样本近似，不推断全网络或无限时域。','',
        '## 冻结学习策略全部seed','','|方法|seed|Teacher NI通过配置数|H错误|student online O调用|mean on-time|mean excess|mean worst|mean time-excess|mean satisfied|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for q in r['learned']:
        m=q['means'];lines.append(f"|{q['method']}|{q['seed']}|{q['NI_count']}/{q['configs']}|{q['H_errors']}|{q['online_O_calls']}|{m['on_time_ratio']:.6f}|{m['average_excess']:.6f}|{m['worst_flow_miss']:.6f}|{m['time_excess']:.6f}|{m['satisfied_ratio']:.6f}|")
    lines.extend(['','NI沿用4N五margin：on-time1pp、avg-excess.005、worst1pp、time-excess.0001、satisfied零损失，全部同时满足才通过。没有将同一trace的三个训练seed当成三个独立环境。','',
        '## 全部配置终点','','|配置|方法|seed|on-time|positive avg-excess|worst miss|time-excess|satisfied|NI|','|---|---|---:|---:|---:|---:|---:|---:|---|'])
    for q in rows:
        m=q['metrics'];lines.append(f"|{q['config']}|{q['method']}|{q['seed']}|{m['on_time']}/{m['generated']}|{val(m['average_excess'])}|{val(m['worst_flow_miss'])}|{val(m['time_excess'])}|{val(m['satisfied_ratio'])}|{q.get('NI','reference')}|")
    lines.extend(['','所有flow分母、miss、U积分、Z/Y、availability和完整终点在 runs/*.json，没有丢弃未送达packet。因果observer投影与H合法性均核查。',
        '','## 最终状态','',
        'G1～G7=true；G8=false；4N、Final-RL与Gated负结果不改判。自由度不自动证明RL必要；Pareto O支配不是C1全部安全或未来SLA最优。当前题目只能按机制与适用边界研究表述，不宣称RL独立性能贡献。',
        '','held-out在Gated分支期间封存；分支封存后首次按本轮授权执行本认证，现已使用，不能再称“从未使用”。认证证据封存后不再反馈开发、训练或新算法搜索。'])
    (ROOT/'docs/FINAL_CERTIFICATION_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Final certification report written',flush=True)

if __name__=='__main__':main()
