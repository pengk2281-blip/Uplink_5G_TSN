"""Publish pilot results/progress from saved evidence, never change a gate."""
from pathlib import Path
from r20_6g_tsn.experiments.stage8_vq_guidance import OUT,CONFIG,PLAN,ROOT,WORKSPACE,read,protocol,capture
from r20_6g_tsn.verification.stage7_integrity import write,sha


def vector(values,scale=100):
    return '['+', '.join(f'{v*scale:+.3f}' for v in values)+']'


def main():
    p=protocol();analysis=read(OUT/'analysis.json');review=read(OUT/'review.json')
    probes=read(OUT/'policy_probes.json');supp=read(OUT/'supplementary.json');reg=read(OUT/'regression.json')
    clock=read(OUT/'clock_audit.json')
    entry=capture()
    if not review['valid'] or not clock['passed']:raise ValueError('technical/clock review incomplete')
    stress=analysis['endpoints']['stress'];formal=analysis['endpoints']['official83'];rows=[]
    rows += ['# 阶段8：显式VQ约束成本的一次小规模验证','',
        '2026-10-03。G1～G7持续有效；G8=false。原标题及三层拟创新框架保持，shadow不进入方法。',
        '', '## 1. 诊断与前提纠正','',
        '旧L2-Z已包含Z状态与有界logit prior，不是纯state-only；旧C已含Z^-*(M−.1N) scalar shaping。已冻结置零反事实证明Z能影响策略，但没有稳定独立增量。',
        '总体新增按期数reward没有逐流约束偏好；同吞吐不同流分布的选择可以同reward，困难流也可能被牺牲。H限制后可决策窗口较少，Z/EWMA/累计率又常同排序。数据未唯一识别失败原因，不证明Z数学无价值。',
        '', '## 2. 唯一新机制：V3 Lyapunov-inspired cost PPO','',
        'Z_i^+=[Z_i+M_i−.1N_i]^+不改；cost_j=Σ首次结算批次 w_i^-*(M_i−.1N_i)。G_Z用raw Z^-，G_E/G_C分别用该批前EWMA/累计率。实际reward不改。',
        'deadline结果沿实际事件链产生后才结算。成本通道MC cost-to-go discount1，actor优化reward的min-clipped surrogate减cost的max-clipped surrogate，V=1固定单位参考；base critic、GAE、优化器、mask及网络不改。',
        'cost和reward共享原reward优势std，保留压力尺度；没有额外cost critic。episode均值baseline对恒定尾部cost产生零优势，是已测试的限制。',
        'Σ(M−epsilon*N)≤Z_end−Z_start；若累计N发散且Z/累计N→0则代理miss率≤epsilon。有限reset不证明该极限。二次drift上界Z^-g+.5g²是标准工具，不是原创稳定性定理，也不继承CPO/DPP保证。',
        '真实指标与ACK代理分开；事件级代理不同数为'+str(review['proxy_disagreement_count'])+'。仅对回放case验证，不泛化到隐藏CQF背景或新6G时延。',
        '', '## 3. 机制Go与训练身份','',
        '两个真实事件反事实：相同31维瞬时状态、相同mask、相反历史债务。两种选择均新增1个真实按期包；服务高债务flow成本−.36，服务低债务flow成本3.24，前者worst-flow miss为.8、后者1。该已知过去不利条件用于构造历史，不给actor未来成功结果。',
        'Z排序与EWMA/累计率相反的历史已复核。差异是约束表示差异，不是Z独有信息或优越性能证明。',
        '仅一次6arm×3seed×21episode，使用旧冻结训练数据前21条，last checkpoint，从相同初始化开始。不是给旧48episode续训；L0是35维匹配控制，不替换原31维冻结PPO。',
        '18次训练及1872主回放完成，36次reload评估一致。短训练重复测试一致；没有声称18次完整训练全部重复逐字节一致。',
        '底层report的variant=A/virtual_queue=false和numerical_config的旧G6标签是继承的旧reward/数值来源，顶层实际身份由guidance_variant、manifest.guided_cost、G8-VQ-GUIDANCE-v1 format与protocol bindings确定。不得用旧标签误解释本轮身份。',
        '', '## 4. 压力集主要结果','',
        'seed顺序42 / 7 / 19。worst-flow为21case均值；总按期率按全部生成包加权；约束满足比例按全部flow-case等权。',
        '', '| arm | worst-flow miss % | overall on-time % | satisfied flow % |',
        '|---|---|---|---|']
    for v in p['variants']:
        a=[stress['averages'][str(s)][v] for s in p['training_seeds']]
        rows.append('| '+v+' | '+' / '.join(f"{x['worst_flow_miss']*100:.3f}" for x in a)+' | '+
            ' / '.join(f"{x['on_time_ratio']*100:.3f}" for x in a)+' | '+
            ' / '.join(f"{x['constraint_satisfied_flow_fraction']*100:.3f}" for x in a)+' |')
    rows += ['', '## 5. 预登记归因比较','',
        '负的worst-flow差是改善；n=3的seed级t95区间，不把packet当独立seed。通过规则为三seed同向、平均至少1百分点、区间上端<0，且总体按期损失各seed≤1百分点。',
        '', '| G_Z minus | worst-flow差 pp (42/7/19) | mean [t95] pp | on-time包数差 | 判据 |', '|---|---|---|---|---|']
    for other in ('L1','OLD_Z','G_E','G_C'):
        d=stress['comparisons']['G_Z_minus_'+other];w=d['worst_flow_miss'];ci=w['seed_level_t95']
        rows.append(f"| {other} | {vector(w['values'])} | {w['mean']*100:+.3f} [{ci[0]*100:+.3f}, {ci[1]*100:+.3f}] | {d['on_time_count']} | {analysis['support_by_comparator'][other]} |")
    rows += ['', '正式83case差（G_Z−L1）：按期包数'+str(formal['comparisons']['G_Z_minus_L1']['on_time_count'])+
        '；worst-flow差pp '+vector(formal['comparisons']['G_Z_minus_L1']['worst_flow_miss']['values'])+'。完整数据保留，不因压力或正式结果有利而调整主终点。',
        '', '## 6. 压力子场景全部列出','',
        '| 模板 | G_Z−L1 worst-flow差 pp | G_Z−L1按期包数差 |','|---|---|---|']
    for definition in next(iter(supp['stress_groups'].values())):
        left=[supp['stress_groups'][f'G_Z:{s}'][definition] for s in p['training_seeds']]
        right=[supp['stress_groups'][f'L1:{s}'][definition] for s in p['training_seeds']]
        rows.append('| '+definition+' | '+vector([a['worst_flow_miss']-b['worst_flow_miss'] for a,b in zip(left,right)])+
            ' | '+str([a['on_time']-b['on_time'] for a,b in zip(left,right)])+' |')
    rows += ['', '## 7. 策略响应、优化强度与边界','',
        '| seed | forced/free UL窗口 | >=2候选竞争 | Z输入置零argmax变化 | 新/旧objective策略argmax不同 |','|---|---|---|---|---|']
    for seed in p['training_seeds']:
        r=probes['seeds'][str(seed)]
        rows.append(f"| {seed} | {r['forced']}/{r['free']} | {r['competitions']} | {r['history_argmax_changes']} | {r['new_vs_old_argmax_changes']} |")
    rows+=['', '置零干预只测输入响应，不等价于独立性能归因；新/旧policy差使用相同G_Z状态。G_Z/E/C成本幅度不同也是机制差异，不能把单seed差都归因于Z独有信息。',
        '', '| arm | max observed Z (3seed) | delivered p95 ticks (3seed) | CQF overflow (3seed) |','|---|---|---|---|']
    for v in p['variants']:
        t=[supp['stress_tail_and_debt'][f'{v}:{s}'] for s in p['training_seeds']]
        rows.append('| '+v+' | '+str([x['max_Z'] for x in t])+' | '+str([x['delivered_p95_ticks'] for x in t])+
                    ' | '+str([x['cqf_overflow'] for x in t])+' |')
    rows+=['', 'tail时延仅条件于已交付样本；未交付/晚交付和目标超额另留在全部分母。终债务、逐流率、Jain、熵、CPU及成本轨迹在supplementary和全回放中。物理过载/高失败环境可能根本无法达到.1，不宣称任何队列稳定性或端到端保证。',
        '有限压力集峰值Z相对L1下降三个seed，但EWMA/累计率也能降低，不能归因于VQ独有性能；约束满足流比例相对L1反而下降三个seed。即时H的总体按期正增量保持，H本身并不保证公平或修复不可行目标。',
        '', '## 8. 验收及停止结论','',
        f"专项31项；常规与正式各{reg['ordinary_count']}项通过。独立核查{review['independent_decisions']}个决策和{review['independent_cost_batches']}个成本批次。{len(entry['hashes'])}个历史保护文件哈希不变，G1～G7有效。",
        f"补充clock audit：{clock['replays']}个回放中{clock['steps']}个transition逐一核对decision/next tick、base reward、termination及结算观察时点；{clock['batches']}个实际批次核对drift界，全部通过。",
        '技术review='+str(review['valid'])+'；VQ独立贡献判据='+str(analysis['independent_VQ_supported'])+'；G8=false。']
    if not analysis['independent_VQ_supported']:
        rows+=['', '停止本设计继续迭代：不追加episode、不搜索V、不再用另一简单系数补救。本轮证明显式目标会影响优化，不证明Z独立贡献；负结果限此固定预算原型，不证明所有虚拟队列方法无效。',
            '原题目本轮不改，但不能把“VQ已有效改善长期约束”写成已完成贡献。建模框架保留；方法收紧到已支持的重传余量可达性RL，Z为约束描述/辅助验证；分析保留时序边界、代理一致性条件、历史表示差异及机制失效范围。三层结构仍可组织论文，但不等于认证三个独立创新。']
    else:
        rows+=['', '探索性主要判据支持增量；仍需按原G8研究门槛审查完整机制归因和适用范围，不能由技术脚本自动改门。有限PPO不提供队列稳定性证明。']
    rows+=['', '数学来源、研究假设和理论边界见[来源审查](STAGE8_VQ_GUIDANCE_SOURCE_AUDIT.md)；冻结合同见[合同](STAGE8_VQ_GUIDANCE_CONTRACT.md)。']
    report=WORKSPACE/'docs/STAGE8_VQ_GUIDANCE_RESULTS.md';report.write_text('\n'.join(rows)+'\n',encoding='utf-8')
    index=WORKSPACE/'docs/STAGE8_VQ_GUIDANCE_EXECUTION_INDEX.md'
    index.write_text('\n'.join(['# 阶段8本轮完成索引','',
        'G1～G7=true；G8=false。本轮技术验证完成。原DOCS_EXECUTION_INDEX、MIGRATION_PROGRESS及上一轮完成索引为已冻结历史，本文件登记后续证据，不重写历史。','',
        '- [结果与研究判断](STAGE8_VQ_GUIDANCE_RESULTS.md)',
        '- [训练前合同](STAGE8_VQ_GUIDANCE_CONTRACT.md)',
        '- [来源审查](STAGE8_VQ_GUIDANCE_SOURCE_AUDIT.md)',
        '- artifacts/stage8_vq_guidance/review.json：正式本轮技术凭证，G8=false',
        '- precommit.json / counterfactuals.json / go_tests.json：训练前Go与31项测试',
        '- training/：18个last checkpoint、seed/config/hash/log绑定',
        '- evaluation/：104case×18policy=1872主回放；36次加载一致性核查',
        '- analysis.json / supplementary.json / policy_probes.json：主终点、描述性指标、反事实',
        '- clock_audit.json：离线逐transition时钟和实际drift界独立核查',
        '- ordinary_tests.txt / formal_tests.txt / regression.json：两套478项回归',
        '- completion_manifest.json：结果/来源/凭证/日志哈希链','',
        '重放入口：python -m r20_6g_tsn.experiments.stage8_vq_guidance evaluate；重验：python -m r20_6g_tsn.verification.validate_stage8_vq_guidance。train为一次性入口，已启动标记禁止再次追加。',
        '正式83场景、旧checkpoint及题目不变；没有shadow、后续阶段或新的系数搜索。研究停止条件按预登记合同执行。'])+'\n',encoding='utf-8')
    paths=[report,index,WORKSPACE/'docs/STAGE8_VQ_GUIDANCE_SOURCE_AUDIT.md',PLAN,CONFIG,
        OUT/'review.json',OUT/'policy_probes.json',OUT/'supplementary.json',OUT/'clock_audit.json',OUT/'ordinary_tests.txt',OUT/'formal_tests.txt',
        ROOT/'tools/audit_stage8_vq_guidance_clocks.py',
        ROOT/'tools/finalize_stage8_vq_guidance.py',ROOT/'tools/summarize_stage8_vq_guidance.py']
    write(OUT/'completion_manifest.json',dict(G1_G7=True,G8=False,technical_valid=review['valid'],
        independent_VQ_supported=analysis['independent_VQ_supported'],
        stop_current_guidance_iteration=analysis['stop_current_guidance_iteration'],
        review_sha256=sha(OUT/'review.json'),evidence={x.relative_to(ROOT).as_posix():sha(x) for x in paths}))
    print(str(report))


if __name__=='__main__':main()
