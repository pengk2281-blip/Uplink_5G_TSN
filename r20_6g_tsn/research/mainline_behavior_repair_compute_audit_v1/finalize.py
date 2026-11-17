import argparse
from .io import ROOT,OUT,read,verify,write,sha


def main(verify_only=False):
    if verify_only:
        manifest=read(OUT/'delivery_manifest.json')
        verify(manifest['bindings'],manifest['external'])
        print(dict(read_only=True,mismatches=0,bindings=len(manifest['bindings']),
                   status=read(OUT/'audit.json')['status'],G8_original=False))
        return
    entry=read(OUT/'entry.json');verify(entry['bindings'],entry['external'])
    a=read(OUT/'audit.json'); r=read(OUT/'review.json'); c=read(OUT/'algebra_checks.json')
    assert r['passed'] and c['passed'] and not any(a['operation_counts'].values())
    mem=a['memory_bytes']; group=a['groups']['all']; measure=a['archived_measurements']
    lines=['# 完整行为约束求解：计算可行性审查','',
           '**审查完成。发现可以等价减少的导数存储，但120秒超时的具体耗时来源仍未知。**', '',
           '本轮沿用原VQ/H/O引导与原RL方法，审查的是更新接口的实现成本。没有真实模型前向、研究导数、求解、更新、teacher查询、环境重放或新checkpoint；原试验不重跑。', '',
           '## 已验证的成本与范围', '',
           f"首边界仍为{a['cell']}：{a['n']}个共享参数、{a['m']}条求解约束。7680条封存状态均核对原mask及索引，只有{group['active']}条具有非平局G；另外{group['algebraic_zero_risk']}条是合法域内零结构regret，原证书仍覆盖这些状态。", '',
           f"求解布局含{group['witness']}条动作witness、{group['expected']}条期望结构风险、{group['high']}条高风险概率、3条原损失/半径约束。非平局状态共有{group['active_legal_actions']}个合法动作导数行。没有删去关键状态以降低成本。", '',
           '|存储组件|MiB|证据性质|','|---|---:|---|']
    names=[('SciPy工作数组','workspace'),('最终完整约束导数','output_constraint_jacobian'),
           ('SciPy加零列的约束导数','augmented_constraint_jacobian'),
           ('现有全状态×9动作导数缓存','dense_all_state_action_derivatives'),
           ('只存全部合法动作导数（尚未实现）','legal_only_all_state_derivatives'),
           ('建议分块导数缓存上界（尚未实现）','proposed_streaming_derivative_storage_upper_bound')]
    for label,key in names:lines.append(f'|{label}|{mem[key]/2**20:.2f}|静态尺寸，不是实际峰值|')
    lines+=['',f"旧试验实际峰值工作集为{measure['peak_working_set_bytes']/2**20:.2f}MiB，低于2048MiB上限；worker墙钟{measure['worker_seconds']:.3f}秒包含准备/导入。停止原因仍是120秒solver上限，完整数值单元0/18。不能把静态尺寸相加当作进程峰值，也不能把worker墙钟当作内核精确耗时。",'',
            'SciPy本地源码证实：先取约束值和导数，再进入编译后端；约束导数使用稠密矩阵，并经vstack/拼接复制。工作区的展开式为8p²+3mp+18p+6m+p(p−1)/2，p=n+1，另有长度m+2p的Python jw数组。存储随n²与mn增长；这里不推定完整求解的精确时间阶数。', '',
            '## 超时归因的边界','',
            '旧日志仅有solver入口快照，stdout/stderr为空，没有完整函数/导数调用次数、主迭代数或Python/后端分段耗时。因此“导数组装是主瓶颈”与“稠密子问题是主瓶颈”都只是待验证假设。入口计数0不能解释为实际没有发生计算；本地仅有编译后端，未获得其内部执行轨迹。', '',
            '下一次若获单独试验授权，应在独立入口记录约束值/导数组装开始与结束、累计时间、次数、迭代和最后阶段；外部监控仍只处理本次拥有的worker。后端耗时只能通过调用边界及总量估计，不伪称观察到内部子程序。遥测开销也计入原预算，日志更新不能修改旧凭证。', '',
            '## 保留完整合同的唯一工程建议','',
            '**按状态分块计算解析导数，直接写入全部原约束行，取消全状态动作导数缓存。** 每次仍处理原合法动作，保留原present聚合及非法候选对聚合输入的贡献。固定witness与期望风险分别按原行顺序写入，原policy loss仍完整求导；最终完整4825×2305矩阵和SciPy工作区保留。', '',
            f"按原128合法动作块和最多9个跨块待完成动作计，导数缓存静态上界约{mem['proposed_streaming_derivative_storage_upper_bound']/2**20:.2f}MiB；可取消约{mem['proposed_derivative_storage_reduction_lower_bound']/2**20:.2f}MiB缓存。该上界仅指导数行缓存，不含网络激活、临时数组、最终约束矩阵及进程资源。现有构造器未修改；不存在新的运行时提速证据。", '',
            '对期望风险，原行是−rΣ_a p_a(R_a−E)J_a；分块仅改变J_a存放位置。要追求float64等价，应保留同一状态内的9位置、相同归约次序、相同输入和数值库调用形状。仅证明实数链式法则相同不够；批形状或运算次序变化仍可能影响平局与证书。', '',
            '本轮数据无关检查验证了固定导数数组下按状态存放/收缩的相同归约结果，并用独立有理数计算核对数学恒等式。它没有验证真实网络分块后的位级一致性，也没有证明新实现能在120秒完成。', '',
            '## 不能作为等价优化的捷径','',
            '1. 只保留17个读出参数：原cp0零读出使隐藏层在原点的一阶梯度为零，但原Adam起点已有非零读出位移，有限约束会重新依赖隐藏层。这是改变搜索空间，不是存储优化。',
            '2. 删除公共偏置：实数softmax具有平移不变性，float64加法可能改变差值和平局。本轮的大数反例只否定无条件等价，不证明旧策略已发生此问题。',
            '3. 用平均风险替代逐状态约束：总风险下降仍可能伤害某些原关键状态；不能删保护行。合法输出导数可不存非法行，但不能因此改原present聚合。',
            '4. 改witness或放宽平局：固定witness可能排除由另一安全动作胜出的可行点；非严格witness平局也可能按deadline选到更差动作。保守性公开，但本轮不修改合同；最终精确greedy证书不可省略。',
            '5. 换求解器、增加时间、缩小状态/参数集合或改精度/半径：均不属于本次审查，也不从超时获得自动许可。', '',
            '## 复核与决定','',
            f"本轮{c['count']}项数据无关代数/反例检查通过；独立脚本另有{r['checks']}项检查，重算全部7680条布局与工作区。原{read(OUT/'entry.json')['parent_binding_count']}项封存绑定及外部依赖在审查前后保持一致；历史4N绑定例外照实保留，不宣称所有历史凭证一致。", '',
            '**结论是“存储优化有明确对象，时间和共享参数可行性仍待验证”。** 下一步可完成单独的等价分块实现及无研究数据接口检查，再判断是否具备有限试验前置条件。不得直接重跑已停止试验。若不能保持完整合同，记录阻断；若仅存储改善，不能升级为VQ有效纠错、RL学习或系统收益。', '',
            'G8_original=false、G8_claims_closure=true；全部旧No-Go保持。可靠纠错、40位置窗口及闭环收益未知，训练继续关闭，无V3和正式8C-5。', '',
            '原试验：../mainline_behavior_repair_trial_v1/RESULTS.md。本轮：audit.json、algebra_checks.json、review.json、entry.json及delivery_manifest.json。', '',
            '只读验证：`python -m r20_6g_tsn.research.mainline_behavior_repair_compute_audit_v1.finalize --verify`。','']
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    assert sum(p.stat().st_size for p in files)<=1048576
    write('delivery_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
                                      external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))
    print(dict(status=a['status'],sealed=True,bindings=len(read(OUT/'delivery_manifest.json')['bindings'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true')
    main(parser.parse_args().verify)
