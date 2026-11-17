import argparse
from .common import *


def main(verify_only=False):
    if verify_only:
        m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external'])
        print(dict(read_only=True,bindings=len(m['bindings']),mismatches=0,status=read(OUT/'decision.json')['status']));return
    entry=read(OUT/'entry.json');verify(entry['bindings'],entry['external'])
    a=read(OUT/'audit.json');r=read(OUT/'review.json');c=read(OUT/'algebra_checks.json')
    assert r['passed'] and c['passed'] and all(value==0 for value in a['operations'].values())
    assert not (OUT/'audit_failure.json').exists() and not (OUT/'review_failure.json').exists()
    d=dict(status='STATIC_AUDIT_COMPLETE_STRICT_FROZEN_NUMERICAL_ADAPTER_NOT_ADMITTED',
        original_rows=a['original_rows'],represented_rows=a['represented_rows'],implied_expected_rows=a['implied_expected_rows'],
        exact_real_proxy_feasible_set_implication=True,conditional_binary64_row_implication=True,
        SLSQP_finite_trace_or_stop_equivalence=False,new_design_admitted=False,new_runtime_admitted=False,
        new_finite_trial_authorized=False,solver_calls=0,research_model_forward_calls=0,research_derivative_calls=0,
        reliable_correction_verified=False,global_feasibility='UNKNOWN',runtime_speedup='UNKNOWN',
        training_permission=False,window_permission=False,G8_original=False,G8_claims_closure=True,
        Learning_Benefit=False,Amortization_Benefit=False,Closed_loop_Benefit=False,RL_independent_necessity=False,
        V3=False,Stage8C5_allowed=False,historical4N_binding_exception_preserved=True)
    write('decision.json',d)
    counts=a['original_groups']['all'];layout=read(OUT/'row_implication.json');source=read(OUT/'source_evidence.json')
    before=a['workspace_before_bytes'];after=a['workspace_if_represented_bytes'];ledger=read(OUT/'backend_ledger.json')
    lines=['# 原VQ引导更新：完整约束等价性与计算规模审查','',
        '**只读审查与独立复核完成。存在可行域层面的表达减负，但不能证明原SLSQP有限数值轨迹/停止等价；未接入或重跑。**','',
        '研究主线仍是让原VQ/H/O显式指导转化为可靠的RL有限更新。此前追加式有限试验0/18证书、120秒停止保留。本轮不换架构/loss/reward/critic，不训练、不缩短状态或参数范围。','',
        '## 数据和计算规模','',
        '全部7680原features/mask/target/weight及canonical哈希逐条绑定，guidance按原Z/Y和跨域delta精确重构，2996原保护pair核对。首边界原2305参数、1999 witness、1459 expected、1364 high和3条损失/半径，共4825行；独立重建一致。','',
        '同版本公开源代码描述稠密近似Hessian及逐行L1检验；这说明减行数会改变后端问题尺寸与算法内部量，但不是本机二进制内部耗时轨迹。具体机制见[版本固定的SciPy源码]('+source['public_versioned_source']+')。原日志只能定位调用区间，不能指认某个内部子程序。','',
        '## 唯一静态候选及其边界','',
        f"预先固定的两条蕴含规则匹配{a['implied_expected_rows']}条expected表达：同系数恒等{counts['identical_coefficients']}条，单坏动作由high蕴含{counts['single_bad_implication']}条。表示行数从{a['original_rows']}降至{a['represented_rows']}，减少{100*a['implied_expected_rows']/a['original_rows']:.2f}%。各配置和每条原行号/保留high的映射全部公开，不选择最佳分层。",'',
        '这是表达层面的分析：保留所有witness/high、policy loss和双半径；保留全部状态、2305参数、原输入/softmax/合法性与完整7680状态证书。没有把均值保护代替逐状态保护，也没有将单点Jacobian相关性当作全局约束恒等。原执行器的4825条输入仍原样不动。','',
        '|静态组件|原表达（MiB）|假设使用候选表达（MiB）|','|---|---:|---:|',
        f"|SciPy工作数组|{before['workspace']/2**20:.2f}|{after['workspace']/2**20:.2f}|",
        f"|增广稠密约束导数|{before['augmented_constraint_jacobian']/2**20:.2f}|{after['augmented_constraint_jacobian']/2**20:.2f}|",'',
        f"静态工作数组差{a['static_workspace_saved_bytes']/2**20:.2f}MiB，增广导数差{a['static_augmented_J_saved_bytes']/2**20:.2f}MiB。此为本地源码公式重算，未分配候选workspace或执行求解，不是实测峰值、速度收益或120秒完成证据。2305变量及其二次规模项仍存在。",'',
        '## 为何不直接实施','',
        '对单坏动作，high要求p_j不增，expected为R_j p_j；非负有限乘法单调，故expected的原行非负判断被保留high蕴含。九位置归约只有一个非零项，其余零项不改变该值。同系数规则直接使用相同原表达。这是原求解代理约束的可行域关系，不是完整Fraction/Decimal风险证书的替代。','',
        '两个坏动作即使regret相同，float64先乘再求和也不能任意变成先求和再乘；本轮给出high相同但expected变大的固定反例。乘法平台还使expected非增不能反向推出high非增，所以方向不能颠倒。半径下界、零读出和公共偏置反例继续否定任意减参数。','',
        '关键反例是：在同一1e-9标量阈值下，两条相同约束各违反0.75e-9时，原累计违反量1.5e-9不满足该子条件，合并后0.75e-9满足。数学可行域完全相同，停止子条件仍可不同。[SLSQP公开源码]('+source['public_versioned_source']+')的累计违反量和L1检验支持这一区分；这里只检查标量子条件，不声称实际求解已提前成功。','',
        '**因此，保持maxiter/ftol和最终证书不变，也不能把减行方案说成原有限数值算法的位级等价优化。** 可能的数值表示设计是前瞻性改变，需要单独说明准入边界；当前严格等价条件未完整满足，本轮不生成已准入设计，不修改执行入口或登记新试验。','',
        '## 日志、复核与当前决定','',
        f"独立重建12个已返回后端记录及第13个未返回记录，总观察区间{ledger['observed_backend_seconds']:.6f}秒。各次原4825×2306增广导数和2305变量保持；原模式/主迭代状态与耗时记录见backend_ledger.json。不将12次调用误写为12个主迭代。",'',
        f"数据无关代数/反例检查{c['checks']}项，独立全量复核{r['checks']}项通过；所有{r['all_relations_recomputed']}条候选映射独立重算。父{entry['parent_count']}项及外部绑定前后保持，源文件、checkpoint、原Z/Y/H/O及事件内核未改。研究网络/导数/solver/checkpoint读取、teacher查询、环境重放和训练均为0。",'',
        '当前结论是“数学表达存在冗余，原有限数值接口严格等价改进未准入”。真实提速、共享参数可行性和可靠纠错仍未知；本轮不把静态尺寸减小升级为Learning/Amortization/Closed-loop Benefit或RL独立必要性。旧已停止试验不重启、不补齐17单元，不增加预算、不改变成功标准。','',
        '后续若仍完善同一更新主线，应先明确并证成数值表示改变与原完整安全合同之间的接口，而不能继续以“原算法严格等价”为前提直接执行。没有这一依据就维持计算未完成，不开启新的RL路线或无界搜索。','',
        '**G8_original=false、G8_claims_closure=true；训练、40位置窗口、认证开发访问、V3与正式8C-5关闭。** 四项收益false；历史4N绑定例外照实保留，不宣称全部历史凭证一致。','',
        '只读验证：`python -m r20_6g_tsn.research.mainline_constraint_equivalence_audit_v1.finalize --verify`。','']
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    write('delivery_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=read(CONFIG)['output_bytes']
    print(dict(status=d['status'],checks=c['checks']+r['checks'],implied_expected_rows=a['implied_expected_rows'],
               represented_rows=a['represented_rows'],bindings=len(read(OUT/'delivery_manifest.json')['bindings'])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');main(p.parse_args().verify)
