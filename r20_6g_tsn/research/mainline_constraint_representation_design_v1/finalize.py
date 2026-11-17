import argparse
from .common import *


def main(verify_only=False):
    if verify_only:
        manifest = read(OUT/'delivery_manifest.json'); verify(manifest['bindings'], manifest['external'])
        print(dict(read_only=True, bindings=len(manifest['bindings']), mismatches=0, status=read(OUT/'decision.json')['status']))
        return
    entry = read(OUT/'entry.json'); verify(entry['bindings'], entry['external'])
    primary = read(OUT/'primary_manifest.json'); verify(primary['bindings'], primary['external'])
    c = read(OUT/'checks.json'); r = read(OUT/'review.json'); cfg = read(CONFIG)
    assert c['passed'] and r['passed'] and all(value == 0 for value in c['operations'].values())
    assert not (OUT/'checks_failure.json').exists() and not (OUT/'review_failure.json').exists()
    d = dict(status='PROSPECTIVE_REPRESENTATION_DESIGN_CHECKED_IMPLEMENTATION_PREFLIGHT_PENDING',
             design_only=True, design_ready_for_implementation_preflight=True, actual_runtime_adapter_implemented=False,
             same_full_behavior_contract_required=True, original_actual_storage_certificate_unchanged=True,
             additional_full_proxy_nonnegative_gate=True, SLSQP_finite_trace_equivalence_claim=False,
             numerical_path_change_disclosed=True, reference_original_rows=4825, reference_represented_rows=4300,
             reference_omitted_rows=525, other_cell_row_counts='UNKNOWN', solver_calls=0,
             research_model_forward_calls=0, research_derivative_calls=0, checkpoint_reads=0,
             new_finite_trial_authorized=False, old_trials_resumed=False, runtime_speedup='UNKNOWN',
             global_feasibility='UNKNOWN', reliable_correction_verified=False,
             training_permission=False, window_permission=False, G8_original=False, G8_claims_closure=True,
             Learning_Benefit=False, Amortization_Benefit=False, Closed_loop_Benefit=False, RL_independent_necessity=False,
             V3=False, Stage8C5_allowed=False, historical4N_binding_exception_preserved=True)
    write('decision.json', d)
    lines = ['# 同一完整行为合同下的前瞻性约束表示设计', '',
        '**设计检查及独立复核完成，可进入实现预检。真实求解入口尚未接入，未运行新研究试验。**', '',
        '研究目的仍是让原6G-TSN的VQ/H/O指导，经原RL有限更新可靠纠错并保持正确行为。此前120秒停止、0/18完整证书和全部No-Go保留。本轮仅完善这条更新主线，不更换RL架构、loss、reward、critic或场景。', '',
        '## 核心设计', '',
        '只采用一条已验证蕴含：同一critical状态仅一个正regret动作，且原high行存在时，保留high可保护expected。首边界525条关系重建一致，求解器表示可从4825变为4300行；其他边界必须独立建立并绑定原基线、输入和完整布局。不能把首边界的数量/映射推广到其余17个边界。', '',
        '全部7680状态、2305参数及完整原值/导数仍计算。保留全部witness、high、原policy loss与双半径；表示数组只能复制原行。该设计明确允许同版本SLSQP的数值轨迹及停止过程改变，不再宣称原有限算法位级等价。数学蕴含不保证相同迭代数、收敛、运行速度或成功率。', '',
        '只有正常成功返回的唯一最终候选进入完整验证。原全部代理约束有限且逐行非负；随后在实际存储参数上运行原7680状态证书，保持全状态greedy、critical理想/二进制风险、H/action/重传/最后机会、原损失及实际位移保护。SAFE_NO_PROGRESS、UNSAFE、UNRESOLVED及覆盖缺失全部拒绝，再由原独立数值复核重新计算。额外完整代理行门槛只收紧此次表示接口，不替换原完整证书或旧验收结果。', '',
        '有限试验仍禁止live发布、训练更新与checkpoint保存；完整payload事务拒绝/快照继续要求。正常拒绝不尝试替代步长或第二次求解；异常/资源/超时按原规则停止。强制终止后未知的live内存状态仍必须公开，不将文件哈希替代内存证据。', '',
        '## 检查证据', '',
        f"数据无关主检查{c['checks']}项、独立复核{r['checks']}项通过，共{c['checks']+r['checks']}项。独立实现不导入主规格/fixture，核对保存的合成结果；包括{r['proxy_cases']}组完整代理门槛和{r['certificate_routes']}组证书/复核路由，以及{r['scalar_probability_pairs']}组实数与float64单动作蕴含比较。所有父525关系、原行号/配置及保留行独立重建一致。", '',
        '覆盖阈值等号、非critical、多坏动作、原数组不变、全部参数列、跨边界/输入/布局损坏、负零、非有限值及被省略行异常。固定反例再次说明：expected不能反向推出high；多坏动作浮点归约不可随意合并；相同可行域也可能改变累计违反量停止子条件。', '',
        '本轮无研究网络前向/导数、solver、checkpoint语义读取、teacher查询、环境重放及训练。只读使用父审查的派生约束描述及封存哈希，不再次生成teacher数据。主检查原始结果先独立封存，再复核；原方法、执行器、source/config及所有父凭证未改。历史4N绑定差异仍公开保留，不宣称全部历史封存一致。', '',
        '## 未解决的问题与下一步', '',
        '当前结论是“同一安全合同下允许明确披露的前瞻性数值表示设计”，不是“已可靠纠错”或“真实提速”。原2305变量二次项仍在；完整J及表示副本共存，总峰值甚至可能不降。此前静态后端工作数组少27.74MiB只能用于预算估计，不能作为运行结果。', '',
        '下一步仅实现独立表示适配器并做无研究数据预检：核对原完整values/J、精确切片、缓存/计数、追加式计时、完整最终代理门槛、shadow/原证书与事务拒绝。预检通过后，才可另行登记一次原18边界有界验证；不恢复旧目录。没有通过前置则停止，不换算法、不增预算。', '',
        '未来设置仍直接读取原trial配置：120秒solver、300秒cell、5400秒执行/复核，maxiter20、ftol1e-9、64参数点、24导数、2GiB工作集及256MiB输出；每边界一次、重试0。指导作用能否从有限更新到实际动作纠错贯通，仍须未来证书及行为结果回答。', '',
        '**G8_original=false、G8_claims_closure=true；四项收益false，训练、40位置窗口、认证开发访问、V3与正式8C-5关闭。** 设计检查不认证第三项独立创新。', '',
        '完整范围见MAINLINE_CONSTRAINT_REPRESENTATION_DESIGN_V1_PROTOCOL.md；只读封存核对入口为 python -m r20_6g_tsn.research.mainline_constraint_representation_design_v1.finalize --verify。', '']
    with (OUT/'RESULTS.md').open('x', encoding='utf-8') as f: f.write('\n'.join(lines))
    files = sorted(p for p in OUT.rglob('*') if p.is_file())
    write('delivery_manifest.json', dict(bindings={**entry['bindings'], **{p.relative_to(ROOT).as_posix(): sha(p) for p in files}},
                                          external=entry['external'], navigation_excluded='CURRENT_DELIVERY.md'))
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) <= cfg['output_bytes']
    print(dict(status=d['status'], checks=c['checks']+r['checks'], bindings=len(read(OUT/'delivery_manifest.json')['bindings']),
               solver_calls=0, reliable_correction_verified=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--verify', action='store_true'); main(parser.parse_args().verify)
