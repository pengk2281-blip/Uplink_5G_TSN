import argparse
from .common import ROOT,OUT,read,write,verify,sha


def main(verify_only=False):
    if verify_only:
        manifest=read(OUT/'delivery_manifest.json');verify(manifest['bindings'],manifest['external'])
        print(dict(read_only=True,bindings=len(manifest['bindings']),mismatches=0,
                   status=read(OUT/'decision.json')['status'],training_permission=False,G8_original=False));return
    entry=read(OUT/'entry.json');verify(entry['bindings'],entry['external'])
    a=read(OUT/'implementation_checks.json');r=read(OUT/'review.json')
    assert a['passed'] and r['passed']
    status='STREAMED_ASSEMBLY_IMPLEMENTED_SYNTHETIC_EQUIVALENCE_PASSED_REAL_BINDING_UNVERIFIED'
    decision=dict(status=status,implementation_checks=a['checks'],independent_checks=r['checks'],
                  bitwise_dense_streamed_equal_on_fixed_fixtures=True,
                  max_independent_autograd_absolute_error=r['max_independent_autograd_absolute_error'],
                  original_constructor_modified=False,original_method_modified=False,
                  real_state_equivalence_verified=False,runtime_speedup_verified=False,
                  shared_parameter_feasibility='UNKNOWN',reliable_correction_verified=False,
                  solver_calls=0,research_parameter_points=0,research_updates=0,
                  real_checkpoint_reads=0,new_teacher_queries=0,held_out_semantic_reads=0,
                  old_trial_retry=False,new_scientific_trial_authorized=False,
                  historical4N_binding_exception_preserved=True,old_No_Go_preserved=True,
                  G8_original=False,G8_claims_closure=True,training_permission=False,window_permission=False,
                  Learning_Benefit=False,Amortization_Benefit=False,Closed_loop_Benefit=False,
                  RL_independent_necessity=False,V3=False,Stage8C5_allowed=False)
    write('decision.json',decision)
    lines=['# 完整约束导数的等价分块实现','',
           '**分块组装已实现，固定无研究数据检查与独立复核通过；真实纠错仍未验证。**','',
           '本轮落实上一轮的唯一存储优化建议，未新增RL架构、loss、reward或研究场景。原Learner、旧构造器、事务适配及最终证书保持封存，新适配器仅覆盖约束Jacobian的中间存储。', '',
           '## 实现与检查结果','',
           f"无研究数据实现检查{a['checks']}项通过，独立复核{r['checks']}项通过。B4/B5/B6均覆盖零/非零读出及每组两处固定检查点，共12处合成检查点；不作为研究参数探针。原2305参数及全部原约束行保留。", '',
           f"新旧完整函数值与Jacobian在主检查中逐位一致，最大绝对差{a['max_dense_streamed_absolute_error']:.3g}。原128合法动作块的调用输入、顺序、形状也逐位一致，覆盖状态跨块与最后不足一块。独立重建函数/约束后autograd最大误差{r['max_independent_autograd_absolute_error']:.3g}，沿用原1e-10/1e-8核对容忍。", '',
           '检查覆盖mask孔洞、present但非法候选、单候选、G全平局、多最优teacher标签及critical分层。原最近点缓存、调用计数与截止门禁继承；数据无关的限额/过期异常未改变Learner快照。求解、checkpoint读取和更新入口在检查中拦截，无实际调用。', '',
           '|方法/读出检查状态|非平局状态|合法导数行|完整约束行|块长度|跨块状态次数|',
           '|---|---:|---:|---:|---|---:|']
    for case in a['cases']:
        obs=case['points'][0]['observation']
        lines.append(f"|{case['variant']}/{case['head']}|{case['active']}|{case['legal_actions']}|{case['constraints']}|{obs['block_sizes']}|{obs['state_boundary_crossings']}|")
    lines+=['',
            '## 成本改善能说明什么','',
            '原全状态×9动作×2305参数缓存已由当前合法动作块及当前状态9行代替。计算导数时严格复用原128动作块；每个状态完成后保留9位置的原NumPy归约表达式，直接写入全部原约束行。没有因非法输出不存导数而删除其present聚合贡献。', '',
            '在旧首边界的形状上，导数行缓存静态尺寸由230.92MiB降至不超过2.41MiB；约228.51MiB是该缓存的可取消量。此上界不含解析导数函数内部激活/临时张量、完整约束输出及SciPy工作数组。本轮没有在旧首边界实际运行，不能报告真实峰值内存下降或求解提速。', '',
            '完整4825×2305约束输出和SciPy稠密工作区仍须保留。因此即使存储优化成立，120秒超时也可能继续发生；原停止原因及未知的内部耗时归因不变。', '',
            '## 对既定主线的意义与下一步','',
            '该实现改善的是“VQ结构保护怎样进入原RL更新接口”的计算表达，保持原指导目标及保护语义。工程等价不等于指导已产生可靠纠错，也不是第三项独立方法收益；BC/B6对照继续保留。', '',
            '**下一步应先核对原首边界的一次只读函数值/导数等价性。** 仍不调用solver、不更新、不重放环境；要在原参数、原Adam起点、原7680状态与完整损失上核对数值、行顺序及原输入绑定，再判断新的有限试验前置条件。该真实数据核对未在本轮执行，也不是恢复旧试验的许可。', '',
            f"本轮开始与结束核对父凭证{entry['parent_count']}项绑定及外部依赖一致。历史4N绑定例外保留；新结果单独封存，不覆写旧120秒停止记录。", '',
            '**G8_original=false、G8_claims_closure=true；训练及40位置窗口关闭。** 共享参数可行性、实际纠错与闭环收益继续未知，Learning/Amortization/Closed-loop Benefit及RL独立必要性仍为false，无V3或正式8C-5。', '',
            '交付：独立分块适配器、冻结配置/协议、implementation_checks.json、review.json、decision.json、entry.json及delivery_manifest.json。', '',
            '只读验证：`python -m r20_6g_tsn.research.mainline_behavior_repair_stream_v1.finalize --verify`。','']
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    write('delivery_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
                                      external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=2097152
    print(dict(status=status,checks=a['checks']+r['checks'],bindings=len(read(OUT/'delivery_manifest.json')['bindings'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true')
    main(parser.parse_args().verify)
