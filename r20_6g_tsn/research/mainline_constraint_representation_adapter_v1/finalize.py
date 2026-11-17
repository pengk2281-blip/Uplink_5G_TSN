import argparse
from .common import *


def main(verify_only=False):
    if verify_only:
        m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external'])
        print(dict(read_only=True,bindings=len(m['bindings']),mismatches=0,status=read(OUT/'decision.json')['status']));return
    entry=read(OUT/'entry.json');primary=read(OUT/'primary_manifest.json');verify(primary['bindings'],primary['external'])
    a=read(OUT/'implementation_checks.json');r=read(OUT/'independent_review.json');cfg=read(PLAN)
    assert a['passed'] and r['passed'] and not RUN.exists()
    assert not (OUT/'implementation_failure.json').exists() and not (OUT/'review_failure.json').exists()
    for key in ('research_solver_calls','research_checkpoint_reads','research_parameter_points','research_updates',
                'actual_original_research_worker_calls','actual_original_numeric_review_calls','real_compiled_backend_calls',
                'environment_replays','new_teacher_queries','held_out_semantic_reads','live_publications','optimizer_steps','checkpoint_saves'):
        assert a[key]==0
    d=dict(status='REPRESENTATION_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_EXECUTED',
       adapter_implemented=True,synthetic_preflight_passed=True,numerical_path_change_disclosed=True,
       raw_solver_and_proposal_gate_separate=True,full_original_values_J_and_actual_storage_certificate_preserved=True,
       original_sources_changed=False,new_finite_trial_authorized=False,research_execute_entry_provided=False,
       old_trials_resumed=False,research_solver_calls=0,research_checkpoint_reads=0,research_updates=0,
       real_finite_certificate='UNKNOWN',runtime_speedup='UNKNOWN',global_feasibility='UNKNOWN',reliable_correction_verified=False,
       training_permission=False,window_permission=False,G8_original=False,G8_claims_closure=True,
       Learning_Benefit=False,Amortization_Benefit=False,Closed_loop_Benefit=False,RL_independent_necessity=False,
       V3=False,Stage8C5_allowed=False,historical4N_binding_exception_preserved=True)
    write_at(OUT,'decision.json',d)
    groups=[(c['variant'],c['head'],c['plan']['original_rows'],c['plan']['represented_rows'],len(c['plan']['relations'])) for c in a['cases']]
    lines=['# 原VQ结构引导更新：约束表示适配器实现与预检','',
       '**独立适配器已实现，数据无关预检及独立复核通过；研究求解尚未执行。**','',
       '本轮落实既有同一安全合同的前瞻性表示设计。目标仍是原6G-TSN/VQ/H/O指导原RL的有限更新可靠纠错；原teacher、原CE/PPO、BC/B6、loss/reward/critic及事件模型不改。旧120秒停止0/18证书保留，不恢复或补齐。','',
       '## 实现与关键保护','',
       '新增RepresentationConstructor调用冻结TimedConstructor/StreamedConstructor计算全部原函数值/Jacobian，求解器只接收固定保留行副本。原全部状态、2305参数、合法动作块/归约、present池化、policy损失及双半径保留。仅对同critical状态唯一正regret且原high存在的expected采用蕴含；映射逐边界建立，绑定原输入/基线/科学设置与来源，不复用首边界525行列表。','',
       '原函数值/J在固定合成点逐位一致，行切片和全部参数列逐位一致。副本不别名完整数组，最新点缓存验证原数组与投影内容；基线、batch、metadata、cell或映射改变会拒绝。SLSQP目标、原起点、梯度、版本/设置不覆盖；表示行数改变可能影响迭代/停止，不称原有限算法位级等价。','',
       '原worker源文件冻结，通过独立context接入完整代理筛查。正常solver唯一最终x在原完整values逐行有限且非负时才能进入原候选分支。分别保存raw_solver与proposal_branch_gate；完整筛查拒绝不伪装成原solver不收敛，也不换x/步长或再次求解。所有候选仍需原实际存储参数证书及独立数值复核。额外screen向量只用于复核，不是checkpoint。','',
       '原certificate函数在调用前核对基线、最终实际存储参数及完整筛查；实际风险/greedy/H/原损失/位移门槛不变。原事务只允许certified=false，阻断live发布、Learner.update、Adam.step、torch.save，context退出恢复全局引用。追加式观察及异常pending计数口径继承。','',
       '## 检查证据','',
       f"主预检{a['checks']}项、独立复核{r['checks']}项，共{a['checks']+r['checks']}项通过。主预检六组B4/B5/B6×零/非零读出，每组65固定合成状态、两个固定点；独立fixture为4状态、不同数组，以独立图自动求导核对全部完整约束导数，最大绝对差{r['maximum_independent_J_error']:.6g}。导数比较沿用1e-10/1e-8；实际完整代理门槛仍严格>=0，不使用该容忍。",'',
       '|固定合成方法|读出|原完整行|表示行|省略expected|','|---|---|---:|---:|---:|',
       *[f'|{v}|{head}|{m}|{n}|{k}|' for v,head,m,n,k in groups],'',
       '上述数量只属于预先固定的合成例，不是18个研究边界的结果。主检查证明同输入上的完整函数值/J、精确切片和原缓存计数一致，fake optimizer/backend只检查调用、打包及控制流程，没有执行真实求解。','',
       '正常不收敛、受控完整筛查通过/拒绝、被省略行异常和后端异常五分支通过。独立重建所有追加式状态/事件；正常/异常退出的完整live payload保持、全局引用恢复。成功分支调用原certificate真实计算4状态，但明确拒绝把4状态结果当作7680状态证书。受控最终代理向量只是分支覆盖，不是实际可行点证据。','',
       '精确平局反例再次说明：witness margin为0时，deadline平局规则仍可能选坏动作，完整实际行为证书不能省略。原合成120秒监督证据继承而未重复长等待；本轮没有验证真实终止后的内存回退，未知状态限制继续保留。','',
       '本轮研究solver/backend/checkpoint读取/参数点/更新、teacher查询、环境重放及认证语义访问均0；原实际研究worker与原完整数值reviewer未调用。主结果先封存，独立fixture/行布局/图及全量日志复核再执行，父源码及绑定保持。历史4N差异仍公开保留。','',
       '## 当前意义及下一步','',
       '当前解除的是“表示适配器尚未实现/预检”的前置阻断。实际共享参数可行性、120秒内完成、可靠纠错、速度/总内存收益均未知；静态少行和合成成功不能升级为Learning/Amortization/Closed-loop Benefit或RL独立必要性。','',
       '下一步应为本适配器单独准备并登记一次有界真实验证，绑定原18边界与完整screen/证书独立复核。不得恢复旧停止目录或跳过新增完整代理复核。真实参数仍直接读取原trial配置：120秒solver、300秒cell、5400秒总执行/复核、maxiter20/ftol1e-9、64参数点/24导数、2GiB/256MiB；每边界一次、重试0。异常/资源/超时停止，不追加预算或替换算法。','',
       '**G8_original=false、G8_claims_closure=true；四项收益false；训练、40位置窗口、认证开发访问、V3与正式8C-5关闭。** 预检通过不证明指导作用链已完整打通，也不认证新增创新。','',
       '协议：MAINLINE_CONSTRAINT_REPRESENTATION_ADAPTER_V1_PROTOCOL.md。只读核对：python -m r20_6g_tsn.research.mainline_constraint_representation_adapter_v1.finalize --verify。','']
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    write_at(OUT,'delivery_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
                                              external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=cfg['preflight_output_bytes']
    print(dict(status=d['status'],checks=a['checks']+r['checks'],bindings=len(read(OUT/'delivery_manifest.json')['bindings'])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');main(p.parse_args().verify)
