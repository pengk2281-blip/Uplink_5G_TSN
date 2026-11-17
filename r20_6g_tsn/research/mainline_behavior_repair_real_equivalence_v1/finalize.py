import argparse
from .common import *


def main(verify_only=False):
    if verify_only:
        m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external'])
        print(dict(read_only=True,bindings=len(m['bindings']),mismatches=0,status=read(OUT/'decision.json')['status'],G8_original=False));return
    entry=read(OUT/'entry.json');verify(entry['bindings'],entry['external'])
    e=read(OUT/'execution.json');r=read(OUT/'review.json');cfg=read(CONFIG)
    assert e['passed'] and r['passed']
    for name in ('execution','review'):
        s=read(OUT/f'{name}_supervision.json');assert s['exit_code']==0 and not s['stop_reason']
    d=dict(status='ORIGINAL_FIRST_POINT_FULL_EQUIVALENCE_PASSED_SOLVER_NOT_RUN',
           cell=cfg['cell'],original_states=7680,fixed_original_parameter_points=1,
           full_rows=4825,full_columns=2305,primary_bytes_equal=True,independent_autograd_review_passed=True,
           shared_parameter_feasibility='UNKNOWN',reliable_correction_verified=False,
           full_solver_runtime_verified=False,stable_speedup_verified=False,solver_calls=0,research_updates=0,
           new_scientific_solver_trial_authorized=False,training_permission=False,window_permission=False,
           original_constructor_modified=False,old_trial_retry=False,old_No_Go_preserved=True,
           historical4N_binding_exception_preserved=True,G8_original=False,G8_claims_closure=True,
           Learning_Benefit=False,Amortization_Benefit=False,Closed_loop_Benefit=False,RL_independent_necessity=False,
           V3=False,Stage8C5_allowed=False)
    write('decision.json',d)
    lines=['# 原首边界：全量函数值与导数等价核对','',
           '**原首边界、原归一化Adam起点的全量等价核对通过；求解和真实纠错未执行。**','',
           '本轮只读使用原B4_seed42_cp0、7680条封存teacher记录，不新增场景、seed、步长或策略。函数值与完整4825×2305导数比较逐位一致，最大差0；参数未安装或发布。', '',
           '## 完整性与独立复核','',
           '全部特征、present、mask、标签、权重及canonical input_hash与原数组对应，三个原配置各2560条。精确G与Z/Y、delta_X/delta_U重算一致，原2996保护对及动作元数据保留。原参数、完整梯度、Adam提议、moments及第一batch/RNG计划与旧凭证核对。', '',
           '1459个非平局状态、4867个合法动作导数、1999条witness、1459条期望结构风险、1364条高风险概率及原损失/半径3行均完整保留。其余6221个合法域G全平局状态仅代数消除零风险求解行，没有删去证书覆盖范围。', '',
           '原128动作块的输入、输出、顺序和形状逐块哈希一致，最近点缓存没有重算，两个实现完整调用计数一致。Learner的policy/value、两套optimizer、梯度缓存、RNG和计数快照保持。独立复核没有调用主构造器，使用单动作自动求导重算全部合法导数，重新组成全部约束行；共享Torch内核已公开。', '',
           f"独立复核最大函数值差{max(v['max_value_absolute_error'] for v in r['method_comparisons'].values()):.3g}，最大导数差{max(v['max_Jacobian_absolute_error'] for v in r['method_comparisons'].values()):.3g}，沿用原1e-10/1e-8核对容忍；保存的新旧完整数组逐字节一致。独立数值容忍没有替代主等价的逐位要求。", '',
           '## 单次成本记录','',
           '|实现|完整函数值（秒）|完整导数组装（秒）|合法导数块数|','|---|---:|---:|---:|']
    for name,m in e['methods'].items():lines.append(f"|{name}|{m['value_seconds']:.6f}|{m['jacobian_seconds']:.6f}|{m['legal_derivative_blocks']}|")
    for name in ('execution','review'):
        s=read(OUT/f'{name}_supervision.json')
        lines += ['',f"{name}监督墙钟{s['seconds']:.3f}秒；每0.1秒采样的最大工作集{s['sampled_peak_working_set_bytes']/2**20:.2f}MiB。这不是连续监控的真实峰值；execution在同一进程按dense→stream执行，不能从该进程采样最大值分离两种实现的内存贡献。"]
    lines += ['',
            '这是一处原起点上的顺序测量，包含块哈希记录开销，没有随机化、重复或进程隔离。即使某个实现本次较快，也不能称为稳定提速。分块导数缓存上界2.41MiB，取代原230.92MiB全状态缓存；完整约束输出及SciPy工作区仍保留，当前未测量求解内核。', '',
            '## 结果意义与下一步边界','',
            '**已解除首边界/原起点上的接口等价阻断。** 该结论不能外推为所有参数点、其余17边界均已核对，也不能证明共享参数存在安全纠错解。优化的是同一VQ结构保护进入原RL更新接口的计算实现，不是新RL架构或独立方法收益。', '',
            '下一步可以准备一次单独冻结的有限求解审查方案：沿用完整原合同与旧120秒上限，完善值/导数/后端阶段记录，保留B4/B5/B6和原顺序，零自动重试。只有明确授权的新有界试验才执行；不得覆盖或续跑旧已停止试验，也不得因本轮通过放宽条件或开启训练窗口。', '',
            f"父凭证{entry['parent_count']}项绑定及外部依赖保持一致。保存的导数矩阵与函数向量仅供只读复核，不是可加载policy checkpoint。历史4N绑定例外及全部旧No-Go保留。", '',
            '**G8_original=false、G8_claims_closure=true；可靠纠错与闭环收益未知。** Learning/Amortization/Closed-loop Benefit及RL独立必要性仍为false，训练和40位置窗口关闭，无V3或正式8C-5。', '',
            '交付：execution.json、review.json、两个完整导数矩阵及值向量、constraint_layout.jsonl.gz、导数块输入/输出哈希、资源监督记录、decision.json及delivery_manifest.json。', '',
            '只读验证：`python -m r20_6g_tsn.research.mainline_behavior_repair_real_equivalence_v1.finalize --verify`。','']
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    write('delivery_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=cfg['output_bytes']
    print(dict(status=d['status'],bindings=len(read(OUT/'delivery_manifest.json')['bindings']),full_derivative_entries=4825*2305))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');main(p.parse_args().verify)
