"""Combine audited numerical, issued-provenance, API and full-hash evidence."""
from pathlib import Path
from time import monotonic
from .mainline_continuous_correction_trial_v1.common import ROOT,BASE,read,sha,verify,write_at,seal
OUT=BASE/'artifacts/mainline_continuous_correction_close_v1'
NUMERIC=BASE/'artifacts/mainline_continuous_correction_trial_v1'
INTERPRET=BASE/'artifacts/mainline_continuous_correction_interpretation_v1'
REPLAY=BASE/'artifacts/mainline_fast_current_origin_replay_v1'
FAST=BASE/'artifacts/mainline_fast_current_origin_controls_v1'
API=BASE/'artifacts/mainline_continuous_issued_adapter_controls_v1'
GUARD=BASE/'artifacts/mainline_continuous_proof_guard_controls_v1'
STATS=BASE/'artifacts/mainline_fast_current_origin_replay_control_v1/validation_cost.json'

def main():
    if OUT.exists():raise FileExistsError('one additive continuous correction closure')
    begin=monotonic();bindings={};external={}
    for out in [NUMERIC,INTERPRET,REPLAY,FAST,API,GUARD]:
        p=out/'delivery_manifest.json';m=read(p)
        for key in bindings.keys()&m['bindings'].keys():assert bindings[key]==m['bindings'][key]
        bindings.update(m['bindings']);key=p.relative_to(ROOT).as_posix();actual=sha(p)
        if key in bindings:assert bindings[key]==actual
        bindings[key]=actual
        for key in external.keys()&m['external'].keys():assert external[key]==m['external'][key]
        external.update(m['external'])
    bindings[STATS.relative_to(ROOT).as_posix()]=sha(STATS)
    bindings[Path(__file__).relative_to(ROOT).as_posix()]=sha(Path(__file__))
    verify(bindings,external)
    e=dict(bindings=bindings,external=external,read_only_closure=True,new_solver_calls=0,new_forwards=0,new_autograd_calls=0,
        original_acceptance_changed=False,training_permission=False)
    write_at(OUT,'entry.json',e)
    numeric=read(NUMERIC/'decision.json');review=read(NUMERIC/'review.json');replay=read(REPLAY/'decision.json');rr=read(REPLAY/'review.json')
    assert numeric['coverage']==3 and review['passed'] and rr['passed'] and replay['coverage']==3
    assert numeric['adopted_steps']==replay['adopted_steps'] and numeric['finite_step_shadow_corrections']==replay['source_successful_chains']
    assert all(a['repacked_proof_rejected'] and a['finite_certificate_equal_to_independently_reviewed_source'] for a in rr['checks'])
    for out in [FAST,API,GUARD]:assert read(out/'decision.json')['passed']
    rows=read(INTERPRET/'analysis.json')['rows'];benchmark=read(FAST/'hash_benchmark.json');stats=read(STATS)
    write_at(OUT,'evidence.json',dict(numeric=numeric,independent_review=review,guarded_replay=replay,
        hash_benchmark=benchmark,full_hash_validation=stats,case_rows=rows,
        preflights={out.name:read(out/'decision.json') for out in [FAST,API,GUARD]}))
    total_states=7680*(len(review['checks'])+len(review['cumulative_checks']))
    lines=['# 连续安全纠错功能修复与验证交付','',
        f"**当前基准、联合求解、完整证书、参数/Adam矩状态采用及下一步重求解已接通。本轮三个困难点的有限步影子累计纠错见证为{numeric['finite_step_shadow_corrections']}/3；全部{numeric['adopted_steps']}段及3个累计末点独立复核通过，修复签发来源后的已有候选重认证结果相同。**",'',
        '|边界|获准步骤|共享迭代|参数/完整J评价|累计纠正原错误|原单步总范数|','|---|---:|---:|---|---:|---|']
    for row in rows:
        c=row['counts'];cf=row['cumulative'];lines.append(f"|{row['cell']}|{row['adopted_steps']}|{c['continuous_iterations']}|{c['parameter_evaluations']}/{c['jacobian_evaluations']}|{cf['counts']['corrected'] if cf else 0}|{'通过' if cf and cf['norm_safe'] else '未通过'}|")
    lines+=['',
        '**数学路径修复：** 每步在当前参数、风险、损失及当前Adam范围内重新求解。中间步允许原完整证书的安全进展，优化同一固定纠错目标的最小得分间隔；终点仍要求原正间隔、实际纠错和所有累计非范数保护。没有将原末点机械切段、复用旧风险基准、重开每步200预算或裁剪末点。','',
        '**传递漏洞修复：** 合成反例确认，原接口接受错候选与合格证书重新封装并重算摘要。新增签发对象绑定，只允许当前实例现场签发且内容/摘要未变的对象采用。9项正反例和6项公共接口检查通过；所有真实已有候选在修复接口上重新完整认证并复放，重封装同内容对象逐一拒绝，不重跑SLSQP、不产生新候选。','',
        '**完整校验性能修复：** 旧Python递归完整基准检查在重复回调中的成本值得注意，B4未细分步骤独占约1288.403秒，原生求解约154.138秒；此差异不单独证明全部耗时归因。新接口完整处理所有当前包字段与字节，原生marshal2后SHA256，保留旧token、初次旧完整hash、快照、父链、代次、签发来源及输入引用一致性，未缓存当前校验或少查字段。14项检查和两步公共接口测试通过。','',
        f"合成7680×243浮点元数据包的旧/新完整哈希耗时中位数为{benchmark['median_legacy']:.3f}/{benchmark['median_native']:.3f}秒。该比值只属于哈希子任务，不声明实际联合求解已提速该倍数。真实重认证共执行完整新基准校验{stats['fast_packet_calls']}次，累计处理{stats['fast_packet_bytes']}字节，旧完整校验调用{stats['legacy_packet_calls']}次，另有每个实例初次创建旧基准哈希{stats['origins']}次；已认证数值证书、参数、概率及矩状态不变。",'',
        f"独立复核覆盖{total_states}条逐状态比较；每个步骤全部2305政策梯度列及目标行全部列另核对，Adam方程独立NumPy验证，相邻参数及矩状态逐位相同。主试验全状态风险使用独立实现；后续新接口重认证与已独立审定证书逐项等价核对，不能冒充另一套新的风险实现。所有新增前向、autograd、Adam预测及影子采用已分别计数。",'',
        '**结论边界：** 三个链的每一步均符合当前原精确范数、风险、实际动作和政策/B4价值损失保护，累计各纠正1处原错误。总位移均超原单步上限，累计原证书仍因范数判UNSAFE；不覆盖或改判旧记录。原六点单步正式3/6、原18/G8未通过保持；这些是固定原批次、教师、oldlogp下的有限参数路径，不是实际训练窗口、环境轨迹或闭环可靠性证明。未执行训练、实际提交、模型保存或新教师查询。','',
        '**下一步：** 先使用新签发公共接口和完整原生基准校验，前瞻登记一次全18的有限步累计验证，分别评价逐段安全和累计纠错，预算按本轮分阶段消耗设置并记录停止。不得将旧12点与本三点拼接为全18通过。全18闭合后，再设计真正推进批次/环境的训练窗口及独立闭环评价。当前186次是第三点本轮观测成本，不是全18充分上限或最短纠错成本。','',
        '公共求解入口：research/mainline_continuous_issued_adapter_v1/adapter.py的solve_and_advance；当前源实例建议使用research/mainline_fast_current_origin_v1/origin.py的FastIssuedOrigin。调用者必须维护同一复制体会话、共享计数和一条监督时钟；累计终点认证仍独立执行。','']
    (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    write_at(OUT,'decision.json',dict(status='CONTINUOUS_SAFE_CORRECTION_FEATURE_DIAGNOSTIC_CLOSED',coverage=3,
        finite_step_shadow_corrections=numeric['finite_step_shadow_corrections'],independently_reviewed_steps=len(review['checks']),
        guarded_reissued_steps=replay['checks'],original_single_step_acceptance_changed=False,original18_revalidated=False,
        training_permission=False,new_closure_solver_calls=0,new_closure_forwards=0,seconds=monotonic()-begin))
    verify(e['bindings'],e['external']);seal(OUT,e);print(read(OUT/'decision.json'),flush=True)

if __name__=='__main__':main()
