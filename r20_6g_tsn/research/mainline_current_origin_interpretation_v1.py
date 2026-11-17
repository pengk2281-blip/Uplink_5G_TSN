"""Read-only attribution and cost report for the completed origin diagnosis."""
from pathlib import Path
from fractions import Fraction as F
from math import sqrt
from time import monotonic
import numpy as np
from .mainline_current_origin_chain_v1_2.common import ROOT,BASE,OUT as PARENT,PREP,FAILED,CELLS,read,sha,verify,write_at,seal

OUT=BASE/'artifacts/mainline_current_origin_interpretation_v1'

def main():
    if OUT.exists():raise FileExistsError('one additive read-only interpretation')
    begin=monotonic();m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    d=read(PARENT/'decision.json');review=read(PARENT/'review.json')
    assert d['coverage']==3 and review['passed']
    e=dict(bindings={**m['bindings'],(PARENT/'delivery_manifest.json').relative_to(ROOT).as_posix():sha(PARENT/'delivery_manifest.json'),
        Path(__file__).relative_to(ROOT).as_posix():sha(Path(__file__))},external=m['external'],
        stage='READ_ONLY_CURRENT_ORIGIN_INTERPRETATION',new_primary_forwards=0,new_autograd_calls=0,new_solver_calls=0,
        new_parameter_positions=0,original_acceptance_changed=False,training_permission=False)
    write_at(OUT,'entry.json',e);rows=[]
    forward_account=dict(primary_policy_batches=0,primary_policy_states=0,primary_value_batches=0,primary_value_states=0,
        review_policy_batches=0,review_policy_states=0,review_value_batches=0,review_value_states=0,
        method='primary recorded counters plus uninstrumented arrays_for loss call; review reconstructed from frozen completed control flow and batch lengths; not new execution')
    for cell in CELLS:
        r=read(PARENT/'cells'/f'{cell}.json');replay=read(PARENT/'origins'/cell/'replay/record.json')
        leaf=PARENT/'origins'/cell/r['path_attempted'][-1];record=read(leaf/'record.json');adopt=read(leaf/'adoption.json')
        with np.load(leaf/'origin.npz',allow_pickle=False) as z:before=z['theta_before'].copy();delta=z['Adam_delta'].copy()
        with np.load(leaf/'proposals'/f'{cell}.npz',allow_pickle=False) as z:after=z['stored_parameters'].copy()
        step2=sum(((F(float(a))-F(float(b)))**2 for a,b in zip(after,before)),F())
        adam2=sum((F(float(v))**2 for v in delta),F())
        with np.load(leaf/'source/bundles'/f'{cell}.npz',allow_pickle=False) as z:
            minibatch_states=len(z['ids'])+len(z['second'] if cell.startswith('B5_') else z['idx'])
            full_states=len(z['dx']);value_states=len(z['idx'])
        primary=r['counts']
        forward_account['primary_policy_batches']+=primary['policy_forward_batches']+2
        forward_account['primary_policy_states']+=primary['policy_forward_states']+minibatch_states
        forward_account['primary_value_batches']+=primary['value_forward_batches']
        forward_account['primary_value_states']+=primary['value_forward_states']
        checked=sum(a['cell']==cell for a in review['checks'])
        forward_account['review_policy_batches']+=2+8*checked
        forward_account['review_policy_states']+=minibatch_states+checked*(2*full_states+3*minibatch_states)
        if cell.startswith('B4_'):
            forward_account['review_value_batches']+=3*checked
            forward_account['review_value_states']+=3*checked*value_states
        f=record['finite'];assert (adam2/400<=step2<=adam2)==f['norm_safe']
        assert len(r['path_attempted'])==1 and not r['path_adopted'] and r['unexecuted_suffix']==15
        assert f['status']=='UNSAFE' and f['norm_safe'] and f['objectives_safe']
        assert not any(f['counts'][k] for k in ('greedy_regression','mask_errors','H_errors','last_errors','retry_errors','unresolved'))
        reason=[]
        if not f['norm_safe']:reason.append('原精确范数违规')
        if not f['objectives_safe']:reason.append('损失保护失败')
        for key,label in [('binary_expected_increase','关键期望风险增加'),('binary_high_increase','关键高风险概率增加'),
                          ('greedy_regression','贪心动作退化'),('H_errors','H保护违规'),('mask_errors','mask违规'),('unresolved','风险未决')]:
            if f['counts'][key]:reason.append(f"{label}{f['counts'][key]}条")
        rows.append(dict(cell=cell,stale_origin_rejected=r['stale_origin_rejected'],replay_counts=replay['finite']['counts'],
            replay_norm_safe=replay['finite']['norm_safe'],replay_objectives_safe=replay['finite']['objectives_safe'],
            path_attempted=len(r['path_attempted']),path_adopted=len(r['path_adopted']),unexecuted_suffix=r['unexecuted_suffix'],
            path_complete=r['path_complete'],path_first_or_terminal_status=f['status'],step_Adam_radius_ratio=sqrt(float(step2/adam2)),
            exact_step_squared=str(step2),exact_Adam_squared=str(adam2),path_counts=f['counts'],
            norm_safe=f['norm_safe'],objectives_safe=f['objectives_safe'],reasons=reason,
            final_fixed_target_pass=r['final_fixed_target_pass'],original_primary_counts=r['counts'],
            current_supervised_seconds=read(PARENT/'supervision'/f'{cell}.json')['seconds'],
            primary_seconds=r['seconds'],recovered_existing_certificates=r.get('recovered_existing_certificates',False),
            live_state_evidence='已执行验证与拒绝分支/异常栈证明' if r.get('actual_live_hash_after_inferred_from_verified_unsafe_rejection') else '完成时直接快照核对',
            adoption=adopt))
    write_at(OUT,'analysis.json',dict(rows=rows,forward_account=forward_account,independent_certificate_checks=len(review['checks']),
        independent_state_comparisons=sum(x['certificate']['states_verified'] for x in review['checks']),
        independent_policy_gradient_columns=2305*review['independent_gradient_checks'],
        new_independent_autograd_calls=review['new_independent_autograd_calls'],
        review_seconds=review['seconds'],pipeline_until_decision_seconds=d['seconds'],
        failed_v1_B4_supervised_seconds=read(FAILED/'supervision/B4_seed7_cp3.json')['seconds'],
        failed_v1_1_recovery_supervised_seconds=read(BASE/'artifacts/mainline_current_origin_chain_v1_1/supervision/B4_seed7_cp3.json')['seconds'],
        preflight_checks=read(PREP/'decision.json')['checks']))
    lines=['# 当前基准传递修复与直线路径停止原因','',
        '**当前基准绑定保护已通过合成正反例和三点真实旧基准拒绝检验；直线分段仍未得到连续安全纠错见证。**','',
        '|边界|首段位移/当前Adam半径|精确范数/损失|关键期望风险增加|高风险概率增加|已采用/预定|',
        '|---|---:|---|---:|---:|---:|']
    for r in rows:
        c=r['path_counts'];lines.append(f"|{r['cell']}|{r['step_Adam_radius_ratio']:.9f}|{r['norm_safe']}/{r['objectives_safe']}|{c['binary_expected_increase']}|{c['binary_high_increase']}|{r['path_adopted']}/16|")
    lines+=['',
        '三条路径均按原计划独立启动。首个不安全段未采用，后15段各未执行；这是安全判定后的路径停止，不是迭代、评价或时间预算停止。不能把已覆盖三个边界说成已执行48段，也不能通过越过失败段来宣称连续安全。','',
        '每个首段均满足原精确上下范数、政策/B4价值损失保护，且贪心退化、H/mask/最后机会/重传违规及未决为零。关键状态概率风险增加已由实际权重的精确有理数及理想softmax区间计算独立确认。总体损失下降与原错误集合的总风险改善不能替代逐状态保护。','',
        '旧扩大域末点只作假设性当前父状态，三个最小位移候选相对它均被重新认证为UNSAFE；旧初始token全部拒绝。原发布事务本来已有父快照检查，本轮没有发现或宣称真实错误提交；新增适配层加强了纯证书输入的当前基准绑定。','',
        '20项预检包含过期代次、参数/矩状态/缓存/证书变化、重复采用、失败回滚及追加归档与结束状态保护。真实三点没有已采用段，故真实多段矩状态连续传递仍未验证；该部分目前只获合成正反例支持。冻结批次与教师反复使用，不冒充实际训练窗口或环境轨迹。','',
        '首版B4证书后的归档失败与v1.1只读恢复缺失结束日志均封存。B4既有参数、概率、梯度、矩状态和证书直接复用，没有重跑研究计算；本版独立复核重新计算原有位置上的梯度、网络和完整风险。B4未变状态基于执行验证及拒绝分支证明，与其他两点完成时直接观测明确区分。','',
        f"本轮独立复核{len(review['checks'])}份完整证书、{sum(x['certificate']['states_verified'] for x in review['checks'])}条状态比较及{2305*review['independent_gradient_checks']}列政策梯度；新增独立autograd {review['new_independent_autograd_calls']}次，耗时{review['seconds']:.3f}秒。修复版执行到决定{d['seconds']:.3f}秒。研究点记录计数与读取原批次时未受计数器覆盖的两次损失前向分别核算；复核前向按封存代码已完成控制流和批次长度重建，明确区别于直接仪表计数。",'',
        f"主诊断政策前向合计{forward_account['primary_policy_batches']}批/{forward_account['primary_policy_states']}状态，价值前向{forward_account['primary_value_batches']}批/{forward_account['primary_value_states']}状态；独立复核政策前向{forward_account['review_policy_batches']}批/{forward_account['review_policy_states']}状态，价值前向{forward_account['review_value_batches']}批/{forward_account['review_value_states']}状态。这些包含首版B4既有计算一次，不因两次只读恢复而重复计入；合成预检单列不混入真实点。",'',
        '**下一步应逐步求解当前安全域中的方向，不能继续机械切分原末点或仅增加迭代预算。** 先将现有联合约束构造器接到当前快照适配层：风险、损失、梯度、Adam提议和矩状态均源于同一代次。中间安全进展与最终累计纠错分开前瞻登记；每个原始保护由当前基准独立认证。先验证一个完整有限步纠错见证及相邻矩状态传递，再覆盖另外两点，最后新登记全18。','',
        '本轮负结果只排除预定16等分直线路径，不证明其他安全路径无解，不证明最短步数或充分预算。原六点正式3/6，全18/G8未通过，训练、实际提交、模型保存及新教师查询保持关闭。','']
    (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    write_at(OUT,'decision.json',dict(status='CURRENT_ORIGIN_READ_ONLY_ATTRIBUTION_CLOSED',coverage=3,
        completed_paths=sum(r['path_complete'] for r in rows),original_acceptance_changed=False,
        new_forwards=0,new_autograd_calls=0,new_solver_calls=0,seconds=monotonic()-begin))
    verify(e['bindings'],e['external']);seal(OUT,e);print(read(OUT/'decision.json'),flush=True)

if __name__=='__main__':main()
