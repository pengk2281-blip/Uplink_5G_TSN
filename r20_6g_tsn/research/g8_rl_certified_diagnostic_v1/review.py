"""Independently verify gate certificates; never train after admission fails."""
from pathlib import Path
from fractions import Fraction as F
from time import monotonic,time
import math
from ..g8_rl_real_interface_v1.common import BASE,ROOT,read,write,sha
from ..g8_rl_frontier_v1 import exact
from ..g8_public_contract_rule_v1.run import rational

OUT=BASE/'artifacts/g8_rl_certified_diagnostic_v1'
REPORT=BASE/'docs/G8_RL_CERTIFIED_DIAGNOSTIC_FINDINGS_20261015.md'


def policy(rows):return {int(n):[(a,F(w)) for a,w in aa] for n,aa in rows.items()}


def main():
    assert not (OUT/'review.json').exists() and not REPORT.exists()
    started=monotonic();parent=OUT/'gate_manifest.json';bindings=dict(read(parent)['bindings'])
    for n,h in bindings.items():assert sha(ROOT/n)==h
    d=read(OUT/'decision.json');assert not d['admitted'] and d['optimizer_updates']==d['sampled_paths']==0
    # Conservative accounting also charges elapsed time since the gate ended.
    def charged():return d['charged_seconds']+max(0,time()-(OUT/'decision.json').stat().st_mtime)
    assert charged()<590
    passes=0;edge_checks=0;answers=[]
    def charge():
        nonlocal passes
        assert d['full_graph_propagations']+passes<540 and charged()<590
        passes+=1
    for k in (1,2):
        a=read(OUT/f'graph{k}_gate.json');g=exact.load(ROOT/a['graph_path'])
        ref=tuple(map(F,a['reference']));u=tuple(map(F,a['certified_selected']))
        for j in exact.SIDE:
            charge();c=read(OUT/f'graph{k}_constraint{j}_bellman.json');vv={int(n):F(v) for n,v in c['values'].items()}
            for n,node in enumerate(g['nodes']):
                if node['k']==g['depth']:assert vv[n]==node['cost'][j];continue
                qs=[sum(p*vv[z] for p,z in ee) for ac,ee in node['actions']]
                assert min(qs)==vv[n] and all(q>=vv[n] for q in qs)
                edge_checks+=sum(len(ee) for ac,ee in node['actions'])
            assert vv[g['root']]==F(a['side_minima'][list(exact.SIDE).index(j)]['global_minimum'])
            if k==1 and j in (0,2,4):
                assert vv[g['root']]==ref[j]
                q=sum(p*vv[z] for p,z in dict(g['nodes'][g['root']]['actions'])[2])
                assert q>ref[j]
            if j==3:
                assert vv[g['root']]==ref[j]
                assert all(sum(p*vv[z] for p,z in ee)==vv[n]
                    for n,node in enumerate(g['nodes']) if node['k']<g['depth'] for ac,ee in node['actions'])
        pairs=(('reference_policy',ref),('deterministic_certificate',u),
            ('full_support_policy',tuple(map(F,a['full_support_value']))),('quantized40_policy',tuple(map(F,a['quantized40_value']))))
        for key,expected in pairs:
            charge();p=policy(a[key]);actual=exact.forward(g,p);assert actual==expected
            assert all(sum(w for ac,w in aa)==1 for aa in p.values())
            if 'support' in key or key=='quantized40_policy':assert all(w>0 for aa in p.values() for ac,w in aa)
        # Verify finite logits uniquely express the feasible deterministic greedy policy.
        rp=policy(a['reference_policy']);op=policy(a['deterministic_certificate']);gp={}
        for n,node in enumerate(g['nodes']):
            if node['k']==g['depth']:continue
            target=op[n][0][0];ra=rp[n][0][0]
            scores=[(ac,F(int(ac==target))+F(1,10)*int(ac==ra)) for ac,ee in node['actions']]
            maximum=max(v for ac,v in scores);top=[ac for ac,v in scores if v==maximum]
            assert top==[target];gp[n]=[(target,F(1))]
        charge();assert exact.forward(g,gp)==u
        if k==1:
            assert F(a['headroom_upper_pp'])==F(a['certified_gain_pp'])==0
            assert a['randomized_finite_logit_status']=='certified_no_finite_full_support_feasible_policy'
            e=F(a['near_boundary']['epsilon'])
            small={n:[(ac,(1-e)*int(ac==rp[n][0][0])+e/len(node['actions'])) for ac,ee in node['actions']]
                for n,node in enumerate(g['nodes']) if node['k']<g['depth']}
            charge();sv=exact.forward(g,small);residual=[100*(sv[j]-ref[j]) for j in exact.SIDE]
            assert residual==list(map(F,a['near_boundary']['side_residual_pp']))
            assert max(residual)>0 and max(residual)<F(1,100000000)
        else:
            assert a['randomized_finite_logit_status']=='finite_full_support_feasible_witness'
            qv=tuple(map(F,a['quantized40_value']));assert all(qv[j]<=ref[j] for j in exact.SIDE)
            assert all(qv[j]<ref[j] for j in (0,2,4)) and qv[3]==ref[3]
            assert min(F(w) for aa in a['quantized40_policy'].values() for ac,w in aa)>0
        answers.append(a)
    zero,pos=answers
    review=dict(passed=True,admission_rejected=True,zero_graph_randomized_class_infeasible=True,
        positive_graph_randomized_class_feasible=True,deterministic_greedy_class_feasible_both=True,
        reviewed_bellman_transition_inequalities=edge_checks,review_graph_passes=passes,
        total_graph_passes=d['full_graph_propagations']+passes,sampled_paths=0,optimizer_updates=0,
        new_real_task_executions=0,new_real_task_training=0,
        full_feedback_vs_sampling_evaluated=False,original_real_task_count_unchanged=578,
        seconds_this_review=monotonic()-started,total_charged_seconds=charged(),
        budget_respected=d['full_graph_propagations']+passes<=540 and charged()<600,
        previous_bindings_checked=len(bindings),old_branch_remains_stopped=True,old_v2_stop_unchanged=True,G8_original=False)
    write(OUT/'review.json',review)
    gain=F(pos['certified_gain_pp']);qgain=100*(F(pos['reference'][1])-F(pos['quantized40_value'][1]))
    qgap=100*(F(pos['quantized40_value'][1])-F(pos['certified_lower_time']))
    report=f'''# 已有正/零空间图验证：准入失败，停止学习对照

2026-10-15。按用户授权先核查策略类能否达到精确可行解。**两图联合准入未通过，已触发预定停止条件，没有启动全反馈或采样优化。** 题目、场景、旧有限分支及v2停止状态保持；原G8仍未通过。

## 执行范围与预算

仅使用样本0/根1零空间图（601状态、742转移）及0/根2正空间图（4082状态、7858转移），原图与共同参照不变。参照是recent首动作+EDF尾、局部12机会与其既定结算终点，不是64ms持续recent。

正式核验和独立复核合计{review['total_graph_passes']}次全图传播/检查，已计入准备期18次Bellman检查，低于540次上限；图内采样路径0、优化器更新0、真实任务执行/训练0。正式核验约{d['measured_formal_seconds']:.3f}秒，加计前置10秒保守预留及其后收尾时段，截至复核约{review['total_charged_seconds']:.3f}秒，低于600秒。代码准备另列。

原真实任务累计启动仍为578，没有使用剩余2次额度；没有访问确认集。核查{review['previous_bindings_checked']}项原有绑定，独立复核{edge_checks}条旁成本Bellman转移不等式，旧权重和物理配置未改变。

## 策略类及“严格可行”的定义

沿用v2的概率映射，把网络替换为表格：`pi(a|s)=softmax(theta(s,a)+0.1*1[a=reference(s)])`，每个theta为有限实数，所有H合法动作的概率都严格为正。该类与固定贪心部署分开检查。

“严格可行”仅指原旁约束`E[C_j] <= C_ref,j`被精确满足，不是要求`<`，也不是容差内近可行。这个区别决定是否能用原问题的最优差距证书。

## 结果：零图不通过，正图通过

|问题|原图可行收益空间|有限softmax随机政策|有限logit贪心政策|
|---|---|---|---|
|0/根1，零空间|精确为0|可行集合为空，有精确证明|原参照可行且最优|
|0/根2，正空间|{float(gain):.12f}pp|有全支持精确可行见证|原证书解可行且最优|

### 零图：为什么任何有限softmax都不行

令平均合同成本的Bellman最小值为V。原参照已经达到全局最小值：`V(root)=145187/1040000000`。根部合法动作2即使采用其后最优续策，仍有

`Q_min(root,2) - V(root) = 2391/80000000 > 0`。

所有其他根动作的差距非负。因而任意策略满足

`E[C_avg] >= C_ref,avg + pi(2|root)*2391/80000000`。

有限softmax保证`pi(2|root)>0`，所以必然违反平均合同非劣约束。最差流和合同满足成本也各有独立正差距见证：9/20000000和891/2000000。证明不依赖种子、采样数量、梯度估计或训练轮数。

这是**原任务存在可行解，但指定随机概率参数化无法达到**。参考动作的概率只能趋近1；确定性政策属于闭包，不是有限softmax随机政策。贪心部署可以用有限logit精确表示参考动作，因此贪心类并没有同样的障碍。

还构造了epsilon=2^-40的全支持近边界政策：最大旁指标正残差约{float(max(map(F,zero['near_boundary']['side_residual_pp']))):.3e}pp，远小于1e-8pp容差，却仍精确不可行。故不能仅靠数值容差宣布准入通过。

### 正图：边界等号本身不是不可达证明

正图某旁指标的参考值也等于全局最小值，但其所有动作Bellman差距均为0，期望不受政策影响，因此不妨碍全支持可行性。没有把“约束处于等号”自动当作障碍。

对既有确定性证书解逐状态加入epsilon=1/65536均匀概率，得到全支持可行政策；40bit规范化后仍精确可行。四旁成本差（pp，均越小越好）为：

`{', '.join(f'{float(F(v)):.12f}' for v in pos['quantized40_side_residual_pp'])}`。

每个动作概率至少7.62939453125e-6，均可由有限logit表示；相对参考时间改善约{float(qgain):.12f}pp，距有效下界约{float(qgap):.3e}pp。该构造直接使用已知最优政策，是**可达性见证，不是RL学习结果**，不能据此声称全反馈或采样优化已经接近上限。

## 为什么没有继续三种子学习对照

执行前已冻结：两图随机政策均可达精确可行集合才进入对照；任一图存在确证不可达则停止，不绕过对照或改变参数化。零图已有明确反例，因此全反馈/采样、三种子和16更新均未启动。此时继续比较谁更接近不可达的严格可行集合没有原定诊断意义。

没有在看到结果后加入零概率投影、稀疏策略、混合回退或放松约束，也没有换成另一个更容易通过的零图。源码和原证据保持。

## 对三类原因的更新判断

|原因|本轮能确认什么|仍不能判断什么|
|---|---|---|
|收益空间有限|零图相对原参照的时间空间精确为0；正图有约0.00177676pp空间|不能据局部两图推断真实64ms任务无空间|
|优化不足|在零图首先发现了有限softmax与精确可行集合不相容的结构障碍|未启动学习，不能评价Adam是否收敛或正图优化是否充分|
|采样反馈不足|本轮无采样，不能新增该项结论；此前真实小试无时间正例事实保持|不能把本次准入失败解释为采样不足或证明精确反馈优于RL|

**结论：当前需要先解决可行性表示问题，不能直接把失败归为学习不够。** 原两图方案停止；真实任务仍不追加训练。若未来另立版本，可为两臂共同预登记允许精确零概率、且包含参照与证书解的策略类，并重新定义更新、KL和边界处理；只有新类通过后，再回答全反馈与采样优化的差别。该建议不是本轮自动修改或新训练授权。

## 证据与复现

协议`G8_RL_CERTIFIED_DIAGNOSTIC_V1_PROTOCOL.md`；代码`research/g8_rl_certified_diagnostic_v1`，run生成准入证据，review独立复核并交付。入口拒绝覆盖已有目录。

`artifacts/g8_rl_certified_diagnostic_v1`包含两图gate、四旁指标完整Bellman值/动作差距、全支持与40bit政策、零图近边界反例、decision、review及哈希清单。`decision.json`明确admitted=false、optimizer_updates=0、sampled_paths=0；不存在未执行的学习成绩。
'''
    REPORT.write_text(report,encoding='utf-8')
    for n,h in bindings.items():assert sha(ROOT/n)==h
    bindings[parent.relative_to(ROOT).as_posix()]=sha(parent)
    for p in (REPORT,*Path(__file__).parent.glob('*.py'),*OUT.rglob('*')):
        if p.is_file():bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    assert charged()<600
    write(OUT/'delivery_manifest.json',dict(bindings=bindings,admitted=False,learning_comparison_started=False,
        graph_passes=review['total_graph_passes'],sampled_paths=0,optimizer_updates=0,new_real_task_executions=0,
        budget_respected=True,charged_seconds_at_delivery=charged(),old_branch_remains_stopped=True,G8_original=False))
    print(review,flush=True);print(REPORT,flush=True)


if __name__=='__main__':main()
