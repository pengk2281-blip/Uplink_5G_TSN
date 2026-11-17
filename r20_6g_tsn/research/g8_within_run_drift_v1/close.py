from fractions import Fraction as F
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .run import OUT as SOURCE,PRE,PROFILES,METHODS,trace,old_flat
from .review import OUT as PARENT,check_actual,independent_estimates
from .runtime import drift
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_three_arm_mvp_v1.run import verify,seal
from ...model.config import load_model_config

OUT=BASE/'artifacts/g8_within_run_drift_delivery_v1'
FINDINGS=BASE/'docs/G8_WITHIN_RUN_DRIFT_FINDINGS_20261015.md'


def main():
    assert not OUT.exists() and read(PARENT/'decision.json')['review_passed']
    frozen=dict(read(PARENT/'delivery_manifest.json')['bindings']);verify(frozen)
    for path in (PARENT/'delivery_manifest.json',Path(__file__)):
        frozen[path.relative_to(ROOT).as_posix()]=sha(path)
    write(OUT/'entry.json',dict(bindings=frozen,new_executions=0,new_training=False,G8_original=False))
    try:
        answer=read(SOURCE/'analysis.json');decision=read(SOURCE/'decision.json');review=read(PARENT/'decision.json')
        model=load_model_config(require_verified_gates=False);bundles=read(drift.OUT/'private_tapes.json')
        extra_decodes=extra_histories=0;behavior={}
        for profile in ('abrupt','gradual'):
            behavior[profile]={}
            for method in ('EC_fixed','BC42','BC43','BC44'):
                differences=0;changed=0
                for i in range(40):
                    tr=trace(profile,method,i);old=read(old_flat(method,i))
                    n=sum(a['action']!=b['action'] for a,b in zip(tr['actions'],old['actions']))
                    differences+=n;changed+=n>0
                behavior[profile][method]=dict(action_sequence_differences_from_own_flat=differences,changed_coordinates=changed,
                    action_changes_are_not_policy_learning_or_safety_proof=True)
            for i in (0,39):
                tr=read(SOURCE/'fixed_ACK_replays'/profile/f'tape{i}.json')
                extra_decodes+=check_actual(tr,bundles[i],profile,model);extra_histories+=len(independent_estimates(tr))
        for i in (0,39):
            tr=read(PRE/f'flat_tape{i}.json');extra_decodes+=check_actual(tr,bundles[i],'flat',model)
            extra_histories+=len(independent_estimates(tr))
        write(OUT/'supplementary_audit.json',dict(fixed_feedback_behavior=behavior,
            additional_validation_decodes_checked=extra_decodes,additional_validation_decision_histories=extra_histories,
            source_ACK_and_preflight_full_replays_checked=6,new_executions=0))
        def table(profile):
            return '\n'.join('|'+m+'|'+'|'.join(f"{answer['vs_fixed_EC'][profile][m]['all'][k]['candidate_mean']*100:.6f}%"
                for k in ('business_J','average_excess','time_excess','worst_flow_miss','on_time_ratio','satisfied_ratio'))+'|' for m in METHODS)
        header='|方法|J↓|平均合同超额↓|时间超额↓|最差流失期率↓|按时率↑|合同满足率↑|\n|---|---:|---:|---:|---:|---:|---:|'
        shadow=answer['shadow_summary']
        earlylate={p:(np.mean(s['estimated_probability_early']),np.mean(s['estimated_probability_late'])) for p,s in shadow.items()}
        ptable='\n'.join(f'|{p}|{a:.6f}|{b:.6f}|{shadow[p]["ACK_action_changes"]}|{shadow[p]["current_p_action_changes"]}|'
            for p,(a,b) in earlylate.items())
        post=answer['post_drift_window_vs_fixed_EC']
        text=f'''# 连续非平稳PER漂移：前提检验、执行结果与研究决定

2026-10-15。**非平稳方向值得作为可检验假设，但“RL唯一不可替代”“规则无新信令就不能在线校准”没有依据。** 本轮完成真正不中断状态的突变与缓变诊断，尚未运行在线RL。不能将本轮结果写成已否定在线RL，也不能写成已证实RL独立价值。原G8仍未通过。

## 对建议取舍

保留的部分是：突变与缓变分开、相同随机坐标、完整部署成本、强自适应对照、开发与确认隔离。需要纠正的前提是：

1. 前轮比较过独立恒定p=0.1/0.2世界，但没有测同一连续状态内改变概率；本轮补上这一缺口。因此“从未涉及漂移”不准确，“尚未检验部署中连续变化”才准确。
2. 当前EC使用公开状态和合同，epsilon/eta是业务约束，不是旧分布训练出的阈值；固定算法不等于固定动作。已有因果ACK估计器无需新分布的离线数据。不能允许RL使用反馈，却排除规则使用相同反馈。
3. 冻结BC权重仍会根据债务、候选和已释放历史改变动作，不能预设它只能输出旧分布动作。动作响应本身也不证明修复成功。
4. “不增加信令”只能相对既有研究接口定义。当前规则和学习器都依赖TX/ACK及端到端报告；若取消这些报告，VQ终端反馈的来源同样需要重新解释。真实空口可得性仍未知。
5. 现有PPO接口在完整FLUSH后计算终端对齐信号并更新。它不能直接冒充64ms运行内部的在线学习；若后续要做在线RL，需单独验证因果更新时机、延迟反馈、探索成本与价值自举。

即使未来在线RL胜过固定EC和冻结BC，也只能证明所测分布、信息和预算下的增量，不能直接证明“不可替代”。必须包括同初始化冻结RL副本与同信息自适应规则，匹配动作集合；漂移时刻也不能被反复训练后记成时间表。

## 本轮方法

复用旧40个开发uniform64坐标、相同104报文和64ms会话，状态及队列在变化时刻不重置。abrupt为32ms时0.1→0.2；gradual为16–48ms线性0.1→0.2。每次实际尝试按其TX开始时刻取真实概率，执行器以原packet/attempt坐标做整数阈值比较，不用生成时间代替漂移。真实概率、日程和未来结果不给控制器。

固定EC继续使用名义0.1。EC_ACK使用过去最多64个已释放尝试ACK及旧2/20先验，取(2+失败数)/(20+样本数)，不需要新分布参数。三个BC使用旧seed42/43/44最终权重，不增加概率特征，不更新。另复用旧恒定0.1对照，区分估计噪声与漂移特异收益。所有方法使用同一因果接口，但BC保留旧编码器；不能宣称特征工程完全相同。

全部固定EC完整运行后，才离线用ACK估计概率及真实当前概率分别重算首动作。真实当前p参照只知道当下概率，既不参与执行，也不提前知道未来日程，**不是全未来最优oracle**。只有全部动作一致才按完整前缀同态复用EC_ACK轨迹，未按收益挑坐标；4次固定EC_ACK完整重放核验。

## 1. 信道变差使结果退化，但没有发现旧概率选错动作

每个日程40×128=5120个固定EC公开状态，三个日程共15360个。ACK估计在动态日程中响应，但与真实当前概率的离线参照一样，改变EC动作数均为0。

|日程|前32决策平均估计|末32决策平均估计|ACK模型改变动作|真实当前p参照改变动作|
|---|---:|---:|---:|---:|
{ptable}

动态后段真实概率已为0.2，估计均值约0.153，存在窗口滞后与先验影响，不能称为已经准确追踪。但**即使离线给出真实当前p，也没有改变这些状态上的EC动作**。因此估计滞后不是本轮已证明的动作瓶颈；同质概率改变尚未形成所声称的可利用失配缺口。

这是有限已观察状态下、四机会EC模型的结果；不排除未实现状态、流间异质性、事件到达变化或更长时域模型存在作用。不能把这一结果推广成所有非平稳场景都没有学习价值。

### 完整会话：恒定0.1对照

{header}
{table('flat')}

### 完整会话：32ms突变

{header}
{table('abrupt')}

### 完整会话：16–48ms缓慢漂移

{header}
{table('gradual')}

固定EC与EC_ACK全部轨迹等价。相对静态对照，动态世界的J与时间指标恶化，说明物理任务难度增加；**不能仅凭退化就断定规则因离线标定而失效**。当前EC仍按新债务和反馈响应，其结果也不构成全局最优上界。

三个BC在两个动态日程中的J、平均合同与满足率均值较EC差，但时间超额更低，部分按时率也较高。因此不是“EC全面胜出”或“冻结方法全面失效”，仍是指标权衡。全部三个种子均保留，未选择最有利者。BC旧策略允许物理动作集合，EC使用H优先层；本批BC实际未出现H外动作，但这仍不是只改变“是否在线学习”的控制实验。

## 2. 漂移后窗口的独立诊断

为避免前半段掩盖后段，另按deadline落在窗口计N/M，时间从完整历史积分后与窗口求交，不重置跨切点的first-miss链。突变取32ms至实际尾部，缓变取48ms至实际尾部。其指标不替代原完整会话合同认证，两种窗口长度不同，不能直接按数值大小判哪种漂移更难。

固定EC/EC_ACK在突变后窗口的J为{post['abrupt']['EC_fixed']['business_J']['candidate_mean']*100:.6f}%，时间超额{post['abrupt']['EC_fixed']['time_excess']['candidate_mean']*100:.6f}%，合同满足{post['abrupt']['EC_fixed']['satisfied_ratio']['candidate_mean']*100:.3f}%；缓变完成后窗口分别为{post['gradual']['EC_fixed']['business_J']['candidate_mean']*100:.6f}%、{post['gradual']['EC_fixed']['time_excess']['candidate_mean']*100:.6f}%、{post['gradual']['EC_fixed']['satisfied_ratio']['candidate_mean']*100:.3f}%。三个BC的后段完整配对同样保留在analysis.json，不能只看最终J或忽略时间。

## 研究决定

**本轮保留非平稳作为研究假设，但不以“唯一硬腿”启动在线RL。** 所提最小PER实验的关键归因前提未成立：真正连续变化已经发生，在线ACK校准可实施，但当前p敏感性并未造成所测EC动作差异。给RL增加训练不能自动证明它在修复这一失配。

本轮没有实现或测试在线梯度更新，因此在线RL相对强规则的性能仍是未知。没有访问新分布留出确认，也不能将这些旧开发坐标改标为确认集。真实设备变化、事件突发率或流间差异未在本轮测试，不据此下结论。

若继续非平稳主线，下一步应先依据项目实际需求选定一个会改变合理动作排序的变化机制，并检验反馈是否足以识别；有信息和决策缺口后，再冻结在线更新接口、预算和停止条件。至少保留固定EC、同信息自适应规则、冻结BC、在线RL及其自身冻结副本；不能通过禁止规则利用ACK或改变有利负载来保留RL标题。

目前建议停止统一PER=0.1→0.2分支上的新训练投入，把本轮作为“动态概率不等于动态决策缺口”的边界证据，与已有到达信息/预测时域结果一起收敛研究主张。任何新在线学习实验都应报告全部探索损失，而非只展示更新后的好检查点。

## 验证和资源

600条逻辑结果全部复算：3日程×5方法×40坐标。新增方法轨迹320条，自适应EC因动作完全相同复用120条，静态固定EC/BC复用160条；另预检2次、固定ACK重放4次、BC重放12次，合计338次本轮完整执行，无训练。

独立复核检查{review['actual_decodes_checked']}次实际解码、{review['causal_decision_histories_checked']}个因果决策记录及{review['causal_shadow_decisions_recomputed']}个概率诊断状态，重建全部静态/动态配对、前后半批和漂移后窗口积分。权重哈希完全不变，旧恒定0.1前缀一致；收尾另核查预检与ACK验证的{extra_decodes}次解码和{extra_histories}个决策记录。

正式阶段{decision['seconds']:.3f}秒（含4次ACK验证），独立复核{review['seconds']:.3f}秒（含12次BC验证），预检{read(PRE/'decision.json')['seconds']:.3f}秒另列。没有上限触发、截断或本轮运行失败。执行器的时间日程是开发扩展，不能继承旧物理认证结论；原G8、连续安全及旧失败均保持原状态。
'''
        with FINDINGS.open('x',encoding='utf-8') as f:f.write(text)
        frozen[FINDINGS.relative_to(ROOT).as_posix()]=sha(FINDINGS)
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for ax,profile,title in zip(axes,('abrupt','gradual'),('Abrupt at 32 ms','Ramp from 16 to 48 ms')):
            rows=[read(SOURCE/'offline_shadows'/profile/f'tape{i}.json') for i in range(40)]
            x=np.array([r['tick']/model.ticks_per_ms for r in rows[0]])
            estimate=np.array([[float(F(r['estimated_probability'])) for r in rr] for rr in rows])
            current=[float(F(r['offline_current_probability'])) for r in rows[0]]
            ax.plot(x,current,color='#444444',label='True current p (hidden)')
            ax.plot(x,estimate.mean(0),color='#247ba0',label='Causal ACK estimate, mean')
            ax.fill_between(x,np.quantile(estimate,.25,axis=0),np.quantile(estimate,.75,axis=0),color='#247ba0',alpha=.15,label='Coordinate 25-75% range')
            ax.axhline(.1,color='#d68c45',linestyle='--',label='Fixed nominal p')
            ax.set_title(title);ax.set_xlabel('Within-run time (ms)');ax.set_ylabel('Failure probability')
            ax.set_ylim(.03,.24);ax.grid(alpha=.2)
        axes[0].legend(fontsize=8);fig.suptitle('Estimates respond; EC actions remain unchanged on all audited states')
        fig.tight_layout();fig.savefig(OUT/'within_run_probability.png',dpi=170);plt.close(fig)
        write(OUT/'decision.json',dict(passed=True,independent_review_passed=True,
            true_within_run_abrupt_and_ramp_tested=True,causal_rule_recalibration_requires_new_signaling=False,
            observed_ACK_or_current_p_action_changes=0,offline_probability_mismatch_gap_found=False,
            frozen_BC_not_uniformly_dominated=True,online_RL_tested=False,RL_irreplaceability_proved=False,
            independent_new_distribution_confirmation=False,new_training=False,G8_original=False))
        print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()
