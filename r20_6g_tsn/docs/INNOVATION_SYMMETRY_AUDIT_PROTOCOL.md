# E2：相同student特征候选的结构价值审查

2026-10-07。用户授权继续实验；紧接E1提出的74条候选对称记录开展。该假设是E1后提出，不反称原4N已预注册。

## 科学问题与有限范围

相同student数值特征使共享candidate网络输出相同logit。但这可能仅因teacher在等价动作间按EDF/ID选择单标签，并不一定损害调度。本轮检查所有74条记录，不挑有利案例，使用原三个development训练配置与原TB磁带。

本轮重放三个完整冻结teacher轨迹，零policy更新、零新随机磁带、零held-out读取、零counterfactual suffix。最多7680个原UL决策；没有新方法或训练准入。

## 恢复必须先通过

对全部7680条teacher记录，feature/mask/target/原weight逐条精确恢复，保持原顺序。动作hash恢复原4N teacher凭证；另外使用4H原B4凭证恢复完整物理事件hash和动作hash。全部4N终点metrics相同，完整FLUSH以及released N/M/U分母由既有metrics核查。任一恢复失败先停该轨迹，不解释结构价值，不改原模型补结果。

## 冻结分类

对每条记录，取target及全部在原mask中、feature字节与target相同的候选。比较冻结exact O完整X/U行及G_struct：

1. **identical_X_U**：类内所有完整X/U向量与target相同。
2. **scalar_tie_different_X_U**：存在不同向量，但所有类内G分数精确相同。
3. **positive_scalar_regret**：至少一候选的G严格低于target。另沿用既有1/20高regret门槛，不调门槛。

使用精确Fraction，不能把近似相等改成平局。向量不同但分数相同只说明当前冻结teacher目标不区分，并非全局长期等价；零Z/Y、同合同压力或目标投影都可能使它们同分，完整因果状态保存供核对。

正regret证明该自然状态中数值表示无法严格偏好teacher标签，但运行时EDF/ID仍可能恢复正确选择，因此也不能直接认定部署失败或RL必要。

## 平局规则与冻结policy

先在对称类内重建EDF/deadline再packet-ID的原平局规则，记录是否得到teacher target。

对全部五方法×三seed×三个checkpoint，在全部74个原teacher状态上使用原单状态pack/forward、exact-logit-equality、deadline/ID greedy选择。记录选择是否在对称类、是否与teacher相同、G regret是否正/超过1/20。teacher概率和最大logit平局集合同时保留；不以严格unique top1替代真实greedy动作。

这是teacher访问状态上的开放环诊断，不能称student闭环性能。本轮未生成student自己的轨迹，也没有观察这些备选动作的完整终点；不能用teacher regret代替真实SLA差异。B3的指导目标不是full teacher，B3F无CE；对full teacher的比较只作诊断。

## 判定后续实验

- 无正G差：不据74条记录认证有害表示缺口；需按不同向量/同目标与tie-break分别解释。
- 有正G差：记录全部证据，区分EDF/ID可恢复与不可恢复；新架构或额外训练仍不由该结果自动开放。
- policy在类外选择且有regret：该错误不能归因于类内候选同特征，因为其选择已不在该类。

G8=false及历史No-Go不变。结果只能定位实验机制，不是创新验收。

## 保护与可复核性

执行前绑定E1封存清单、原dataset、全部checkpoint、三个teacher/B4原凭证、development traces和相关model/H/O/runtime/特征源码。诊断源码、协议与配置同时冻结。输出写独立artifacts/innovation_symmetry_audit；原产物不覆盖。精确分类、平局规则与共享candidate输出性质先用合成单测核对。结束后检查所有policy hash、输入/source hash与旧封存。
