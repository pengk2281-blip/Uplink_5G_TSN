# Stage 8B：唯一新结构与有限预算合同

2026-10-04。设计依据先于本合同见[VQ-native rationale](VQ_NATIVE_RL_DESIGN_RATIONALE.md)。只选择**Candidate B：fast/slow dual-head actor**，工作名 `VQ-Native Reachability-Constrained RL`。不宣称新的优化器、最优policy形状、Lyapunov收敛或已认证原创性。PPO clipping是复用数值工具；核心差异是策略分解、单调债务路径、分支梯度/成本critic，而非增加reward。

## 1. 不变模型与旧路线

所有历史方案统一归为VQ-augmented PPO baselines：state-only、先验、primal-dual、Z0、Z2等。旧stop、checkpoint、config、83场景、G1～G7均保护。部署时仍每UL机会动作，H硬mask与全部事件完全不改；Z仍在已到期首次结算批次按 `max(0,Z+M-epsilon*N)` 更新，包含未发/迟到/两次失败。无shadow，无controllability-aware删miss。

## 2. 可偿还性：可能帮忙，不冒充边际保证

对当前packet p，定义 `rho_p=(1-p_TB)`，条件是：动作在原H mask内、已经ready、有剩余attempt、当前资源容量合法、当前成功经CQF可在deadline内交付；否则rho=0。idle和没有当前候选的高债务flow均为0。

rho表示**本次成功可以贡献一个按期标签的名义可能性**，不是“比最佳未来调度额外改善多少”，也不保证资源以后能预订。与Z2的 `p^Hskip-p^Hnow` 不同：即使未来仍有相同名义机会，当前服务仍可能偿债，因此不会强行将这种窗口的债务引导置零。剩余重传H进入即时encoder及mask；不读取实际未来结果来降低rho。

当前不可达可能是过去选择造成；一次随机失败也可能靠早发后重传补救。不能仅据真实失败把miss称不可控。原Z不变，信息不足时根因标签留unknown。

## 3. 架构

每候选当前特征x：原global7、该候选原local6、H_now/2、H_skip/2、名义delivery margin/基准deadline、public epsilon，共17维，**没有Z**。共享two-layer128/ReLU/LayerNorm encoder得到e_p；即时head输出 `u_p=linear(e_p)`。idle用global7及候选平均pool输出u_0；共享编码/池化减少候选排列依赖。

约束head输出 `k_p=(1+sigmoid(linear_phi(stop_grad(e_p))))/2`，范围(0.5,1)，初值0.75。唯一范围为结构单位参考，不做搜索。候选score：

`score_p=u_p+k_p*rho_p*log1p(Z_flow(p))`；idle score=u_0。

先用原H mask屏蔽，再softmax；actor不自动替policy选最大债务。保持rawZ，log1p只是数值接口。E/C未来对照将同架构、同rho/k，仅slow raw信号替换为对应positive target excess，不给另一个network。

固定瞬时状态、其它flow信号和参数，若flow i有可偿还合法候选且还有其它合法动作，增加Z_i会提高其**总服务概率**：该flow所有对应logit的导数均为 `k_p*rho_p/(1+Z_i)>0`。同flow多个packet可能互相改变单包概率，保证的是flow总概率；单动作forced窗口概率不变。该代数性质是设计响应约束，**不是最优性或性能定理**。fast head可以通过其它当前特征间接抵消债务相关性，仍须实证检验。

## 4. 两个学习通道

- 即时reward/critic：基础真实按期交付reward、原GAE与PPO设置不改，reward只更新fast encoder/u/idle/reward critic。约束bias使用采样时冻结值，不把reward梯度传播到phi。
- 逐流cost critic：用当前原31与固定flow顺序下4个bounded pressure/4个epsilon，39输入，独立two-layer128输出4个未折扣g-return baseline。标签仅完整排空后用于更新；决策时baseline只读当前状态。
- 约束head：cost advantage `sum_i log1p(Z_i_before)*(G_i-Vcost_i_before)`，与reward共享原advantage标准差。在每完整episode1轮已结算cost更新中，fast logits和encoder latent冻结为采样值，只更新phi/cost critic。fast每episode原4轮更新。phi与cost critic分别裁梯度，避免critic MSE吞掉phi梯度。

fast/slow为分支控制与事件状态分离；4:1只是固定工程更新预算，无随机逼近时间尺度定理。两次coordinate clipped surrogate也不提供联合trust-region、稳定性或可行SLA保证。cost critic有限训练不保证收敛。无额外reward、离线伪标签或手写scheduler。

## 5. 开发与已知地板

只NEW训练seed42/7×6episode×128ms，使用上一轮已经冻结的7100～7105 development_training记录。L1/Z0直接载入上一轮**6episode同预算**checkpoint，绝不续训。旧24episode版本仍保留辅助证据，不混为同预算比较。

主开发评价旧四模板×801/802/803×256ms，12case；另两恢复模板的已查看训练trace7104/7105只作恢复诊断。旧83不参与选择。两个seed的Z0主超额已为0，不能再预设“严格降低超额”可发生。因此本轮**事先显式**以worst-flow为开发方向终点，同时要求超额/SLA不劣；不是回改上一轮失败门槛。

开发Go：无训练8类反事实/全部测试先通过；数值有限；两个seed各相对Z0和L1的正超额不增加（1e-12纯数值容差）、SLA满足率不下降、worst-flow失期均不增加；相对Z0均值worst-flow改善≥1pp且两个seed均严格改善；每seed相对两控制总按期损失≤1pp；NEW的Z影响只出现在rho>0多合法窗口，加载复现通过。否则No-Go，不追加训练/改结构/规则。

## 6. 条件认证边界

只有开发Go，才生成新6201/6202/6203认证结果并冻结架构/合同/源码/预算。保留原6101～6103未运行身份，不借认证结果做选择。未来认证必须包含PPO、H-only、旧VQ-PPO、NEW-Z/E/C同结构、EDF、FDRS论文级重实现，以及A0～A4必要结构消融；否则不能认证VQ独立贡献。

认证以前冻结四个RL新结构/旧结构消融所需预算、5seed与trace；以正SLA超额主认证、worst-flow/SLA满足次共同报告，至少4/5seed同方向、配对seedCI支持、总按期损失≤1pp，并NEW-Z相对同结构E/C有可重复优势。新结构好于旧MLP仍不能证明Z独有价值。

本轮如果开发No-Go，认证和这些消融**全部不启动**；不增加第三套算法，不删除失败。G8保持false，不因结构单调、训练完成或题目名称自动通过。
