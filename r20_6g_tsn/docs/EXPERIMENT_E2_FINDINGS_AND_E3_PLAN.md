# E2实验结论与下一项机制诊断

2026-10-07。本课题继续处于实验阶段。E2已完成，不写论文正文，不改冻结controller、网络、loss、内核、Z/Y、H/O或历史No-Go。

## E2已验证的事实

仅重放原normal/joint/stress三个development teacher轨迹，共7680个UL决策。全部原features、mask、target和weight精确恢复；原4N动作hash、原4H物理事件hash/动作hash以及4N完整终点全部恢复。5项设计检查及9项结果检查通过，3330个冻结policy状态选择全部核对。

原E1的74条对称记录全部纳入，无结果驱动筛选：

|性质|结果|
|---|---:|
|完整X/U向量相同|0/74|
|向量不同、类内G_struct分数精确相同|74/74|
|类内存在正teacher regret|0/74|
|类内EDF/ID恢复teacher动作|74/74|
|全部flow Z/Y为零|2/74|

所以“对称记录意味着有害信息缺口”在这一样本上不成立。只有2条为全零压力，不能把全部平局解释为teacher没有债务信息；对称flow的相同压力同样会使不同服务向量投影成同分。不同X/U不能被称为全局或长期等价。

所有五方法、三个seed、0/3/6 checkpoint在该74状态子集上的greedy分类相同：2/74与teacher一致，72/74选择对称类外动作且teacher regret为18/25=0.72。这里的选择采用真实单状态forward和EDF/ID平局规则，非E1的strict unique top1指标。

这72个类外错误从初始化到最终checkpoint没有纠正，不能归因于类内候选特征相同。此比例只对应E1选择的对称记录，不是全轨迹部署错误率；该regret是冻结G目标的损失，未运行备选动作的完整闭环终点，不能换成SLA损失。

## 一个可复核的自然案例

dev-joint第8条决策，tick=130568：A0和B0的已报告Z为0，B1/B2的Z均为4/5。当前B1/B2候选特征相同，teacher G均为18/25，A0/B0/idle的G为0。teacher通过EDF/ID选B1；Full guided RL和BC的最终seed42都选A0，regret=18/25。

这里需要学会的基本区分是“有债务的B1/B2类相对于零债务A0的结构优先级”，不是在B1和B2之间打破对称。原feature包含Z编码，因此不能直接说Z完全不可见。单案例也不能证明raw VQ规则在所有状态上足够。

详细证据见[原状态及所有policy选择](../artifacts/innovation_symmetry_audit/configs/dev-joint.json)和[完整E2结果](../artifacts/innovation_symmetry_audit/RESULTS.md)。

## 红队推导：仅将同特征候选改成集合CE并不会改变梯度

以下是E2结果后的解析解释，不反称原预注册实验结果。

设C为同一状态中与teacher目标特征完全相同的合法候选集合，k=|C|。冻结共享网络对这些候选满足z_j(θ)=z_T(θ)，并且关于θ的导数相同。mask和C对θ固定。令P_C=Σ_(j∈C)π_j，则P_C=kπ_T。

\[
L_{point}=-\log\pi_T,
\quad L_{class}=-\log P_C=L_{point}-\log k.
\]

因此：

\[
\nabla_\theta L_{class}=\nabla_\theta L_{point}.
\]

在原weight、采样和lambda不变时，两者只差一个与θ无关的常数。不能把“将这批同特征动作的one-hot CE换成集合CE”当成已找到的新优化方法。此结论只针对完全相同特征类，不推广到所有不同特征但teacher同价值的动作。

## 下一项优先实验：E3冻结监督梯度的方向与跨状态干扰

E2将问题缩小到类外排序错误。建议下一轮先做无更新梯度诊断，区分“原监督目标还在推动纠正这些错误”和“聚合监督梯度与该子集目标发生干扰”。

拟议范围：原7680条静态teacher数据；B4/B5/B6最终checkpoint；全部三个原seed；E2全部74条状态（其中72条为类外错误）。不追加环境步、训练、epoch、seed或新场景，所有选择先冻结。

定义原加权静态teacher损失L_D，梯度g_D=∇θL_D。对每个错误状态，固定当前实际选择a_bad，以teacher相对于该动作的logit margin表示：

\[
m_s=z_T(s)-z_{a_{bad}}(s),
\quad d_s=-g_D^T\nabla_\theta m_s.
\]

d_s>0表示在当前参数处，沿负静态teacher梯度的无穷小方向会增加正确margin；d_s<0表示该聚合方向会局部恶化此margin。另记录该状态自身CE梯度与g_D的余弦/点积，以及实际值尺度。

待正式冻结的数字口径：float64，方向近零容忍1e-12；全部正/负/近零计数和逐状态值保留，不根据结果改阈值或子集。原静态训练三配置还可以分别核算梯度，但不重权、不实施参数更新。

重要限制：该无穷小一阶诊断不等于Adam实际更新；不含原PPO梯度、optimizer动量或曲率，不能据此宣称PPO/CE冲突已证明、预算不足已证明或增加训练能奏效。B4的实际目标还有自身轨迹teacher CE和RL项，静态项仅是其中一部分；B6也有自身标签，不能把L_D当其完整训练目标。

如主要方向有利，下一步先查固定预算内未实现纠正的具体优化现象；如方向冲突，先审查相同信息下跨配置teacher映射的监督干扰。两类结果都不自动开放新架构/loss或恢复RL必要性搜索。任何更改须另行明确研究范围与可证伪假设。

## 正式状态

E2提供新机制定位，不是新RL方法、创新验收或性能Go。G1～G7=true、G8=false；历史No-Go保留，不创建V3、不进入8C-5。认证未用于本轮。实验工作继续，先缩小科学问题再选择干预。
