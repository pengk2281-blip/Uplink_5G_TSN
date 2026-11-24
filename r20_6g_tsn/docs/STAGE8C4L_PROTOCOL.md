# Stage 8C-4L：预登记（新回放与标签之前）

既定题目不变；G1～G7=true、G8=false。不创建V3、不更新policy/actor/critic、不生成policy checkpoint、不语义访问认证集。保护4K及全部前序绑定。允许监督诊断probe，不允许其控制事件内核。

## 固定控制实验

仅沿用4J的7个严格SLA-FNT配置、既有CRN0/1/2、1280ms业务时域和FLUSH。物理模型、H、经典Z/Y、125μs报告、optimized exact O保持冻结。P0=B4、H=B1、margin+H=B5复用归档；新增P1、P2各7×3完整回放。P1/P2按独立数学文件定义，不根据结果选择系数或添加第四规则。

P1/P2是**诊断规则**，不是正式RL。P2即本轮π_CC，无论结果好坏均以其自身CRN0自然轨迹生成新根，且所有根统一P2续策略；不把旧B4根或旧B4续策略当P2残差调查。

## 新因果调查

全部7×2560决策均记录；候选框为所有至少两个H合法动作窗口，不要求guidance接近。SHA256(id|tick|4L-wide-v1)前64位<2^64/8固定概率抽样。枚举全部合法动作、全部3条CRN，保留根之前已经开始的尝试（包括未解码），仅改根动作，续P2至完整FLUSH。CRN0原动作必须逐项恢复P2原始业务终点。

ALW-CC：同一替代动作在3CRN中至少一项约束指标改善≥0.001，其余约束均不恶化，on-time损失≤1pp。约束向量为worst miss、average positive excess、satisfied ratio、time excess（无A则N/A）。DAW-CC再要求每条磁带按期包数变化绝对值≤1；三条完全相同按期数另报。沿用4K门槛，不因稀疏标签放宽。重复要求同一可解释模式≥8个DAW、≥2配置且含F。不将概率样本当总体精确普查；报告确认密度、HT估计和未标注上界。

## 规则Go/No-Go

Route S各项全部满足才Go：数学/信息合法；至少2配置3CRN中一个同一核心SLA指标改善≥0.001且其他worst/excess不恶化；18个短会话均较P0改善；常开满足→违反数量由4K的2至少减半至≤1；总OT损失≤1pp、availability不恶化；相对B5在≥2配置存在同样稳定新增SLA价值；最近邻差异完成且不以未搜到作为原创证明。核心目标允许continuous excess与threshold satisfaction不同，必须完整列负结果。

## Probe及RL准入

只用当前公开DTO/动作特征，禁止配置名称、packet ID前缀、最终曝光、未来结果进入特征。leave-one-configuration-out；一根所有动作/CRN不得拆到训练测试两边。固定四个诊断模型：ridge线性、depth≤3小树、8隐藏单元MLP（固定200步）、pairwise ridge rank。比较raw合法物理/债务特征与增加margin/sensitivity/PCI/P2的CC特征。不搜索模型或预算。

只有稳定正/负标签合计≥20、≥3配置、每类≥5，才可认证predictability；其余只能报探索性分数或N/A。准确率≥70%、balanced≥65%、高于fold训练多数基线≥10pp，三条件同时成立才通过。RL还须Need/Freedom/Controllability/Predictability/Repetition/Relevance/Scale全部成立；Scale不可因flow数大自动通过。Route S Go也不自动允许RL训练。本轮只可建议下一阶段设计，仍不训练、不建V3。

## 解释边界

所有终点均为三条既有随机磁带下有限会话证据，不是长期稳定性或显著性认证。availability门槛0.001较研究η=10^-4粗，零ALW不能证明Y不可控。新规则投影只覆盖当前已生成且O可描述的cohort；未公开最终40/80包数及未来arrival不能进入在线控制。所有失败保留，不增加参数。
