# Stage 8C-4I 预登记：联合可行性、视野与终端价值

本合同先于本轮新诊断计算冻结。承接4H，不回写历史索引/凭证。G1～G7=true，G8=false。
没有policy训练、optimizer、正式checkpoint、额外policy seed或认证集语义读取。

## 1. 可行性语义

主要分类针对固定p=.1 iid模型的期望有限V2 SLA与周期重复的期望平均约束；
不将单条成功回放当概率可行性证明。不声称所有随机实现均满足：全失败实现有正概率。
先求理想无线/放松UE与重传后的联合服务外界，再给合法ACK因果策略内界。
若理想无线总服务上界小于所有平均SLA最低服务需求，给出Infeasible证书。
未被外界排除并不等于Feasible。
内界策略：每个A周期先发A，NACK后在剩余合法机会重传；ACK后若有B则发B。
证明平均成功与time-unavailability期望；报告125us延迟不妨碍此策略读取已释放ACK。
Boundary预定义为存在内界见证，但至少一个SLA剩余容忍预算<=该容忍预算的10%；
其余有内界见证者Feasible；证据不足则Unresolved，不能硬塞三类。
报告当前冻结SLA点的内/外证书，不冒称已穷尽完整随机多约束可行域。

## 2. 视野

重新回放六个开发trace，仅执行冻结B4。逐个多H合法窗口诊断2/4/6/8机会。
新ExactOpportunity实例+独立settings，不改变正式四机会O。只使用当前已生成包，
公开UL/CQF/概率；更长窗口不添加未来arrival。节点10000、候选8、active16、H日历128。
两种核对：各视野自然accounting end；统一到八机会accounting end。
后者区分搜索深度与U积分时域变化。逐坐标检查四机会与正式O一致。
保存所有多动作窗口摘要及36个原4H根的DTO，根采样不重选。

## 3. 长期oracle与时间/单位

沿用4H预登记36根、两套CRN，无新随机试验seed。每根枚举全部H合法动作，
仅干预根动作，后续全部执行同一冻结B4至原FLUSH。future仅归私有executor。
终点为根之后第四个机会执行完、第五个UL动作之前，公开observer刷新记录终端DTO。
终端模型输入若获准仅用该DTO；未释放报告/真实receiver/未来trace不作输入。
业务primitive成本按flow保留M-epsilon*N与(U-eta*time)/period，收益为按期packet。
用实际短段+perfect continuation tail严格分解；非线性SLA指标在重建完整计数之后计算。
该perfect terminal为两条实现下、固定B4续策略、单根动作的hindsight上界，
不是期望最优oracle，不是可部署terminal模型，也不是完整闭环最优上界。
另比较只替换已知包短段为O期望的混合诊断；明确未知新arrival短段仍由executor提供，
不能将它声称为合法可部署短O+terminal策略。禁止把G直接加到SLA比例或满足flow数。

## 4. 门槛与跳过规则

TH逐objective报告OT、平均positive excess、worst、sat、time excess；不合并scalar。
稳定修复指同一替代根动作在两套CRN改善同一个长期primary，其他primary不恶化，
总按期损失<=1pp。主要准入只使用Feasible/Boundary，Infeasible另外报告。
terminal predictor只有稳定修复>=20%主根且至少两个主scenario时才运行；
固定cross-trace验证，A physical / B physical+Z / C physical+Z+Y。未过则明确未训练，
不据此说terminal value不可预测。oracle若无稳定headroom，停止该链路。
原DFR沿用gap<=.05。ELW另要求>=2 H动作、exact指导并列(严格无唯一dominance)、
两套CRN同一动作存在同向可控约束改善且SLA非物理不可行。
全窗口只可计结构上限；36根才有长期标签，不能用样本外推为全体ELR真值。

## 5. 准入与边界

重新policy训练必须同时：分类闭合、真实ELW>0、稳定有害truncation、perfect terminal修复、
合法terminal预测、Z/Y新增信息、两CRN同向、离线预算可接受(单trace120s/区块3600s)。
任何一项未满足均No-Go；本轮无论结果如何不训练正式policy、不访问held-out。
若terminal准入成立，正式算法前再做primary-source最近邻检索；模型+terminal value本身
不宣称原创。Gated RL本轮只讨论，不实现。没有新资源/相位/p/业务合同筛选。
