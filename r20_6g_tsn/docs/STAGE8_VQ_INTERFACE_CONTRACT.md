# VQ最后一次有界控制接口合同

2026-10-03。用户本轮授权仅限机制审计→有限开发→冻结→独立认证，不覆盖旧实验停止锁。数学债务 `Z+=[Z+M-epsilon N]+`、G4内核、31个原观察、H mask、动作、基础reward、双128层网络、GAE/Adam/PPO超参全部不变；与旧活跃实验一样补4个压力槽及4个epsilon槽，总宽39。

## 1. 最多三个版本

Z0：旧ActivePPO、raw乘子、过去episode整段baseline；只作匹配开发控制，不改旧模型。

Z1：完整按包deadline标签分解；lambda=log1p(raw statistic)，扣除动作前已返回ACK确定的成本基线，以及下述q的旧policy期望基线。成本return不删除生成前或未选该包的间接影响。

Z2：Z1加**带解析梯度补偿的动作相关q控制变量**。只选择Z2作新候选进行有限训练；不长训Z1。E/C在认证中采用完全相同Z2接口，仅递推统计不同。

按包成本只在真实到期标签确定后产生，`g_p=1{miss}-epsilon_flow`，并严格加总回原批次g。保存该包所有已发生候选机会、选/跳过、H变化。该链是暴露记录，不是随机失败的唯一成因证明。完整episode排空后训练，终端未发、双失败、迟到仍入分母。

## 2. action-dependent pressure

动作前，使用公开p=0.1、当前合法候选的H：

`q_j(a)=sum_p lambda_flow(p) [p_failure ^ H_p(a) - epsilon_flow(p)]`

选p则H_p(a)=H_now；没选则H_skip。不同动作差异来自 `lambda*(p^H_skip-p^H_now)`。当H不变时高债务不产生虚假即时优势；H mask仍先保护最后成功/重传机会，RL自行选动作，无债务排序覆盖/手写logit prior。

`p^H`只是iid下单包名义尝试数的**乐观局部代理**。没有预订未来资源、没有读取未来scheduler/outcome/arrival/CQF，也没有证明联合失败率。因此q只作控制变量，真实约束标签始终来自已到期事件，不用q冒充真实miss。

设完整动作前乘子加权实际return为C，已返回ACK固定基线为b，旧策略期望q为qbar。

Z1成本优势：`C-b-qbar`。

Z2残差：`C-b-q(a)`；成本损失另加 `E_pi_new[q]-E_pi_old[q]`，与reward通道共用原reward advantage标准差。

离散恒等式（q/b均固定、不参与反传）：

`E[grad log pi(a)(C-b-q(a))] + grad E_pi[q(a)] = E[grad log pi(a)(C-b)]`。

该补偿防止“只用H代理重写约束目标”。恒等式不证明q减小方差；PPO clipping/有限数据也不具有完全无偏/收敛/稳定保证。调理后的lambda不是原二次Lyapunov漂移的精确rawZ权重，不伪称精确DPP。

## 3. 开发与认证先后

唯一预算见 `configs/stage8_vq_interface.json`。机制测试先通过：标签守恒、H不改、未来结果/arrival不泄漏、动作差异、正确梯度补偿、无帮助动作不强化、反例。

开发：2个预选seed42/7，Z0/L1/新Z2各6episode×128ms；四类旧核心、三条已查看trace作开发评估。Go需新Z2每seed主超额不差于匹配Z0、平均严格更低、总体损失各不超1pp且数值有限。**不因发现某seed好而追加。**失败则不生成/运行认证集。

Go后绑定算法/合同/config/预算/所有源码哈希；新认证train：4arms×5固定seed×12episode×128ms，last非best。评价6模板×3预定新trace6101/6102/6103×20policy=360回放。四类活跃模板加两种预定义恢复：正常三流4ms→中段增加第四流2ms（严格或混合deadline/SLA）→恢复三流。此类突发监控/控制工况有研究动机，具体组合和放宽epsilon均为研究假设，非标准规定工业可靠性。

主终点为固定case均值的正SLA超额；必须相对L1/E/C各至少4/5seed改善、均值改善≥1pp、配对seed t95上界<0、每seed总按期损失≤1pp。相同5seed是配对统计单位，不能把360回放当独立样本。worst-flow、SLA比例、公平性、tail、恢复债务全部展示，不能挑好次指标改判。动作级q响应支持机制解释，不能从相关暴露直接推导性能因果。

先冻结再生成认证结果，认证失败禁止再次改方案、参数、seed或场景。旧83冻结，不替换；历史凭证/全部回归确认有效。G8无自动开关，不因训练完成而true。
