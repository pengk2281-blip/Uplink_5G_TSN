# Stage 8C-4J：SLA可行域与RL学习区诊断

课题：《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。
G1～G7保持true，G8=false。没有policy更新、训练seed/episode、参数搜索或认证集语义访问。
本轮是事先登记的业务负载扫描，不是Prospective V3。旧V2、83场景、H/Z/Y/O、业务合同、内核及checkpoint不变。

## 调查框与因果标签必须分开

完整B4第0序列共130560个UL窗口。每点都保留完整自然轨迹。
DFR沿用gap≤1/20的reasonable-action统计。额外结构普查是H多合法且O向量无全支配动作。
**后者只是Effective Decision Freedom的候选上界**，尚未验证当前动作的长期可控性。

最初预登记的因果样本取top-1/top-2 G并列窗口，SHA256(grid_id|tick|4J-sample)的1/8抽样。
该条件比“没有服务向量支配”更窄。严格scalar G排序不能证明一个动作在全部服务坐标上支配。
发现该概念差别后补充全轨迹结构普查，未修改原抽样规则、未按结果重抽。
因此不能把tied-G样本上界称为全部ALW上界；宽框尚有未标注窗口。

|区|全UL|DFR|无O向量支配的候选自由度|G并列框|抽样|确认ALW|全框ELR识别区间|
|---|---:|---:|---:|---:|---:|---:|---:|
|F|30720|4.39128%|2222 (7.23307%)|754|95|2|0.00651%～6.93034%|
|B|10240|8.02734%|1631 (15.92773%)|341|36|0|0.00000%～15.57617%|
|I|89600|8.02567%|22935 (25.59710%)|3348|0|未标注|0.00000%～25.59710%|

F的HT估计0.05208%只估计**G并列部分对总ELR的贡献**；
B该贡献估计0；它们不是全ALW点估计。I不做CRN标签，不能把未标注写成0。
完整总体ELR为未知；区间是最坏未标注界，不是95%置信区间。

## CRN与终点

131个根，822次全部合法动作×三future CRN完整FLUSH。
固定已开始attempt，包括未释放反馈的传输。只有当前根动作改变，后续全用冻结B4。
future arrivals/TB只在私有executor中用于离线标签，actor DTO不包含。
131个原动作第0序列恢复基线业务终点逐项相同；只丢弃的prefix诊断日志长度不同。

ALW要求同一替代动作三CRN改善同一primary≥0.1pp，其他约束primary不恶化，OT损失≤1pp。
无A则time=N/A，不伪造0。当前确认2个ALW，均在同一F配置。

- 4j-A0B2-aligned0-continuous，tick=10342776；['joint_opportunity_conflict', 'retry_conflict']；三CRN的worst-flow均改善1/320=0.3125pp，excess/satisfied/time均未改善。
- 4j-A0B2-aligned0-continuous，tick=30249336；['joint_opportunity_conflict', 'retry_conflict']；三CRN的worst-flow均改善1/320=0.3125pp，excess/satisfied/time均未改善。

## 重复性和预测性

两根属于联合机会/重传冲突，都只改变已经满足的流间worst-flow分布。
没有positive excess、SLA satisfied比例、time availability的稳定改善。
两根所在的常开两B点只通过终点分离判据，不属于七个具有错误策略SLA违反反例的严格FNT。
严格SLA-FNT范围内当前确认ALW为0；该范围同样还有宽框未标注窗口，不能据此证明不存在。
未达到预登记的≥8根、≥2配置同类重复门槛。
合法比较器菜单margin/Z/Y/class/N/slack采用leave-one-config-out；稳定符号只有2标签、1配置，
无法形成外配置折，accuracy/多数对照为N/A。不是“可预测性=0”，而是未获可验证证据。
未标注的严格G排序而服务向量冲突窗口可能还有控制空间，当前不证不存在。
