# 信道感知profile：强比较器补充合同与目标盲全成本预检

日期：2026-10-24  
判定：`PASS_COMPARATOR_AMENDMENT_AND_TARGET_BLIND_FULL_COST__BUSINESS_STAGE1_STILL_LOCKED`

## 1. 本轮解决的问题

前一轮已把profile、延迟SRS、消息重试、ACK和CQF接入同一服务路径，但OLLA和两期short-belief MPC只有名称，没有足以决定行为的实现合同。如果直接进入业务实验，初值、步长、belief转移和代价都可以在看到结果后被改变。

本轮因此只做两件事：

1. 前瞻冻结固定profile、延迟SRS确定性等价规则（CE）、两个OLLA目标和两期公开belief规划器的可执行定义；
2. 不读任何业务终点，测量24条完整重放矩阵在2倍安全系数下是否能落入1200秒硬门。

## 2. 比较器的前瞻定义

### 固定与延迟SRS CE

- 固定方法在开发带上公平枚举两服务池的9个常量向量；
- CE每epoch枚举同样9个动作，仅使用上一次完成的SRS估计SINR；
- 共同分数是在二维数据窗装箱、解码、网关转发和严格CQF后仍可在截止期前完成的预测概率质量；
- 并列时依次比较无线成功质量、装入TB数、无线完成tick总和及登记动作顺序。

### OLLA

- 周期池和已报告事件池各维护一个保守SINR backoff，初值均为0 dB；
- 两个目标TBLER坐标为0.01和0.10；
- NACK使backoff增加1 dB，ACK使其释放`target/(1-target)` dB，从而在目标错误率下使期望增量为0；
- 多条反馈按释放tick、消息ID、分片和尝试序处理；不额外截断，有限三profile映射本身限制了决策范围；
- 修正后SINR仍使用与CE完全相同的9动作枚举与分数。

1 dB NACK上调是URLLC OLLA文献中的legacy对照坐标；ACK释放比例用OLLA目标错误率平衡关系得出。这些是比较器坐标，不是本项目的新方法。

### 两期公开belief MPC

- 穷举`9×9`两期开环动作并返回首动作；
- 使用0.25/0.75两个belief分位样本；
- 已放置首传失败转为重试，重试失败退出，未放置报文仅在截止期仍可达时继续保留；
- 周期到达按公开日历精确预测，事件报告数使用折扣Gamma-Poisson与来源Beta相位预期单例发现两者较大值；
- 未知未来事件信道用256条动作无关技术UE/SRS样本的人口平均成功率；
- 阶段分数与CE共用，终值为0、折扣为1。

该方法明确只是可部署的有界公开belief强规划对照，不冒充精确POMDP。

## 3. 成本结果

32 epoch目标盲技术夹具中，两期MPC实际展开5184个二期分支。投影到1005 epoch并加2倍安全系数后：

- CE：3.882秒/重放；
- OLLA-0.01：3.782秒/重放；
- OLLA-0.10：3.882秒/重放；
- 两期MPC：44.339秒/重放；
- 既有最小集成服务路径：13.229秒/重放。

开发阶段9个固定向量、1个CE、2个OLLA，Beta探针4个MPC＋4个冻结非规划比较器，Poisson控制2＋2，合计24条完整重放。比较器选择投影312.515秒，加上24条集成路径后，正式矩阵总投影为**630.013秒**，低于1200秒硬门。

目标盲夹具、业务划分及方法之间使用分离命名空间。本轮业务重放、业务终点读取、控制器业务评价、训练更新和登记数据带访问均为0。

## 4. 结论边界与下一步

本轮已证明：四类强无训练比较器已有前瞻、可执行定义，而且完整矩阵在登记时钟预算内可做。

本轮没有证明：自适应价值、VQ增量、学习价值、RL增量、业务非劣或部署标定点。成本通过只移除“算不完”的工程阻断，不是E1价值门通过。

下一步先做独立入口审查：核对EESM成功结果到ACK/CQF的唯一映射、一期动作提前量、VQ算术和开发/探针/控制/评价划分隔离。审查通过后才能另行决定是否授权无训练业务Stage 1；当前仍不运行它，不训练RL。

## 5. 证据入口

- 比较器补充合同：`r20_6g_tsn/configs/jf_r20_channel_aware_profile_comparator_amendment_v1.json`
- 目标盲成本实现：`r20_6g_tsn/research/jf_r20_channel_aware_profile_comparator_cost_v1.py`
- 针对性测试：`r20_6g_tsn/tests/test_jf_r20_channel_aware_profile_comparator_cost_v1.py`
- 机器结果：`r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_comparator_cost_v1/results.json`
