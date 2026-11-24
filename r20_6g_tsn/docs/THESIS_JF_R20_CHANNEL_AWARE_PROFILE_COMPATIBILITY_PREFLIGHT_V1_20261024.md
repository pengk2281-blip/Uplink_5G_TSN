# 信道感知CG profile：目标盲兼容性预检v1

日期：2026-10-24  
判定：`PASS_TARGET_BLIND_PROFILE_COMPATIBILITY__SRS_AGING_STILL_BLOCKS_E1`

## 1. 本轮回答的问题

本轮只回答：在不读取信道、业务到达、期限终点或算法结果的前提下，固定24 PRB-symbol总账本能否形成多个可容纳当前32字节L2 PDU、并能进入公开EESM实现的有限profile。它不回答哪一个profile更可靠，也不证明自适应、VQ、学习或RL有价值。

## 2. 关键实现修正

CTTC 5G-LENA分支`5g-lena-v5.1.y`已绑定到提交`cedceadda17392c90587fb9400eb9b1f8c236713`及四个源文件SHA-256。其`NrAmc::CalculateTbSize`头文件明确说明，该函数使用连续计算、扣除PHY CRC并采用LTE式散布DMRS，**不是TS 38.214离散TBS算法**。因此本预检没有调用该函数：

- TBS独立按TS 38.214 V19.2.0第6.1.4.2和5.1.3.2节计算；
- MCS Table 1使用标准的`Qm`及`R×1024`整数；
- base graph、码块分段及CBS曲线选择复现绑定版本的`NrEesmErrorModel`；
- 5G-LENA的CBS映射不是“精确CBS才可用”，而是优先选不大于计算CBS的最大已仿真曲线，没有下界时取最小曲线。本轮允许该**实现自身的公开规则**，但逐profile记录实际映射和差值，禁止静默替换。

这修正了上一轮“必须精确CBS命中、不得借用相邻曲线”的过严表述，也避免把5G-LENA近似TBS误当标准TBS。

## 3. 冻结输入

- 30 kHz、20 MHz、单层、MCS Table 1的全部0—28索引；
- 当前数据单元的固定总账本：`12 RB × 2 symbol = 24 PRB-symbol`；
- 只枚举其有限时间—频率分解：`12×2`、`6×4`、`4×6`；
- 沿用当前已核对切片的一符号type-1 DMRS、每PRB 6 RE开销，其他开销为0；
- 负载为20字节应用数据加12字节L2开销，共32字节；
- 未读取InF信道、随机种子、BLER结果、业务流、截止期限、奖励或策略输出。

这里的DMRS配置是当前研究切片的继承条件，不宣称为Rel-20唯一默认配置。后继动作集仍须与最终RRC/PUSCH合同一起冻结。

## 4. 结果

| 项目 | 结果 |
|---|---:|
| 原始profile | 87 |
| 同时满足TBS≥256 bit且存在非零EESM CBS曲线映射 | 65 |
| 结构非支配profile | 64 |
| 保留形状 | `12×2`、`6×4`、`4×6` |
| 精确CBS曲线命中 | 0 |
| 按绑定实现完成的显式CBS映射 | 65 |

三个形状分别保留21、22、22个profile：`12×2`为MCS 8—28，另两种为MCS 7—28。22个淘汰项全部因为TBS不足256 bit，不是读取链路结果后筛除。唯一结构支配发生在同MCS 8下：`4×6`的TBS不高于更短形状，故被删除。

CBS映射差值中位数为32 bit，59/65不超过64 bit；最大差值656 bit，且有3项超过128 bit。没有一个profile精确命中已仿真CBS。这不构成接口失败，因为它正是绑定5G-LENA实现的公开量化规则；但它限制了结果精度主张，后续必须完整报告映射差值，并对大差值profile做预注册排除或敏感性，而不能事后按业务收益选择。

当前项目的`12×2, MCS 12`由`N_RE=216`得到`N_info=366.1875 bit`、精确TBS 368 bit；编码后计算CBS为520 bit，绑定EESM实现映射到456 bit曲线。该例同时说明了“标准TBS”和“EESM曲线量化”是两个独立步骤。

## 5. 判定边界与下一步

兼容性门通过：动作不再是无法承载小包或没有公开曲线入口的伪自由度，而且固定账本下保留了多个时间—容量取舍。**这仍不是自适应价值证据**：没有信道过程和因果SRS观测时，无法知道不同profile是否在可部署信息下应当切换。

下一步优先级保持为：

1. 前瞻冻结主InF子场景及少量敏感性场景；
2. 冻结SRS周期、估计误差、量化、年龄与配置生效时序；
3. 在看业务终点前，用曲线映射差值形成有限profile包络并做目标盲成本/因果预检；
4. 之后才允许小预算无训练E1，依次比较稳健固定profile、目标TBLER/OLLA、VQ-DPP/MaxWeight和短MPC；只有留下登记的残差价值才进入学习和RL。

本轮0业务重放、0训练更新、0评价/确认访问。

## 6. 复现入口

- 配置：`r20_6g_tsn/configs/jf_r20_channel_aware_profile_compatibility_v1.json`
- 实现：`r20_6g_tsn/research/jf_r20_channel_aware_profile_compatibility_v1.py`
- 测试：`r20_6g_tsn/tests/test_jf_r20_channel_aware_profile_compatibility_v1.py`
- 机器结果：`r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_compatibility_v1/results.json`

