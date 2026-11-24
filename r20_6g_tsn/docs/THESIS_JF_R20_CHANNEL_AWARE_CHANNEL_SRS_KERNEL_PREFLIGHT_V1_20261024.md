# 信道感知profile：键控相关信道—SRS技术核预检

日期：2026-10-24  
判定：`PASS_KEYED_CORRELATED_CHANNEL_AND_CAUSAL_SRS_KERNEL__BLOCK_INTEGRATED_MESSAGE_ACK_CQF_COST`

## 1. 本轮回答的问题

无训练E1合同已经冻结了InF-DL NLOS大尺度、每UE固定阴影、3 km/h下一步Jakes相关的平坦复高斯Gauss–Markov信道、来源SRS误差和一期配置提前量。本轮只验证这些约束能否实现为：

1. 动作无关、调用顺序无关的可复现外生信道；
2. 具有正确单位功率边缘分布和一步相关性的时间过程；
3. 符合`H_tilde=gamma*(H+E)`的SRS估计；
4. 在线仅暴露上一测量估计及年龄，不泄露真实应用时信道或未来信息。

本轮不生成业务流、不映射BLER、不运行控制器、不读取及时率等业务终点，也不训练任何模型。

## 2. 实现合同

- UE位置在`300 m × 150 m`厂房内按键控均匀坐标生成，距中央aNB至少1 m；
- 大尺度采用InF-DL NLOS路径损耗，每UE固定一次`N(0,7.2²)` dB阴影；
- 主功率分支为20 MHz固定PSD，SRS占48 PRB；
- 小尺度信道为单位方差复Gauss–Markov过程：`H[t+1]=rho H[t]+sqrt(1-rho²)W[t+1]`；
- `rho=J0(2πf_D·1 ms)`，4 GHz、3 km/h下为`0.9987802148`；
- SRS误差采用`Delta=9 dB`和大尺度平均SRS SINR计算，估计为`H_tilde=gamma(H+E)`；
- 决策epoch `t`只获得该决策边界前已完成的epoch `t` SRS估计，用于epoch `t+1`动作，应用年龄固定为1 ms；
- UE位置、阴影、初始信道、逐epoch创新和估计误差均由不含profile动作的SHA-256键生成。控制器枚举次序不会改变外生世界。

真实信道、估计误差和应用时信道只存在于技术诊断记录；后续业务集成必须只向控制器传递`PublicSrsObservation`。

## 3. 预注册统计预检

独立技术命名空间使用2条技术带，每条4096个UE，共8192条路径；该命名空间与开发、Beta探针、Poisson控制、评价和确认命名空间均不同。统计容差在运行前写入预检配置，仅用于发现实现错误，不作为科学置信区间或业务终点。

主要结果：

| 检查量 | 目标 | 实测 |
|---|---:|---:|
| 复信道均值模 | 0 | 0.005064 |
| 平均信道功率 | 1 | 1.002291 |
| 一步相关系数 | 0.998780 | 0.999281−0.000355j |
| 一步相关绝对误差 | 0 | 0.000614 |
| 固定阴影均值 | 0 dB | −0.010877 dB |
| 固定阴影标准差 | 7.2 dB | 7.318242 dB |
| 归一化SRS误差功率 | 1 | 0.975029 |
| 估计—应用相关绝对误差 | 0 | 0.000742 |

所有预注册容差均通过。额外反例测试确认：先查询未来epoch不会改变过去公开观测；正序、逆序和插入无关UE查询得到相同结果；不同profile动作共享同一信道指纹；公开观测字段不含真实测量信道、真实应用信道、估计误差或未来字段。

## 4. 结论边界

本轮证明的是**信道与SRS观测技术核按冻结研究抽象正确实现**。它没有证明：

- 三个profile在完整业务上存在可利用的自适应差距；
- SRS信息足以优于固定profile、OLLA或短规划；
- VQ具有独立增量；
- 学习或RL具有增量、唯一性或必要性。

特别地，`rho≈0.9988`说明主场景信道变化很慢。技术核通过并不会自动产生RL空间，反而要求后续用强规则和短规划认真检验可部署自适应价值。

## 5. 下一步

唯一合理的下一步是把已验证信道/SRS核和profile装箱器接入现有消息—ACK—CQF服务路径，构造不读取业务终点的最小集成轨迹，并测量完整一阶规则、OLLA和`9×9`两期规划组件的目标盲运行成本。只有集成语义和1200秒成本门通过后，才能决定是否授权无训练Stage 1；不能由本轮直接进入业务E1、VQ或训练。

## 6. 证据入口

- 协议：`r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json`
- 技术预检配置：`r20_6g_tsn/configs/jf_r20_channel_aware_channel_srs_kernel_preflight_v1.json`
- 实现：`r20_6g_tsn/research/jf_r20_channel_aware_channel_srs_kernel_v1.py`
- 测试：`r20_6g_tsn/tests/test_jf_r20_channel_aware_channel_srs_kernel_v1.py`
- 机器结果：`r20_6g_tsn/artifacts/jf_r20_channel_aware_channel_srs_kernel_v1/results.json`
