# 信道感知CG：绝对链路预算、SRS账本与估计误差预检v1

日期：2026-10-24  
判定：`PASS_SOURCE_QUALIFIED_SRS_ERROR_ENVELOPE__PRIMARY_OBSERVATION_NOT_DESTROYED__BLOCK_PROFILE_SEPARABILITY`

## 1. 本轮回答的问题

上一轮只证明既往SRS在时间上未必过期，却把采样误差设为零，也没有给SRS付无线资源。本轮只做目标盲物理诊断：闭合单aNB研究切片的条件绝对UL链路预算，把SRS写入固定768 PRB-symbol/ms总账，并采用Rel-20/6GR工作稿给出的SRS估计误差模型。没有生成业务、计算BLER、比较控制器或训练RL。

## 2. 来源与边界

TR 38.901 V19.1.0给出InF LOS与InF-DL NLOS路径损耗：

- `PL_LOS=31.84+21.5log10(d3D)+19log10(fc)`，阴影标准差4.3 dB；
- `PL_InF-DL=max(PL_LOS,18.6+35.7log10(d3D)+20log10(fc))`，阴影标准差7.2 dB；
- 模型适用距离从1 m开始；InF校准表使用单元垂直极化各向同性天线。

Rel-20/6GR工作稿把4 GHz以下aNB接收机噪声系数5 dB、UE 23 dBm作为评价基线，并把SRS comb 2/4/8作为研究起点。其SRS估计示例为

`H_tilde=gamma(H+E)`，`E~CN(0,sigma_E^2)`，`gamma=sqrt(1/(1+sigma_E^2))`，`sigma_E^2=1/(SINR*Delta)`，`Delta=9 dB`。

同一材料的系统级CSI获取表以5 ms为最短SRS周期、4 ms为最小测量到应用延迟，同时允许报告其他配置或使用非周期SRS。因此本项目1 ms周期/1 ms提前量继续保留为**工业研究适配主分支**，另把5 ms/4 ms登记为来源基线敏感性；二者不能混称。

绝对预算仍有明确边界：单aNB研究切片按定义没有小区间干扰，天线采用0 dBi参考单元，实施损耗为0。它是噪声受限技术包络，不是现场覆盖认证。功率同时报告UE可把23 dBm用于当前分配的全功率上界，以及把23 dBm均匀铺在20 MHz上的固定PSD参考；后者是保守研究分支，不是规范规定的功控算法。

## 3. 链路预算结果

在中央aNB到厂房角点167.705 m、InF-DL NLOS中值路径损耗下，路径损耗为110.058 dB。12 PRB数据profile的噪声受限SNR为：

| 分支 | 中值阴影 | `+2 sigma`阴影 |
|---|---:|---:|
| 23 dBm全功率上界 | 15.588 dB | 1.188 dB |
| 20 MHz固定PSD参考 | 8.932 dB | -5.468 dB |

这说明当前几何既不是“全覆盖都极高SNR”，也没有在技术上整体失联；边缘、NLOS和阴影足以跨越宽SNR区间。但SNR不是BLER，以上结果不能证明任何profile优于另一个profile。

## 4. SRS固定资源账本

SRS覆盖48 PRB、每次1符号。按实际占用RE计费的下界为`48/comb` PRB-symbol/次；不假定PUSCH复用时，整符号独占上界为48 PRB-symbol/次。

| comb | 周期 | 精确RE等价/epoch | 总账占比 | 整符号独占/epoch | 总账占比 |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.5 ms | 48 | 6.25% | 96 | 12.50% |
| 2 | 1 ms | 24 | 3.125% | 48 | 6.25% |
| 2 | 2 ms | 12 | 1.5625% | 24 | 3.125% |
| 4 | 0.5 ms | 24 | 3.125% | 96 | 12.50% |
| **4** | **1 ms** | **12** | **1.5625%** | **48** | **6.25%** |
| 4 | 2 ms | 6 | 0.78125% | 24 | 3.125% |
| 8 | 0.5 ms | 12 | 1.5625% | 96 | 12.50% |
| 8 | 1 ms | 6 | 0.78125% | 48 | 6.25% |
| 8 | 2 ms | 3 | 0.390625% | 24 | 3.125% |

主分支还有一个重要装箱效应。若在14个U符号中为SRS独占任一完整符号，三个注册profile的持续时间2/4/6符号均为偶数；阻塞符号把时间轴分成一奇一偶两个区段，每个频率列至少留下一个无法使用的符号。`12 PRB x 2 symbol`矩形能够达到该上界，所以结论是精确的：数据profile上限从28降为24，少4个TB，即有效损失96 PRB-symbol。它高于48 PRB-symbol的名义整符号面积，更是12 PRB-symbol精确RE数的8倍。

因此SRS不能继续免费。若以后采用精确RE复用，必须先取得来源合格的SRS/PUSCH重叠或rate-matching规则并重新计算TBS；不能直接把12 PRB-symbol从标量总账中减掉后声称装箱合法。

## 5. 现实估计误差与老化叠加

把48 PRB噪声受限预算条件性地作为SRS底层SINR，并按来源误差模型计算。在167.705 m、InF-DL NLOS边缘：

| 阴影/功率分支 | SRS SINR | 估计相关`gamma` | 1–2 ms、3 km/h应用相关范围 | 4–9 ms、3 km/h来源基线范围 |
|---|---:|---:|---:|---:|
| 中值/全功率 | 9.567 dB | 0.9931 | 0.9919–0.9883 | 0.9738–0.8974 |
| 中值/固定PSD | 8.932 dB | 0.9920 | 0.9908–0.9872 | 0.9728–0.8964 |
| `+2 sigma`/全功率 | -4.833 dB | 0.8503 | 0.8493–0.8462 | 0.8338–0.7683 |
| `+2 sigma`/固定PSD | -5.468 dB | 0.8324 | 0.8313–0.8283 | 0.8162–0.7521 |

这里“应用相关”是根据独立估计误差假设推导的`gamma x J0(2*pi*f_D*tau)`，不是协议直接给出的性能指标。结果只说明：加入来源合格的估计误差后，3 km/h主分支的观测没有被立即摧毁；边缘阴影下误差已经不可忽略。它仍不能证明离散profile可区分、可稳定选对，更不能证明RL有价值。

## 6. 科学结论与下一步

本轮关闭了三个技术问题：

1. 单aNB噪声受限研究切片有可审计的绝对链路量级；
2. SRS资源不是零，主配置在保守合法装箱下会把28个数据TB降到24个；
3. Rel-20/6GR已有可采用的SRS误差模型，主分支在该模型下仍保留有限信道信息。

尚未关闭、且现在最值得做的是**有限profile稳健性与动作可分性预检**：对CBS映射差设置前瞻处理（例如排除大差值profile并完整报告覆盖损失），再用绑定EESM曲线检查在链路—估计包络内是否真的存在两个以上具有不同最优区间的profile。若完美或来源误差上界下都只有一个profile支配，其信道自适应价值应停止；只有出现稳健交叉，才值得建立最小业务E1。训练、VQ和RL仍关闭。

## 7. 复现入口

- 链路/SRS合同：`r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json`
- 链路/SRS计算：`r20_6g_tsn/research/jf_r20_channel_aware_link_srs_ledger_v1.py`
- 估计误差合同：`r20_6g_tsn/configs/jf_r20_channel_aware_srs_estimation_envelope_v1.json`
- 估计误差计算：`r20_6g_tsn/research/jf_r20_channel_aware_srs_estimation_envelope_v1.py`
- 机器结果：`r20_6g_tsn/artifacts/jf_r20_channel_aware_link_srs_ledger_v1/results.json`、`r20_6g_tsn/artifacts/jf_r20_channel_aware_srs_estimation_envelope_v1/results.json`
- 测试：`r20_6g_tsn/tests/test_jf_r20_channel_aware_link_srs_ledger_v1.py`、`r20_6g_tsn/tests/test_jf_r20_channel_aware_srs_estimation_envelope_v1.py`

