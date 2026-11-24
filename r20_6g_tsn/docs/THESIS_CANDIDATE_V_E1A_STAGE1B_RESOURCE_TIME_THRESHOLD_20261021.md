# 候选V E1-A第一阶段B：资源粒度与时序阈值

日期：2026-10-21  
判定：**`BLOCK_PHYSICAL_CB_TO_M0_MAPPING__POPULATION_MINIMUM_PASSED`**  
范围：无训练、无业务仿真；只把连续的CB成本与响应时延压缩成会改变M0完整报文终点的离散阈值。

## 1. 为什么必须在数值运行前补这一门

第一阶段A已经证明接入层上`q=1/2`在`n=2`时可区分，但它假定低根少配一个CB选择能释放有用的数据资源。完整消息终点只在资源释放跨过一个数据TB机会或响应时延跨过一个可用窗口时改变。若不先检查这些阈值，给`c_cb`或`L_rsp`任意单点会把连续参数差误写成业务增益。

## 2. 资源粒度阈值

当前M0一个数据TB机会固定占

\[
c_{data}=12\ \mathrm{RB}\times2\ \mathrm{symbols}=24\ \mathrm{PRB\!\cdot symbol}.
\]

若一个慢周期总预算为`B_ul`，可容纳的数据TB数是

\[
d(q)=\left\lfloor\frac{B_{ul}-q c_{cb}}{24}\right\rfloor.
\]

低根中`q=1`相对`q=2`产生完整服务杠杆的必要条件是`d(1)>d(2)`。在当前四lane满预算`B_ul=96`下，令`r=c_cb/24`，则

\[
d(1)=\lfloor4-r\rfloor,\qquad d(2)=\lfloor4-2r\rfloor.
\]

当`0<r<=1/2`，二者都等于3；多出的第二个CB选择虽然消耗资源，却没有再挤掉或释放一个整数数据TB机会。只有`c_cb>12 PRB-symbol`等跨过下一资源断点时，`q=1/2`才可能在该窗口产生不同的数据TB数。

6GR RAN2材料仅给出CB-PUSCH采用典型Msg3配置（1或2 PRB、QPSK），没有冻结持续符号数。若直接沿用M0的2符号窗口，一个CB选择至多占`2 RB x 2 symbols=4 PRB-symbol`，即`r<=1/6`；`q=1`和`q=2`都只把四个数据lane降为三个，故低根释放第二个选择不会增加完整数据TB机会。这是**条件推论**，不是规范给出的CB持续时间。

5G NR TS 38.214的默认PUSCH时域资源表包含14符号分配，因此“2 PRB × 14符号 = 28 PRB-symbol”作为前代PUSCH配置在物理上可构造，并落入后继完整端点见证区间`24<c_cb<=36`。但6GR CB-BSR工作稿没有冻结具体时域分配行；该事实只能支持**可行性**，不能把28写成6GR默认值或部署代表值。

因此目前不能用“每个CB选择等于一个lane”的方便映射启动M0；那会把至多4 PRB-symbol无依据放大成24 PRB-symbol并人为制造正值。可接受的后继只有：

- 找到独立的CB持续符号/资源复用依据；或
- 把`d(1),d(2)`作为离散相图轴，报告哪些资源断点存在价值，不把任何断点称为典型部署；或
- 有来源地定义跨多个机会的累计PRB-symbol账本，再检验小额CB开销是否长期累积成完整TB机会。

第三项会把问题变成跨周期预算控制，必须另立映射，不能静默改变当前逐窗口资源守恒。

## 3. 响应时序阈值

当前事件在10.5 ms生成、16.5 ms截止。严格CQF链下，索引31的传输仍可在16.0 ms完成应用交付，索引32最早16.625 ms，已经超时。因此最后一个有用数据窗口是31。

一个事件UE的每个TB最多携带31 byte新数据，故100/150/200 byte分别至少需要

\[
k(100)=4,\quad k(150)=5,\quad k(200)=7
\]

个成功TB。每个UE每窗最多发送一个TB。若CB正响应后第一个可用数据窗口为`j_ready`，即使所有无线传输成功，完成的必要条件也是

\[
32-j_{ready}\ge k(s).
\]

所以：

| 事件大小 | 最晚首个可用数据窗口 | 对应最晚决策时刻 |
|---|---:|---:|
| 100 byte | 28 | 14.018 ms |
| 150 byte | 27 | 13.447 ms |
| 200 byte | 25 | 12.447 ms |

这只是单UE、全成功、无竞争的必要边界；加入无线失败、周期流竞争和CQF容量后只会更严格。来源当前只说“在定时器内收到正响应则成功”，没有冻结该响应落在哪个M0窗口，因此不能挑选`j_ready=22`作为默认值。

## 4. 更新后的科学状态

- **已通过**：工业最小多UE人口有独立来源；接入层有状态动作分离；资源和时延均可化为明确阈值。
- **仍未知**：来源支持的CB资源持续时间、响应窗口和检测曲线；完整终点上的`Delta_L/Delta_H`。
- **当前阻断**：直接数值M0扩展。阻断原因已不再是“只有一个事件源”，而是CB物理资源/时序尚不能无偏地映射到M0整数TB机会。

判定保持候选V为理论相图候选，不进入训练。若后续来源表明`d(1)=d(2)`且不存在合规累计账本，则第一阶段A的低根受保护机制在当前M0被吸收，应判`STOP_ENDPOINT_ABSORBS_ACCESS_VALUE`，而不是扩大CB成本追正号。

后继第一阶段C已遍历完整端点等价类：120个单元中仅17个全成功见证通过，且全部位于`(d_L,d_H)=(2,1)`；进一步把碰撞、检测和0.9无线成功率放回后，最优单尺寸也要求高并发根权重超过93.69%，当前等概率尺寸混合要求超过95.01%。最终审定见`r20_6g_tsn/artifacts/thesis_candidate_v_e1a_stage1c_endpoint_class_witness_v1/INTERPRETATION.md`。

## 5. 证据入口

- `r20_6g_tsn/configs/thesis_message_service_v1.json`；
- `r20_6g_tsn/research/thesis_message_service_v1/engine.py`；
- `r20_6g_tsn/research/thesis_message_service_v1/controls.py`；
- `docs/literature/standards/selected_20260929/R2-2606038.txt`，CB-PUSCH典型Msg3配置及响应/重试语义；
- `docs/literature/standards/selected_20260929/38760-1-050_cl.txt`，CB-BSR时延、尝试、开销和系统负载评价项；
- `r20_6g_tsn/docs/THESIS_CANDIDATE_V_EVENT_POPULATION_SOURCE_AUDIT_20261021.md`；
- `r20_6g_tsn/docs/THESIS_CANDIDATE_V_E1A_STAGE1_ALGEBRAIC_RESULT_20261021.md`。
- 3GPP TS 38.214 V15.3.0，表6.1.2.1.1-2：<https://www.etsi.org/deliver/etsi_ts/138200_138299/138214/15.03.00_60/ts_138214v150300p.pdf>。
