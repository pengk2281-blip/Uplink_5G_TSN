# JF-R20-VQ TDD适配诊断

日期：2026-10-23。状态：`SOURCE_DDDSU_NOT_DIRECTLY_ADMISSIBLE__SU_RESEARCH_ADAPTATION_CONDITIONALLY_READY`。

本轮只做标准来源定位、精确时间网格展开和必要容量计算；0业务样本、0控制器、0优化器、0训练、0确认访问。

## 1. 为什么不能直接沿用Rel-20列出的DDDSU

TR 38.760-1 v0.5.0的RAN1评价假设给出4 GHz、至少100 MHz、30 kHz、`DDDSU`，其特殊时隙为`10D:2G:2U`。这是比任意选择UL symbol数更强的来源，但其原评价带宽和场景不能自动继承到本项目20 MHz InF配置。

在30 kHz下每slot为0.5 ms。把2.5 ms的`DDDSU`展开到与1 ms慢周期的5 ms公倍周期后，每个1 ms周期内的UL symbol数依次为：

`[0, 2, 14, 0, 16]`。

对应的必要数据TB上界为`[0, 3, 27, 0, 31]`。两个慢周期完全没有UL机会，循环边界处最长无UL空档为59248 ticks，即约1.92865 ms。因此它在任何响应、解码、转送和CQF时延之前，就无法对1 ms期限业务提供相位无关的可服务性，也无法满足当前“每1 ms一次CB需求发现”的模型结构。

结论是：`DDDSU`可保留为来源支持的容量/时延敏感性，但不能直接作为本项目混合流主模式。这是“需要适配”的实证，不是标准错误。

## 2. 条件可用的工业上行适配候选

建议下一协议采用重复`SU`的1 ms研究模式：特殊时隙仍保留来源中的`10D:2G:2U`，随后一个完整U slot。这样每1 ms有16个UL symbol，必要数据上界为31 TB/ms，最长无UL空档约0.42865 ms。

该选择解决的是“每个1 ms慢周期必须存在上行机会”，不是为了让RL获胜。它必须明确标为**来源启发的研究适配**，而不是Rel-20规定的InF默认TDD模式。全U的28-symbol配置只适合容量上界敏感性，不作为主场景。

## 3. 仍未闭合的关键点

`SU`只关闭了TDD相位缺口，尚未证明事件数据能及时进入U slot。CB位于S slot末尾；CB响应/调度时延仍未登记，所以不能默认紧随其后的14个U symbol全部对同周期事件可用。数据错误模型和绝对VQ目标也仍未闭合。

下一协议可以先冻结：

- `SU`为主时间候选，`DDDSU`为不直接准入的来源对照；
- 慢配置提前一个1 ms周期生效；
- 主目标为完整到达分母上的事件及时完成量，周期流按优化静态基线保护；
- VQ先只跟踪可精确观测的周期服务债务，事件侧使用公开反馈负载信念，不把未上报真值送给策略。

在实际业务运行前，还需对CB响应时延和无线错误坐标完成来源或显式敏感性冻结。

机器结果：[results.json](../artifacts/jf_r20_vq_tdd_adaptation_diagnostic_v1/results.json)。配置：[jf_r20_vq_tdd_adaptation_diagnostic_v1.json](../configs/jf_r20_vq_tdd_adaptation_diagnostic_v1.json)。实现：[jf_r20_vq_tdd_adaptation_diagnostic_v1.py](../research/jf_r20_vq_tdd_adaptation_diagnostic_v1.py)。
