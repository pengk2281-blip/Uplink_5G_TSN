# JF-R20-VQ SU端点时序诊断

日期：2026-10-23。状态：`NONZERO_CAUSAL_SU_TIMING_REGION_EXISTS__RESPONSE_VALUE_AND_ERROR_MODEL_STILL_UNCLOSED`。

本诊断在冻结的`SU`研究适配上，只计算一条消息在首次接入和首次数据均成功、无竞争、无CQF拥塞时的最早完整端点。CB占用S slot最后两个UL symbol；数据只能使用随后完整U slot中的连续两个symbol；保留decode 1096 ticks、无线到网关1536 ticks、严格下一CQF边界及每跳一个125 μs周期。响应时延从1 tick开始，不使用零时延默认。

## 1. 精确结果

|应用期限|路径跳数|最大可行CB响应时延|
|---:|---:|---:|
|1 ms|1|6592 ticks，约0.2146 ms|
|1 ms|2|2208 ticks，约0.0719 ms|
|1 ms|3–6|不存在正可行区|
|2 ms|1|约1.2146 ms|
|2 ms|2|约1.0719 ms|
|2 ms|3–6|约0.4286 ms|
|5 ms|1|约4.2146 ms|
|5 ms|2|约4.0719 ms|
|5 ms|3–6|约3.4286 ms|

因此，`SU`场景存在非零因果可行区，但1 ms端到端业务只在短路径和很快响应下成立。3–6跳的1 ms单元即使响应只延迟1 tick也不可行，不能在后续算法实验中把这部分不可避免失期归因于控制器。

2 ms和5 ms三类在1–6跳均保留正区，足以证明后继不是整体时序不可行；但这只是乐观必要条件，不等于随机接入、无线可靠性或业务合同已经可行。

## 2. 对E1的影响

E1-A的“至少一个主类/路径存在非零因果完成容量”已经条件通过。剩余真正阻断项是：

1. Rel-20材料只说明在timer内收到正响应，未给出可直接采用的统一CB响应时延；R19/M0的UE准备或既有CG时延不能冒充该数值。
2. `p_det`和`p_data`仍无来源校准；必须作为有来源数值或预登记敏感性坐标。
3. 新`SU`时间网格尚未接入消息服务核，仍需用本表作实现反例验证。

因此下一步不是运行E1-B，而是冻结一个有限、明确标为条件敏感性的响应/错误坐标集合，并实现最小`SU`服务适配器。论文主张应区分：1 ms短路径条件结果、2/5 ms全跳数主结果，以及不可行单元。

机器结果：[results.json](../artifacts/jf_r20_vq_su_endpoint_timing_diagnostic_v1/results.json)。配置：[jf_r20_vq_su_endpoint_timing_diagnostic_v1.json](../configs/jf_r20_vq_su_endpoint_timing_diagnostic_v1.json)。实现：[jf_r20_vq_su_endpoint_timing_diagnostic_v1.py](../research/jf_r20_vq_su_endpoint_timing_diagnostic_v1.py)。
