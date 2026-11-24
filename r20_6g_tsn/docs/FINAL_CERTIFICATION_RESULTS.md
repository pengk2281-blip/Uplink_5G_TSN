# 最终held-out封口认证

本阶段在 Stage8C-Gated 完整封存且训练准入失败后，按用户明确授权执行。首次读取原六条认证trace，没有训练、参数调整、选seed/模型或新增场景。

**G8=false；RL条件性必要性仍未成立；8C-5/V3不开放；全部算法搜索结束。**

执行66个完整回放：六family×五冻结规则，加六family×两个冻结learned方法×三已有seed。证据检查=True。

本次为单独登记的最终证据封口认证，不是原3C成功开发后五训练seed的G8性能认证；没有替换历史失败门槛。

## 冻结Teacher与组件对照

Teacher独立长期增量预注册判据=False；通过同一核心终点=[]；on-time相对H安全=True。

|比较|指标|等权效应均值（正=Teacher更好）|未调整95%|九比较调整区间|全部family非负|
|---|---|---:|---|---|---|
|H|average_excess|0.078472|[0.014079, 0.142866]|[-0.038143, 0.195088]|True|
|H|worst_flow_miss|0.125000|[-0.094505, 0.344505]|[-0.272522, 0.522522]|True|
|H|time_excess|0.045082|[-0.070805, 0.160969]|[-0.164788, 0.254952]|True|
|EWMA_O|average_excess|-0.018403|[-0.063218, 0.026412]|[-0.099563, 0.062757]|False|
|EWMA_O|worst_flow_miss|0.000000|[0.000000, 0.000000]|[0.000000, 0.000000]|True|
|EWMA_O|time_excess|0.012664|[-0.016183, 0.041510]|[-0.039577, 0.064904]|True|
|Cumulative_O|average_excess|-0.017361|[-0.063568, 0.028846]|[-0.101041, 0.066319]|False|
|Cumulative_O|worst_flow_miss|0.000000|[0.000000, 0.000000]|[0.000000, 0.000000]|True|
|Cumulative_O|time_excess|0.020367|[-0.028210, 0.068944]|[-0.067606, 0.108339]|True|

EWMA/Cumulative平均信号与累积Z尺度不同，保留相同Y/H/O信息；这不是纯表示贡献认证。固定六family、短trace和每family单TB磁带，只支持本认证范围的有限结果。Student-t区间依赖小样本近似，不推断全网络或无限时域。

## 冻结学习策略全部seed

|方法|seed|Teacher NI通过配置数|H错误|student online O调用|mean on-time|mean excess|mean worst|mean time-excess|mean satisfied|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Frozen_RL|42|1/6|0|0|0.503373|0.483403|0.833333|0.041507|0.250000|
|Frozen_RL|7|1/6|0|0|0.503373|0.483403|0.833333|0.064254|0.250000|
|Frozen_RL|19|1/6|0|0|0.503373|0.483403|0.833333|0.041507|0.250000|
|Frozen_BC|42|1/6|0|0|0.497421|0.487569|0.833333|0.065621|0.250000|
|Frozen_BC|7|1/6|0|0|0.497421|0.487569|0.833333|0.065621|0.250000|
|Frozen_BC|19|1/6|0|0|0.497421|0.487569|0.833333|0.065621|0.250000|

NI沿用4N五margin：on-time1pp、avg-excess.005、worst1pp、time-excess.0001、satisfied零损失，全部同时满足才通过。没有将同一trace的三个训练seed当成三个独立环境。

## 全部配置终点

|配置|方法|seed|on-time|positive avg-excess|worst miss|time-excess|satisfied|NI|
|---|---|---:|---:|---:|---:|---:|---:|---|
|cert-availability|Frozen_RL|19|7/16|0.541667|1.000000|0.000000|0.000000|False|
|cert-availability|Frozen_RL|42|7/16|0.541667|1.000000|0.000000|0.000000|False|
|cert-availability|Frozen_RL|7|7/16|0.541667|1.000000|0.000000|0.000000|False|
|cert-availability|Frozen_BC|19|7/16|0.541667|1.000000|0.000000|0.000000|False|
|cert-availability|Frozen_BC|42|7/16|0.541667|1.000000|0.000000|0.000000|False|
|cert-availability|Frozen_BC|7|7/16|0.541667|1.000000|0.000000|0.000000|False|
|cert-availability|Cumulative_O|None|7/16|0.416667|0.750000|0.007548|0.000000|reference|
|cert-availability|EWMA_O|None|7/16|0.416667|0.750000|0.007548|0.000000|reference|
|cert-availability|H|None|7/16|0.541667|1.000000|0.000000|0.000000|reference|
|cert-availability|RawVQ|None|7/16|0.458333|0.750000|0.000000|0.000000|reference|
|cert-availability|Teacher|None|7/16|0.458333|0.750000|0.000000|0.000000|reference|
|cert-joint|Frozen_RL|19|6/20|0.637500|1.000000|0.000000|0.000000|False|
|cert-joint|Frozen_RL|42|6/20|0.637500|1.000000|0.000000|0.000000|False|
|cert-joint|Frozen_RL|7|6/20|0.637500|1.000000|0.000000|0.000000|False|
|cert-joint|Frozen_BC|19|6/20|0.637500|1.000000|0.000000|0.000000|False|
|cert-joint|Frozen_BC|42|6/20|0.637500|1.000000|0.000000|0.000000|False|
|cert-joint|Frozen_BC|7|6/20|0.637500|1.000000|0.000000|0.000000|False|
|cert-joint|Cumulative_O|None|6/20|0.575000|1.000000|0.114652|0.000000|reference|
|cert-joint|EWMA_O|None|7/20|0.543750|1.000000|0.000000|0.000000|reference|
|cert-joint|H|None|6/20|0.637500|1.000000|0.000000|0.000000|reference|
|cert-joint|RawVQ|None|7/20|0.543750|1.000000|0.000000|0.000000|reference|
|cert-joint|Teacher|None|7/20|0.543750|1.000000|0.000000|0.000000|reference|
|cert-normal|Frozen_RL|19|12/12|0.000000|0.000000|0.000000|1.000000|True|
|cert-normal|Frozen_RL|42|12/12|0.000000|0.000000|0.000000|1.000000|True|
|cert-normal|Frozen_RL|7|12/12|0.000000|0.000000|0.000000|1.000000|True|
|cert-normal|Frozen_BC|19|12/12|0.000000|0.000000|0.000000|1.000000|True|
|cert-normal|Frozen_BC|42|12/12|0.000000|0.000000|0.000000|1.000000|True|
|cert-normal|Frozen_BC|7|12/12|0.000000|0.000000|0.000000|1.000000|True|
|cert-normal|Cumulative_O|None|12/12|0.000000|0.000000|0.000000|1.000000|reference|
|cert-normal|EWMA_O|None|12/12|0.000000|0.000000|0.000000|1.000000|reference|
|cert-normal|H|None|12/12|0.000000|0.000000|0.000000|1.000000|reference|
|cert-normal|RawVQ|None|12/12|0.000000|0.000000|0.000000|1.000000|reference|
|cert-normal|Teacher|None|12/12|0.000000|0.000000|0.000000|1.000000|reference|
|cert-phase-boundary|Frozen_RL|19|8/12|0.400000|1.000000|0.000000|0.500000|False|
|cert-phase-boundary|Frozen_RL|42|8/12|0.400000|1.000000|0.000000|0.500000|False|
|cert-phase-boundary|Frozen_RL|7|8/12|0.400000|1.000000|0.000000|0.500000|False|
|cert-phase-boundary|Frozen_BC|19|8/12|0.400000|1.000000|0.000000|0.500000|False|
|cert-phase-boundary|Frozen_BC|42|8/12|0.400000|1.000000|0.000000|0.500000|False|
|cert-phase-boundary|Frozen_BC|7|8/12|0.400000|1.000000|0.000000|0.500000|False|
|cert-phase-boundary|Cumulative_O|None|8/12|0.225000|0.500000|0.000000|0.000000|reference|
|cert-phase-boundary|EWMA_O|None|8/12|0.225000|0.500000|0.000000|0.000000|reference|
|cert-phase-boundary|H|None|8/12|0.400000|1.000000|0.000000|0.500000|reference|
|cert-phase-boundary|RawVQ|None|8/12|0.225000|0.500000|0.000000|0.000000|reference|
|cert-phase-boundary|Teacher|None|8/12|0.225000|0.500000|0.000000|0.000000|reference|
|cert-recovery|Frozen_RL|19|7/16|0.606250|1.000000|0.000000|0.000000|False|
|cert-recovery|Frozen_RL|42|7/16|0.606250|1.000000|0.000000|0.000000|False|
|cert-recovery|Frozen_RL|7|7/16|0.606250|1.000000|0.000000|0.000000|False|
|cert-recovery|Frozen_BC|19|7/16|0.606250|1.000000|0.000000|0.000000|False|
|cert-recovery|Frozen_BC|42|7/16|0.606250|1.000000|0.000000|0.000000|False|
|cert-recovery|Frozen_BC|7|7/16|0.606250|1.000000|0.000000|0.000000|False|
|cert-recovery|Cumulative_O|None|8/16|0.418750|1.000000|0.000000|0.000000|reference|
|cert-recovery|EWMA_O|None|8/16|0.418750|1.000000|0.000000|0.000000|reference|
|cert-recovery|H|None|7/16|0.606250|1.000000|0.000000|0.000000|reference|
|cert-recovery|RawVQ|None|8/16|0.512500|1.000000|0.000000|0.000000|reference|
|cert-recovery|Teacher|None|8/16|0.512500|1.000000|0.000000|0.000000|reference|
|cert-stress|Frozen_RL|19|5/28|0.715000|1.000000|0.249042|0.000000|False|
|cert-stress|Frozen_RL|42|5/28|0.715000|1.000000|0.249042|0.000000|False|
|cert-stress|Frozen_RL|7|5/28|0.715000|1.000000|0.385527|0.000000|False|
|cert-stress|Frozen_BC|19|4/28|0.740000|1.000000|0.393724|0.000000|False|
|cert-stress|Frozen_BC|42|4/28|0.740000|1.000000|0.393724|0.000000|False|
|cert-stress|Frozen_BC|7|4/28|0.740000|1.000000|0.393724|0.000000|False|
|cert-stress|Cumulative_O|None|6/28|0.690000|1.000000|0.185946|0.000000|reference|
|cert-stress|EWMA_O|None|5/28|0.715000|1.000000|0.254379|0.000000|reference|
|cert-stress|H|None|5/28|0.715000|1.000000|0.456438|0.000000|reference|
|cert-stress|RawVQ|None|6/28|0.690000|1.000000|0.240845|0.000000|reference|
|cert-stress|Teacher|None|6/28|0.690000|1.000000|0.185946|0.000000|reference|

所有flow分母、miss、U积分、Z/Y、availability和完整终点在 runs/*.json，没有丢弃未送达packet。因果observer投影与H合法性均核查。

## 最终状态

G1～G7=true；G8=false；4N、Final-RL与Gated负结果不改判。自由度不自动证明RL必要；Pareto O支配不是C1全部安全或未来SLA最优。当前题目只能按机制与适用边界研究表述，不宣称RL独立性能贡献。

held-out在Gated分支期间封存；分支封存后首次按本轮授权执行本认证，现已使用，不能再称“从未使用”。认证证据封存后不再反馈开发、训练或新算法搜索。
