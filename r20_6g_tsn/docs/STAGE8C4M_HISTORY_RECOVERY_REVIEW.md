# History与恢复审查

|Split|Instant p MAE|History p MAE|Instant class accuracy|History class accuracy|
|---|---:|---:|---:|---:|
|parent/4j-A0B3-aligned0-480|0.09332|0.03348|42.6389%|67.1528%|
|parent/4j-A0B3-class-separated-640|0.45082|0.10026|33.3333%|34.4444%|
|parent/4j-A1B1-aligned0-continuous|0.22350|0.09381|33.4722%|41.8056%|
|parent/4j-A1B3-class-separated-480|0.11217|0.03677|35.3472%|60.5556%|
|transition/low-high-low|0.07692|0.04532|8.8021%|31.4063%|
|transition/high-low-high|0.08557|0.05441|5.1042%|32.0833%|


该probe为事后解释性固定ridge，无policy更新，无时钟/regime ID特征，所有split trace-disjoint。
Instant state含债务和已释放M/N，不能叫“无历史”；history再加ACK window/EWMA。
raw ridge未clip预测美化结果，泛化不够强，不是RL准入证据。
概率估计恢复与SLA恢复不同。相对C1性能gap从未出现；
3×64ms条件的224ms是确认/对齐等待，不是实际损失恢复耗时。
债务first-increment不是隐藏regime detection；raw Z(packet-debt)/Y(ticks)分别解释。
所有分窗与flow统计在analysis.json recovery字段及raw audits；四种结构控制债务轨迹相同。
