# SU完整长度成本校准v1

日期：2026-10-23  
状态：`PASS_FULL_LENGTH_COST_CALIBRATION__FREEZE_BOUNDED_STATIC_PROTOCOL`

## 结论

精确后继求值器已在1000个到达周期＋5个排空周期上完成84次目标盲技术重放。四个资源—回收单元的最坏单次候选—带成本为0.479—0.504秒；在每单元1200秒上限和预先登记的2倍安全系数下，可安全登记1243、1220、1252和1191次重放。后继有界协议统一取最小值1191，避免分支间搜索预算不公平。

完整严格效果类扫描仍需约10,005—15,467秒/技术带，故不能恢复“完整S0等于全局静态最优”的主张；但1191次共同额度足以构造有结构种子、坐标改进和独立挑战器的强“最优已发现”静态前沿。

## 方法边界

动作锚点完全由结构坐标选取：每种lane容量的近均衡预算、最小/最大`g`及P/E/R预算顶点；交叉全成功和目标盲首传失败后恢复两类结果。没有计算业务及时率、Pareto前沿、控制器价值或训练结果。本结果只校准计算预算。

机器结果：[results.json](../artifacts/jf_r20_vq_su_full_length_cost_preflight_v1/results.json)  
合同：[jf_r20_vq_su_full_length_cost_preflight_v1.json](../configs/jf_r20_vq_su_full_length_cost_preflight_v1.json)  
实现：[jf_r20_vq_su_full_length_cost_preflight_v1.py](../research/jf_r20_vq_su_full_length_cost_preflight_v1.py)  
测试：[test_jf_r20_vq_su_full_length_cost_preflight_v1.py](../tests/test_jf_r20_vq_su_full_length_cost_preflight_v1.py)
