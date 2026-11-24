# Stage 8C-4G执行索引 / 历史Stage8C索引追加说明

历史STAGE8C_EXECUTION_INDEX.md属于保护集合，原文件保持原哈希。
本文件是用户所要求更新的显式后继补充，不回写历史验收依据。

1. STAGE8C4G_PROTOCOL.md：运行前预登记；entry.json绑定10032份历史文件。
2. OPPORTUNITY_EXACT_COMPLEXITY_PROFILE.md：热点、无损加速、完整效率。
3. OPPORTUNITY_ANALYTIC_BOUNDARY_CATALOG.md：解析域、操作性分解。
4. OPPORTUNITY_INTERACTION_GRAPH.md：保守图、干预、方向否证。
5. STRUCTURE_PRESERVING_O_APPROXIMATION.md：匹配full/residual分组监督。
6. OPPORTUNITY_APPROXIMATION_SAFETY_BOUNDS.md：数学/统计/经验强度。
7. artifacts/stage8c4g/review.json与evidence_manifest.json：正式本轮核查及绑定。

重放顺序：common → data → learning → profile → audit → complexity →
profile --calendar → hybrid_audit → test_run → report → review。
learning包含24次预登记监督fit；不要为重放报告重复执行learning。
所有数据都是原开发、原teacher或合成mechanism，非V2性能trace。
纯监督权重文件明确为diagnostic，不得进入G8或调度性能checkpoint。

工程修正记录：

- 初始isolated处理把local_queue_packets误读成列表，已修正为保留只读计数；无fit发生。
- 新八流单测缺少八个z fixture参数，修复fixture而非生产算法。
- profile发现从零重复生成calendar，加入无损current-cycle生成；没有重拟合。
- 第一版profile内部时钟处于tracemalloc测量，后继版移到memory probe之前；两版保留。

结论：C-O2；C-O1=No-Go；G1～G7持续，G8=false。
下一次policy训练/V2生成未授权，held-out未使用。题目保持不变。
第二创新点仍为“异构VQ+deadline可达性+联合服务机会结构化引导”的研究表述；
可以新增精确计算加速和近似失败边界，不能写轻量网络已通过或RL性能显著提升。
