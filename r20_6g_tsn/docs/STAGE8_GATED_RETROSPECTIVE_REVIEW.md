# Gated旧标签重分类：不可与前瞻样本混池

使用4K归档387根、2466次已有全H合法动作×3CRN续跑，仅重新筛选本轮冻结Pareto集合。没有新增续跑或训练。本轮前瞻80根另有507次新续跑，不能合并估计同一预注册验证指标。

旧标签重分类中7根有三CRN稳定终点差异，6根有安全一致赢家。这里比较free-set内所有动作，因此“teacher已经选择正确动作而其他动作错误”也会产生安全赢家；不等同于“teacher有6处可被RL改进”。6根中teacher正确5根，仅1根属于teacher可改善的旧ALW案例。没有新增重复RL残差证据。

|free-set仲裁参考|6个安全赢家根命中|
|---|---:|
|frozen Teacher|5/6|
|margin F1|3/6|
|raw VQ F2|5/6|
|EWMA F3|5/6|
|uniform F0期望|19/6 个，即19/36比例|
|旧BC seed42/7/19|3/6、3/6、3/6|
|旧RL seed42/7/19|4/6、3/6、4/6|

仅1根全部简单F1/F2/F3未命中，旧BC/RL也均未命中；并未形成可训练的重复独立空间。上述旧checkpoint重新mask后的单根选择不是公平新Gated训练对照，也不是完整closed-loop性能。

跨配置signed稳定pair仅8个，低于冻结20个及符号/配置支持门槛。探索性LOCO accuracy=5/8=62.5%，balanced accuracy=17/30≈56.67%，均未通过70%/65%门槛；不能据此声称“观测中完全没有可预测信息”。

前瞻样本无安全一致赢家，margin/BC/RL命中显示0/0，应理解为N/A，不能读成0%方法性能或BC失败。总体真实RFR未知；报告的是有限三磁带与固定续策略下的确认下界和未标注范围。

## 报告计算修正的出处

聚合分析运行前发现：可预测性证据不足不能作非可预测性的证明。故仅修正RFR报告计算：没有预测通过就不提供真实RFR点估计；已抽样但actionable且预测未知的根保留在上界中。原source字节与SHA、修正source SHA在artifacts/stage8_gated/RFR_reporting_repair/receipt.json封存。候选集合、CRN、标签、成功门槛、预算、seed、训练准入全部未改；没有policy更新。这不是结果驱动放宽free-set或成功门槛。
