# 结构保真O近似：有界监督尝试与结论

## 固定比较

相同5970参数：shared per-flow encoder16、pairwise message16、求和、decoder32。
不使用Transformer，输入不含Z/Y/未来truth。输出X,U/T，再以真实当前VQ计算G。
Full与residual完全同预算：240次full-batch Adam .002、seed42、一CPU线程。
22次分组CV fit及2次final diagnostic fit；没有追加policy episode或模型搜索。
两任务都排除解析终端状态进行拟合，并用相同完整解析向量还原。
development留trace-family，teacher五geometry fold；重复物理状态换债务不拆分。
calibration来自training侧分组，不能被解释成正式held-out认证。

|target|domain|overall|nontrivial|O-sensitive|high-regret state top1|pairwise|X MAE|U/T MAE|
|---|---|---|---|---|---|---|---|---|
|full|development|100.00%|100.00%|不可用（分母为0）|100.00%|98.00%|0.03963|0.02547|
|full|teacher|95.47%|85.52%|75.00%|94.00%|90.65%|0.06081|None|
|residual|development|99.44%|95.24%|不可用（分母为0）|92.86%|90.00%|0.03497|0.01063|
|residual|teacher|92.46%|75.86%|62.50%|88.00%|84.11%|0.05622|None|

Development的O-sensitive分母为0，不是100%通过；21个nontrivial不能代表所有
复杂联合竞争。Teacher有145个nontrivial和8个O-sensitive，严格门槛仍未达成。
high-regret state top1不同于“实际选错造成regret>.1比例”，后者另在JSON保存。

Residual坐标误差较小，但开发/teacher排序、外部性幅度并没有一致变好。
不能保留“解析+残差一定更容易学习”论断；只保留已证明的终端边界结构。
未因此再次调整网络或优化器。

## Near-tie：预登记gap<=.05，不在结果后调整

|target|domain|n|top1|top2|mean G regret|positive-gap normalized regret|
|---|---|---|---|---|---|---|
|full|development|1|100.00%|100.00%|0.0|0.0|
|full|teacher|27|29.63%|92.59%|0.006033333333333302|0.7037037037037037|
|residual|development|1|100.00%|100.00%|0.0|0.0|
|residual|teacher|27|29.63%|88.89%|0.006033333333333253|0.7037037037037037|

teacher近tie均值损失约.00603、最大.009 packet-equivalent G；这不是实际交付包数
或长期SLA性能的差值。低top1可伴随很小regret，但不能因此移除原预登记ranking门槛。

## 机制与fallback

原4个开发错误被解析域完全修复；近似本体core只有7/9，C1三包反例仍选错。
H最后retry保护由mask保留，不允许近似解除。
三级：H唯一动作/完整解析/合法interval证书 → 模型 → 优化exact。
trigger只用当前输入、预测gap、training calibration；不使用true error/gap。
开发exact fallback16/180=8.89%，teacher168/464=36.21%；剩余多动作由解析边界处理。
不存在学习层独立接受的hard状态，因此hybrid100%不能解释为近似成功。
开发residual一个>.1错误被fallback覆盖；core C1也被exact覆盖。

完整hybrid相对优化exact更慢：full增加31.39%，residual增加56.78%。
原初版计时及后续calendar改进分别保留，采用改进后的强基线，不挑有利口径。

## 最终定位

**C-O2：近似失败，但精确O有无损算法加速。** C-O1=No-Go。
不训练policy、不生成V2、不读取held-out。本轮只生成监督诊断权重，不是RL证据。
O仍具有方法/分析价值；近似失败不能推出VQ语义失败。
若后续决定采用优化exact，须先正式冻结exact接口与计算预算，再另行讨论训练；
不能用C-O2绕过当前C-O训练门槛。
