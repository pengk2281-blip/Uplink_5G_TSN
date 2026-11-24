# 全关系政策真实在线来源包准入 v1

2026-10-14。前提为最小行压缩v1.2通过；其两项旧程序失败不删除。本轮接通新4529/3665模型的实际在线批次来源与Adam提案，尚不求解、安装参数或发行采用证书。

仅运行一个旧开发paired_peer_burst场景、16周期/32UL；重新实际执行模拟、H保护、完整关系编码和sum政策forward/sample，不把旧29轨迹概率重新签名。新模块policy/value保持seed42初始，PPO/CE/value目标及Adam参数取原stage8c4n配置。动作种子42+840501，批次种子42+840400。分类是已用开发场景的新模型轨迹，不是新独立确认来源。

Actor只见CausalObserver公开DTO，运行profile记录exact O查询必须0。全部Observation/Context/完整关系数值永久保存；尾部FLUSH结束后32状态优化/参考O各一次，标签相互一致。全部已释放成本、奖励、GAE、归一化优势和价值目标由独立路径核对，oldlogp在原采样参数下重算。完整保护池7021加本批32=7053，不截断。

批次索引0..15，teacher采样16条由固定批次RNG从完整保护池抽取。指导λ=1仅延续接口常量，不称独立校准。Policy loss沿用PPO+lambda/2*(本批CE+teacher CE)，clip/entropy/value_coef均从原配置读取。CE权重按原逐样本乘权重后mean，不重定义分母。固定初始点ratio=1；独立NumPy节点导数和PPO/CE系数核对全部政策列，价值导数也全部核对。普通autograd2次，Adam仅在克隆上预测与独立第一步公式核对，不调用真实opt.step。

Origin同时绑定完整公开池、meta、batch动作/oldlogp/优势/targetv/采样索引、当前policy/value架构指纹和generation、Adam/梯度/RNG快照。拒绝改变当前generation、模式、已保存输入、oldlogp、优势、value目标、teacher目标、提案delta、optimizer矩与RNG的控制。来源验证期间所有控制均回滚，原点参数和Adam保持不变；未提供实际采用permission。

保存提案、梯度、预测矩、rollout当前完整参数、完整输入数组和源锚点。计数实际新轨迹1/32决策，teacher查询32+32，网络参数位置仍为旧初始点（预测向量未前向评价不算已评价新位置），求解/采用/优化步0。后续须单独实现新模型完整constructor、存储重算/有限门槛、事务恢复，才能执行连续窗口。科学检查300秒，128MiB输出，无自动重试。
