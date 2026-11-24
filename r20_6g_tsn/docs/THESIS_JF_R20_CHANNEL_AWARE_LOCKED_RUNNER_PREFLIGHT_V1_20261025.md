# 信道感知profile：哈希锁定技术运行器预检

日期：2026-10-25  
判定：`PASS_LOCKED_TECHNICAL_RUNNER_PREFLIGHT__ELIGIBLE_FOR_SEPARATE_NO_TRAINING_BUSINESS_STAGE1_AUTHORIZATION`

## 1. 预检范围

本轮只在专用`JF_R20_CHANNEL_AWARE_LOCKED_RUNNER_PREFLIGHT_TECH_V1`命名空间检查正式路径需要的失败关闭机制，不访问开发、Beta探针、Poisson控制、评价或确认带，不计算业务及时率，也不训练。

授权凭证绑定了预检配置、有限SRS人口合同、profile协议、比较器补充合同、消息集成合同、SRS账本、到达父合同、profile可分性结果，以及信道核、入口审查和当前runner源码的SHA-256。任一文件变化都会使授权失效。

## 2. 有限测量路径

6个技术epoch均固定测量四条周期流，并最多选择8个已报告事件UE；每epoch总测量实体严格不超过12。技术负载主动制造事件溢出：累计产生180个缺测标记，缺测UE没有调用信道核，新报告事件也没有获得同epoch SRS。

这证明“4+8”不只是文档约定，runner技术路径能执行有限资格、轮转与缺测隔离。它不证明12个循环移位在真实信道下完美正交，也不证明8个事件样本足以产生自适应价值。

## 3. 失败关闭与端点归因

- 原子检查点在完整阶段提交；一次阶段后中断再恢复，与不中断运行的检查点逐字节一致；
- 授权配置哈希被改写时拒绝运行，检查点身份变化时拒绝恢复；
- 当剩余墙钟不足以完成下一个原子阶段时，1200秒硬停止在执行前拒绝该阶段；
- 强制全成功路径保持273次无线成功对应273个网关入口和273个CQF交付；强制全失败路径网关入口和CQF交付均为0。

第一次测试失败来自Windows应用沙箱临时目录不可写，修复为只在项目`tmp/`创建测试临时目录；第二次失败是runner读取旧入口审查结果时使用了错误字段名。两者均在业务访问前暴露并修复，没有产生或查看业务结果，也没有改变科研合同。

相关25项信道核、消息集成、比较器、入口审查、前序阻断、有限SRS合同和锁定runner测试全部通过。

## 4. 结论与下一步

技术runner已经具备有限测量、哈希绑定、原子恢复、硬停止和端点归因能力，因此取得**另行决定**无训练业务Stage 1的资格。它本身仍不是业务价值证据。

下一步若继续，应先形成单次业务授权，明确：

1. 只访问既有1条开发带、4条Beta探针带和2条Poisson控制带；
2. 保持24条完整重放、既有主方法/强对照、终点与门槛；
3. 将有限SRS缺测先验实现为所有方法共享的信息权限，不允许无限逐UECSI；
4. 使用原子检查点和1200秒硬停止；
5. Stage 1通过前VQ、学习与RL保持关闭。

未经新的业务授权，不构建或执行业务矩阵。

## 5. 证据入口

- 预检配置：`r20_6g_tsn/configs/jf_r20_channel_aware_locked_runner_preflight_v1.json`
- 技术授权：`r20_6g_tsn/configs/jf_r20_channel_aware_locked_runner_preflight_authorization_v1.json`
- 运行器：`r20_6g_tsn/research/jf_r20_channel_aware_locked_runner_preflight_v1.py`
- 针对性测试：`r20_6g_tsn/tests/test_jf_r20_channel_aware_locked_runner_preflight_v1.py`
- 机器结果：`r20_6g_tsn/artifacts/jf_r20_channel_aware_locked_runner_preflight_v1/results.json`
- 有限SRS合同：`r20_6g_tsn/configs/jf_r20_channel_aware_srs_population_contract_v1.json`
