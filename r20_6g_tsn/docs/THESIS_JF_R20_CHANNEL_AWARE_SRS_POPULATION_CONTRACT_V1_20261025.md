# 信道感知profile：有限SRS人口与资格后继合同

日期：2026-10-25  
判定：`PASS_SOURCE_QUALIFIED_FINITE_SRS_POPULATION_CONTRACT__AUTHORIZE_LOCKED_TECHNICAL_RUNNER_PREFLIGHT_ONLY`

## 1. 本轮解决的问题

上一轮正式运行器审查发现：Beta-10000场景要求逐已报告UE/流的最近SRS估计，但固定资源只计一次SRS occasion，未说明该occasion覆盖多少UE以及测谁。直接运行会产生未计费的逐UE CSI。

本轮不读取业务结果，也不改变profile动作或业务门，只前瞻闭合测量人口、资格、首次测量、缺测回退、轮转和UE身份。

## 2. 来源适配，而不是简单拼接

NR TS 38.211表6.4.1.4.2-1给出comb 4的最大循环移位数为12。Rel-20/6GR工作稿把comb 2/4/8作为研究起点，并要求同时研究SRS容量、序列相关、复杂度以及TDM、频域CDM/循环移位、TD-OCC、FDM和组合复用。

据此，本后继作如下受限研究映射：一次48 PRB、1 symbol、comb-4 occasion最多配置12个单端口测量实体，每个实体使用不同循环移位。这不是声称任意多径和近远效应下12个UE都保持完美正交，而是把来源允许的有限资源明确映射到当前单aNB研究切片；所有方法共用同一映射，且不让策略选择测量资源。

12个位置固定分为：

- 4个给A0、A1、B0、B1四条周期流；
- 8个给已成功报告且仍有活跃数据分片的事件UE；
- 未报告的Beta-10000人口不预留、不生成SRS观测。

这样，“海量事件UE”描述的是潜在人口和稀疏激活，不再被错误解释为每毫秒给10000个UE逐一测量。

## 3. 资格、轮转与缺测语义

事件UE按以下公开键确定8个测量名额：最早消息期限、从未完成SRS者优先、最旧SRS优先、稳定UE标识破平局。未选中的存活UE保留到下一occasion，不增加物理资源。

没有已完成SRS的事件UE只能使用登记的人口信道先验和公开ACK/NACK历史；控制器不得调用该UE的真实信道核。无限逐UE SRS仅可作为显式乐观信息上界，不得进入正式主方法。

有限Beta场景保留既有每设备键控到达抽样，并使用`beta-device-{device_index}`贯穿接入、数据、重试和CQF；Poisson控制带使用`poisson-{generation_epoch}-{ordinal}`；周期流使用固定flow ID。身份映射不依赖profile动作。

## 4. 因果时序

CB窗口结束于15360 ticks，冻结响应延迟为2209 ticks，所以报告最早在17569 ticks公开；本epoch SRS符号起点为17568 ticks。新报告事件晚1 tick，不能参加同epoch SRS。

其最早路径是：报告公开后进入下一可用occasion的候选集合；SRS完成后，只在后续决策边界成为公开观测；该决策仍只影响再下一epoch动作。运行器必须保留这个真实延迟，不能在消息报告当期立即提供个性化CSI。

## 5. 结论、剩余风险与下一步

此前七项缺口现在都有前瞻定义：有限容量12、周期/事件4+8划分、确定资格与轮转、首次测量时序、缺测先验、稳定身份及与一次固定occasion的资源对应。因此可以恢复“锁定技术运行器预检”授权。

这仍不是业务Stage 1授权。尤其尚未验证：

- 12个循环移位在当前信道下是否可视为理想可分；主合同只把它作为来源适配研究抽象；
- 8个事件测量名额对2/5 ms期限究竟提供多少有效样本；
- 有限测量后自适应、VQ、学习或RL是否有增益。

下一步只实现绑定父合同哈希的缩小技术runner，验证4+8测量调度、身份连续、缺测不调用信道核、检查点/恢复、1200秒硬停止和端点归因。预检通过前仍不得访问开发、Beta探针、Poisson控制或评价/确认带，也不得训练。

## 6. 证据入口

- 后继合同：`r20_6g_tsn/configs/jf_r20_channel_aware_srs_population_contract_v1.json`
- 审查实现：`r20_6g_tsn/research/jf_r20_channel_aware_srs_population_contract_v1.py`
- 针对性测试：`r20_6g_tsn/tests/test_jf_r20_channel_aware_srs_population_contract_v1.py`
- 机器结果：`r20_6g_tsn/artifacts/jf_r20_channel_aware_srs_population_contract_v1/results.json`
- 前序阻断：`r20_6g_tsn/docs/THESIS_JF_R20_CHANNEL_AWARE_FORMAL_RUNNER_CONTRACT_AUDIT_V1_20261025.md`
