# 信道感知profile：正式运行器合同完整性审查

日期：2026-10-25  
判定：`BLOCK_LOCKED_FORMAL_RUNNER_PREFLIGHT__SRS_POPULATION_AND_ELIGIBILITY_CONTRACT_REQUIRED`

## 1. 为什么在写运行器前暂停

独立入口审查已经证明无线成功、ACK、网关入口与CQF交付之间没有旁路，也证明了一期提前量、VQ算术和数据隔离成立。但把这些技术组件接到Joint Flow的Beta-10000正式场景时，出现了一个此前技术夹具没有回答的资源合同问题：

- 正式协议要求控制器看到“每个已报告事件UE或周期流最近一次完成的SRS估计SINR”；
- 资源账本每1 ms只收费一个48 PRB、1 symbol的SRS occasion；
- 合同没有定义这一occasion能容纳多少UE或正交SRS资源、哪些已报告UE有资格、如何选择、溢出后如何轮转，以及新报告事件在首次SRS完成前使用什么观测；
- 事件还缺少跨接入、数据和重试阶段保持不变的UE身份合同。

因此，当前不能证明固定的一次SRS开销覆盖了控制器实际读取的UE集合。若直接实现正式运行器，就会在“无限免费逐UE CSI”、任意抽样上限或未登记回退值中至少暗中选择一个；这些选择会改变profile控制器的信息优势和比较公平性，不是普通软件实现细节。

## 2. 已确认事实与适用边界

现有技术集成夹具每个服务池只有64个合成UE，并在实现中最多取16个当前候选UE生成观测。该夹具只验证状态转换和运行成本，明确不计算业务终点；`16`没有来源依据，也没有对应的SRS复用与资源计账，不能提升为Beta-10000正式容量。

本地权威材料支持SRS作为UL CSI获取机制，并列出comb 2/4/8、循环移位、TDM、CDM、TD-OCC、FDM及其组合等复用手段；材料同时把SRS容量、序列池、相关性、复杂度和干扰列为待评价事项。它们证明“可以设计有限SRS复用”，却没有给出适用于本项目单aNB、48 PRB、1 symbol、海量事件UE的唯一UE数或调度规则。因此不能从标准条文直接推出一个便利的`K UE/occasion`。

可从冻结父合同直接恢复、且不构成新假设的坐标包括：CB窗口`[13168,15360]` ticks、响应延迟2209 ticks、接入单元`HISTORICAL_CONDITIONAL_Q40:G4:S10`和32字节profile载荷。这些坐标应在未来单次授权中显式复制，但它们不解决SRS人口计账。

本轮没有运行任何业务重放、读取任何业务终点、访问开发/探针/控制/评价/确认数据，也没有训练。上一轮独立入口审查的技术结论仍有效；新判定只撤回“可立即构建正式运行器”的授权，不改判旧证据。

## 3. 可行后继与取舍

### A. 有限逐UE SRS预算

为每个occasion冻结有限正交资源数`K`，只允许已报告且仍有服务资格的UE进入，按公开年龄/截止期的确定规则轮转；新UE在首个SRS完成前使用预注册保守profile或仅凭接入测量。

优点是保留当前逐UE信道感知含义。代价是必须先用来源和资源映射闭合`K`、复用方式、选择规则、首次测量时序及PUSCH/SRS冲突；这会新增一个真实的测量调度子问题，不能把`K`当作调参自由度。

### B. 池级聚合信道状态

将动作和观测统一到现有两个服务池：控制器只读取由有限、明确计账的样本形成的池级分布统计及年龄，不声称掌握所有UE的CSI。

这更符合“每个池选择一个共同profile”和海量事件规模，也减少逐UE测量不可扩展性；但它实质改变当前协议的观测对象，必须前瞻修订比较器、信息权限与主张，而且仍需定义样本预算和无样本时的回退。

### C. 报告后/传输后测量

让新事件首发采用保守profile，再利用CB-PUSCH或首次数据传输的DMRS/ACK信息更新重试或后续epoch决策。

该路线避免要求未出现事件预先逐UE sounding，且与海量稀疏激活更相容；但必须另行闭合DMRS估计可见时刻、CB-PUSCH载荷与首次服务时序，不能把真实应用时SINR直接交给控制器。

### D. 无限逐UE SRS上界

可作为明确标注的乐观信息上界诊断，但不能成为正式Stage 1主臂，也不能用于证明可部署自适应价值。

## 4. 当前决定

不继续编写正式业务运行器，也不访问任何登记业务带。下一步只做一次窄范围的`E0-SRS`来源与合同闭合：优先判断A是否能在固定账本中得到可审计的有限容量；若不能，则比较B与C哪一个更符合池级profile动作、海量稀疏激活和现有Rel-20/6GR来源。选择必须在看到业务结果前冻结。

这不是放弃信道感知profile方向，而是防止用未收费信息人为制造自适应价值。只有SRS人口、资格、首次测量、回退、溢出/轮转及UE身份全部闭合，才重新建立绑定父合同哈希的单次授权和缩小技术运行器预检。

## 5. 证据入口

- 审查实现：`r20_6g_tsn/research/jf_r20_channel_aware_formal_runner_contract_audit_v1.py`
- 针对性测试：`r20_6g_tsn/tests/test_jf_r20_channel_aware_formal_runner_contract_audit_v1.py`
- 机器结果：`r20_6g_tsn/artifacts/jf_r20_channel_aware_formal_runner_contract_audit_v1/results.json`
- 正式E1协议：`r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json`
- SRS合同与账本：`r20_6g_tsn/configs/jf_r20_channel_aware_inf_srs_contract_v1.json`、`r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json`
- 本地标准摘录：`docs/literature/standards/selected_20260929/38760-1-050_rm.txt`第420—476行；`r20_6g_tsn/docs/execution_20260930/ts_138211v160400p.txt`第7305—7438行
