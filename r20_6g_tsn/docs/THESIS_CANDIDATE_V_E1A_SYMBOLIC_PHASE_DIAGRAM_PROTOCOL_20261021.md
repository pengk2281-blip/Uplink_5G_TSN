# 候选V E1-A符号相图协议

日期：2026-10-21  
状态：**`FROZEN_DESIGN_ONLY__NOT_AUTHORIZED_FOR_NUMERIC_M0_RUN`**  
前置判定：`PASS_E1S_PARAMETRIC_CONTRACT_SYMBOLIC_ONLY`；`PASS_MINIMUM_MULTI_UE_INDUSTRIAL_POPULATION`；`BLOCK_PHYSICAL_CB_TO_M0_MAPPING`

后继执行状态（不改写本冻结设计）：Stage1C已按资源容量与首个可用窗口等价类完成完整端点见证，父运行判`PASS_ENDPOINT_STRUCTURAL_REGION__THEORY_ONLY_PHYSICAL_SCALE_UNCLOSED`；进一步用冻结无线成功率计算精确期望上界后，正式审定为**`THEORY_ONLY_EXTREME_HIGH_ROOT_WEIGHT__NO_E1A_EMPIRICAL_PASS`**。因此本协议的第二阶段执行锁不转化为E1-B或训练授权。

## 1. 主问题与决策价值

本协议只回答：在固定上行预算、CB-BSR先发现事件需求、随后才进入数据TB—ACK—严格CQF链的模型中，是否存在一个**非空且可解释的参数区域**，使按争用状态选择CB资源相对跨状态共同静态配置获得逐流受保护的完整报文及时增量。

若该区域不存在，候选V停止；若只在当前没有来源支持的极端区域存在，只保留为理论边界，不进入RL；只有区域存在且后续得到业务依据，才允许构建数值M0扩展。该协议不评价VQ或RL增量。

## 2. 冻结对象

### 2.1 保持不变的M0合同

- 周期流、报文大小/期限、数据TB容量与成本、最多尝试次数、ACK/准备时序；
- 完整报文重组、严格CQF边界、应用完成报告和逐流及时终点；
- 固定总PRB-symbol预算，不允许CB控制面免费；
- 非因果状态只用于上界，不能成为后续RL输入。

### 2.2 新增但保持参数化的前置接入层

- `n`：本周期活跃且尚未报告的事件UE数；
- `q`：动作配置的等价CB选择数；
- `r_c=c_cb/c_data`：一个CB选择相对一个数据TB机会的资源成本；
- `p_det`：单例BSR被正确检测的概率；
- `L_cfg,L_rsp`：配置生效及正响应/重试时延；
- `phi`：CB成功后进入数据服务时面对的CQF相位；
- `pi_n`：各争用根的权重。

当前不为这些量填部署默认值。最小结构根为`n in {0,1,2}`；`2`只表示碰撞的数学最小见证，不代表工业规模。

后继来源审计已允许把两个独立事件UE登记为无权重理论结构根，但没有提供它们在同一CB机会内同时活跃的概率。故`pi_n`仍只能作为概率单纯形坐标，不能冻结经验单点。

## 3. CB成功分布与资源账本

活跃UE独立均匀选择`q`个等价资源，只作为披露的解析假设。给定`n,q`，选择唯一资源的UE数记为`U`；检测后的成功BSR数`S|U`按`Binomial(U,p_det)`处理。任何数值实现必须使用完整的占用分布，不能只把期望

\[
E[S\mid n,q]=p_{det}n(1-1/q)^{n-1}
\]

当作确定成功数。

每个慢周期总预算为`B_ul`，数据TB成本保持`c_data=24 PRB-symbol`，动作必须满足

\[
q c_{cb}+d c_{data}\le B_{ul}.
\]

CB机会无人使用仍消耗资源；除非另有来源和时序证明，不允许同机会零时延回收。

完整端点实现必须先按

\[
d(q)=\left\lfloor(B_{ul}-q c_{cb})/24\right\rfloor
\]

生成资源等价类，而不是把一个CB选择硬编码为一个数据lane。若`d(q_L)=d(q_H)`，低根不存在完整TB释放，第一阶段的受保护充分条件不能成立。响应时延同样按“首个可用M0窗口”分区；100/150/200 byte在当前6 ms期限下，即使全成功，首个可用窗口也分别不得晚于28/27/25。推导见第一阶段B报告。

## 4. 第一阶段：代数必要条件

第一阶段不调用M0仿真，只检查是否可能形成状态相关动作差。选择两个可比较动作`q_L<q_H`和低/高争用根`n_L<n_H`，必须同时满足：

1. 低根中增加CB资源不增加成功报告，或增加不足以改变事件完整完成；
2. 低根中`q_L`释放的数据资源能够改善至少一个受保护周期流的完整及时完成；
3. 高根中`q_H`相对`q_L`提高至少一个事件UE的BSR成功并有剩余期限完成数据/CQF链；
4. 高根为CB增加的成本没有使被保护周期流低于共同静态基线；
5. 至少存在一个根权重区域，使优化共同静态选择`q_H`，而状态oracle在低根选择`q_L`、高根选择`q_H`。

一个足够但非必要的受保护结构是：低根下`q_L`与`q_H`的事件完成相同而`q_L`的周期完成更高；高根下oracle与静态都用`q_H`。此时状态oracle保持事件流不低于静态，并通过低根回收数据资源提高周期流。若共同静态始终选择`q_L`，而oracle只在高根用`q_H`且牺牲周期流，则不能据总量正差通过。

若对全部资源可行动作和符号根均无法满足上述条件，直接判定`STOP_NO_SYMBOLIC_PROTECTED_REGION`，不进入完整端到端求值。

## 5. 第二阶段：完整消息相图

仅在第一阶段非空时，构造候选专用的M0前置适配器，输出每个根、动作和参数单元的逐流向量：

\[
V_{n,q}=(D_{A0},D_{A1},D_{B0},D_{B1},D_{E0},D_{E1},\ldots),
\]

其中每个分量都是完整原始报文在期限内到达应用端的期望数；BSR成功、已传字节和CQF入队均不得代替它。事件UE身份必须显式保留；对称UE也需逐UE核查，不能只报事件总量。

对任一参数坐标和根权重`pi`：

1. **共同静态**在所有根使用同一个`q`，按预注册总及时数优化；平局依次选较少UL开销、较少尝试、较小`q`；
2. **状态oracle**可按当前真实`n`选`q_n`，但其他权限、快速续策和终点与静态相同；
3. **非因果oracle**若加入，只能额外知道未来到达/选择结果并作为上界，不能与状态oracle混称；
4. 受保护集合先按每个流分量`V_f(oracle)>=V_f(static)`构造，再在集合内比较总量，不能先选总量最优后检查保护。

相图必须报告共同静态动作区域、状态oracle动作区域、逐流保护区域和总量差。根权重应以概率单纯形上的完整分区或解析不等式表示，不选择单个有利权重。

## 6. 强替代方法位置

E1-A只证明控制问题是否有受保护状态价值，不证明学习价值。若E1-A通过，下一门必须在同一相图上加入：

- 由成功/碰撞/空闲计数形成的MLE、EWMA或Bayes负载信念；
- 解析阈值或查表分配；
- 债务MaxWeight；
- 一至两块scenario MPC。

若“估计`n`后按相图区间选`q`”已经覆盖状态oracle的可实现部分，候选V仍可形成资源转换/机制结果，但不得声称RL职责。VQ只在存在自然形成的不同逐流合同债务后评价。

## 7. 通过、停止与范围

E1-A通过必须同时满足：

1. 存在非零测度的参数/根权重区域，而非孤立点；
2. 状态oracle相对优化共同静态的总完整及时数严格增加；
3. 每个注册流均不低于共同静态；
4. 差异来自减少碰撞、空闲或过期转换损失，而非改变总预算或信息权限；
5. 正区域不依赖把当前未知参数固定在无来源支持的极端值。

停止分支：

- `STOP_NO_SYMBOLIC_PROTECTED_REGION`：代数必要条件为空；
- `STOP_ENDPOINT_ABSORBS_ACCESS_VALUE`：接入差异无法穿过完整TB/CQF终点；
- `STOP_ONLY_UNPROTECTED_TRADEOFF`：只有牺牲流的总量差；
- `THEORY_ONLY_EXTERNAL_SCALE_UNCLOSED`：存在结构区域，但人口/成本/时延没有业务依据；
- `PASS_E1A_PROTECTED_PHASE_REGION`：满足全部E1-A条件，只授权下一门强方法覆盖，不授权训练。

## 8. 执行锁与预算

当前只冻结设计，**不执行第二阶段**。在数值运行前必须另立执行附录，记录：多事件UE来源/理论边界、适配器对象映射、参数分区生成方法、CB PRB-symbol到整数数据TB机会的映射、响应到首个数据窗口的映射、最大状态/转移数、墙钟与内存上限、增量保存及独立复核。不得把CB选择无依据地按整lane计费，也不得因为当前M0只有一个事件源而在实现中静默复制。

任何单次预计超过20分钟的运行应后台启动并只返回PID，不进行轮询；该运行规则不构成当前执行授权。

## 9. 证据入口

- `r20_6g_tsn/docs/THESIS_CANDIDATE_V_E1S_SOURCE_ACTION_CLOSURE_20261021.md`；
- `r20_6g_tsn/docs/THESIS_CANDIDATE_V_M0_POPULATION_MAPPING_AUDIT_20261021.md`；
- `r20_6g_tsn/docs/THESIS_CANDIDATE_V_EVENT_POPULATION_SOURCE_AUDIT_20261021.md`；
- `r20_6g_tsn/docs/THESIS_CANDIDATE_V_E1A_STAGE1B_RESOURCE_TIME_THRESHOLD_20261021.md`；
- `r20_6g_tsn/docs/THESIS_CANDIDATE_V_E1A_STAGE1C_ENDPOINT_CLASS_WITNESS_PROTOCOL_20261021.md`；
- `r20_6g_tsn/artifacts/thesis_candidate_v_e1a_stage1c_endpoint_class_witness_v1/INTERPRETATION.md`；
- `r20_6g_tsn/artifacts/thesis_candidate_v_e1a_stage1c_endpoint_class_witness_v1/expected_upper_bound.json`；
- `r20_6g_tsn/configs/thesis_message_service_v1.json`；
- `docs/literature/standards/selected_20260929/R2-2606038.txt`；
- `docs/literature/standards/selected_20260929/38760-1-050_cl.txt`。
