# 影子感知后继：覆盖分层与强非学习比较协议

## 1. 本轮回答的问题

虚拟网关影子已经通过技术资格，但旧探针的A1在所有方法下均为零服务。若直接进入业务比较，逐类no-harm可形式通过，却不能证明A1获得任何服务。另一方面，按业务结果寻找“A1不为零”的随机tape会构成结果驱动筛选。

本轮因此只做目标盲合同闭合，不读取新业务带：固定一个显式、方法无关的周期设备部署，分离覆盖压力层，并冻结影子感知强非学习对照、终点和停止门。

判定：

当前后继判定已推进为：

`PASS_TARGET_BLIND_SHADOW_COMPARATORS_AND_FULL_COST__LOCKED_RUNNER_HASH_BIND_NEXT`

这不是业务E1通过，也不证明自适应、VQ、学习或RL价值。

## 2. 覆盖分层

### 2.1 主部署

中央aNB固定在`(150,75)m`。A0/A1/B0/B1分别显式放在300m×150m厂房四角，四者到aNB的距离均为`167.705098m`，固定采用InF-DL中值阴影`0 dB`。事件UE继续使用原海量均匀位置和动作无关的7.2dB固定阴影，不因周期设备被显式配置而改变。

选择四角而不是近距离中心点，是为了让四类周期流具有相同且最差的厂房几何距离，避免某一类因随机大尺度状态天然失去服务。`0 dB`阴影只是中值条件研究坐标，不是对真实部署的保证，也不是3GPP默认值。

绑定链路预算和EESM下，四类在该大尺度坐标的三种profile参考成功值均为1，故都通过“至少一个profile严格正值”的服务信息门。该门只排除结构性共同零服务，不保证含快衰落、竞争和CQF后的及时率。

### 2.2 覆盖压力

- 同一四角`+2σ=+14.4dB`阴影：三种profile参考成功值均为0，明确标记为覆盖中断压力，不进入主方法通过门；
- 原均匀随机位置/阴影：预提交8条独立压力tape，必须全部报告，不得丢弃、排序或按方法结果提升为主部署。

该分层揭示了当前EESM绑定下的覆盖悬崖，而不是把不利覆盖隐藏掉。主结论只能适用于受控可服务部署；跨部署鲁棒性仍是单独未知。

## 3. 为什么不用随机tape筛选

主要替代方案有三种：

1. 从随机tape中选第一个A1非零者：实现容易，但准入仍由实现后的覆盖结果决定，容易退化成筛种子；不采用。
2. 保持原随机部署为唯一主门：最贴原分布，但共同零服务会使逐类合同失去信息，不能回答方法问题；保留为压力层。
3. 显式受控主部署＋完整随机压力层：牺牲直接的人口分布泛化，换取类别对称、可复核且不依赖方法结果的机制比较；本轮采用。

## 4. 强非学习比较阶梯

所有方法共享动作、资源、SRS、公开反馈、影子转移模型和端点：

1. 9个固定双池profile向量；
2. 旧独立消息代理下的延迟SRS CE及登记OLLA；
3. 影子感知CE：逐epoch完整枚举9动作；
4. 影子感知两期公开belief规划：完整`9×9`动作，作为主候选；
5. 真实CQF状态、真实当前信道及全人口方法只作诊断上界，不参与可部署胜负。

开发集冻结最强队列无感非学习基线。主候选必须相对该基线满足：五类总及时率绝对增益至少0.005、配对20-epoch块bootstrap单侧95%下界大于0、A0/A1/B0/B1/E2每类及时率下降不超过0.001，并发生实际动作变化和影子项引起的动作排序变化。0.005沿用为研究重要性门，不称工业SLA。

## 5. 数据与权限

全新开发/Beta探针/Poisson控制namespace和tape已经前瞻冻结；评价和确认集合保持空。控制器禁止读取真实CQF占用、真实下游交付、未来到达/信道/TB结果及未报告人口。覆盖压力集合与方法比较集合不重叠。

本轮业务重放、业务tape访问、覆盖压力tape访问、方法端点读取和训练均为0。显式周期部署已在独立后继`ProvisionedPeriodicChannelSrsKernel`中实现：只覆盖四个`periodic-flow-*`静态大尺度状态，事件UE继续调用原键控均匀位置/阴影；周期快速衰落仍按namespace/tape键控，不被静态清单冻结。

## 6. 下一步

虚拟影子已接入CE和两期公开belief规划。H2在每个belief分支完整枚举`9×9`动作，并通过同一精确虚拟CQF轨迹评价两期动作；第一期共同前缀只推进一次，交付不重复计数。第二期成功分支使用4点等宽分层公共抽样，每个候选只用一个键控随机旋转，所有第二动作共享同一组公共样本。

32-epoch目标盲技术夹具给出：H2的4/8样本第一动作32/32一致，16-worker并行与串行32/32一致；1005-epoch H2组件按2倍安全系数投影97.303秒，低于120秒组件门。正式机制门另在每条Beta带的来源模态epoch 400、每条Poisson带的预定中点epoch 500做一次CE=256有/无影子九动作排序诊断；它不参与策略选择或端点。将该诊断、24条完整消息—ACK—CQF重放、父开发选择器、6条冻结队列无感基线、6条H2及90秒原子检查点余量共同计账后，总投影1034.300秒，低于1200秒硬门。

影子CE的64/256样本仍有1/32动作差异。由于它不是预注册主候选且追加6条正式臂会挤压完整预算，本合同前瞻限定其只作技术机制和动作排序诊断：正式业务重放为0，不得替代H2，也不得在H2失败后救场。

当前只允许实现并独立测试锁定正式runner、配置/实现/划分哈希清单和一次性无训练业务E1授权入口。业务开发、Beta探针、Poisson控制、覆盖压力、评价、确认和训练仍未授权。

## 7. 交付

- 合同：`r20_6g_tsn/configs/jf_r20_shadow_aware_e1_successor_contract_v1.json`
- 预检实现：`r20_6g_tsn/research/jf_r20_shadow_aware_e1_contract_preflight_v1.py`
- 周期部署实现：`r20_6g_tsn/research/jf_r20_provisioned_periodic_channel_v1.py`
- 机器结果：`r20_6g_tsn/artifacts/jf_r20_shadow_aware_e1_contract_preflight_v1/results.json`
- 影子比较器：`r20_6g_tsn/research/jf_r20_shadow_aware_comparators_v1.py`
- 成本预检：`r20_6g_tsn/research/jf_r20_shadow_aware_comparator_cost_preflight_v1.py`
- 最新机器结果：`r20_6g_tsn/artifacts/jf_r20_shadow_aware_comparator_cost_preflight_v1/results.json`
- 测试：`r20_6g_tsn/tests/test_jf_r20_shadow_aware_e1_contract_preflight_v1.py`、`r20_6g_tsn/tests/test_jf_r20_provisioned_periodic_channel_v1.py`、`r20_6g_tsn/tests/test_jf_r20_shadow_aware_comparators_v1.py`、`r20_6g_tsn/tests/test_jf_r20_shadow_aware_comparator_cost_preflight_v1.py`

## 8. 锁定正式运行器与技术预检

正式运行器现已独立实现，旧信道感知Stage 1运行器与历史结果均未修改。开发阶段的最强队列无感基线改用与新主终点一致的顺序：先最大化五类总及时率，再最大化最差类别及时率、总及时数，精确并列保留较早预登记方法。主门只使用四条Beta探针的端点；影子排序机制见证允许来自四条Beta或两条Poisson控制的任一预定状态，不让Poisson端点改写Beta主门。

哈希绑定技术预检在专用`TECH` namespace上执行4个Poisson到达epoch与2个排空epoch，只运行固定动作0和shadow-H2。结果确认：两方法的生成消息分母逐类相同；H2实际产生决策；预定epoch恰好触发一次有/无影子九动作排序诊断；控制器读取真实CQF状态次数为0；默认正式业务授权文件不存在。连同影子组件共24项定向测试通过。

判定：

`PASS_LOCKED_SHADOW_TECHNICAL_RUNNER_PREFLIGHT__SEPARATE_BUSINESS_AUTHORIZATION_REQUIRED`

该判定只说明正式运行器、授权拒绝、因果影子接口及小型执行路径闭合。它不构成业务Stage 1、自适应价值、VQ独立增量、学习价值或RL增量证据。下一步必须另行决定是否发放一次性、无训练、哈希绑定的业务Stage 1授权；在此之前不得访问开发、Beta、Poisson控制或覆盖压力带。

新增交付：

- 正式协议：`r20_6g_tsn/configs/jf_r20_shadow_aware_formal_stage1_v1.json`
- 正式运行器：`r20_6g_tsn/research/jf_r20_shadow_aware_formal_stage1_v1.py`
- 技术预检配置：`r20_6g_tsn/configs/jf_r20_shadow_aware_locked_runner_preflight_v1.json`
- 技术预检授权：`r20_6g_tsn/configs/jf_r20_shadow_aware_locked_runner_preflight_authorization_v1.json`
- 技术预检结果：`r20_6g_tsn/artifacts/jf_r20_shadow_aware_locked_runner_preflight_v1/results.json`

## 9. 首次正式执行：成本停止

用户另行授权后，正式运行首先完成12条开发重放，用时306.798秒。首条Beta shadow-H2随后单独耗时943.352秒，并在累计1250.150秒时完成原子检查点；运行器在启动其配对基线前触发预算拒绝。最终保留13/24份完整检查点，没有Beta配对比较，也没有生成正式`results.json`。

该H2确实执行1004次决策、一次预注册机制诊断且真实CQF读取为0，但其孤立端点不得用于性能判断。正式轨迹包含11,500条消息、15,752次接入尝试和5,748次数据尝试，表明固定每池12候选的技术成本夹具没有代表动态业务候选与影子队列增长。与此同时，90秒原子余量只能在启动前检查，不能中断一条异常变慢的原子重放，因此实际墙钟超出1200秒50.150秒。

正式判定：

`STOP_INCOMPLETE_FORMAL_STAGE1__TARGET_BLIND_COST_PREFLIGHT_INVALID__NO_SCIENTIFIC_RESULT`

这不是自适应价值负结果。单次授权已消耗；下一步仅允许用技术命名空间诊断业务形状下的候选数、影子状态与进程调度成本，并修复可执行的硬停止语义。未经新前瞻决定不得从现有检查点续跑、不得查看孤立H2优劣、不得进入VQ Stage 2或训练。

