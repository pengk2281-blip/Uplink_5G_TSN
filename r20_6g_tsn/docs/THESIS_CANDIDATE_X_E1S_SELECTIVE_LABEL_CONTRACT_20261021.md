# 候选X E1-S：EarlyInfo选择性标签与回退合同

日期：2026-10-21  
判定：**`PASS_E1S_SELECTIVE_LABEL_CONTRACT__BLOCK_COST_AND_RELIABILITY_DYNAMICS`**  
权限：只允许一次无训练、无部署默认值的二期信息价值解析筛查；不授权环境实现、随机业务或RL训练。

## 1. 本门回答的问题

候选X的成立不取决于“标准里是否出现performance monitoring”这个词，而取决于控制动作是否改变aNB未来可获得的信息。若预测误差标签无论启用/停用EarlyInfo都同样可见，X只需被动在线校准和W的解析阈值；若启用上报才能得到UE预测与后续真值的配对，当前动作会影响未来信任认知，才形成非短视信息价值。

本门只闭合信息权限、动作时序和标签生成，不设置预测正确率、可靠性转移、报告成本或切换时延。

## 2. 来源事实、研究抽象与未知

|项目|资格|本项目使用方式|
|---|---|---|
|UL traffic prediction可为AI或非AI，网络需获得某种置信|6GR工作稿事实|信任未知不是人为制造的问题|
|EarlyInfo可报告尚未进入L2的数据时刻和数据量|6GR工作稿事实|预测输出在真实数据前可见|
|EarlyInfo如何被控制、何时报告及报告粒度仍FFS|6GR工作稿事实|允许研究受控启用/停用，但不能宣称已有规范字段|
|aNB如何信任报告、是否需要performance monitoring/LCM仍FFS|6GR开放问题|支持研究问题，不提供监控KPI、标签或数值成本|
|AI/ML LCM研究性能监控配置/报告和功能激活、停用、回退|6GR通用机制事实|作为预测为AI实现时的动作语义近邻；不强行外推为非AI EarlyInfo既定过程|
|启用时保存EarlyInfo并与后续实际到达配对|透明研究抽象|仅使用aNB真实收到的预测和之后真实观察到的数据|
|停用时不生成UE未上报预测的反事实副本|因果权限约束|禁止用未来真值或离线模型补出当时不可见的预测|
|报告/监控成本、启停生效时延|未闭合参数|不得设零默认值；后继只用符号比率|
|可靠性是否静态、漂移或切换|未闭合结构|本门不写Markov链；后继必须先用最小参数类证明信息价值|

最新公开3GPP工作组进展说明burst information reporting将进入规范阶段，但没有把上述监控细节、成本和反馈时序一并闭合。因此本合同是标准驱动研究抽象，不是部署实现声明。

## 3. 冻结动作—观测时序

对已登记的UE或业务类，在每个慢时标epoch开始时：

1. aNB只基于历史已接收EarlyInfo、已到期校准标签、M0 TB/ACK/应用报告和合同债务`Q_f`，选择下一epoch的模式`u_t in {predictive-report-enabled, fallback}`；
2. 模式经过符号生效时延`L_on/off`后生效；不得默认即时切换；
3. 若启用且UE产生预测，aNB在数据生成前收到并保存`e_t=(predicted_ready_interval, predicted_bytes_interval, confidence_bin, expiry)`，同时支付符号报告/监控代价`K_info`；
4. 内层资源动作不由新RL逐包决定，而由候选W的完整端点阈值或多预测强优化器执行；
5. 真实数据按自身过程生成并进入M0，TB、最多两次尝试、ACK、严格CQF和完整应用交付不变；
6. 到`expiry`后，aNB只能用此前真实收到的`e_t`与实际可见的到达/大小形成校准标签`ell_t`；若该epoch处于fallback且未收到`e_t`，只观察实际业务`y_t`，不能生成反事实`e_t`或`ell_t`；
7. 只有M0完整应用报告更新服务债务；预测标签只更新信任状态，不能冒充业务完成。

这给出最小动作依赖观测：

\[
u_t=enabled:\ O_{t+1}\supset(e_t,y_t,\ell_t),\qquad
u_t=fallback:\ O_{t+1}\supset y_t\ \text{but not the counterfactual }e_t,\ell_t.
\]

实际数据`y_t`始终可见并不消除选择性标签，因为预测误差需要当时真实上报的预测作为另一半；事后用新模型回放不是同一反事实。

## 4. 监控动作的严格边界

- 本合同不把“监控”另造为额外无线测量。最小监控是保存已上报预测，并在expiry后与实际到达核对。
- 若未来来源给出显式performance-monitoring report，可作为后继成本/时延分支；当前不使用其未知字段。
- 若部署能够在fallback时仍免费保存相同UE预测，则选择性标签消失，X立即按`STOP_PASSIVE_CALIBRATION_THRESHOLD_COVERS`停止。
- 若启用只改变当前是否收到预测，却没有跨epoch共享的未知可靠性，则每期仍由W阈值覆盖，X停止。
- 不允许用“模型不确定”自动代替动作依赖信息价值。

## 5. 混合流、VQ和RL职责

周期流继续是受保护基座；事件/突发流使用EarlyInfo。预测模式的成本必须计入固定资源账本，内层预留不得降低任何受保护流完成概率。

VQ仅可能通过合同债务改变“为哪个业务类支付信息成本、容忍多大探索风险”的影子价格。若对所有债务状态，启用次序只由同一置信下界或信息指数决定，则VQ没有独立职责。

即使存在信息价值，也首先属于Bayesian sequential decision、bandit或POMDP问题，不等于RL必要。后继必须依次比较：

1. 被动滑窗/Beta-Binomial或保序校准＋W阈值；
2. 置信下界鲁棒阈值；
3. UCB/Thompson或信息指数；
4. 债务MaxWeight；
5. 小状态精确Bayes DP与短belief MPC。

RL只可能在这些方法之后承担大规模、未知动态下的近似控制；当前没有这类证据。

## 6. 唯一后继：二期信息价值解析筛查

下一步只允许构造两epoch的最小符号问题，不运行随机轨迹：

1. 可靠性使用有限假设类和先验符号量，不选择有利转移概率；
2. 当前即时收益继续由W的`pG-K`给出；
3. 精确列出启用后标签如何更新下一期belief，fallback为何没有同等更新；
4. 寻找是否存在“当前即时收益非正，但包含未来信息价值后的Bayes动作是启用”的非空参数区域；
5. 同时检查完整端点`G`、逐流保护和总信息成本，不能只优化belief熵；
6. 若正区只在完美持久可靠性、零成本、无限未来权重或极端先验下出现，判理论边界并停止；
7. 若两期最优动作本身可由闭式信息指数覆盖，只保留机制结果，不进入RL。

## 7. E1-S判定

|检查|结果|含义|
|---|---|---|
|动作发生在预测/真值之前|通过|启停决定可因果执行|
|启用后可形成预测—真值配对|通过|只使用真实收到的EarlyInfo和后续到达|
|停用后不存在反事实预测|通过（研究权限边界）|形成选择性标签，不允许离线补真值|
|监控成本和启停时延|参数化未闭合|不得运行部署单点|
|可靠性动态|未闭合|不得直接写Markov环境|
|VQ职责|未知|需二期信息价值与债务边界|
|RL职责|未通过|bandit、Bayes DP和belief MPC尚未比较|

因此判`PASS_E1S_SELECTIVE_LABEL_CONTRACT__BLOCK_COST_AND_RELIABILITY_DYNAMICS`。它只授权一次二期符号信息价值筛查，不授权环境、业务模拟或训练。

## 8. 证据入口

- `docs/literature/standards/selected_20260929/R2-2606038.txt`：行178—190、207—211、284—289、1167—1187、1250—1259；
- 3GPP RAN#113工作组公开进展：burst information reporting进入规范阶段，但未闭合EarlyInfo可信度监控细节；
- `r20_6g_tsn/docs/THESIS_B_LAYER_E0_SCREEN_ROUND5_20261021.md`：X的E0范围与停止门；
- `r20_6g_tsn/artifacts/thesis_candidate_w_e1a_stage1b_endpoint_phase_v1/INTERPRETATION.md`：内层完整端点阈值和W停止边界；
- `r20_6g_tsn/docs/THESIS_M0_MODEL_CONSISTENCY_GATE_20261020.md`：M0对象、因果权限、终点和唯一VQ。

