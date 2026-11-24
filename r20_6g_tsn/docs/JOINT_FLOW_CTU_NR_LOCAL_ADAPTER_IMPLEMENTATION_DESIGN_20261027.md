# Joint Flow CTU到NR的局部适配实现设计

日期：2026-10-27。范围：来源、代码文本和已释放材料的有界只读核对；本文件中的接口均为设计，不是已实现API。本轮未改代码/配置/旧结果，未导入项目运行器、模拟、补跑、调参、训练或访问未释放数据。goals.md保持不变。

## 1. 结论与本轮改变的判断

**可以保留原文控制职责的抽象接口，尚不能证明它们已完整、合法地落到同预算NR共享TB服务。** 已完成具体模块、五个接口、调用顺序及拒绝条件的设计。现有模块足以避免新建环境；现有profile运行链不能直接充当原共享接入的NR替代。

本轮把上轮“CTU到资源映射未知”缩小为四个明确事实：

1. CTU是**时频物理区域＋pilot/codebook签名**。不同CTU可以占同一时频区域，64是接入选项计数，不是64份独占PRB或TB容量。
2. 现有PRB-symbol装箱与ResourceBook属于不重叠资源分配。把它们原样接上会删掉共享接收；只允许重叠而不提供联合接收模型，又会制造免费容量。
3. NR有配置授权、重复及R19 inter-slot OCC等可用要素，共享数据CG不能整体判为不合法。但它们没有自动给出原文16签名/SIC的同预算吞吐和接收成本。
4. 锚点本身已有两处明确收缩：起点固定；GB实际为单次polling。不能将“未完整保留原四职责”全部归给NR迁移，也不能据此判RL无价值。

**投入判断：本轮设计值得做，已完成；当前不值得开始完整NR共享后端、扩大业务实验或训练。** 下一步不应再追加泛化接口或同类CG小合同。推荐保留双后端身份：现有GF-NOMA作为明确的legacy研究参照，NR后端只接收有依据的授权、资源和接收合同；未映射时停在接口，不用独占化或固定成功率悄悄填满。若以后采用“NR时频/TB服务＋研究型多用户接收器”作为主模型，应明确声明研究扩展、另立后继；不能称为纯标准NR的等价迁移。

## 2. CTU究竟包含什么

### 2.1 原文、在位实现与可迁移量

原始来源为[论文PDF](../../archive/paper_versions/A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_Industrial_Internet_of_Things_Systems.pdf)及[已提取文本](assessment_20260930/paper_sources/A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_Industrial_Internet_of_Things_Systems.txt)。本轮核对PDF第3页Fig.1和第5页Fig.3，不只依赖抽取顺序。

|项目|来源与实质|适配含义|
|---|---|---|
|CTU定义|原文文本304—337行：MA physical resource＋MA signature，签名是pilot/codebook配对；不同签名共享RB，`N_CTU=F×L`|不能只把signature换成DMRS序号，就继承解码能力|
|接收模型|原文630—687行：同RB singleton按功率顺序SIC，collision项继续造成干扰|需要联合接收批次；不能替换成互不相关的逐TB成功率|
|时域|原文272—288、450—467行：μ=2、7-symbol mini-slot为125 μs；1 ms包含8个研究格，4发送、3信令、1guard|125 μs研究格有来源；它不是μ=2的NR物理slot|
|联合控制|原文503—516、968—1003行包含`N_CTU,N_s,N_r,N_GB`；857—888行约束各CG的CTU计数总和|计数守恒不单独证明物理面积、重复成本与接收工作守恒|
|恢复|473—535行：前一期失败且仍能满足期限的流，经预留CTU和polling转GB|恢复需要预留、获知失败、控制和后续可用资源，不是免费再抽一次成功|

当前`system_model_v3.py:54—57`记录F=4、L=16、总64，但`mcg_gf_noma_v3.py::_build_ctu_pool`（346—375行）按`total_ctus/num_slots`展开slot/RB/signature；不能仅按参数名推断实际每个时频tile都有16个签名。CTU配置选项、实际发送次数和物理占用是不同量。

### 2.2 可给出的坐标嵌入，不冒充容量等价

保留上轮μ=2/60 kHz隔离参照。依据38.211 §4.3.2，正常CP物理slot为0.25 ms、14 symbol；旧研究格可描述为连续7-symbol区间。设计转换为：

`旧研究格j → [7j, 7(j+1))的symbol索引区间 → NR slot/symbol坐标`。

PRB映射另记为未绑定函数`φ(legacy_rb_id)`；MA signature继续是独立字段。准确symbol时间由规范CP时基转换，不能把所有半slot都硬赋相同tick。此坐标嵌入不选定TDD方向、授权、参考信号或可发送资格。

若另行确认4个论文RB对应4个NR PRB，且4个发送格均覆盖它们，得到的**条件几何包络**才是`4×7×4=112 PRB-symbol`。这里的RB对应和占满条件尚未确认；112不是本轮选定预算，不写成配置值，也不代表能承载64条消息。3个信令格、guard及其控制能力亦不能删去或免费转数据。

旧代码`slot_duration_ms=0.125`后再次乘7/14得到`tti_duration_ms=0.0625`；本轮仅要求时间字段区分并追溯使用点，不据此改判全部历史时延。

## 3. 三本账与TB容量

|账本|必须记录|禁止的简化|
|---|---|---|
|物理账|带宽/BWP、PRB集合、symbol区间、方向、guard、参考/控制/反馈资源；物理占用按区域并集计|不能将同RE多UE重复计算成新增正交资源，也不能把信令区全额用于业务|
|发送与接收账|每UE每次发送、签名/DMRS、共享域、重叠关系、检测/盲检/SIC工作及功率/接收限制|同一物理区域只计一次面积，不意味着多用户接收、终端发送和控制开销免费|
|TB与消息账|每TB的容量、归属/HARQ/RV、MAC及上层开销、承载消息的字节区间、重复身份与重组|不能把签名数、重复次数或OCC长度乘成唯一业务payload；一个TB不自动等于一条完整应用消息|

标准单slot适用分支的容量链是：

`N'_RE=12L−N_DMRS−N_oh`；`N_RE=min(156,N'_RE)×n_PRB`；结合`Qm、R、层数`按38.214 §6.1.4.2调用§5.1.3.2得到离散TBS。TB跨slot、SBFD等分支须另判，不能通用套简式。相关配置未绑定时不计算数值。

应用数据预算还须扣除实际MAC/RLC/PDCP等适用开销、控制元素及padding，并记录每个TB承载哪些消息字节。精确TBS计算已处理其规范步骤，不能再照旧RE近似模型额外扣一次PHY CRC。重传/重复保持同一个TB身份；成功两次也只完成一次相同业务字节。

当前原文材料没有闭合payload、MCS/TBS及DMRS/编码开销；legacy Flow没有这些字段。故目前可以设计容量函数与输入结构，不能计算“64 CTU等价多少消息”，也不能通过调载荷或接收成功率使曲线贴近原文。

## 4. 共享接入与四类职责的规范边界

沿用上轮最新适用来源覆盖：[版本核对](../artifacts/jf_r20_anchor_first_migration_pair_design_v1_20261027/protocol_version_check.json)。R20研究稿和R19规范各自标明身份，不把R19普通数据程序拿来补未知CB响应timer。

- R2-2606038第691—699行将共享CG资源作为研究比较例子；713—724行的CB-BSR是另一个评价分支。共享数据不必改成报告后数据链。
- 38.321 §5.8.2提供普通数据CG的配置/激活语义。多个UE的物理资源重叠、每个UE拥有有效授权、接收端能否分离它们，是三个不同问题。CG不是全局EDF的免费共享队列。
- 38.211 §6.3.1.2a、38.214 §6.1.2.1及§6.1.2.3.1存在Type A重复的inter-slot OCC；38.331 `ConfiguredGrantConfig`含`occ-LengthAndSequenceIndex-r19`。该分支的覆盖码跨连续重复组，长度2/4，并有组内功率/相位、RV和不发/终止等约束；不是一个PRB-symbol内16份免费接入容量。未绑定本项目的能力及配置，故只登记候选，不设新默认。

|原职责|NR接口对应与控制者|本轮裁定|
|---|---|---|
|资源份额`N_CTU`|网络配置/调度PRB、symbol、服务机会及适用接收配置；UE在其授权内发送|可保留资源分配职责；CTU计数到物理/共享接收/TB容量的等价未成立|
|起点`N_s`|TDRA/SLIV、time-domain offset、合法配置/激活或调度；须记录生效时刻|存在标准手段，不自动允许每1 ms任意即时变更；当前legacy起点已固定，完整自由度也未在锚点证实|
|重复`N_r`|CG `repK`或TDRA repetition配置，按Type A/B及RV、方向、周期等约束执行|一般重复职责可以条件保留。反馈前重复不依赖受限的`cg-RetransmissionTimer`，不能一起否决；每次实际占用计账|
|预留GB恢复`N_GB`|后续UL预留、HARQ状态、适用反馈与重传授权/准备，网络和UE各守权限|可以保留恢复接口；原文下一子帧GB不自动等于NR HARQ，具体合同尚未闭合|

四类职责有对应手段，不等于四个任意动作可同时独立选择。需要`ActionApplicationRecord`注明控制者、允许字段、决策依据、配置/控制成本、决定时刻和生效时刻。没有允许的生效过程时，返回未映射，不能将旧每期动作直接当已生效CG配置。

## 5. 具体复用模块与不能原样接入的部分

以下路径均在`reproduction/`或`r20_6g_tsn/research/`，完整哈希见结构化记录。

|用途|实际入口|复用方式与边界|
|---|---|---|
|legacy CTU/结果|`core/mcg_gf_noma_v3.py:26 CTUInfo`、`:50 TransmissionResult`、`:346 _build_ctu_pool`|保留原坐标及结果身份，读取已有时间单位；不把pool计数解释为NR服务容量|
|legacy无线后端|同文件`:257 project_cg_action_configs`、`:402 process_subframe`、`:629 _process_gb_retransmission_shared`、`:1059 _process_gf_transmission`|整体作为旧后端，外加描述/输出接口；不是将内部函数换参数就变成NR。GF/GB和生成/状态耦合处不在本轮重构|
|消息与全生成分母|`jf_r20_vq_stagea_message_kernel_v1_5_1.py:35 MessageSpec`、`:46 FragmentState`、`:56 MessageState`、`:105 timely_by_class`|复用身份/重组/统计职责；按新TB承载映射适配，不能默认固定fragment等于TB|
|精确TBS|`jf_r20_channel_aware_profile_compatibility_v1.py:59 calculate_tbs`|复用纯离散计算；`run():156`的固定配置、EESM绑定和旧结果不作为新后端默认|
|时间几何|`jf_r20_vq_stagea_factorized_v1_1.py:34 SymbolInterval`、`:55 symbol_intervals`、`:78 data_window_symbol_ranges`|复用区间表达与检查方法；旧时间转换需来源绑定，`:107 best_packing`和`:166 packing_outcome`仍有CB/lane专用语义|
|独占资源工具|`jf_r20_channel_aware_profile_e1_cost_preflight_v1.py:48 pack_requests`、`:107 validate_no_overlap`；`model/resources.py ResourceBook.admit`|可作为独占参考或基础几何检查；拒绝重叠的整条链不能作为共享接收后端，不能仅删拒绝条件|
|共同严格CQF|`jf_r20_causal_cqf_projection_v2.py:17 EventBucketCqfService`，`:58 add`、`:141 advance_to`、`:148 drain`|完整消息的共同网关事件进入同一配置端点；不继承旧默认hop/容量/周期，不用原AoS统计代替|
|因果影子|`jf_r20_virtual_gateway_shadow_v1.py:27 ConfirmedShadowArrival`、`:81 observe_confirmed_success`；v2的`IncrementalVirtualGatewayShadow`|复用decode/known_tick隔离及累计账本；不继承旧profile动作评分和真实CQF状态|

必须显式排除三条捷径：

1. `profile_adapter():55`固定32 B PDU/TB；技术`run_trace():157`将event预标为reported，并在first_start一次EDF快照装箱。它不是新直传资格或全局可知队列的依据。
2. 消息核`_new_state():120`与`_candidate_fragments():209`依赖报告；`ExplicitOutcomes:78`提供逐message/fragment/attempt结果。共享接收必须按重叠批次联合结算，不能将这些单项结果当独立链路随机模型。
3. `g2_models.radio_capacity`明确是RE近似账本，非38.214 TBS算法；可参考账本分解，不能替代已有精确TBS函数。

### 5.1 legacy锚点新增边界，不在本轮修补

`mcg_gf_noma_v3.py:629—647`已明示GB实际单次polling、`T_retrans=1`，未完整实现原GB repetition。714—747、763—765行默认GB按RB聚合多流，没有把reserved时格坐标纳入该接收分组。因此它不能原样充当NR精确物理占用/HARQ后端。

另有局部输入契约不一致：`FrameStructure`的shared配置包含`total_slot_count`（system_model_v3.py:423—450）；动作投影字典（mcg_gf_noma_v3.py:331—340）缺该字段，后续整表替换（1203—1208），GB读取缺省0决定密度分母（667—672、196—198）。这里只登记为后继描述器需辨明的字段来源，不修补、不扩展bug审计、不据此推翻旧收益。

## 6. 五个接口与调用关系

接口名称为本次设计；已有函数与拟新增边界不能混为一谈。未知值为空，禁止以零、已报告、成功率或免费资源作兜底。

|设计接口|字段与职责|输入不足/不相容时|
|---|---|---|
|`MessageBinding`|源flow/device→message/UE身份；生成时刻、绝对deadline、payload、route/hop、协议承载。legacy Flow有path/hop字段，但具体绑定须核对；其相对期限要转换为生成时刻＋期限|payload/路由未绑定就不实例化数值MessageSpec或调用`_new_state`；不能继承32 B/20 B|
|`ResourceAccessView`|`PhysicalRegion`、旧/NR时间视图、PRB/BWP；每UE有效授权/共享组/签名或DMRS；本地data-ready、LCP/HARQ、方向/准备；嵌入上述`ActionApplicationRecord`|缺授权、生效时序或共享规则则无已定义服务；本地有数据不等于gNB已知，不伪造reported|
|`TbServiceContract`|适用规范分支、RE/MCS/Qm/R/层数/TBS；协议开销；TB ID、HARQ/RV与message字节区间映射；重复沿用TB身份|缺合法资源/开销/载荷则容量未定义。可以复用`calculate_tbs`的形式，不能运行固定profile枚举来选配置|
|`BatchRadioResult`|输入同一接收/干扰域内完整TxAttempt批次，含部分重叠关系；输出逐尝试解码、失败/碰撞原因、接收工作、各方知识/反馈时刻和恢复状态|NR共享接收模型未绑定则返回“未映射”。不回退为独立Bernoulli、不让无授权UE占用空闲矩形|
|`CompletedMessageEvent`|完整字节重组时刻、decode、gNB已知、UE反馈收到、共同合同下的gateway-entry；结果/丢弃原因和endpoint ID|decode不等于UE已收到ACK；未知转发/反馈时延不置零。完整消息只注入CQF一次|

调用关系如下；这里只画边界，不执行调用：

```mermaid
flowchart TD
    F[源Flow与业务身份] --> M[MessageBinding]
    H[因果已知历史] --> P[控制计划与生效记录]
    P --> A[ResourceAccessView]
    M --> U[各UE本地资格检查]
    A --> U
    U --> T[TbServiceContract与TxAttempt]
    T --> B[按接收域形成完整批次]
    B --> L[legacy GF与GB后端]
    B --> N[已绑定合同的NR后端]
    N --> X[未映射时停止该支服务定义]
    L --> R[BatchRadioResult与重组恢复]
    N --> R
    R --> C[CompletedMessageEvent]
    C --> Q[共同严格CQF与全生成分母]
    C --> S[仅合法已知事件进入因果影子]
    S --> H
```

实际连接顺序为：先确定控制权限/生效，再由各UE本地资格产生尝试；资源/TBS/承载齐备后进入共享接收；联合结果完成字节重组和恢复状态；最后进入共同端点。离线评价保留所有生成消息，在线控制器不读取未报告人口或真实CQF。

`legacy process_subframe`不是接收任意新TxAttempt列表的纯函数；首个封装只能沿用旧调用路径并转换其输出，不宣称两个后端已可互换。重复与反馈后恢复分开，恢复需重新检查合法资源与deadline；不能直接调用旧逐TB状态更新当NR HARQ。

共同端点沿用上轮A_ref/A_bridge/B_bridge身份。等待何种ACK后再入网关是共同研究合同需明确的选择，不是从NR规范直接推出的普遍顺序；本轮不改变goals.md的端点要求，也不把当前代码中decode/ack合并视为已完成对应。

## 7. 是否保留原文职责，以及后续投入边界

|层次|当前资格|不能由此声称什么|
|---|---|---|
|CTU描述、计账分解、五接口及调用位置|本轮设计完成|没有新API、执行成功或性能证据|
|普通NR资源、起点、重复和恢复的职责接口|条件性可保留，受权限、方向与生效过程约束|不是所有动作可每1 ms独立即时调整|
|64 CTU/16签名/SIC→同预算NR共享TB|未闭合；不进入完整后端实现|不能用正交替换或OCC长度宣称容量/机制等价|
|legacy NOMA/SIC作为明确的研究参照|可以保留并复用；解释差异已记录|不是已认证的标准NR共享接收器，也不是完整四动作作者实现|
|E1、VQ评价、训练及实际部署|均未取得资格或授权|接口设计完成不改变旧停止或打开科学门|

**推荐保留接口和既有后端，不进行“64 CTU等价NR共享服务”的代码投资。** 若主线下一步仍以标准NR为必需，真正需要的是已有可审计共享数据PUSCH接收实现及其适用能力、资源/接收成本和TB承载资料；普通CG配置字段继续补齐不能代替它。若采用原NOMA作为显式研究扩展，应明确这一模型取舍后再登记后继，不能让适配器暗中作出方向选择。

在这些材料或模型取舍未成立前，继续写包装器、补工程测试或训练，不能缩小最关键的容量与机制未知，故不推荐作为下一笔主要投入。正交NR可作为声明清楚的对照，但损失码域共享；OCC是有来源的候选，受重复组约束；二者均不能为追求正结果自动选为主模型。

本轮结论没有否决一般动态调度、共享CG或VQ引导RL。它关闭的是“现有profile工具加少量单位转换即可忠实、合法地继承原共享接入容量与四类自由度”的推断。

## 8. 来源、记录与保全

主要规范复用本地原件：[TS38.211 V19.5.0](../artifacts/jf_r20_anchor_first_migration_pair_design_v1_20261027/sources/ts_138211v190500p.pdf)，[TS38.214 V19.5.0](standards_adaptation_20261008/sources/ts_138214v190500p.pdf)，[TS38.321 V19.4.0](../artifacts/jf_r20_valid_cg_authorization_closure_v1/sources/ts_138321v190400p.pdf)，[TS38.331 V19.4.0](../artifacts/jf_r20_valid_cg_authorization_closure_v1/sources/ts_138331v190400p.pdf)，以及[冻结R2-2606038](assessment_20260930/local_sources/R2-2606038.txt)。条款如上；本轮未宣称读到最新Rel-20草案全部正文。

可核查记录：[输入快照](../artifacts/jf_r20_local_ctu_nr_adapter_design_v1_20261027/input_snapshot.json)、[结构化实现设计](../artifacts/jf_r20_local_ctu_nr_adapter_design_v1_20261027/design.json)、[只读保全核查](../artifacts/jf_r20_local_ctu_nr_adapter_design_v1_20261027/verification.json)。原目标、原协议、原结果及前轮设计均保留，不改判旧停止；未填写未知数值。
