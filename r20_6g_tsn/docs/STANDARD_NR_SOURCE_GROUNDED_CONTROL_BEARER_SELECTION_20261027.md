# 有来源的具体NR控制与承载配置设计

日期：2026-10-27。按用户新授权合理选定研究配置，而非等待现成全套配置。只读设计及静态算术；goals、代码、科学配置、业务、期限、预算、旧结果及停止不改；未生成业务、补跑、调参或训练。

## 1. 判断

**可以依据标准和公开实现合理选定配置；上一轮“没有在位配置便只能等待”的边界过窄。** goals.md已允许有依据、明示边界的研究约定。标准提供合法原语，研究者仍须选定并核查具体组合，不能把选择写成标准默认。

本轮选定设计候选C1：同48PRB/768上行预算，具体规定TDD、10000UE SR映射、有限CCE、CG/DG/HARQ、头部分解与共同CQF缓存。它是**标准发送原语＋理想接收的研究模型设计**，不是现成srsRAN配置、已测硬件或已采用可执行科学模型。

联合计算发现：在C1固定日历中，错SR相位组即使理想接收，也来不及走“先SR、后首DG”到CQF。该子分支的期望事件按期率上界约50%。**完整动作域保留有成本的主动DG，所以此上界不能否决全部控制器或标准NR。**

**当前仍不具正式E1数值执行条件，但理由已改变：不是配置一概不能选择，而是这份反应式发现路径已有明确期限损失，完整主动DG对照、技术适配及成本/合同尚未验证。** 本轮不训练，也不再为“缺默认值”反复做一般闭合。

## 2. 保持项与选择边界

保留J-NR0：10000原事件设备、Beta(3,4)/1000个1ms期、每设备一次事件、E2=2ms、20B条件业务；A0/A1/B0/B1原周期/相位/D1；768 PRB-symbol/ms上行上限；CQF单hop/phase0/125μs/3帧/12500bit及b+64线缆帧。旧停止、主要终点、业务及期限不改。

[SU完整资源包](../configs/jf_r20_vq_su_service_adapter_v1.json:12)及[特殊slot约定](../configs/jf_r20_vq_su_endpoint_timing_diagnostic_v1.json:19)给出每ms 48PRB、16UL＋10DL＋2guard。新布局保持数量，改变位置，不增加频谱、时间或上行面积。所有控制器共享配置、权限和代价。

下文S＝标准语义/原语，I＝既有研究坐标，R＝本轮研究选择，U＝仍未知。**R不写成S，合法取值不等于可靠性保证。**

## 3. 具体选值

### 3.1 日历、身份和周期服务

|对象|选值|依据与身份|
|---|---|---|
|时基/BWP|30kHz、normal CP、30720tick/ms、48PRB|I，保留原整数几何|
|日历|slot0 D8/G1/U5；slot1 D2/G1/U11|R，仍为D10/G2/U16，保留公共DL和较早周期服务|
|RRC方向表达|common 1ms：首D2、末U5，无整D/U slot，其余flex；dedicated填两slot为上述方向|S支持的机制，具体组合R；不免费加SFI|
|公共DL/SSB|slot0 S4–7全48PRB保留；单SSB/20ms按30kHz Case-C的S2–5放置时取消重叠S2控制occasion|R；4GHz是原场景名义频率，精确band/raster/PointA仍U，不称RF部署认证|
|身份|device i=0…9999保持；C-RNTI=0x0100+i|R，保留人口及策略无关身份|
|flow→UE|A0/A1/B0/B1分别属于device0/1/2/3；周期LCG0、事件LCG1；周期优先LCP|R，不额外增加UE或人为堆叠周期流；真实CE规则仍适用|
|承载身份/丢弃|周期DRB1/LCID3/QFI1，事件DRB2/LCID4/QFI2；PDCP discardTimerExt-r16分别ms1/ms2|R；本地R19仍定义ms1/ms2扩展值，不误称基础discardTimer有该值。PDCP入站与消息生成同tick为研究接口，完整CQF期限不变；不将PDCP丢弃等同于免费清空已发HARQ|
|周期CG|Type1，预先配置；slot0 S9–10，12PRB、MCS8；A用PRB0–11，B用12–23|R，公开周期先验直接服务，不强迫先SR|
|CG周期/偏移|A为56symbol，B为112symbol；A0/A1/B0/B1偏移9/37/9/65symbol|旧2/4ms及相位的推导，I＋R|
|HARQ|DG用16进程；四周期UE的CG单过程，DG避开该过程；另配CS-RNTI=0x8000+i（i=0…3）|S字段/语义，具体分配R；不固定删减有用重传次数，按buffer、处理、资源和期限筛选|

测量起点为已连接、无DRX、已安装RRC的R条件；初始化是所有方法共同前置成本，单列而非声称免费。传播、guard与RF切换仍需条件核验。该模型不认证10000UE真实连接栈。

### 3.2 完整10000UE的SR映射

选择format0、1PRB×1symbol、12个不同initialCyclicShift，无OCC/跳频、共同基序列。周期sl4＝2ms，sr-ProhibitTimer=ms1、sr-TransMax=n4；首次本地准备预算1096tick。format/字段是S，具体取值和处理预算是R。

按顺序定义417个物理SR块：slot0 S11–13各48块；slot1 S3–7各48块；slot1 S8的PRB0–32共33块。

对UE i：g=i mod2，v=floor(i/2)，b=floor(v/12)；选择第b块、循环移位v mod12；sl4 slot offset为2g＋块所在slot。两组各5000UE，每ms交替接收。每个UE的配置机会唯一，UE本地资源ID不作为小区人数上限。

满12CS只在明示研究条件下正交：完全同步、残余CFO=0、每UE在该PRB为非零平坦复信道、共同基序列、无其它UCI混合。不同移位的12点复指数内积为0，故该理想块可判别；真实多径、噪声、误检/漏检是U，不能冒充已验证工业可靠性。

预约并集为417 PRB-symbol/ms，占768的54.30%；剩351给CG/DG/恢复。每ms须监测5000候选，直接12点相关约60000 complex MAC/ms/天线，另加FFT、阈值及上报；满符号峰值需求约194M complex MAC/s/天线。一个短符号的接收/调度可用预算是R，硬件能否满足是U，不能只计平均10条positive。

SR与slot0 S9–10数据不重叠。固定12×2矩形有一个每ms13TB的可核装箱，包含周期CG；碎片仍计费。首个结构分支不引入独立SRS或信道自适应，只用固定MCS、DMRS和允许的SR/授权历史；不将旧SRS能力默认为新输入。

### 3.3 有限PDCCH与同权主动DG

CORESET1＝48PRB×2symbol、non-interleaved，每occasion16CCE，AL2。SS-A每slot S0开始，SS-B每2slot offset0 S2开始，各8个AL2候选，其它AL为0。最繁slot共16候选/32CCE，低于μ1基本36/56监测界。具体AL及理想无误码控制是R，不是标准可靠性保证。

普通ms三个occasion，gross最多24条DCI；SSB epoch取消SS-B后为16条；1000ms gross共23600条。这不是净容量，公共控制/处理须占保留池。DL480面积分为两个SS-A的192、SS-B的96、公共池192；SSB时取消的96转作公共用途。guard96、UL768，合计仍为原48×28＝1344物理格。

采用单UE DCI0_0，配置同slot K2=0、跨slot K2=1及合法TDRA。S0–1控制到同slot S9数据间隔7672tick≥7124；S2–3不能赶同slot S9，但可给后续机会预授权。公开实现未必支持此完整组合，不能直接套其YAML宣称运行。

**所有方法均允许付费主动DG，不以收到SR为硬前提。** 控制器可据公开Beta先验和该UE已有历史授权；空队列跳发也不退还已占DCI、PUSCH预约或接收候选成本，不即时免费回收。反应式规则、主动规则、短规划和未来RL同权；不能删除主动DG后制造增量。

### 3.4 真实头部分解

承接原消息—网关封装口径：20B是进入无线业务承载的消息，网关按登记flow形成b+64帧；不是空口透明运输完整Ethernet/IP帧。消息大小与CQF终点不改，但这项R边界必须公开，不能同时宣称完整5GS透明TSN桥。若要求完整帧上空口，本配置须重新核算，不擅增删头部。

|组成|主选字节|身份|
|---|---:|---|
|业务|20|I|
|UL SDAP|1|TS37.324；R选择带QFI|
|PDCP 12bit SN|2|TS38.323；R|
|用户面完整性MAC-I|0|R不启用用户面完整性，安全性能不在主张；非标准默认，启用须另加4B|
|完整未分段RLC UM|1|TS38.322；R选UM，不加RLC ARQ|
|MAC SDU子头|2|TS38.321，长度<256B|
|Short BSR及子头|2|适用时按标准规则，非强制每包携带|
|单LCG合计|28|4B padding后占32B TB|

四周期UE可能两LCG非空，按真实Long/Truncated BSR处理；一个SDU加两LCG Long BSR及子头共5B时为31B，仍在32B内。其它CE/分段重新检查；完整发送后BSR可依法取消。PHY CRC不再重复按业务字节扣除。

12PRB×2symbol、MCS8、单层、每PRB6 DMRS RE：N_RE=216，Qm=2，R=602/1024，离散TBS=256bit。复用[既有精确TBS结果](../artifacts/jf_r20_channel_aware_profile_compatibility_v1/results.json)，不沿用其未分解12B处方；算得下不等于传得可靠。

本地TS38.321/323/331结合外部官方补证：[RLC TS38.322 V19.2.0](https://www.etsi.org/deliver/etsi_ts/138300_138399/138322/19.02.00_60/ts_138322v190200p.pdf)、[SDAP TS37.324 V19.0.0](https://www.etsi.org/deliver/etsi_ts/137300_137399/137324/19.00.00_60/ts_137324v190000p.pdf)。

### 3.5 CQF与信息

原C/hop/phase/双服务上限/b+64不变。选48帧、4032B有限待服务缓存，EDF保留/服务，溢出丢最晚期限；所有消息仍在全生成分母，在途另记。48来自最大2ms寿命×8cycle/ms×3frame的保守有限界，不是标准默认或可行证明。

生成真值对gNB隐藏；2ms SR不能自动精确识别生成期，所有方法只能用合法时窗/共同belief。真实CQF队列不暴露，VQ用明示因果估计/反馈，实际合同仍按完整离线账本评价。

## 4. 联合证书和期限反例

[静态证书](../artifacts/standard_nr_selected_control_bearer_design_v1_20261027/static_certificate.json)核对10000唯一配置机会、资源并集、控制容量、头部及CP时间。未生成流量或评价控制器。保留数据解码1096、转发1536和UE准备7124tick的既有研究坐标：

|路径|条件CQF完成|意义|
|---|---|---|
|周期CG，slot0 S9–10|0.625ms|新传可赶D1；本布局反馈后恢复赶不上同D1|
|当期相位最早SR→slot1首DG→S9–10|1.125ms|可赶E2；下一期早UL恢复可为1.625ms|
|错相位最早SR→下一ms slot1首DG→S9–10|2.125ms|理想接收也错过E2|

错相位最早SR于生成后1.392969ms开始，可用约1.464323ms；下个DL为1.5ms，PUSCH为1.821615–1.892969ms，网关约1.978646ms，晚于严格1.875ms门。更晚SR不可能改善。

两组事前各5000、同一Beta分布，故期望至多一半事件可及时进入这条先SR后DG路径；容许4个周期UE的合法CG/CE旁路，保守上界50.04%。**这是期望、有限人口、SR驱动子分支界；不是逐轨迹或完整控制器上界。主动DG是合法反例，完整动作域不删除它。**

若rho_E>0.5004，可解析否决该SR驱动子分支，无需先写仿真。rho尚未登记时不能声称已违反实际SLA，低于此界也不证明可行。若把同一12CS方案改成每ms覆盖10000UE，至少834 PRB-symbol/ms，超过768、尚无数据；这说明2ms选择的面积理由与等待代价，并非所有接入技术上界。

## 5. 公开实现与复用

[srsRAN配置参考](https://docs.srsran.com/projects/project/en/latest/user_manuals/source/config_ref.html)提供SR/F0、CORESET及候选原语，本轮不照抄其默认SR20ms。其选项范围是实现能力，不是标准上限。

源码固定到提交`4bf1543936d062686d64c10724d2f27a9854f065`的[du_types.h](https://raw.githubusercontent.com/srsran/srsRAN_Project/4bf1543936d062686d64c10724d2f27a9854f065/include/srsran/ran/du_types.h)，单DU实现上限1024。不能原样配置10000便声称支持；该限制也不否决现有离散模型表示10000身份，不要求为E1重建NR全栈。

复用整数时基、calculate_tbs、冲突检查、全生成账本、CQF、因果影子和强规则。薄适配仅保留device身份，按SR/CCE目录产生因果观测/授权，应用真实CE/字节与HARQ状态。未经适配与目标盲检查，设计JSON不是可执行配置。

## 6. E1裁定

|问题|当前结论|
|---|---|
|配置能否合理选定|能，本轮已有具体S/I/R/U选值|
|10000身份与资源/承载能否明确表示|理想机制设计可以；不是实测接收或现成srsRAN资格|
|SR首DG能否保证全部人口到CQF|不能，C1已有期限反例及条件上界|
|完整主动DG候选是否已否决|没有，主动DG尚未比较，50%不能充当全局上界|
|混合合同/VQ/RL收益是否成立|没有新证据|
|E1数值执行是否就绪|否，只完成只读设计和解析筛选，未授权新执行|

若继续，最小有价值工作是固定C1，在完整共同权限下核对SR反应式与付费主动DG/短规划的质量边界和逐类可达域，不扫描SR周期、MCS、期限找正号。C1不能直接写成高保护混合流已可行。

执行前仅需必要的device/观测/授权/承载薄适配、同权主动DG基线及一次目标盲技术/成本预检，再冻结rho或参数域、主要意义幅度、数据和硬预算。接收误检/漏检、RF栅格、实际控制覆盖及处理能力仍是U；理想分支可检验乐观机制边界，正结果不认证部署。无需完整NR/TSN或训练栈，不以精确小模型可解否决RL。

本轮已从等待参数推进为具体配置和反例；旧停止、题目、三要素、业务、期限与预算全部保留，无新业务结果或学习证据。

[结构化选值](../artifacts/standard_nr_selected_control_bearer_design_v1_20261027/design.json)、[固定来源](../artifacts/standard_nr_selected_control_bearer_design_v1_20261027/public_implementation_source.json)、[保全核查](../artifacts/standard_nr_selected_control_bearer_design_v1_20261027/verification.json)。
