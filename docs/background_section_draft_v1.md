# 「研究背景与问题提出」修正稿 v1（开题口径 · 可直接替换）

> 依据：`background_claim_verification.md`（五处修正）＋ 附论二（三条杠杆）。
> 口径：零结果前提；**不点名任何具体机制**；无英文实词；每条论断挂引用。
> 引文编号见文末，**⚠️ 标记者写入正文前须补核**。

---

## （一）背景与根本矛盾

工业互联网上行链路需要为大量工业传感与控制设备提供端到端确定性传输。第五代移动通信（5G）与时间敏感网络（TSN）在 3GPP R16 透明网桥架构下的融合，为工业网络的无线化升级提供了标准路径。已有工作指出，两域在接口处存在**根本性冲突**：5G 传输固有的随机时延与 TSN 时域门控的刚性时刻相抵触，落在门控窗口之外的数据将错过发送时隙 [1]。其根源在于**调度粒度的异质**——5G 采用时频二维多址接入，TSN 采用时域调度，两者的异质使联合调度难以实现 [2]。**本课题的着力点不在于重复指出该冲突，而在于给出不以联合优化为前提的应对方式。**

需要说明的是，这一冲突**无法仅靠配置期信息消除**。可按信息的时间尺度分三层看：**配置期**（业务周期、参考时间与偏移）可由网络侧下发给接入网 [2]；**慢变层**（设备加入退出、负载迁移）需经重新配置，而标准自身即指出该过程存在脆弱性 [2]；**帧级**（竞争状态与突发叠加）在运行期不交换控制信令的前提下**不可知**。因此，即便配置期信息可得，**帧级决策仍只能依据各决策点本地可得的信息做出**。

## （二）空口侧的问题线索

在空口侧，配置授权（CG）与半持续调度（SPS）等机制可预先配置周期性的传输资源，但配置与维护开销随设备规模增长，且其数量受标准上限约束 [4]，在设备动态进出的场景下重配置代价突出 [3][5]。共享免授权接入免除了逐流配置与调度请求握手，因而被视为海量设备接入的可行路径 [5]。

然而，**该路线的既有研究以"到达时刻不由设备自身决定"为共同前提**：一类工作明确以**稀疏、事件驱动的业务**为基本假设 [6][7]；更贴近本场景的多重配置授权类工作虽以**突发到达**建模，但其框架把每个授权的**起始时隙**（即传输时机）作为**网络侧可配置的参数**加以优化 [8]。而工业场景以**周期同步业务**为主 [5]，其到达时刻本可由设备自身的时间结构决定——**这一可利用的结构，在现有框架中并未作为设备自主的决策量**。两类业务到达结构的差异及其后果，正是需要被刻画的量。

**此外，放宽同步要求的机制亦未解决该问题**：异步整形机制（IEEE 802.1Qcr）虽然不依赖全网时钟同步 [9]，但其代价是**逐跳的整形状态**与**逐流的速率／突发参数配置**——即并非"少用信息"，而是**把对时钟同步的依赖换成了对逐流状态与配置的依赖**；有线域下对两类整形器的对比评估进一步表明，异步整形**在稀疏业务下表现良好，却在周期性业务的中高负载下表现不佳** [10]。

因此，**当大量周期同步设备共享免授权资源时，其到达在时间维度上的分布特征、该特征对端到端确定性的影响程度，以及其成立与失效的条件，均有待系统刻画。**

## （三）TSN 与跨域侧的补刀

在 TSN 侧，时间感知整形与循环排队转发可提供有线域的确定性，但无线域传输时间的不确定性使门控配置面临困难 [8]。跨域联合调度虽能在一定程度上缓解两域失配，但其前提是获取全局流信息并进行集中规划 [8]；**已有跨域方案或在网络侧集中决策，或依赖跨层可观测量与中心化训练信号——例如以**多智能体强化学习配合中心化评价信号**实现"去中心化"调度 [10]，或**由网络侧读取无线传输表现与有线资源状态**后分配注入时隙 [11]；其共同点是**均以超出决策点自身的信息为前提**。**

需要一并说明的是，标准为该场景提供了"由核心网下发业务周期与参考时间／偏移"的通道 [2]。**本课题将该通道作为对照的一档纳入比较，而非默认其不可用。**

在上述前提下——**决策点仅具本地可得信息、不逐流规划传输时机、不做跨域联合调度**——端到端确定性可保证到什么程度、失效边界在哪里、突破该边界需要付出何种信息代价，**尚不清楚**。

## （四）研究目标

针对上述问题，本课题拟研究**局部信息约束下的 5G-TSN 上行确定性传输方法**，以截止期内成功传输的流数为目标量，并探索利用决策点自身可得的业务时间结构改善传输表现的可行路径。**此处所指的是设备自身的周期及其所属类别可算出的性质；该信息属于设备自知识，不属于网络侧配置。**

研究拟沿三个层面展开：

- **其一，把"信息的可获得性"作为显式自变量。** 考察不同信息级别下可达的确定性，形成逐级可比的对照阶梯；
- **其二，给出双向结论。** 既构造达到该水平的确定性规则，也给出与调度策略无关的残余上界，从而回答"哪一部分是任何信息都换不来的"；
- **其三，给出适用边界。** 通过理论分析与多工况仿真，在端到端时延、可靠性与信息新鲜度等指标上**考察其表现与适用条件**（是否改善、在何种条件下改善，均为待检验的问题），并与逐流配置、跨域联合调度、免授权共享接入等方案在同一实验条件下逐级比较。

**研究结论限定于所声明的仿真范围，不主张外部效度。**

---

## 改动对照（相对用户原稿）

| # | 原稿 | 修正稿 | 依据 |
|---|---|---|---|
| 1 | "二者在调度粒度上存在固有失配"（无引用） | **"已有工作已指出…根本性冲突 [1]；本课题着力点不在于重复指出"** | ⛔ 不可当自己的发现（已有工作提出）→ **引作同盟＋写清 Δ** |
| 2 | "使得…往往只能基于各自的本地信息独立决策" | 增**时间尺度三层**，并把局部性写成**该部署形态下的结果** | 化解最大质疑：配置期信息 ≠ 运行期信息；**局部性＝部署选择，须代价论证** |
| 3 | 未提标准通道 | **"标准提供由核心网下发周期与偏移的通道 [2]；本课题将其作为对照的一档"** | 不把"网络侧没有该信息"当事实；**不忽略最强反例** |
| 4 | "较少利用周期业务自身的时间结构，也较少延伸至下游 TSN 网关" | **整句删除**，改为"已有跨域方案…**其共同点是均以超出决策点自身的信息为前提**" | 已证不成立（DecAge 用 CG 偏移；FDRS 延伸到注入槽） |
| 5 | "…尚未得到系统研究" | **"…尚不清楚"** ＋ 明确"在**该部署形态下**" | ⛔ 不用"别人没做 X"组织贡献 |
| 6 | "改善能力" | **"表现与适用条件"**（是否改善、何时改善为待检验） | 预设了改善 ＝ 泄漏 |
| 7 | "利用业务自身时间结构" | **"设备自身的周期及其所属类别可算出的性质；属设备自知识，不属网络侧配置"** | 不如此限定则**与局部信息约束自相矛盾** |
| 8 | "流量模型 mismatch" | **"到达结构上存在显著差异"** | 术语纪律：正文不夹英文实词 |
| 9 | 单点式目标 | 增**三个层面**：信息阶梯／双向结论／适用边界 | 三条价值杠杆 |
| 10 | — | 增"**不以联合优化为前提**" | delta 定位到问题形态 |

## 引文清单（核验状态）

| 编号 | 条目 | 状态 |
|---|---|---|
| [1] | Y. Peng, Y. Yang, K. Zhang, J. Hao, B. Li, "A Cross-Domain Joint Scheduling Framework for 5G and Time-Sensitive Networking to Mitigate Latency Jitter," *Proc. 2025 IEEE 25th Int. Conf. on Communication Technology (ICCT)*, pp. 1139–1143, 2025（IEEE Xplore 文档号 11374266；含原句 *a fundamental conflict arises at their interface*） | ✅ **v7 §8.4 已在库** |
| [2] | Y. Zhang, Q. Xu, C. Chen, M. Li, X. Guan, T. Q. S. Quek, "Seamless Scheduling for NFV-Enabled 5G-TSN Network: A Full-Path AoI Based Method," *IEEE Trans. Industrial Informatics*, 20(12):13513–13525, Dec. 2024. DOI 10.1109/TII.2024.3396299 | ✅ 卷期页/DOI 已核 |
| [3] | 3GPP, *TR 38.825*, §6.5.2 表 6.5.2-1（第 1 行：周期／报文大小／参考时间与偏移宜由核心网下发；第 4 行：非整数倍周期时以 RRC 重配置等为缓解手段） | ✅ 条款已核 |
| [4] | 3GPP, *TS 38.331*：`maxNrofConfiguredGrantConfig-r16 INTEGER ::= 12`（每带宽部分最多 12 个配置授权） | ✅ 已在 v7 §8.1 |
| [5] | A. Larrañaga-Zumeta, M. C. Lucas-Estañ, J. Gozálvez, A. Arriola, "5G configured grant scheduling for seamless integration with TSN industrial networks," *Computer Communications*, vols. 226–227, art. 107930, 1 Oct. 2024. DOI 10.1016/j.comcom.2024.107930 | ✅ 卷期/文号/DOI 已核 |
| [6] | L. Liu, E. G. Larsson, W. Yu, P. Popovski, Č. Stefanović, E. de Carvalho, "Sparse Signal Processing for Grant-Free Massive Connectivity: A Future Paradigm for Random Access Protocols in the Internet of Things," *IEEE Signal Processing Magazine*, **35(5):88–99, Sept. 2018**. DOI 10.1109/MSP.2018.2844952 | ✅ 卷期页/DOI 已核 |
| [7] | A. Jacquelin, M. Vilgelm, W. Kellerer, "Grant-Free Access with Multipacket Reception: Analysis and Reinforcement Learning Optimization," *WONS* 2019 | ✅ 会议已核 |
| [8] | Y. Liu, Y. Deng, M. Elkashlan, A. Nallanathan, G. K. Karagiannidis, "Optimization of Grant-Free NOMA With Multiple Configured-Grants for mURLLC," *IEEE J. Selected Areas in Communications*, **40(4):1222–1236, Apr. 2022**. DOI 10.1109/JSAC.2022.3143264（CG 以「竞争单元数／**子帧内起始时隙**／重复次数」三参数刻画；流量模型为 *bursty*） | ✅ 卷期页/DOI 已核 |
| [9] | IEEE, *802.1Qcr-2020 — Bridges and Bridged Networks, Amendment 34: Asynchronous Traffic Shaping*, 6 Nov. 2020. DOI 10.1109/IEEESTD.2020.9253013 | ✅ 标准号/DOI 已核（**原误写为 802.1Qbr，已改正**） |
| [10] | A. Nasrallah, A. S. Thyagaturu, Z. Alharbi, C. Wang, X. Shao, M. Reisslein, H. Elbakoury, "Performance Comparison of IEEE 802.1 TSN Time Aware Shaper (TAS) and Asynchronous Traffic Shaper (ATS)," *IEEE Access*, **7:44165–44181, 2019**. DOI 10.1109/ACCESS.2019.2908613 | ✅ 卷期页/DOI 已核。⚠️ **该评估的对象是有线域环形网络**，引用时须保留此限定（不可直接外推到 5G 段） |
| [11] | M. Li, S. Guo, C. Chen, C. Chen, X. Liao, X. Guan, "DecAge: Decentralized Flow Scheduling for Industrial 5G and TSN Integrated Networks," *IEEE Trans. Network Science and Engineering*, 11(1):543–555, 2024. DOI 10.1109/TNSE.2023.3301879 | ✅ 作者/卷期页/DOI 已核 |
| [12] | H. Liu, M. Li, F. Gu, Q. Li, W. Zhang, S. Guo, "End-to-End Flow Scheduling Optimization for Industrial 5G and TSN Integrated Networks," IEEE（文档号 10901200；GF-CQF ＋ 分布式调度，决策点在基站）＋ v7 §8.4／§8.5 其余跨域与学习型条目 | ⚠️ 年份/会议待核（条目已在库） |

## 待补与限定（本轮更新）

| 候选 | 用途 | 状态 |
|---|---|---|
| ~~"两域接口根本性冲突"的直接出处~~ | — | ✅ **已核销**：= [1] Peng et al., ICCT 2025（**v7 §8.4 已在库**） |
| ~~DecAge 出处~~ | — | ✅ **已核销**：= [10] *IEEE TNSE* 11(1):543–555, 2024 |
| **IEEE SPM 2018 卷期页**（Liu, Larsson, Yu, Popovski, Stefanović, de Carvalho） | 稀疏假设的经典出处；**亦可暂引 arXiv:1804.03475 版** | ⚠️ 待补 |
| **"适合稀疏、周期性中高负载不及时域门控"的一手出处** | 该判断是"答案不平凡"的关键证据 | ⚠️ **须核一手**（现为二手转述） |
| **多重配置授权（MCG）的直接前作**：Y. Liu, Y. Deng, M. Elkashlan, "Optimization of Grant-Free NOMA With Multiple Configured-Grants for mURLLC," *IEEE JSAC* 40(4):1222–1236 | 靶标方案 MCG-GF-NOMA 的直接前作；**核对它是否同样以稀疏业务为假设**，可强化第二段 | ⚠️ 待核内容 |

> 建议：**这两条一旦核到，第一段与第三段的 Δ 陈述即可从"以超出决策点自身的信息为前提"进一步收紧为具名对照。**

---

## 本轮补核与更正（2026-09-16）

### ✅ 三项补核结果（全部已写入正文或清单）

| 项 | 结果 |
|---|---|
| **ATS 标准号** | 修正稿原写 `IEEE 802.1Qbr` —— **错误**。正确为 **`IEEE 802.1Qcr-2020`**（Bridges and Bridged Networks, Amendment 34: Asynchronous Traffic Shaping），2020-11-06 发布，DOI 10.1109/IEEESTD.2020.9253013。**正文与引文清单均已改正。** |
| **"根本性冲突"的出处** | **已核到**：Y. Peng, Y. Yang, K. Zhang, J. Hao, B. Li, *Proc. 2025 IEEE 25th ICCT*, pp. 1139–1143, 2025（IEEE 文档号 11374266），原文含 *"a fundamental conflict arises at their interface"*。**⚠️ 该条目本来就已在 `v7 §8.4` 中**（写作 `*Proc. 2025 IEEE 25th Int. Conf. on Communication Technology (ICCT)*`）。⇒ **第一段已恢复"根本性冲突"这一更强措辞，并有出处支撑。** |
| **DecAge 出处** | **已核到**：M. Li, S. Guo, C. Chen, C. Chen, X. Liao, X. Guan, *IEEE Trans. Network Science and Engineering*, **11(1):543–555, 2024**, DOI 10.1109/TNSE.2023.3301879。关键词：*5G+TSN flow scheduling, grant-free CGs, cyclic queuing and forwarding, multi-agent reinforcement learning*。⇒ 第三段已把该最近邻**具名摆明**。 |

### ⚠️ 一处我自己的错误结论（在此更正）
本轮之前我判断"**`v7 §8.4` 里没有'接口冲突'这条条目，须新增**"。**该判断错误。**
原因：我按字符串 `"ICCT 2025"` 检索条目，而条目实际写作 `"*Proc. 2025 IEEE 25th Int. Conf. on Communication Technology (ICCT)*"`，写法不同故未命中。
⇒ **更正：该条目一直在库，无需新增。** 教训：**核查"在不在库"要按关键词与作者检索，不要按自己习惯的简称检索。**

### ATS 论断的精确化（正文相应改动）
原稿把异步整形写成"依赖逐跳、逐流的整形状态，并非仅依据本地信息的决策"——方向对，但不够准确。
**精确表述**：异步整形**不依赖全网时钟同步**，但代价是**逐跳的整形状态**与**逐流的速率／突发参数配置**
⇒ 它不是"少用信息"，而是**把对时钟同步的依赖换成了对逐流状态与配置的依赖**。**这个说法更硬，也更难被反驳。**

### 仍待补（3 项）
1. IEEE SPM 2018 卷期页（可暂引 arXiv:1804.03475 版）；
2. **"适合稀疏、周期性中高负载下不及时域门控"的一手出处**（现为二手转述，而它是"答案不平凡"的关键证据）；
3. 多重配置授权（MCG）直接前作的内容核对：Y. Liu, Y. Deng, M. Elkashlan, *IEEE JSAC* 40(4):1222–1236。
