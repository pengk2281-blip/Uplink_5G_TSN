# 文献集主题索引

本目录是文献集唯一的论文存放位置，按主题分为 5 类。原 `public_sources/` 和 `user_downloaded/` 已按要求清空删除；`../README.md`、`../r22_version_comparison.md`、`../industrial_uplink_vq_scenarios.md` 中的链接已同步改到本目录的分类路径。

分类规则：
- `6G-TSN/`：题目或摘要明确涉及 6G 与 TSN 集成（含 6G 工业子网/HRLLC 中的 TSN 融合）。
- `5G-TSN/`：以 5G-TSN 网络机制、调度、资源分配、仿真为主。
- `Factory-PLC/`：以工业控制、PLC/控制器、工厂自动化、机器人/AGV 业务为主。
- `General-TSN/`：纯 TSN、无线 TSN、通用调度方法或综述，不明确绑定 5G/6G。
- `RL-Methods/`：通用 RL 安全、字典序多目标、信用分配、训练—部署解耦；不绑定 5G/6G/TSN 场景。

一篇论文只放一个主类；跨类关系在下面标注。

## 6G-TSN/（12 篇）

| 文件 | 题录/主题 | 备注 |
|---|---|---|
| `2024_Yang_DetFed.pdf` | DetFed：6G-oriented TSN 上的确定性联邦学习 | 6G + TSN + FL |
| `2025_Ahmed_6G_TSN_Time_Sync_Hot_Standby.pdf` | 6G-TSN 时间同步热备（项目网站 9 页稿） | 与下一项同题不同版 |
| `2025_Ahmed_6G_TSN_Time_Sync_Hot_Standby_IEEE_ICCCN.pdf` | 同上，IEEE ICCCN 2025 会议版（6 页） | 版本身份见 `../r22_version_comparison.md` |
| `2025_Li_Cross_Domain_Determinism_Towards_6G.pdf` | 面向 6G 的跨域端到端确定性 | 跨域调度 |
| `2025_Munoz_gPTP_TSN_6G.pdf` | gPTP 与工业数据流量在 TSN-6G 中的联合调度 | IEEE Access 2025 |
| `2026_6GIA_Connected_Industry_Workshop_Report.pdf` | 6G-IA 连接工业 workshop 报告（2026-05-12） | **上行调度被列为 6G 工业单一最大技术缺口**；PLC-to-device、AGV/AMR、>100 UE 控制环 |
| `2026_DeAndrade_6G_TSN_PDV_Compensation.pdf` | 6G-TSN 包时延变化补偿（虚拟时隙） | arXiv 2602.21444；与 VQ 概念需划界 |
| `2026_Det5G_Closed_Loop_Determinism_5GAdvanced.pdf` | Det-5G：5G-Advanced 工业闭环控制的确定性缺口 | arXiv 2609.07386；**闭环周期作为调度对象**，DL/UL 联合；非 6G-TSN、无 VQ/RL |
| `2026_Li_Toward_6G_Deterministic_Networks_IEEE_CommMag.pdf` | 6G 确定性网络的需求、技术与挑战（综述） | IEEE Communications Magazine 2026-08；DOI 10.1109/MCOM.001.2500724；用户补下 |
| `2026_Distributed_Online_Learning_6G_Industrial_Subnetworks.pdf` | 6G 工业子网时间关键通信的分布式在线学习 | arXiv 2605.06437 |
| `2026_Explanation_Guided_FDRL_6G_inX.pdf` | 6G in-X 子网 MARL+FL+XAI 资源分配 | arXiv 2609.24102；非 TSN |
| `2026_Sheng_HRLLC_TSN_MAPPO.pdf` | 6G HRLLC + TSN 融合的 MAPPO 调度 | IEEE TWC 2026；最直接的 6G-TSN+RL |

## 5G-TSN/（22 篇）

| 文件 | 题录/主题 | 备注 |
|---|---|---|
| `2020_Yan_Infocom_Injection_Time_Planning.pdf` | 5G-TSN 注入时间规划 | Infocom 2020 |
| `2021_Sun_ChannelAware_5G_TSN_Joint_Scheduling_CN.pdf` | 基于无线信道信息的 5G-TSN 联合调度 | 通信学报 2021 |
| `2022_Liu_Grant_Free_NOMA_MCG_Preprint.pdf` | Grant-Free NOMA + MCG | 预印本 2022 |
| `2023_Larranaga_CG_Industry4.pdf` | 5G CG 调度支持 Industry 4.0 | WONS 2023 |
| `2023_LucasEstan_CG_Scheduling_TSN_5G_Beyond.pdf` | CG 调度支持 5G and Beyond 的 TSN 流量 | VTC2023-Fall |
| `2023_Zhu_DRL_Joint_Scheduling_5G_TSN.pdf` | DDPG 联合调度 5G-TSN | MDPI Electronics 2023 |
| `2024_Larranaga_5G_Configured_Grant.pdf` | 5G CG 与 TSN 工业网络无缝集成 | Computer Communications 2024 |
| `2024_Li_DecAge_5G_TSN.pdf` | DecAge：工业 5G-TSN 去中心化流调度 | IEEE TNSE 2024 |
| `2025_5GTSN_Indoor_Factory_Performance_Evaluation.pdf` | 5G-TSN 室内工厂性能评估（3GPP InF） | arXiv 2501.12792；Zanbouri 等；AGV/机器人/无人机业务参数 |
| `2025_Cheng_E2E_Deterministic_Scheduling.pdf` | 跨融合网络的端到端确定性调度 | 2025 |
| `2026_Becker_Joint_Resource_Allocation_Preprint.pdf` | 5G TDD 上行与 TAS 的透明集成 | NOMS 2026 |
| `2026_Chahed_Adaptive_DRL_Scalable_TSN.pdf` | 可扩展 TSN 调度的自适应 DRL（规则引导 warm-start） | IEEE 2026；通用 TSN 方法，非 5G 专属 |
| `2026_Li_Cross_Layer_QoS_5G_TSN.pdf` | 5G-TSN 跨层 QoS 映射与联合调度 | 2026 |
| `2026_nascTime_5G_TSN_Bridge_Simulation_Framework.pdf` | nascTime：5G-TSN 桥全栈仿真框架 | arXiv 2604.04616；工厂场景仿真工具 |
| `2026_Rodriguez_5G_Latency_Jitter_Preprint.pdf` | 5G 抖动对 TAS 调度影响的实测 | arXiv 2603.07309 |
| `2026_Scaling_5G_TSN_Bridges_Heterogeneous_Traffic.pdf` | 5G-TSN 桥可扩展性与异构工业流量调度 | arXiv 2608.14386；工厂场景 |
| `2026_Shared_Transmission_5G_TSN_Scheduling.pdf` | 基于共享传输的 5G-TSN 确定性调度 | IEEE CISCE 2026；作者/卷期待核 |
| `2026_Su_Hierarchical_5G_TSN.pdf` | 分层 5G-TSN 架构与负载均衡 | 2026 |
| `2026_Zhang_Ensemble_Asynchronous_5G_TSN.pdf` | 集成 DRL 的 5G-TSN 异步调度 | 2026 |
| `2026_Zhang_Time_Triggered_PPO_TSN_5G.pdf` | 时间触发流的 PPO 调度（TSN-5G） | IEEE IoT Journal 2026 |
| `面向5G-TSN融合网络的确定性流量调度方法.pdf` | 双层 QoS 映射 + GAT + DRL 路由 | 北邮学报 2026；全文来自用户补下 |
| `Deterministic_Flow_Scheduling_in_5G-TSN_for_IIoT_A_Learning-Based_Adaptive_MCG-GF-NOMA_Approach.pdf` | MCG-GF-NOMA + PPO 的 5G-TSN 确定性流调度 | ICCC 2025 会议版；期刊版（TCCN 2026，CMA-PPO）尚缺 |

## Factory-PLC/（7 篇）

| 文件 | 题录/主题 | 备注 |
|---|---|---|
| `2021_AII_5G_TSN_Deployment_WhitePaper_CN.pdf` | 工业互联网产业联盟《5G+TSN 融合部署场景与技术发展白皮书 V1.0》 | 2021-12；远程控制、智慧矿山、跨产线协同等中文业务场景 |
| `2025_Biosca_Caro_Industrial_5G_Manufacturing.pdf` | 工业 5G 制造场景 | Electronics 2025；亦属工业 5G |
| `2026_Gidlund_Deadline_Driven_Industrial_CPS.pdf` | 期限驱动的确定性无线工业 CPS | IEEE TICPS 2026；作者/年份已确认 |
| `2026_HoL_Hybrid_Lyapunov_5G_TSN_Indoor_Factory.pdf` | HoL + Hybrid Lyapunov 的 5G-TSN 过载鲁棒调度 | arXiv 2609.26011；AGV 混合流，**VQ/Lyapunov 正面近邻** |
| `2026_IEEE60802_Industrial_Automation_Use_Cases_v0.5.pdf` | IEEE 802.1《Additional TSN Industrial Automation Use Cases v0.5》 | 2026-07；**用例 01 无线确定性、03 vPLC、04 Remote vPLC**；60802 目前只覆盖有线，无线是第二版 |
| `2026_TSN_Over_5G_Industrial_Control.pdf` | TSN over 5G 用于工业控制系统 | 年份/作者待核 |
| `2026_Wireless_Synchronous_Robotic_Control_5G.pdf` | 5G + 边缘云中的无线同步机器人控制 | 年份/作者待核 |

## General-TSN/（10 项）

| 文件 | 题录/主题 | 备注 |
|---|---|---|
| `2022_AoI_Lyapunov_D3QN_Scheduling.pdf` | AoI 约束下 Lyapunov + D3QN 调度 | arXiv 2203.05656；**虚拟队列 H[t] + Lyapunov drift 进奖励的公式模板** |
| `2024_TSLR_RL_Routing_TAS_TSN.pdf` | RL 路由 + TAS 调度（C-DQN） | 有线 TSN；RL 联合路由/调度参考 |
| `2024_WISE_DRL_Adaptive_Scheduling_Wireless_TSN.pdf` | WISE：DRL 无线 TSN 自适应调度 | IEEE 802.11 无线 TSN；99.9% 可靠性基线 |
| `2024_Zhang_Lyapunov_Guided_MARL_Delay_Sensitive_Wireless.pdf` | Lyapunov 引导 MARL 的延迟敏感无线调度 | arXiv 2411.01766；GLOBECOM 2025 早期版，**VQ 引导 RL 方法先例** |
| `2025_Egger_FIPS_E2E_Reliability_Wireless_TSN.pdf` | FIPS 无线 TSN 端到端可靠性 | arXiv 2502.11595 |
| `2025_RL_UL_DL_Splitter_Wireless_TSN.pdf` | RL 分配 TDD 帧内 UL/DL 时间 | Zenodo 13917265；**上行调度动作空间设计参考** |
| `2025_Zanbouri_Wireless_TSN_Survey_Postprint.pdf` | 无线 TSN 综述 | postprint 2025 |
| `2026_Egger_DSN_FIPS_MKFirm_v1.0_source.zip` | FIPS/MKFirm 源码包 | 含 `simulation_5G.py`、`agv_network_builder.py`；未运行 |
| `2026_MultiAgent_Transformer_XR_TSN.pdf` | TSN 队列级 XR 流量的多智能体 Transformer 调度 | arXiv 2608.05340；非工业 |
| `2026_Zhou_RL_TSN_Convergence_Survey.pdf` | RL 与 TSN 融合综述（四维框架） | IEEE Comm Surveys & Tutorials；卷期/年份待核 |

## 2026-11-30 新增：novelty/prior-art 审计引用文献

本轮补充 **12 篇开放 PDF + 4 份付费墙题录**。新增第 5 类 `RL-Methods/`，专门放通用 RL 安全/字典序/信用分配文献，避免与 TSN 场景文献混放；该目录另有 `RL-Methods/_INDEX.md` 逐篇说明。

| 分类 | 文件 | 类型/状态 | 用途 |
|---|---|---|---|
| 5G-TSN | `2025_Zhang_HRL_RSHLC_Hard_Latency.pdf` | 开放 PDF（arXiv 2504.03721） | 硬时延约束 + 混合 RL/策略复用；上行 URLLC 调度对照 |
| 5G-TSN | `2023_QoS_Aware_Scheduling_5G_Wireless_Base_Stations.pdf` | 开放 PDF（arXiv 2310.11206） | 5G 基站 QoS 调度 + 虚拟队列；VQ 应用参考 |
| 5G-TSN | `2025_Tan_SHARP_Safe_Heterogeneous_RL_5G_TSN_METADATA.md` | 题录/摘要；PDF 需订阅 | 5G-TSN 安全异构多智能体，**safe RL 直接先例** |
| 5G-TSN | `2024_Liu_GF_CQF_FDRS_5G_TSN_GLOBECOM_METADATA.md` | 题录/摘要；PDF 需订阅 | 5G-TSN 端到端混合流 + MARL 时隙分配，**直接先例** |
| 5G-TSN | `2023_Wang_DQHPSO_TSN_5G_TNET_METADATA.md` | 题录/摘要；PDF 需订阅 | TSN-5G 端到端调度 + Double Q/PSO，**强 prior art** |
| 6G-TSN | `2024_Ademaj_Environmental_Aware_RL_6G_Factory.pdf` | 开放 PDF（MobiCom 2024 短文） | 6G 工厂环境感知 RL 调度；场景/可靠性对照 |
| General-TSN | `2025_Debnath_Learning_Traffic_Classification_Mixed_Critical_TSN.pdf` | 开放 PDF（ICC 2025） | 混合关键流分类 + DRL；critical/non-critical 对照 |
| General-TSN | `2023_Yu_DRL_Deterministic_Mixed_Criticality_TII_METADATA.md` | 题录/摘要；CC BY，但仓库 403 | TII 混合关键流确定性路由/调度，**强 prior art** |
| RL-Methods | `2018_Alshiekh_Safe_RL_via_Shielding.pdf` | 开放 PDF（AAAI 2018） | shield 安全机制；训练/执行期约束先例 |
| RL-Methods | `2025_Cai_Guardian_Decoupling_Exploration_Safety.pdf` | 开放 PDF（arXiv 2510.22859） | Guardian：探索与安全解耦；训练—部署解耦先例 |
| RL-Methods | `2026_Provably_Safe_Offline_to_Online_RL_Decoupling.pdf` | 开放 PDF（ACL 2026） | RLPD-GX：learner + projection guardian；与 Guardian 同源的不同版本 |
| RL-Methods | `2026_Yang_LexiSafe_Offline_Safe_RL.pdf` | 开放 PDF（arXiv 2602.17312） | LexiSafe：字典序安全—奖励层级；Lex-BBF 直接近邻 |
| RL-Methods | `2022_Skalse_Lexicographic_Multi_Objective_RL.pdf` | 开放 PDF（arXiv 2212.13769） | 字典序多目标 RL 形式化 |
| RL-Methods | `2020_Giuseppi_Chance_Constrained_Lexicographic_DRL.pdf` | 开放 PDF（arXiv 2010.09468） | 机会约束 + 字典序 DRL |
| RL-Methods | `2021_Model_Free_Learning_Safe_Yet_Effective_Controllers.pdf` | 开放 PDF（arXiv 2103.14600） | 无模型“安全且有效”控制器 |
| RL-Methods | `2026_Xie_ACPO_Asymmetric_Credit_Policy_Optimization.pdf` | 开放 PDF（arXiv 2607.03126） | ACPO：非对称信用分配；AsymCredit 通用先例 |

**完整性说明**

- 12 篇 PDF 均已检查文件头为 `%PDF`；4 份 `_METADATA.md` 只保存题录/摘要/DOI/URL，不冒充全文。
- `SHARP`、`GF-CQF/FDRS`、`DQHPSO` 目前只有 IEEE/ACM 摘要页；`Yu et al.` 虽为 CC BY，但 Oulu 仓库返回 403、IEEE 直链返回 HTML/502，本轮未取得 PDF。
- `Guardian`（arXiv 2510.22859）与 `Provably Safe Offline-to-Online RL`（ACL 2026）摘要几乎相同，是同一工作的不同版本；统计 prior art 时按 1 项计，不按 2 项计。

## 跨类与重复说明

- `2026_HoL_Hybrid_Lyapunov_5G_TSN_Indoor_Factory` 主放 `Factory-PLC/`（室内工厂 + AGV 业务），方法上同时属于 `5G-TSN/`。
- `2026_Scaling_5G_TSN_Bridges_Heterogeneous_Traffic`、`2026_nascTime_5G_TSN_Bridge_Simulation_Framework` 主放 `5G-TSN/`，场景均为工厂。
- `2025_Biosca_Caro_Industrial_5G_Manufacturing` 主放 `Factory-PLC/`，同时是工业 5G 网络研究。
- `2026_Chahed_Adaptive_DRL_Scalable_TSN` 主放 `5G-TSN/`，但内容是通用 TSN 调度方法。
- `2026_6GIA_Connected_Industry_Workshop_Report` 主放 `6G-TSN/`，内容是 6G 工业需求与用例，不绑定具体协议。
- `2026_Det5G_Closed_Loop_Determinism_5GAdvanced` 主放 `6G-TSN/`，但技术代际是 5G-Advanced，不是 6G；引用时须说明。
- `2026_IEEE60802_Industrial_Automation_Use_Cases_v0.5` 主放 `Factory-PLC/`，是有线 TSN 标准草案；无线（5G/6G）是第二版才考虑。
- Ahmed 的 6 页会议版与 9 页项目网站稿同题，两版都保留在 `6G-TSN/`；版本关系见 `../r22_version_comparison.md`。
- Joint Flow 目前只有 ICCC 2025 会议版（PPO，23.81%）；IEEE TCCN 2026 期刊版（CMA-PPO，24.02%，DOI 10.1109/TCCN.2025.3583193）尚未入集。

## 待核题录

以下 3 篇来自 `C:\Users\KPP\Downloads`，文件名只给出标题，作者/年份尚未逐页核对；正式引用前需核：

- `2026_Shared_Transmission_5G_TSN_Scheduling.pdf`（IEEE CISCE 2026）
- `2026_TSN_Over_5G_Industrial_Control.pdf`
- `2026_Wireless_Synchronous_Robotic_Control_5G.pdf`

另有 2 篇综述/期刊的卷期年份待核：

- `2026_Zhou_RL_TSN_Convergence_Survey.pdf`（IEEE Communications Surveys & Tutorials）
- `2026_Gidlund_Deadline_Driven_Industrial_CPS.pdf`（IEEE TICPS 2026，DOI 10.1109/TICPS.2026.3701698）

## 本轮新增但未入集（被拦/订阅）

- MDPI Electronics 2022《Prototype of 5G Integrated with TSN for Edge-Controlled Mobile Robotics》——MDPI 返回 Access Denied。
- TU Dresden《TSN for 5G/6G and Cloud-RAN: Architecture, Challenges, and Implementation Status in OAI》白皮书（2026-07）——站点返回 HTML 而非 PDF。
- IEEE 10254227《Toward Deterministic Communications in 6G Networks: State of the Art, Open Challenges and the Way Forward》——订阅。
- IEEE 11511761《ISAC-Assisted DRL for Dynamic MAC Scheduler Reconfiguration in O-RAN》——订阅，场景偏 O-RAN。
