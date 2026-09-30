# 新颖性外部文献 Delta 对照表（ABP / f-EDF / 混合流量 / 学习层）

> **用途**：回应评估中识别的 P1 缺口——"标题级机制 ABP/DBP 与第二机制 f-EDF 的
> 新颖性此前缺少仓库外文献论证（standard §14.1 P2 分支标注'需外部文献，仓库内无'）"。
> 本表用 2026-09-10 学术检索得到的**真实、可溯源**最近邻文献，逐条划定本工作的
> delta 边界、残余风险与引用/措辞动作。
> **纪律**：所有外部题录来自学术检索（标题/作者/来源/年份/链接可核），**卷/期/页/DOI
> 投稿前必须逐条到出版社页面复核**，未核到的不写卷页；不得为凑数虚构文献。
> **配套**：手稿现有 [RW1]–[RW38] 见 `paper_manuscript_draft.md` §References；
> 本表新增文献临时编号 [NX1]…，并入手稿时顺延为正式 [RW]。
>
> **消费状态（2026-09-11 P0，手稿 rev21 / 标准 v0.19）**：三条最危险最近邻已并入
> 手稿 §I-D 并转正式编号——去同步线 NX1 DESYNC → **[RW36]**（IPSN'07, pp.11-20,
> doi 10.1145/1236360.1236363，卷页 DOI 已多源终核）；硬截止线 NX8 Hajek-Seri →
> **[RW37]**（Math.OR 30(3):562-596, 2005, doi 10.1287/moor.1040.0144）；CQF 注入
> 规划线 NX10 方向 → **[RW38]**（改用联网终核到的 Wang & Wang, IEEE TNSE
> 12:2537-2548, 2025, doi 10.1109/TNSE.2025.3550174，比原记的 Yan/INFOCOM 题录更
> 确切）。TSCH 线已由 [RW35]（rev20）并入。**未并入、留作审稿追问备选**：perMAC、
> Towsley-Panwar、过载 EDF（Lam-To）、SMT 多色等（不主动堆叠，若审稿人点名再补）。
> P1 理论加固（Corollary 1 容量证书、单位作业假设进 §VII-C、不需 agreeable）见 roadmap rev21。

---

## 0. 结论先行

1. **ABP 不是"无中生有"，但也不是被现有工作覆盖的常识。** 最危险的两条最近邻是
   **去同步/周期错开**（DESYNC 2007、perMAC 2023）与**周期 CG 的无碰撞调度**
   （SMT/图多色 2023）。它们证明"把周期传输在时间上错开"这个**直觉是已知的**；
   本工作的 delta 不在"想到错开"，而在：(i) **gNB 侧用 device-index 一次成型的
   确定性构造**（零协商/零反馈/零 RNG），(ii) **DBP 双均衡（每类每槽 & 总每槽
   偏差 ≤1）的组合命题 P1–P6 与任意编号鲁棒**，(iii) 目标不是空口无碰撞，而是
   **同时平滑 5G 竞争池与 TSN 桥到达波形的端到端均衡**。这三点必须在 Related Work
   显式写出，否则会被审稿人用 DESYNC/perMAC 一句"已知"压掉。
2. **f-EDF 的经典性风险可控，但必须与四条线同时划界**：经典 EDF（RW33/34，抢占式
   单处理器、可行负载）、**过载 EDF**（Lam–To SODA）、**时隙硬截止单位作业最优**
   （Hajek–Seri、Towsley–Panwar、Bhattacharya–Ephremides）、**TSN/CQF 注入规划**
   （ITP INFOCOM 2020 等）。delta = 时隙**批**服务器（每槽 C 个、批内无序）+
   **双硬约束塌缩为有效到期** + 经典理论排除的**过载区**最优 + **Hall/min-cut
   策略无关容量证书** + 面向 5G 解码突发的**网关在线**排序。
3. **手稿当前 [RW1]–[RW34] 存在必须补的洞**：CQF **注入时刻规划**这条最直接的
   TSN 线（ITP/Fits/JRS-LB/LLF-TAS-CQF）目前一篇都没有；**去同步**经典 DESYNC、
   **时隙硬截止调度理论**（Hajek–Seri 等）也缺。补齐后 Related Work 才真正覆盖
   "审稿人会拿来比"的集合（standard §10.3 / G10 要求 ≥25 篇且 delta 明确）。
4. **学习层负结果的外部对照可顺势补强**：Robaglia 学位论文（FilteredPPO 治周期 /
   NOMA-PPO 治偶发）与 MAB-URLLC（周期+非周期）可作为"外部学习方法也依赖流量
   形态"的旁证，但**不能**据此把结论泛化到"所有学习方法"——措辞仍须限定在
   "本平台 CMA-PPO 实现"（见 §4 与一致性清单 P2 项）。

---

## 1. 总览矩阵

| 机制 | 最近邻类别 | 代表文献（临时号） | 已知的部分 | 本工作 delta（一句话） | 残余风险 |
| --- | --- | --- | --- | --- | --- |
| ABP/DBP | 周期传输去同步/交错 | NX1 DESYNC, NX2 perMAC | 周期节点应在时间上均匀错开以降碰撞 | 确定性 index-mod 一次成型 + 双均衡偏差界 + 服务 5G+TSN 两端 | 中：须证明"确定性构造+双均衡"非平凡 |
| ABP/DBP | 周期 CG 无碰撞调度 | NX3 CF-CG(SMT/图多色), NX4 调度随机化(安全) | 为周期 URLLC 分配 offset/资源使无碰撞 | 不追求 contention-free 正交，而在 GF 竞争池内做到达均衡且零信令、零求解 | 中：要讲清为何不走 SMT 无碰撞路线（TSN 桥会饱和，见 Q5/redteam） |
| ABP/DBP | 周期+非周期资源学习 | NX5 MAB-URLLC | 周期/非周期混合下用学习自选资源 | 证明该场景确定性规则即达随机扩散上界，学习仅消融项 | 低-中：反而是"学习有限"的旁证 |
| f-EDF | 过载/硬截止最优调度 | NX6 过载EDF, NX7 多server ED/ML, NX8 lex-optimal, NX9 interchange | EDF/ED 在特定模型下最大化按期数 | 时隙批服务+双约束塌缩+过载最优+容量证书 | 中：模型一般性需论证（单位作业/同步批） |
| f-EDF | TSN/CQF 注入与排序 | NX10 ITP, NX11 Fits, NX12 JRS-LB, NX13 LLF-TAS/CQF | 规划/调整 CQF 注入时刻或顺序提升可调度数 | 不改 talker 注入时刻，在 5G-TSN 网关对无线突发做在线批排序，可证明最优 | 中-高：**手稿当前完全没引这条线，必须补** |
| 学习层 | 混合/异构流量 GF、外部 DRL | NX14 AoI异构GF, NX15 mMTC/URLLC CRA, NX16 混合GB/GF, NX17 Robaglia thesis | 两类流量共存的接入/检测/学习 | 以守恒+相位对照界定"本平台学习增量≤4.3%"，不主张一般学习边界 | 高（措辞）：只能说本实现，不能说学习无用 |

---

## 2. ABP / DBP 线：逐篇 delta

### NX1 — DESYNC（去同步经典，最危险最近邻，必引）
- 题录：J. Degesys, I. Rose, A. Patel, R. Nagpal, "DESYNC: Self-Organizing
  Desynchronization and TDMA on Wireless Sensor Networks," ACM/IEEE IPSN 2007.
  链接：http://graphics.stanford.edu/courses/cs321-07-fall/Private/Readings/desync-ipsn07.pdf
- 它做了什么：分布式、生物启发地让节点**自组织地把周期事件 round-robin 均匀交错**，
  收敛到无碰撞 TDMA；高竞争下丢包 58%→<1%。
- 重叠点：核心直觉"周期发送应均匀错开"与 ABP 一致——**绝不能假装这个直觉是新的**。
- **Delta（必须写）**：
  1. 机制不同：DESYNC 是**分布式协商+反馈收敛**（节点需感知邻居、迭代收敛、依赖
     过程）；ABP 是 **gNB 侧 `slot=device_idx mod K` 的一次成型确定性映射**，零
     协商、零反馈、零 RNG，成员变更仅 O(P·K) census 重索引（命题 P5）。
  2. 目标不同：DESYNC 追求**空口无碰撞 TDMA**；ABP 不消除竞争，而是在 **GF-NOMA
     竞争池**内做子帧级到达均衡，并同时削平 **TSN 桥的 slot-0 到达突发**（专用
     无碰撞授权反而在桥上限 2700±0 饱和，R179）——这是 DESYNC 单层模型不存在的
     第二层瓶颈。
  3. 保证不同：DESYNC 给收敛性；DBP 给**有限结构网格上总量与每类每槽偏差恒 ≤1
     的组合构造命题 P1–P6**（R184，5120 格直接计数）与对抗编号鲁棒（R182e）。
- 引用位置：§I-D Related Work "CG/周期接入"段 + §IV-A 引出 ABP 时作为"去同步
  思想的确定性、可证明、跨 5G-TSN 两层实例"。

### NX2 — perMAC（周期传输扰动错开，次危险最近邻，必引）
- 题录：J. Deng, P.-N. Chen, Y. S. Han, "perMAC: Perturbation-based MAC for
  Dense Wireless Networks with Periodic Traffic," ICNC 2023.
  链接：http://uncg.edu/cmp/faculty/j_deng/papers/perMAC_icnc23.pdf
- 它做了什么：对周期发送时刻做**随机扰动（perturbation）**把周期传输 spread 开，
  突破 slotted-ALOHA 在周期相关到达下的重复碰撞，概率意义下稳定。
- **Delta**：perMAC 是**随机扰动**（有 RNG、统计稳定、无确定性偏差界、单层信道
  吞吐）；ABP/DBP 是**确定性代数构造**（零 RNG、给出每槽偏差 ≤1 的硬界、任意
  编号成立），且本工作用同种子配对实验证明"确定性 ABP 6/6 达到随机扩散上界
  （ABP−random CI 含 0）"——即**无需随机化即可获得随机 spreading 的全部收益**，
  这正好把 perMAC 的随机路线收敛为一个确定性特例并解释其收益来源（到达平衡，
  而非随机化本身）。
- 引用位置：§III-B（phase spreading 是对齐域外的免费修复）与 §IV-B（确定性规则
  达到随机上界）。

### NX3 — 周期 URLLC 的无碰撞 CG 调度（SMT/图多色，必引，回应"为何不用专用授权"）
- 题录：T. Zhang, X. S. Hu, S. Han, "Contention-Free Configured Grant Scheduling
  for 5G URLLC Traffic," IEEE（IEEE Xplore doc 10247842，引用 3）。
  链接：https://ieeexplore.ieee.org/document/10247842
- 它做了什么：对**周期 URLLC**用 SMT 精确解 + 图多色/offset 选择启发式，生成
  **无碰撞（contention-free）** CG 配置并保证可调度率。
- **Delta**：该路线把周期流移出竞争、追求空口正交；本工作 R179 证明在 5G-TSN
  端到端、TSN 端口每槽仅 C=3 的瓶颈下，**空口正交不等于端到端最优**——slot-0
  无碰撞送达仍在网关饱和于 2700±0，而 ABP 经到达波形整型端到端多 +1135±56/+1133±73
  （φ=1）。即本工作的问题域是"空口竞争 × TSN 桥容量"双瓶颈，单求空口无碰撞不够。
- 引用位置：§III-D（dedicated-grant ceiling）与 §VII"为何在 GF 框架下做均衡"。

### NX4 — 周期 URLLC 调度随机化（安全目的，建议引）
- 题录：A. Samaddar, A. Easwaran, "Online Schedule Randomization to Mitigate
  Timing Attacks in 5G Periodic URLLC Communications," ACM Trans. Sensor Networks,
  2023. 链接：https://dl.acm.org/doi/pdf/10.1145/3600093
- Delta：它在满足硬截止前提下**在线随机化**已预留时隙/频率以防时序攻击；与 ABP
  的负载均衡目标正交，可作为"周期 slot 分配是活跃议题、但既有动机为安全而非
  跨层到达均衡"的佐证。

### NX5 — 周期+非周期 URLLC 的多臂老虎机资源分配（建议引，学习层旁证）
- 题录：F. Pase, M. Giordani, G. Cuozzo, S. Cavallero, J. Eichinger, R. Verdone,
  M. Zorzi, "Distributed Resource Allocation for URLLC in IIoT Scenarios: A
  Multi-Armed Bandit Approach," IEEE（doc 10008671）。
  链接：https://ieeexplore.ieee.org/document/10008671
- Delta：它用 MAB 让 UE 在**周期与非周期**流量下分布式自选资源；本工作显示在
  周期表为 gNB 可知的配置事实时，**确定性均衡无需在线探索**即达上界，可作为
  "学习 vs 确定性"讨论的外部对照（支撑而非替代本工作的消融）。

---

## 3. f-EDF 线：逐篇 delta

### 经典基线（手稿已有，保留并强化区分）
- [RW33] Liu & Layland 1973、[RW34] Dertouzos 1974：**抢占式单处理器、可行
  （欠载）负载**下 EDF 最优。本工作明确：它们不覆盖**非抢占时隙批服务 + 过载**。

### NX6 — 过载下 EDF 的性能保证（必引，过载区分的关键对手）
- 题录：T.-W. Lam, K.-K. To, "Performance guarantee for online deadline scheduling
  in the presence of overload," ACM-SIAM SODA（另见 Lam/Ngan/To "Performance
  Guarantee for EDF under Overload"）。
  链接：https://hub.hku.hk/bitstream/10722/45631/1/57741.pdf
- 它做了什么：指出 EDF 最优性以往仅限欠载；在**适度加速处理器/准入控制**下给
  过载 EDF 竞争比保证。
- **Delta**：NX6 的过载最优**依赖加速比或准入控制、连续时间单/多处理器**；
  f-EDF 在**固定容量 C 的同步时隙批服务器、无加速比、不丢弃（纯排序，late=0/
  purge=0）**下，对单位作业用交换论证直接达到**离线最优**（非竞争比近似），并
  额外给**策略无关容量证书**。模型与结论形态都不同。

### NX7 — 多服务器最小松弛/最早截止最优（必引，批容量 C 的最近理论邻点）
- 题录：D. Towsley, S. S. Panwar, "On the Optimality of Minimum Laxity and
  Earliest Deadline Scheduling for Real-Time Multiprocessors."
  链接：http://catt.nyu.edu/wp-content/themes/catt/publications/On%20the%20Optimality%20of%20Minimum%20Laxity%20and%20Earliest%20Deadline%20Scheduling%20for%20Real-Time%20Multiprocessors.pdf
- 它做了什么：把多服务器队列建模，证明 ED/ML 在一类随机系统最大化按期完成比例。
- **Delta**：NX7 是**随机、连续时间、稳态比例最优**；f-EDF 是**确定性、同步
  时隙、每槽一批 C 个、批内无序**，且每个时隙面对的有效到期由"CQF 鲜度窗口 W=2
  与端到端 deadline 双硬约束塌缩"得到（min(r+2,l)），并与离线二部匹配**逐位相等
  （40/40）**。对照后凸显"批 + 双约束塌缩"是新模型。

### NX8 — 时隙硬截止单位作业的 lex-optimal（必引，模型最像，划界要最清）
- 题录：B. Hajek, P. Seri, "Lex-Optimal Online Multiclass Scheduling with Hard
  Deadlines," Mathematics of Operations Research（引用 11）。
  链接：https://www.semanticscholar.org/paper/316dd2ac773c73f64ad849354583d8c183d066b6
- 它做了什么：**时隙、单位长度、硬截止、单服务器**在线调度，刻画吞吐最优与
  多类 lex-optimal，给 "no-regret subset" 与 O(MB) 算法。
- **Delta（最需要讲清）**：NX8 是**每槽 1 个的单服务器、多类词法最优、在线竞争**；
  f-EDF 是**每槽 C 个的批服务器、单目标（有效到期）、双约束已塌缩为单一键**，
  因此结构更简单却能直接匹配离线最优，并输出 Hall/min-cut **容量不可恢复界**；
  NX8 没有 TSN/CQF 鲜度窗口、没有 5G 突发到达、没有容量证书。审稿人若问"时隙
  硬截止单位作业 EDF 不是早就最优了吗"，用这条精确回答差异。

### NX9 — 严格截止下交换论证最优（建议引，方法论同源）
- 题录：P. P. Bhattacharya, A. Ephremides, "Optimal scheduling with strict
  deadlines," IEEE Trans. Automatic Control, 1991（引用 72）。
  链接：https://ieeexplore.ieee.org/document/29398
- Delta：同样使用 **interchange/exchange argument** 证最优；引用它说明交换论证
  是成熟工具，而本工作的贡献是**把该工具用于时隙批服务 + 双约束塌缩的新模型**
  （方法经典 ≠ 结论已知），并以 40/40 匹配验证 + 容量证书闭环。

### NX10 — CQF 注入时刻规划 ITP（**手稿当前缺失，必须补**，TSN 侧头号最近邻）
- 题录：J. Yan, W. Quan, X. Jiang, Z. Sun, "Injection Time Planning: Making
  CQF Practical in Time-Sensitive Networking," IEEE INFOCOM 2020.
  链接（PDF）：见检索结果（INFOCOM 2020）。注：旧开题骨架参考文献 [11] 曾列此篇，
  但手稿 [RW1]–[RW34] 漏收，需补回。
- 它做了什么：观察 talker **注入网络的起始时刻**影响 CQF 队列资源利用，建全局
  时空抽象，用 Tabu-ITP 启发式最大化可映射周期流数。
- **Delta（关键）**：ITP 优化的是**源头 talker 的注入时刻**（离线/半静态全局
  时空规划、面向已知周期 TT 流、启发式无最优性证明）；f-EDF **不改变任何流的
  注入时刻**，而是在 **5G-TSN 转换网关**对**无线解码后的随机突发**，在 CQF
  双缓冲内决定**每槽批服务顺序**（在线 O(n log n)、交换论证最优、容量证书）。
  一个是"何时让流进网络"，一个是"流已到网关后先服务谁"，杠杆位置不同。

### NX11 — Fits 在线 CQF 注入调度（建议补）
- 题录：W. Quan, J. Yan, X. Jiang, Z. Sun, "On-line Traffic Scheduling
  Optimization in IEEE 802.1Qch based Time-Sensitive Networks (Fits),"
  IEEE HPCC/SmartCity/DSS 2020, doc 9407828.
- Delta：增量调整网卡**发送时刻**、不动已调度流；仍是 talker 侧注入时刻，非
  网关服务顺序，且无最优性证明/容量界。

### NX12 — CQF 联合路由与调度 JRS-LB（建议补）
- 题录：X. Wang, H. Yao, T. Mai, Z. Xiong, F. Wang, Y. Liu, "Joint Routing
  and Scheduling With Cyclic Queuing and Forwarding for Time-Sensitive Networks
  (JDPS/JRS-LB)," IEEE Trans. Vehicular Technology, 2025, doc 9928392.
- Delta：TT 流排序权重（deadline/period/size 归一化）+ 联合**路由**与注入
  offset 的启发式；f-EDF 不涉路由、作用于网关批服务且有可证明最优。

### NX13 — TAS+CQF 混合流量 LLF 注入排序（建议补）
- 题录：J. Pei, Y. Hu, L. Tian, M. Li, Z. Li, "A Hybrid Traffic Scheduling
  Strategy for TSN (LLF shaping)," Electronics (MDPI), 11(22):3762, 2022.
  链接：https://www.mdpi.com/2079-9292/11/22/3762
- Delta：用最小松弛 LLF 安排混合流量**时隙注入序列**；f-EDF 用有效到期
  min(r+2,l)、作用于网关批服务并给最优性与容量证书，而非启发式注入整形。

> 备选（了解即可，非必引）：Guidolin-Pina/Boyer/Le Boudec "Configuration of
> Guard Band and Offsets in CQF"（MILP 算 offset/保护带，时钟与传播）；Nasrallah
> 等 CQF/Paternoster 大规模仿真。

---

## 4. 混合流量与学习层线（用于收窄/旁证，不作为正贡献）

- **NX14** Z. Sun, W. Chen, Y. Sun, B. Ai, "Age of Information Aided Intelligent
  Grant-Free Massive Access for Heterogeneous mMTC Traffic," 2025
  （arXiv 2509.14503）：事件设备(AD)+状态更新设备(MD)两类异构流量 GF，AoI 辅助
  活动检测。Delta：其"异构"是事件 vs 周期状态更新的**检测/AoI**问题，未涉及
  **周期相位对齐坍缩**与 TSN 桥；可作为"混合流量 GF 受关注"的背景，并反衬本工作
  的缺口（相位结构）尚未被研究。
- **NX15** L. Valentini 等, "Contention-Based mMTC/URLLC Coexistence Through
  Coded Random Access and Massive MIMO," IEEE J. Sel. Topics Signal Process.：
  两类业务靠编码随机接入+功率/前导域共存；与本工作的时域相位均衡不同轴。
- **NX16** M. W. Nomeir, Y. Gadallah, K. G. Seddik, "Uplink Scheduling for Mixed
  Grant-Based eMBB and Grant-Free URLLC Traffic in 5G," WiMob 2021：GB/GF 混合
  的数值优化；流量类别轴不同（eMBB/URLLC，非周期/事件相位）。
- **NX17** B.-M. Robaglia, "Reinforcement Learning for Uncoordinated Multiple
  Access"（博士论文，IMT/Télécom）：**FilteredPPO 擅长周期、NOMA-PPO 擅长偶发**
  ——外部证据表明"单一学习策略对流量形态敏感、需按形态区分"，可作为本工作
  "学习层在可观测 regime 下增量有限/相位失配即转负"的**外部旁证**；但它同时
  说明学习在某些形态下确实有用，故**措辞必须收窄**，不得写"学习无用"。
- **NX18** J. Zhao, T. Wang, Z. Yang, N. Yang, H. Tong, C. Yin, "Deterministic
  Flow Scheduling in 5G-TSN for IIoT: A Learning-Based Adaptive MCG-GF-NOMA
  Approach," in *Proc. 2025 IEEE/CIC ICCC*, Aug. 2025, pp. 1–6.
  DOI: 10.1109/ICCC65529.2025.11148637（**全文已精读，题录已核**）
  ——**与所复现 TCCN 原论文共有 5 位作者重合，是原团队的连续后续工作**，
  是本工作在学习层线上**最直接的对手方**。三条已核实的关键事实：
  (a) **相位不在其设计空间内**——流量由 Beta(α=3,β=4) 随机到达过程生成，
      其等待量公式 `T_wait = 1`（当 `t_g mod T_frame < T_CTU`）否则
      `⌈t_g/T_frame⌉T_frame − t_g`，其中 `t_g` 为随机量；**全文未出现 phase
      一词**，无相位扫描、无相位对照；
  (b) **无定理、无闭式、无下界**——只有问题 (8) 建模 + Algorithm 1（CMA-PPO）
      + 仿真曲线，故其结论是"可达"而非"最优"，本工作给出的界仍是硬 delta；
  (c) **基线设置在文中前后矛盾，引用其 23.81% 时必须注明**：摘要与 Fig. 3/5 文字
      写作 "compared with the MCG and SCG structures"（读作**不含学习的固定结构**），
      而第 V 节正文把三种方法列为 adaptive MCG / MCG-GF-NOMA **assisted by CMA-DDQN**
      / SCG-GF-NOMA（读作**含 DDQN**）。前者是"学习 vs 固定"，后者是"PPO vs DDQN"，
      全文未消歧。可确定的只有：其增益机制是失败流在下一子帧预留 CTU 用 GB 重传，
      属**配置与重传**，非相位机制。
  **另有一处对我方极为有利的自述**：该文 §V 报告接入 TSN 桥后端到端成功流数
  **反而低于纯 5G**，自述原因为"流在 TSN 交换机处因最大转发容量 Q_size 被丢弃"，
  且**未建模、未给界、未优化**。这正是本工作"两级保证能否组合"的落点，
  且由对手自己指出。→ 定位措辞据此从"否定性主张"改为"补上对手指出的缺口"。

---

## 4b. 所复现方案的上游与同方向高水平文献（2026-09-15 补入，**题录已核**）

> 来源：NX18（原团队 ICCC 2025）的参考文献表 + 本次逐条核验。**不编 NX 号**，
> 仅作题录储备，避免打乱正文的 `依据：NX*` 引用序列。用途见括号。

- Y. Liu, Y. Deng, M. Elkashlan, A. Nallanathan, G. K. Karagiannidis,
  "Optimization of Grant-Free NOMA With Multiple Configured-Grants for mURLLC,"
  *IEEE JSAC*, vol. 40, no. 4, pp. 1222–1236, Apr. 2022.
  （**JSAC**；MCG-GF-NOMA 的原始出处，所复现方案的直接上游，**必引**）
- Y. Liu, Y. Deng, M. Elkashlan, A. Nallanathan, G. K. Karagiannidis,
  "Analyzing Grant-Free Access for URLLC Service," *IEEE JSAC*, vol. 39, no. 3,
  pp. 741–755, 2021.
  （免授权接入的分析基准；⚠️ NX18 参考文献 [2] 误标为 "Aug. 2020"，**按卷期纠正**）
- M. Li, S. Guo, C. Chen, C. Chen, X. Liao, X. Guan, "DecAge: Decentralized Flow
  Scheduling for Industrial 5G and TSN Integrated Networks," *IEEE TNSE*,
  vol. 11, no. 1, pp. 543–555, 2024.
  （**TNSE 2024**；与 NX10 ITP 同域的近期工作，Related Work 划界必需）
- Y. Huang, S. Wang, X. Zhang, T. Huang, Y. Liu, "Flexible Cyclic Queuing and
  Forwarding for Time-Sensitive Software-Defined Networks," *IEEE TNSM*,
  vol. 20, no. 1, pp. 533–546, 2023.（CQF 灵活性，f-EDF 线划界）
- A. Nasrallah et al., "Ultra-Low Latency (ULL) Networks: The IEEE TSN and IETF
  DetNet Standards and Related 5G ULL Research," *IEEE COMST*, vol. 21, no. 1,
  pp. 88–145, 2019.（**COMST**；TSN/DetNet 与 5G ULL 的标准级综述，§I 背景）
- M. B. Shahab, R. Abbas, M. Shirvanimoghaddam, S. J. Johnson, "Grant-Free
  Non-Orthogonal Multiple Access for IoT: A Survey," *IEEE COMST*, vol. 22, no. 3,
  pp. 1805–1838, 2020.（免授权 NOMA 综述）
- T.-K. Le, U. Salim, F. Kaltenberger, "An Overview of Physical Layer Design for
  URLLC in 3GPP Releases 15, 16, and 17," *IEEE Access*, vol. 9, pp. 433–444, 2020.
  （**替代此前收录的 EuCNC 2019 会议论文**：同一作者组、同一主题的**期刊版本**，
  此前"级别不高"的问题由此消除）
- J. Navarro-Ortiz et al., "A Survey on 5G Usage Scenarios and Traffic Models,"
  *IEEE COMST*, vol. 22, no. 2, pp. 905–929, 2020.（NX18 的 Beta 突发过程依据）

**文献结构判断**：全是当年新论文的参考文献表反而"像刚做了一次关键词检索"。
正确结构是**经典奠基 2–3 篇 + 近期顶刊 4–6 篇 + 最新会议 2–3 篇**。

---

## 5. 必须执行的动作清单

1. **手稿 Related Work 增补（G10）**：至少补入 NX1、NX2、NX3（ABP 侧）与
   NX6、NX8、NX10（f-EDF 侧）六篇为"必引"，NX4/5/7/9/11/12/13 为"建议引"，
   NX14–17 用于混合流量/学习层讨论；并入后顺延 [RW] 编号并在 §I-D 各段加
   **Increment 句**（"既有 X 做了…，本工作 delta 是…"）。
2. **补回 ITP（NX10）**：它是 CQF 注入规划的 INFOCOM 代表作、旧开题曾列而手稿
   漏收，属于审稿人极可能知道的文献，缺失会显得文献调研不全。
3. **§IV/§V 各加一段"与最相近工作的区别"**：ABP 对 DESYNC/perMAC/CF-CG 三点；
   f-EDF 对经典 EDF/过载 EDF/时隙硬截止/ITP 四点，直接复用本表格第 2、3 节措辞。
4. **学习层措辞收窄（与一致性清单 P2 联动）**：把 "learned scheduling adds
   little where the regime is observable" 改为 "in this platform and for the
   studied CMA-PPO family, …"，除非补做外部 DRL（NX17 类）多种子矩阵。
   **NX18 出现后这一条升级为硬性要求**：该结论现在是在**质疑原团队正在推进的
   方向**，措辞必须限定在"**在本平台、守恒负载与相位受控的设定下**"，不得写成
   "学习方法无效"——前者是可核验的范围限定，后者超出证据。
5. **（新增，NX18 引出）把"对手未控制的两个维度"写成本工作的对照设计**：
   NX18 的对照是 PPO vs DDQN（学习对学习），既未守恒逐子帧负载，也未隔离相位。
   本工作的增量即在此：**负载守恒 + 相位受控**这一组对照，是它没有做的，
   也正是暴露"上一段输出不匹配下一段假设"的必要条件。
6. **（新增，NX18 引出）接手它自述而放弃的缺口**：NX18 自述端到端劣于纯 5G、
   归因于 TSN 交换机 `Q_size`，但未建模/未给界/未优化。本工作应把该接口写成
   **可解析的到达剖面失配条件**，给出"何时耦合良性、何时破坏性"的判据。
   **【2026-09-15 已核，该条已具备实证与闭式基础，不再是待办】**
   - Q_size 生产取值 **3**（`reproduction/core/system_model_v3.py:99`；论文 L1959–1961；gateway
     multiplier=1，R67 裁定，见 `docs/design/legacy_5g/dual_track_statement.md` §3.5）
   - **现象已复现**（`artifacts/legacy_5g/logs/r142_fig8_e2e_decomposition.json`，只读诊断）：四场景
     × 三臂的 E2E 成功流数**全部低于**纯 5G 侧，传递比 `t_scg` 0.697–0.727、
     `t_mcg` 0.913–0.998、`t_gb` **0.629–0.992**；重载下 GB 增量保留率仅
     **15.5%（Poisson）/ 17.6%（Beta）**，即 5G 侧 +58.2% 到 E2E 只剩 +9.0%
   - **机理与 NX18 自述不同**（这是一条独立的 delta）：丢弃分解中 `cap`（容量
     截断）仅 **0%–0.97%**，`stale`（CQF 鲜度窗口）占 **98.0%–99.5%**。
     → NX18 归因于"最大转发容量"，本平台实测容量桶近乎为空、鲜度规则主导
   - **该现象在论文自身数字里也存在**：隐含保留率 = Fig.4 增益 ÷ Fig.5 增益
     = 59.8% / **19.6%** / 73.1% / 75.3%（PoH / BeH / PoL / BeL）
   - **闭式判据已存在**（`artifacts/legacy_5g/logs/q1_e2e_snc_joint_characterization.json`）：
     `phi_adm = (Q_pending/Λ − 1/K)/(1 − 1/K) ≈ 0.31`（Q_pending = Q_size×T_frame
     = 24、K = 4、N_CTU = 16）与 5G 解码门 `phi_dec` 在 **thr\* ≈ 0.10** 交叉：
     低于 thr\* 由 5G 解码主导，高于 thr\* 转为 TSN 溢出主导；中间段传递比
     即 TSN 修复因子 `ρ(φ) = e2e_gap/gb_gap`（0.30–0.92，有闭式拟合）
   - ⚠️ **不可混引**：`docs/history/README_legacy_*.md` 里 Q_size=3 → E2E 改善
     0.00% 属**旧实验台**（V5.x `reproduction/core/simulation_v4.py`）口径，与 R142 的 15.5% 不同
     harness；本节数字一律以 `artifacts/legacy_5g/logs/r142_fig8_e2e_decomposition.json` 为唯一来源
7. **投稿前题录核验**：用出版社/IEEE Xplore/ACM DL/arXiv 逐条核对作者全名、
   卷期页、年份、DOI；本表只锁定到"标题+作者+来源+年+链接"层级，未核卷页。
   （NX18 已核至 DOI + 页码层级；NX1–NX17 仍待核。）
8. **检索可复现**：检索日期 2026-09-10（NX18 为 2026-09-15 补入）；检索式见 §6；
   若投稿周期长，复跑一次以纳入最新文献。

## 6. 检索式（可复现）

- ABP：`grant-free URLLC periodic deterministic traffic phase offset
  desynchronization configured grant`；`periodic traffic random access
  desynchronization spreading interleaving load balancing`
- f-EDF：`slotted batch server scheduling firm deadlines overload maximize
  on-time jobs EDF optimality`；`cyclic queuing forwarding CQF injection time
  scheduling overload gate control`
- 混合/学习：`mixed periodic and event-driven traffic grant-free NOMA URLLC`

---

*本表为评估优化产物（2026-09-10）。所有"本工作数据"均可回溯至 artifacts/legacy_5g/logs/ 与 R 登记；
所有外部文献均来自当次学术检索，未核卷页前不得在终稿写死卷期页码。*
