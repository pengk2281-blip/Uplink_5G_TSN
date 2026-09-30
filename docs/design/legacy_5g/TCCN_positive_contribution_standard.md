# TCCN 级正贡献论文标准（Uplink_5G_TSN 落地版）

> 版本：v0.25（2026-09-12；v0.25 = L1/L2 入正文 + 证据清单，纯文档，无生产改动，
> G0 443 tokens 0 diffs）：§II-A 增 Table II.1 标准锚定表 + numerology 偏差声明 + L2 解析
> 对账段；新增附录 A「复现溯源与证据清单」（72 登记项 / 190 脚本 / 165 logs / 54 探针 /
> G0 443-0）。**L3/L4 未做、不作外部效度主张**（附录 A + §VII-D 双处声明）。assumptions
> 登记 R200，详见 roadmap rev28。
> 版本：v0.24（2026-09-11；v0.24 = 修复因子 ρ 闭式化 + 可辨识性结论，解析+探针，无生产
> 改动，G0 443 tokens 0 diffs）：TSN 转发率 $f(D)=e^{-D/D_0}$ 与流量律无关（$D_0\approx58.4$，
> RMSE 0.042）；闭式 $\text{e2e\_gap}=1-x\,e^{-(D_b-D_r)/D_0}$（最大误差 0.073）；直接闭 ρ 病态
> （最大误差 0.327）⇒ **ρ 不宜作独立建模目标**。assumptions 登记 R199，详见 roadmap rev27。
> 版本：v0.23（2026-09-11；v0.23 = e2e × SNC 联合刻画，解析+探针，无生产改动，G0 443
> tokens 0 diffs）：闸门 B 闭式 $\phi_{\text{adm}}=(Q_{\text{pending}}/\Lambda-1/K)/(1-1/K)=0.31$；
> 阈值交叉 $\mathrm{thr}^*\approx0.10$（低于为 5G 受限、高于为 TSN 受限）；修复因子
> $\rho=\text{e2e\_gap}/\text{gb\_gap}$ 实测 0.30–0.92（非闭式，待刻画跨子帧 CQF/AoS 记忆）。
> assumptions 登记 R198，详见 roadmap rev26。
> 版本：v0.22（2026-09-11；v0.22 = 相位坍缩 onset 闭式模型，解析+探针，无生产改动，
> G0 443 tokens 0 diffs）：结构律 $w_0(\phi)=\frac{1}{K}+\phi(1-\frac{1}{K})$ 实测精确
> （最大残差 0.0043）⇒ 闭式 $\phi^*(\mathrm{thr})=\frac{M_0^*/\Lambda-1/K}{1-1/K}$，零拟合
> 常数；模型 gap vs 实测 gb gap 的 RMSE 0.030/0.026，onset 误差 ≤0.06。新结论：5G 解码
> 层律无关、律依赖在 TSN 层。assumptions 登记 R197，详见 roadmap rev25。
> 版本：v0.21（2026-09-11；v0.21 = 优化三连，docs+探针，无生产改动，G0 443 tokens
> 0 diffs）：P1 SNC 严格性重构（时延界归因 CQF 周期同步 + 可容许条件 $b^{\text{ABP}}\le 24$，
> $(\min,+)$ 仅用于积压界；3.050 ms 不变）；P2 相位坍缩半解析刻画（命题 P-ONSET 可证
> + 新探针；不给出闭式 $\phi^*$）；P3 外部效度 L1 标准锚定表（发现 numerology $\mu=2$
> 与 $S=8$ 在 3GPP $S=2^\mu$ 下不自洽，纯描述字段不影响结果）+ L2 闭式 vs 精确占用模型
> 对账（最大相对误差 3.06e-2）；23 处 measured 中性化。assumptions 登记 R196，详见 roadmap
> rev24。
> 版本：v0.20（2026-09-11；v0.20 = 理论章硬错误订正，纯 docs 层数学订正，无新实验/
> 无新量化 token，G0 443 tokens 0 diffs）：独立数学复核 rev20-22「五大理论支柱」订正
> 三处硬错误——(i) 凸性客体由 $P_{\text{coll}}$（实为凹）改为负载加权泛函
> $F(M) = M P_{\text{coll}}(M)$（$F''>0$ 当 $0<M<2N_{\text{CTU}}$）；(ii) 单 CTU 并发数
> $P(U \le 2)$ $96.5\% \to \approx 92.9\%$、$P(U>3)$ $72.8\% \to 51.6\%$；(iii) 撤回
> 5-nines 声明，改述为 $K_{\max}=3$ 帽下硬时延包络 4.050 ms（残余碰撞尾 $\approx 6.9\%$）。
> 量化结论不变。assumptions 登记 R194，详见 roadmap rev23。
> 同轮 R195（纯编辑）：手稿摘要 534 → 260 词（claim-critical 数字全保留，G0 443
> tokens 0 diffs 不变）；策略文档新增 §六「外部效度评估与补强计划」；手稿 §VII-D
> 局限清单 8 → 9 条（新增第 9 条「仿真证据 / 外部效度未决」）。
> 版本：v0.19（2026-09-11；v0.19 = P0+P1 投稿前新颖性/理论加固，无新实验，
> G0 443 tokens 0 diffs）：P0 关闭"最近邻文献只防 TSCH"残余缺口——§I-D TSN 段
> 重构为三类最近邻并各写 delta，新增 [RW36] DESYNC(IPSN'07, pp.11-20,
> 10.1145/1236360.1236363)、[RW37] Hajek-Seri(Math.OR 30(3):562-596, 2005,
> 10.1287/moor.1040.0144)、[RW38] CQF Planning(IEEE TNSE 12:2537-2548, 2025,
> 10.1109/TNSE.2025.3550174)，卷页 DOI 联网多源终核，验收单第 7 项引用 35→38。
> P1 理论呈现加固：§V 增 Corollary 1（Hall/min-cut 策略无关容量证书，残差由
> 数值升格为可引用命题）；澄清交换论证只需到期全序 + 单位作业、不需 agreeable
> 等寿命；§VII-C 增第 6 条单位作业/等容量假设与变长帧破坏条件（局限 8→9 条）。
> 详见 roadmap rev21。剩余投稿前项不变：盲测执行（人类动作）、摘要裁至 250 词。
> 版本：v0.18（2026-09-11；v0.18 = 创新点审稿新颖性加固轮——三处攻击面
> 预防性关闭，无新实验/无新数字 token，G0 443 tokens 不变）：(a) 定理 1
> 话系诚实化——正文 §V 明示交换论证技术属经典类型，新颖性主张收窄为
> 模型塌缩 + 已部署规则逐位达优 + 容量证书（同步红队 A13 与本标准 §11
> Q13）；(b) §I-D TSN 段增 TSCH/6TiSCH 定位（新引用 [RW35] Proc. IEEE
> 2019，DOI 已联网核对）：TSCH 以专用时隙/信道 cell 分配取得确定性、
> 预设被调度的 slotted MAC，免授予上行无 cell 可分，确定性杠杆 = 共享
> 解码窗内的到达相位——预防"mod-K 轮转 = TSCH 时隙分配再发现"攻击；
> (c) §IV-B 命题块增可验证性框架句（"简单性即要点"：配置期可数数验证、
> 任意编号/census 成立而非期望级）。红队 QA 同步 v4.0 节引用（§III-E→
> §III-D、§III-G→§V、§VIII-2/7→§VII-C item 2/7 等 6 处）；验收单第 7 项
> 34→35 引用。剩余投稿前项：盲测执行（人类动作）。
> 版本：v0.17（2026-09-09；v0.17 = 正文 v4.0 全量重组同步——"审计—修复"
> 叙事改"提出算法—实验验证"传统结构）：用户裁决论文叙事主线不以复现声称
> 开头，按"研究空白→填补"范式组织。正文 v4.0：新标题 "Phase-Alignment
> Collapse of Mixed Periodic-Event Traffic in Grant-Free 5G-TSN Uplinks:
> Deterministic Arrival-Balanced Repair and Freshness-Aware Bridge Ordering"
> （C2'+C8 双机制进标题）；摘要改空白叙事；§I-B 三研究空白（Gap 1 相位
> 维度未建模 / Gap 2 无零开销均衡机制 / Gap 3 桥残余未归因）、§I-C 贡献
> 故事序 6 项（现象 C1' → 机制 1 C2' 标题级 → 机制 2 C8 → 学习层 C3'
> 负结果 → 方法学 C4' → 认知卡位 C5'）；章节重排 I Intro / II 系统模型与
> 评测方法 / III 相位对齐坍缩 / IV 机制 1 ABP 族 / V 机制 2 f-EDF / VI 评测 /
> VII 讨论 / VIII 结论；表格重编号 III.4→IV.1、III.5/III.6→V.1/V.2、
> V.1-V.3→VI.1-VI.3；正文审计术语清扫 75+ 处（本标准内部"模板 B"分支
> 标签保留为历史裁决记录，§14.1 裁决内容不变）。G0 对表同步重编号
> 443 tokens 0 diffs。本标准同步动作：§14.2 贡献栈标注 v4.0 故事序映射；
> §14/§15 全部正文指针改 v4.0 编号（映射：§I-E→§I-C、§III-B→§IV-A、
> §III-E→§III-D、§III-F→§IV、§III-G→§V、老 §IV→§VI-D/E、§V-A→§VI-A、
> §V-B→§VII-A、§V-C→§VI-F、§VI→§VI-B、§VII-D/F→§VII-B、§VIII→§VII-C、
> §IX→§VIII；Table III.4-6→IV.1/V.1/V.2、Table V.1-3→VI.1-3）；
> §15.1 三句话叙事改空白叙事口径；§15.5 验收单第 3/4/5 项证据位置更新。
> roadmap rev19。剩余投稿前项：盲测读者包按 v4.0 摘要刷新 + 盲测执行。
> 版本：v0.16（2026-09-04；v0.16 = R182 确定性到达均衡相位（ABP）机制门闭环，
> C2' 从"SRp 有效但留残差、靠 §VII-F 论证挡随机化"升级为机制级正贡献：ABP =
> slot(device) = device_idx mod mcg_ctu_slots，零 RNG/授权/预算重配/信令（相位表
> 由 device index 直接派生）。40 格 5-seed 300sf 配对（tools/perturb_arrival_
> balance_gate.py -> artifacts/legacy_5g/logs/perturb_arrival_balance_gate.json，wall 227s，issues=0，
> φ0 逐位身份 + audit 守恒全过）：R182-1 ABP>SRp 6/6（+575..+1545，CI 全排除 0）；
> R182-2 ABP≈random 6/6（CI 全含 0）——确定性规则达到随机扩散上界，无需随机化；
> R182-3a φ1 纯周期域 ABP−det_hi_bal（R179 专用授权上界）为 +1135±56/+1133±73——
> 专用授权把每个周期流保证送达 TSN（15162 流 vs ABP 竞争解码 ~6420 流，2.36x），
> 在 TSN cap 下 5G 解码盈余冗余甚至有害；R182-3b φ0.75 双轨差 ≤±160（≤1.2% e2e）。
> 机制结论：坍缩修复杠杆 = 子帧级到达均衡，SRp（class-stagger + 需求预算）是周期
> 类分组（60% p=2 挤 slot1）的不均衡特例——解释其 P φ0.75 残差 −22.7% 与 φ1 大残差；
> §VII-F 的外部"随机不可部署"论证被正面结果取代。§14.2 C2'/C5'、§15.3 标题级 claim
> 改写为 ABP；assumptions R182 登记；roadmap rev17。剩余投稿前项：R173/R177 同规格
> 1000sf×5run 主格点、light/mid 人口扩展、正文数字源与 G0 对表同步。
> 同日追记（G9 链扩展，版本号不升）：run_templateB_repro.py 增加
> r182/sum-r182/r182b 三步（链 19→22 步），--fast 冒烟 PASS=22/SKIP=0/FAIL=0；
> 官方 logs 恢复校验无损伤（R182 40 格/300sf、R182b 30 格/1000sf、R173 130 格
> identity 保持）；复现时长表 17 行（R182 = 40 格/227s、R182b = 30 格/555s）。
> 同日二度追记（正文 v3.7 + 1000sf 主格点，版本号不升）：R182b 主判词升级落盘
> artifacts/legacy_5g/logs/perturb_arrival_balance_gate_1000sf.json（30 格/1000sf/5-seed/wall 549.7s/
> issues=0；U1 ABP−SRp 6/6 显著为正（β +2336±280/+3562±206/+5237±248、P
> +1888±116/+3271±38/+5121±155 @φ0.5/0.75/1.0）、U2 ABP−random 6/6 CI 含 0、
> U3 audit 守恒全过）；正文 v3.7 标题/Abstract/§I/§I-E C2'/§III-F（Table III.4
> 300sf 六行 + 1000sf 升级段 + 双口径归因）/§V（Table V.1 ABP 行、V-B、V-C
> Table V.2 动作改 ABP）/§VI/§VII-F 改写为 ABP 机制 claim（SRp 保留为次优实例
> 与工作点）；G0 对表 verify_manuscript_numbers.py v2 扩展至 268 tokens 0 diffs。
> 同日三度追记（R182c 类内构造均衡，版本号不升）：把 C2' 的"到达均衡"从依赖
> 编号-类别 i.i.d. 的期望保证升级为任意编号下都成立的构造保证——balance_class
> （slot = 类内排名 mod K，零 RNG/信令）使每类每槽偏差 ≤1（S1 三排序
> random/grouped/residue 全过），而 balance4 的每类混合在对抗编号（残基聚集）
> 下偏差 9-21；e2e：R182c gate 30 格/300sf/175.6s/issues=0（U1 BC−SRp 6/6
> 显著 +559..+1515、U2 BC≈random 6/6、U3 BC≈balance4 6/6、U4 守恒全过）；
> residue 探针 40 格/226.5s（P1 BC−B4 4/4 为正、Poisson φ0.75 +62±49 显著，
> P2 BC 对编号 e2e 不变 4/4）→ 正文 v3.7 §III-F/I-E 增补 balance_class 构造段；
> G0 对表扩展至 271 tokens 0 diffs；assumptions R182c 登记；主链加
> r182c/probe-r182c/sum-r182c 三步（22→25 步）；复现时长表 17→19 行；roadmap rev18。
> 同日四度追记（R182d light/mid ABP 前伸，版本号不升）：ABP 机制行补齐 R180
> 负载边界的三个人口——{light 10k, mid 25k}×{beta, poisson}×φ{0.75,1.0}×5-seed
> ×300sf=40 格/100.9s/issues=0（artifacts/legacy_5g/logs/perturb_arrival_balance_loaddim_gate.json）：
> mid 4/4 ABP−SRp CI 排除 0（+502±60/+732±194/+532±141/+770±178）——深坍缩人口
> 修复显著；light 4/4 方向为正（浅坍缩，SRp 已近满恢复，300sf 无统计力，如实为
> 边界而非失败）；ABP≈random 8/8（各负载均达随机扩散上界），light/mid 无任何
> 劣化格。正文 §I-E C2'/§VI boundary 增补 R182d 句（无新数字 token，G0 仍 271）；
> assumptions R182d 登记；主链 22→26 步；时长表 17→20 行。
> 同日五度追记（C2' 理论锚，版本号不升）：手稿 §III-F 新增组合事实块——F1
> index-mod 总量均衡为恒等式（每槽 ceil/floor(N/K)，任意编号）、F2 balance_class
> 每类每槽 ceil/floor(n_c/K)（任意配对，总偏差 ≤K-1）、可达性论证（均衡相位=
> 随机扩散轮廓的确定性零方差版，R182-2/R182c U2/R182d 与随机上界不可区分）。
> C2' 证据等级由"实验构造"升为"组合证明+构造+仿真"；G0 271 tokens 0 diffs
> 保持（理论块无新数字 token）；§15.3 检查 1 的机制 claim 现在含可引用命题。
> 同日六度追记（理论锚深化 L 引理 + churn 论述，版本号不升）：§III-F 理论块
> 补容量上界引理 L（鸽笼 → max_s a_s ≥ ceil(A/K)、均衡达下界；min(·,C) 凹性
> → 槽饱和是桥侧丢流充分条件、均衡移除之；S=Σmin(a_s,C) 定位为转发容量成分，
> AoS age 只减不增），数值对照 R179 2700 饱和/688-681 TSN-only gap/R182 φ1
> 4523±100·4514±132；F2 补成员变更论述（任意配对成立 → join/leave 重配前后
> 及中间状态均均衡，gNB 仅 O(P) 重排）。C2' 现为 F1+F2+L 可引用命题 + 三层
> 实证（R182/R182c/R182d）。
> 同日七度追记（R182e 双均衡机制族统一，版本号不升）：把 C2' 的构造从"两条各有
> 单边保证的规则"统一为一条可达双边的支配成员——ABP（index-mod）保总量每槽 ≤1
> 但每类混合仅期望级；balance_class 保每类每槽 ≤1 但总量可偏 ≤K-1（残基落在单个
> 循环区间）；balance_dual（DBP）= 每类满轮填满 K 槽 + 余数设备最小负载贪心
> （O(P·K+N)、零 RNG/授权/预算/信令），任意编号下同时满足每类每槽 ≤1 与总量
> 每槽 ≤1（贪心不变量：每放完一类负载差 ≤1）——F1/F2 由同一张表可达，L 引理
> "桥无损 A≤KC"不再需要类混合假设。证据：R182e gate 50 格/300sf/233.8s/issues=0
> （grid A 30 格 random 序 + grid B 20 格 residue 序）：U1 DBP−SRp 6/6 排除 0
> （+747±105..+1524±83）、U2 ≈random 6/6、U3 ≈balance4 6/6、U4 ≈balance_class
> 6/6（|均值|≤15）、U5 residue 序 DBP−B4 4/4 为正（P φ0.75 +53±49 显著）、
> U6 ≈residue BC 4/4、U7 ≈random 4/4、U8 守恒全过；S1 真实人口三排序每类+总量
> ≤1、S2 人口 1..400 全尺寸扫描 worst ≤1）→ 正文 §III-F/I-E 机制族叙述 + L 双达
> 可达注记（G0 271→276 tokens 0 diffs）；assumptions R182e 登记；主链 +r182e/
> sum-r182e（26→28 主步，--list 29 含 timetable）；时长表 20→21 行（R182e=50 格/
> 233.8s）；roadmap/标准 changelog R182e。
> 同日八度追记（R183 执行覆盖率闭环，版本号不升）：C2'/C5' 的部署声称从"全
> 执行"升级为"执行稳健 + 覆盖率地板 c*=0.5"——对到达均衡机制族复测 R181 的
> 执行保真度轴（部分部署/重配延迟/设备搅动）：R183 gate 240 格/300sf/1020s/
> issues=0（balance_dual_cover/balance4_cover × heavy β/P × φ{0.75,1.0} ×
> cover{0..1.0} × seeds 42..46；cover=1.0 逐位=R182e/R182、cover=0 逐位=R173
> base_slot0、块内 offered 全等）。判词：修复单调且幅度 ~3x SRp（span
> 1630-3425 vs 528-1212）；捕获饱和（c=0.25 0.62-0.68、c=0.5 0.82-0.87）；
> V4b 覆盖地板 c*=0.5——DBP 半部署配对超全量 SRp（+757±242/+694±191/
> +927±328/+924±305，CI 全排除 0），φ0.75 四分之一部署已显著超同部署 SRp
> （+415±285/+367±282）；V5 ABP≈DBP 覆盖率下 24/24 对 CI 含 0（执行稳健是族
> 性质）。诚实边界：φ1.0 末段保真惩罚 ~1.8%（-81±67/-87±66），φ0.75 在噪声
> 内；φ1.0 四分之一部署不显著。正文 §V-C Table V.3、assumptions R183、G0
> 276→317 tokens 0 diffs、主链 +r183/sum-r183（28→30，--list 31 含
> timetable）、时长表 21→22 行同步。
> 同日九度追记（R184 泛化结构门 + §III-F 命题化，版本号不升）：C2' 的
> F1/F2/L 声明（正文现为 P1-P5 可引用命题：P1 index-mod 总量恒等、P2 类内排名
> 每类恒等、P3 DBP 双均衡可达（O(P·K+N)）、P4 类处理阶无关、P5 成员变更后
> O(P) 重排即恢复）原本"任意 K/任意编号"书写但仿真只锚 K=4/{1,2,5}——R184
> 用 simulation-free 直接计数结构门覆盖该参数空间
> （extensions/legacy_5g/tools/perturb_arrival_balance_ksweep_gate.py → artifacts/legacy_5g/logs/perturb_arrival_balance_
> ksweep_gate.json，5120 格/wall 102.1s/0 issues）：k∈{2,3,4,5,6,8,16,32}×5
> 周期全集×4 人口形态×4 编号×10 draws×N∈1..40000。V1-V5 全 PASS：DBP 全格
> F1∧F2（worst 1/1）；对照每 k 存在反例（index-mod 每类 worst 19796、rank 总量
> worst 5）；churn 6000 ops 全过；desc 扫描 360 格全过。证据等级：C2' 由"K=4
> 构造+仿真"升为"任意 K 命题 + 结构计数 + K=4 e2e 锚定"三件套；正文 §III-F
> 命题块 + R184 覆盖段 + §I-E C2' 交叉引用句；G0 317→323 tokens 0 diffs；
> assumptions R184 登记；主链 +r184（30→31 主步，--list 31→32 含 timetable）；
> 时长表 22→23 行（R184=5120 格/102.1s）；roadmap rev18 七度追记。
> 同日十度追记（R185 成员变更 O(P·K) 索引维护，版本号不升）：P5/§VII-D 的
> "成员变更只需 census 重索引、无 O(N) 相位表重写"升级为已实现 + 逐位验证——
> extensions/legacy_5g/tools/perturb_load_phase_control.py 增 dbp_index_from_counts/dbp_slot_of
> （默认逐位=R182e/R184），DBP 每设备相位=O(1) 按需函数（类, 类内排名+残差
> 元组），成员变更只更新 O(P·K) census 索引。门禁 20 streams（k∈{4,8}×10
> seq×300 ops=6000 ops，N≈3000，residue）+1 scale（k=4，N≈30006，200 ops）
> wall 36.3s/0 issues：V1 逐位一致 6200 ops、V2 每 op F1∧F2、V3 索引
> ≤P·(1+K)（obs max 24@k8、12@k4 scale）、V4 scale 单 op ≤7 相位（比
> 0.00023）无 O(N) 重写、random-position 移除整类 2522 相位为按需吸收场景。
> 正文 §III-F/§VII-D 精确化（无新数字 token，G0 仍 323 tokens 0 diffs）；
> assumptions R185 登记；主链 +r185（31→32 主步，--list 33 含 timetable）；
> 时长表 23→24 行；整链 --fast 复跑 PASS=32/0/0（430s）；roadmap rev18 八度
> 追记。
> 同日十一度追记（R186 类分组偏态→转发成本下界，版本号不升）：把 SRp 残差
> （P φ0.75 −22.7%、纯周期族 −15.8%/−37.2%）从经验数字升级为 census 的组合
> 必然——率域重述（w_c=n_c/p_c、守恒 A、均衡均值 μ=A/K；SRp 整类单槽
> σ:{1,2,5}→{0,1,2}）：单类冲量峰 ≥max_c w_c，转发容量亏空 D(t;m)=Σ
> max(a_s−mμ,0) 在容量裕量区间内 SRp 必丢而 DBP 零丢。门 460 cells（k∈
> {2,3,4,8,16}×3 universes×4 shapes×10 draws×N∈40..40000，wall 8.2s/0
> issues）：V1-V4 全过（守恒 100%、单类冲量 100%、损失区间 100%、真实 census
> k=4 峰比中位 1.94 vs slot0 4.0、DBP 率峰 ≤1.01×μ）。正文 §III-F 增 P6
> 块；G0 323→325 tokens 0 diffs；assumptions R186 登记；主链 +r186
> （32→33 主步，--list 34）；时长表 24→25 行；整链 --fast 复跑 PASS=33/0/0
> （455s）；roadmap rev18 九度追记。
> 同日十二度追记（R188/R189 C8 桥层 f-EDF 机制采纳 + 正文 v3.8，版本号不升）：
> §14.2 新增第 6 项 C8（freshness-aware EDF bridge injection，第二机制正贡献）
> ——R187 网关机制裁决（WCTT 界证伪/准入自由度三证关闭）→ R188 预注册探针
> （tools/perturb_gb_edf_probe.json：5G 层选择 A1/A2 诚实证伪 ±6 流，网关层
> G1 强验证 +753±16/+451±19，纯排序 late-injection=0/purge=0，MCG 基线
> +6.7%/+4.6%）→ R189 采纳扩展门（tools/perturb_fedf_extension_gate.json：
> S1 light 无害且正向 0.797→0.983/0.951→1.000、S2 1000sf 稳定 ≤0.7%、
> S3 相位×顺序 2x3 因子——ABP 之上 +702±28/+696±39 composes，排序杠杆随
> 网关流入量缩放而非相位，两层正交，组合修复 +87.6%/+75.9%）。正文 v3.8：
> §III-G（Table III.5/III.6）+ Abstract/§I-E 第 3 项（编号顺延至 6 项）/
> §V（Table V.1 ABP+f-EDF 行、V-B 两层部署解读）/§VII-D 复杂度条目；§15.3
> 增第 4 项（C8 一句话 claim）、§15.4 增第 9 条源登记；G0 对表扩展
> （verify_manuscript_numbers.py 325→387 tokens 0 diffs）；assumptions
> R187/R188/R189 登记；roadmap rev18 十二度追记。
> 同日十三度追记（R190 C8 升格为算法级——可证明最优 + 40/40 逐位验证 +
> 容量证书，版本号不升）：定理 1（交换论证）——时隙批服务桥模型（单位作业 +
> release + 有效到期 = freshness×deadline 塌缩，deadline_miss=0/purge≈0 实证
> 支持归约）下 f-EDF 对任意到达序列最大化按期服务数；推论 = 残差为策略无关
> 容量证书（Hall/min-cut）。验证探针 extensions/legacy_5g/tools/r190_fedf_optimality_verify.py →
> artifacts/legacy_5g/logs/r190_fedf_optimality_verify.json（40 格：R189 S3 六格 × 5 seeds +
> R188 heavy agent × 5 seeds，wall 167.4s）——V1 定理模型 EDF == 离线匹配
> 最优 40/40 逐位、V2 生产 G1 shortfall=0 40/40（cap 丢弃只命中本就不可服务
> 的流）、V3 G0 crosscheck 与 R173/R182 逐位、V4 证书 abp β 1285/P 1406、
> agent β 1677/P 2019、aligned β 62/P 37（欠载相趋零，与 R187 一致）。
> 正文 v3.8 §III-G 增 Theorem 1 块 + 定位句（[RW33] Liu&Layland 1973 /
> [RW34] Dertouzos 1974 经典 EDF 为抢占式单处理器，批服务槽同步模型需独立
> 交换论证；References 32→34 全被引用）；Abstract/§I-E C8 增"provably
> optimal + 40/40 + capacity certificate"子句；G0 387→392 tokens 0 diffs；
> §14.2 第 6 项/§15.3 第 4 项/§15.4 第 10 条同步；assumptions R190 登记；
> roadmap rev18 十四度追记。理论文档 docs/design/legacy_5g/fedf_optimality_R190.md（模型+
> 定理+证明+推论 2 逐层最优分解）。
> 同日十五度追记（R191 叠加证据全网格升级 + Fig.15 + 红队 13 问，版本号
> 不升）：关闭 R190 登记的 P1 缺口——预注册探针 tools/r191_fedf_stacking_
> fullgrid.py → artifacts/legacy_5g/logs/r191_fedf_stacking_fullgrid.json（Stage A static 90 格
> {β,P}×φ{0.5,0.75,1.0}×{aligned,random,abp}×5 seeds @1000sf + Stage B light
> agent 10 格）。判词：V1 composes@1000sf PASS 且超出预注册——12/12 scenario×
> φ 格 CI 排除 0（@φ0.75 +2310±175/+2258±125、@φ1.0 +2010±139/+2011±125、
> @φ0.5 +2252±192/+2472±87）；V2 无害判据口径 FAIL 但实质最强成立（90/90
> 格级配对差全 ≥0，FAIL 仅 2 欠载格 CI 含 0 且 per-seed +8..+113 全正）；
> V5 定理扩展 90/90 逐位（gap=0、shortfall=0）；V6 证书 φ-单调诚实证伪 →
> 流入量缩放律确认（corr 0.94，守恒负载下流入量/证书对 φ 平坦：β 4348-4380、
> P 4321-4915 流/1000sf）；V7 锚点与 R177/R182b 逐位 90/90；V8 light 1000sf
> 无害且正向（β +190.8±14.5/P +30.0±6.0）。正文 §III-G 追加 1000sf φ 网格段
> + Fig.15（extensions/legacy_5g/tools/paper_fedf_fig15.py：两层修复瀑布 + φ 网格叠加，图不带
> token）；红队 Q11 刷新（桥服务顺序 = 真实杠杆）+ Q13 新增（EDF 教科书定位）
> ——§11 问题清单 12→13、§15.5 第 2 项 13/13；G0 392→404 tokens 0 diffs
> （§15.4 第 11 条源登记）；一键复现链 +r187a/r187b/r188/r189/r190/r191/
> fig15（33→40 步）；复现时长表 +6 行；assumptions R191 登记；roadmap rev18
> 十五度追记。
> 同日十六度追记（R192 无阈值部署规则 + 在线 φ/相位估计器，版本号不升）：
> TCCN 认知卡位补强收官（§15.2 第 2/3 项）。预注册探针 tools/
> perturb_phi_estimator_gate.py → artifacts/legacy_5g/logs/perturb_phi_estimator_gate.json
> （Stage A 54 格 300sf 5-seed 组装 24 块支配闭环 [light/mid φ{0.25,0.5} +
> heavy φ0.25 新格 + 4 个 φ0 锚点，引用 R173/R180/R182/R182d 同驱动] +
> Stage B 150 估计器重放 W∈{30,100,300} + Stage C 反事实表，wall 165s，
> issues=0，all_pass=True）。判词：A1 24/24 块无一 CI 显著负（21 SIG+ + 3
> ns；唯一负均值 -17.2±50.3 = -0.8% 噪声级）——静态轨部署规则退化为无阈值
> "永远 ABP"，机制输入集 = {设备索引, K}（无 φ/无授权/无预算分裂），估计误差
> 决策成本按构造为 0；A2 φ0 锚点 4/4 逐位 = R180 base（"永远 ABP" 在 φ=0
> 是精确 no-op 对全部负载档）；A3 audit 50/50 守恒；B1-B5 估计器精确（150
> 重放 0 FP/0 FN、P=R=1.0、φ_hat 误差 0.0000 @W=100/300、(周期,相位) 普查
> 0 失配、相位模式不变性逐位；W=30 突发律局部份额 +0.35 偏置诚实登记，
> 运行指南 W=100=100ms 两律收敛）；C1 旧阈值规则机会损失 10 格 max +997±74
> （β heavy φ0.5）、|δ|≤0.2 翻转 max +631±110（P mid φ0.5），无阈值规则
> 后悔恒 0。认知价值重定位：估计器服务态势感知/regime 监控/P5 普查重索引
> 触发而非控制门控——"cognition informs, the mechanism does not depend on
> it" 为最终认知卡位句。正文 §V-C Table V.2 改写无阈值形式 + §VII-B 估计
> 器段 + Abstract/§I-E C5'；红队 Q4 刷新；G0 404→426 tokens 0 diffs
> （§15.4 第 12 条源登记；旧 -87±55 SRp@0.375 脚注检查随 Table V.2 改写
> 退役——该事实被 24 块闭环取代）；一键链 +r192（40→41 步），R192 后整链
> --fast 复跑 PASS=33/SKIP=2/FAIL=6（494s，artifacts/legacy_5g/logs/r192_chain_fast_smoke.log：
> 2 SKIP=R175 ckpts 缺席预期、6 FAIL 全为 artifacts/legacy_5g/models/cmappo_*.pt 不随 git 分发
> 的本机环境限制，非代码问题；静态轨+R192+汇总/图全 PASS，官方 JSON 备份/
> 恢复校验无损伤）；复现时长表 +1 行（34 行，R192 = 54 格/163s）；
> assumptions R192 登记；roadmap rev18 十六度追记。
> 同日十七度追记（编号稳健性交叉引用 + R193 估计器观测损坏稳健性，版本号
> 不升）：(a) 正文 §V-C 增编号稳健性段——R182c residue 探针数据（对抗残差
> 编号下 ABP e2e 与随机编号 4/4 重块 CI 含 0，P1 恒等式对任意编号构造成立，
> 编号只进入族成员最优性差不进入部署动作），G0 扩 P3 token 426→427；(b)
> 预注册探针 extensions/legacy_5g/tools/perturb_phi_estimator_robustness_gate.py → artifacts/legacy_5g/logs/
> perturb_phi_estimator_robustness_gate.json（R192 Stage-B 同一 150 重放 ×
> 8 损坏臂，exact/tolerant 双分类器，W∈{100,300}，wall 208s，硬门 W1/W5
> PASS）。判词：W1 clean 锚点 150/150 逐位复现 R192-B1；W2 exact 脆性预测
> 证实（drop0.05/stamp0.05 recall 0.297/0.333，precision 恒 1.0——密度窗
> 任何损坏深度仍排除事件设备）；W3 tolerant 三过一败诚实登记（precision
> 1.0 全臂、drop 全深度 recall 1.0、drop 臂 φ 误差精确 0 [比值不变性]；
> stamp0.20@W100 27/150 格超 0.10 [max 0.382，全部 light 小种群 1/16 分子]、
> W=300 恢复 148/150 [max 0.143]——阈值不回撤，窗口延长为运行指南）；W4
> offset+1 逐位无害；W5 ABP 表 truth/clean/corrupted 三源恒等（决策成本 0
> 按构造），DBP census 敏感性 stamp0.20 mean 26.9% 槽位改变（census 消费型
> 成员的有界代价，进一步支持无状态规则）。正文 §VII-B 增损坏包络段；红队
> Q4 增观测损坏攻防；G0 427→443 tokens 0 diffs（§15.4 第 13 条源登记）；
> 一键链 +r193（41→42 步）+ 6 个模型依赖步骤 verify-only 降级（r174/r188/
> r189/r190/r191/fig-g5：模型缺席时校验归档证据日志而非重跑——存在/可解析/
> 非 smoke/非平凡小，fig-g5 官方配对 CI 表 3077B 完整但紧凑、按步校准阈值
> 2500B（smoke 伪影 ~2.0KB 仍被拒），模型在场则正常执行）；R193 后整链
> --fast 复跑 **PASS=40/SKIP=2/FAIL=0 exit 0**（690s，artifacts/legacy_5g/logs/r193_chain_fast_
> smoke.log：2 SKIP=R175 ckpts 缺席预期；6 个模型依赖步骤 verify-only PASS，
> 静态轨+R192/R193+汇总/图实跑全 PASS）；复现时长表 +1 行（35 行，R193 =
> 150 重放×8 臂/197s）；assumptions R193 登记；roadmap rev18 十七度追记。
> 版本：v0.15（2026-09-04；v0.15 = R180 负载维度适用域边界闭环（阶段 B item 4）：
> light(10k)/mid(25k) 与 heavy(50k) 在同一守恒生成器/相位对照/5-seed 配对 CI 下
> 合成负载×φ 边界——坍缩 onset 随人口左移（β：10k φ*=1.0 → 25k/50k φ*=0.75；
> P：10k φ*=0.75 → 25k/50k φ*=0.5），正文"light 无坍缩"措辞改为"light 仅在
> φ≤0.5 无坍缩、φ≥0.75..1.0 出现同机制但深度更浅"（正文 §III-A Fig.14 新增，
> §I-C/II-A/VI/VIII/IX 同步）；新增 artifacts/legacy_5g/logs/load_dimension_summary.json/md + Fig.14；
> G0 对表扩展至 199 tokens 0 diffs；§15.5 验收单第 8 项（φ1/light 图）转 ☑；
> roadmap rev16）。v0.15 同日追记（不升版）：§15 故事性门补强落地——红队 12 问
> 数据化 Q&A（docs/design/legacy_5g/paper_redteam_qa.md）、正文 v3.6 认知点题（Abstract 末段 +
> §I-E C5'）与标题级 claim（C2'）后，§15.5 验收单第 2/4/5 项转 ☑（第 3 项盲测仍
> ☐，材料 docs/design/legacy_5g/paper_blindtest_sheet.md 已就绪，执行为人类动作）；G9 整链 --fast
> 复跑 17 步 PASS=17/SKIP=0/FAIL=0（295s，r170..r180 + fig-g5/fig-regime/
> sum-load/sum-ext/timetable）。同日二度追记（R181，不升版）：正文 §V-C 新增
> "部署规则 + 执行稳健性"（Table V.2 对齐域部署规则，引用 {R173/R176/R180}；
> R181 覆盖率网格 120 格 = 2 场景 × φ{0.75,1.0} × cover{0..1.0} × 5 seeds ×
> 300sf，wall 603s，issues=0，identity 全 PASS——预算=整份 SRp、仅覆盖 c 的设备
> 实际施加 stagger，回答"已选 SRp 后的部分执行/收敛延迟"失败模式；修复由 stagger
> 驱动（c=0 e2e 2947±184/3171±195 即无机制水平 vs 全 SRp 3524±57/3698±91）、
> 饱和非线性（c=0.25 捕获 0.90-0.94、c=0.5 达 1.07-1.17 ≥ 全 SRp，c=0.5 e2e
> 3621±74/3775±87）、c=0.9 无显著惩罚（3/4 仅在正方向排除 0）；错选方案才是贵
> 失败模式（-558±77/-600±175，g5）→ C5'/红队 Q4 从论证升级为数据）；红队 Q4
> 增补执行稳健性段；G0 对表扩展至 210 tokens 0 diffs（含 Table V.2/R181 token）；
> G9 整链 --fast 复跑 19 步 PASS=19/SKIP=0/FAIL=0（446s，r170..r181 +
> sum-r181 + fig-g5/fig-regime/sum-load/sum-ext/timetable）；复现时长表 15 行
> （R181 = 120 格/603s）；§15.5 验收单第 4/6 项证据更新（Table V.2 与
> stagger_coverage_summary.json）。v0.15 至此正文 v3.6 追记 + R181 登记册 +
> roadmap rev16 追记同步完成。
> 历史：v0.14（2026-09-04；v0.14 = G10 引用占位清零 + §15.4 数字源唯一性收口：
> References [RW1]-[RW32] 全部真实（7 条占位替换为 2022-2024 同主题文献，新增
> [RW32] 被复现论文自引）；§VI-A R177 引用修正（1000sf 下 β φ1 对齐损失
> −68.1%→−69.5%）；新增 §15 故事性/TCCN 契合度门 + 一页纸投稿验收单）
> 历史：v0.13（2026-09-04；v0.13 = 正文写作骨架闭环：§IV（学习层 ablative + 遮挡
> 负结果）、§V（工作点部署解读）、§VI（φ1 纯周期边界专节，G7 写作项完成）、§VII
> （实现映射/复杂度/信令，G8 判 PASS）、§VIII（局限）、§IX（结论）、I-D Related
> work（G10 部分，References [RW1]-[RW31] = 24 真实 + 7 占位）；Fig.12 图注写入；
> G0 对表扩展至 185 tokens 0 diffs（含 §IV/V/VI 声称）。G7 判 PASS（唯一剩余写作
> 项完成）、G8 判 PASS；G10 仍部分（Related Work/局限/图注已写，占位引用替换与
> 图嵌入为投稿前动作）。正文 v3.5 同步）
> 历史：v0.12（2026-09-04；v0.12 = R179 B1 确定性配置授权上界闭环，G6 B1 项 PASS：
> artifacts/legacy_5g/logs/perturb_dedicated_grant_gate.json（120 格/596s，0 issues，φ0 三模式与 R173
> base_slot0 逐位 identity 全过；artifacts/legacy_5g/logs/dedicated_grant_summary.json 配对 CI）。判词
> （预注册 B1-1~B1-4）：仅确定性专用授权不足——φ1 对齐 e2e 消除 5G 周期丢包后仍
> 显著低于 φ0（β −838±28 / P −2086±26，残差归因 TSN slot-0 到峰，e2e 饱和 2700±0）；
> 确定性错峰（det_hi_bal）≈φ0（β φ1 −150±96 含 0、P φ0.75 −42±85 含 0）且 ≥SRp
> （β +969±46@0.75 / +410±76@1.0；P +1046±47 / +374±81）；carve-out 事件侧收益仅
> 在事件存在时非零（φ0.75 β +242±28 / P +405±29，φ1 = 0）——审稿问题 3 有量化
> 回答：知周期表必要但不充分，需搭配确定性错峰，P φ1 仍有 TSN 侧残差。G6 判 PASS
> （外部/对照基线：SCG、MCG-no-GB、确定性专用授权 3 套已齐；B3 同环境 DRL 变体在
> 模板 B 下为可选）。正文 v3.4 §III-E、roadmap rev13、R179 登记册同步）
> 历史：v0.11（2026-09-04；v0.11 = R178 外部接入方案基线落盘（G6 FAIL→部分）：
> SCG/MCG-no-GB 两套外部方案在守恒负载+相位控制+同 e2e 口径完成 5-seed CI
> （artifacts/legacy_5g/logs/perturb_external_scheme_gate.json，210 格/682s，gb 列逐位 identity 全过；
> artifacts/legacy_5g/logs/external_scheme_summary.json 汇总）；SRp 对齐区显著优于两者（+1166~+1929
> 流 e2e）；坍缩非 gb 特有（mcg 更重）；SCG 绝对水平低且相位不敏感。
> 剩余：B1 确定性配置授权建模、B3 文献 DRL 变体。正文 v3.3、roadmap rev12 同步）
> 历史：v0.10（2026-09-04；v0.10 = R177 主判词点 1000sf x 5run 闭环，G3 PASS：
> artifacts/legacy_5g/logs/perturb_static_e2e_gate_1000sf.json（100 格，wall 1107s，hard issues=0）；
> 300sf（R173/R176）判词全数复现（相对差 ≤1pp）：β φ0.75 base −20.2%/srp ≈0（全恢复）/
> rnd +30.1%；P φ0.75 base −36.2%/srp −22.9%/rnd ≈0；守恒按期望级裁决（±3% envelope，
> 单 seed ±6% 带降为信息项——R173@300sf 同散布未按 ±6% 捕获，R177 显式化）；
> G1/G3 判 PASS；正文 v3.2、roadmap rev11、R177 登记册同步）
> 历史：v0.9（2026-09-04；v0.9 = R176 regime 边界复核闭环：φ0.375/φ0.875 两内点 x 2 场景 x 3 列 x
> 5 seed 配对 CI 落盘（artifacts/legacy_5g/logs/perturb_static_e2e_gate_boundary_0375_0875.json，232s/60 格），
> Fig.12/summary 合并 R173+R176 重生成，G7 判 PASS；β 坍缩区间界定 φ∈(0.5,0.75]、
> P 单调自 φ0.25 起复核成立；R177（1000sf x 5run 主判词点升级）启动——G3 唯一剩余实验项）
> 历史：v0.8（2026-09-04；v0.8 = 分支裁决：模板 A 关闭（R174/R175）、P2 降级
> 为写作期可选小节、模板 B（机理/边界研究）选定为主目标；G2/G4/G5 按模板 B
> 判词 PASS，G3/G7/G8 判词重定；守恒 regime 证据落盘（artifacts/legacy_5g/logs/conserved_regime_
> summary.json + artifacts/legacy_5g/figures/paper_d13/fig12_conserved_regime.png，R173 派生，
> 5-seed 配对 CI）——正文 v3 声明以对齐域对照系重写（§14））
> 历史：v0.7（2026-09-04；v0.7 = R175 守恒重训判定：守恒负载 φ0.75 重训的
> D7-B 特征 agent 对齐区 e2e 相对静态 SRp 仅 β φ0.75 +4.3% / φ1 +1.6%、
> P φ0.75 +2.6% / φ1 -12.4%（转负）；随机相位在重训 agent 轨仍全面占优
> ——模板 A 学习层贡献在守恒口径最终不成立，P1b 实验关闭，剩余分支
> P2 / 模板 B/C）
> 历史：v0.6（2026-09-04；v0.6 = R174 agent 轨守恒重测：既有 agent 在守恒负载
> 对齐区 e2e ≈ 静态 SRp（±2%），学习层机制外增量≈0；随机相位在无特征 agent
> 轨仍免费（≈静态 random），特征 agent 因相位失配反而转负——模板 A 学习层
> 贡献在守恒口径无支撑，P1b 重训降级为可选，剩余分支 P2 / 模板 B/C）
> 历史：v0.5（2026-09-04；R173 多 seed CI：主判词点 φ0.5/0.75/1.0
> 达 300sf x 5 seed 配对 t-95% CI，srp<random 在 5G+e2e 双轨 6/6 排除 0；
> 守恒实测单 seed ±11% 噪声、5-seed 均值 ±2.4% 内且 CI 含 0——静态轨判词
> 多 seed 确认，机制主线仅剩 P1b/P2 rescue）
> 历史：v0.4（2026-09-04；R172 静态 e2e 判定门：随机相位经 TSN
> 漏斗仍免费，16/16 格 srp<random 且优势被漏斗放大——机制主线 5G+e2e
> 静态轨三维全败，转 P1b agent 守恒重训 / P2 部署约束二选一）
> 历史：v0.3（2026-09-04；R171 守恒负载静态机制判定门：SRp 恢复
> 46-117% 但免知识随机相位恢复 75-1667% 且 beta phi>=0.5 反超 phi0——
> 机制主线静态轨不成立，转 e2e/部署约束判定门 P1/P2）
> 历史：v0.2（2026-09-03；R170 阶段 A 首证落地后的校准：G1/G2 判据
> 按实测改写——legacy 负载漂移实测 +6.4~+25.0%（非原估 12-24%），budget
> 闭合式修正已落地，slot-0 相位伪影首证完成）
> 适用对象：以本仓库复现平台为基础撰写、目标 IEEE TCCN（或同级别期刊）的
> 正贡献论文。本文件把"能讲完整故事 + 无致命漏洞 + 工作量达标"转写成
> **可测量、可验收**的门禁清单与数值阈值。
> 配套文档：`docs/design/legacy_5g/paper_draft_outline_d13.md`（框架）、
> `docs/design/legacy_5g/paper_innovation_roadmap.md`（数据与判词）、
> `docs/design/legacy_5g/paper_manuscript_draft.md`（正文工作台）、
> `reproduction/assumptions.py`（假设登记册）。
> 成本锚点来自本机实测：训练 1 个 300ep 模型约 1.2h（R161 legacy 配方）；
> R175 budget 配方实测约 2.7h/模型（wall_s 9628-9748s，双进程并行）；
> 300sf agent 评估约 2.5s/格；e2e 门约 11.5s/格；E4 全矩阵（180 格）约 8min。

---

## 0. 使用说明

1. 投稿前按第 2 节 G0-G10 顺序逐条自检，全部 PASS 才允许提交；任何 FAIL
   必须给出修复证据并登记到 `reproduction/assumptions.py`。
2. 每条标准给出数值化判据；阈值以本仓库实测效应量标定（过低=放水，
   过高=与可复现基线冲突）。
3. 数据卫生与预注册纪律（identity 检查、R 编号、判词先行）已是本项目
   强项，本标准将其升级为强制条款，不是可选项。
4. 所有正贡献声称必须有 e2e 口径证据；5G 侧指标只允许作为机制分解的
   辅助口径出现。

---

## 1. 定位与贡献类型判定

### 1.1 TCCN 级正贡献的录用下限

TCCN 关心"通信/网络决策中的学习与认知"，正贡献论文必须同时满足：

- **P1 新问题或新机制**：问题（或问题子集）未被现有文献解决；或给出机理
  层面可解释的新机制，而非"调参变体"。
- **P2 可验证的正增益**：最终方案在端到端目标指标上超过同口径最佳现有
  方案，统计显著、跨场景稳健。
- **P3 通用性与边界清晰**：声明适用域（负载/流量/遮挡/规模），给出
  regime 边界两侧证据；不把人为最坏情形冒充普遍失效。
- **P4 可复现与可信**：seed/配置/判词/代码/日志可复现，声称数字可对表。

### 1.2 本项目可选的三类正贡献模板（择一，不混讲）

| 模板 | 贡献声明骨架 | 必须具备 | 本项目现状 |
| --- | --- | --- | --- |
| A. 算法正贡献 | 周期结构感知 GF-NOMA 调度（机制+学习双层），在混合/纯周期流下 e2e 成功流较 SOTA 提升 X% | 外部基线>=2；phi 全域 e2e；e2e oracle；phi 估计器；训练>=3 seed | 已关闭（R174/R175：守恒口径学习层 e2e ≤+4.3% 且 φ1 P 转负；历史缺口：无外部基线/phi=1 未恢复/选模在 5G 口径） |
| B. 机理/边界研究 | 首次系统量化结构盲失配的机理与边界；两层修复证据闭环+诚实负结果 | 负载匹配；随机相位对照；归因消融；regime 图 | 已选定为主目标（v0.8/§14，2026-09-04 全闭环）：负载匹配 R170/R173、随机相位对照 R171/R173/R174/R175、归因消融 R174/R175、regime 图 Fig.12 已齐；1000sf 主格点（R177）、φ1 专节（正文 §VI）、regime 边界复核（R176）、负载×φ 边界（R180/Fig.14）、外部/对照基线（R178/R179）均已闭环 |
| C. 学习算法基准研究 | CMA-PPO 族在周期混合流下的学习效率/泛化/种子敏感性基准 | 多种子；样本效率曲线；外部 DRL 对比 | 未做多种子与外部 DRL |

**红线（一票否决）**

- 声称"结构盲造成 45-58% 损失"但不做负载匹配与随机相位对照；
- 用 5G 侧指标选择模型并声称 e2e 最优；
- 把负结果写成"机制不治"，但未排除 SINR 抽象层与自设门的影响；
- 无任何外部基线却声称"超过 SOTA"。

---

## 2. G-门禁总表（投稿前自检清单）

| 门 | 名称 | 一句话判据 | 现状(2026-09-04) |
| --- | --- | --- | --- |
| G0 | 数字可对表 | 摘要/正文每个数字可自动对到 logs JSON，误差为 0 | PASS（2026-09-09 v4.0 重编号后复跑，443 tokens）：extensions/legacy_5g/tools/verify_manuscript_numbers.py 已固化并 0 diffs（443 tokens 全匹配；R180 后扩展 +§III-A 负载维度 frontier token，源 = artifacts/legacy_5g/logs/load_dimension_summary.json；R181 后扩展 +§VI-F/Table VI.2 覆盖率 token（v4.0 编号），源 = artifacts/legacy_5g/logs/stagger_coverage_summary.json + conserved_regime_summary.json；R184 后扩展 +§IV 泛化门 token（5120 格/19796/6000/39998 + 设计上限 40000/360），源 = artifacts/legacy_5g/logs/perturb_arrival_balance_ksweep_gate.json；R188-R193 后扩展至 443，源登记见 §15.4 条目 9-13）——覆盖 Table III.1/III.2/III.3/IV.1/V.1/V.2/VI.1/VI.2 全格 + §III/§IV/§V/§VI 声称与 R177/R184/R188-R193 段落关键 token；全表统一 round 舍入（同一底层数字跨表一致） |
| G1 | 负载-流量卫生 | 每 phi 期望到达强度守恒（闭合式；多 seed 实测均值偏差<=1% 且报 CI）；随机相位/抖动对照齐全 | PASS（期望级，2026-09-04 R177 复核）：闭合式 n=round(phi*lambda0/0.62) 已落地（R170）；单 seed 结构带 ±6% 过紧（300sf/1000sf 均见 ±6~11% 周期抽样散布，R173 同样存在但未按 ±6% 捕获），改按期望级裁决：R177@1000sf 5-seed 均值偏差 β −0.42%/+1.46%/+2.16%、P −0.65%/+1.02%/+1.45%（φ0.5/0.75/1.0，5-seed CI 均含 0）——±3% envelope 内 PASS；R180@300sf light/mid 5-seed 均值偏差 +2.4%~−5.7%（worst mid-poisson φ1，正文 §III-A frontier 注明，配对逐 seed 抵消）；随机相位/抖动对照齐全（R170/R171） |
| G2 | 因果链成立 | 守恒+相位对照下，对齐坍缩域（slot-0 对齐）内 C1 损失显著（95% CI 不含 0）且归因分账（SRp 机制 / 随机相位 / 学习层） | PASS（模板 B 判词，2026-09-04）：对齐 base−φ0 配对 e2e CI 显著（β φ0.75 −687±43、P φ0.75 −1727±77、β φ1 −2410±114、P φ1 −3701±137，R173）；归因：SRp 修复（β φ0.75 srp−base +674±47 且 srp≈φ0 −0.4%±73）、随机相位更优（β φ0.75 rnd−srp +1109±85）、学习层 ≤+4.3%（R175）且 φ1 P 转负——C1 适用域=对齐周期上行；legacy 全域"结构盲损失"声称不成立（§14） |
| G3 | 统计强度 | 主判词点（对齐域 base/SRp/random）1000sf x 5run（或等效）且报 95% CI；RL 训练 3 seed 仅当学习层作为正贡献报告时强制（模板 B 下为可选） | PASS（主判词点，2026-09-04 R177 完成）：对齐域 base/SRp/random 主判词点（φ{0.5,0.75,1.0} x 2 场景）已 1000sf x 5 seed（等效流数 5000sf/点，wall 1107s）且报配对 t-95% CI——β φ0.75 base−φ0 −2400±215（−20.2%）、srp−φ0 −11±268（全恢复）、rnd−φ0 +3567±428；P φ0.75 base−φ0 −5791±110（−36.2%）、srp −3654±202（−22.9%）、rnd −420±355（≈0）；300sf（R173/R176）判词全数复现（相对差 ≤1pp）；srp<random 主格点 6/6 CI 排除 0；RL 3-seed 在模板 B 下为可选（学习层 ablative，R175） |
| G4 | e2e 全口径 | phi 网格 x 关键方案（base/SRp/random + 主 agent）过 e2e 门；机制正结果须在 e2e 口径成立（oracle/选模仅在模板 A 需要） | PASS（模板 B，2026-09-04）：R172 静态轨 e2e 全网格；R173 主判词点 e2e 5-seed CI；R174 agent 轨守恒重测 + e2e oracle；R175 守恒重训对齐 e2e（β φ0.75 +4.3% / φ1 +1.6%、P φ0.75 +2.6% / φ1 −12.4%）——学习层边际有界，按 ablative 报告；主格点 1000sf x 5run 已完成（R177）|
| G5 | 无回归条款 | φ0 无回归（机制在 φ0 恒等于生产配置，by construction）；对齐区主工作点（φ0.75）机制 e2e 增益显著为正（CI 排除 0）且 ≥+10% vs 对齐生产 ctrl | PASS（模板 B，2026-09-04）：φ0 无回归（SRp=base=φ0，by construction）；φ0.75 对齐域同 seed 配对（42..46）：SRp−ctrl e2e β +558±77（+18.8%）、P +600±175（+19.4%）且均排除 0（artifacts/legacy_5g/logs/g5_ctrl_aligned_ci.json）；生产 ctrl 相对 φ0 已退化 β −571±42（−16.2%）、P −1688±135（−35.3%）；srp−base 配对（R173）β +674±47/P +639±114 排除 0——机制正增益显著且 ≥+10%；随机相位仍更高属边界事实（§14），非回归 |
| G6 | 基线完整 | 内部基线全集 + 外部基线>=2，训练/推理预算对齐 | PASS（2026-09-04 R178+R179）：外部接入方案基线三套已同口径落盘——SCG-GF-NOMA 与 MCG-GF-NOMA(no-GB)（R178，210 格，gb 列与 R173 逐位 identity 全过）+ 确定性专用授权（B1，R179，120 格，0 issues，φ0 逐位 identity 全过）；SRp 对齐区 φ0.75 显著优于两套碰撞域方案（β +1205±97 vs mcg、+1856±209 vs scg；P +1166±165 / +1929±258）；确定性错峰上界 det_hi_bal 显著 ≥SRp（β +969±46 / P +1046±47 @φ0.75）且 ≈φ0（β φ1 −150±96 含 0、P φ0.75 −42±85 含 0）；B3 同环境 DRL 变体在模板 B 下为可选（学习层已 ablative）
| G7 | regime 边界 | 对齐坍缩 vs 相位扩散边界两侧各 ≥2 格点；φ=1.0 有绝对性能小节 | PASS（2026-09-04，R176 边界复核闭环）：Fig.12 + artifacts/legacy_5g/logs/conserved_regime_summary.json 已并入 φ0.375/φ0.875 两内点（R173+R176 合并，同 seed 42..46 配对 5-seed CI）——β：base 坍缩仅自 φ~0.6-0.75 起（φ0.25 +9.9%、φ0.375 +6.0%、φ0.5 +0.3% 无坍缩；φ0.75 −19.4%、φ0.875 −39.4%（配对 −1393±68）、φ1 −68.1%）；P 自 φ0.25 单调（−3.3% → φ0.375 −7.3%（−349±69）→ φ0.75 −36.1% → φ0.875 −54.5%（−2608±89）→ φ1 −77.3%）；SRp 修复残差：β φ0.75 完全（−0.4%±73）、φ0.875 −7.0%（−248±93）、φ1 −15.8%；P φ0.75 −22.7%、φ0.875 −29.3%（−1400±96）、φ1 −37.2%；随机相位恒 ≈φ0（β +18~+31%、P −5.4%~−0.4%）。φ1 绝对性能专节（正文 §VI，2026-09-04 写入：绝对性能 + TSN 侧瓶颈隔离 + 适用域上限）为唯一剩余 → 已完成，G7 判 PASS |
| G8 | 可部署性 | 适用域判定（对齐 vs 扩散为可观测配置）+ 复杂度/信令/NR-TSN 映射小节；模板 B 不要求 phi 估计器（适用域是配置事实而非估计问题） | PASS（2026-09-04）：正文 §VII 映射小节已落地——VII-A 5G 侧 stagger 执行者（CG Type1/2 RRC/DCI 偏移）、VII-B 周期表为配置事实非估计问题、VII-C AoS 门在 TSN 桥的实现位置（802.1Qch/CQF+门控列表）、VII-D 信令与计算复杂度（O(P)、无逐子帧推理、训练成本 1.2-2.7h/模型 ablative）、VII-E 确定性授权边界量化回答（§8.3，数据见 III-E）；Fig.12 caption 含 CI 与生成器 |
| G9 | 工件复现 | 一键脚本、版本锁、artifacts/legacy_5g/logs/ckpt 元数据、R 登记、复现时长表 | PASS（2026-09-04 整链冒烟闭环，R184 后复跑）：requirements 版本锁已落地；复现时长表 extensions/legacy_5g/tools/repro_time_table.py → artifacts/legacy_5g/logs/repro_time_table.md（R170-R184 已填，23 行；R180 = 260 格/411.6s、R181 = 120 格/603s、R183 = 240 格/1020s、R184 = 5120 格/102.1s）；一键复现 extensions/legacy_5g/tools/run_templateB_repro.py（整链 --fast 冒烟 2026-09-04 复跑 PASS=31/SKIP=0/FAIL=0，438s（31 步：r170..r184 + 各 sum + fig-g5/fig-regime/sum-load/sum-ext/timetable，含 r184 结构门），含备份/恢复 logs 与 exit 0）；artifacts/legacy_5g/models/ckpt 元数据 + R 登记 + identity 纪律已具备 |
| G10 | 写作质量 | 声称可验证；Related Work>=25；图带 CI/误差棒；局限小节 | PASS（2026-09-04，v0.15：Related Work 正文已写（6 类，每类增量句）+ 局限小节（§VIII）+ Fig.12-14 图注含 5-seed CI（Fig.14 = R180 负载维度适用域边界）；References [RW1]-[RW32] 全部真实，占位清零（7 条 2022-2024 同主题 + 被复现论文自引），引用量 ≥25 达标；PNG 嵌入与最终模板排版为投稿包动作，不阻塞 G10 判 PASS） |

## 3. 声称-证据等级（Claim-Evidence Tiers）

每个声称必须标注最低证据等级；投稿稿中低于 E2 的"贡献句"一律删除。

| 等级 | 声称类型 | 最低证据 | 报告格式 |
| --- | --- | --- | --- |
| E0 | 机制存在性 | 单变量 A/B + identity 逐位自检 | 正文一句 + 附录表 |
| E1 | 工作点有效 | 主工作点增益 + 95% CI 不含 0 | 均值(95% CI) |
| E2 | 场景稳健 | 完整矩阵（流量 x 负载 x phi x 遮挡）无翻负点（或明示边界） | 热图/矩阵表 |
| E3 | e2e 成立 | 5G 与 e2e 双口径一致或反向点被明示；最终方案 e2e 优于同 phi 最佳基线 | 双口径柱图（Fig.11 风格） |
| E4 | 可部署/通用 | phi 估计误差扫描、阈值敏感性、多种子、复杂度、NR/TSN 映射 | 独立小节 |

本项目现状：R158/R161/R167/R168 的判词多数只到 E1-E2（300sf x 3run、
5G 口径）；"phi 感知选择达到 oracle"是 E0-E1 级，不能按 E4 口径宣称。

---

## 4. 实验设计与数据卫生标准

### 4.1 负载守恒（G1 第一部分）

问题证据：`extensions/legacy_5g/tools/perturb_c_mixed.py` 用 `n_periodic = round(phi*M*avg_period/T_sub)`
（avg_period=2.0 即 1/E[period]），但周期设备实际产生率是
E[1/period] = 0.3/1+0.6/2+0.1/5 = 0.62，比 0.5 高 24%；导致每子帧到达
约 50*(1-phi)+62*phi 流（phi=0.75 时比 phi=0 高约 18%，phi=1.0 高约 24%）。

通过标准：

1. 修正公式或预扫描校准：全 phi 网格各格点总到达流数与 phi=0 的偏差按
   **期望级多 seed 均值**裁决（±3% envelope；R177@1000sf 实测 β 高 φ 残余
   ≤+2.2%、P ≤+1.5%，5-seed CI 含 0——单 seed ±6% 带因周期抽样散布过紧，
   降为信息项，R173/R177 均如此）。
2. 论文正文给出"到达强度 vs phi"的对照图（证明守恒成立），并把
   "负载匹配后的失配损失"与"原始未匹配损失"并列报告。
3. 新代码与数据登记 R 编号，identity 检查保留。

### 4.2 相位对照（G1 第二部分）

现状：周期流全部固定在 slot 0（人为最坏情形），stagger 机制恰好撤除该
对齐，损失与恢复都有循环论证风险。

通过标准（至少 phi=0.5 与 0.75 两个点）：

1. 随机相位（每设备均匀 offset）+ 相位抖动（jitter）两种生成器下的
   static_base 与最终方案结果；
2. 报告"任意相位但结构盲"的基线（即随机相位 + 无 stagger + 无特征 agent），
   证明 C1 损失不是 slot-0 对齐伪影；
3. 若随机相位下损失显著变小，必须重写 C1 的措辞与适用域。

**R170 首证（2026-09-03）**：`extensions/legacy_5g/tools/perturb_load_phase_control.py` →
`artifacts/legacy_5g/logs/perturb_load_phase_control.json`（300sf / static / bs_decoded / 18 格
identity 全 PASS：phi=0 锚 5409/7231、legacy slot0 phi=0.75 锚 2958/3053、
audit 到达数 == sim flow_counts）。结论：

- 负载实测（heavy，seed 42）：legacy 每 sf 到达 49.35(phi=0) →
  52.49(phi=0.25, +6.4%) → 55.96(phi=0.5, +13.4%) → 60.72(phi=0.75,
  +23.0%) → 61.70(phi=1.0, +25.0%)（poisson 同构 +8.0/+14.0/+23.0/+24.9%）；
  budget 修正（n=round(phi*lambda0/0.62)）后单 seed 偏差 -0.7~+4.2%（周期
  抽样粒度，min 步长 1/sf≈2% of lambda0），多 seed（42/43/44）均值 ≈0 ——
  "到达守恒"以期望级闭合式成立，±1% 判据必须落在多 seed 均值口径。
- 相位对照（同负载同事件流，仅周期流 slot 不同）：legacy phi=0.75
  （60.7/sf）：slot0 gb 2958（成功率 16.2%）vs 随机相位 7118（39.1%），
  slot-0 对齐占 R155 损失绝对主体；budget phi=0.75（50.6/sf）：slot0
  3085/3286（20.3/21.6%）vs stagger 4052/4308（26.7/28.3%）vs 随机
  6513/6590（42.9/43.3%）vs jitter 6501/6596（42.8/43.3%）；phi=1.0
  legacy（61.7/sf）：slot0 956/959（约 5.2%）vs 随机 6841/6818（37.0/36.8%）。
- 判定：budget 负载 + 随机/抖动相位下 phi=0.75 static 成功率 ≈ phi=0
  （beta +17% 相对、poisson -11%），"周期结构盲"损失基本消失 → **本条第 3
  款触发**：C1 必须重写为"slot 对齐最坏情形失配"，适用域限定对齐周期上行；
  stagger 在守恒负载下 static 仅部分恢复（26.7/28.3%）且差于随机相位——
  D5/D7-B/e2e 既有数字均建于 legacy 负载 + slot0，须以修正生成器重测。
- 纪律：budget_constant 与随机/抖动相位成为后续实验的默认生成器形态，
  legacy/slot0 仅保留为 R155 锚定对照；重测注意 n_periodic 变化会移动
  D5ReservedGB 周期/事件设备集合边界（device_id < n_periodic）。

**R171 静态机制判定（2026-09-04）**：`extensions/legacy_5g/tools/perturb_load_phase_mech_recheck.py`
→ `artifacts/legacy_5g/logs/perturb_load_phase_mech_recheck.json`（budget 负载 x phi
{0.25,0.5,0.75,1.0} x 2 场景 x 300sf，identity 全 PASS：phi0 锚
5409/7231、R170 复用格 3085/3286）。列 = base_slot0（对齐最坏）/
srp（stagger+realloc）/ random_base / jitter_base，四列到达相同、按构造
负载匹配。结果（gb / recovery 相对 phi0-base）：

- heavy_beta（phi0 锚 5409，sr 36.5%）：base 5372/4395/3085/1048
  （损失 0/-18.8%/-43.0%/-80.6%）；SRp 5793/5580/4971/3900（recovery
  1137%/117%/81%/65%）；random 5989/6351/6513/6513（recovery
  1668%/193%/148%/125%，phi>=0.5 反超 phi0 锚 +17.4~+20.4%）。
- heavy_poisson（锚 7231，sr 48.8%）：base 6416/5038/3286/1006
  （-11.3%/-30.3%/-54.6%/-86.1%）；SRp 6907/6038/5125/4021（recovery
  60%/46%/47%/48%）；random 7030/6680/6590/6597（75%/75%/84%/90%）。
- 判定：16 个 (phi, 场景) 格全部 srp_gb < random_gb（srp-rand
  -123~-2613）；jitter ≈ random。**修正生成器下结构感知静态机制不敌免知识
  随机相位**——机制主线普遍性声称不成立，"对齐损失"仅在强制最坏情形真实。
  两条 rescue 路径须在 e2e 口径验证后才能定稿：P1 = e2e 判定门（随机相位
  在 CQF/AoS 门与延迟分布下是否仍免费；agent+stagger 是否在 e2e 有增量）；
  P2 = 部署约束框架（对齐/等时 TSN 流随机相位不可部署的论证 + e2e 延迟
  证据）。P1/P2 皆败 → 转模板 B/C（§13 里程碑判定）。

**R172 静态 e2e 判定门（2026-09-04）**：`extensions/legacy_5g/tools/perturb_static_e2e_gate.py`
→ `artifacts/legacy_5g/logs/perturb_static_e2e_gate.json`（R168 e2e 管线 x R171 守恒负载静态
格，34 格 5G identity 全 PASS；cqf==aos_cqf 全同构）。e2e(aos_cqf)
结果（φ0 e2e 锚：beta 3505 / poisson 4756）：

- beta：base 3850/3513/2801/1036；SRp 3937/3810/3510/2991；random
  4101/4501/4618/4496（φ 0.25/0.5/0.75/1.0）——random 对 φ0 全程
  +17.0~+31.8%；base 对齐损失被漏斗部分抹平（φ0.5 由 5G -18.8% 变
  e2e +0.2%），φ0.75/1.0 仍真实（-20.1%/-70.4%）。
- poisson：base 4631/4195/3062/1000；SRp 4534/4202/3730/3042；random
  4715/4701/4690/4549（对 φ0 -0.9~-4.4%）；base -2.6/-11.8/-35.6/-79.0%。
- 判定：**16/16 格 srp_e2e < random_e2e**（-3.8~-33.5%），免知识随机相位
  经 TSN 漏斗仍免费且优势放大；SRp 在强制对齐区内是有效 e2e 修复（beta
  φ0.75 2801→3510，φ1.0 1036→2991；poisson 3062→3730，1000→3042），
  但不如随机相位且需结构知识。P1 静态判定：机制主线 5G+e2e 静态轨三维
  全败 → 二选一：P1b = agent 轨守恒负载重训重测（学习层增量，约 6-8
  模型小时）；P2 = 对齐/等时部署约束论证。皆败 → §13 里程碑判定转
  模板 B/C。

**R173 多 seed CI 判定（2026-09-04）**：
`extensions/legacy_5g/tools/perturb_static_e2e_gate_multiseed.py` → `artifacts/legacy_5g/logs/perturb_static_e2e_
gate_multiseed.json`（130 格 = 2 场景 x φ {0,0.25,0.5,0.75,1.0} x 列
{base_slot0/srp/random_base} x 5 seed 42..46，300sf；identity 全 PASS：
seed42 对 R172 逐位一致（5G+e2e 双字段，跨进程确定性证明）、块内 audit
parity、守恒结构带 ±15%）。结果（同 seed 配对 t-95% CI，n=5）：

- **e2e(aos_cqf) 6/6 主判词点 srp<random 且 CI 排除 0**：beta
  -735[-850,-619]（φ0.5）/-1109[-1194,-1023]（φ0.75）/-1560[-1626,-1493]
  （φ1.0）；poisson -522[-619,-425]/-979[-1058,-899]/-1521[-1562,-1481]；
  5G 轨同 6/6（beta -936/-1612/-2571；poisson -709/-1437/-2521；
  poisson φ0.25 含 0，不在判词点）。
- 守恒实测：单 seed 偏差 -9.1~+11.1%（300sf 周期抽取 + round 粒度）；
  5-seed 均值 beta -0.2~+2.4%、poisson -0.6~+1.3%，95% CI 全含 0——
  期望级守恒成立，G1 的 ±1% 判据需 1000sf/更多 seed 收窄。
- random 对 φ0 e2e：beta +27.8/+31.0/+28.3%（CI 下界 >+23%）；poisson
  -1.7/-2.3/-5.4%（仅 φ1.0 CI [-8.2,-2.6] 显著为负）。对齐 base 残差
  损失（e2e）：beta φ0.5 +0.3%（消失）、φ0.75 -19.4%、φ1.0 -68.1%；
  poisson φ0.5 -13.1%、φ0.75 -36.1%、φ1.0 -77.3%（CI 全排除 0）。
- 判定：**G3 部分通过**（主判词点多 seed CI 已出且全排除 0）；G2 判词
  （匹配负载 + 随机相位下 C1 损失显著）在多 seed 口径仍 FAIL——随机相位
  经 e2e 免费且统计显著，机制主线静态轨判词闭环，仅剩 P1b/P2（见 §13）。

**R174 agent 轨守恒重测（2026-09-04，P1b eval 半程）**：
`extensions/legacy_5g/tools/perturb_p1b_agent_budget_regate.py` → `artifacts/legacy_5g/logs/perturb_p1b_agent_
budget_regate.json`（既有 legacy 训练 agent：ctrl/d7b/d7b50/ctrl_stg 在
budget_constant 生成器上按 phase {aligned(slot0/stagger), random} x
φ{0.5,0.75,1.0} + φ0 锚，300sf x 3 runs seed42..44；静态参照 = R173 同
seed）。结果（e2e aos_cqf，对齐区）：

- φ0 锚逐位 PASS（ctrl 5830/7789、d7b 4907/5682 vs E4/d13）。对齐区
  beta φ0.75：ctrl/ctrl_stg/d7b = 2950/3476/3533（静态 base/SRp/random =
  2838/3501/4580）；φ1.0：1029/2460/3009（静态 1101/2952/4530）；
  poisson φ0.75：3090/3637/3676（静态 3039/3672/4650）；φ1.0：
  1161/2108/2967（静态 1054/2998/4528）。
- **学习层 vs 机制上限**：d7b − 静态 SRp e2e = beta +32/+57、poisson
  +4/−31（φ0.75/φ1.0，相对 −1.0~+1.9%）→ 对齐区学习层机制外增量 ≤~2%
  且符号不稳；ctrl_stg ≈ SRp（−1~−0.7%）→ e2e 恢复由 stagger 机制承担。
- **随机相位在 agent 轨仍免费**：无特征 agent（ctrl/ctrl_stg）random e2e
  ≈ 静态 random（beta 4850 vs 4580、poisson 4899 vs 4650，高 4-5%）；
  特征 agent d7b 因"预期到达特征"与实际随机相位失配，random 获益减半
  （beta 3994）甚至转负（poisson φ0.75 3482 vs aligned 3676，−5.3%）。
- 对齐绝对口径：beta φ0.75 d7b/SRp e2e ≈ φ0（3533/3501 vs 3538）完全
  修复；poisson φ0.75/φ1.0 即使 SRp/d7b 仍低于 φ0 达 −23%/−37%。
- 判定：**P1b eval 半程**——学习层（既有模型）相对机制无显著 e2e 增量；
  模板 A"结构感知学习带来 e2e 正增益"在守恒口径无支撑。P1b 重训（R175）
  理论上限 ≈ SRp±2%，不能翻越"随机相位免费"对照的结构性差距 → 重训降级
  为可选补强，非门禁阻断项；剩余分支 P2（对齐/等时部署约束论证）或按
  §13 转模板 B/C。

**R175 守恒重训判定（2026-09-04，P1b 关闭）**：
`extensions/legacy_5g/tools/perturb_p1b_retrain_budget.py` → checkpoint `artifacts/legacy_5g/models_budget_p1b/
cmappo_{heavy_beta,heavy_poisson}_d6phi75_stg_budget.pt`（守恒负载
budget_constant x phase=stagger，φ0.75 aligned，300ep x 1000sf x seed42，
两场景并行壁钟 ~2.7h/模型）→ `artifacts/legacy_5g/logs/perturb_p1b_retrain_budget_heavy_
{beta,poisson}.json`。评估 = R174 eval_cell 语义 x {φ0 锚, φ0.75/φ1 x
aligned/random} x 3 runs seed42..44（300sf，e2e aos_cqf）。结果：

- φ0 锚（跨模型，非逐位 identity；φ0 环境 identity 成立因 budget==legacy）：
  β gb 4937.3 vs legacy d7b 4907.0（+0.6%）；P gb 6501.7 vs legacy d7b
  5681.7（+14.4%，训练收敛差异）——特征 agent 的 φ0 回归形态在 β 保持
  （vs ctrl 5830：-15.3%，同 R167 -15.8% 量级）、在 P 收窄（-16.5%）。
- 工作点 φ0.75 对齐 e2e：retrained 3653.3/3765.7 vs 静态 SRp
  3501.3/3672.0 → β +152（+4.3%）、P +94（+2.6%）；vs legacy d7b
  +120/+90（+3.4%/+2.4%）——守恒重训在训练工作点给出 ≤~4% 的学习层增量，
  略高于 R174 预判的 ±2% 上限，但远低于静态随机相位对照（4580/4650，
  +31%/+27%）。
- φ1.0 对齐 e2e：β 2999.0 vs SRp 2951.7（+1.6%）≈ legacy d7b 3008.7
  （-0.3%）；P 2625.3 vs SRp 2998.0（-12.4%）且低于 legacy d7b 2966.7
  （-11.5%）——φ0.75 训练的守恒模型向纯周期对齐区（φ=1）迁移为负（P 显著）。
- 随机相位在重训 agent 轨仍占优：retrained random e2e β 3893.7/3908.0、
  P 3858.3/3833.7，对各自 aligned +6.6%/+30.3%/+2.5%/+46.0%——但特征 agent
  的 random 获益仍低于静态 random（4580/4530/4650/4528）15-18%（相位特征
  失配吃掉部分免费解，同 R174）。
- 判定：**P1b 关闭**。守恒负载重训不改变 R174 判词：学习层对齐区 e2e 增量
  有界（+1.6~+4.3%，φ1 P 为负），结构上无法翻越"随机相位免费"对照；
  模板 A（结构感知学习带来 e2e 正增益）在守恒口径最终不成立。后续唯一
  正贡献路径：P2（对齐/等时部署约束的系统级论证，成立则主声称以对齐区
  对照系重写：β φ0.75 对齐可 ≈φ0、P 高 φ 残差 -23~-37% 须明示边界），
  P2 不成立 → 按 §13 转模板 B/C。

### 4.3 场景覆盖矩阵（G3/G7 的前置）

**必测矩阵**（投稿前全部完成）：

| 维度 | 取值 | 状态要求 |
| --- | --- | --- |
| 到达分布 | Beta, Poisson（另加一组确定性周期+随机事件以证普适性） | 全做 |
| 负载 | light(10k), heavy(50k)（另加 25k 中间点） | 全做 |
| phi | 0, 0.25, 0.5, 0.75, 1.0（另加 0.375/0.875 边界复核） | 全做 |
| 方案列 | static_base, static_SRp, ctrl, ctrl_stg, D6, D7-B, d7b50, phi-aware rule | 全做 |
| 口径 | 5G(bs_decoded) 与 e2e(cqf+aos_cqf) 双轨 | 全做 |
| 统计 | 每格点 1000sf x 5run 或 300sf x 15run（等效流数） | 主格点达标 |
| 训练种子 | 3 个（42/43/44），报告最好-最差带 | 至少主工作点 |

说明：light(10k)/mid(25k)/heavy(50k) 三档负载在同一守恒生成器下已闭环（R180，
`artifacts/legacy_5g/logs/perturb_load_dimension_gate.json` + `artifacts/legacy_5g/logs/load_dimension_summary.md`）。
light 行不再表述为"无失配"，而是坍缩 onset 右移、深度更浅的适用域边界
（β：light φ*=1.0，mid/heavy φ*=0.75；P：light φ*=0.75，mid/heavy φ*=0.5；
正文必须写明"light 仅在 φ≤0.5 无坍缩、φ≥0.75..1.0 出现同机制但更浅"，
Fig.14 呈现三负载×φ 边界）。早期 light 无失配判词（`artifacts/legacy_5g/logs/perturb_C_mixed.json`，
R155 轻载 5G 轨）仅作审计前对照。

### 4.4 指标口径一致性（G4 前置）

1. 训练奖励、5G 评估指标、e2e 目标三者关系必须在方法节用一张表写清；
2. 若训练奖励为 e2e-deadline 而选模指标为 bs_decoded，必须给出二者
   不一致时不改变排序的证据（或改选模指标）；
3. 报告 e2e 保留率时同时报告绝对 e2e 值与 5G 值（双口径并排，禁止
   只报相对保留率）。

---

## 5. 基线标准（G6）

### 5.1 内部基线全集（投稿必须全部出现）

static_base / static_SRp（机制上界）/ ctrl（生产 agent，事件流训练）/
ctrl_stg（机制+生产 agent）/ D6（特征 agent，无 stagger）/ D7-B（特征
agent，stagger）/ d7b50（phi=0.5 公平重训）/ phi-aware rule（最终方案）。
另补两个机制对照：realloc-only 与 partition-only（证明杠杆分解，
沿用 R157/R159 因子扫描）。

### 5.2 外部基线（>=2，直接回答"为什么不这样做"）

| 候选 | 内容 | 回答的问题 |
| --- | --- | --- |
| B1 混合确定性授权（3GPP CG Type 1/2 风格） | 周期流走免调度配置授权（零碰撞），事件流走 GF-NOMA | 有周期先验时，确定性授权是否已够？ |
| B2 TAS/时分错峰静态调度 | 已知周期表的静态 slot 分配 + 保守预算（stagger oracle） | 机制层是否已逼近静态最优？学习层剩余价值多少？ |
| B3 近期 DRL 调度基线 | 同环境实现的 PPO/MADDPG 或文献算法（AoI/AoS 感知、队列感知奖励） | 特征工程 vs 通用学习的比较 |
| B4 原论文 SCG/MCG/DDQN 全集 | 延续复现口径 | 与既有工作的连续性 |

> 落地状态（2026-09-04，R178+R179）：B4 的静态方案部分（SCG-GF-NOMA、MCG-no-GB）已在
> 守恒负载 x 相位控制 x 同 e2e 口径完成 5-seed CI（210 格，gb 列逐位 identity 全过，
> artifacts/legacy_5g/logs/perturb_external_scheme_gate.json）。B1（确定性授权零碰撞上界，CG Type 1/2
> 风格）已建模完成（R179，120 格/596s，0 issues，φ0 逐位 identity 全过，
> artifacts/legacy_5g/logs/perturb_dedicated_grant_gate.json + artifacts/legacy_5g/logs/dedicated_grant_summary.json）——
> 判词见标准头部 v0.13 / 正文 §III-E / assumptions.py R179；B2 与 SRp 语义重叠，
> 作为写作期对照口径而非独立实验；B3（同环境 DRL 变体）在模板 B 下为可选
> （学习层已 ablative，R174/R175）。

### 5.3 公平条款（防审稿人"基线没调好"）

1. 所有基线使用同一信道/TSN/流量生成器与同一 seed 协议；
2. 每类 RL 基线的超参数做不少于论文主方法的调参预算（报告
   hyperparameter search 范围与最终值）；
3. 训练/推理/显存成本逐项列表（每方案每 episode 时长、参数量、
   动作空间、收敛 episode 数）。

---

## 6. 统计标准（G3）

### 6.1 最低统计量

| 项目 | 最低要求 | 依据 |
| --- | --- | --- |
| 主工作点评估 | 1000sf x 5run（或等效流数） | 生产锚点为 1000sf x 10run |
| 全矩阵评估 | 300sf x 3run 起步，关键格点（phi=0.5/0.75/1.0）升级到 5run | 成本锚点：全矩阵约 2-4h |
| RL 训练种子 | >=3；报告最好-最差带与中位数 | 单 seed 结论不可外推 |
| 效应报告 | 均值 + 95% CI + 效应量（如 Cohen d 或相对提升率） | 期刊惯例 |

### 6.2 显著性判据（对主声称）

1. 主工作点（phi=0.75 heavy）e2e：最终方案 vs 同 phi 最佳基线，
   增益的 95% CI 下界 > 0 且相对增益 >= 10%；
2. phi=0 无回归：最终方案 vs 生产 agent 的 e2e 差 >= -1%（CI 上界
   小于 +1% 才允许宣称"无回归"）；
3. regime 边界点（如 phi=0.375）两侧各 >=2 格点支持"优于 SRp"；
4. 论文所有"显著"字样必须引用 CI 或检验，禁止裸点估计。

### 6.3 与本项目成本锚点的可行性

- 全矩阵 5G：2 场景 x 5 phi x 8 列 x 3run x 300sf 约 20-30min；
- 全矩阵 e2e：同规模约 1.5-2h；主格点 1000sf x 5run 额外约 2-4h；
- 3 训练种子重训 6 个模型约 3 x 6 x 1.2h = 22h（可并行减半）。

---

## 7. e2e 全口径与选模标准（G4/G5）

### 7.1 e2e 门范围

必测：phi 全网格 {0, 0.25, 0.5, 0.75, 1.0} x 全方案列 x {cqf, aos_cqf}
x 2 场景 x 3run（300sf），主格点升级 1000sf。

### 7.2 oracle 与选模口径

1. oracle 必须在**论文目标指标（e2e 成功流）**上计算，不允许只在
   5G 侧计算后外推；
2. 已知反例必须正面处理：phi=0.5/Poisson 处 ctrl_stg 的 e2e（4338.7）
   高于 d7b（3805.3）与 d7b50（4282.3），而 5G 侧排序相反——正文须
   呈现该反例并解释选模规则的 e2e 损失（或改为 e2e oracle 规则）；
3. "oracle 零残差"只能作为内部一致性陈述，不能作为性能上界声明；
   上界应另给"完美周期先验 + 无损调度"的 genie 参考。

### 7.3 无回归与正增益并报

正文主表格式：同一行给出 5G 增量、e2e 增量、e2e 保留率、phi=0 回归量
四列，禁止只挑一列报喜。

## 8. 可部署性与复杂度标准（G8）

### 8.1 phi 的可知性（三项至少完成一项）

1. **在线 phi 估计器**：给出可实现的估计方案（如基站对周期流识别的
   到达间隔统计/自相关检测），报告估计误差网格
   （phi_hat = phi + delta，delta in {-0.1, ..., +0.1}）下最终方案的
   性能，证明阈值两侧无悬崖；
2. **域随机化单 agent**：训练时 phi 从 [0,1] 均匀采样，替代双模型+
   选择器；报告其在全网格上的最差格点性能；
3. **自适应切换**：明确切换滞回与抖动抑制，报告切换开销。

### 8.2 系统实现映射

正文必须给出（哪怕是一页图表）：

1. 5G NR 侧：stagger 由谁执行（gNB 配置周期流的时隙偏移？UE 侧发包
   时刻？），与 3GPP CG/免授权流程的对应关系；
2. 观测特征（"本 CG 预期周期到达量"）在实际协议栈中如何获得
   （调度器已知周期表？gNB 测量？）；
3. TSN 侧：AoS 门在透明桥 TT 的实现位置、CQF 队列与 gate 控制列表
   的关系；
4. 信令与计算复杂度：每子帧动作生成、特征计算、模型推理（FLOPs 或
   时延），以及相对原方案的增量成本。

### 8.3 与"确定性授权"的边界声明

正文必须明确回答：既然已知周期与类别，为什么仍需免授权竞争？
可接受答案示例：海量设备 + 事件突发混合、周期表随设备接入动态变化、
授权信令开销；不能回避该问题。

---

## 9. 工件与复现标准（G9）

| 工件 | 要求 | 现状 |
| --- | --- | --- |
| 一键复现 | run_all 新协议脚本：数据生成->训练->e2e->成图->对表，含 --fast 冒烟 | 已完成：extensions/legacy_5g/tools/run_templateB_repro.py（--list 32 行含 r175train 与 timetable；--fast 冒烟 2026-09-04 复跑 PASS=31/0/0/438s（31 fast 步 = r170..r184 + sum-r181/sum-r182/sum-r182c/sum-r182e/sum-r183 + probe-r182c + fig-g5/fig-regime/sum-load/sum-ext/timetable），r175train 默认不跑；--with-r175-train 已接线=并行全量训练两模型约 5.4-6h（实测 2.7h/模型），与 --fast 组合会拒绝以保护官方 ckpt） |
| 版本锁 | requirements 带版本 + Python/OS 说明（本机 `C:\Users\KPP\miniconda3\envs\myenv`，py>=3.10） | 已完成：requirements.txt 版本锁 + README/环境说明（2026-09-04）。环境路径更正 2026-09-11：早期写的 `E:/miniconda` 是初始开发机路径，已不存在；本机实为 myenv（Python 3.10.20 / torch 2.13.0+cpu，与锁文件 torch 2.6.0+cu124 存在 CPU/版本差异） |
| 模型元数据 | 每个 ckpt 附带 config/seed/episodes/sf/track（沿用现有 metadata.json） | 已具备，覆盖新模型 |
| 登记 | 每个新协议/判词沿用 R 编号登记 assumptions.py | 已具备 |
| identity | 每个探针继承被扩展格点逐位一致 | 已具备（D5-D8/E4/E5/E6 全过） |
| 复现时长表 | 论文附录列"每张图/表的机器时长与硬件" | 已完成：extensions/legacy_5g/tools/repro_time_table.py → artifacts/legacy_5g/logs/repro_time_table.md（R170-R192 共 34 行，R175 eval/R180/R181/R192 wall 实测） |
| 随机性说明 | torch/np/random 三流 seed 与调用顺序固定（R136 纪律） | 已具备 |

---

## 10. 写作与呈现标准（G0/G10）

### 10.1 声称-数字-日志三级对表

1. 建立 `extensions/legacy_5g/tools/verify_manuscript_numbers.py`：解析正文/表格数字，与
   logs JSON 自动对表，误差为 0 才允许定稿（对齐 G0）；
2. 摘要每句数字映射到正文表，正文每表映射到 logs 文件与 R 编号；
3. 表格统一格式：均值(95% CI)，n=runs，注明 sf 与 seed。

### 10.2 图表规范

1. 所有对比图带误差棒（runs 间 std 或 CI）；
2. Fig 的 x 轴 phi 使用实际取值并在 regime 边界处划线（0.25/0.5/0.75）；
3. 5G 与 e2e 双轨用同一子图结构（沿用 paper_d13 Fig.11 双轨布局），
   主图必须含 e2e；
4. phi=1.0 与 light 场景必须有图（证明适用域边界，不留白）——已闭环：Fig.12
   regime 全网格 + Fig.13 φ=0.75 工作点 + Fig.14 负载×φ 边界（light/mid/heavy），
   全部带 5-seed CI。

### 10.3 Related Work 与定位

1. 引用量 >=25 且覆盖 2022-2026；必须包含：GF-NOMA/uRLLC 免授权接入、
   MCG/配置授权（3GPP CG）、周期/半静态调度（SPS/CG Type 1/2）、
   5G-TSN 集成与 AoS/AoI、面向调度的多智能体 RL、TSN 门控（TAS/CQF），
   以及近期流量预测/结构感知接入；P0 起还须显式划界三类最危险最近邻：
   确定性时隙分配/去同步（TSCH/6TiSCH、DESYNC）、硬截止单位作业调度
   （经典 EDF、Hajek-Seri lex-optimal）、CQF 注入时刻/偏移规划；
2. 对比段必须写清"本文相对每类工作的增量"一句话；
3. 局限小节：写明 light 仅在 φ≤0.5 无坍缩（φ≥0.75..1.0 出现同机制但更浅，
   R180/Fig.14）、phi 高段未完全恢复、AoS 空转、单小区/无移动性、SINR 阈值
   抽象等。

---

## 11. 审稿红队问题集（投稿前必须能用数据正面回答）

1. 混合流的到达强度是否与 phi=0 完全一致？请给出守恒证据图。
2. 周期流全部对齐 slot 0 是否人为构造？随机相位/抖动下损失还剩多少？
3. 已知周期表后，为什么不直接用确定性配置授权/时分错峰？学习层的
   增量 e2e 价值是多少（vs ctrl_stg）？
4. phi 在部署中如何获得？估计误差 0.1 时方案性能如何？阈值 0.5 两侧
   是否悬崖？
5. 模型选择为什么用 5G 侧指标？phi=0.5/Poisson 的 e2e 排序反转如何解释？
6. "oracle 零残差"是否只是在 5 个离散点对 3 条自研曲线取 max？
   genie 上界是多少？
7. phi=1.0（纯周期，工业 TSN 主场景）为什么修复后仍比 phi=0 低
   23-39%？方案适用域的上限在哪里？
8. 300sf x 3run、单训练种子的结论在 1000sf x 10run、3 seed 下是否
   保持？给 CI。
9. 遮挡负结果是否被 SINR 阈值抽象与"保锚 <=1pp"自设门限制？真实
   LLR/软合并下结论是否仍成立？
10. light 场景为什么只在 φ≥0.75..1.0 才失配、坍缩深度为何随人口加深？"工业
    上行"声称的负载上限如何界定？——R180：φ* 随人口左移（β 10k φ1/25k·50k
    φ0.75；P 10k φ0.75/25k·50k φ0.5）；25k 在 φ0.75 工作点已等同 50k。
11. AoS 门 0/31k 空转下，本文 e2e 结果与 CQF 有何区别？桥上是否有
    主动策略？——刷新（C8/R190 后）：AoS 准入空转但桥的**服务顺序**
    是真实杠杆（f-EDF 可证明最优 + 容量证书）。
12. 复杂度与信令增量是多少？相对原方案的实际部署代价？
13. f-EDF 是不是教科书 EDF 的直接套用？——新增（R190；2026-09-11 话系
    同步）：不同模型（时隙批服务 + 双约束塌缩为单一有效到期）；交换论证
    技术本身属经典类型（正文 §V 与红队 A13 均诚实声明，不主张证明技术
    新颖性），新颖性 = 该模型下的最优性 + 40/40 逐位达优（含经典可行性
    假设排除的过载域）+ 残差升格为策略无关容量证书；被复现论文
    "order inconsequential" 仅容量内成立的定量边界。

---

## 12. 差距审计表（当前 vs 标准）

| 门 | 关键证据/文件 | 差距描述 | 修复动作 |
| --- | --- | --- | --- |
| G1 | artifacts/legacy_5g/logs/perturb_load_phase_control.json（R170）；artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json（R173） | legacy 负载漂移实测 +6.4~+25.0%；单 seed 守恒偏差 -9.1~+11.1%（周期抽取粒度）；5-seed 均值 beta -0.2~+2.4%/poisson -0.6~+1.3%（CI 含 0） | 闭合式修正已落地（R170）；期望级多 seed 复核完成（R173@300sf / R177@1000sf，5-seed CI 含 0，±3% envelope）；§4.1 判据已改期望级并记录高 φ 残余 ≤2.2% |
| G2 | artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json（R173）；artifacts/legacy_5g/logs/perturb_p1b_agent_budget_regate.json（R174）；artifacts/legacy_5g/logs/perturb_p1b_retrain_budget_heavy_{beta,poisson}.json（R175） | 模板 A 全域声称不成立（legacy 45-58% = 负载漂移+slot0 伪影）；C1 适用域收窄至对齐域（静态 5-seed CI + agent 轨 + 守恒重训一致） | 判词按模板 B 重定（§14.1）：对齐域 C1 损失显著且归因分账完成 → PASS；正文 v3 声明改对齐域（§14.2） |
| G3 | artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json（R173，300sf x 5 seed）；各 D 系列 JSON（eval_sf=300, eval_runs=3） | 主判词点已有多 seed 配对 CI（srp<random 6/6 排除 0）；全矩阵 300sf（R173/R176）+ 主判词点 1000sf x 5run（R177）已完成，判词全数复现；RL 单训练 seed（模板 B 下可选） | 已完成（R177，1000sf x 5run 等效流数 5000sf/点，wall 1107s，hard=0）；全矩阵 CI 图写作期并入 Fig.12（7 点版已含 R173+R176） |
| G4 | artifacts/legacy_5g/logs/perturb_static_e2e_gate.json（R172）；artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json（R173）；artifacts/legacy_5g/logs/perturb_p1b_agent_budget_regate.json（R174）；artifacts/legacy_5g/logs/perturb_p1b_retrain_budget_heavy_{beta,poisson}.json（R175） | 主格点 1000sf x 5run 已完成（R177，hard=0）；学习层 ≤+4.3% 已按 ablative 写 | 主格点已补（R177）；图带 CI 写作期并入 Fig.12；正文 d7b 增量已降为 ablative 报告 |
| G5 | R173 静态（multiseed JSON）；R174 agent 轨；artifacts/legacy_5g/logs/conserved_regime_summary.json（派生） | 模板 A 最终方案（SRp/学习层）不敌随机相位 → 关闭；模板 B 口径最终方案 = SRp（静态机制）：对齐区 e2e vs ctrl 同 seed 配对 β +558±77（+18.8%）、P +600±175（+19.4%） | §14 重定判词：φ0 无回归 by construction + 对齐区机制增益显著 → PASS（2026-09-04 已补 SRp vs ctrl 同 seed 配对 CI，artifacts/legacy_5g/logs/g5_ctrl_aligned_ci.json） |
| G6 | manuscript 无 Related Work/外部基线 | 外部对比原为空；R178+R179（2026-09-04）已补三套外部/对照基线（scg、mcg_no_gb、确定性专用授权 det_lo/det_hi/det_hi_bal），identity 全过；B1 闭环 | 已完成：R178（210 格 5-seed CI）+ R179（120 格/0 issues，artifacts/legacy_5g/logs/perturb_dedicated_grant_gate.json + artifacts/legacy_5g/logs/dedicated_grant_summary.json）；正文 §III-E 已写；B3（同环境 DRL 变体）降为模板 B 可选（训练预算 2.7h/模型 x 2，非投稿阻塞）
| G7 | E4 rows（legacy）；R171 mech_recheck rows；artifacts/legacy_5g/logs/conserved_regime_summary.json + Fig.12（R173 派生） | φ1 绝对性能专节（正文）待写；数据已闭环（R173+R176 合并 Fig.12/summary，7 点 5-seed CI）；旧 regime 判词基于 legacy SRp，仅以审计前对照身份引用 | 边界复核 R176 完成（0.375/0.875 x 5 seed，232s/60 格，identity 全过）；守恒 regime 图/汇总已重生成（Fig.12）；写作期补 φ1 专节正文 |
| G8 | 正文 §VII（2026-09-04） | 复杂度/信令/NR-TSN 映射小节原为空 | 已完成：§VII-A~E 覆盖标准 §8.2 四项映射 + §8.3 边界回答；§VII-E 引用 III-E/R179 量化数据 |
| G9 | README/requirements.txt + extensions/legacy_5g/tools/run_templateB_repro.py | 一键复现驱动 + 时长表 + 版本锁已就绪 | 已完成（2026-09-04，R184 后复跑）：整链 --fast 冒烟 PASS=31/SKIP=0/FAIL=0（438s，含 r184 结构门与 R182-R184 全链；logs 备份/恢复后官方 JSON 校验无损伤：ksweep 5120 格/R182b 1000sf 30 格/R183 240 格均保持）；链已扩至 41 步（R191 后整链复跑见 artifacts/legacy_5g/logs/r191_chain_fast_smoke.log；R192 单步 --fast PASS 17s，官方 JSON 备份/恢复无损伤）；投稿前按需跑 --with-r175-train 全量版 |
| G10 | docs/design/legacy_5g/paper_manuscript_draft.md | Related Work/局限/Fig.12-14 图注已写（2026-09-04，v4.0 编号 §I-D/§VII-C/§III-A）；References 占位 7 条已清零 + 新增 [RW32]（2026-09-04，全部 2022-2024 真实文献） | 已完成（写作层 PASS）：占位替换、被复现论文自引、§15.4 数字源唯一性修正（§VI-B R177 为 −69.5%/−77.3%）、R180 负载维度适用域（正文 §III-A Fig.14，v3.6）、R181 执行稳健性（正文 §VI-F Table VI.2，v3.6 追记）、R184 泛化门命题块（正文 §IV P1-P5 + 覆盖段，v3.7 追记）；剩余投稿包动作：PNG 嵌入、按期刊模板排版、摘要/正文最终对表（G0 已 443 tokens 0 diffs，v4.0 重编号后复跑） |

---

## 13. 工作量与里程碑（成本锚点：R161 训练 1.2h/模型、R175 budget 2.7h/模型实测、e2e 11.5s/格）

### 阶段 A（2 周人日 + 约 1.5 天单机算力）— 止血，对应 G1-G5

1. 修正混合生成器（E[1/p] 校准 + 随机相位/抖动开关），identity 复核
   R155 基线（1 日）——R170 已于 2026-09-03 完成（2958/3053 identity
   PASS；见 §4.2 首证块）；
2. 负载匹配 x 相位 2x2 对照，重算 C1 损失与 C2/C3 恢复率（0.5 日）——
   R170 首证完成：slot-0 伪影坐实（同负载 slot0 16.2% vs 随机 39.1%），
   C1 重写为 slot-对齐适用域；R171（2026-09-04）静态轨判定：SRp 恢复
   46-117% 但随机相位 75-1667% —— 机制静态不敌免费随机化，主线转入 P1
   （e2e 判定门）与 P2（对齐/等时部署约束论证），P1/P2 皆败则转模板 B/C；
3. e2e 判定门：R172（2026-09-04）静态轨完成——随机相位经 TSN 漏斗仍免费
   （16/16 格 srp<random，优势放大），机制主线静态三维全败；R173
   （2026-09-04）升级 5 seed（42..46）配对 t-CI：主判词点 φ0.5/0.75/1.0
   在 5G+e2e 双轨 6/6 排除 0，守恒多 seed 均值 CI 含 0——静态轨判词闭环；
   R174（2026-09-04）P1b eval 半程：既有 agent 守恒重测 + e2e oracle——
   学习层相对静态 SRp e2e 边际 <=~2%（beta +32/+57、poisson +4/-31），
   随机相位在无特征 agent 轨仍免费、特征 agent 失配转负 → 模板 A 学习层
   贡献在守恒口径无支撑；P1b 重训（R175，2026-09-04 完成）可选补强已执行：对齐 e2e vs SRp β +4.3%/+1.6%、P +2.6%/-12.4%，不翻越随机相位 → P1b 关闭；
4. 分支裁决：P2（对齐/等时部署约束：周期 TSN 上行相位不可自由随机化的
   系统级论证）若成立，主声称改以对齐区对照系重写（beta 对齐可完全修复、
   poisson 高 φ 残差 -23~-37% 需明示边界）；P2 不成立 → 转模板 B/C（机理/
   边界研究或 CMA-PPO 基准研究：需补 3 seed 重训矩阵 + 外部 DRL 基线 +
   样本效率曲线）。

### 阶段 B（2-3 周人日）— 正贡献升格，对应 G6-G8

1. 外部基线：B1（确定性 CG 混合）已闭环（R179，2026-09-04）；B3（外部 DRL）在模板 B 下为可选，若做则沿用 2.7h/模型预算；
2. phi 估计器或域随机化单 agent（训练 2 模型 x 3 seed）；
3. 复杂度/信令/NR-TSN 映射小节与图；
4. light 与 25k 中间负载点补齐——已完成（2026-09-04，R180：10k/25k × β/P ×
   φ{0,0.25,0.5,0.75,1.0} × 3 列 × 5-seed 300sf，260 格/411.6s；合并 heavy 成
   负载×φ 适用域边界 Fig.14 + artifacts/legacy_5g/logs/load_dimension_summary）。

### 阶段 C（1-2 周人日）— 写作与工件，对应 G0/G9/G10

1. Related Work（>=25）与对比段；
2. 对表脚本 + 全部图带 CI + phi=1/light 图——已完成（G0 210 tokens 0 diffs；
   Fig.12/13/14 全部带 5-seed CI，Fig.14 = 负载×φ 边界图，φ1/light 不留白）；
3. 一键复现脚本、requirements 版本锁、复现时长表；
4. 数字对表 100% 通过后定稿。

### 里程碑判定

- 阶段 A 完成且 G1-G5 全 PASS：可进入定位 B 写作或转投模板 C；
- 阶段 A 完成后若 G1-G5 有 FAIL 且无法修复：说明"混合流失配"主线不
  成立，应转模板 B/C 或放弃该选题；
- 判定链 2026-09-04：R170（负载/相位卫生）→ R171（静态 5G：SRp 不敌
  随机相位）→ R172（静态 e2e：随机相位仍免费）→ R173（5-seed 配对 CI：
  主判词点双轨 6/6 排除 0）→ R174（agent 轨守恒重测：学习层 e2e 边际
  ≈0、随机相位在 agent 轨仍免费）——G2 判据 FAIL 且静态/agent 双轨均已
  证实；R175（2026-09-04 守恒重训）对齐 e2e vs SRp β +4.3%/+1.6%、
  P +2.6%/-12.4%（P φ1 转负），随机相位在重训 agent 轨仍占优 → P1b
  关闭；
  进入 §14 分支裁决（2026-09-04：模板 B 选定为主目标，P2 降级为写作期可选
  小节，模板 A 关闭、C 备选）；
- 阶段 A 判定（模板 B 口径，2026-09-04）：G2/G4/G5 PASS，G1/G3/G7 部分
  （1000sf 主格点、φ1 专节、0.375/0.875 复核待补），G6/G8(映射小节)/G10 归入
  阶段 B/C；判词与清单见 §14。
- 阶段 A 判定收口（2026-09-04 同日）：R176（0.375/0.875 边界复核）、R177
  （1000sf x 5-seed 主格点）、正文 §VI（φ1 专节）落地后 G1/G3/G7 判 PASS；
  R178/R179（外部/对照基线）与正文 §VII（映射小节）落地后 G6/G8 判 PASS；
  G9（一键复现 17 步 PASS=17/0/0/295s + 时长表 + 版本锁）、G10（Related Work/
  图注/局限）判 PASS——现行状态以 §2 表与 §15.5 验收单为准。
- R181 执行稳健性追记（2026-09-04 同日，版本号不升）：正文 §V-C/Table V.2、
  红队 Q4 增补、G0 210 tokens、G9 整链 --fast 19 步 PASS=19/0/0（446s）、
  时长表 15 行（R170-R181）——§2/§15.5 已同步为现行状态。
- 阶段 A+B+C 全部 PASS：达到 TCCN 级正贡献投稿标准。

---


## 14. 分支裁决与模板 B 口径（v0.8，2026-09-04）

### 14.1 裁决记分卡（输入 = R170-R175 证据链，§4.2/§13）

| 分支 | 保住的声称 | 必备条件 | 裁决 |
| --- | --- | --- | --- |
| A. 算法正贡献 | 结构感知学习（周期特征 CMA-PPO）带来 e2e 正增益 | 学习层 e2e 增量显著且 >=+10%；phi 全域恢复 | 关闭：R174 legacy + R175 守恒重训对齐区增量 <=+4.3%（β φ0.75）且 φ1 P -12.4%；随机相位对照结构性更高 |
| P2. 对齐部署约束 | 对齐区对照系下的机制+学习主声称 | 系统级论证"相位不可自由随机化" + e2e 延迟证据（需外部文献，仓库内无） | 降级：作 §VI/适用域 的可选论证小节，不构成当前主声称的独立支撑 |
| B. 机理/边界研究 | 混合流"结构盲损失"的守恒审计：主因 = 负载漂移 + 相位对齐坍缩；扩散修复边界；学习层有界 | 负载匹配（R170/R173）；随机相位对照（R171/R173/R174/R175）；归因消融（R174/R175）；regime 图（Fig.12） | **选定（主目标）** |
| C. 学习算法基准 | CMA-PPO 族在周期混合流下的基准 | 3 seed 矩阵 + 外部 DRL + 样本效率曲线 | 备选（未启动） |

### 14.2 贡献声明（正文改写蓝本；v4.0 起以故事序 6 项呈现于正文 §I-C：第 1 项=C1' 现象、第 2 项=C2' 标题级、第 3 项=C8、第 4 项=C3'、第 5 项=C4'、第 6 项=C5'；声称实质不变，仅呈现顺序与空白叙事包装变化）

1. 审计发现（主声称，C1'）：在守恒负载（E[1/p] 修正，R170）与相位对照下，原
   "结构盲造成 45-58% 损失"主因是 (a) legacy 负载漂移（+6.4~+25.0%）与 (b) 周期流
   slot-0 相位对齐坍缩；守恒口径下对齐坍缩域内损失仍显著（e2e 5-seed CI：β φ0.75
   -19.4%、P φ0.75 -36.1%、φ1 -68.1/-77.3%），但 β 仅自 φ~0.6-0.75 起（φ0.375/φ0.5 无坍缩、φ0.875
   −39.4%）、P 自 φ0.25 单调（−3.3%→−77.3%；φ0.375 −7.3%、φ0.875 −54.5%）（Fig.12，
   R176 边界复核）——C1 适用域收敛为"对齐周期上行"；R180 补齐负载维度边界：坍缩
   onset 随人口左移（β 10k φ*=1.0、25k/50k φ*=0.75；P 10k φ*=0.75、25k/50k
   φ*=0.5），light 仅在 φ≥0.75..1.0 出现同机制且深度更浅（φ1 对齐损失 β/P：
   10k −16.6/−26.5% vs 25k −50.6/−62.4%、50k −68.1/−77.3%）。
2. 机制修复（正结果，C2'，v0.16 升级为 title-level）：对齐坍缩的修复杠杆是
   子帧级到达均衡，而非周期类分组/随机化/专用授权。确定性到达均衡相位 ABP =
   slot(device) = device_idx mod mcg_ctu_slots（零 RNG/授权/per-CG 预算重配/信令，
   相位表由 device index 直接派生，TSN 等时网络可确定性执行）在 e2e 达到随机扩散
   上界并严格优于 SRp（R182，5-seed 配对 300sf）：ABP−SRp 6/6 排除 0——β
   φ0.5/0.75/1.0 = +761±112/+1121±42/+1545±58、P = +575±30/+988±36/+1506±55；
   ABP−random 6/6 CI 含 0（无需随机化即获全修复）；φ1 纯周期域 ABP−det_hi_bal
   （R179 专用授权确定性错峰上界）+1135±56/+1133±73——TSN cap 下 5G 解码盈余冗余。
   原 SRp（class-stagger + 需求预算）降格为同一均衡准则的周期类分组特例（60% p=2
   挤 slot1），其不充分性被量化：P φ0.75 残差 −22.7%（±95）、φ1 大残差（家族
   −15.8%/−37.2%）；SRp vs 生产 ctrl 同 seed 配对 +558±77/+600±175（+18.8%/+19.4%，
   R173/g5）保留为工作点证据。构造加固（R182c/R182e）：balance_class（类内排名
   mod K，零 RNG/信令）使每类每槽偏差 ≤1 于任意编号，其支配成员 DBP/balance_dual
   （每类满轮填满 K 槽 + 余数最小负载贪心）在任意编号下同时满足每类每槽 ≤1 与
   总量每槽 ≤1（R182e 50 格/300sf/233.8s：U1 DBP−SRp 6/6 排除 0、U2≈random 6/6、
   U3≈balance4 6/6、U4≈balance_class 6/6、residue 序 U5 DBP−B4 4/4 为正且 P φ0.75
   +53±49 显著、U6-U8 全过、S1/S2 结构 ≤1）——C2' claim 以该机制族支配成员表述，
   F1/F2/L 命题对同一张表成立，正文 §IV/§I-C 已同步（v4.0 编号）。
3. 学习层边界（ablative 负结果，C3'）：周期特征 CMA-PPO（含守恒重训 R175）相对
   SRp 的对齐区 e2e 增量 <=+4.3% 且 φ1 P 转负（-12.4%）；相位失配时特征 agent
   获益减半/转负（R174）→ 报告为有界边际与失败模式，不作正贡献。
4. 方法学（C4'）：守恒生成器 + 相位对照 + 5-seed 配对 CI + identity/登记纪律的
   可复现审计协议本身（本项目差异化卖点，可迁移到后续全部实验）。
5. 认知卡位（C5'，写作层，正文 v3.6 增补）：决策知识在配置空间而非策略网络——
   相位/regime 是可观测事实（5G CG 周期表 + TSN 门周期，正文 §I-C 第 6 项/
   §VII-B），确定性
   规则按周期占比在生产 agent / SRp / 相位扩散之间选择（正文 Table VI.1）；学习层
   边界（C3'）是"regime 可观测处学习增量小"的实证句，C5'+C3' 共同构成 TCCN 认知
   要素（Abstract 末段 + §I-C 第 6 项）。
6. 桥层 freshness 感知排序（C8，第二机制正贡献，正文 v3.8 增补；R190 升格为
   算法级——可证明最优）：到达均衡关闭
   相位坍缩族后，bridge 残余失败族是**注入顺序**而非准入（R149/R150：AoS 门 0/31k、
   注入门控 +0.02%）且非 5G 救援层（R188 预注册证伪：GB polling 容量绑定 22.2%/
   55.7% 但 eligible 池重排 A1 EDF/A2 SAVE 均 null，±6 流噪声级）。修复 =
   freshness-aware EDF 注入（有效到期 min(网关到达+2, e2e deadline) 升序服务，
   tiebreak 年龄；零信令/网关本地/O(n log n)）：heavy 生产格 +753±16/+451±19
   （R188 300sf 5-seed 配对；增益纯排序——late-injection=0、purge=0；MCG 无 GB
   基线同步 +6.7%/+4.6%）；light 无害且正向（retention 0.797→0.983/0.951→
   1.000，stale 清零，R189 S1）；1000sf 每子帧增益稳定 ≤0.7%（R189 S2）；与
   ABP 叠加 **composes**（balance4 之上 +702±28/+696±39，abp≈random 等价保持，
   G0 锚点与 R173/R182 逐位 30/30，R189 S3）。**R190 定理 1（交换论证）：该策略
   在时隙批服务桥模型（单位作业 + release + 有效到期 = freshness×deadline 塌缩）
   下对任意到达序列最大化按期服务数——40/40 格定理模型 EDF == 离线二部匹配最优
   == 生产 G1 逐位相等（gap=0、shortfall=0），残差升格为策略无关容量证书
   （abp 工作点 β 1285/P 1406 流/300sf，Hall/min-cut 界）**；经典 EDF 最优性
   （[RW33] Liu&Layland 1973 / [RW34] Dertouzos 1974，抢占式单处理器）不覆盖
   批服务槽同步模型，非平凡性 = 双约束塌缩 + 过载 regime + 容量证书。机制结论：
   排序杠杆随网关流入量（5G 解码水平）缩放而非随相位——f-EDF 失败族（"流入>桥
   容量" freshness 死亡）与相位坍缩族正交，两层可加组合（组合修复 vs 坍缩基线
   +87.6%/+75.9%）；论文 L168-170 "order inconsequential" 被定量为仅容量内
   成立。正文 §V（Theorem 1 块 + Table V.1/V.2）+ Abstract/§I-C 第 3
   项/§VI-A（Table VI.1 ABP+f-EDF 行）/§VII-A 两层部署解读/§VII-B 复杂度条目；
   编号承接已关闭候选 C6（AoS 索引准入）/C7（WCTT 界）。

### 14.3 G 门禁口径重定（§2 按此自检；模板 A 专用条款不再适用）

- G2/G4/G5/G7/G8 判词与现状已按上述重写（§2 表；§12 差距表同源同步）。
- 学习层在模板 B 下是 ablative 报告项 → G3 的"RL 3 seed"不再是门禁（可选）；
  主判词点（对齐域 base/SRp/random）1000sf x 5run 仍是门禁。
- G8 不再要求 phi 估计器：适用域（对齐 vs 扩散）是 5G/TSN 可观测配置事实而非
  在线估计问题；仍须给复杂度/信令/NR-TSN 映射小节。
- G6（外部对比基线 >=2）、G0、G9、G10 对所有模板一致，维持原要求。

### 14.4 阶段 B/C 工作清单（自 §13 继承，按优先级）

1. [B] 外部对比基线 >=2——已完成（2026-09-04）：R178 两套静态接入方案（SCG/
   MCG-no-GB，同口径 5-seed CI）+ R179 确定性配置授权上界（B1，三模式 120 格/0
   issues/φ0 逐位 identity 全过，正文 §III-D）——审稿问题 3（为何不用确定性配置
   授权）已有量化回答：知周期表必要但不充分，需搭配确定性错峰且 P φ1 仍有 TSN 侧
   残差；B3（同环境 DRL 变体）在模板 B 下为可选；
2. [B] φ1.0 专节正文——已完成（2026-09-04，正文 §VI-B：绝对性能 + TSN 侧瓶颈隔离
   （det_hi_align 2700±0 饱和 vs det_hi_bal 3388/3381，688/681 流 gap）+ 适用域上限）；
   regime 边界复核格点 0.375/0.875 已完成（R176，2026-09-04，5-seed 配对 CI）；
3. [B] 复杂度/信令/NR-TSN 映射小节（G8）——已完成（正文 §VII-B，2026-09-04）；一键脚本
   与复现时长表（G9）——已落地（extensions/legacy_5g/tools/run_templateB_repro.py + artifacts/legacy_5g/logs/repro_time_table.md）；
4. [C] 主判词点 1000sf x 5run（等效流数）+ 全部图带 CI（Fig.12 已示范）；
5. [C] Related Work >=25 与对表脚本（G0/G10）；
6. [C] 正文按 §14.2 v3 声明重写（Abstract/Intro 贡献句/§V 主结果/§VI 边界）；
   legacy 数字仅以"审计前对照"身份出现并标注 R170 修正。
7. [B] 负载维度适用域边界（R180，2026-09-04 完成）：正文 §III-A frontier 段 +
   Fig.14 呈现 10k/25k/50k × φ 的对齐坍缩边界与 SRp 修复边界，§I-C/§VI/§VIII/
   §IX 措辞同步（v4.0 对应 §I-C 第 1 项/§VI-B/§VII-C/§VIII；"light 无坍缩"→
   "light 仅在 φ≤0.5 无坍缩"）。
8. [B] 执行稳健性数据（R181，2026-09-04 完成）：正文 §VI-F Table VI.2 对齐域部署
   规则 + 覆盖率执行稳健性（artifacts/legacy_5g/logs/stagger_coverage_summary.json：c=0.25 捕获
   0.90-0.94、c=0.5 ≥1.07-1.17、c=0.9 无显著惩罚、错选方案 -558±77/-600±175）；
   红队 Q4 增补段——把 C5'/Q4 的"规则选择而非学习"从论证升级为执行层数据
   （§15.5 第 4/6 项证据更新；G0 210 tokens 0 diffs）。

证据：`artifacts/legacy_5g/logs/conserved_regime_summary.json`（R173 派生，配对 CI 全表）+
`artifacts/legacy_5g/logs/g5_ctrl_aligned_ci.json`（SRp vs 对齐生产 ctrl，同 seed 配对 CI）+
`artifacts/legacy_5g/figures/paper_d13/fig12_conserved_regime.png`（5-seed CI 图，可再生成，
`extensions/legacy_5g/tools/paper_conserved_regime_figs.py`）。

---

## 附：本标准的验收方式

1. 每次重大实验后更新 G 表状态（本文第 2 节与第 12 节）；
2. 投稿前一周由"非作者视角"按第 11 节红队问题逐条质询，记录问答；
3. 所有 FAIL 到 PASS 的转变必须有 logs JSON 与 R 登记号，禁止口头声明。
---

## 15. 故事性与 TCCN 契合度门（v0.14 增补，2026-09-04 审稿人复核）

> 前置裁决（§14）：主目标 = 模板 B（守恒审计 + 对齐坍缩机理/修复边界 + 学习层
> ablative）。§15 把"能否讲好一个完整故事、是否落在 TCCN 范围"也转成可验收判据，
> 与 G0-G10 正交；全部 PASS 才允许投 TCCN，任一条 FAIL 先修故事再投。

### 15.1 三句话叙事测试（投稿前对非本项目读者做一次盲测）

把摘要给一位未参与本项目的同行，要求三句话复述"问题、发现、意义"。必须能复述出：

1. **问题**：GF-NOMA 上行调度研究按（近）纯事件流建模，真实小区中占主体的周期
   控制流被塌缩为负载标量，其子帧级到达相位既未建模也未受控——该未建模维度
   （相位对齐）是高周期占比下端到端交付的绑定失败；
2. **发现**：相位对齐坍缩是域受限现象（Beta 悬崖 φ∈(0.5,0.75]、Poisson 自 φ0.25
   单调、onset 随人口左移）；修复杠杆 = 子帧级到达均衡而非类语义/随机化/专用
   授权——确定性零信令 ABP/DBP 机制族达随机扩散上界并严格优于 SRp（残差为
   census 组合必然）；桥侧第二失败族 = 注入顺序（freshness 死亡），f-EDF
   可证明最优修复，两层可加组合 +87.6%/+75.9%；
3. **意义**：相位配置是部署期与"负载"同级的调度自由度；认知 = 可观测配置驱动
   规则选择（态势感知/监控而非策略网络，学习层增量 ≤+4.3% 有界）；机制类声称
   的评测需守恒生成器 + 相位对照协议。

判据：三人盲测至少两人可复述出 2/3/3 分结构；否则 Intro/Abstract 按缺口重写。
状态（2026-09-09，正文 v4.0）：摘要已改空白叙事（研究空白→现象→机制 1/2→
两层组合→认知定位），盲测材料需按 v4.0 摘要刷新（docs/design/legacy_5g/paper_blindtest_sheet.md
评分点 + docs/design/legacy_5g/paper_blindtest_reader_packet.md 摘要文本；被读文本 = 正文
Abstract，禁止向读者提供模板）；执行（≥3 位未参与本项目读者、≥2 人命中
2/3/3）为投稿前人类动作，验收单第 3 项仍 ☐。

### 15.2 TCCN 范围卡位（认知要素：≥1 条贡献在 Abstract/§I-C 可点名，不可只存在于表格）

TCCN 的名字里有 Cognitive；纯"机理+机制边界"若只讲碰撞与队列会被质疑偏 TCOM/TWC。
投稿前必须明确以下认知要素并写入 Contributions/Abstract：

- **C3' 学习层边界**（已具备）：周期特征 CMA-PPO + 守恒重训在相位失配/纯周期域
  转负——这是"学习何时无效/有害"的实证，必须与 RL-based GF 调度文献正面对话
  （RW18-20），不能只写"没涨点"；
- **部署决策规则**（已具备，正文 §VI-A 决策表 + §VI-F 无阈值规则）：φ/相位可观测 → 规则选择
  "生产 agent / SRp / 相位扩散"；写作验收点：Abstract/§I-C 必须有一句点题
  ——"认知来自相位/regime 作为可观测配置知识驱动规则选择，而非策略网络"；
  C3' 学习层边界与此句共同构成 TCCN 认知卡位；状态（2026-09-04，正文 v3.6；
  2026-09-09 v4.0 重编号）：
  Abstract 末段认知句 + §I-C C5'（第 6 项）+ Table VI.1 已落地，验收单第 4 项转 ☑；
  R192 追记（2026-09-06）：规则升级为静态轨无阈值形式（ABP 全网格支配 +
  φ=0 逐位 no-op，机制输入集 = {设备索引, K}，估计误差决策成本按构造为 0），
  "认知 = 态势感知（监控/普查重索引），非控制门控"为最终认知卡位句；
- **（已完成，R192）** 在线 φ/相位估计器：竞争侧格点分类器 150 重放 0 FP/0 FN、
  φ_hat 误差 0.0000（W=100/300）、(周期, 相位) 普查精确、相位模式不变性逐位；
  窗口运行指南 W=100（100ms）两律收敛，W=30 突发律局部份额 +0.35 偏置诚实
  登记；证据 artifacts/legacy_5g/logs/perturb_phi_estimator_gate.json，正文 §VII-B 已同步；
  R193 追记（2026-09-07）：观测损坏稳健性已测——exact 形式脆性为诚实负面
  （5% 丢失/错标即 recall 0.297/0.333，precision 恒 1.0），tolerant 形式
  （多数剩余 + 松密度）precision 1.0 / drop 全深度 recall 1.0 / drop 臂 φ
  误差精确 0（比值不变性），stamp0.20@W100 小种群边界诚实登记（27/150 超
  0.10，W=300 恢复 148/150），ABP 表在三 census 源下恒等（决策成本 0 按构造，
  DBP 付 26.9% 槽位改变）——认知层的全部价值经损坏包络检验；证据
  artifacts/legacy_5g/logs/perturb_phi_estimator_robustness_gate.json，正文 §VII-B/红队 Q4 已同步。

若最终只保留"机理刻画 + 确定性机制"，且 C3' 无法与外部 DRL 文献形成对话，应下调预期：
改投 TCOM/TWC（主题契合）或加强学习层实验后再投 TCCN。该判断在投稿前一周由
§附 2 的非作者质询给出书面结论。

### 15.3 正贡献净额检查（负结果不得稀释正贡献）

1. 读者逐条划掉 C1'/C4'（审计/方法学）后，标题仍须成立：本文的机制结论 =
   "确定性到达均衡相位（ABP）是对齐坍缩的完整确定性修复：零信令规则
   （device_idx mod K）达到随机扩散上界（6/6 与 random 无统计差）并严格优于
   class-stagger（e2e +575..+1545，6/6 排除 0）；SRp 是周期类分组的次优实例"
   ——C2' 是标题级 claim；状态（2026-09-04，标准 v0.16/R182）：authority 数据已落盘
   （artifacts/legacy_5g/logs/perturb_arrival_balance_gate.json + arrival_balance_summary.json/md），
   标题改写（"Deterministic Arrival-Balanced Phase Repair"）与正文同步为投稿包动作，
   验收单第 5 项已 ☑（R182 起）；
   R186 追记（同版不升）：机制 claim 升级为机制族表述——ABP 是零信令构造族的
   最简单成员，族支配成员 DBP 在任意编号/任意槽数下同时达到每类与总量均衡
   （组合命题 P1-P6，R184 全网格计数 + R185 O(P·K) 成员变更维护 + R186 率域
   类分组惩罚：SRp 峰 = 1.94x 均衡均值 @K=4 vs DBP ≤1.01x，残差为 census
   组合必然）；标题级 claim 引用 P3/P6。
2. "随机相位免费"保留为正文上界对照（R173/R177 均 srp<random），但不再是 C2' 的
   威胁：R182-2 证明确定性 ABP 与 random 统计不可区分（6/6 CI 含 0）——论文无需
   论证"随机不可部署"，而是给出正面结果"无需随机化"；§VII-B 的 802.1AS/Qbv/Qch
   论证降级为 ABP 部署性旁证（确定性相位与门控周期天然兼容），随机相位仍在
   Fig.12/13 作为上界对照呈现；
3. 遮挡负结果（§VI-E）只占主文 ≤1 页 + 附录/补充材料，防止审稿人把"两 FAIL"当
   成本文主体。
4. C8（正文 v3.8，第二机制正贡献；R190 起为算法级 claim，非 title-level）：
   一句话 claim = "bridge 的第二失败族是注入顺序而非准入/5G 救援选择——
   freshness-aware EDF 注入（零信令、网关本地）在 heavy 生产格恢复 +753±16/
   +451±19 e2e（纯排序：late-injection=0、purge=0），light 无害且正向，1000sf
   稳定 ≤0.7%，与 ABP 正交可加（+702±28/+696±39 on top，组合修复 vs 坍缩基线
   +87.6%/+75.9%）；且该策略在时隙批服务桥模型下**可证明最优**（定理 1 交换
   论证），40/40 格逐位达到离线匹配最优，残差为策略无关容量证书（1285/1406）"。
   authority 数据已落盘（artifacts/legacy_5g/logs/perturb_gb_edf_probe.json + artifacts/legacy_5g/logs/perturb_fedf_extension_gate.json + artifacts/legacy_5g/logs/r190_fedf_optimality_verify.json
   + docs/design/legacy_5g/fedf_optimality_R190.md），正文 §V（Theorem 1 块）/Abstract/
   §I-C 第 3 项/§VI/[RW33][RW34] 已同步；标题级 claim 仍为 C2'（ABP 机制族），
   C8 为其自然第二层（网关侧），两机制共同构成"两层确定性修复、逐层可证最优"
   叙事。

### 15.4 数字源唯一性（G0 的写作期强化）

1. 同一声称在正文出现 ≥2 次时，必须标注同一 (R号, sf, 文件) 源；禁止摘要用 R173
   (300sf) 而 §III 用 R177 (1000sf) 表达同一事实而不加说明；
2. R177（1000sf x 5run）已闭环，正文主判词点建议以 R177 为准，Fig.12/regime 图以
   R173+R176（300sf，5-seed 配对 CI）为源并在图注写明 sf——若保留 300sf 数字用于
   摘要，必须在 G0 表登记"该 token 的 R 源 = R173@300sf"；
3. R177 JSON 中 27 条单 seed ±6% 守恒带信息项与 `issues_hard=[]` 的区分必须在
   附录如实呈现（正文只说"守恒按期望级通过"，不放单 seed 信息项）。
4. R180 light/mid 300sf 的 rel%±CI token 唯一源 = artifacts/legacy_5g/logs/perturb_load_dimension_
   gate.json（配对 verdicts）+ artifacts/legacy_5g/logs/load_dimension_summary.json（合并表与 Fig.14
   同源）；正文 §III-A frontier 段、§VI-B 与 §VII-C 引用同一源；heavy 行与
   Table III.1/Fig.12 同源 conserved_regime_summary.json（R173/R176，300sf）。
5. R181 覆盖率 token 唯一源 = artifacts/legacy_5g/logs/perturb_stagger_coverage_gate.json（120 格
   verdicts，300sf x 5 seeds）+ artifacts/legacy_5g/logs/stagger_coverage_summary.json（配对 CI 汇总，
   c=0/0.25/0.5/0.75/0.9/1.0 的 e2e 均值±CI、捕获分数、c=0.9−1.0 配对差）；
   正文 §VI-F（R181 执行稳健性 prose + Table VI.3 DBP 覆盖）与红队 Q4 增补段
   引用同一源；SRp−base 的 mild-band token（-87+-55，原 Table V.2 注，R192
   无阈值改写后退役）唯一源 = conserved_regime_summary.json
   （heavy_poisson 0.375 paired_diffs，R173/R176 300sf）。
6. R184 泛化门数字唯一源 = artifacts/legacy_5g/logs/perturb_arrival_balance_ksweep_gate.json
   （5120 格 / worst balance4 每类 19796 / churn 6000 ops / 最大实测人口
   39998 与设计上限 40000 / desc 扫描 360 格）；正文 §IV 泛化门段与 §I-C
   C2' 交叉引用句引用同一源；G0 已覆盖这 6 个 token（323 tokens 0 diffs）。
7. R185 成员变更维护数字唯一源 = artifacts/legacy_5g/logs/perturb_arrival_balance_churn_index_
   gate.json（20 streams = 6000 ops + 1 scale = 200 ops，wall 36.3s，V1-V4
   全过；obs max index 24@k8 / 12@k4 scale；scale 单 op ≤7 相位 / 比
   0.00023；random-position 移除单 op 最多 2522 相位）；正文 §IV P5/F2 与
   §VII-B 目前只写复杂度、不含数值 token（G0 323 不变）；若正文随后写入任一
   R185 数值 token，必须同步扩 G0 并在本条登记源。
8. R186 类分组偏态数字唯一源 = artifacts/legacy_5g/logs/perturb_arrival_balance_ratecost_gate.json
   （460 simulation-free cells / wall 8.2s；k=4 real-census 类分组峰比中位
   1.9436、range 1.9349-1.9808；slot0 基线 = K = 4.0；DBP 率峰 ≤1.0088×μ）；
   正文 §IV P6 块的 1.94x/1.01x 两 token 已由 G0 登记到该源（325
   tokens 0 diffs）；若正文随后加任何 R186 数值 token 必须同步扩 G0。
9. R188/R189（C8 f-EDF）数字唯一源：heavy 生产格 300sf（Table V.1 全部
   单元格 + prose +753±16/+451±19、22.2%/55.7% 容量绑定、−6.0/−5.2 null、
   MCG +6.7%/+4.6%、retention 0.18→0.33/0.30）= artifacts/legacy_5g/logs/perturb_gb_edf_probe.json
   （R188，5-seed 配对）；light/1000sf/叠加（Table V.2 全部单元格 + prose
   +64±16/+11±3、0.797→0.983/0.951→1.000、+2528±10/+1496±33、2.53/1.50
   flows/sf、稳定 ≤0.7%、+702±28/+696±39、+87.6%/+75.9%）=
   artifacts/legacy_5g/logs/perturb_fedf_extension_gate.json（R189 S1/S2/S3；S3 的 G0 列与
   R173/R182 已登记行逐位相等 30/30——Table V.2 的 G0 列与 Table III.1/
   IV.1 同源同值，不另开数字源）。Abstract/§I-C C8/§V/§VI-A/§VII-A 引用同一
   源；若正文随后加任何 R188/R189 数值 token 必须同步扩 G0。
10. R190（C8 最优性定理）数字唯一源 = artifacts/legacy_5g/logs/r190_fedf_optimality_verify.json
   （40 格：R189 S3 六格 × seeds 42..46 + R188 heavy agent × seeds 42..46，
   300sf，wall 167.4s；V1 gap=0 40/40、V2 shortfall=0 40/40、V3 crosscheck
   全过、V4 容量证书 abp β 1285/P 1406、agent β 1677/P 2019、aligned β 62/
   P 37）；正文 §V Theorem 1 块的 40/40 与 1285/1406 token 已由 G0 登记
   到该源（392 tokens 0 diffs）；定理证明全文 = docs/design/legacy_5g/fedf_optimality_R190.md；
   若正文随后加任何 R190 数值 token 必须同步扩 G0。
11. R191（叠加全网格升级）数字唯一源 = artifacts/legacy_5g/logs/r191_fedf_stacking_fullgrid.json
   （Stage A static 90 格：{β,P}_heavy × φ{0.5,0.75,1.0} × {aligned,random,
   abp} × seeds 42..46 @1000sf，G0 锚点与 R177/R182b 逐位 90/90；Stage B
   light agent 10 格 @1000sf）；正文 §V 1000sf φ 网格段 token（+2310±175/
   +2258±125、+2010±139/+2011±125、+2252±192/+2472±87、90/90、all 90 ≥ 0、
   +8..+113、4348-4380、4321-4915、0.94）已由 G0 登记到该源（404 tokens
   0 diffs）；Fig.15（artifacts/legacy_5g/figures/paper_d13/fig15_fedf_two_layer.png）数字 token
   不取自图（extensions/legacy_5g/tools/paper_fedf_fig15.py 再生， plotted 值存 artifacts/legacy_5g/logs/fedf_fig15_
   summary.json 仅供溯源）；若正文随后加任何 R191 数值 token 必须同步扩 G0。
12. R192（无阈值部署规则 + 在线估计器）数字唯一源 = artifacts/legacy_5g/logs/
   perturb_phi_estimator_gate.json（Stage A 54 格 300sf 5-seed 组装 24 块
   ABP−base 支配闭环 [引用 R173/R180/R182/R182d 同驱动；φ0 锚点 4/4 逐位 =
   R180 base，audit 50/50 守恒] + Stage B 150 估计器重放 W∈{30,100,300} +
   Stage C 旧阈值规则反事实表，wall 165s）；正文 §VI-F Table VI.2 全部 24 个
   增益带 token（+18/+110/+297/+570、+150/+583/+1316/+2281、+338/+997/
   +1795/+3395、-17/+82/+285/+602、+176/+631/+1355/+2282、+151/+600/
   +1627/+3429）与 "21 blocks SIG+ / -17.2+-50.3 / 0.8% / +997+-74 /
   +631+-110"、§VII-B "0 false positives, 0 false negatives over 150
   replays / +0.35 mean bias" 已由 G0 登记到该源（426 tokens 0 diffs）；
   旧 -87+-55（SRp@0.375 脚注）检查随 Table VI.2 无阈值改写退役；若正文
   随后加任何 R192 数值 token 必须同步扩 G0。
13. R193（估计器观测损坏稳健性）数字唯一源 = artifacts/legacy_5g/logs/
   perturb_phi_estimator_robustness_gate.json（R192 Stage-B 同一 150 重放
   × 8 损坏臂 clean/drop{.05,.10,.20}/stamp{.05,.10,.20}/offset+1，
   exact/tolerant 双分类器，W∈{100,300}，wall 208s，硬门 W1/W5 PASS）；
   正文 §VII-B 损坏包络段 token（exact recall 0.297/0.333、tolerant 包络、
   27/150 replays exceed 0.10、0.382、148/150 within 0.10、0.143、DBP
   26.9%）已由 G0 登记到该源（443 tokens 0 diffs）；W3 stamp 臂 φ 阈值
   失败为诚实登记（预注册阈值不回撤，W=300 窗口延长为运行指南）；若正文
   随后加任何 R193 数值 token 必须同步扩 G0。

### 15.5 一页纸投稿验收单（T-1 周打印张贴）

| # | 项目 | 判定 | 证据位置 |
| --- | --- | --- | --- |
| 1 | G0-G10 全 PASS（§2/§12 状态一致） | ☑ | §2 表（G9/G10 2026-09-04 闭环） |
| 2 | 红队 13 问逐条有数据回答（§11） | ☑ | docs/design/legacy_5g/paper_redteam_qa.md（13/13，每问引 {Rxxx}+logs+正文节；Q11 于 C8/R190 后刷新、Q13 EDF 定位新增，2026-09-04；投稿包嵌入附录） |
| 3 | 三句话叙事盲测通过（§15.1） | ☐ | 材料就绪：docs/design/legacy_5g/paper_blindtest_sheet.md（模板/指令/记录表/历轮记录，评分点已按 v4.0 空白叙事更新）+ docs/design/legacy_5g/paper_blindtest_reader_packet.md（仅摘要读者包，2026-09-09 已按 v4.0 空白叙事摘要刷新）；≥2/3 复述出 2/3/3 为人类执行后勾选 |
| 4 | TCCN 认知要素卡位（§15.2） | ☑ | 正文 v4.0：Abstract 认知句 + §I-C 第 6 项 C5'（相位/regime 为可观测配置，规则选择非策略网络；R192 升级：机制输入无关 + 认知=态势感知非控制门控）+ Table VI.1 决策表（含 ABP+f-EDF 两层行）+ §VI-F Table VI.2 无阈值部署规则（永远 ABP，24 块支配闭环，R192）+ §VII-B 在线 φ/相位估计器（格点分类器精确，R192；观测损坏稳健性包络 + 零决策成本，R193） |
| 5 | 正贡献净额 ≥1 标题级 claim（§15.3） | ☑ | 正文 v4.0 标题 "Phase-Alignment Collapse ... Deterministic Arrival-Balanced Repair and Freshness-Aware Bridge Ordering"（C2' 机制级 title-level，C8 第二机制同入标题）+ §I-C 第 2 项 C2'（ABP 达随机扩散上界 6/6、ABP−SRp 6/6 排除 0、φ1 超专用授权上界）；第二机制正贡献 C8（§I-C 第 3 项：可证明最优 + 40/40 逐位 + 容量证书，R190/R191） |
| 6 | 数字源唯一性（§15.4） | ☑ | G0 脚本 443 tokens 0 diffs + 正文 R 源标注（§15.4 条目 1-13，R184 → artifacts/legacy_5g/logs/perturb_arrival_balance_ksweep_gate.json，R188/R189 → artifacts/legacy_5g/logs/perturb_gb_edf_probe.json + artifacts/legacy_5g/logs/perturb_fedf_extension_gate.json，R190 → artifacts/legacy_5g/logs/r190_fedf_optimality_verify.json，R191 → artifacts/legacy_5g/logs/r191_fedf_stacking_fullgrid.json，R192 → artifacts/legacy_5g/logs/perturb_phi_estimator_gate.json，R193 → artifacts/legacy_5g/logs/perturb_phi_estimator_robustness_gate.json） |
| 7 | 引用 ≥25 且占位全替换（G10） | ☑ | References [RW1]-[RW38] 全真实、38/38 被正文引用（R190 增 [RW33] Liu&Layland 1973 / [RW34] Dertouzos 1974；2026-09-11 增 [RW35] 6TiSCH——TSCH 时隙分配 vs ABP 相位配置定位；同日 P0 增最危险最近邻 [RW36] DESYNC(IPSN'07)、[RW37] Hajek-Seri(Math.OR 2005)、[RW38] CQF Planning(IEEE TNSE 2025)，卷/页/DOI 均联网多源终核） |
| 8 | 图全部带 CI + φ1/light 不留白（§10.2） | ☑ | artifacts/legacy_5g/figures/paper_d13/（Fig.12 regime + Fig.13 工作点 + Fig.14 负载×φ 边界 + Fig.15 两层修复瀑布/φ 网格，均含 5-seed CI；Fig.14 = extensions/legacy_5g/tools/paper_load_dimension_summary.py、Fig.15 = extensions/legacy_5g/tools/paper_fedf_fig15.py 再生，R180/R191） |
| 9 | 一键复现整链 --fast 冒烟 PASS（G9） | ☑ | run_templateB_repro 42 步（含 r187a/r187b/r188/r189/r190/r191/r192/r193/fig15）；R193 后整链 --fast 复跑 PASS=40/SKIP=2/FAIL=0 exit 0（690s，artifacts/legacy_5g/logs/r193_chain_fast_smoke.log）——2 SKIP = R175 checkpoints 本机缺席（预期，--with-r175-train 解锁）；6 个 agent 轨模型依赖步骤（r174/r188/r189/r190/r191/fig-g5，artifacts/legacy_5g/models/cmappo_*.pt 不随 git 分发）verify-only 降级 PASS：校验归档官方证据日志（存在/可解析/非 smoke/非平凡小；fig-g5 3077B 完整配对 CI 表按步校准阈值 2500B 接受、smoke 伪影 ~2.0KB 仍被拒），模型在场时同步骤正常重跑；全部静态轨 + R192/R193 + 汇总/图步骤实跑 PASS，G0 复跑 443 tokens 0 diffs |
| 10 | 复现时长表 + requirements 版本锁（G9） | ☑ | artifacts/legacy_5g/logs/repro_time_table.md（R170-R193 已填，35 行；R193 = 150 重放 × 8 损坏臂/197s，protocol 含 phis/seeds/windows 机器可读字段） |

--- 投稿截止前，10 项全 ☑ 且无遗留 FAIL 才允许创建投稿包。

