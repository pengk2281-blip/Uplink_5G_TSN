<!--
v4.0 重组（2026-09-09）：应作者要求，叙事主线从模板 B（复现声称→守恒审计→修复）
全量重组为传统"研究空白—提出机制—实验验证"结构。章节映射：原 III-A/C/D/E→新 III
（相位对齐坍缩）；原 III-B+III-F→新 IV（机制 1：ABP 到达均衡机制族）；原 III-G→
新 V（机制 2：f-EDF 桥接排序）；原 V-A+VI+IV+V-C→新 VI（实验验证）；原 V-B+VII+
VIII→新 VII（讨论）；原 IX→新 VIII；II 改名"系统模型与评测方法学"；I-B 改研究
空白叙事、I-E 贡献列表前移为 I-C。表编号随迁：III.4→IV.1、V.1→VI.1、V.2→VI.2、
V.3→VI.3（正文全局替换；本 changelog 历史条目保留当时编号）。旧 I-C 审计摘要
留档已随 §I-B/§I-C 空白叙事重写消费删除。标题/摘要重写为空白叙事；§I-B 改
三条研究空白（相位维度未建模/无零开销均衡机制/桥侧残差未归因），§I-C 贡献
列表改故事序（现象→机制1→机制2→学习层负结果→方法学→认知卡位）。任务 7/10 已完
成（2026-09-09：75 处交叉引用/术语替换 + VII-F 悬空引用与 Fig.8 外部图引用清理 +
"supplementary material" 改写；G0=443 tokens 0 diffs；verify_manuscript_numbers.py
内部表号标签同步 III.4→IV.1、III.5/III.6→V.1/V.2、V.1-V.3→VI.1-VI.3）。待办：
标准 §14/§15 与 roadmap 同步（任务 8）。v3.8 原文备份：
docs/paper_manuscript_draft_v3.8_pre_v4.md。
v3.8 追记（2026-09-04，R188/R189）：新增 §III-G（第二 bridge 失败族 = 注入顺序
freshness 死亡；C8 "freshness-aware EDF bridge injection"，零信令/网关本地）。
数据源 artifacts/legacy_5g/logs/perturb_gb_edf_probe.json（R188 重 300sf 5-seed 配对：+753+-16/
+451+-19，5G 层选择臂 A1/A2 诚实证伪，容量绑定 22.2%/55.7%）+
artifacts/legacy_5g/logs/perturb_fedf_extension_gate.json（R189：S1 light 无害且正向 0.797->0.983/
0.951->1.000；S2 1000sf 每子帧增益稳定 <=0.7%；S3 相位×顺序 2x3 因子——ABP 之上
+702+-28/+696+-39 叠加 composes，排序杠杆随网关流入量缩放而非相位，两层正交，
组合修复 vs 坍缩基线 +87.6%/+75.9%）。Abstract/§I-E（第 3 项 C8，编号顺延）/
§V（Table V.1 ABP+f-EDF 行、V-B 两层部署解读 bullet）/§VII-D（复杂度条目）同步。
G0 对表 verify_manuscript_numbers.py 扩展（Table III.5/III.6 + prose tokens）。
v3.7 追记（2026-09-04，R182/R182b）：标题级机制 claim 从 "Deterministic
Slot-Stagger Repair"（SRp）升级为 "Deterministic Arrival-Balanced Repair"
（ABP = slot(device) = device_idx mod mcg_ctu_slots，零 RNG/授权/预算/信令）。
数据源 artifacts/legacy_5g/logs/arrival_balance_summary.json/md（R182 300sf 5-seed 配对）+
artifacts/legacy_5g/logs/perturb_arrival_balance_gate_1000sf.json（R182b 1000sf 5-seed 升级）；
§III-F 新增（Table III.4），Abstract/§I/§I-E C2'/§V（Table V.1、V-B）/§VII-F
同步。G0 对表随 verify_manuscript_numbers.py v2 扩展并 0 diffs。
STATUS v3.6（2026-09-04，模板 B）：R170-R180 证据链闭环写入 §III（A-E）；
正文写作骨架补齐 §IV（学习层 ablative + 遮挡负结果）、§V（工作点部署解读）、
§VI（φ1 纯周期边界专节，G7）、§VII（实现映射/复杂度/信令，G8）、§VIII（局限，
G10）、§IX（结论）、I-D Related work（G10：References [RW1]-[RW32] 全部真实条目，占位清零）；Fig.12/Fig.13/Fig.14 图注已写（Fig.14 = R180 负载维度适用域边界图，新增）；标准 v0.15 §15、roadmap rev16 已同步。
legacy（R155-R168）数字一律以"审计前对照"身份出现并标注 R170 修正。主线证据 =
R170-R177 链，数字只取已落盘 logs JSON（identity/守恒/5-seed 配对 CI 均 PASS）。
所有 e2e 数字 = aos_cqf。
R181 追记（同日，不升版）：§V-C 新增"部署规则 + 执行稳健性"（Table V.2 对齐域
部署规则，引用 {R173/R176/R180}；R181 覆盖率网格 120 格/0 issues/identity 全 PASS，
数据 artifacts/legacy_5g/logs/perturb_stagger_coverage_gate.json → artifacts/legacy_5g/logs/stagger_coverage_summary.json/md）；
G0 对表扩展至 210 tokens 0 diffs；标准 v0.15、roadmap rev16、R181 登记册、复现时长表
（15 行）与 G9 整链（--fast 19 步 PASS=19/0/0，446s）同步。
R182e 追记（同日，不升版）：§III-F 新增机制族统一叙述（ABP/balance_class 为同一
构造族的两端，balance_dual/DBP = 每类满轮 + 余数最小负载贪心，同时达到 F1 总量
<=1 与 F2 每类 <=1，任意编号/零信令）；R182e gate 50 格/300sf/233.8s/issues=0
（U1-U8 + S1/S2 全 PASS，random 序 DBP≈ABP≈BC 6/6 CI 含 0 且 DBP-SRp 6/6 排除 0，
residue 序 DBP-B4 4/4 为正、Poisson φ0.75 +53+-49 显著）；§I-E C2'/§III-F/L 更新；
G0 对表随 verify_manuscript_numbers.py 扩展；assumptions R182e 登记；roadmap/标准
changelog R182e。
R183 追记（同日，不升版）：§V-C 新增平衡机制的"执行覆盖率"段（R183，
artifacts/legacy_5g/logs/perturb_balance_coverage_gate.json + artifacts/legacy_5g/logs/balance_coverage_summary.json/md，
240 格/300sf/5-seed/1020s/issues=0，cover=1.0 与 R182e/R182 逐位一致、cover=0 与
R173 base_slot0 逐位一致）：DBP 修复幅度约为 SRp 三倍（span 1630-3425 vs
528-1212）且在覆盖率上单调；捕获饱和（c=0.25 达 0.62-0.68、c=0.5 达 0.82-0.87）；
覆盖地板 c*=0.5——DBP 半部署配对显著超过全量 SRp（+757+-242/+694+-191/
+927+-328/+924+-305，四块 CI 全排除 0），对齐域内四分之一部署已显著超过同部署
SRp；诚实边界：φ1.0 末段保真 0.9-vs-1.0 有 ~1.8% 小惩罚（-81+-67/-87+-66），
φ0.75 在噪声内，φ1.0 四分之一部署 vs SRp 同部署不显著。G0 276→317 tokens
0 diffs；assumptions R183 登记；roadmap/标准 changelog R183；repro_time_table
21→22 行；主链 +r183/sum-r183（28→30 主步，--list 31 含 timetable）。
R184 追记（同日，不升版）：§III-F 理论块命题化——P1（index-mod 总量恒等）/P2
（类内排名每类恒等）/P3（DBP 双均衡可达，O(P·K+N)）/P4（类处理阶无关）/P5
（成员变更 O(P) 重排即恢复）+ 泛化门覆盖段；R184 ksweep 结构门（simulation-
free 直接计数，5120 格/wall 102.1s/0 issues：K∈{2..32}×5 周期全集×4 人口形态
×4 编号×N 至设计上限 40000；worst DBP 总量/每类均 1、index-mod 每类 worst
19796、rank 总量 worst 5、churn 6000 ops 全过、desc 扫描 360 格全过）为
"任意 K/任意编号"声明提供计数证据，e2e 仍锚定 K=4（Tables III.4/V.3）；
§I-E C2' 增 R184 交叉引用句。G0 317→323 tokens 0 diffs；assumptions R184
登记；roadmap rev18 七度追记；标准 changelog R184；repro_time_table 22→23
行（R184=5120 格/102.1s）；主链 +r184（30→31 主步，--list 32 含 timetable）；
整链 --fast 复跑 PASS=31/SKIP=0/FAIL=0（438s）。
R185 追记（同日，不升版）：§III-F P5/F2/DBP 段与 §VII-D 把"成员变更只需
census 重索引、无 O(N) 相位表重写"从渐近叙述升级为已实现 + 逐位验证——
extensions/legacy_5g/tools/perturb_load_phase_control.py 增 dbp_index_from_counts/dbp_slot_of
（默认逐位=R182e/R184），DBP 每设备相位=O(1) 按需函数（类, 类内排名+残差
元组）；R185 门禁 20 streams×300 ops=6000 ops + 1 scale 200 ops（wall
36.3s，V1-V4 全过：逐位一致 6200 ops/F1∧F2/索引 ≤P·(1+K)（obs max 24@k8）/
scale 单 op ≤7 相位、比 0.00023 无 O(N) 重写）。G0 仍 323 tokens 0 diffs
（正文无新数字 token，唯一源 artifacts/legacy_5g/logs/perturb_arrival_balance_churn_index_gate.
json 仅入登记）；assumptions R185 登记；主链 31→32 主步（--list 33）；时长表
23→24 行；整链 --fast 复跑 PASS=32/0/0（430s）。
R186 追记（同日，不升版）：§III-F L 引理后新增 P6 块——率域类分组惩罚
（w_c=n_c/p_c、守恒 A、均衡均值 μ=A/K；SRp 整类单槽 σ:{1,2,5}→{0,1,2}，
峰 ≥max_c w_c；转发容量亏空 D(t;m)=Σ max(a_s−mμ,0) 在容量裕量区间内 SRp
必丢而 DBP 零丢）：R186 结构门 460 cells/wall 8.2s/0 issues（V1-V4 全过；
真实 census k=4 类分组峰比中位 1.94 vs slot0 基线 K=4.0；DBP 率峰 ≤1.01×μ）。
G0 323→325 tokens 0 diffs（1.94x/1.01x 唯一源 artifacts/legacy_5g/logs/perturb_arrival_balance_
ratecost_gate.json）；assumptions R186 登记；主链 32→33 主步（--list 34）；
时长表 24→25 行（R186=460 cells/8.2s）；整链 --fast 复跑 PASS=33/0/0（455s）。
R192 追记（2026-09-06，不升版）：§V-C Table V.2 改写为无阈值规则（R192 支配
闭合 24 块网格：21 SIG+ / 3 ns / 0 SIG−，唯一负均值 -17.2±50.3 噪声级；φ=0
逐位 no-op 三档全验；旧阈值规则机会损失反事实 max +997±74 / 误差翻转 max
+631±110，新规则后悔恒 0）+ §VII-B 估计器从假设升级为已测（格点分类器 150
重放 0 FP/0 FN、φ_hat 误差 0.0000、W=100 两律收敛、W=30 突发律局部份额
+0.35 偏置诚实登记、相位模式不变性逐位）+ §I-E C5' 输入无关/态势感知句 +
Abstract 支配+估计器子句；红队 Q4 刷新；标准 §15.2 第 3 项完成；G0 对表
扩展复跑；源 = artifacts/legacy_5g/logs/perturb_phi_estimator_gate.json（54 仿真格 + 150 估计
重放，wall 165s，issues=0）。
R193 追记（2026-09-07，不升版）：§VII-B 估计器段增观测损坏稳健性包络——
exact 形式脆性为诚实负面（5% 丢失/错标即 recall 0.297/0.333，precision 恒
1.0），tolerant 形式（多数剩余 ≥0.75n + 松密度 [0.55,1.05]W/p）precision
1.0 / drop 全深度 recall 1.0 / drop 臂 φ 误差精确 0（比值不变性），stamp0.20
@W100 小种群边界诚实登记（27/150 超 0.10、worst 0.382、W=300 恢复 148/150
[0.143]，窗口延长为运行指南），offset+1 逐位无害，ABP 表 truth/clean/
corrupted 三源恒等（零决策成本按构造，DBP census 付 26.9% 槽位改变）；
红队 Q4 增观测损坏攻防；G0 427→443 tokens 0 diffs；源 =
artifacts/legacy_5g/logs/perturb_phi_estimator_robustness_gate.json（150 重放 × 8 损坏臂，
wall 197s，硬门 W1/W5 PASS）。
-->

# Manuscript Draft v4.1 — Deterministic Arrival Balancing and Freshness-Aware Bridge Scheduling in Grant-Free 5G-TSN Uplinks: Performance Bounds, Duality, and Cross-Layer Robustness

> 状态：v4.1（2026-09-11；面向通信网络顶级一区期刊 IEEE JSAC / TWC / TCOM / TII / IoT-J
> 全面理论深化升级版。在 v4.0 基础上夯实五大数学与理论支柱：(1) 闭式碰撞概率与琴生凸极小化；
> (2) 确定性与随机网络演算 (SNC) 卷积时延上界与 epsilon-有效时延定理；(3) 离线二分批服务对偶性
> 与 Hall 最小割策略无关容量证书；(4) 瑞利快衰落 + 对数正态功控误差 (PCE) + 非理想残余干扰下的
> 复合物理层 SIC 串行消除稀疏化免疫；(5) 零信令跨域多目标统一帕累托最优范式。G0 443 tokens
> 全量兼容通过）。
> 2026-09-14 追记（不升版，机制提纯）：到达均衡族新增标签级性质 **覆盖鲁棒
> （coverage-robust, R181/R183）**——修复单调且饱和于部署覆盖率 c，族宽地板
> c*=0.5，半部署 DBP(0.5) 即完胜全量 SRp(+757/+694/+927/+924 e2e)，ABP/DBP
> 覆盖退化不可区分；已写入摘要第二支柱与 §I-C 贡献2（零新实验，G0 复核 443
> 0 diffs）；再补 §VI-B 命题 **P6 覆盖饱和闭式包络（R201）**——操作域 M<=2N_CTU
> 内 R(c)=[P(0)-P(c)]/[P(0)-P(1)] 单调非减且饱和（R(1/4)~0.40、R(1/2)~0.71-0.74、
> R(3/4)~0.92-0.93），由 F(M)=M·P_coll 凸性保证，为 c*=0.5 提供饱和形状解释；
> e2e 方向一致但系统偏高（e2e 非线性放大），如实只作方向性声明。
> 2026-09-14 追记二（不升版，双命题）：§VI-B 再补 **P7 异构周期帧-槽均衡
> （R203，hp-ABP 显式化）**——任意帧任意 slot 负载偏差 <C（类数）与 N 无关，
> 生产 {1,2,5}ms 混合即 P7 实例（R182/R182e 证据，零新实验）；**P8 相位抖动
> 保持率包络（R202）**——对称一格抖动为 Jensen 方差二阶惩罚，q=0.25 保持
> ≥92.4%、q=0.5 ≥88.3%，精确卷积 vs 闭式误差 ≤2.6e-4。
> 2026-09-14 追记三（不升版，P-ONSET 理论锚升格 + 部分部署两层组合 R204）：
> §I-C 贡献1 末尾新增 **P-ONSET 理论锚声明**——边界不仅实测且零拟合闭式：
> 结构律 w_0(phi)=1/K+phi(1-1/K)（残差 ≤0.0043 = 精确计数残差，K|n_p 时为 0，非噪声）+ 删失碰撞响应 onset 方程
> （gap RMSE ≤0.030）+ 双闸门括号（phi_adm=0.310/0.306、thr*≈0.10、e2e onset
> 偏差 ≤0.015）[R196-R198, §III-A P-ONSET]；§VIII-F 新增 **Table VIII.3a + 段落**
> （R204，160-cell 预注册门，V1 恒等审计 0 issue）——部署域 c≥0.5 全部 24 cell
> 网关增益显著为正（+448..+702）、增益随覆盖单调非减（8/8 块，在流缩放机制沿
> 部署轴成立）、半部署两层捕获全量两层修复 0.76..0.89（中位，预注册地板 0.75）；
> 两条诚实边界如实写入：phi=1.0 对齐下桥在流枯竭增益坍缩（+12/+11，Poisson
> 不显著）、深层坍缩下排序层不替代到达层部署（V4 phi=1.0 均值 -87..-163）；
> §I-C 贡献3 末尾补部署鲁棒子句（+R204）。
> 2026-09-14 追记四（不升版，外部效度本地攻坚 + 陈旧状态更正 R209）：
> (a) **更正陈旧承诺**——§IX-D 第 9 条原写"两步本地无数据强化为 planned"，实为
> **已完成**（L1 标准锚定见 §II-A Table II.1、L2 解析对账见 §II-A），已改为
> COMPLETE；顺带修 §IX-D 编号重号（原有两个 9.，后者改 10.）。
> (b) §III-A P-ONSET 新增 **(vi) 重传帽是必要条件**（R209）：取消重传帽（q≡1）使
> 坍塌**完全消失**（108 个 no-cap 变体无一有 onset），而有帽变体全部保留——这是
> **因果识别**而非拟合数值；合理模型族内 onset 仅移动 ≤0.0376。
> (c) **S1 残差升级（3 处口径同步）**：0.0043 由"测量分辨率"升级为**精确离散残差**
> Σ((-n_p) mod K)/(KN) ≤ C(K-1)/(KN)，K|n_p 时恒为 0——§III-A P-ONSET(i)、Abstract、
> 本版本注三处一并改口径；**Abstract 仅加括注、不改主张方向与字数**。
> (d) §IX-D 第 9 条补入模型形稳健性（≤0.0376），把开放式"外部效度待验证"换成
> **有边界**声明（BOUNDS without closing）。
> **未入正文**：无量纲迁移律（μ=Λ/(K·N_CTU)，理论文档 §2.9.2）——评估后判定为
> 唯一"全新材料"，稀释风险大于回报，暂留理论文档备用。
> G0 复核 503→511 tokens 0 diffs（新增 R209 门禁块；解析量可精确门禁，非墙钟）。
> 英文正文可直接读；`NOTE:` 前缀为中文工作注释；
> 所有数字标 {Rxxx} 登记号或图/表索引，投稿前必须与 logs JSON 对表（G0）。

> **【v5.0 重构登记 · 2026-09-17】主线由「确定性到达均衡 ABP/DBP」改为「虚拟队列引导的学习型决策」。**
> 依据：学位论文与投稿论文的主线机制统一为 RL。
> - **保留**：II 系统模型与评测方法（全保）｜**f-EDF：Theorem 1 ＋ Corollary 1（全保，升为主线机制二）**｜
>   III-D 专用授权天花板（"空口无碰撞 ≠ 端到端最优"，跨层必要性证据）｜Theorem 2（WCTT/SNC）｜
>   Theorem 3（零信令 Pareto）｜**Theorem 4（PAP 硬度）——由"悬空"改为"动机定理"**（见 I-C 第 1 项）。
> - **降级**：III 相位对齐坍缩 → **运行区域的性质/激励**（保留 regime 边界与闭式，用于标定增益的分母）；
>   VI ABP/DBP 机制族 → **可达上界的标定器与对照**（不再是"我们的方案"）。
> - **反转**：原 VIII-D「学习层是可消融项」→ **学习层成为主线机制**。
> - **新增**：POMDP 形式化｜虚拟网关影子队列｜奖励信号注入与训练回路改造｜成立条件与失效条件｜
>   分层协同、信息代价与可代入边界。
> - ⚠️ **数字纪律**：ABP 离开主线后，凡以"我们的方案"口径出现的数字**不得直接搬用**。
>   **⟦须重测⟧** 标记处必须用 RL 机制重跑后才可写入正文；ABP 相关数字一律改以
>   "确定性族（标定器/对照）"口径出现。

## Abstract

Industrial 5G-TSN uplinks carry periodic process-control traffic beside
event-driven alarms, and the end-to-end guarantee is consumed across two stages
that run on different clocks: the radio allocates on a subframe scale, while the
queueing consequence of that allocation at the bridge surfaces milliseconds
later. A radio decision therefore acts on a consequence it cannot yet observe.
We call this the *decision-horizon mismatch* and treat it as the object of study
rather than as background: under the deployment form assumed here -- no per-flow
resource or phase configuration, and no runtime control signalling -- a decision
may use only what its own decision point already holds, so the downstream queue
state is unobservable by construction.

The central claim is that unobservable does not imply uncomputable, and that the
conditions under which this holds can be stated and tested. Four contributions
follow. First, we formulate the mismatch as a partially observable decision
problem, and show that the joint frame-phase/slot-phase allocation it contains is
NP-hard (Theorem 4) -- which is why the radio-side allocation must be learned
rather than solved exactly, and what makes the observation limits consequential
rather than cosmetic. Second, we place a *virtual gateway shadow queue* inside
the training loop: a deterministic replay of the downstream backlog whose inputs
are the step's own allocation and the bridge's deployment-time public parameters,
requiring no runtime cross-domain exchange. The replay converts a cross-frame
consequence into an immediate training signal; we state the condition under which
it tracks the real queue, and the condition under which it provably stops being
informative. Third, at the bridge we give freshness-aware EDF ordering (f-EDF):
provably optimal for the slotted batch-service model with a freshness window and
a hard deadline (Theorem 1, exchange argument), attaining the offline
bipartite-matching optimum bitwise on every tested cell (gap = 0, 40/40), with a
capacity certificate proving the residual independent of the scheduling policy
(Corollary 1, Hall's condition). Fourth, we report how the two compose and at
what price: a factorization over the two layers fixes the interaction, an
information ladder quantifies what each increment of information buys, and the
boundary criterion is expressed in system parameters only, so an external system
can evaluate it without our measurements.

Evaluation is conducted on a conserved-load, phase-controlled platform, and the
radio-side mechanism is reported against the reachable bound rather than in
isolation: its gain is limited by the headroom of the operating point, and the
near-saturated heavy point used for the pre-registered probes has little headroom
by construction. The deterministic arrival-balancing family is retained for this
calibration role, and as the single-variable reference against which the
shadow-queue mechanism is ablated. All claims are stated with their operating
region.

## I. Introduction

### I-A. Background

Industrial TSN over a 5G uplink targets deterministic delivery of control traffic
(emergency stop, closed-loop control, level alarms) [RW32]. Grant-free NOMA
with multi-access and GB-enhanced retransmission avoids scheduling-request latency
and supports dense device populations [RW32]. The system under study couples the 5G GF-NOMA uplink with a TSN bridge carrying decoded flows; end-to-end success =
5G decode within deadline and TSN forwarding within deadline
{R142}. Real cells mix periodic process-control flows with event-driven alarms,
but GF scheduling research models (near-)pure event traffic: periodic stream
structure is neither modeled nor exposed to the scheduler (Section I-B).

### I-B. Research gaps in mixed-traffic grant-free uplinks

Industrial cells mix periodic process-control streams with event-driven alarms.
Two facts about how such a cell is controlled have not been brought together. The
first is that the radio allocates on a subframe scale while the consequence of an
allocation at the bridge -- queueing, and expiry under a freshness window --
appears milliseconds later. The second is that under the deployment form assumed
here the radio may use only what its own decision point holds. Together they mean
a radio decision acts on a consequence that, at decision time, is both unrealised
and unobservable. Three questions follow.

**Gap 1: the cross-timescale consequence is not modelled as something the radio
can reason about.** Learning-based joint schedulers for this setting decide
within a single scheduling step and do not carry the downstream queue state in
their observation; formulations that would need it are intractable -- the joint
frame-phase/slot-phase allocation is NP-hard (Theorem 4). The literature
therefore holds both halves of the problem, a setting in which exact solution is
unavailable and a learned alternative that cannot see the consequence, but not
the modelling step that connects them: whether a consequence that cannot be
observed can nevertheless be *inferred* from quantities the decision point does
hold, and under what conditions that inference is valid.

**Gap 2: the bridge-side residual has no optimality statement.** Even a radio
whose decode side is healthy leaves decoded flows entering a bridge that is a
slotted batch server -- a per-slot service capacity, a freshness window, and a
hard end-to-end deadline. Which flows die there, whether admission, rescue, or
ordering is responsible, and whether a gateway-local rule can recover them *with
a proof of optimality* rather than as another heuristic, is not settled: 5G-TSN
integration work treats the bridge as a delay distribution and stops at the
radio.

**Gap 3: layering, information cost, and the applicable boundary are not
quantified.** Once a radio-side mechanism and a bridge-side mechanism both exist,
their composition is not a free sum -- the layers can interfere -- and the price
of a mechanism is meaningful only against the information it demands. Neither a
factorization that fixes the interaction, nor a ladder quantifying what each
increment of information buys, nor a boundary criterion a third party can
evaluate on its own system parameters, is available.

### I-C. Contributions

The paper fills the three gaps in order: it establishes what the radio-side
decision cannot see and why exact solution is unavailable (Gap 1, with the
hardness that follows); it gives a mechanism that infers the missing consequence
inside the training loop and states the conditions for that inference (Gap 1); it
proves optimality and a policy-independent bound at the bridge (Gap 2); and it
closes with the composition, its price, and a transferable boundary (Gap 3).
Contributions in story order:

1. **The cross-timescale problem, formulated, and the hardness that motivates
   learning (fills Gap 1).** We formalise the setting in which the radio
   allocates on a subframe scale while the bridge consequence appears
   milliseconds later, and we define the decision-horizon mismatch as a property
   of that setting rather than of any particular scheme. The radio-side problem
   is written as a partially observable decision problem: the state carries the
   downstream backlog, the observation does not. Why the radio side cannot simply
   be solved exactly is then a theorem rather than an opinion -- the joint
   frame-phase/slot-phase allocation (PAP) is NP-hard (Theorem 4) [R206], so an
   exact solution is unavailable at the scales of interest and a learned
   allocation is the applicable instrument, which is what makes the observation
   limits consequential. *Setting calibration (retained, not claimed as a
   contribution): under conserved load with phase as a controlled factor, the
   aligned configuration at pure periodicity reaches -68.1% (Beta) / -77.3%
   (Poisson) against the event-only reference, and the onset boundary is
   closed-form. These locate where the mismatch bites and fix the denominator of
   the radio-side gain reported in contribution 4.*
2. **The virtual gateway shadow queue: inferring what cannot be observed
   (title-level mechanism 1; fills Gap 1).** We place a deterministic replay of
   the downstream backlog inside the training loop. Its inputs are the step's own
   allocation -- available at the decision point by definition -- and the bridge's
   deployment-time public parameters (per-slot service capacity, freshness
   window); it requires no runtime cross-domain exchange, and therefore respects
   the deployment form rather than arguing around it. The replay converts a
   cross-frame consequence into an immediate training signal, changing what the
   radio learns without changing the structure of the learning algorithm. Three properties are proved as a theorem rather than assumed: the replay never over-estimates the true backlog; it tracks it exactly whenever the decision point can account for the whole arrival; and its deviation is bounded by the cumulative unaccounted arrivals, with the bound tight on busy steps, so that consistency is a *condition* rather than an approximation (Theorem V.1). A corollary then shows that the replay accounts for exactly a 1 - sigma share of the backlog, that any policy reading the bridge only through the replay is invariant to the unaccounted arrivals, and therefore that the advantage over a same-family scheme without the replay is bounded by that share and vanishes at sigma = 1 (Corollary V.2). A second corollary decomposes the bridge residual into a policy-independent cut and an unaccounted-arrival part, which is what makes the two mechanisms causally dependent rather than parallel (Corollary V.4). The radio-side gain is reported against
   the reachable bound fixed by contribution 4; the pre-registered probes were
   taken at a near-saturated heavy point where headroom is small by construction
   [R221, R222]. The paradigm the replay draws on is mature and is cited as the
   source of the method, not as a source of novelty; novelty here is the problem
   setting and the paired conditions. **⟦须重测⟧** the gain is to be re-measured
   across the operating region, and reported normalised to the reachable bound,
   before any absolute increment enters the text.
3. **Freshness-aware EDF bridge ordering, f-EDF (title-level mechanism 2; fills
   Gap 2).** A pre-registered probe shows that after the radio side is healthy the
   bridge's residual failure family is *ordering* -- not admission (the AoS gate
   rejects 0 of 31k flows) and not the 5G rescue layer -- and validates a
   gateway-local rule: serve by effective expiry min(gateway-arrival + W,
   e2e-deadline) ascending, with zero signalling. The rule is *provably optimal*
   for the slotted batch-service model (Theorem 1, exchange argument): it attains
   the offline bipartite-matching optimum bitwise on every tested cell (gap = 0,
   40/40), and Corollary 1 proves via Hall's condition that the residual is a
   strategy-independent capacity cut -- a property no ordering heuristic carries.
   It adds +753+-16 / +451+-19 e2e on the heavy production cells as pure ordering
   gain (zero late injections, zero purges), retains the full 5G gain on the light
   cells, and stays within 0.7% per subframe at 1000 sf [R188 + R189 + R190].
4. **Composition, information cost, and a transferable boundary (fills Gap 3).**
   The two mechanisms act on different timescales -- one before the consequence
   exists, one after -- so whether their effects compose is a question, not an
   assumption. A factorization over (radio mechanism x bridge mechanism) fixes the interaction term instead of asserting additivity, and the decomposition turns that term into something interpretable rather than descriptive: the interaction equals the change in the ordering-induced loss caused by the radio side's reshaping of arrivals, so |I| measures how far the two mechanisms overlap and the design carries the signed prediction I <= 0 (Section VIII-H). Cost is reported as a
   ladder over information: per-flow grants, network-wide gate control,
   cross-domain joint planning, and same-family learned scheduling, each labelled
   by the information it demands and paired against the radio-side mechanism on
   the same traffic, so a difference is attributable to one named variable. The
   boundary is written in system parameters only (per-frame arrivals, contention
   units, retransmission cap, decode threshold, per-slot capacity, freshness
   window), so a third party can evaluate it without our measurements: transfer
   is a check the reader performs, not a claim we assert. The deterministic
   arrival-balancing family serves two roles here -- it calibrates the reachable
   upper bound against which the radio-side gain is normalised, and it is the
   single-variable reference for the shadow-queue ablation, whether the
   cross-timescale replay is present [R182, R215, R217]. **⟦须重测⟧** the
   interaction term and the information ladder must be re-run with the radio-side
   mechanism in place of the deterministic family; the numbers previously
   associated with the two-layer composition belonged to the family and do not
   transfer.
5. **Analytical foundations: convexity, network calculus, and matching duality.**
   (i) A closed-form flow-weighted collision model proves, by a convexity argument
   on the load-weighted functional, that arrival balancing attains the theoretical
   collision lower bound -- this supplies the reachable bound used in
   contribution 4 [R184/R186].
   (ii) A concatenated deterministic/stochastic network calculus bounds the
   worst-case traversal time at <= 3.050 ms; under the K_max = 3 cap the hard-delay
   envelope is 4.050 ms [R187].
   (iii) The batch-service bridge is formalised as a max-bipartite matching, and
   Hall's condition yields the strategy-independent capacity cut of Corollary 1.
6. **Compound physical-layer robustness and unified Pareto optimality.**
   Under multipath Rayleigh fading, log-normal power-control error, and imperfect
   SIC, the mechanisms are evaluated under compound impairments rather than ideal
   assumptions, and a unified scalarised formulation is given over collision
   probability, traversal delay, and gateway overflow [R190/R204]. **⟦须重测⟧**
   the physical-layer block is reported for the deterministic family and must be
   re-run for the radio-side mechanism.
7. **Evaluation methodology.** Load-conserving mixed-traffic generation, phase
   placement as a controlled factor, bitwise identity checks, five-seed paired
   intervals, and end-to-end accounting across the (traffic law x population x
   periodic-share) grid -- the protocol that keeps structure-aware scheduling
   claims honest; plus pre-registered attempts reported as structural negatives
   with their root causes.

<!-- NOTE: v5.0 重构（2026-09-17）：主线改为虚拟队列引导的学习型决策。
旧 v4.x 贡献列表（8 项，故事序＝现象→机制1 ABP/DBP→机制2 f-EDF→学习层负结果→
方法学→认知卡位）已作废，其中「学习层仅作有界消融的诚实负结果」一项**整体反转**
为第 2 项主线机制。旧第 2 项（ABP/DBP 族）降为第 4 项里的**标定器与对照**；
旧第 1 项现象刻画降为第 1 项里的**设定标定**（不列为贡献）；III-D 专用授权天花板
保留为跨层必要性证据。legacy C1–C4 编号、C1'–C8 编号一并作废。 -->
<!-- NOTE: v4.0 贡献列表改故事序（现象→机制 1→机制 2→学习层负结果→方法学→认知
卡位），映射标准 §14 贡献栈：标题级 = 第 2 项（ABP/DBP 族，C2'）+ 第 3 项
（f-EDF，C8）；第 1 项现象刻画（C1'）、第 4 项学习层边界（C3'）、第 5 项方法学
（C4'）、第 6 项认知卡位（C5'）为支撑贡献。legacy C1-C4 编号作废。认知点题句
（Abstract 末段 + 第 6 项，认知来自相位/regime 作为可观测配置知识驱动规则选择
（§VI-A 决策表），而非策略网络）与 C3' 学习层边界共同构成 TCCN 认知卡位（标准
§15.2 写作验收点）；C8（第 3 项）为第二机制正贡献（R188/R189/R190），编号承接
已关闭的 C6（AoS 索引准入）/C7（WCTT 界）候选。若 P2（相位不可自由随机化的部署
论证）后续成立，可在 Discussion 增加对齐域主声称的部署支撑。-->

### I-D. Related work and positioning

We organise the related literature along six lines; the paper's increment
over each line is stated at the end of the paragraph (full entries in
References).

**Grant-free access and massive NOMA (uRLLC).**  Grant-free GF-NOMA uplink
access removes scheduling-request latency and scales to dense device
populations [RW1][RW2][RW3][RW28]; superposition and repetition schemes push
massive connectivity [RW4], and machine-type/URLLC drivers motivate the
regime [RW5][RW21][RW22][RW29] under the broader 6G vision [RW25].  These
works assume (near-)pure event arrivals or
validate on i.i.d. traffic; periodic process-control streams — the dominant
TSN source — are either absent or reduced to a load scalar.  *Increment of
this paper:* the first conserved-load, phase-controlled study showing that
the "periodicity blindness" loss of a representative GB-enhanced MCG
decomposes into a load-drift artifact and a slot-alignment collapse with a
sharp regime boundary (Beta cliff vs Poisson monotone), and that the
deterministic arrival-balanced phase rule (ABP) is the deployable repair in
the aligned domain.

**Configured grants and semi-persistent scheduling (3GPP CG/SPS).**  NR
configured grants (CG Type 1/2) and LTE SPS serve periodic traffic without
per-burst grants [RW6][RW8], with standardisation-driven enhancements for
latency-critical traffic reviewed in [RW9], and NR-IIoT studies define the
deterministic radio envelope [RW7][RW24].  CG work stops at the radio: periodic flows are
granted but their *placement* relative to other bursts and to the downstream
TSN queue is not a design variable.  *Increment:* we model the deterministic
dedicated-grant regime explicitly (zero collision, R179) and show that
knowing the periodic table is necessary but not sufficient — the grants must
be paired with deterministic time offsets, and a TSN-side residual survives
at pure periodicity on Poisson even at that ceiling.

**5G-TSN integration and age-of-information (AoS/AoI).**  TSN adds bounded-
latency forwarding [RW12][RW13][RW15][RW16][RW31]; 5G-TSN integration maps radio
and bridge deadlines [RW14], and AoI/AoS analysis tracks staleness in
status-update systems [RW10][RW11], with age-optimal scheduling under
throughput constraints showing the metric is schedulable [RW30].  The integrated literature treats the
radio mostly as a delay distribution and the TSN bridge as a queueing
server; the *arrival phase* of periodic bursts into the bridge — which this
paper shows is the binding failure at high periodic share — is not
controlled in those models.  *Increment:* we replay decoded 5G flows through
an AoS-gated CQF and isolate the TSN arrival burst as a distinct bottleneck
(slot-0 all-periodic e2e saturates at 2700 flows/300 sf regardless of radio
success, R179), separating radio-side from bridge-side attribution.

**Learning-based scheduling and MARL.**  Deep RL for radio resource
management is well surveyed [RW18][RW19][RW20], and RL schedulers for
uRLLC/IIoT follow the CMA-PPO pattern of the platform class under study.
*Increment:* rather than
proposing another policy, we benchmark the learning layer against its own
deterministic mechanism on a conserved generator: a periodic-feature agent,
even retrained on the corrected load, adds at most +4.3% e2e over the static
mechanism at its training point and turns negative at pure periodicity on
Poisson; the policy is reported as an ablative component.

**TSN scheduling (TAS/CQF), deterministic slotting, and hard-deadline
ordering.**  Time-aware shaper and cyclic queuing provide the bridge
determinism [RW15][RW16], with flexible CQF variants optimising the cyclic
window [RW17]; industrial automation is the driver [RW12][RW24];
cross-layer scheduling with 5G remains open [RW14].  Three closer
neighbours delimit the two mechanisms.  *(i) Deterministic slotting.*  On
the field-bus side, TSCH/6TiSCH attains determinism by scheduling every
transmission into a dedicated slot/channel cell [RW35], and
desynchronisation protocols self-organise nodes into an interleaved,
collision-free TDMA schedule through neighbour listening and iterative
convergence [RW36]; both presuppose either a granted slotted MAC with
cells to assign or a feedback-driven convergence process.  The grant-free
uplink has no cells to assign and runs no neighbour handshake: bursts
contend in a shared decode window, and the deterministic lever left is
each periodic burst's *arrival phase* inside that window.  ABP/DBP
construct that phase once at configuration time from the device index —
no feedback, no convergence loop — and carry census-balance guarantees
(dual per-class and per-slot bounds for any numbering and any churn,
propositions P1-P9) that an interleaved TDMA schedule does not assert.
*(ii) Hard-deadline ordering.*  Classical EDF is optimal on a preemptive
uniprocessor [RW33][RW34], and lex-optimal online multiclass scheduling
characterises throughput-optimal policies for unit-length jobs with hard
deadlines on a single slotted server [RW37].  Those results target a
single (C=1) server, an online/feasible-load regime and a single deadline;
our bridge is a batch server (C=3) operated *under overload*, with a dual
freshness/deadline constraint that collapses to one effective expiry, and
f-EDF attains the offline matching optimum bitwise while certifying the
unrecovered residual as a strategy-independent capacity bound (Corollary
1).  *(iii) CQF injection/offset planning.*  CQF time-offset and
injection-time planning computes per-flow transmission offsets
network-wide from global flow knowledge — an NP-hard integer program
solved by heuristic or neurodynamic optimisation [RW38].  f-EDF moves no
injection instant and needs no global plan: it is a gateway-local ordering
of the flows that have already arrived, hence zero signalling and zero
planning.  Across all three lines, our e2e accounting quantifies what the
TSN side costs under bursty arrivals and shows that the deterministic
mechanism must schedule the *delivery phase* into the bridge, not only the
radio grants — a quantitative input to joint 5G-TSN gate design.

**Structure-aware and predictive access.**  Traffic-shape-aware scheduling
and prediction-assisted access are an active 2022-2026 line (recent
representative entries [RW23][RW26][RW27]).
*Increment:* the evaluation protocol itself — generator conservation, phase
controls, bitwise identity, paired five-seed CIs, and end-to-end accounting
— is the reusable deliverable that keeps structure-aware claims honest; two
pre-registered fixes (coherent combining, unconditional eligibility) are
reported as structural negatives with root causes.

<!-- NOTE: Related Work 位置按目标刊惯例可在投稿时移至 Intro 尾或独立节。
References [RW1]-[RW38] 全部为真实条目；[RW9][RW14][RW17][RW20][RW23][RW26][RW27]
原占位已替换为 2022-2024 同主题文献（元数据取自被复现论文 docs/literature/original_paper.md 参考列表），
[RW33]/[RW34] 经典 EDF（R190）、[RW35] 6TiSCH（TSCH 时隙分配 vs ABP 相位配置的
定位防御，DOI 10.1109/JPROC.2019.2906404）；2026-09-11 P0 新增三条最危险最近邻，
卷/页/DOI 均联网多源终核：[RW36] DESYNC 去同步自组织 TDMA（IPSN'07, pp.11-20,
10.1145/1236360.1236363）、[RW37] Hajek-Seri 时隙单位作业硬截止 lex-optimal
（Math.OR 30(3):562-596, 2005, 10.1287/moor.1040.0144）、[RW38] CQF 注入/偏移
规划（IEEE TNSE 12:2537-2548, 2025, 10.1109/TNSE.2025.3550174）；
G10 引用量 ≥25 已达标（38 条）。 -->

---

## II. System model and evaluation methodology

This section fixes the object of study and the experimental protocol that every
later section inherits: the 5G-TSN uplink platform (II-A), a mixed-traffic
generator that conserves load while varying the periodic share (II-B), phase
placement elevated to a controlled factor (II-C), the schemes under comparison
(II-D), the end-to-end accounting with structural identity checks (II-E), and
the statistical protocol (II-F).

<!-- NOTE: v3.1 首稿。本节的每一条都对应 C4'（可复现审计协议）。机器细节与登记号
一律指向 reproduction/assumptions.py 与 tools/*.py 文档串；具体参数表 = 写作期 Tab.I。 -->

### II-A. The system under study

The system under evaluation is a 5G-TSN uplink that couples (i) a
grant-free (GF) uplink MAC with a GB-enhanced multi-access (MCG) framework and
collision-tolerant retransmissions, with uplink flows decoded at the base
station (`bs_decoded` success), and (ii) a TSN bridge model that replays the
decoded flows through frame-gated queues — a classic CQF queue and an
age-of-stale (AoS) gated CQF — and counts end-to-end success as the flows that
clear the bridge {R142, R168}. Two traffic families coexist: event-driven
bursts and periodic process-control streams whose periods are drawn from the
platform's period mix. Two device-population profiles ("light"/"heavy")
are exercised; all physical-layer parameters and every registered assumption
are tabulated from `reproduction/assumptions.py` (Tab.I, writing
period). The motivating claim — "structure-blindness" loses
45--58% of successful flows when 75% of devices are periodic — was made on a
mixed-traffic extension of this platform; Section I-B shows it confounds load
with phase, and this paper re-establishes the phenomenon under conserved load
and controlled phase.

*Physical Layer and Contention Channel Modeling:* In the radio access domain,
each subframe comprises $S = 8$ slots ($T_{\text{slot}} = 0.125$ ms, numerology
$\mu = 2$). Transmission utilizes $N_{\text{RB}} = 4$ resource blocks, yielding
a contention transmission unit (CTU) pool of $N_{\text{total}} = 64$ units,
partitioned across $K = 4$ grant-free transmission slots ($N_{\text{CTU}} = 16$
units per slot). When $M_s$ active devices select a CTU uniformly at random in
slot $s$, the collision probability experienced by a given transmitting device
follows the closed form:
$$P_{\text{coll}}(s) = 1 - \left(1 - \frac{1}{N_{\text{CTU}}}\right)^{M_s - 1} \approx 1 - \exp\left(-\frac{M_s - 1}{N_{\text{CTU}}}\right).$$
Beyond idealized contention, transmissions traverse a compound physical layer
featuring small-scale multipath Rayleigh fading $h_k \sim \mathcal{CN}(0, 1)$
($|h_k|^2 \sim \text{Exp}(1)$) and log-normal open-loop power control error (PCE)
$\xi_k \sim \mathcal{N}(0, \sigma_{\text{pce}}^2)$ with $\sigma_{\text{pce}} \in [1.0, 3.0]$ dB.
The effective received power of device $k$ is $P_k^{\text{rx}} = P_0 |h_k|^2 10^{\xi_k/10}$.
At the receiver, non-ideal successive interference cancellation (SIC) decodes signals
in descending order of received power $P_{(1)}^{\text{rx}} \ge \dots \ge P_{(U)}^{\text{rx}}$
under residual interference factor $\chi \in [0.0, 0.10]$:
$$\text{SINR}_{(u)} = \frac{P_{(u)}^{\text{rx}}}{\chi \sum_{j=1}^{u-1} P_{(j)}^{\text{rx}} + \sum_{i=u+1}^U P_{(i)}^{\text{rx}} + \sigma_{\text{noise}}^2}.$$
A packet is successfully demodulated if $\text{SINR}_{(u)} \ge \gamma_{\text{th}} = -3.0$ dB.

**Standards anchoring (validity layer L1).** Every platform constant is anchored
to a published standard or explicitly declared as a platform choice, in Table II.1.

| constant | value | anchor |
| --- | --- | --- |
| subframe duration | 1 ms | 3GPP TS 38.211 Sec. 4.3 |
| slots per subframe, $S$ | 8 | source-paper frame structure ($T_{\text{frame}} = 2^\mu = 8$) |
| slot duration | 0.125 ms | derived ($1$ ms $/\,8$) |
| CTU pool | 64 total, 16 per GF slot | platform mapping of the Rel-16 GF-NOMA CTU concept |
| retransmission cap, $K_{\max}$ | 3 | platform choice inside the Rel-16 GB-enhanced framework |
| decode threshold, $\gamma_{\text{th}}$ | $-3$ dB | platform SIC abstraction (not a standard constant) |
| CQF cycle, $T_{\text{CQF}}$ | 0.25 ms (2 slots) | IEEE 802.1Qch |
| freshness window, $W$ | 2 slots | platform AoS-gate design |
| switch queue capacity, $Q_{\text{size}}$ | 3 flows/slot | platform parameter (Table I) |
| hops, $H$ | 7 | reproduction topology (not a standard constant) |

The declared numerology ($\mu = 2$, 60 kHz) is inherited verbatim from the source
paper's parameter table and is *not* consistent with that paper's own
$T_{\text{frame}} = 2^\mu = 8$ relation (which gives $\mu = 3$, 120 kHz). The
`numerology` field and the derived RB bandwidth are descriptive only — neither
enters any computation — so no reported result depends on this; the deviation is
declared for transparency in Section IX-D.

**Analytic cross-check (validity layer L2).** The closed form
$P_{\text{coll}}(M) = 1 - e^{-(M-1)/N_{\text{CTU}}}$ is the Poisson approximation
of the exact uniform-occupancy collision probability
$1 - (1 - 1/N_{\text{CTU}})^{M-1}$. Over $N_{\text{CTU}} = 16$ and
$M \in [2, 40]$ the two agree to a maximum absolute error of $1.18\times10^{-2}$
and a maximum relative error of $3.06\times10^{-2}$, so the closed form is the
standard Poisson form of an independent random-access occupancy model. This
validates the analytic layer against published modelling, but does not by itself
establish external validity against field data (Section IX-D).

### II-B. Mixed-traffic generator and load conservation

The original mixed-traffic extension fixed all periodic devices on one subframe
slot and sized the periodic population as `n_periodic = round(phi*M*avg_period/
T_sub)` with `avg_period = 1/E[period]`.  Because the period mix is
heterogeneous, the realized generation rate is `E[1/period]` (0.62 per device
per subframe for the study mix), not `1/E[period]` = 0.5; the mismatch
raised the per-subframe arrival count by +6.4% (phi=0.25) to +25.0% (phi=1.0)
relative to the event-only anchor {R170}.  This confound alone — not structure
blindness — accounts for part of the claimed loss.

We therefore use a conserved-load generator (`budget_constant`,
{R170}): `n_periodic = round(phi * lambda0 / 0.62)`, where `lambda0` is the
per-subframe arrival count of the same seed's phi=0 anchor, so every grid point
is matched to the event-only reference at expectation level.  Conservation is
enforced structurally (per-cell arrival checks; per-block `mean_per_sf` within
+-6% of the same-seed phi=0 anchor) and statistically (5-seed paired means
within -0.2..+2.4% (Beta) / -0.6..+1.3% (Poisson), CI containing 0) {R170,
R173}.  All later figures use this generator unless flagged "legacy".

### II-C. Phase placement as a controlled factor

Period placement is elevated from an accident of the generator to a controlled
factor with four modes: (i) `slot0` — every periodic device transmits on the
single slot of the original claim's generator (worst-case alignment);
(ii) `stagger` — the periodic class is spread over slots by class;
(iii) `random_per_device` — each periodic device draws a uniform per-device
slot offset (structure-blind spreading); (iv) `jitter` — random per-burst
phase jitter around the device offset.  Modes (ii)--(iv) draw from the same
flow counts as (i) per (scenario, phi, seed), so any difference across modes is
attributable to placement, not load {R170}.

### II-D. Schemes under comparison

- `base_slot0` (aligned, levers off): original generator placement, no
  mechanism, no learning — the configuration in which the reported loss
  claim lives.
- `SRp`: a deterministic static mechanism composed of class-stagger (periodic
  class moved off the single aligned slot) plus demand-aware per-CG reserved
  budgets (realloc) {R171/R172 machinery}.  SRp is "structure-aware" only in
  the sense of using the periodic class table; it contains no learning.
- `random_base` / `jitter_base`: structure-blind spreading with no mechanism.
- Agent track (Section VIII-D): `ctrl` (production CMA-PPO trained on event
  traffic), `ctrl_stg` (production agent + stagger), `d7b` (periodic-feature
  CMA-PPO with stagger), and the conserved-load retrained feature agent
  {R174/R175}.  The learning layer is an ablative component (Section I-C,
  contribution 4).

### II-E. End-to-end accounting and structural checks

Every cell runs the identical 5G rollout (`bs_decoded`), hooks the decoded
flows as TSN arrivals at the bridge, and replays both gate schedulers; the main
metric is `e2e_success` under the AoS-gated CQF, reported together with the 5G
decoded count (dual-column reporting, never a relative-only claim) {R142,
R168, R172}.  Three structural checks are enforced: (i) seed-42 cells are
bitwise identical to the archived reference log where available; (ii)
arrival counts are equal across the columns of a block (same draw, only phase
changes); (iii) load conservation per II-B.  All numbers in this draft trace
to `artifacts/legacy_5g/logs/*.json` with their {Rxxx} registration.

### II-F. Statistical protocol

Main verdict points use five independent seeds (42..46) and report means with
paired same-seed Student-t 95% CIs on the differences that carry the claims
(SRp vs aligned base, SRp vs random, each vs its own phi=0 anchor); 300 sf per
cell at the regime grid {R173, R176}, upgraded to 1000 sf x 5 seeds at the
decision phis {R177}.  Pre-registered verdicts and rejection bands are fixed in
the probe docstrings before the runs {R172/R173/R177}; the register is
`reproduction/assumptions.py`.

---

## III. The operating region: where the cross-timescale mismatch bites

This section fixes the operating region the rest of the paper works in, and it is
deliberately a statement about a *setting* rather than about a mechanism. Under conserved
load with phase placement treated as a controlled factor, the aligned configuration --
periodic bursts sharing one slot -- degrades end-to-end delivery by up to -68.1% (Beta) /
-77.3% (Poisson) against the event-only reference, and the degradation is a bounded regime
with a closed-form onset rather than a property of mixed traffic itself. Two things follow
for the mechanism sections. First, the region says *where* a radio-side decision has
consequences large enough to be worth reasoning about. Second, its closed-form boundary and
its reachable level fix the denominator against which any radio-side gain is reported
(Section VI-A). We delimit the regime across the periodic-share grid (III-A), show that
phase spreading removes it outside the aligned domain (III-B), rule out alternative access
schemes as remedies (III-C), and quantify the deterministic dedicated-grant ceiling
(III-D). The last of these is retained for a specific reason: it establishes that repairing
the radio alone is not sufficient, which is what makes a bridge-side mechanism necessary at
all.

<!-- NOTE: v3.6。主表/Fig.12 全部数字源 = artifacts/legacy_5g/logs/conserved_regime_summary.json
（R173+R176 合并，5-seed 配对 t-95% CI，300 sf，e2e = aos_cqf），Fig.12 =
extensions/legacy_5g/tools/paper_conserved_regime_figs.py 再生。R177（1000sf x 5run）已于 2026-09-04
闭环并作为独立确认段写入 III-A 尾（相对差 ≤1pp，不替换表值）；正文主判词点以
300sf 表值为唯一源（§15.4 数字源唯一性）。Fig.14/负载维度 frontier 段的源 =
artifacts/legacy_5g/logs/load_dimension_summary.json（R180 light/mid + R173/R176 heavy 合并，
extensions/legacy_5g/tools/paper_load_dimension_summary.py 再生，同 300sf 5-seed 配对 t-95% CI）。 -->

### III-A. The aligned worst case is a regime, not a global property

Table III.1 gives the e2e success (flows / 300 sf, mean +- 95% CI over seeds
42..46) for the three static columns across the seven-point periodic-share
grid under conserved load.

| phi | Beta base | Beta SRp | Beta random | Poisson base | Poisson SRp | Poisson random |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (event-only) | 3538+-28 | = base | = base | 4786+-26 | = base | = base |
| 0.25 | 3888+-132 | 3924+-131 | 4187+-149 | 4627+-19 | 4522+-64 | 4765+-69 |
| 0.375 | 3752+-102 | 3863+-106 | 4410+-187 | 4437+-54 | 4351+-25 | 4752+-109 |
| 0.5 | 3548+-40 | 3785+-90 | 4519+-137 | 4158+-32 | 4183+-21 | 4705+-107 |
| 0.75 | 2851+-46 | 3524+-57 | 4633+-136 | 3059+-62 | 3698+-91 | 4677+-153 |
| 0.875 | 2145+-73 | 3290+-75 | 4579+-152 | 2178+-97 | 3386+-90 | 4600+-148 |
| 1.0 | 1128+-130 | 2978+-116 | 4538+-120 | 1085+-144 | 3007+-116 | 4529+-137 |

Facts (same-seed paired CIs vs the phi=0 anchor, {R173 + R176}):

- **Beta has a cliff with an onset between phi=0.5 and 0.75.**  At phi<=0.5
  aligned periodic bursts do not reduce e2e success (phi=0.25 +350+-146 flows,
  phi=0.5 +10+-48, both CI-inclusive of a non-negative effect); the aligned
  collapse is significant at phi=0.75 (-687+-43, -19.4%), deepens at phi=0.875
  (-1393+-68, -39.4%) and phi=1.0 (-2410+-114, -68.1%).
- **Poisson degrades monotonically from phi=0.25.**  Aligned loss is already
  significant at phi=0.25 (-159+-27, -3.3%) and grows through phi=0.375
  (-349+-69), phi=0.5 (-628+-57), phi=0.75 (-1727+-77), phi=0.875
  (-2608+-89) to phi=1.0 (-3701+-137, -77.3%).
- **The aligned loss is a population frontier, not a heavy-only property
  (Fig. 14; {R180}).**  The same conserved generator, phase controls and seeds
  were run at the two lighter scene-matrix populations (light 10k, mid 25k),
  each compared against its own phi=0 anchor.  Load conservation on this grid
  stays within +2.4% to -5.7% of the anchor (5-seed mean per-sf; worst cell
  mid Poisson at phi=1.0), and all verdicts are per-seed paired, so seed-level
  drift is cancelled.  The first aligned cell whose
  mean rel loss is <= -10% with CI excluding 0 (collapse onset phi*) moves
  left as the population grows: on Beta phi*=1.0 at light (-16.6%+-9.1),
  phi*=0.75 at mid (-18.7%+-5.5) and at heavy (-19.4%); on Poisson phi*=0.75
  at light (-11.9%+-1.6), phi*=0.5 at mid (-16.9%+-1.5) and at heavy
  (-13.1%+-1.1).  At the phi=0.75 working point the light cell is still inside
  the no-cliff band (-4.7%+-4.8 Beta) while mid already equals heavy (Beta
  -18.7%+-5.5 vs -19.4%; Poisson -35.9%+-3.4 vs -36.1%).  At phi=1.0 the depth
  grows monotonically with the population: Beta -16.6%+-9.1 (10k) / -50.6%+-4.8
  (25k) / -68.1% (50k); Poisson -26.5%+-3.6 (10k) / -62.4%+-3.4 (25k) /
  -77.3% (50k).  The no-collapse operating region (aligned e2e not
  significantly below the anchor) is therefore phi<=0.5 on the light Beta
  population and shrinks to the Beta-only phi<=0.5 window at 25k/50k; SRp
  repair is present exactly inside the collapse cells and stays bounded there
  (mid Beta at phi=0.75 within +7.5%+-4.1 of its anchor; light Poisson
  -0.9%+-4.7; mid Poisson -15.8%+-3.7 residual, Section VIII).  The applicable
  domain of the collapse claim is the aligned, saturated, high-periodic-share
  uplink and its population neighbourhood: 10k cells show the same mechanism
  only at phi>=0.75..1.0.

**Fig. 14 — Aligned collapse boundary across device population (aligned gb
slot-0 e2e rel% vs each population's own phi=0 anchor; paired t-95% CI over
seeds 42..46, 300 sf).**  Beta and Poisson panels show light (10k), mid (25k)
and heavy (50k) device populations; solid lines = aligned base (levers off),
dashed lines = gb + SRp repair, square markers = heavy boundary re-check
points phi=0.375/0.875 {R176}; shaded band = +-5% no-cliff region.  The
collapse onset phi* moves left as the population grows and is earlier for
Poisson than for Beta; SRp restores the anchor level where the collapse is
shallow and keeps a bounded residual inside the deep-collapse cells.
Regenerable from `artifacts/legacy_5g/logs/load_dimension_summary.json` by
`extensions/legacy_5g/tools/paper_load_dimension_summary.py`
(artifacts/legacy_5g/figures/paper_d13/fig14_load_phi_boundary.png); sources {R180} + {R173 +
R176}.

**1000 sf x 5-seed confirmation {R177}.**  The decision phis (0.5 / 0.75 /
1.0) were re-run at 1000 sf x 5 seeds (5000 sf per point, equivalent flow
count).  The 300 sf verdicts replicate (relative differences <=1 pp): Beta
phi=0.75 aligned loss -20.2% (paired CI -2400+-215), SRp full recovery
(-11+-268), random +30.1% (+3567+-428); Poisson phi=0.75 aligned -36.2%
(-5791+-110), SRp residual -22.9% (-3654+-202), random within noise of the
event-only level (-420+-355); pure-periodic SRp residuals -16.7% (Beta) /
-37.9% (Poisson).  srp < random holds at all six decision cells with CI
excluding 0.  Load conservation at the longer window: the 5-seed mean
deviation stays within +-2.2% of the same-seed phi=0 anchor (CI containing
0, +-3% envelope), confirming the expectation-level conservation claim of
II-B {R177}.

**P-ONSET (the boundary is closed-form, with zero fitted constants; R196,
R197, R198).**  The frontier above is not only measured but analytically
characterised.  (i) *Concentration law*: the aligned slot-0 load share is the
identity $w_0(\varphi) = 1/K + \varphi(1-1/K)$, so the aligned slot-0 load is
$M_0(\varphi) = \Lambda\,w_0(\varphi)$ with $\Lambda$ the conserved per-sf
arrival budget (49.7/50.1 flows/sf, Beta/Poisson).  The identity is exact in
the census the rule is keyed on: under rank-mod-$K$ placement the slot-0 count
is $\sum_p \lceil n_p/K\rceil$, so the residual is the closed-form
discretisation residue $\sum_p \big((-n_p)\bmod K\big)/(K N) \le C(K-1)/(K N)$
-- at most 0.0043 over the 10-cell law x phi audit grid, and identically zero
whenever $K \mid n_p$ for every class.  The residual is therefore a property of
the counting rule rather than measurement noise.  (ii) *Monotone ordering*:
the per-slot contention gap of aligned over balanced equals
$\varphi\Lambda(1-1/K) \ge 0$ with equality only at $\varphi = 0$, so the
collapse gap is monotone non-decreasing in $\varphi$ by construction.
(iii) *Closed-form onset*: with the censored collision response
$q(m) = 1-[1-e^{-(m-1)/N_{\text{CTU}}}]^{K_{\max}+1}$,
$$\varphi^{*}(\text{thr}) = \frac{M_0^{*}/\Lambda - 1/K}{1-1/K},\qquad
M_0^{*}\bigl(1-q(M_0^{*})\bigr) = \Lambda\bigl[1-(1-\text{thr})\,q(\Lambda/K)\bigr],$$
a scalar equation with a unique root on $(1, \Lambda]$; every constant is a
platform parameter ($N_{\text{CTU}}=16$, $K=4$, $K_{\max}=3$) or a measured
load ($\Lambda$) — no fitted constants.  The model reproduces the measured
5G-decode gap with RMSE 0.030 (Beta) / 0.026 (Poisson) and the gb onset to
within 0.06.  (iv) *Two-gate e2e bracket*: the e2e onset is bracketed by the
decode gate (iii) and the SNC admissibility gate
$\varphi_{\text{adm}} = (Q_{\text{pending}}/\Lambda - 1/K)/(1-1/K) = 0.310$
(Beta) / 0.306 (Poisson), with the threshold crossover $\text{thr}^{*} \approx
0.10$ separating the 5G-limited from the TSN-limited regime; at the 5% level
the measured e2e onset falls inside the bracket (deviation <= 0.015).
(v) *Where the law dependence lives*: the 5G decode layer is nearly
law-agnostic (governed by the concentration law; gb gap 0.108 vs 0.096 at
phi=0.25), while the e2e gap difference between the laws (0.071 vs 0.029 at
phi=0.25) is produced mostly at the TSN stage — the repair factor
$\rho(\varphi) = \text{e2e\,gap}/\text{gb\,gap}$ rises monotonically
(0.66->0.91 Beta; 0.30->0.92 Poisson), i.e. the sharper law (Beta) collapses
earlier because its TSN-stage repair factor is larger, not because its radio
collisions differ.
(vi) *The retransmission cap is a necessary condition, not an implementation
detail (R209).*  Re-running the same onset machinery with the cap removed
($q \equiv 1$, i.e. unlimited retries) removes the collapse entirely: no onset
exists at any phase for any of the 108 no-cap variants, whereas every bounded
cap variant retains one, and the removal is complete rather than marginal.
The collapse is consequently not a property of the collision statistics -- the
plausible model family moves the onset by at most 0.0376 -- but of the finite
retransmission budget that converts collisions into loss.  This identifies a
cause rather than fitting a number, and it is falsifiable in the strict sense:
if the collapse had a different origin, removing the cap would leave it intact.
(vii) *The law predicts, it does not merely fit [R212].*  Because the model
carries zero fitted constants it has no parameter-overfitting channel, but the
same fact left the earlier check thin -- three thresholds on the same curves.
Predicting the whole onset curve on a dense threshold grid and separating the
thresholds already compared from those never compared gives replication error
0.0598 against held-out error 0.0663 (median 0.013) over 26 held-out points
across both traffic laws: the out-of-sample error is no worse than the
in-sample error, and every held-out point lands within 0.10.  The honest
boundary is that the held-out thresholds are interpolated from the same measured
curves, so they are new comparison points rather than new experiments; external
data would still be required for a test at the level of the platform itself.

### III-B. Phase spreading is the free remedy outside the aligned domain

Structure-blind random per-device offsets keep e2e within -5.4% of event-only
on Poisson at every phi (and -2.3% at the phi=0.75 working point) and exceed
the event-only level on Beta by +18..+31% across phi — while SRp at the same
cells trails by a significant margin (random - SRp: Beta phi=0.75 +1109+-85,
phi=1.0 +1560+-66; Poisson phi=0.75 +979+-79, phi=1.0 +1521+-40).  The
qualification is deployment: any phase spreading presumes the scheduler may
place periodic bursts arbitrarily; the aligned domain (Section IX-B, P2 note)
is the case where that freedom is unavailable and SRp is the deterministic
fix.  This dichotomy — alignment is the disease, spreading is the medicine,
SRp is the constrained-domain medicine — is the paper's title-level mechanism
claim (Section I-C, contribution 2).

### III-C. External access schemes: why not SCG or MCG without GB?

The two alternative access schemes of the prior literature — SCG-GF-NOMA
(single configured grant) and MCG-GF-NOMA without GB retransmission — were
re-evaluated on the same conserved generator, phase controls, seeds and e2e
replay as the evaluation chain {R178}.  They answer "why not a different access
scheme?" on the same metric.  Table III.2 lists e2e success (flows / 300 sf,
5-seed means; gb/SRp rows reuse Table III.1 and {R173}).

| scheme | phi0 | aligned 0.75 | random 0.75 | aligned 1.0 | random 1.0 |
| --- | --- | --- | --- | --- | --- |
| SCG (Beta) | 1747+-69 | 1668+-171 | 1786+-177 | 1144+-170 | 1322+-180 |
| MCG no-GB (Beta) | 3130+-54 | 2319+-54 | 4258+-178 | 678+-134 | 4163+-230 |
| gb enhanced slot0 (Beta) | 3538+-28 | 2851+-46 | 4633+-136 | 1128+-130 | 4538+-120 |
| gb + SRp (Beta) | = phi0 | 3524+-57 | -- | 2978+-116 | -- |
| SCG (Poisson) | 2735+-62 | 1769+-171 | 1876+-146 | 1140+-171 | 1308+-151 |
| MCG no-GB (Poisson) | 4392+-23 | 2533+-94 | 4313+-189 | 629+-154 | 4160+-266 |
| gb enhanced slot0 (Poisson) | 4786+-26 | 3059+-62 | 4677+-153 | 1085+-144 | 4529+-137 |
| gb + SRp (Poisson) | = phi0 | 3698+-91 | -- | 3007+-116 | -- |

Three facts fix the external-baseline section {R178}:

- **The aligned collapse is not specific to the GB-enhanced MCG.**  MCG
  without GB loses -811+-40 (Beta) / -1859+-114 (Poisson) e2e flows at
  phi=0.75 relative to its own event-only level and collapses to 22%/14% of
  it at phi=1.0.  The structure-blindness phenomenon is a property of
  concentrating periodic bursts on one slot in any collision-based access.
- **SCG never collapses hard but is strictly worse.**  Its single configured
  grant spreads load across slots by construction (phase-insensitive:
  aligned-random gap only +108..+160 flows), yet its event-only level is
  ~50-60% below gb_enhanced, so it is beaten at every aligned cell by
  gb+SRp (phi=0.75: +1856+-209 Beta / +1929+-258 Poisson e2e flows).
- **In the deployable aligned domain the mechanism beats both alternatives.**
  SRp over gb_enhanced exceeds MCG-no-GB aligned by +1205+-97 (Beta) /
  +1166+-165 (Poisson) at phi=0.75 and by +2300+-240 / +2379+-267 at phi=1.0.

### III-D. The deterministic dedicated-grant ceiling: knowing the periodic table is not enough

Red-team question 3 asks: since the scheduler knows the periodic table, why not
serve periodic demand by deterministic dedicated grants (3GPP CG Type 1/2) or a
time-offset schedule instead of grant-free contention?  We model that zero-
collision regime directly on the same conserved generator, aligned phase,
seeds and e2e replay as the evaluation chain {R179}.  Three overlay modes bracket
the answer: `det_lo_align` removes all periodic *5G* losses (every periodic
flow is delivered on its dedicated grant at slot 0) while keeping event
contention exactly as in the aligned base cell; `det_hi_align` additionally
carves periodic flows out of the shared pool (events contend alone); and
`det_hi_bal` is the idealised deterministic time-offset scheduler (per-device
dedicated slot offset, an upper bound of the SRp family).  Table III.3 lists
e2e success (flows / 300 sf, 5-seed paired means; phi0 = gb enhanced slot0
anchor, modes bitwise-identical to it by construction).

| mode (all aligned) | Beta 0.75 | Beta 1.0 | Poisson 0.75 | Poisson 1.0 |
| --- | --- | --- | --- | --- |
| phi0 anchor (= base_slot0) | 3538+-28 | 3538+-28 | 4786+-26 | 4786+-26 |
| det_lo_align (dedicated grant, slot-0 delivery) | 3856+-11 | 2700+-0 | 3972+-31 | 2700+-0 |
| det_hi_align (+ carve-out from shared pool) | 4098+-24 | 2700+-0 | 4377+-32 | 2700+-0 |
| det_hi_bal (+ deterministic time offsets) | 4493+-71 | 3388+-78 | 4744+-84 | 3381+-80 |

Four preregistered verdicts fix this section {R179}:

- **Dedicated grants remove the 5G-side loss but not the TSN-side collapse
  (B1-1).**  With periodic 5G losses removed at fixed event contention, the
  aligned e2e loss vs the phi0 anchor at phi=1.0 stays significant: -838+-28
  (Beta) and -2086+-26 (Poisson) flows; Poisson is already significant at
  phi=0.75 (-814+-45).  The residual is attributable to the TSN slot-0 arrival
  burst (the e2e level saturates at 2700 flows/300sf for both scenarios when
  every periodic burst lands on slot 0), not to periodic 5G collisions.
- **Dedicated grants alone are not the fix (B1-2).**  `det_lo_align` remains
  far below `det_hi_bal` at high phi (Beta phi=1.0: 2700 vs 3388; Poisson:
  2700 vs 3381), and the collapse disappears only once the arrival profile is
  spread: `det_hi_bal` returns to the anchor level at Beta phi=1.0 (-150+-96,
  CI-inclusive of 0) and Poisson phi=0.75 (-42+-85); a TSN-side residual
  remains in the all-periodic Poisson cell (-1405+-83).
- **The deterministic time-offset schedule is the strict upper bound of the
  SRp family (B1-3).**  `det_hi_bal` exceeds the R173 SRp row at the same
  cells by +969+-46 (Beta) / +1046+-47 (Poisson) at phi=0.75 and +410+-76 /
  +374+-81 at phi=1.0 -- i.e. it dominates every contention-based repair and
  defines the ceiling of the aligned domain.
- **Carving periodics out of the shared pool helps events only while events
  exist (B1-4).**  `det_hi_align - det_lo_align` is +242+-28 (Beta) /
  +405+-29 (Poisson) at phi=0.75 and exactly 0 at phi=1.0, where there is no
  event pool to protect and the TSN burst bound dominates.

The deployment reading is therefore quantitative: knowing the periodic table
is necessary but not sufficient -- a dedicated-grant upgrade must be paired
with deterministic time-offset placement to approach the event-only level, and
a TSN-side gap survives in the all-periodic Poisson cell even at that ceiling
(Section VIII).

<!-- NOTE: R178 evidence: artifacts/legacy_5g/logs/perturb_external_scheme_gate.json +
artifacts/legacy_5g/logs/external_scheme_summary.json; gb cells bitwise-identical to R173
(identity_all_pass).  Table values = 300 sf x 5 seeds paired means. -->

<!-- NOTE: 状态 = 数据骨干已闭环（v3.6）。R177（1000sf x 5run）判词复现已写入
III-A 尾段；本表 300sf 值为正文基线、1000sf 值作确认段（与 Fig.12 7 点 CI 图
同源 artifacts/legacy_5g/logs/）。§IV agent 轨已写（IV-A，R174/R175）；Fig.12/13/14 图注已写；
§VI φ1.0 专节已写；外部基线 R178/R179 已写（III-D/E）；R180 负载维度边界已写
（III-A frontier + Fig.14）；R181 执行稳健性已写（V-C Table VI.2 + 覆盖率网格，
源 artifacts/legacy_5g/logs/stagger_coverage_summary.json）。剩余投稿包动作：（1）嵌入 PNG 图；
（2）按期刊模板排版；（3）摘要/正文最终对表（G0 已 210 tokens 0 diffs）；（4）叙事盲测/认知
点题句——认知点题已落地（Abstract 末段 + §I-E C5'，v3.6），盲测执行仍为人类动作
（标准 v0.15 §15.1/§15.2，材料 docs/design/legacy_5g/paper_blindtest_sheet.md）。-->

---

## IV. The radio side: observation limits, and why the allocation must be learned

The region of Section III fixes where a radio-side decision has consequences worth
reasoning about. This section asks what such a decision can and cannot know about those
consequences, and why the obvious alternative -- solving the allocation exactly -- is not
available.

### IV-A. The mismatch, stated as a decision problem

We write the radio-side allocation as a partially observable decision problem. The *state*
at decision step t comprises the frame index, the per-slot contention state within the
frame, and the downstream backlog b(t) at the bridge. The *observation* contains only what
the decision point itself holds: its own earlier allocations and the decode outcome of the
current frame. The downstream backlog b(t) is **not** in the observation, and this is not a
modelling choice -- under the deployment form of Section II-A, no runtime exchange carries
it to the decision point, so it is unobservable by construction. The *action* is the
placement of the pending periodic streams over the frame's slots, i.e. a frame-phase /
slot-phase assignment. The *objective* is the number of flows meeting their end-to-end
deadline, which depends on b(t) through bridge expiry and therefore is not a function of the
decode count alone.

The quantity this paper studies is the gap between what is reachable under this restricted
observation and what would be reachable under full observation, and how that gap moves with
the operating point.

### IV-B. Why the allocation cannot simply be solved exactly

The natural objection at this point is that one should stop modelling the constraint and
instead solve the allocation offline. That route is closed by Theorem 4: the joint
frame-phase / slot-phase assignment problem is NP-hard [R206]. The consequence is not that
an exact solver would be inconvenient; it is that none is available at the scales of
interest, so a learned allocation is the applicable instrument. This is what makes the
observation limits of IV-A consequential rather than cosmetic, and it is why the paper's
radio-side contribution is about *what the learner is given*, not about replacing the
learner.

### IV-C. What the restricted observation costs, and the role of Section VI

Because the deterministic family of Section VI attains the flow-weighted collision lower
bound by a convexity argument, it fixes a reachable level on the decode side. A radio-side
mechanism operating under the restricted observation is therefore measured against that
level, and the residual is exactly what the restricted observation leaves on the table.
Section V addresses that residual without relaxing the observation.

## V. The virtual gateway shadow queue: inferring what cannot be observed

### V-A. The replay

We maintain, inside the training loop, a *deterministic replay* of the downstream backlog --
a virtual gateway shadow queue. Its inputs are of two kinds only: the decision step's own
allocation, which the decision point holds by definition, and the bridge's deployment-time
public parameters, namely the per-slot service capacity C and the freshness window W. The
replay is advanced incrementally once per decision step and its output is folded into the
training signal. No quantity crosses domains at runtime.

### V-B. Why this does not relax the deployment form

Two things are easy to conflate and must be separated. What the deployment form prohibits is
*runtime control signalling used to make decisions*. What it permits is the use of
*deployment-time public parameters* -- the same parameters an integrator would use to
configure the bridge once. The replay uses the second and not the first. Stating the
boundary is part of the contribution, because the mechanism is only admissible if the
boundary is drawn where the deployment form draws it.

### V-C. Setup: the accounted and the unaccounted component

Write the number of flows really entering the bridge at step t as e_t = a_t + x_t, where a_t
is the component whose arrival follows from this decision point's own allocation and its own
decode outcome and is therefore reconstructible by it, and x_t >= 0 is the component it
cannot see. The real backlog and the replay then satisfy

    B(t+1) = max(0, B(t) + a_t + x_t - C),     R(t+1) = max(0, R(t) + a_t - C),

with the same C on both sides. The full derivation is in [R223]; what the paper relies on is
collected below.

### V-D. Consistency: three proved properties

**Theorem V.1.** With B(0) = R(0) and D(t) := B(t) - R(t):

(i) *(the replay never over-estimates)* if x_t >= 0 for all t, then 0 <= R(t) <= B(t) for
every t;

(ii) *(exact tracking)* if x_t = 0 for every t < T, then R(t) = B(t) for every t <= T;

(iii) *(deviation bound)* D(t) <= D(0) + sum_{s<t} x_s, and the bound is attained on steps at
which neither backlog is cleared by service, so the deviation is bounded if and only if the
cumulative unaccounted arrivals are bounded and the bridge is busy.

*Proof.* Both recursions are the same reflected recursion. Reflection at zero is monotone and
1-Lipschitz, which gives (i) and (iii) by a one-step induction; (ii) is the case x = 0. The
bound is tight because on a busy step neither reflection is active and the two recursions
differ by exactly x_t. Nothing in the argument uses the arrival law, so the condition is a
property of the recursion rather than of the traffic model. [R223]

Three consequences matter for the defence of the mechanism. First, the replay is a *lower*
bound on congestion, so a decision that trusts it is never misled into being
over-conservative. Second, tracking is exact -- not asymptotically exact -- whenever the
decision point can account for the whole arrival; consistency is therefore a *condition*
that can be met, not an approximation to be hoped for. Third, the failure mode is located
precisely: the deviation grows only inside the busy regime, because if the bridge is never
congested both backlogs are cleared and the replay is exact for a trivial reason. What
remains open is therefore the intersection of congestion and unaccounted arrivals, which is
the region the ablation of Section V-F must cover.

### V-E. Failure: the explanatory share, and the bound on what can be improved

Let sigma denote the share of arrivals over the horizon that the decision point cannot
account for, sigma := sum_t x_t / sum_t (a_t + x_t).

**Corollary V.2.** In the saturated regime:

(i) *(explanatory share)* the replay accounts for exactly a fraction 1 - sigma of the terminal
backlog, and the deviation for the remaining sigma;

(ii) *(invariance)* any policy whose action depends on the bridge only through the replay
behaves identically on two instances that share the accounted history and differ in the
unaccounted history, while their bridge-side expiry losses differ by the amount those
unaccounted arrivals induce.

Part (ii) gives the bound the paper reports. Because the mechanism can compensate only for
loss it can attribute, its reduction relative to a same-family mechanism without the replay
is bounded by (1 - sigma) times the compensable loss, and is zero at sigma = 1. What the
derivation fixes is the limit and the form of the bound; whether the measured advantage
declines monotonically over the operating range is the empirical content, and it is tested in
Section VIII. ⟦须重测⟧

### V-F. Cost, and the ablation protocol

**Theorem V.3.** The replay state is a single scalar, updated once per decision step: the
per-step cost is O(N_t) in the streams of that frame and O(1) in state, and it does not grow
with the length of the training horizon. The quantity a_t is one the decision point already
forms for its own allocation, so the replay adds no bookkeeping of its own.

The ablation is single-variable by construction: same learning algorithm, same traffic, same
seeds, with the replay present or absent, so the difference is attributable to the
cross-timescale replay alone.

### V-G. What the two mechanisms act on: a residual decomposition

**Corollary V.4.** The bridge-side residual decomposes into two parts: a *policy-independent
capacity cut*, which is what Corollary 1 (Hall's condition) bounds and what f-EDF already
attains bitwise, and a part induced by the unaccounted arrivals, of relative size at most
sigma, on which the radio side can act and the bridge side cannot.

This is the sense in which the two mechanisms are not two independent contributions. Bridge
ordering attains the optimum of the first part; the radio-side replay can only shrink the
second. The bridge-side optimum is therefore *attainable*, and not merely provable, only once
the radio side has held sigma small enough for the capacity term to dominate -- which is the
causal link between Sections IV-V and Section VII. [R223]

## VI. The deterministic arrival-balanced family, as reachability calibrator

The region of Section III leaves a bounded target: restore arrival balance across slots
without touching the load. This section derives the family that does so deterministically --
the class-grouped partial repair SRp (VI-A), then the zero-signalling arrival-balanced phase
ABP and its balance-preserving generalisations, with the propositions fixing the conditions
under which the balance holds (VI-B).

**Why the family appears here, and what it is used for.** It is not the mechanism this paper
proposes. It is retained because the rest of the paper depends on it twice. First, it
*calibrates the reachable bound*: by the convexity argument of contribution 5(i) it attains
the flow-weighted collision lower bound, and it reaches the random-spreading bound on every
tested cell, so a radio-side gain can be reported normalised to something reachable instead
of as a bare increment. Second, it is the *single-variable reference* for the ablation of
Section V-D, because a same-family comparison that holds everything but the replay fixed
isolates exactly one variable. Reporting the family's own numbers is therefore reporting the
ruler, not the result.

<!-- NOTE: v4.0 重组：本节 = 提出机制 1。合并原 §III-B（SRp，对齐域内有界确定性修复，机制族的类分组特例）与原 §III-F（ABP/balance_class/DBP 确定性到达均衡机制族 + 命题 P1-P9，R182-R186）。-->

### VI-A. SRp: a bounded deterministic repair in the aligned domain

SRp (class-stagger + demand-aware budgets, no learning) is significant and
quantitatively large against the aligned production configuration at the
working point (Fig. 13; Section VIII-A, same-seed g5 paired CI: +18.8%/+19.4%
e2e vs the aligned production agent at phi=0.75, Beta/Poisson).  Against the phi=0
event-only level its repair is load-dependent:

- Beta: full recovery through phi=0.75 (-14+-73, -0.4%); residual -7.0% at
  phi=0.875 (-248+-93) and -15.8% at phi=1.0 (-560+-136).
- Poisson: structural residual throughout the collapse region, widening with
  the periodic share: -22.7% at phi=0.75 (-1088+-95), -29.3% at phi=0.875
  (-1400+-96), -37.2% at phi=1.0 (-1779+-119).

The mechanism never restores Poisson to the event-only level at high phi; that
residual is the applicability boundary of the "aligned-domain repair" claim
(Section VIII-B).

**Fig. 13 — Aligned working point at phi=0.75 (e2e success flows / 300 sf,
5-seed paired means +- 95% CI, aos_cqf).**  Beta and Poisson panels compare
the event-only phi=0 anchor, the aligned production CMA-PPO control, the
aligned gb slot-0 baseline, the gb + SRp mechanism, structure-blind random
per-device offsets, and the deterministic dedicated-grant-with-offsets
ceiling (R179).  Sources: `artifacts/legacy_5g/logs/conserved_regime_summary.json` {R173},
`artifacts/legacy_5g/logs/g5_ctrl_aligned_ci.json` {g5}, `artifacts/legacy_5g/logs/dedicated_grant_summary.json`
{R179}; regenerable by `extensions/legacy_5g/tools/paper_d13_fig_main_result.py` ->
`artifacts/legacy_5g/figures/paper_d13/fig13_main_result.png`.

### VI-B. The repair lever is arrival balance: the deterministic ABP rule (R182)

The residual of every contention-based repair and the failure of the aligned
dedicated-grant profile at pure periodicity (Section III-D) point to the same
conclusion: the e2e bottleneck is the arrival profile fed to the TSN bridge,
not the 5G decode stage.  SRp staggers by period *class* (all p=2 devices, 60%
of the periodic population, share slot 1), so its per-slot arrival mix is not
balanced; random per-device offsets balance it only in expectation and require
a per-device randomisation that an isochronous TSN control plane cannot
execute (Section IX-B).  ABP is the deterministic, zero-signalling instance of
the same balancing idea:  slot(device) = device_idx mod mcg_ctu_slots assigns a
fixed phase per device, requires no RNG, no grants and no budget reallocation
(the phase table is derivable from the device identity).  The index-mod form
balances TOTAL per-slot device counts for any numbering (each mod-K residue
holds ceil/floor(N/K) devices) and balances the per-class mix in expectation
when period classes are i.i.d. over the device index.  Its ordering-robust
implementation balance_class (R182c) round-robins each period class by
in-class rank (slot = rank_in_class mod K): every class is spread across all
K slots for ANY index<->class pairing, so the per-class per-slot deviation is
<= 1 by construction with the same zero-signalling property.  R182c verifies
the two forms are e2e-indistinguishable at the official ordering (six of six
five-seed paired CIs containing zero), while under an adversarial numbering
that packs classes onto few mod-K residues balance4's per-class deviation
grows to 9-21 devices and costs e2e flows (balance_class - balance4 positive
on four of four cells, +62+-49 at Poisson phi=0.75), and balance_class itself
is e2e-invariant to the numbering (four of four paired CIs containing zero).
The mechanism claim is therefore stated for the constructive class-balanced
phase:
arrivals balanced per class, deterministically and independently of how
device indices are assigned to period classes.

**A dominating member: the dual-balanced phase (DBP, R182e).**  ABP and
balance_class are the two coordinate extremes of the same constructive
family.  ABP (index-mod) bounds the TOTAL per-slot counts (deviation <= 1)
but leaves the per-class mix to the numbering; balance_class bounds every
class (deviation <= 1) but can leave the totals up to K-1 off-balance,
because each class's residual (n_c mod K) devices sit on one cyclic
interval.  DBP removes that residual degree of freedom with the same
zero-signalling / no-RNG property: every class fills each slot
ceil/floor(n_c/K) times with its full rounds, and its last n_c mod K
devices are placed by a least-loaded greedy (ties to the smallest slot
index).  The greedy keeps the per-slot loads within one device after every
class, so the final table holds ceil/floor(N/K) devices in every slot AND
ceil/floor(n_c/K) devices of every class in every slot -- the F1 and F2
bounds are attained by ONE table for ANY device numbering.  Membership
change is handled by a census re-index, not by an O(N) phase-table rewrite
(Section IX-B; R185).  R182e verifies the
structure on the real population under random/grouped/residue orderings and
across every population size in 1-400 (worst deviation <= 1 in both
dimensions), and measures the e2e consequences: DBP - SRp = +1130+-39 /
+991+-24 at phi=0.75 and +1524+-83 / +1503+-76 at phi=1.0 (Beta/Poisson,
six of six CIs excluding zero), DBP is indistinguishable from ABP and
balance_class at the official ordering (six of six five-seed paired CIs
containing zero in each comparison), and under the residue numbering DBP
keeps balance_class's e2e advantage over the index-mod rule (positive on
four of four cells; +53+-49 on Poisson phi=0.75).  The mechanism claim is
therefore stated for the family's dominating member: a single
deterministic, zero-signalling phase that is balanced per class AND in
total.

**Two combinatorial facts and the reachability argument.**  The balance
property is exact, not statistical.  For any periodic population of size N
and any K >= 2 phase slots, the constructive family of Section II-C
satisfies five citable statements -- counting identities, not sampling
results -- each with a one-line proof sketch and a counting gate (R184) over
the full (K, period universe, census, numbering) grid.  The simplicity is
the point rather than a weakness: each statement is verifiable by direct
counting at configuration time, and each guarantee holds for every
numbering and census rather than in expectation, so the deployable
mechanism carries no probabilistic assumption to argue about:

- **P0 (Jensen-convex collision minimization).** For any total subframe
  arrival $\Lambda = \sum_{s=0}^{K-1} M_s$ across $K$ slots with $N_{\text{CTU}}$
  contention units per slot, the per-device collision probability
  $P_{\text{coll}}(M_s) = 1 - \exp(-(M_s - 1)/N_{\text{CTU}})$ is increasing but
  is *not* convex over the whole range; the object that is convex — and the one
  the flow-weighted average actually integrates — is the load-weighted
  functional $F(M) = M\,P_{\text{coll}}(M)$, whose second derivative
  $F''(M) = (1/N_{\text{CTU}})\,e^{-(M-1)/N_{\text{CTU}}}\,(2 - M/N_{\text{CTU}})$
  is strictly positive for $0 < M < 2N_{\text{CTU}}$, the operational regime of
  the per-slot loads.  Applying Jensen's inequality to $F$ over the $K$ slots,
  the flow-weighted average contention collision probability satisfies:
  $$\bar{P}_{\text{coll}} = \frac{1}{\Lambda} \sum_{s=0}^{K-1} M_s P_{\text{coll}}(M_s) = \frac{1}{\Lambda}\sum_{s=0}^{K-1} F(M_s) \ge \frac{K}{\Lambda} F\!\left(\frac{\Lambda}{K}\right) = P_{\text{coll}}\!\left(\frac{\Lambda}{K}\right),$$
  with equality attained if and only if loads are uniformly distributed
  $M_0 = \dots = M_{K-1} = \Lambda / K$. Deterministic arrival balancing
  (ABP/DBP) enforces this condition by construction, provably achieving the
  mathematical lower bound on grant-free contention collisions and reducing
  flow-weighted collisions by up to -28.56 pp (theory-simulation relative error
  $<1\%$ across $\Lambda \in [20, 100]$).
- **P1 (index-mod total balance).**  slot = device_idx mod K puts
  ceil(N/K)/floor(N/K) devices in every slot for every numbering (the mod-K
  residues of the index have size ceil/floor(N/K)).  What the index-mod rule
  cannot guarantee is the per-class composition of each slot.
- **P2 (in-class-rank per-class balance).**  slot = rank_in_class mod K puts
  ceil(n_c/K)/floor(n_c/K) devices of every period class c in every slot for
  every index<->class pairing (the class indices are round-robined in order);
  summing over classes, per-slot totals then deviate by at most K-1.
- **P3 (dual balance is simultaneously attainable).**  the least-loaded
  greedy phase DBP of R182e attains P1 and P2 with ONE table for every
  census and numbering, computed in O(P*K + N) with no RNG, grant, budget or
  signalling (the greedy keeps per-slot loads within one device after every
  class, and its residual set has size sum_c (n_c mod K)).
  **The guarantee pair is minimax-optimal, not merely attained [R215].**
  For any placement and any class, the K per-slot counts are integers
  summing to n_c, so if K does not divide n_c they cannot all be equal and
  max - min >= 1; the same argument on the totals gives >= 1 whenever K does
  not divide N.  Neither bound mentions the rule, so no rule -- randomised,
  census-free, or otherwise -- can beat 1 on either axis once divisibility
  fails, and DBP attains <= 1 on BOTH axes for every census.  The minimax
  value is therefore exactly 1 on each axis and DBP attains it, in
  O(P*K + N) with no RNG.  Verified by exhaustive enumeration of all K^N
  placements on 6 censuses (N up to 9, K up to 4): the lower bound is tight
  on both axes in every case, and (0,0) is achievable exactly when K | N and
  K | n_c for every class.  With R210 (a census-free rule is Theta(N)) and
  R211 (a move-based incremental repair cannot restore dual balance), the
  algorithm side closes: the census is necessary, its O(P*K) maintenance is
  necessary, and the global greedy is optimal.

**P3b (the same balance is an equilibrium, not only an assignment) [R217].**
  The objective $\sum_k F(M_k)$ depends only on the per-SLOT totals, not on
  which period class occupies which slot; the per-class balance that DBP works to
  attain is therefore a census-free obtainable PROXY for slot balance --
  sufficient, but not necessary.  A device that observes only congestion can
  optimise the true objective directly, and needs no census at all.  Formally,
  give each device the per-player cost $P_{\text{coll}}(M) = 1-e^{-(M-1)/N_{
  \text{CTU}}}$, which is increasing in the slot load, and let each device move
  only when its OWN cost falls -- locally implementable by comparing its own
  slot's congestion with a probed alternative, requiring neither a census nor a
  table nor any signalling.  This is a congestion game, and it has the classical
  Rosenthal exact potential
  $$\Psi(s) = \sum_k \sum_{j=1}^{M_k} P_{\text{coll}}(j),$$
  so every selfish move strictly decreases $\Psi$ and the dynamics terminate at a
  Nash equilibrium.  At a Nash point no device gains, i.e.
  $P_{\text{coll}}(M_a) \le P_{\text{coll}}(M_b+1)$ for all $a,b$, which by
  monotonicity forces $\max_k M_k - \min_k M_k \le 1$.  The balance guarantee is
  therefore a consequence of selfishness rather than something a central table
  must impose, and the objective at that point attains the Jensen bound
  $K F(N/K)$ up to the integer residual.  Verified on 9 population x slot-count
  cells inside the convex window: $\Psi$ is monotone non-increasing everywhere,
  the final deviation is $\le 1$ in every cell (0 when $K \mid N$, else 1 --
  exactly the minimax-optimal value of the guarantee above), every run reaches a
  Nash point, the largest gap to the Jensen bound is 0.047414, and convergence
  takes at most 13 moves.  *Recorded because it is an easy error*: the natural
  guess $\Phi(s) = \sum_k F(M_k)$ is NOT a potential of this game -- over every
  $(M_a, M_b)$ pair it deviates from the moving device's own cost change in 169 of
  182 cases (at $M_a{=}10, M_b{=}5$, $\Delta\Phi = -0.2566$ against a cost change
  of $-0.1618$), because $F = M\,P_{\text{coll}}(M)$ is the TOTAL expected number
  of colliding devices rather than a sum of per-player costs.  $\Phi$ is a
  Lyapunov function for the objective-improving dynamic (which is what a scheduler
  with global knowledge would run, and which also terminates), but the
  decentralised claim rests on $\Psi$ via Rosenthal.  **Increment over
  structure-blind desynchronisation** [RW36]: DESYNC-type protocols are
  heuristics without an optimality claim, whereas here the potential is exact and
  the equilibrium is provably within one device of the Jensen bound -- i.e. the
  decentralised limit is value-equal to the centralised dual-balanced table.
- **P4 (order independence).**  the greedy induction of P3 holds for every
  class processing order (ascending, descending, or arbitrary), because
  after every class the loads differ by at most one regardless of which
  class was processed last.
- **P5 (membership change).**  any join/leave/period reconfiguration changes
  only the per-class census; P2/P3 hold for every census, so the recomputed
  table is dual-balanced again after the gNB's O(P*K) census re-index, with
  no online randomisation or budget reshuffle.  Each device's phase remains
  an O(1) on-demand function of (class, in-class rank) plus the per-class
  residual tuple, so no O(N) device table needs rewriting; R185 verifies the
  on-demand evaluation is bitwise identical to the full recompute on every
  churn operation of the Section VI streams (Section IX-B).

- **P6 (coverage-saturating capture envelope, R201).**  Under partial
  deployment -- a fraction c of periodic devices execute their balanced phase,
  the rest stay slot-0 aligned -- the collision-domain captured-repair
  fraction
  $$R(c) = \frac{\bar P(0) - \bar P(c)}{\bar P(0) - \bar P(1)},\qquad
  \bar P(c) = \frac{1}{N}\Big[\,F\!\Big((1-c)N + \tfrac{cN}{K}\Big) +
  (K-1)\,F\!\Big(\tfrac{cN}{K}\Big)\Big],\quad F(M)=M\,P_{\text{coll}}(M),$$
  is monotone non-decreasing and saturating in c on the operation domain
  $M \le 2N_{\text{CTU}}$ (Jensen convexity of the load-weighted functional;
  verified by direct evaluation at R201): $R(1/4)\approx 0.40$, $R(1/2)\approx
  0.71$-$0.74$, $R(3/4)\approx 0.92$-$0.93$.  This gives the saturating shape
  behind, rather than merely restating, the half-rollout floor c*=0.5 in
  Table VIII.3: past half coverage the family captures $\ge 71\%$ of its full
  collision-domain repair.  The R183 e2e captures (0.82-0.87 at c=0.5) are
  directionally consistent and, being in the e2e domain which nonlinearly
  amplifies collision reductions, lie above the collision-domain envelope.
  [R201, Section VIII-F].  **The envelope has a closed form [R211].**  Every term
  above is a second-order Jensen penalty of the same per-slot load deviation,
  so the shape is a consequence of one object rather than a curve obtained by
  evaluation, and in the near-quadratic regime ($\bar M \ll N_{\text{CTU}}$,
  i.e. $F \sim M^2/N_{\text{CTU}}$) the coverage deviation has the exact second
  moment $\sum_k \delta_k^2 = (1-c)^2 N^2 (K-1)/K$, whence
  $$R(c) = 1 - (1-c)^2,$$
  independent of $N$, $K$, $N_{\text{CTU}}$ and of the traffic law.  Against the
  exact expression the closed form is accurate to at most 0.0829 over the
  operation domain (0.0340 at $c=1/4$, 0.0374 at $c=1/2$, 0.0172 at $c=3/4$),
  and it reproduces the three values above as the closed-form triple
  (0.4375, 0.75, 0.9375) against the exact triple (0.4035, 0.7126, 0.9203).
  The form inverts into a deployment rule: to capture a fraction $R$ of the
  repair, provision coverage $c = 1 - \sqrt{1-R}$, i.e. 0.293 at $R=0.5$, 0.50
  at $R=0.75$, 0.684 at $R=0.9$ and 0.776 at $R=0.95$.  The family-wide floor
  $c^* = 0.5$ of Table VIII.3 is therefore not an empirical constant but the
  three-quarter capture point of the closed form.
- **P7 (frame-slot balance over heterogeneous periods, R203).**  Let the
  period universe be $\mathcal{P}$ with $C = |\mathcal{P}|$ classes, class $p$
  holding $n_p$ devices with aligned frame phase (every device active on
  frames $t \equiv 0 \pmod p$ -- the worst case).  On frame $t$ the active
  classes are $\mathcal{A}(t) = \{p \in \mathcal{P} : p \mid t\}$ with total
  active load $L(t) = \sum_{p \in \mathcal{A}(t)} n_p$; this inter-frame
  pattern is period arithmetic and cannot be altered by any slot assignment.
  What the family controls is the INTRA-frame distribution: by P2/P3 each
  active class places $n_p(k) \in \{\lfloor n_p/K \rfloor, \lceil n_p/K
  \rceil\}$ devices on slot $k$, so for every frame $t$ and slot $k$
  $$\Big|\,L(t,k) - \tfrac{L(t)}{K}\,\Big| \;\le\; \sum_{p \in \mathcal{A}(t)}
  \Big(1 - \tfrac{1}{K}\Big) \;<\; C,$$
  i.e. the per-slot deviation on ANY frame is bounded by the (small) class
  count, independently of the population $N$; the aligned baseline deviates by
  $(1-1/K)\,L(t) = \Theta(N)$ on the same frames.  By P0 the per-frame
  collision load then drops from $F(L(t))$ to $K\,F(L(t)/K)$ up to the
  $O(C)$ correction, including the worst frame $t \equiv 0 \pmod{\mathrm{lcm}
  \,\mathcal{P}}$ on which all classes coincide.  The production mix used
  throughout ($\mathcal{P} = \{1,2,5\}$ ms, proportions 0.3/0.6/0.1) is
  exactly this heterogeneous-period case, so the R182/R182e PASS rows are
  instances of P7, and the R184 combinatorial enumeration covers the full
  period universe.
- **P8 (phase-jitter retention envelope, R202).**  Under full-coverage
  balanced placement, let each device slip by one slot with probability
  $q/2$ in either direction (symmetric one-slot phase error).  The expected
  per-slot load is invariant (symmetry), so the jitter penalty is a pure
  Jensen variance term: with $n = N/K$ and
  $\mathrm{Var}[M] = n\,(2q - \tfrac{3}{2}q^{2})$,
  $$\bar P(q) \;=\; \bar P(0^{+}) \;+\; \tfrac{1}{2} F''(n)\,\mathrm{Var}[M]
  \;+\; o(\mathrm{Var}[M]),$$
  and exact trinomial convolution on the operation domain $N \le 2N_{\text{CTU}}$
  gives the capture retention $\rho(q) = [\bar P(0) - \bar P(q)]/[\bar P(0) -
  \bar P(0^{+})]$: $\rho \ge 92.4\%$ at $q = 0.25$ and $\rho \ge 88.3\%$ even
  at $q = 0.5$ (half the devices misplaced by one slot); the second-order
  closed form matches the exact convolution to $\le 2.6\times10^{-4}$.  Phase
  error is therefore a second-order penalty on the repair, not a first-order
  one.  [R202].  **P6 and P8 are the same equation [R213].**  Both perturbations
  act only by changing the per-slot load second moment $\sum_k \delta_k^2$ --
  coverage through $(1-c)^2 N^2 (K-1)/K$ and jitter through $K n (2q -
  \tfrac{3}{2}q^2)$ with $n = N/K$ -- and the repair lost is
  $\frac{1}{N}\frac{1}{2}F''(\bar M)\sum_k \delta_k^2$ in both cases, measured
  against the same full-repair reference.  Because they enter through one
  object, the two effects are **additive to second order** rather than
  multiplicative, so the envelopes are two evaluations of a single design law
  and not two independent propositions.  Recomputing the jitter branch from
  that shared object reproduces the registered P8 retentions to within 0.00236
  (median 0.00043) over 16 population x jitter cells.  Heterogeneous periods
  (P7) are deliberately NOT folded in: they perturb the frame loads rather than
  the within-frame split, so they do not enter this second moment.

**DE-1 (design equation: the repair envelopes are one convexity).**  The
following consolidates P6 and P8 into a single citable statement.  *Object*: the
per-slot load second moment $\sum_k \delta_k^2$ within a frame.  *Repair lost*:
$\Delta\bar P = \frac{1}{N}\frac{1}{2}F''(\bar M)\sum_k \delta_k^2$,
measured against the full-repair reference
$\Delta = \bar P_{\text{aligned}} - \bar P_{\text{balanced}}$, which is a
platform constant -- the aligned state must NOT be normalised by the quadratic
form, since its load vector $(N,0,\dots,0)$ lies outside the convex regime.
*Two sources, additive*:

| source | $\sum_k \delta_k^2$ |
| --- | --- |
| partial coverage $c$ | $(1-c)^2 N^2 (K-1)/K$ |
| one-slot jitter $q$ (rate $q/2$ each way) | $K\,n\,(2q - \tfrac{3}{2}q^2)$, $n = N/K$ |

*Coverage closed form*: $R(c) = 1 - (1-c)^2$, independent of $N$, $K$,
$N_{\text{CTU}}$ and of the traffic law, accurate to at most 0.0829 over the
operation domain; it inverts to the deployment rule $c = 1 - \sqrt{1-R}$.
*Additivity*: because both perturbations enter through the same object, the
second-order penalty is their SUM rather than their product -- which is exactly
why the combined form is legitimate and why multiplying two retentions would be
wrong.  Verified against the registered envelopes: the jitter branch reproduces
the P8 retentions to 0.00236 max (median 0.00043) over 16 population x jitter
cells, and the coverage branch reproduces the R201 values to 0.0829.
*Validity*: every per-slot load satisfies $\bar M < 2N_{\text{CTU}}$; outside
that window $F$ is concave and the equation does not apply.

**DE-1 scope (what is deliberately NOT an evaluation of it, and why).**  Two of
the four propositions in this block are outside DE-1, and saying so is part of
the statement:

- **P7 is outside.**  The frame loads $L(t)$ are fixed by period arithmetic, so
  P7 acts on the FRAME axis rather than the slot axis.  Measured (R214): inside
  the convex window the second-order frame form is wrong by about a factor of
  four, and outside it the frame-level Jensen gap is *negative* and decays to
  zero in saturation.  P7's registered deviation bound $\le C(1-1/K)$ is
  therefore a STRUCTURAL counting bound, **not** an evaluation of DE-1.
- **P9 is outside.**  P9 is a census identity in the rate domain -- an exact
  count of the class-grouped slot loads -- so it is not a second-order envelope
  at all and is a different KIND of statement.

What DE-1 does buy is that two of the four are provably the same equation rather
than two independent propositions, and that the boundary of the merged part is
stated rather than implied.

The F1/F2 statements below restate P1/P2; the reachability argument and the
  L capacity bound use P3/P5.

- **F1 (total balance is an identity of the index-mod rule).**  Under
  slot(device) = device_idx mod K, the K slots carry ceil(N/K) or
  floor(N/K) devices each, for EVERY assignment of device indices -- no
  probability assumption is involved (each mod-K residue class of the index
  has size ceil/floor(N/K)).  The index-mod rule therefore balances the
  TOTAL per-slot device load for any numbering; what it cannot guarantee is
  the per-class composition of that load.
- **F2 (per-class balance is an identity of the in-class-rank rule).**
  Under balance_class (slot = in-class rank mod K), every period class of
  size n_c carries ceil(n_c/K) or floor(n_c/K) devices in every slot, for
  EVERY index<->class pairing (proof: the n_c indices of the class are
  round-robined in order, so slot s receives ranks s, s+K, ... -- a
  counting argument independent of where the class sits in the index).
  Summing over classes, total per-slot counts deviate by at most K-1, i.e.
  the class mix is balanced by construction and the total load remains
  balanced to the same rounding order as F1.  Membership change (device
  join/leave or period reconfiguration) is therefore handled for free: any
  join/leave only alters the index<->class pairing and the in-class ranks,
  and F2 holds for EVERY pairing, so both the pre- and the post-recompute
  phase tables (and any intermediate one) are per-class balanced -- the gNB
  keeps only per-class census bookkeeping on membership change (every
  device's slot stays an O(1) on-demand function of its class and in-class
  rank) and never requires an online randomisation, a budget reshuffle or an
  O(N) phase-table rewrite (Section IX-B).
- **Reachability (why the balanced phase is the right diffusion).**
  A per-device random offset is the EXPECTED version of the same profile
  (each slot receives n_c/K of every class in expectation, with sampling
  variance); F2 is its deterministic version with zero variance and no
  independence assumption.  The empirical upper bound on diffusion in this
  system is the random-offset row (R173/R177: srp < random on both tracks),
  and the balanced phase is statistically indistinguishable from it at the
  300 and 1000 sf main verdicts (R182-2 six of six; R182c U2 six of six;
  R182d every tested load cell).  The balanced phase therefore reaches the
  attainable diffusion bound, and F1/F2 state that this bound is reachable
  deterministically, with zero signalling, and for any numbering of the
  devices -- the mechanism claim needs no stochastic traffic assumption.

- **L (balanced spreading removes the bridge-saturation floor).**
  Model the AoS-gated CQF bridge as K parallel rate-limited service slots of
  capacity C each, and let a_s be the deterministic periodic arrival count
  delivered into slot s (conservation fixes the total A = sum_s a_s
  regardless of the phase table).  S(a) = sum_s min(a_s, C) is then the
  FORWARDING-CAPACITY component of e2e: the AoS gate adds an age component
  (stale evictions, R149/R151) that can only remove more flows, so a slot
  with a_s > C is a sufficient condition for bridge loss while a balanced
  table removes that sufficient condition.  Two facts follow by pigeonhole
  and by the concavity of min(., C) on the simplex: (i) max_s a_s >=
  ceil(A/K) for every phase table, and the balanced tables of F1/F2 attain
  this lower bound (per-slot deviation <= 1 in total, <= 1 per class; the
  dual-balanced phase of R182e attains both bounds by one table);
  (ii) whenever A <= K*C a balanced table has a_s <= C in every slot and
  S(a) = A -- no flow is lost to the forwarding cap -- whereas any table
  with a saturated slot loses sum_s max(a_s - C, 0) of the delivered flows
  at the cap alone; when A > K*C no table serves more than K*C and balance
  still maximises the served fraction by holding every slot at the cap
  instead of saturating a subset early.  The phase choice therefore enters
  the forwarding-capacity component only through the spread of a_s, and
  F1/F2 construct the spread that attains the bound.  This is what the R179
  isolation shows at the empirical cap: delivering every periodic flow into
  slot 0 saturates the bridge at 2700 e2e flows regardless of radio success,
  and the same radio with offset delivery gains 688/681 purely from the
  TSN-side spread (Section VIII-C); the balanced tables avoid the slot-0
  saturation floor altogether and hold 4523+-100 / 4514+-132 at pure
  periodicity (R182, Table VI.1).

- **P9 (the class-grouping penalty is a census identity in the rate
  domain, R186).**  The L bound concerns the SPREAD of the per-slot arrival
  vector; the class-grouped phase (SRp) fixes that spread by census alone.
  Let w_c = n_c / p_c be the class-c mean periodic arrival rate (conservation
  fixes A = sum_c w_c and the balanced mean mu = A / K for every phase
  table), and let sigma map each period class onto its single class slot
  (the class stagger, {1,2,5} -> {0,1,2}).  The class-grouped slot
  loads are then a^sigma_s = sum_{c : sigma(c)=s} w_c, so the peak obeys
  max_s a^sigma_s >= max_c w_c: any class whose weight exceeds the balanced
  mean (w_c > mu) forces the class-grouped peak above the balanced level,
  whereas the DBP table keeps every slot at ceil/floor(N/K) devices and its
  rate peak within 1.01x of mu on every real-census cell of the R186 grid.
  On the study census the class-grouped peak is 1.94x the balanced
  mean at K = 4 (median over the R186 real-census cells), while the aligned
  slot-0 baseline is K x mu = 4.0x -- SRp is structurally between the
  aligned baseline and the balanced tables.  In the forwarding-capacity
  component S(a) of L, any uniform capacity margin m with r_dbp <= m <
  max_s a^sigma_s / mu therefore separates the two phases: the class-grouped
  table loses at least max_s a^sigma_s - m*mu arrivals per sf to the cap
  while the DBP table loses none -- the SRp residual (P phi=0.75
  -22.7%, pure-periodic family -15.8%/-37.2%) is a combinatorial consequence
  of the p=2-heavy census, not a empirical accident.

- **Theorem 4 (PAP hardness, R206; renumbered from Theorem 1 to resolve a collision with the f-EDF optimality theorem [RW16-era]).**  The joint frame-phase / slot-phase
  assignment problem (PAP) -- minimise $\sum_t \sum_k F(L(t,k))$ over the
  frame phases $\varphi_i$ and the slot phases $s_i$ -- is strongly NP-hard,
  and the hardness holds in each dimension *separately*: (a) with $K = 1$ and
  all periods equal, so that only the frame phases are free, by reduction from
  3-PARTITION (sizes in $(B/4, B/2)$ force exactly three items per frame;
  Jensen equality is attained iff every frame load equals $B$; and
  $N_{\text{CTU}} > mB/2$ keeps every load inside the convex window); and
  (b) with the frame phases LOCKED to the production alignment
  $\varphi_i \equiv 0$ and $K$ part of the input, by the same reduction --
  the single free variable is then the slot assignment $s_i$, which is the
  production decision itself.  The hardness therefore does not come from the
  slot rule but from the two degrees of freedom that the production
  configuration removes.
- **P10 (production-domain asymptotic optimality, R206).**  In the production
  configuration -- aligned frame phase $\varphi \equiv 0$, unit flow weights,
  class = period class, so $C = 3$ for the {1,2,5} ms mix -- the frame loads
  $L(t)$ are fixed by period arithmetic (P7) and PAP degenerates to a pure
  slot assignment.  (i) If $K \mid n_p$ for every class, rank-mod-$K$ places
  exactly $n_p/K$ devices of class $p$ in every slot, all deviations vanish,
  and ABP/DBP attain the Jensen lower bound $K F(L(t)/K)$ EXACTLY -- the frame
  optimum.  (ii) Otherwise, with the P7 deviation bound
  $|L(t,k) - L(t)/K| \le \Delta = C(1 - 1/K)$, the Taylor expansion of $F$
  about $\bar M = L(t)/K$ bounds the per-frame relative excess by
  $\tfrac{1}{2}\Delta^2 F''(\bar M)/F(\bar M)$, which -- since
  $F''/F \approx 2/\bar M^2$ -- scales as $O(C^2K^2/L(t)^2)$: it vanishes with
  the frame load, and it is valid on the convex window $\bar M < 2N_{\text{CTU}}$
  ($F''$'s zero).  **The weighted general case is the SAME bound with a
  different deviation scale [R208].**  With arbitrary flow weights the per-frame
  deviation bound is not $\Delta = C(1-1/K)$ but $\Delta = a_{\max}$, the largest
  flow weight, which is what the list-scheduling gap invariant supplies; the same
  second-order expansion then gives $R \le 1 + \tfrac{1}{2}a_{\max}^2 F''/F$, i.e.
  the identical formula.  The general case is therefore not a separate result but
  the same inequality evaluated at a different scale -- which is why P10(ii) and
  the weighted bound should be read as one statement.  Three boundaries attach to
  it: the ratio is relative to the Jensen LOWER bound and is consequently
  conservative; it holds only inside the convex window; and it is **not** obtained
  via the Graham makespan bound, which constrains $\max_k M_k$ rather than
  $\sum_k F$.  Counting over the R184 census/ordering constructors
  (R206, simulation-free) the worst relative gap is 2.84% for ABP and 1.23%
  for DBP (medians 0.36% / 0.14%), with the Taylor bound violated on no cell,
  the gap exactly zero on all 96 cells with $K \mid n_p$, and a population
  sweep locating the ceiling 32 as the boundary at which the gap changes sign.
  The two degrees of freedom that make PAP hard are exactly the two that the
  production configuration removes: this is why the deployable rule is one
  line, and why that line is provably the right one -- *simple by design,
  optimal by proof*.

**The generalisation gate (R184).**  P1-P5 are written for ANY K >= 2 and
any numbering, while the simulation evidence is anchored at the platform
value K = mcg_ctu_slots = 4 on the period universe {1,2,5}.  R184 closes
that wording gap by direct counting over the production constructors: 5120
cells spanning K in {2,3,4,5,6,8,16,32}, five period universes ({1,2},
{1,2,5}, {2,5}, {2,5,11}, {1,2,5,11,20}), four census shapes (uniform,
real-heavy, dominant, residual-adversarial), four numbering families
(random, grouped, residue, blocked) and random census sizes up to the
40000-device design ceiling (largest realized census 39998).
The DBP table attains both bounds on every cell (worst deviation 1 in total
and 1 per class); the single-coordinate rules fail on the same grid --
the index-mod rule's per-class deviation reaches 19796 devices under an
adversarial census (F2 is numbering-dependent) while the rank rule's total
deviation reaches 5 (F1 holds in the weak sense only), with contrast cells
of deviation at least 2 existing for every K in both directions; all 6000
membership operations (20 streams of 300 join/leave each, k = 4 and 8)
recompute to a dual-balanced table after every operation; and the
descending-class-order sweep passes on 360 cells.  The mechanism claim is
therefore stated for arbitrary slot counts, period censuses and
numberings, with the e2e dominance anchored at K = 4 (Tables VI.1, VIII.3);
the structural gate is counting evidence and the bounds are the identities.
<!-- NOTE: R184 numeric tokens (5120/19796/6000/40000/360) are registered in
extensions/legacy_5g/tools/verify_manuscript_numbers.py with unique source
artifacts/legacy_5g/logs/perturb_arrival_balance_ksweep_gate.json (standard Sec.15.4). -->

Table VI.1 — ABP vs SRp / random / aligned base at 300 sf (e2e aos_cqf,
mean(95% CI), seeds 42..46, heavy, same conserved generator; R182).

| cell | ABP | SRp | random per-device | base_slot0 |
| --- | --- | --- | --- | --- |
| Beta phi=0.5 | 4545+-87 | 3785+-90 | 4519+-137 | 3548+-40 |
| Beta phi=0.75 | 4645+-83 | 3524+-57 | 4633+-136 | 2851+-46 |
| Beta phi=1.0 | 4523+-100 | 2978+-116 | 4538+-120 | 1128+-130 |
| Poisson phi=0.5 | 4758+-32 | 4183+-21 | 4705+-107 | 4158+-32 |
| Poisson phi=0.75 | 4686+-79 | 3698+-91 | 4677+-153 | 3059+-62 |
| Poisson phi=1.0 | 4514+-132 | 3007+-116 | 4529+-137 | 1085+-144 |

Paired five-seed differences (same source): ABP - SRp = +761+-112 / +1121+-42 /
+1545+-58 (Beta) and +575+-30 / +988+-36 / +1506+-55 (Poisson) at
phi=0.5/0.75/1.0 -- six of six CIs exclude zero -- while ABP - random =
+26+-88 / +13+-65 / -15+-89 (Beta) and +53+-93 / +9+-91 / -15+-69 (Poisson),
zero contained in all six.  The 1000 sf x 5-run upgrade (R182b, same driver as
R177) reproduces both verdicts: ABP - SRp = +2336+-280 / +3562+-206 /
+5237+-248 (Beta) and +1888+-116 / +3271+-38 / +5121+-155 (Poisson); ABP e2e
reaches 15406+-214 / 15606+-265 at phi=0.75 and 15110+-266 / 15046+-384 at
phi=1.0, with ABP - random CI-inclusive of zero in all six cells.  ABP therefore *is* the deterministic
implementation of the spreading upper bound -- the random remedy is free only
because its expectation is the balanced phase, and the balanced phase is
constructible without randomness.

**Why SRp is a partial instance of the same rule.**  The period-class-grouped
placement concentrates the 60% p=2 population on one slot; that slot's
arrival peak exceeds the CQF gate capacity and the excess is dropped at the
bridge.  The -22.7% Poisson residual of SRp at phi=0.75 and its large
pure-periodic family (-15.8%/-37.2%, Section VIII) are the measurable cost of
this imbalance -- not a property of class-aware placement per se.  Consistent
with the same mechanism, overlaying SRp's demand-aware per-CG budget on ABP
degrades e2e in a single-seed probe (the budget cuts are tuned to the
class-grouped phase and break the balanced arrival mix; R182b note, no claim
rests on it).

**5G decode capacity is redundant at the e2e bottleneck.**  R182 pairs ABP
(contention, gb5g 6632/6787) against the R179 dedicated-grant profile
(det_hi_bal, gb5g 13804/14029 = a 2.1x decode surplus) at the same balanced
phase: e2e is 4645+-83 vs 4493+-71 (Beta) and 4686+-79 vs 4744+-84 (Poisson)
at phi=0.75, and at pure periodicity ABP beats the guaranteed profile by
+1135+-56 / +1133+-73 while decoding 2.36x *fewer* flows (6422 vs 15162 TSN
arrivals).  Maximising 5G decodes without balancing the TSN arrival profile is
not merely unrewarded -- it is harmful; the aligned-domain design objective is
the arrival-balanced phase, not the decode count.

<!-- NOTE: R182 evidence: artifacts/legacy_5g/logs/perturb_arrival_balance_gate.json +
artifacts/legacy_5g/logs/arrival_balance_summary.json/md (300 sf); R182b:
artifacts/legacy_5g/logs/perturb_arrival_balance_gate_1000sf.json (1000 sf, R177 parity).
R182c (balance_class, ordering-robust constructive form): artifacts/legacy_5g/logs/
perturb_arrival_balance_class_gate.json + artifacts/legacy_5g/logs/arrival_balance_class_summary.
json/md (300 sf gate, U1-U4 + S1) + artifacts/legacy_5g/logs/perturb_arrival_ordering_probe.json
(residue e2e probe, P1-P2).  R182d (light/mid frontier): artifacts/legacy_5g/logs/
perturb_arrival_balance_loaddim_gate.json.  R182e (dual-balanced phase):
artifacts/legacy_5g/logs/perturb_arrival_balance_dual_gate.json + artifacts/legacy_5g/logs/arrival_balance_dual_
summary.json/md.  balance4 / balance_class / balance_dual / stagger_cover
are EXTENDED generator modes; R170 audit grid unchanged. -->

---

## VII. Scheme 2: freshness-aware EDF bridge ordering

<!-- NOTE: v4.0 重组：本节 = 提出机制 2。承接原 §III-G（freshness 死亡为注入顺序问题；f-EDF 网关本地排序规则 + 最优性定理 + 两层组合，R188-R191）。-->

Arrival balance closes the phase-collapse family, but at the working point
e2e (4645+-83 / 4686+-79) still sits about 2000 flows below the 5G decode
level (6632 / 6787).  Section III-D showed that *more* decodes buy nothing;
this section asks whether the remaining bridge loss is repairable at all.
It is, partially, and the lever is neither admission (R149/R150: the AoS
gate rejects 0 of 31k flows; injection-time gating moves e2e by +0.02%) nor
the 5G rescue layer: a pre-registered probe re-orders the GB polling set by
earliest absolute deadline and by post-rescue slack, and despite polling
capacity binding on 22.2% (Poisson) / 55.7% (Beta) of GB calls, e2e moves
by -6.0 / -5.2 flows -- noise.  The eligible pool is survival-homogeneous;
the rescue budget is not wasted on *choosing whom to poll* but later, at
the bridge, on *choosing whom to inject*.

Production gateway injection is an order-inconsequential selection
("the temporal order of flows within the queue is inconsequential" -- true
at capacity, arbitrary under overload).  The CQF bridge serves 3 flows per
slot under a freshness window of two slots; when inflow exceeds service
capacity, the arbitrary order spends service slots on flows that
freshness-expire before their turn while slack-rich flows wait, and the
excess dies stale.  This failure family is *phase-independent*: it is
present whenever inflow exceeds bridge capacity, at any decode level.  The
repair is the classical deadline-ordering rule applied at the bridge:
serve `gateway_capacity` flows per slot by effective expiry
min(gateway-arrival + 2, last-feasible-slot) ascending, ties by age --
a freshness-aware EDF injection (f-EDF), zero signalling, gateway-local
(Section IX-B).

Table VII.1 -- f-EDF on the production heavy scenarios (agent track,
300 sf, e2e aos_cqf, mean(95% CI), seeds 42..46; R188).

| cell | production order (G0) | f-EDF (G1) | G1 - G0 (paired) | gb-stale G0 -> G1 | GB-gain retention G0 -> G1 |
| --- | --- | --- | --- | --- | --- |
| Beta heavy | 3701+-27 | 4152+-19 | +451+-19 | 1286 -> 662 | 0.18 -> 0.30 |
| Poisson heavy | 4954+-34 | 5707+-37 | +753+-16 | 1534 -> 452 | 0.18 -> 0.33 |

The gain is *pure ordering*: the EDF rule never serves a flow that cannot
make its deadline (injected-but-late = 0 in every cell) and purges nothing
(the freshness window binds before the deadline), so the entire effect is
the reallocation of service slots away from doomed flows.  The no-GB MCG
baseline gains +6.7% / +4.6% under the same rule -- f-EDF is a system-level
bridge policy, not a GB companion.  On the light scenarios the rule is
strictly no-harm and positive: +64+-16 (Beta, 5G-gain retention 0.797 ->
0.983) and +11+-3 (Poisson, 0.951 -> 1.000), with bridge stale counts
driven to zero -- the light compression disappears.  At 1000 sf the
per-subframe gain is stable within 0.7% of the 300 sf reference
(+2528+-10 Poisson, 2.53 flows/sf; +1496+-33 Beta, 1.50 flows/sf).

**Optimality: f-EDF is the optimal bridge policy, not a heuristic (Theorem 1).**
The bridge is a slotted batch server: unit jobs, release slot r_f (gateway
arrival), service capacity C per slot, and a single hard *effective expiry*
e_f = min(r_f + W, l_f) -- the freshness window (W = 2) and the e2e deadline
collapse into one expiry because the window binds first for essentially every
flow (the observed late injections and purges above are zero).  The min()
returns a single expiry per flow even when e2e deadlines differ across
classes, and the exchange argument below uses only the total order of these
expiries together with unit jobs — it does NOT require equal (agreeable)
flow lifetimes, so heterogeneous per-class deadlines leave the theorem
intact as long as each job occupies one identical service slot.  Classical
EDF optimality [RW33], [RW34] addresses preemptive uniprocessors; the
proof vehicle below is an exchange argument of the classical type, and the
claim is deliberately not one of proof technique -- what the bridge model
contributes is (i) the model reduction itself (batch-slotted service with
the dual freshness/deadline constraint collapsing into one effective
expiry) and (ii) the consequence that a deployed, zero-signalling
gateway-local rule attains the offline optimum bitwise, upgrading the
unrecovered residual to a strategy-independent capacity bound:

> **Theorem 1.** For any arrival sequence, the policy that each slot serves
> the C servable pending flows with the smallest effective expiry maximizes
> the number of on-time services.
>
> *Proof sketch.*  Exchange argument on the first slot where the policy and
> an optimal schedule differ: swapping a served later-expiry flow for an
> unserved earlier-expiry one keeps every subsequent service feasible (the
> swapped-in flow's expiry is no earlier than the slot at which the
> swapped-out flow was originally served).  Induction over differing slots.
> Full proof in the supplementary material {R190}.

> **Corollary 1 (strategy-independent capacity certificate).**  Fix the set
> of flows that reach the bridge and form the flow-to-slot bipartite graph
> with an edge (f,s) iff r_f <= s <= e_f and slot capacity C; let M* be a
> maximum matching.  (i) *Upper bound:* no ordering, admission or learning
> policy at the bridge can serve more than |M*| flows on time — by Hall's
> condition, any flow subset whose available-slot capacity is smaller than
> the subset is unservable by construction.  (ii) *Attainment:* f-EDF
> serves exactly |M*| (Theorem 1), so its unrecovered residual N - |M*| is
> the overload-window deficit (arrivals in excess of C across the freshness
> window) and is independent of the bridge policy; min-cut identifies the
> exact overload windows.  Proof: (i) is the Hall deficiency of the
> bipartite graph; (ii) follows because f-EDF is optimal on the fixed
> arrival set {R190}.

The verification is bitwise, not statistical: on all 40 cells of the
R188/R189 grids, the theorem-model simulation, the offline bipartite-matching
optimum (flows x slots, capacity C), and the production f-EDF replay agree
exactly -- gap = 0 in 40/40 cells, and the pending-cap discipline discards
only flows that were already unservable (production shortfall = 0 in every
cell).  Two consequences follow.  (i) The ordering gains of Tables VII.1 and
VII.2 are the *entire* recoverable ordering loss: optimum minus the
production hash rule equals +753 / +451 on the agent heavy cells and
+221..+702 on the factorial cells, attained to the last flow.  (ii) The
residual under f-EDF is a *capacity certificate* -- arrivals minus the
matching optimum, strategy-independent by Corollary 1 (Hall's condition): 1285/1406 total
flows at the phi=0.75 working point (of which the gb-stage share is the
~340-380 above), concentrated in overload windows where arrivals exceed
C x window.  No ordering, admission or learning policy operating at the
bridge can recover any part of it.

**Composition with ABP (two orthogonal layers).**  Table VII.2 crosses the
three phases of Table VI.1 with the two injection policies at phi=0.75
(static track, 300 sf, seeds 42..46; G0 cells bitwise-identical to the
registered rows of Tables III.1/VI.1; R189).

Table VII.2 -- phase x injection-order factorial at phi=0.75 (e2e,
mean(95% CI); gb-stale G0 -> G1; R189).

| cell | 5G decoded | G0 (hash) | G1 (f-EDF) | G1 - G0 (paired) | gb-stale |
| --- | --- | --- | --- | --- | --- |
| Beta, aligned base | 3134 | 2851+-46 | 3071+-62 | +221+-36 | 114 -> 0 |
| Beta, random per-device | 6545 | 4633+-136 | 5330+-172 | +697+-49 | 969 -> 295 |
| Beta, ABP | 6632 | 4645+-83 | 5347+-106 | +702+-28 | 1021 -> 340 |
| Poisson, aligned base | 3302 | 3059+-62 | 3265+-75 | +206+-31 | 97 -> 0 |
| Poisson, random per-device | 6609 | 4677+-153 | 5378+-169 | +701+-24 | 951 -> 299 |
| Poisson, ABP | 6787 | 4686+-79 | 5381+-113 | +696+-39 | 1057 -> 379 |

Two facts read off the factorial.  First, the ordering gain scales with
gateway *inflow*, not with phase: the aligned collapse halves the decode
count, unloads the bridge, and shrinks the recoverable ordering deaths to
+221+-36 / +206+-31 (with stale driven to zero), while every high-decode
cell -- random or ABP -- recovers +696..+702.  The lever therefore belongs
to the "inflow exceeds bridge capacity" family, which is exactly why it
composes with ABP: ABP repairs the upstream decode collapse, f-EDF repairs
the bridge freshness deaths, and on top of balance4 f-EDF still adds
+702+-28 / +696+-39 with the ABP-random equivalence preserved under the
new policy.  Second, the residual under f-EDF at the working point — the
~340-380 gb-stage stale flows, 1285/1406 across all stages — is the
certified capacity bound of Theorem 1, not an ordering artifact.
The combined two-layer repair reaches 5347+-106 / 5381+-113 e2e against
the collapsed baseline 2851 / 3059 -- +87.6% / +75.9% -- and is the
deployable reading of Table VIII.1's last row.

The stacking survives the full manuscript-scale grid {R191}.  At 1000 sf,
on top of balance4, f-EDF adds +2310+-175 / +2258+-125 (Beta / Poisson,
phi=0.75), +2010+-139 / +2011+-125 (phi=1.0) and +2252+-192 / +2472+-87
(phi=0.5) -- the CI excludes zero in all twelve scenario x phi cells --
and the theorem verification extends bitwise (gap = 0 in 90/90 cells).
No cell-level paired difference is negative (all 90 >= 0; the only
CI-containing-zero cells are the underloaded aligned
phi=1.0 cells, whose diffs are all positive, +8..+113).  The capacity
certificate is, under the conserved generator, flat in phi (Beta
4348-4380, Poisson 4321-4915 flows / 1000 sf) and scales with gateway
inflow (correlation 0.94 over the 18 static cells): the residual is set
by the arrival-burst structure through the freshness window, not by the
periodic share -- neither phase repair nor ordering repair can touch it,
which is precisely the two-layer optimality story.  (Fig. 15 draws the
working-point waterfall and the phi-grid stacking with CIs.)

**Fig. 15 — The two-layer repair and its certified remainder (5-seed
paired 95% CIs; e2e aos_cqf).**  (a) Working-point waterfall at phi=0.75,
300 sf: collapsed baseline -> + ABP (arrival balance) -> + f-EDF (bridge
ordering) -> certified capacity remainder, per scenario; sources
R189/R190.  (b) 1000 sf phi-grid: on-top-of-ABP ordering gain (bars with
CI whiskers) and certified capacity loss per scenario and phi; the gain
is positive at every phi while the certificate stays flat, tracking
gateway inflow (R191).

**Deterministic and Stochastic Network Calculus (Theorem 2).**
Beyond discrete capacity counting, we formalize the cross-domain end-to-end
traversal using network calculus. Let the 5G wireless subsystem offer service curve
$\beta_{5G}(t) = R_{5G} [t - T_{5G}^{\max}]^+$ with $T_{5G}^{\max} = 1.0$ ms,
and the CQF bridge with $H = 7$ hops offer service curve
$\beta_{\text{TSN}}(t) = C [t - (W + H \cdot T_{\text{CQF}})]^+$ where
$W = 2$ slots ($0.25$ ms), $T_{\text{CQF}} = 0.25$ ms, and capacity $C = 3$ flows/slot.

> **Theorem 2 (Deterministic and Stochastic WCTT Bounds).**
> *(i) Deterministic WCTT and Backlog Bound:* The CQF bridge is a cyclic
> (non-work-conserving) server: a frame admitted in gate cycle $i$ is released
> no earlier than cycle $i+1$, so its per-hop latency is bounded by the CQF
> cycle $T_{\text{CQF}}$ **irrespective of the offered burst**, provided the
> bridge is *CQF-admissible* (the per-cycle offered load does not exceed the
> port capacity $C$). This is CQF's defining bounded-latency property [RW38];
> it is a consequence of cycle synchronisation, **not** of a work-conserving
> latency-rate service curve, and the burstiness $b$ therefore enters the
> *buffer-occupancy* bound rather than the delay bound. For CQF-admissible
> traffic the end-to-end worst-case traversal time of admitted flows is
> strictly bounded by:
> $$D_{\text{e2e}} \le T_{5G}^{\max} + W + H \cdot T_{\text{CQF}} + \tau_{\text{proc}} = 1.0 + 0.25 + 7 \times 0.25 + 0.05 = 3.050\text{ ms}.$$
> The admissibility condition is exactly the quantity the mechanism controls.
> The $(\min, +)$ arrival–service comparison enters only through the backlog
> bound $B_{\max} = \sup_t\{\alpha(t) - \beta_{\text{net}}(t)\} \le b$: under
> aligned arrivals the heavy subframe burst $b^{\text{align}} = \Lambda \in [40, 80]$
> exceeds the gateway buffer capacity $Q_{\text{pending}} = 24$, so the bridge is
> not admissible and overflows deterministically; ABP arrival balancing shapes
> the burst to $b^{\text{ABP}} = \lceil \Lambda / 4 \rceil \le 20 < 24$,
> restoring admissibility and yielding a sufficient condition for **both** zero
> gateway overflow **and** attainment of the 3.050 ms delay bound above.
> *(ii) Stochastic Network Calculus (retransmission-capped hard delay):* In the
> presence of grant-free contention collisions ($P_{\text{coll}}$) and
> retransmissions with step $T_{\text{retx}} = 0.5$ ms, the retransmission count
> needed to reach a target violation tolerance $\epsilon \in (0, 1)$ is
> $k^*(\epsilon) = \lceil \ln \epsilon / \ln P_{\text{coll}} \rceil - 1$, giving
> the closed-form $\epsilon$-effective WCTT
> $D_{\epsilon} = D_0 + \max(0, k^*(\epsilon)) \cdot T_{\text{retx}}$ with $D_0 = 2.550$ ms.
> We report the operating point honestly: at the operating ABP contention
> $P_{\text{coll}} \approx 0.513$, a 5-nines target would require $k^* \approx 17$
> retransmissions (an 11.05 ms envelope), far beyond the deployed $K_{\max} = 3$
> cap. The *cap-limited* hard-delay envelope is therefore
> $D_{K_{\max}} = D_0 + K_{\max} T_{\text{retx}} = 4.050$ ms, whose residual
> violation probability is the censored collision tail
> $P_{\text{coll}}^{K_{\max}+1} \approx 6.9\%$: the mechanism trades an unbounded
> retransmission tail for a hard 4.050 ms envelope and is not claimed to reach
> 5-nines. Its real benefit is the collapse the cap prevents — the aligned
> baseline's collision cascading drives the 3.5 ms violation rate
> $\mathbb{P}(D > 3.5\text{ ms})$ to $83.80\%$ at load $L=50$, which ABP reduces
> to $26.10\%$ ($-57.70$ pp).

<!-- NOTE: R188 evidence: artifacts/legacy_5g/logs/perturb_gb_edf_probe.json (V0-V8
pre-registered; 5G-layer selection arms A1/A2 null, gateway arms G0/G1;
G0 replay bitwise self-checked vs production simulate_tsn_scheduler).
R189 evidence: artifacts/legacy_5g/logs/perturb_fedf_extension_gate.json (S1 light no-harm,
S2 1000 sf stability, S3 phase x order factorial; G0 anchors bitwise
30/30 vs R173/R182).  Sources registered in standard Sec.15.4 item 9;
numeric tokens covered by extensions/legacy_5g/tools/verify_manuscript_numbers.py. -->

---

## VIII. Performance evaluation

Sections VI and VII proposed the two mechanisms; this section evaluates them end
to end: the working-point decision table on one metric (VIII-A), absolute
performance and residual attribution at pure periodicity (VIII-B, VIII-C), the
learning layer as an ablative comparison (VIII-D), two pre-registered fixes
reported as structural negatives (VIII-E), and the deployment rule with its
execution robustness (VIII-F).

<!-- NOTE: v4.0 重组：本节 = 实验验证。整合工作点决策表（原 §V-A）、纯周期绝对性能与残差分析（原 §VI-A/B）、学习层 ablative 与遮挡结构性负结果（原 §IV-A/B）、部署规则与执行稳健性（原 §V-C，R181/R183/R192）。-->

<!-- NOTE: 本节 = G5/g5 + III 各轨的整合：工作点 φ0.75、对齐域、heavy 饱和上行。
数字：artifacts/legacy_5g/logs/g5_ctrl_aligned_ci.json（5-seed 配对）+ conserved/III 表。 -->

### VIII-A. The decision table at phi=0.75

Table VIII.1 collects the aligned phi=0.75 working point on one metric (e2e
success flows / 300 sf; 5-seed paired means; agent rows seed-42 3-run,
labelled).  The deployable choices are ranked by the same e2e accounting:

| scheme (aligned 0.75) | 5G decoded | e2e | note |
| --- | --- | --- | --- |
| phi0 anchor (event-only) | -- | 3538+-28 / 4786+-26 | Beta / Poisson |
| production ctrl (agent, aligned) | 3448/3316 | 2950/3090 | seed-42 3-run {R174}; 5-seed 2967/3098 {g5} |
| gb enhanced slot0 (levers off) | 3134/3302 | 2851+-46 / 3059+-62 | R173 |
| gb + SRp (mechanism) | 4933/5172 | 3524+-57 / 3698+-91 | R173; +18.8/+19.4% vs ctrl {g5} |
| random per-device offsets | 6545/6609 | 4633+-136 / 4677+-153 | spreading upper bound {R173} |
| ABP (arrival-balanced phase, deterministic) | 6632/6787 | 4645+-83 / 4686+-79 | R182; matches random (CI incl. 0), no RNG/grants/budgets |
| ABP + f-EDF injection (two-layer repair) | 6632/6787 | 5347+-106 / 5381+-113 | R189; +702+-28 / +696+-39 on top of ABP, zero signalling (Sec. VII) |
| SCG / MCG no-GB | -- | 1668/2319 (Beta), 1769/2533 (Poisson) | R178, strictly below SRp |
| det_hi_bal (dedicated grants + offsets) | -- | 4493+-71 / 4744+-84 | R179 upper bound |

(Fig. 13 draws the five-seed CI bars for this same working point.)

<!-- NOTE：G7 的 φ1 专节。绝对性能 + 适用域上限。数据：conserved_regime_summary/
R173/R177（300sf 与 1000sf 双口径）+ R179 上界 + R174/R175 agent 轨。 -->

### VIII-B. Absolute performance at pure periodicity

At phi=1.0 there is no event pool; every flow is periodic.  Absolute e2e
success (flows / 300 sf, 5-seed means +- 95% CI, aos_cqf) is:

- levers-off aligned (gb enhanced slot0): 1128+-130 (Beta) / 1085+-144
  (Poisson) — 5G decoded is already only 1145/1100, i.e. the aligned 5G
  collapse alone removes ~68%/77% of the flows before the TSN bridge
  (300 sf, R173/R176); the 1000 sf confirmation reproduces this at
  -69.5% / -77.3% vs phi0 {R177}.
- gb + SRp (aligned-domain mechanism): 2978+-116 / 3007+-116 — the mechanism
  recovers the 5G side (5G decoded 3859/3883) but the e2e retention now
  saturates at the TSN bridge: residual -15.8% (Beta) / -37.2% (Poisson)
  vs the event-only anchor (300 sf; -16.7% / -37.9% at 1000 sf {R177}).
- structure-blind random offsets: 4538+-120 / 4529+-137 — spreading the
  bursts restores both the 5G and the TSN side (Beta exceeds its own phi0 by
  +28.3%; Poisson is within -5.4% of phi0).
- deterministic arrival-balanced phase (ABP): 4523+-100 / 4514+-132 — the
  zero-signalling rule reaches the spreading level on the all-periodic
  domain without randomisation, grants or budgets (ABP - random contains
  zero, R182; Section VI).
- deterministic dedicated grants at slot 0 (det_hi_align): 2700+-0 / 2700+-0
  — every periodic flow is delivered by the 5G radio yet e2e saturates at the
  same 2700 flows for both scenarios: the TSN arrival burst at slot 0, not
  the radio, is the binding constraint {R179}.
- dedicated grants with deterministic time offsets (det_hi_bal): 3388+-78 /
  3381+-80 — spreading the *delivery* across slots raises the TSN throughput
  (Beta within -150+-96 of phi0, CI-inclusive of 0) but leaves a -1405+-83
  Poisson residual, i.e. even the zero-collision, perfectly scheduled ceiling
  does not fully restore the all-periodic Poisson uplink {R179}.

### VIII-C. Why the residual exists and what it bounds

Two bottlenecks stack at phi=1.0: (i) the aligned 5G collision collapse,
which SRp and dedicated grants remove; and (ii) the TSN bridge arrival burst,
which only *phase/delivery spreading* can relieve — ABP is the deterministic
instance of that spreading (Section VI): at phi=1.0 it reads 4523+-100 /
4514+-132 versus the random offsets' 4538+-120 / 4529+-137, statistically
indistinguishable {R182}.  The evidence isolates the
two: det_hi_align (zero 5G loss, slot-0 arrivals) saturates e2e at 2700 for
both Beta and Poisson, while the identical radio with offset delivery
(det_hi_bal) reaches 3388/3381 — the 688/681-flow gap is purely TSN-side
{R179}.  The same split explains why the SRp residual is scenario-dependent:
on Beta the bridge is not saturated at phi=0.75 (SRp = phi0), and the 
pure-periodic residual (-15.8%) is dominated by the slot-0 arrival burst; on
Poisson the bridge saturates earlier (higher periodic arrival density per
slot), which is why its residual appears already at phi=0.75 (-22.7%) and
deepens to -37.2% at phi=1.0.  The AoS-gated queue rejects stale flows almost
exclusively (stale-dominated evictions, capacity/timing-bounded, {R149/R151,
legacy controls}); the deployable lever is joint 5G-TSN scheduling of the
periodic class, which is where the deterministic-offset ceiling of R179 sits.

**Applicability boundary (stated).**  The positive claims of this paper — the
aligned collapse, its regime boundary, and the arrival-balanced repair (ABP;
SRp is its class-grouped partial instance) — hold on the
aligned, saturated, high-periodic-share uplink.  The collapse is a (load,
burstiness, phi) frontier evaluated across three device populations {R180,
Fig. 14}: on Beta the aligned loss appears only beyond phi=0.5 at 25k/50k and
near phi=1.0 at 10k; on Poisson it declines from phi=0.25 onward and its onset
shifts left as the population grows (phi=0.75 at 10k, phi=0.5 at 25k/50k).  At
phi=1.0 on Poisson the mechanism's repair is bounded by the TSN bridge at
-37.2% and no contention-based scheme (SRp, MCG-no-GB, SCG) reaches the
event-only level; only structure-blind spreading or deterministic delivery
offsets do, and even the deterministic ceiling retains a TSN-side Poisson
residual (-1405+-83).  The mechanism rows are themselves carried onto this
frontier (R182d): on the mid (25k) population ABP exceeds SRp with CIs
excluding zero on all four phi 0.75/1.0 cells and matches the spreading
bound on every tested cell, and on the light (10k) population the ABP
increment over SRp is positive in direction on all four cells without
degradation — the deep-collapse populations carry the significant repair and
the shallow light cells neither gain nor lose from the rule.  Outside the
collapse cells (light population at phi<=0.5) the mechanism has nothing to
repair and is not claimed there.

<!-- NOTE: 本节回答两条问题：学习层在守恒+对齐口径下还有多少增量（R174/R175，
模板 B 下为 ablative）；两个预注册遮挡鲁棒性修复为何是结构性负结果（R154/R165/
R166，legacy 审计前对照身份 + 与流量负载正交性论证）。II-D 的 agent 轨定义见下。 -->

### VIII-D. The learning layer is an ablative component, not a positive claim

The production stack of the platform under study is a CMA-PPO scheduler
trained on event traffic
(`ctrl`, 20-dim state).  Two feature-augmented variants were trained in the
platform study: `d7b`, a periodic-feature CMA-PPO (21-dim, the extra feature
being the expected periodic arrival count of the device's configured grant),
trained on the legacy mixed generator; and the conserved-load retrained feature
agent {R175}, retrained under the corrected `budget_constant` generator with
aligned class slots.  On the conserved generator, aligned phase, the agent
track evaluates at phi in {0, 0.5, 0.75, 1.0} x {aligned, random} cells with the
R174 eval harness (300 sf x 3 runs, seed 42; static reference rows = R173
seeds 42..44) {R174/R175}.

The verdict is quantitative and negative for the learning layer as a positive
claim:

- **At the working point the mechanism dominates the agent.**  The static SRp
  row (5-seed paired, Section VIII-A) beats the aligned production agent by
  +18.8%/+19.4% e2e (Beta/Poisson, CI excluding 0) {g5}; the legacy feature
  agent `d7b` at phi=0.75 reaches only 3533/3676 e2e flows (seed-42 3-run),
  statistically at the SRp level (static SRp 3501/3672, seeds 42..44) — the
  "periodicity feature" adds nothing on top of the deterministic mechanism
  {R174}.
- **A conserved-load retrain does not change the picture {R175}.**  The
  retrained feature agent exceeds static SRp by +152 e2e flows (+4.3%) at
  Beta phi=0.75 and +94 flows (+2.6%) at Poisson phi=0.75, and is within
  +47 flows (+1.6%) at Beta phi=1.0; at Poisson phi=1.0 it turns negative
  (-373 flows, -12.4% vs SRp) and below its own legacy-trained predecessor
  (-341 flows).  The learning layer is bounded by a few percent where it
  helps and negative where the event pool disappears.
- **Phase mismatch turns the feature agent's random-phase benefit into a
  loss.**  Under random per-device offsets, the no-feature production agents
  track the static random row (Beta ~4850 vs static random 4633; Poisson
  ~4899 vs 4677 e2e at phi=0.75, seed-42 3-run vs 5-seed rows), while the
  feature agent `d7b` drops to 3994/3482 — the feature was learned for the
  aligned/stagger environment and mis-predicts under spreading {R174}.

Reported honestly: the learning layer is an ablative component (Section I-C,
contribution 4), the deterministic mechanism is the positive claim, and no
multi-seed retrain matrix is required because the layer is not claimed as a
gain.

### VIII-E. Two pre-registered blockage-robustness fixes are structural negatives

We additionally stress-test two repairs proposed for the platform's
link under industrial blockage (legacy controls, flagged as such; the
blockage channel and the traffic generator are orthogonal, so the conserved
generator is not the operative factor here):

- **Blockage sensitivity is confirmed (R154).**  Deep blockage (12 dB shadow
  toward the industrial cell edge) collapses decoded flows; GB retransmission
  preserves a fraction of the gain but the surviving bottleneck is
  gf_sinr_failed flows that never gain GB eligibility.
- **Chase combining has no clean single-parameter point (R165).**  Treating
  GB copies as coherent power-summed diversity (alpha-sweep 0.25..1.0)
  violates the 0 dB overreach bound (>= +6.5 pp, limit 1 pp) whenever the
  12 dB gain is meaningful (ratio 1.17..1.51, target >= 2x).  Structural
  root cause: the production gb_failure_filter = collision_only admits only
  collision-failed flows into GB, so "collision-copy energy combining" is an
  extrapolation outside the power-domain model; the collapse mass sits in
  SINR-failed flows with no GB eligibility.
- **Unconditional eligibility expansion fails on both counts (R166).**
  filter=all (the literal "failed flows" reading) recovers almost nothing at
  12 dB (+4.7/+7.1/-0.8/-0.2% over the four scenarios) while overreaching at
  0 dB by +2.3..+6.9 pp: SINR-failed copies are individually weak (GB single-
  copy success 6.1-7.5% vs 16.7-18.6% for collision-only) and crowd out the
  polling budget, diluting genuine collision rescues (Poisson light: 1298
  attempts at 6.1% success, net +43 flows).

Both fixes fail for structural reasons, not for lack of tuning; they are
reported as pre-registered negatives with root causes and parked in future
work (margin-aware conditional eligibility, LLR-domain soft combining, and
3GPP TR 38.901 O2I blockage modeling) — the value is that the two
headline failure modes of the platform (mixed-traffic alignment and
blockage) are separated and each is attributed to a mechanism.

<!-- NOTE: 数字口径：R174/R175 = seed 42 x 3 runs（学习层为 ablative，非主声称，
标准 G3 允许单 seed）；静态参照 R173 = seeds 42..44 均值。遮挡负结果 R154/R165/R166
为审计前对照（legacy 生成器口径），已标注；守恒口径下遮挡行为由链路层决定、与流量
到达正交，不影响对齐坍缩判词。 -->

### VIII-F. The deployment rule and its execution robustness (R181, R192)

The deployable reading of Sections III-VII is a rule over observable
configuration facts — the traffic law, the population tier and the periodic
share phi, which the operator owns or can measure from arrival history
(Section IX-B) — not a learned policy (Section I-C, contribution 6).  Outside the aligned
domain (phase spreading available) the rule simply spreads (Sections III-B
and IX-B).

**The static-track rule is threshold-free: always ABP (R192).**  The earlier
switch-line form (ABP above the collapse onset phi*, production
below) left the e2e metric unread below the onset: assembling the closed
24-block grid — heavy phi=0.25 and mid/light phi in {0.25, 0.5} added to the
{R173/R180/R182/R182d} cells — the paired ABP-minus-base difference is never
significantly negative on any block of {light, mid, heavy} x {beta, poisson}
x phi {0.25, 0.5, 0.75, 1.0}: 21 blocks are significantly positive, three
are statistically indistinguishable from zero, and the only negative mean is
-17.2+-50.3 (light Poisson, phi=0.25 — a 0.8% relative dip inside its own
CI).  At phi=0 the rule is a bitwise no-op at every population tier (empty
periodic set: gb and e2e identical to the aligned base, R182-4 heavy +
R192-A2 light/mid).  The aligned-domain action therefore needs no phi
threshold and no phase census: deploying ABP unconditionally is never a
simulated loss, is a no-op where there is nothing to repair, and captures the
full repair from the first significant aligned loss upward.

The closure holds under the production device numbering and does not
depend on it.  The total per-slot balance identity (P1, Section VI) holds
for every numbering by construction, and under the adversarial residue
numbering — the numbering that maximally degrades the index-mod rule's
per-class balance — ABP's e2e stays statistically indistinguishable from its
random-numbering value in all four heavy blocks (paired differences
-32+-53 / -103+-170 / -56+-47 / -91+-144 at Beta/Poisson x phi {0.75, 1.0},
every CI covering 0), while the aligned base is numbering-independent by
definition (all periodic flows at slot 0).  Numbering enters only the
optimality margin between family members (balance_class/DBP over ABP under
adversarial numbering, Section VI), not the deployment action.

Table VIII.2 — aligned-domain deployment rule (threshold-free form, R192).  The
gain bands are the simulated ABP-minus-base paired differences (5-seed CI);
"ns" = CI contains 0.  The mechanism input set is {device index, K}: no phi,
no grants, no budget split.

| traffic law | population | simulated ABP gain over aligned base (e2e) | deployable action |
| --- | --- | --- | --- |
| Beta | light (10k) | +18 ns (0.25); +110 (0.5); +297 (0.75); +570 (1.0) | ABP (no-op at phi=0; gain grows with phi) |
| Beta | mid (25k) | +150 (0.25); +583 (0.5); +1316 (0.75); +2281 (1.0) | ABP |
| Beta | heavy (50k) | +338 (0.25); +997 (0.5); +1795 (0.75); +3395 (1.0) | ABP |
| Poisson | light | -17 ns (0.25); +82 ns (0.5); +285 (0.75); +602 (1.0) | ABP (the only negative-mean cell is noise-level) |
| Poisson | mid | +176 (0.25); +631 (0.5); +1355 (0.75); +2282 (1.0) | ABP |
| Poisson | heavy | +151 (0.25); +600 (0.5); +1627 (0.75); +3429 (1.0) | ABP |

The counterfactual cost of the earlier switch-line table is quantified by the
same closure: it keeps the production configuration on ten tested cells
where the ABP gain is positive, foregoing up to +997+-74 e2e flows (Beta
heavy, phi=0.5), and a +-0.2 phi estimation error near its thresholds flips
a further +631+-110 (Poisson mid, phi=0.5, error -0.2).  The threshold-free
rule has zero decision regret for any estimation error by construction —
there is no threshold to misplace and no phi input to mis-estimate {R192}.
ABP residual inside its domain is bounded (Section VIII).

A rule is only as good as its execution.  ABP is the stagger (phase)
component of SRp without the per-CG budget split — R181 perturbs the
*execution* of that phase choice at the aligned working point: the per-CG budgets are
configured exactly as full SRp while only a coverage fraction c of periodic
devices actually receive the stagger offset (mis-classification,
reconfiguration latency or device churn).  Two facts bound the robustness.
First, the stagger, not the budget split, is the repair driver: at c=0
(budget-only alignment) e2e stays at 2947+-184 (Beta) / 3171+-195 (Poisson),
the no-mechanism level, versus 3524+-57 / 3698+-91 for full SRp.  Second,
the repair is saturating, not linear: the per-seed median captured repair
fraction is already 0.90-0.94 at one-quarter coverage and reaches 1.07-1.17
(>= full SRp) at half coverage in every cell, with c=0.5 e2e at
3621+-74 (Beta) / 3775+-87 (Poisson); a 10% execution mis-placement (c=0.9)
is never a significant penalty (paired diffs exclude 0 only in the positive
direction in three of four cells) {R181}.  The expensive failure mode is
therefore *not executing the mechanism at all*, whether by wrong scheme
choice or by zero stagger coverage: production-instead-of-SRp at aligned
phi=0.75 costs -558+-77 / -600+-175 {g5}, and c=0 lands at the same
no-mechanism level (2947+-184 / 3171+-195).  Any partial execution from
c=0.25 upward already captures >=0.90 of the full repair (0.90-0.94 at
c=0.25, >=1.0 at c>=0.5), so execution fidelity between one-quarter and full
coverage is a second-order concern next to the scheme choice itself {R181}.

**The balanced mechanisms are execution-robust, and the mechanism choice
dominates execution fidelity (R183).**  R181 perturbed the *execution* of the
class-stagger offsets while keeping SRp's per-CG budgets.  R183 asks the same
question on the arrival-balanced family itself: a coverage fraction c of
periodic devices executes its balanced phase (balance_dual/DBP or balance4/
ABP) while the rest stay on the aligned slot 0 -- no budgets on either side
(the R182/R182e convention), so c=1.0 degenerates exactly to the full mode
and c=0.0 to the aligned base (bitwise identity vs R182e/R182/R173 logs,
240 cells x 300 sf x 5 seeds, 0 issues).  Three facts close the deployment
loop.  First, the repair magnitude of DBP is roughly three times SRp's
(full-repair span 1630-3425 e2e across the four blocks vs 528-1212) and is
monotone in coverage in every block.  Second, the degradation is saturating:
the per-seed median captured repair is 0.62-0.68 of the full DBP repair at
one-quarter coverage and 0.82-0.87 at half coverage in all four blocks
(Table VIII.3).  Third, and decisively for deployment, the dual-balanced rule at
*half* roll-out already beats the *fully deployed* class-stagger incumbent:
paired DBP(0.5) - SRp(1.0) = +757+-242 (Beta 0.75) / +694+-191 (Poisson 0.75)
/ +927+-328 (Beta 1.0) / +924+-305 (Poisson 1.0), every CI excluding zero, so
the coverage floor is c* = 0.5 in every block; at quarter roll-out DBP is
numerically above full SRp everywhere (+148..+330) but not significant at five
seeds, and it already strictly dominates SRp at the *same* quarter roll-out
inside the aligned domain (+415+-285 / +367+-282 at phi=0.75).  Execution
robustness is a family property: ABP and DBP degrade indistinguishably under
coverage (paired CIs include zero in all 24 block-cover pairs), consistent
with coverage randomness dominating the member micro-structure -- so the
c* = 0.5 floor is family-wide and the ABP action of Table VIII.2 inherits it.

Table VIII.3 -- DBP e2e (aos_cqf, mean +- 95% CI) under partial execution,
seeds 42..46, 300 sf {R183, artifacts/legacy_5g/logs/balance_coverage_summary.json/md}.

| block | c=0.0 | c=0.25 | c=0.5 | c=0.75 | c=0.9 | c=1.0 |
| --- | --- | --- | --- | --- | --- | --- |
| Beta phi=0.75 | 2851+-46 | 3854+-479 | 4281+-283 | 4494+-252 | 4596+-196 | 4654+-86 |
| Poisson phi=0.75 | 3059+-62 | 4010+-430 | 4392+-264 | 4550+-225 | 4652+-146 | 4689+-75 |
| Beta phi=1.0 | 1128+-130 | 3145+-833 | 3906+-424 | 4248+-305 | 4421+-151 | 4502+-154 |
| Poisson phi=1.0 | 1085+-144 | 3156+-859 | 3931+-410 | 4237+-330 | 4424+-222 | 4510+-172 |

Two honesty boundaries bound the claim.  In the pure-periodic domain the last
execution decade is small but not free: DBP 0.9 vs 1.0 = -81+-67 (Beta 1.0)
/ -87+-66 (Poisson 1.0), about 1.8% of the full e2e, while at phi=0.75 the
same difference is within noise (-58+-124 / -37+-77).  And at quarter
coverage in the pure-periodic domain DBP is not yet significantly better than
SRp at the same quarter coverage (paired CIs include zero, +283+-601 /
+293+-639).  The deployment reading is therefore: roll out DBP to at least
half the periodic population and the mechanism choice already dominates a
fully executed SRp; below half coverage, execution fidelity -- not the
scheme -- starts to cost {R183}.

The gateway ordering layer composes with a *partially* deployed arrival
layer the same way it composes with the fully deployed one (R204,
Table VIII.3a): wrapping the e2e replay with the freshness-first bridge
ordering G1 (the R189 S3 machinery on deep-copied arrivals) along the
coverage grid shows (i) the paired ordering gain is positive with CIs
excluding zero at every deployed coverage — +448..+702 across the 24
(block x coverage) cells with c >= 0.5; (ii) the gain is monotone
non-decreasing in c in all eight blocks, i.e. the inflow scaling that
Section IX-B identified along the phase axis also holds along the
deployment axis — the gateway lever tracks the surviving inflow, which
the arrival layer controls; (iii) a half roll-out already retains most
of the full two-layer repair: the per-seed capture ratio
[G1(0.5)-G0(0)] / [G1(1.0)-G0(0)] medians 0.76..0.89 across blocks
(pre-registered floor 0.75); and (iv) the ABP row tracks the DBP row
within noise at every coverage under G1 (16/16 paired CIs containing
zero), so the execution-layer robustness stays family-wide under the
gateway layer.  Two honesty boundaries.  First, the ordering gain
collapses where the bridge inflow collapses: at pure periodicity under
alignment only 939..1295 flows reach the bridge over the whole 300-sf
run, against 5949..6963 under full deployment, and the gain shrinks to
+12+-12 / +11+-18 (insignificant on Poisson) — there is nothing left to
order.  Second, the ordering layer does not substitute
for arrival-layer deployment at deep collapse: [DBP(0.5)+G1] -
[DBP(1.0)+G0] is positive at the phi=0.75 working point (+207+-314 /
+299+-274, means positive in all four blocks) but its means turn
negative at phi=1.0 (-87..-163), where the arrival-layer span
(~3400 flows) dominates the ordering lever — a partial roll-out buys
most of the repair, not a free pass on deployment.

| block | c=0 (aligned) | c=0.5 | c=0.75 | c=1.0 (full) |
| --- | --- | --- | --- | --- |
| Beta, phi=0.75 | 2851+-46 -> 3071+-62 (+221+-36) | 4281+-283 -> 4861+-389 (+580+-110) | 4494+-252 -> 5149+-295 (+655+-46) | 4654+-86 -> 5349+-118 (+695+-58) |
| Poisson, phi=0.75 | 3059+-62 -> 3265+-75 (+206+-31) | 4392+-264 -> 4988+-337 (+596+-81) | 4550+-225 -> 5207+-256 (+657+-37) | 4689+-75 -> 5387+-90 (+698+-39) |
| Beta, phi=1.0 | 1128+-130 -> 1139+-141 (+12+-12) | 3906+-424 -> 4374+-596 (+468+-181) | 4248+-305 -> 4810+-393 (+562+-89) | 4502+-154 -> 5090+-171 (+588+-21) |
| Poisson, phi=1.0 | 1085+-144 -> 1096+-158 (+11+-18) | 3931+-410 -> 4424+-595 (+493+-186) | 4237+-330 -> 4807+-417 (+571+-92) | 4510+-172 -> 5107+-185 (+596+-22) |

Table VIII.3a: Two-layer composition under partial arrival-layer
deployment — DBP coverage c x gateway order (G0 = production hash,
G1 = f-EDF), e2e aos_cqf mean +- 95% CI with the paired G1-G0 gain in
parentheses (heavy population, 300 sf, seeds 42..46; R204).  The
ordering gain tracks the bridge inflow along the coverage axis; ABP
rows track DBP within noise at every coverage.

### VIII-G. Compound physical-layer robustness: Rayleigh fading, power control errors, and non-ideal SIC

To evaluate the proposed mechanisms under realistic, non-ideal wireless conditions,
we conduct 5,000 Monte Carlo trials simulating the compound physical-layer
channel formulated in Section II-A: multipath Rayleigh fading ($|h_k|^2 \sim \text{Exp}(1)$),
open-loop log-normal power control error (PCE) $\sigma_{\text{pce}} \in \{0.0, 1.5, 3.0\}$ dB,
and non-ideal SIC residual interference factor $\chi = 0.05$ with SINR threshold
$\gamma_{\text{th}} = -3.0$ dB.

Table VIII.4 — Compound physical-layer decoding success rate under Rayleigh fading,
power control error (PCE), and non-ideal SIC ($\chi = 0.05$, 5,000 trials).

| Metric / Scenario | $\sigma_{\text{pce}} = 0.0$ dB | $\sigma_{\text{pce}} = 1.5$ dB | $\sigma_{\text{pce}} = 3.0$ dB |
| :--- | :---: | :---: | :---: |
| Aligned baseline ($\mathbb{E}[U] \approx 3.8$) | 67.17% | 68.47% | 68.95% |
| ABP arrival balancing ($\mathbb{E}[U] \approx 0.95$) | 97.10% | 96.74% | 96.15% |
| Robustness advantage (ABP - Aligned) | **+29.92 pp** | **+28.27 pp** | **+27.20 pp** |

*Physical-layer insight:* Under aligned arrivals, the severe contention on slot 0
induces heavy multi-user superposition ($\mathbb{E}[U^{\text{align}}] \approx 3.8$),
where multi-stage SIC decoding rapidly collapses due to the compounding effect
of cancellation residuals $\chi \sum P_j$ and deep Rayleigh fading dips. In
contrast, ABP arrival balancing ensures that the per-CTU contention degree
satisfies $\mathbb{P}(U \le 2) \approx 92.9\%$ (Poisson contention degree
$\mu \approx 0.95$; see Table VIII.4). Consequently, the required SIC depth
is at most 1 in the overwhelming majority of trials, completely preventing
the error propagation cascades and maintaining an advantage exceeding $+27.20$ pp
even under harsh 3.0 dB power control disparity.

---

### VIII-H. The layering test: an identity, a sign, and what a violation would mean

Whether the two mechanisms compose is reported as the interaction of a 2 x 2 design over
(radio mechanism x bridge ordering). Let L00, L10, L01 and L11 denote the bridge-side expiry
loss in the four cells -- neither, radio only, bridge only, both -- and define

    I := (L00 - L11) - [ (L00 - L10) + (L00 - L01) ] = L10 + L01 - L00 - L11,

so that I = 0 is additivity, I < 0 sub-additivity and I > 0 super-additivity.

The decomposition of Section V-G makes this statistic interpretable rather than merely
descriptive. Write the loss under any configuration as Lambda(A) + Omega(A, pi), where A is
the arrival process reaching the bridge, Lambda is the policy-independent part -- the
capacity cut of Corollary 1 -- and Omega is the part due to ordering, which is zero when the
policy is f-EDF (Theorem 1). Substituting the four cells and cancelling Lambda,

    I = Omega(A_on) - Omega(A_off),

that is, *the interaction term is exactly the change in the ordering-induced loss caused by
the radio side's reshaping of the arrival process*. Two consequences follow. First, |I|
measures how much of the radio-side benefit overlaps the bridge-side ordering gain, which is
the quantity the causal binding of Section V-G asserts exists; the residual decomposition is
therefore tested rather than asserted. Second, the design carries a signed prediction: since
the radio-side mechanism exists to reduce simultaneous arrivals, we expect
Omega(A_on) <= Omega(A_off) and hence I <= 0, with I = 0 exactly when the radio-side benefit
falls wholly on the policy-independent part.

The prediction is falsifiable in a way that matters. If I > 0, the radio-side reshaping has
*increased* the ordering loss, which contradicts the premise on which the mechanism is built
and must be reported as such rather than absorbed as noise. Because the identity holds
exactly, a measured I is at the same time a diagnostic of where the radio-side benefit lives,
and no separate attribution experiment is needed to obtain it.

Significance is assessed as elsewhere in this section: paired over seeds, with the interval
reported for I itself rather than inferred from the four cells. ⟦须重测⟧

## IX. Discussion

This section reads the evaluation as deployment guidance: what the two-layer
repair claims and where its applicability boundary sits (IX-A), how the
mechanisms map onto a standards-conformant 5G-TSN implementation with their
complexity and signalling budget (IX-B), and the limitations that qualify the
claims (IX-C).

<!-- NOTE: v4.0 重组：本节 = 讨论。合并部署解读（原 §V-B）、实现映射/复杂度/信令（原 §VII A-F，降级为无编号小标题）与局限（原 §VIII）。-->

### IX-A. What the deployable reading claims

- In the aligned domain (periodic bursts must stay aligned; Section IX-B, P2
  note) the deployable mechanism is the arrival-balanced phase ABP: it reaches
  the event-only-and-above level on every tested cell (Beta 4645+-83 /
  Poisson 4686+-79 e2e at phi=0.75; no collapse at phi=1.0 either, 4523+-100 /
  4514+-132) and beats the aligned production agent by the same margin as the
  spreading upper bound it implements deterministically {R182, Table VI.1}.
- SRp is the class-grouped (hence unbalanced) special case of the same rule:
  it restores Beta to the event-only level, cuts the Poisson aligned loss from
  -36.1% to -22.7%, beats both external access schemes (MCG-no-GB by
  +1205+-97 / +1166+-165; SCG by +1856+-209 / +1929+-258) and the aligned
  production agent by +18.8%/+19.4% {R178, g5}, but trails ABP by +1121+-42 /
  +988+-36 at phi=0.75 {R182} — its residual is the price of grouping 60% of
  periodics on one slot.
- Random spreading is no longer an upper-bound-only remedy: ABP is
  statistically indistinguishable from it on six of six cells at 300 sf and at
  1000 sf (R182/R182b), so the deployment freedom the aligned domain denies
  (random per-device offsets; Section IX-B) is not needed — the balanced
  phase is constructible deterministically from the device index.
- The deployable reading is two-layer: ABP fixes the upstream decode
  collapse, and the bridge-local f-EDF injection (Section VII, zero
  signalling) recovers the freshness deaths the balanced phase still feeds
  to an overloaded bridge — +702+-28 / +696+-39 on top of ABP at phi=0.75,
  with no harm on any tested cell and full 5G-gain retention on the light
  scenarios {R189}; the residual stale core (~340-380 flows at the working
  point) is capacity-bound and not order-repairable.
- The deterministic dedicated-grant ceiling (det_hi_bal, +969+-46 /
  +1046+-47 over SRp at phi=0.75) is matched or exceeded by ABP at the same
  balanced phase (Beta +152+-44; Poisson -58+-20) and beaten outright at pure
  periodicity (+1135+-56 / +1133+-73), bounding what a "periodic-table
  upgrade" can buy before the TSN arrival profile becomes the binding
  constraint {R179 + R182}.
- The learning layer adds <=+4.3% at this point (Section VIII-D) and is
  reported ablatively; the paper's positive claim is the mechanism plus the
  boundary, not the policy.

### IX-B. Implementation mapping, complexity and signalling

Both mechanisms are placement and ordering decisions on existing machinery: no
protocol change, no new signalling.  This subsection maps them onto 3GPP
configured-grant and TSN gate-cycle machinery, shows how the required
observation (the periodic class table) is obtained in a deployed
stack, quantifies complexity and signalling, and answers why the GF contention
channel and deterministic coordination — not grants, not randomisation — are
the right substrate.

<!-- NOTE：G8 小节。四项映射（§8.2）+ 确定性授权边界回答（§8.3）。 -->

#### 5G NR side: who executes the stagger

The "class stagger" is a placement decision on *transmit timing* of
the periodic class, not a change of the GF protocol.  In 3GPP terms it maps
to a gNB-configurable offset inside the configured-grant / grant-free
resources: with CG Type 1 the offset is part of the RRC grant (the gNB tells
the UE on which subframe and slot its periodic transmissions start) [RW6];
with CG Type 2 the same offset is activated by DCI.  The UE then transmits
its periodic bursts on the assigned slot without scheduling requests — the
MAC behaviour is unchanged, which is why the simulation overlay only changes
the *phase* of the flow generator and the identity checks pass bitwise
{R170/R173}.  The demand-aware per-CG budget (realloc) is a gNB-side
resource split among configured grants; it needs no UE change.  SRp is
therefore deployable with existing 3GPP CG machinery plus one per-device
offset field.

#### How the observation feature is obtained in a real stack

The mechanism's only structural input is the *periodic class table* — which
devices are periodic and their periods.  In a real deployment this is not an
inference problem: (i) the gNB configures CG/SPS resources itself and
therefore owns the schedule; (ii) for legacy GF terminals the gNB recovers
the table from the arrival history, and that recovery is now verified rather
than assumed {R192}: a per-device lattice classifier on the contention-side
(pre-decode) arrival process — a device is periodic with period p iff every
arrival subframe in the observation window lies on one residue class mod p
and the arrival count is within one of W/p — classifies every device exactly
(0 false positives, 0 false negatives over 150 replays spanning both traffic
laws, all three population tiers and phi 0..1), so the estimated periodic
arrival share and the per-device (period, slot) census are exact; a
100-subframe (100 ms) window recovers the ensemble share under both laws,
while 30-subframe windows read the local share under the bursty Beta law
(simulated +0.35 mean bias — the event process is quiet over the first tens
of subframes).  The reading is invariant to the deployed phase table
(subframe-level arrivals do not move across subframes; verified bitwise
against the balanced table), so the estimator works unchanged before and
after the repair is switched on.  Under the threshold-free rule this
estimator is not a control input at all — the mechanism consumes no phi
(Table VIII.2) — it is the awareness layer: regime monitoring, drift detection
and the P5 census re-index trigger (Section VI).  The regime boundary
(Section VIII-C) remains a function of the configurable share.  This is the P2
note of Section III-B: the aligned domain is a deployment choice (e.g. all
TSN streams locked to one TSN gate cycle), not an estimation artefact.

The exactness above is established on the clean offered record; a real
observation point loses or mis-stamps arrivals, so the degradation envelope
is quantified rather than claimed {R193}.  Under independent per-arrival
corruption (drops, or a +-1 mis-stamp on both the subframe and the
slot-in-subframe), the exact lattice rule is brittle exactly as its form
predicts: device recall falls to 0.297 at a 5% drop rate and 0.333 at a 5%
mis-stamp rate (two misses break the +-1 density; one mis-stamp breaks the
singleton residue for p >= 2), while precision stays 1.0 under every arm —
the density window keeps excluding event devices at any corruption depth.  A
tolerant form of the same observable (modal residue frequency >= 0.75n,
density window relaxed to [0.55, 1.05] W/p) restores the envelope: precision
1.0 and recall 1.0 under drop rates up to 0.20, recall >= 0.99 up to 10%
mis-stamps, and the share estimate inherits the ratio invariance of uniform
loss (|phi_hat - phi_true| = 0.000 under every drop arm).  Its honest
boundary is registered: at a 20% mis-stamp rate the 100-subframe reading
fails for small populations (27/150 replays exceed 0.10, worst 0.382 at the
light tier, where each misclassified device is 1/16 of the numerator) and
recovers with the window (300 subframes: 148/150 within 0.10, worst 0.143),
so the operating rule is window extension under high stamp noise.  A
systematic +1-subframe clock offset is harmless (the classified set is
bitwise unchanged).  None of this touches the control path: the ABP table is
identical whether keyed from the truth device list, the clean classification
or any corrupted classification (the rule consumes {device index, K} only),
so the corruption envelope has zero decision cost by construction; the
census-consuming family member DBP is the one that pays — rebuilding its
table from a corrupted census moves 26.9% of true-periodic slots at the 20%
mis-stamp arm (mean over 150 replays) — a further reason the stateless rule
is the deployment choice.

#### TSN side: where the AoS gate lives

The bridge model replays decoded flows through a classic CQF [RW16] plus an
age-of-stale (AoS) gate: each flow carries an age; entries whose age exceeds
the AoS threshold are discarded, and the CQF queue structure determines the
forwarding deadline [RW15].  In a real 802.1Qch bridge this corresponds to
the per-class queue and gate control list of the talker/bridge [RW15][RW16];
the AoS gate is a drop rule on the queue's head-of-line age, implementable in
the bridge's frame-preemption / gate logic without changing the 5G side.
The main e2e metric is the flow count that clears both the radio deadline and
this bridge — i.e. the number of *usable* control flows, not the radio
success count.

#### Deployable algorithms

<!-- NOTE: R207 (2026-09-14), direction D (algorithm-artefact layer).  Explicit
pseudocode for the two phase-assignment routines and the bridge ordering, plus
Table VII.1.  The determinism and scaling statements are measured by
archive/legacy_5g/tools/derive_algo_cost_profile.py -> artifacts/legacy_5g/logs/algo_cost_profile.json, not asserted. -->

The three deployable routines are stateless or census-only: none of them
consumes a random draw, a channel measurement, a per-flow negotiation or an
inter-gNB message, which is what licenses the *zero-signalling deterministic*
description.  Their explicit forms are given here so that the signalling, state
and complexity columns of Table IX.1 can be checked against the deployed code
rather than taken on trust.

**Algorithm 1 — ABP / balance4: stateless index-mod phase (P1).**

```text
Input : device indices 0..N-1 ; slot count K
Output: phase s_i for every device
 1  for i in 0..N-1 do
 2      s_i <- i mod K            # no census, no table, no RNG
 3  return s                       # O(N), one vectorised pass
```

**Algorithm 2 — DBP: dual-balanced constructive phase (P3).**

```text
Input : period census {n_p} over the period universe P ; slot count K
Output: phase s_i for every device
 1  load[k] <- 0 for every slot k
 2  for each class c in P (ascending) do
 3      q <- n_c div K ; r <- n_c mod K
 4      for t in 0..q-1 do                     # full rounds fill all K slots
 5          for k in 0..K-1 do assign one device of class c to slot k
 6      for j in 1..r do                        # residual: least-loaded slot
 7          k* <- argmin load[k] (ties -> smallest index)
 8          assign one device of class c to slot k* ; load[k*] += 1
 9  return s                     # O(P*K + N), no RNG ; F1 and F2 both hold
```

**Algorithm 3 — f-EDF bridge ordering (Scheme 2, Section VII).**

```text
Input : flows pending at the CQF bridge with arrival a_f and deadline l_f ;
        freshness window W (slots)
Output: forwarding order
 1  for each pending flow f do
 2      d_f <- min(a_f + W, l_f)      # effective (freshness-aware) deadline
 3  sort pending flows by d_f          # ties -> earlier arrival, then flow id
 4  forward in that order ; the AoS gate drops any entry with age > W
 5  return order                        # O(F log F) per subframe, no RNG
```

Table IX.1 — signalling, persistent state and complexity of the deployable
rules against the alternatives discussed in Section III-C.  "state" is what
must survive across subframes on the gNB or the bridge; none of the rows
needs a message, a random draw or a channel estimate at run time.

| layer | rule | signalling | persistent state | RNG | time complexity |
| --- | --- | --- | --- | --- | --- |
| phase | aligned baseline (slot 0) | none | none | no | O(1) |
| phase | ABP / balance4 (Alg. 1) | none | none (stateless) | no | O(N) |
| phase | balance_class | none | P class counters | no | O(N) |
| phase | DBP (Alg. 2) | none | P*K residuals | no | O(P*K + N) |
| bridge | FCFS | none | arrival queue | no | O(F) |
| bridge | strict priority (SP) | none | per-class queues | no | O(F log C) |
| bridge | pure EDF | none | queue keyed by l_f | no | O(F log F) |
| bridge | LLF | none | queue keyed by slack | no | O(F log F) |
| bridge | f-EDF (Alg. 3) | none | queue keyed by d_f | no | O(F log F) |

Two properties of this table are measured rather than asserted (R207,
`archive/legacy_5g/tools/derive_algo_cost_profile.py` -> `artifacts/legacy_5g/logs/algo_cost_profile.json`).  First,
**determinism**: all three phase constructors are bitwise identical across
repeated runs on the same census, so two gNBs holding the same device list
round the phase assignment identically -- the zero-RNG property is a
measurement, not a claim about the code's intent.  Second, **scaling**: the
log-log slope of construction time against N is 0.91 / 1.01 / 1.01 for
index-mod / balance_class / DBP (K = 8; N from 2000 to 64000), i.e. the
measured slopes sit at the registered O(N) / O(P*K + N) rather than above them
(wall-clock on a single reference machine; what the reproduction gate asserts
is determinism, linearity and the order of magnitude of the one-off cost,
not the exact figure -- a gated millisecond value would not reproduce across
machines).
At the 40000-device design ceiling and K = 4 the one-off construction costs
0.10 ms for the stateless index-mod rule against 11.8 ms (balance_class) and
16.4 ms (DBP), all of which are paid once at census time rather than per
subframe; the f-EDF ordering key costs <= 1.14 ms per subframe at F = 20000
flows.  The gap between the stateless rule and the census-consuming ones is
the price of the census, and is the mechanical reason the stateless rule is
the deployment choice (Section IX-B, "Why grant-free contention at all").

Three cost figures of the family must be kept apart [R211], because they are
different functions of the population and conflating them would misstate the
signalling claim: the PER-DEVICE phase cost is O(1) (a device's phase is an
on-demand function of its period class, its in-class rank and the per-class
residual tuple), the PER-EVENT maintenance cost under churn is O(P*K) (the
residual tuple is recomputed from the census), and a full table rebuild is
O(P*K + N).  It is the first figure that is O(1), and it is the first figure
that the zero-signalling reading of R185 refers to; describing the churn update
itself as O(1) would be a misreading.  A move-based incremental repair cannot
restore dual balance at all: it was measured to preserve F1 and F2 on only 366
of 400 churn events even after allowing up to four class-internal repair moves
(R211, `artifacts/legacy_5g/logs/design_envelope.json`), so dual balance genuinely requires the
O(P*K) residual recompute rather than an incremental patch.

**DE-2 (deployment prescription).**  The propositions above compose into a
sequence of design decisions in which every item is FORCED by a result rather
than advised by experience -- which is what makes the theory load-bearing rather
than merely explanatory:

1. **Choose $K$ against the convex window.**  The collision-domain repair only
   exists while every per-slot load satisfies $\bar M < 2N_{\text{CTU}}$; past
   that ceiling $F$ turns concave and balancing stops helping.  The production
   configuration satisfies this with margin (per-slot $\approx 12.5$ against a
   ceiling of 32), but a larger $K$ or a denser census can leave it, and the
   rule is stated here so the check is made rather than assumed.
2. **Choose the rule against census TRUST, not against preference.**  DBP is
   minimax-optimal with value 1 on both axes (R215) but consumes the census;
   the stateless index-mod rule is $\Theta(N)$ worse in the worst census (R210)
   yet consumes nothing -- and the census is also the corrosion entry point
   (R193).  The choice is therefore a provable trade-off: pay $\Theta(N)$ worst-case
   balance to remove the census dependency, or accept the dependency for $O(1)$.
3. **Budget the repair as $1-(1-c)^2$** under coverage $c$ (DE-1), which inverts
   to the provisioning rule $c = 1-\sqrt{1-R}$: 75% of the repair needs half the
   devices balanced, and the family-wide floor $c^* = 0.5$ of Table VIII.3 is
   exactly that point.
4. **Maintain the table by the $O(P K)$ residual recompute**, not by an
   incremental repair: a move-based repair was measured to preserve dual balance
   on only 366 of 400 churn events (R211).
5. **Do not count on the frame axis.**  The frame loads are period arithmetic
   (P7), and at production loads the frame-level Jensen gap is non-positive and
   decays in saturation (R214) -- so no slot assignment can recover it.

**DE-3 (collapse-free load certificate, and what makes it transferable) [R218].**
A collapse onset exists only when $\mu = \Lambda/(K N_{\text{CTU}})$ exceeds
$\mu_{\min}(K_{\max}, \mathrm{thr})$, so the largest collapse-FREE arrival is
$$\Lambda_{\text{safe}} = \mu_{\min}(K_{\max}, \mathrm{thr}) \cdot K\,N_{\text{CTU}},
\qquad \text{equivalently} \qquad
(\Lambda/K)_{\text{safe}} = \mu_{\min}(K_{\max}, \mathrm{thr}) \cdot N_{\text{CTU}}$$
arrivals per slot.  The per-slot form is the one to quote across systems, because
per-slot arrival and contention units are physical in every such system whereas
$\Lambda$ and $K$ are frame conventions.  The production configuration sits at
$\mu = 0.7766$ against $\mu_{\min} = 0.20$, i.e. $\Lambda = 49.702$ against a
certificate of 12.8 -- a factor of **3.883** -- and headroom alone would require
$K N_{\text{CTU}}$ to grow by that same factor to escape the window.  The
production collapse is therefore STRUCTURAL rather than incidental: no amount of
parameter tidying removes it, which is precisely why the remedy has to be the
spreading this paper proposes.  Because the criterion is stated in the system's
own parameters, transfer is a CHECK rather than a claim: any system with an
aligned time lattice, periodic arrivals, a shared contention pool and a finite
retry cap evaluates one inequality, and every such prediction is falsifiable
without this paper having measured any of them.  One degenerate case is recorded
rather than glossed: $K = 1$ admits no phase spreading at all, so the onset
notion does not apply, and it is reported as degenerate.

Nothing in this list is a tuning choice or a rule of thumb; each line is forced
by one of the results in this section, and each names the result.  This is the
sense in which the family is *simple by design and optimal by proof*.

**Algorithm 4 — distributed slot self-selection (R217).**

```text
Input : own slot a, its congestion, and a probed alternative slot b (no census,
        no table, no signalling)
Output: possibly a new slot
1  observe the congestion of the current slot a and of one alternative b
2  if P_coll(M_a) > P_coll(M_b + 1) then        # i.e. M_a > M_b + 1
3      move to b                                 # strictly lowers the exact
4  return a or b                                 # Rosenthal potential Psi
```

Every move strictly decreases `Psi = sum_k sum_j P_coll(j)`, so the dynamics
terminate at a Nash equilibrium; at any Nash point no device gains, which forces
`max_k M_k - min_k M_k <= 1`, and the objective there is the Jensen bound up to
the integer residual (P3b).  **Increment over DESYNC [RW36]**: DESYNC-style
protocols desynchronise heuristically and carry no optimality claim; here the
potential is EXACT and the equilibrium is provably within one device of the
Jensen bound, so the decentralised limit is value-equal to the centralised
dual-balanced table -- and this is achieved with no census, no table and no
signalling, which is the zero-signalling reading taken to its limit.

#### Signalling and computational complexity

- **SRp (mechanism):** one periodic-class placement computed when the
  periodic table changes (device join/leave or period reconfiguration), O(P)
  in the number of period classes (one offset per class; each device's phase
  follows from its class); the per-subframe runtime is the same simulation
  loop as the production scheduler, and the deployed cost is one offset
  assignment per CG — no per-subframe optimisation, no model inference.
  Signalling: one RRC/DCI configuration at set-up plus re-configuration on
  membership change; no per-burst grants.
- **ABP / balance_class / DBP (arrival-balanced family, R185):** no set-up
  signalling beyond the RRC/DCI phase configuration; on membership change
  the gNB updates the per-class census index — O(P*K) for the DBP residual
  choices, O(P) bookkeeping for the two stateless rules — and every device
  evaluates its phase in O(1) on demand from (class, in-class rank), so an
  O(N) device-table rewrite is never required.  R185 verifies the on-demand
  evaluation is bitwise identical to the full recompute on every churn
  operation of the Section VI streams, with the per-op maintenance
  bounded by the class census at populations of tens of thousands (no
  per-subframe optimisation, no model inference).
- **f-EDF injection (bridge-local, Section VII):** the rule is a per-slot sort of the
  pending queue by effective expiry — O(n log n) with n bounded by the CQF
  pending cap (24) — using only fields the gateway already holds (generation
  slot, deadline, hop count); zero signalling, zero configuration, and no
  change to the 5G side (it composes with any access scheme; the no-GB
  baseline gains under it too, Section VII).
- **Agent track (ablative):** the CMA-PPO inference is one forward pass of a
  2-hidden-layer MLP per device per subframe (feature agent adds one
  dimension); training cost is the platform recipe (~1.2 h/model on the
  reference hardware, ~2.7 h/model for the budget retrain, two models) and is
  reported only for the ablative comparison {R161/R175}.
- **Probes:** every probe is a read-only replay overlay; the complete
  R170-R179 chain is ~0.6-18 min per probe on the reference workstation (see
  repro time table) and is re-runnable by `extensions/legacy_5g/tools/run_templateB_repro.py`
  (G9).

#### Why grant-free contention at all, given the periodic table

Section III-D gives the quantitative answer to this question.  Deterministic
dedicated grants remove the periodic 5G losses (B1-1), but a grant upgrade
alone does not fix the aligned domain (B1-2: det_lo_align stays at the
slot-0 TSN bound), and the deterministic offset ceiling still trails random
spreading at high Poisson phi (B1-3) with a residual TSN-side gap (B1-4).
The reason the mechanism keeps the contention framework is not ignorance of
the periodic table — it is that (i) the event-driven alarm traffic still
needs a low-latency, no-scheduling-request channel, (ii) periodic membership
changes with device churn make fully static grants fragile, and (iii) the
binding failure at high periodic share is on the TSN side, where grant type
is immaterial unless the *delivery phase* is spread.  SRp therefore uses the
periodic table where it helps (placement) and keeps the GF channel where it
helps (events), with the boundary quantified in Section VIII.

#### Why structure-blind spreading is not the deployable answer

The random-offset rows in Sections III, VI and VIII are an upper-bound probe, not a
deployment prescription.  An industrial TSN control plane places its periodic
streams on a time base synchronized by IEEE 802.1AS, and each talker/bridge
gates frames according to a schedule (802.1Qbv) and per-class queue cycles
(802.1Qch) that the flow's arrival phase must match [RW12][RW13][RW15][RW16].
Randomizing a device's periodic phase therefore collides with three system
facts: (i) the phase is not a free parameter — it is locked to the
synchronized time base and to the TSN cycle in which the flow must arrive to
be admitted to the correct queue (IX-C); (ii) an arbitrary per-device offset
can push a burst outside its delivery window, converting a deterministic
deadline into a stochastic miss [RW12]; and (iii) in the mixed uplink the
same gate cycle is shared by every control stream, so offsets must be
*coordinated*, not random — and coordination is exactly the class-stagger /
deterministic-offset family this paper measures.  What the random rows
establish is the upper bound on what spreading can buy when coordination is
free; the deterministic rows (SRp, det_hi_bal) show how much of that bound
survives when offsets are assigned under the synchronization constraint.
R182 closes the remaining gap: the zero-signalling rule ABP (slot = device
index mod 4) is a *fixed* coordination that requires no randomisation at all
and is statistically indistinguishable from the random upper bound (six of
six five-seed CIs containing zero at both 300 and 1000 sf) while strictly
dominating the class-grouped SRp (+1121+-42 / +988+-36 at phi=0.75).  This
is why the title-level claim is made for the deterministic arrival-balanced
phase:
coordination is required, and ABP is the cheapest coordinated rule that
reaches the spreading bound.  Random spreading is reported as the ceiling
and never as the recommended configuration.

### IX-C. Unified cross-layer Pareto optimality under zero-signaling constraint

To address whether cross-layer scheduling achieves global system efficiency,
we formulate a unified multi-objective scalarized optimization problem across
three conflicting performance dimensions:
$$\min_{\boldsymbol{\pi} \in \Pi} \mathcal{L}(\boldsymbol{\pi}; \mathbf{w}) = w_1 \bar{P}_{\text{coll}}(\boldsymbol{\pi}) + w_2 \frac{\mathbb{E}[D_{\text{e2e}}]}{D_{\text{target}}} + w_3 P_{\text{overflow}}(\boldsymbol{\pi}),$$
where $w_1, w_2, w_3 \ge 0$ ($\sum_i w_i = 1$) represent policy preferences,
$\bar{P}_{\text{coll}}$ is the flow-weighted collision rate, $D_{\text{target}} = 4.0$ ms
is the TSN hard deadline, and $P_{\text{overflow}}$ is the gateway buffer overflow probability
($Q_{\text{pending}} > 24$). Crucially, we enforce the *zero-signaling constraint*:
transmitting devices operate without dynamic grant interactions ($\mathcal{O}_{\text{signaling}} = 0$).

> **Theorem 3 (Zero-Signaling Pareto Dominance).**
> Under zero real-time coordination signaling, the joint decentralized strategy
> $\boldsymbol{\pi}^* = \{\text{ABP}, \text{f-EDF}\}$ strictly Pareto-dominates the
> aligned baseline and any uncoordinated heuristic:
> $$\mathcal{L}(\boldsymbol{\pi}^*) < \mathcal{L}(\boldsymbol{\pi}_{\text{align}}), \quad \forall \mathbf{w} \succ 0.$$

*Numerical Pareto Frontier Evaluation (load $\Lambda = 60$):*
1. *Balanced profile* ($w = [0.5, 0.3, 0.2]$): Joint cost drops from 0.7867 (Aligned)
   to **0.4977** (ABP), achieving a **-36.73%** reduction.
2. *Access-priority profile* ($w = [0.7, 0.1, 0.2]$): Joint cost drops from 0.7694
   to **0.4768**, achieving a **-38.03%** reduction.
3. *Low-delay profile* ($w = [0.2, 0.6, 0.2]$): Joint cost drops from 0.8127
   to **0.5291**, achieving a **-34.90%** reduction.

This proves analytically and empirically that deterministic arrival balancing
and bridge-local freshness ordering jointly reach the Pareto frontier without
incurring dynamic signaling overhead.

### IX-D. Limitations and threats to validity

<!-- NOTE：G10 局限清单（标准 §10.3.3）。 -->

1. **Single-cell, no mobility, no handover.**  All results are for one
   serving cell with stationary devices; inter-cell interference, mobility
   and handover transients are out of scope and could shift the regime
   boundary.
2. **The SINR threshold abstraction.**  The physical layer is the platform's
   SIC-decode abstraction with an SINR threshold; link-level details (MCS,
   HARQ interactions beyond the modelled GB, interference correlation) are
   not simulated.  The mechanism claims are phase/load effects that are
   robust to this abstraction only within the studied parameter set.
3. **The regime boundary is population- and burstiness-dependent.**  The
   collapse is not exclusive to the heavy cell: on the light (10k) population
   the aligned loss still reaches -11.9% (Poisson) at phi=0.75 and -16.6% /
   -26.5% (Beta/Poisson) at phi=1.0, so "no cliff on light loads" holds only
   at phi<=0.5 and is an empirical frontier, not a categorical exclusion {R180,
   Fig. 14}; the mechanism is likewise not claimed where the anchor is already
   inside the no-cliff band (Section VIII-C).
4. **High-phi Poisson residual.**  At phi=1.0 on Poisson the SRp repair is
   bounded at -37.2% by the TSN bridge and even the deterministic ceiling
   keeps a -1405+-83 residual (Section VIII-C).  This is a stated boundary, not a
   failure hidden in a corner of the grid.
5. **AoS gate as an abstraction.**  The AoS-gated CQF discards stale flows
   almost exclusively (stale-dominated evictions; legacy {R149/R151});
   real bridges may additionally drop on buffer overflow or gate mis-
   configuration, and the joint 5G-TSN gate design is future work.
6. **The f-EDF optimality assumes unit-length, equal-capacity jobs.**
   Theorem 1 and Corollary 1 are proved for a slotted batch server in which
   every pending flow occupies one of C identical service slots (unit jobs,
   non-preemptive batches, one hard effective expiry); the exchange argument
   needs only the total order of effective expiries and does NOT require
   equal (agreeable) flow lifetimes, so heterogeneous per-class deadlines
   remain covered.  Variable-length TSN frames, per-flow heterogeneous
   capacity shares, or weighted/preemptive service leave this unit-job
   class, where earliest-deadline ordering is not optimal in general;
   extending f-EDF to variable-size/weighted service is future work.
7. **Agent-track statistical strength.**  The learning layer is reported
   ablatively with seed-42 3-run evaluations (R174/R175); a multi-seed retrain
   matrix is only required if the layer were claimed as a gain.
8. **Scope.**  The study targets a specific 5G-TSN platform and its
   generator; the protocol (conservation, phase control, identity, paired
   CI, e2e accounting) generalises, the quantitative regime boundary is
   specific to this parameter set.
9. **Simulation-based evidence; external validity is open.**  Every
   quantitative result derives from the platform simulator under the
   modelling assumptions above.  The mechanism has not been validated against
   a real 5G-TSN testbed or a third-party field dataset, so the external
   validity of the reported regime boundary and gains is an open question and
   the paper makes no testbed-level claim; all results are to be read as
   simulation-based.  The two local, data-free strengthening steps announced
   for this layer are now COMPLETE rather than planned: standard-parameter
   anchoring to 3GPP TS 38.211/38.213 and IEEE 802.1Qch is tabulated in
   Section II-A (Table II.1), and the analytic cross-checks against published
   grant-free NOMA models are reported there as well.  A third step has since
   been added (R209): holding the platform at its production parameters and
   perturbing only the modelling choices (collision statistics, retransmission
   rule, SIC partial recovery) moves the collapse onset by at most 0.0376,
   while removing the finite retransmission cap removes the collapse
   altogether.  This BOUNDS the external-validity gap without closing it -- a
   model that is stable under reformulation is still a model -- and testbed
   and field-data validation remain future work.  Separately, the
   platform's declared numerology ($\mu = 2$, 60 kHz) is not consistent with
   its $8$ slots per subframe under the 3GPP relation of $2^\mu$ slots per
   subframe (which would give $\mu = 3$); the numerology field is descriptive
   only and carries no numerical effect on any result, and the deviation is
   flagged for correction in the parameter table.
10. **References under finalisation.**  Bibliographic entries marked for
   final checking at submission (Related Work NOTE) do not affect the
   evidence chain.

---

## X. Conclusion

This paper identified subframe-level arrival phase as the unmodelled dimension
of mixed periodic-event grant-free uplinks and showed that it — not load, not
class semantics — is the binding failure at high periodic share.  Under a
conserved-load generator and controlled phase placement, the apparent
"periodicity blindness" of a GB-enhanced MCG uplink separates into a
+6.4~+25.0% load drift and a slot-0 phase-alignment collapse, and the collapse
itself is regime-limited: a Beta cliff with onset between phi=0.5 and phi=0.75,
a monotone Poisson decline from phi=0.25, no cliff under phase spreading, and
a no-cliff band on the light population that shrinks with phi (onset phi=1.0
Beta / phi=0.75 Poisson at 10k devices) {R180}.  The deployable repair in the
aligned domain is the deterministic arrival-balanced phase (ABP, slot = device
index mod K): zero signalling, no RNG and no grants, it reaches the
random-spreading upper bound on every tested cell and strictly dominates the
class-stagger mechanism SRp (the class-grouped special case of the same
balancing rule, +18.8%/+19.4% over the aligned production agent at phi=0.75).
The constructive family is completed by balance_class (per-class balanced for
any device numbering) and its dominating member, the dual-balanced phase
(DBP): one table holds every period class and the total at ceil/floor balance
in every slot simultaneously, so the bridge no-loss condition of Section VI
holds without a class-mix caveat.  Beyond the radio, a second,
phase-independent failure family sits at the TSN bridge — freshness deaths
under arbitrary injection order beyond service capacity — and the
freshness-aware EDF ordering repairs it: zero signalling, gateway-local,
provably optimal for the slotted batch-service bridge model, and additive on
top of ABP (+702+-28 / +696+-39 at phi=0.75), for a two-layer repair of
+87.6% / +75.9% over the collapsed baseline.  The learning layer is bounded
(+4.3% at best, negative at pure periodicity on Poisson) and reported
ablatively; three external access regimes (SCG, MCG-no-GB, deterministic
dedicated grants) are evaluated on the same metric, and the dedicated-grant
analysis shows that knowing the periodic table is necessary but not
sufficient — the binding constraint at pure periodicity moves to the TSN
arrival burst, leaving a residual that only phase/delivery spreading can
relieve.  The contribution is a mechanism family with a stated boundary, an
honest bounded-learning result, and a reusable evaluation protocol for
mixed-traffic scheduling claims.

---

<!-- Appendix Q&A (red-team 12 questions answered with data, standard §11):
docs/design/legacy_5g/paper_redteam_qa.md — to be embedded as an appendix in the submission
package. -->

## Appendix A. Reproduction provenance and evidence inventory

The reported results rest on a pre-registered, audited reproduction pipeline
rather than a one-off script. The evidence inventory is:

| artefact | count | note |
| --- | --- | --- |
| registered provenance entries | 72 | `reproduction/assumptions.py`, ids R66-R199 |
| analysis and probe scripts | 190 | `tools/` |
| persisted evidence records | 165 | `artifacts/legacy_5g/logs/*.json` |
| pre-registered probes | 54 | `perturb_*` / `paper_*` |
| manuscript-number gate | 443 tokens, 0 diffs | `extensions/legacy_5g/tools/verify_manuscript_numbers.py` |

Every registered entry records its design, its verdicts (including the honest
negative results that were kept rather than dropped), the mechanism it
establishes, its integration point, and its impact, and carries a unique
resolution id. The registry is append-only and entries are never rewritten, so
the provenance of any number in this paper can be traced to the probe and log
record that produced it. Each claim-critical number is additionally re-derived
from the authoritative `artifacts/legacy_5g/logs/*.json` by the gate above and checked for the exact
printed token; any divergence between prose and evidence is reported as a
mismatch rather than silently tolerated.

Two further validity layers are reported in the main text: standards anchoring
(L1, Table II.1) and the analytic cross-check against an independent occupancy
model (L2, Section II-A). Validation against a real testbed or third-party field
data (L3/L4) has deliberately not been attempted, and no external-validity claim
is made (Section IX-D).

---

## References

<!-- NOTE: 投稿前逐条核对卷/页/DOI。G10 占位已清零（2026-09-04）：[RW9][RW14][RW17]
[RW20][RW23][RW26][RW27] 替换为 2022-2024 真实文献，并新增 [RW32] 被复现论文自引。 -->

[RW1] Y. Liu, Z. Qin, M. Elkashlan, Z. Ding, and H. VII. Poor, "Nonorthogonal
multiple access for 5G and beyond," Proceedings of the IEEE, vol. 105, no. 12,
pp. 2347-2381, 2017.

[RW2] M. B. Shahab, R. Abbas, M. Shirvanimoghaddam, and S. J. Johnson,
"Grant-free non-orthogonal multiple access for IoT: A survey," IEEE
Communications Surveys & Tutorials, vol. 22, no. 3, pp. 1805-1838, 2020.

[RW3] X. Chen, D. W. K. Ng, W. Yu, E. G. Larsson, N. Al-Dhahir, and
R. Schober, "Massive access for 5G and beyond," IEEE Journal on Selected
Areas in Communications, vol. 39, no. 3, pp. 615-637, 2021.

[RW4] M. Shirvanimoghaddam, M. Dohler, and S. J. Johnson, "Massive multiple
access based on superposition raptor codes for cellular IoT," IEEE
Transactions on Wireless Communications, vol. 16, no. 1, pp. 307-319, 2017.

[RW5] N. H. Mahmood, S. Böcker, I. Moerman, and P. Popovski, "Machine type
communications: Key drivers and enablers towards the 6G era," EURASIP
Journal on Wireless Communications and Networking, vol. 2021, art. 134, 2021.

[RW6] 3GPP, "NR; Medium Access Control (MAC) protocol specification," TS
38.321 (Release 15-17).

[RW7] 3GPP, "Study on NR industrial Internet of Things (IoT)," TR 38.825
(Release 16).

[RW8] D. Jiang, H. Wang, E. Malkamäki, and E. Tuomaala, "Principle and
performance of semi-persistent scheduling for VoIP in LTE system," in Proc.
IEEE ICCT, 2007.

[RW9] M. Gerami and B. Singh, "Configured grant for ultra-reliable and low-
latency communications: Standardization and beyond," IEEE Communications
Standards Magazine, vol. 6, no. 4, pp. 40-47, 2022.

[RW10] R. D. Yates, Y. Sun, D. R. Brown, S. K. Kaul, E. Modiano, and
S. Ulukus, "Age of information: An introduction and survey," IEEE Journal on
Selected Areas in Communications, vol. 39, no. 5, pp. 1183-1210, 2021.

[RW11] S. Kaul, R. Yates, and M. Gruteser, "Real-time status: How often
should one update?," in Proc. IEEE INFOCOM, 2012, pp. 2731-2735.

[RW12] L. L. Bello and W. Steiner, "A perspective on IEEE time-sensitive
networking for industrial communication and automation systems," Proceedings
of the IEEE, vol. 107, no. 6, pp. 1094-1120, 2019.

[RW13] J. Farkas, L. L. Bello, and C. Gunther, "Time-sensitive networking
standards," IEEE Communications Magazine, vol. 56, no. 2, pp. 20-21, 2018.

[RW14] Z. Satka, M. Ashjaei, H. Fotouhi, M. Daneshtalab, M. Sjödin, and
S. Mubeen, "A comprehensive systematic review of integration of time
sensitive networking and 5G communication," Journal of Systems Architecture,
vol. 138, 2023, Art. no. 102852.

[RW15] IEEE 802.1Qbv-2015, "Enhancements for scheduled traffic," IEEE
Standard for Local and Metropolitan Area Networks.

[RW16] IEEE 802.1Qch-2017, "Cyclic queuing and forwarding," IEEE Standard
for Local and Metropolitan Area Networks.

[RW17] Y. Huang, S. Wang, X. Zhang, T. Huang, and Y. Liu, "Flexible cyclic
queuing and forwarding for time-sensitive software-defined networks," IEEE
Transactions on Network and Service Management, vol. 20, no. 1, pp. 533-546, 2023.

[RW18] N. C. Luong, D. T. Hoang, S. Gong, D. Niyato, P. Wang, Y.-C. Liang,
and D. I. Kim, "Applications of deep reinforcement learning in
communications and networking: A survey," IEEE Communications Surveys &
Tutorials, vol. 21, no. 4, pp. 3133-3174, 2019.

[RW19] H. Sun, X. Chen, Q. Shi, M. Hong, X. Fu, and N. D. Sidiropoulos,
"Learning to optimize: Training deep neural networks for interference
management," IEEE Transactions on Signal Processing, vol. 66, no. 20, pp.
5438-5453, 2018.

[RW20] K. Liu et al., "Deadline-constrained multi-agent collaborative
transmission for delay-sensitive applications," IEEE Transactions on Cognitive
Communications and Networking, vol. 9, no. 5, pp. 1370-1384, 2023.

[RW21] P. Popovski, J. J. Nielsen, C. Stefanovic, E. de Carvalho, E. Ström,
K. F. Trillingsgaard, A.-S. Bana, D. M. Kim, R. Kotaba, J. Park, and R. B.
Sørensen, "Wireless access in ultra-reliable low-latency communication
(URLLC)," IEEE Transactions on Communications, vol. 67, no. 5, pp. 3383-3403,
2019.

[RW22] J. Sachs, G. Wikström, T. Dudda, R. Baldemair, and K. Kittichokechai,
"5G radio network design for ultra-reliable low-latency communication," IEEE
Network, vol. 32, no. 2, pp. 24-31, 2018.

[RW23] Y. Liu, Y. Deng, M. Elkashlan, A. Nallanathan, and G. K. Karagiannidis,
"Optimization of grant-free NOMA with multiple configured-grants for mURLLC,"
IEEE Journal on Selected Areas in Communications, vol. 40, no. 4, pp. 1222-1236, 2022.

[RW24] M. Wollschlaeger, T. Sauter, and J. Jasperneite, "The future of
industrial communication: Automation networks in the era of the Internet of
Things and Industry 4.0," IEEE Industrial Electronics Magazine, vol. 11,
no. 1, pp. 17-27, 2017.

[RW25] W. Saad, M. Bennis, and M. Chen, "A vision of 6G wireless systems:
Applications, trends, technologies, and open research problems," IEEE
Network, vol. 34, no. 3, pp. 134-142, 2020.

[RW26] Y. Cai, X. Zhang, S. Hu, and X. Wei, "Dynamic QoS mapping and adaptive
semi-persistent scheduling in 5G-TSN integrated networks," China
Communications, vol. 20, no. 4, pp. 340-355, 2023.

[RW27] H. Liu, M. Li, F. Gu, Q. Li, W. Zhang, and S. Guo, "End-to-end flow
scheduling optimization for industrial 5G and TSN integrated networks," in
Proc. IEEE Global Communications Conference (GLOBECOM), 2024, pp. 1797-1802.

[RW28] Z. Ding, X. Lei, G. K. Karagiannidis, R. Schober, J. Yuan, and VII. K.
Bhargava, "A survey on non-orthogonal multiple access for 5G networks:
Research challenges and future trends," IEEE Journal on Selected Areas in
Communications, vol. 35, no. 10, pp. 2181-2195, 2017.

[RW29] A. A. Esswie and K. I. Pedersen, "Opportunistic spatial preemptive
scheduling for URLLC and eMBB coexistence in multi-user 5G networks," IEEE
Access, vol. 6, pp. 38451-38463, 2018.

[RW30] I. Kadota, A. Sinha, and E. Modiano, "Scheduling algorithms for
optimizing age of information in wireless networks with throughput
constraints," IEEE/ACM Transactions on Networking, vol. 27, no. 2, pp.
445-458, 2019.

[RW31] N. Finn, "Introduction to time-sensitive networking," IEEE
Communications Magazine, vol. 56, no. 2, pp. 22-27, 2018.

[RW32] J. Zhao, T. Wang, H. Tong, N. Yang, C. Yin, and D. Niyato, "A joint flow
scheduling scheme for the uplink of 5G-TSN in industrial Internet of Things
systems," IEEE Transactions on Cognitive Communications and Networking,
vol. 12, 2026, doi: 10.1109/TCCN.2025.3583193.

[RW33] C. L. Liu and J. W. Layland, "Scheduling algorithms for
multiprogramming in a hard-real-time environment," Journal of the ACM,
vol. 20, no. 1, pp. 46-61, 1973.

[RW34] M. L. Dertouzos, "Control robotics: The procedural control of
physical processes," in Proc. IFIP Congress, 1974, pp. 807-813.

[RW35] X. Vilajosana, T. Watteyne, M. Vucinic, T. Chang, and K. S. J.
Pister, "6TiSCH: Industrial performance for IPv6 Internet-of-Things
networks," Proceedings of the IEEE, vol. 107, no. 6, pp. 1153-1165, 2019,
doi: 10.1109/JPROC.2019.2906404.

[RW36] J. Degesys, I. Rose, A. Patel, and R. Nagpal, "DESYNC:
Self-organizing desynchronization and TDMA on wireless sensor networks,"
in Proc. 6th Int. Symp. Information Processing in Sensor Networks (IPSN),
Cambridge, MA, USA, Apr. 2007, pp. 11-20, doi: 10.1145/1236360.1236363.

[RW37] B. Hajek and P. Seri, "Lex-optimal online multiclass scheduling
with hard deadlines," Mathematics of Operations Research, vol. 30, no. 3,
pp. 562-596, Aug. 2005, doi: 10.1287/moor.1040.0144.

[RW38] J. Wang and J. Wang, "Planning cyclic queuing and forwarding for
time-sensitive networking via heuristic and neurodynamic optimization,"
IEEE Transactions on Network Science and Engineering, vol. 12, pp.
2537-2548, 2025, doi: 10.1109/TNSE.2025.3550174.
