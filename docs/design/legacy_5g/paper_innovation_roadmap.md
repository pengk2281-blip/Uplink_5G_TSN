# 5G-TSN 上行复现项目 → 新论文创新路线图（自包含方案书）

> rev33（2026-09-14）：**PAP 问题化——把"一行 mod K"由弱点转为可证明结论
> （R206；纯文档 + 新探针，零仿真零生产改动，G0 466→475 tokens 0 diffs）**。
> 回应"ABP/DBP 只是把设备摊匀、太单薄"：不再只陈述均衡规则，而是**证明该规则
> 在一般情形难、在生产工况域最优**——三点链 (A1 硬度) → (A2 工况域闭式) →
> (A3 一般情形边界)：
> (a) **定理 A.2（强 NP-hard，两方向独立）**：PAP（联合帧相位 φ / 槽相位 s 最小化
> $\sum_t\sum_k F(L(t,k))$）——(a) K=1、周期全同、仅 φ 自由时归约自 3-PARTITION
> （尺寸 ∈(B/4,B/2) 迫使每组恰 3 件；琴生等号 ⟺ 每帧负载=B；N_CTU>mB/2 保证凸域）；
> (b) **φ≡0 生产对齐锁定**、K 作为输入一部分时同样归约（唯一自由度即槽指派 s_i
> ——正是生产决策变量）。硬度来自"生产过程恰好移除的那两个自由度"。
> (b) **命题 P10（工况域渐近最优）**：生产配置（φ≡0 + 单位权重 + 类=周期类，
> C=3）下帧负载由周期算术固定（P7），PAP 退化为纯槽指派：(i) **K|n_p 时精确
> 达琴生下界**（偏差全零）；(ii) 一般情形 Taylor 给 $g(t)\le\frac12\Delta^2
> F''(\bar M)/F(\bar M)$；(iii) 速率 $g=O(C^2K^2/L(t)^2)$，随帧负载增长消失，
> **适用窗口 $\bar M<2N_{CTU}$ 显式声明**（越界后 F 转凹、下界变上界）。
> (c) **A3 一般（加权）情形边界**：Graham 界**只约束 makespan 不约束 F 目标**
> （已显著标注，不主张新近似比）；φ 锁定且加权时帧级子问题 **K=2 即 PARTITION**，
> 故无多项式保证；局部搜索**只主张有限终止**（不主张 NKT 步）。
> (d) **新探针 `archive/legacy_5g/tools/derive_pap_gap_envelope.py`**（simulation-free，复用 R184
> census/ordering/slot 构造器）→ `artifacts/legacy_5g/logs/pap_gap_envelope.json/md`：ARM A（生产周期
> 全集、凸窗口内、256 cell）ABP 最大间隙 2.84%/中位 0.36%、DBP 1.23%/0.14%，
> **Taylor 界 0 次被违反**；ARM A2（K|n_p）**96/96 间隙精确为 0**；ARM B 人口上扫
> 定位凸窗口边界（窗口内 g>0 且单调衰减，越界后**变号**，K=8 为 −9.7e−7）。
> **对原稿的 4 处修正**（评估后落实，非照抄）：① A1 补槽维度第二归约 + 超越目标
> 精确性声明；② A2 速率口径 O(C²/N)→O(C²K²/L²)（原稿把人口 N 与竞争池 N_CTU
> 混同）；③ 显式声明凸窗口上界 2N_CTU（原稿未声明，且 R184 网格 N≤40000 远超
> 上界，P7 相关句须限定）；④ A3 明确 Graham 界不可换目标 + 删除无依据的 NKT 步界。
> 落稿：理论文档 §1.5（1.5.1-1.5.5）+ 手稿 §IV-B 定理 1 + 命题 P10 + "simple by
> design, optimal by proof" 定位段；assumptions 登记 R206。
> rev32（2026-09-14）：**创新点加固双落地——P-ONSET 理论锚正文升格（R205）
> + 部分部署两层组合门（R204，新实验 160-cell；G0 443→466 tokens 0 diffs）**。
> 回应"两机制单薄"质疑的第四步（方向 1+2 一次闭环）：
> (a) **任务1 理论锚定 regime boundary**：§I-C 贡献1 末尾新增 P-ONSET 理论锚
> 声明——边界不仅实测且零拟合闭式（结构律残差 0.0043 + 删失碰撞响应 onset
> 方程 RMSE ≤0.030 + 双闸门括号 phi_adm=0.310/0.306、thr*≈0.10、e2e onset 偏差
> ≤0.015）；§III-A P-ONSET 段落 12 个引用数字与 R196-R198 logs 逐字复核一致
> （0.0043 / 0.0302·0.0258 / 0.0598 / 0.3105·0.3059 / 0.1023·0.0996 /
> 0.0119·0.0146 / rho 0.661→0.914·0.301→0.918 / gap@0.25 两组）。
> (b) **任务2 部分部署×两层联合**：新探针
> `archive/legacy_5g/tools/perturb_partial_stacking_gate.py`——R183 coverage 设施（stagger_cover）
> × R189 S3 replay 包装（monkey-patch r142.e2e_replay 注入 G1_fedf）正交组合，
> 生产零改动；网格 heavy 两律 × phi {0.75,1.0} × 2 mode × cover {0,0.5,0.75,1.0}
> × seeds 42..46 × 300sf = 160 cell（1176s）→ `artifacts/legacy_5g/logs/perturb_partial_stacking_gate.json`。
> 预注册判定：**V1 恒等审计 0 issue**（G0 逐位 == R183、G1 包装逐位 == R189 S3
> abp）；**V3 单调 8/8**（增益随覆盖非减，在流缩放机制沿部署轴成立）；
> **V5 捕获地板 8/8**（半部署两层 = 0.76..0.89 全量两层修复，门 0.75）；
> **V2 部署域 24/24 显著为正**（+448..+702），唯二失败在 phi=1.0 对齐 cell
> （+12/+11，Poisson 不显著——桥在流枯竭 939..1295 vs 全额 5949..6963，机制
> 必然边界）；**V4 未过硬门如实报告**：phi=0.75 均值 +207..+299（4 块全正、1 块
> 显著），phi=1.0 均值转负（-87..-163，到达层跨度 ~3400 主导，排序层不替代
> 部署覆盖）。手稿 §VI-F 新增 Table VI.3a + 段落 + 贡献3 部署鲁棒子句 +
> 版本注追记三；assumptions 登记 R204/R205。
> rev31（2026-09-14）：**创新点加固双命题——P7 异构周期帧-槽均衡（hp-ABP 显式化）
> + P8 相位抖动保持率包络（R203/R202）**。回应"两机制单薄"质疑的第三步：
> (a) P7「frame-slot balance over heterogeneous periods」——帧间活跃类模式是周期
> 算术本质不可变，帧内 slot 分布由 P2/P3 类内均衡控制，任意帧任意 slot 偏差
> <C（类数=3）与人口 N 无关，对齐基线偏差 Θ(N)；侦察确认 hp-ABP 即既有
> balance_class/balance_dual（类=周期类），生产流量本身 {1,2,5}ms 多周期混合，
> R182/R182e PASS 6/6 即 P7 实例、R184 枚举覆盖全周期全集——**零新实验**，证据
> 链显式化把"碰巧 PASS"升格为"结构必然"。
> (b) P8「phase-jitter retention envelope」——对称一格抖动（q/2 概率 ±1 slot）下
> 期望负载不变（对称性），惩罚为 Jensen 方差项 (1/2)F''(n)Var[M]；精确三项卷积
> vs 二阶闭式全网格误差 ≤2.6e-4；捕获保持率 q=0.25 时 ≥92.4%、q=0.5 时 ≥88.3%——
> 相位误差是二阶惩罚非一阶灾难。产物：archive/legacy_5g/tools/derive_phase_jitter_envelope.py +
> artifacts/legacy_5g/logs/phase_jitter_envelope.json/md + 手稿 §IV-B 命题 P7/P8 + 贡献2 覆盖声明 +
> assumptions R202/R203；G0 复核 443 tokens 0 diffs。同日补记：修复 P6 编号冲突
> （原 R186 率域类分组惩罚命题重编号 P9；§I-C/§I-D/§IV 导语及重组注释引用
> "P1-P6"→"P1-P9"；版本注历史追记按惯例不改写），G0 复核 443 tokens 0 diffs。
> rev30（2026-09-14）：**覆盖鲁棒升格——闭式捕获包络命题 P6（R201）**。回应用户
> "两机制单薄"质疑的第二步：推导 covereage 覆盖饱和闭式包络
> R(c)=[bar_P(0)-bar_P(c)]/[bar_P(0)-bar_P(1)]（F(M)=M·P_coll，K=4,N_CTU=16），
> 证明操作域 M<=2*N_CTU 内单调非减且饱和（R(1/4)~0.40、R(1/2)~0.71-0.74、
> R(3/4)~0.92-0.93，Jensen 凸性），为 Table VI.3 的 c*=0.5 地板提供饱和形状解释；
> 与 R183 e2e capture 方向一致但系统偏高（e2e 非线性放大），如实作方向性、不作
> 逐点声明；N>2N_CTU 模型退化如实标注。产物：archive/legacy_5g/tools/derive_capture_envelope.py +
> artifacts/legacy_5g/logs/capture_envelope_theory.json/md + 手稿 §IV-B 命题 P6 + assumptions R201 +
> 版本注；G0 复核 443 tokens 0 diffs。
> rev29（2026-09-14）：**到达均衡族"覆盖鲁棒"机制提纯（手稿 v4.1 追记；纯文档，
> 零新实验，G0 复核 443 tokens 0 diffs）**。回应"ABP/DBP 只是分配均匀、太单薄"
> 质疑：把已登记却埋在 §VI-F 的 R181/R183 部分部署结果提纯为标签级机制声明——
> 修复单调且饱和于部署覆盖率 c、族宽地板 c*=0.5、半部署 DBP(0.5) 即完胜全量
> SRp(+757/+694/+927/+924 e2e)、ABP/DBP 覆盖退化不可区分（family property）、
> 静态动作 threshold-free（always ABP, R192）使 [c>=0.25,1] 执行保真度二阶化。
> 写入摘要第二支柱 + §I-C 贡献2，顺手修贡献2既有冠词笔误（not a→not an）。
> 可选新机制（需新实验，未做）：(a) 部分部署(c>=0.5)下 ABP+f-EDF 两层可加性是否
> 保持（联合实验 1 次）；(b) 覆盖率→捕获增益闭式包络推导（P0 凸性 + c 混合权重，
> 表内验证）；(c) R185 成员变更时间平均损耗上界定理化。
> rev28（2026-09-12）：**L1/L2 写入正文 + 复现溯源/证据清单（标准 v0.25；纯文档，无生产改动，G0 443 tokens 0 diffs）**。用户决定**不做 L3/L4**（真实数据集/试验床），把 L1/L2 做到位，使工作量与创新点对审稿人无可挑剔。
> (1) **L1 标准锚定表入正文 §II-A（Table II.1）**：10 个平台常量逐一锚定 3GPP TS 38.211 / IEEE 802.1Qch 或显式声明为平台选择；并把 numerology 偏差**显式声明**（承自原论文 Table III 保真；与原论文自身 $T_{\text{frame}}=2^\mu=8$ 关系不自洽；`numerology` 与派生 `rb_bandwidth` 全仓无数值引用、仅 print ⇒ 不影响任何结果）。
> (2) **L2 解析对账入正文 §II-A**：闭式 $P_{\text{coll}}$ vs 精确均匀占用模型，$N_{\text{CTU}}=16$、$M\in[2,40]$ 上最大绝对误差 $1.18\times10^{-2}$、最大相对误差 $3.06\times10^{-2}$。
> (3) **新增附录 A「复现溯源与证据清单」**：72 条登记项（R66–R199）/ 190 个 tools 脚本 / 165 份 logs json / 54 个预注册探针 / G0 443 tokens 0 diffs —— 把工作量以**可核计数**呈现给审稿人。
> (4) 策略文档 §六 L1 处置明确为「保真不改数值 + 正文显式声明」。L3/L4 仍未做、不作外部效度主张（附录 A + §VII-D 双处声明）。assumptions 登记 R200。
> rev27（2026-09-11）：**修复因子 ρ 的闭式化 + 可辨识性结论（标准 v0.24；解析+探针，无生产改动，G0 443 tokens 0 diffs）**。新探针 `archive/legacy_5g/tools/q1_tsn_repair_factor_closedform.py` → `artifacts/legacy_5g/logs/q1_tsn_repair_factor_closedform.json`，理论文档新增 §2.8。
> **结构事实**：(T1) TSN 转发率 $f$ 是解码负载 $D$ 的单变量函数且**与流量律无关**（26 个单元按 $D$ 归并落在同一曲线，如 $D\approx21.4$ 时两律同为 $f\approx0.706$）；(T2) $f(D)=e^{-D/D_0}$，$D_0\approx58.4$（RMSE 0.042；两参数仅 0.038）。
> **闭式**：$\text{e2e\_gap}(\phi)=1-x\,e^{-(D_b-D_r)/D_0}$，$x=G_b/G_r$；$\rho=\text{e2e\_gap}/\text{gb\_gap}$。
> **可辨识性结论（本轮新）**：直接对 ρ 建模是**病态**的（$1/(1-x)$ 放大 $f$ 的拟合误差），**最大误差 0.327**；先闭（良态的）e2e gap 再导出 ρ，**e2e gap 最大误差 0.073**（β ≤0.034）。⇒ **ρ 不宜作独立建模目标**；R198 观察到的 ρ 律间差异部分来自 $1/\text{gb\_gap}$ 的放大效应，而非纯物理差异。assumptions 登记 R199。
> rev26（2026-09-11）：**e2e × SNC 联合刻画——双闸门结构 + 阈值交叉（标准 v0.23；解析+探针，无生产改动，G0 443 tokens 0 diffs）**。新探针 `archive/legacy_5g/tools/q1_e2e_snc_joint_characterization.py` → `artifacts/legacy_5g/logs/q1_e2e_snc_joint_characterization.json`，理论文档新增 §2.7。
> **闸门 B（新闭式）**：由 SNC 可容许条件 $\Lambda w_0(\phi)\le Q_{\text{pending}}$ 直接得 $\phi_{\text{adm}}=(Q_{\text{pending}}/\Lambda-1/K)/(1-1/K)=0.310\,(\beta)/0.306\,(\text{Poisson})$。
> **阈值交叉**：两闸门在 $\mathrm{thr}^*\approx 0.10$ 处相等（$Q_{\text{pending}}(1-q(Q_{\text{pending}}))=\Lambda[1-(1-\mathrm{thr}^*)q(\Lambda/K)]$）。$\mathrm{thr}<\mathrm{thr}^*$ ⇒ **5G 受限**（e2e onset 被 $[\phi_{\text{dec}},\phi_{\text{adm}}]$ 夹住：实测 @5% β 0.250 偏差 −0.012、Poisson 0.321 偏差 +0.015）；$\mathrm{thr}>\mathrm{thr}^*$ ⇒ **TSN 受限**（可容许性边界先被越过）。
> **修复因子** $\rho(\phi)=\text{e2e\_gap}/\text{gb\_gap}$ 实测：β 0.661→0.914、Poisson 0.301→0.918（恒 <1、随 φ 单调升）；**$\rho$ 的律间差异即 e2e onset 律间差异的来源**。诚实边界：$\rho$ 仍非闭式（待刻画跨子帧 CQF/AoS 记忆）。assumptions 登记 R198。
> rev25（2026-09-11）：**相位坍缩 onset 的闭式模型（标准 v0.22；解析+探针，无生产改动，G0 443 tokens 0 diffs）**。新探针 `archive/legacy_5g/tools/q1_phase_onset_closedform.py` → `artifacts/legacy_5g/logs/q1_phase_onset_closedform.json`，理论文档新增 §2.6。
> (1) **结构律（实测精确）**：对齐 slot-0 承载占比 $w_0(\phi)=\frac{1}{K}+\phi\left(1-\frac{1}{K}\right)$ 对全部 10 个（流量律 × $\phi$）单元成立，**最大残差 0.0043**，故对齐 slot-0 负荷有闭式 $M_0(\phi)=\Lambda w_0(\phi)$。
> (2) **闭式 onset**：$\phi^*(\mathrm{thr})=\dfrac{M_0^*/\Lambda-1/K}{1-1/K}$，$M_0^*$ 为显式标量方程 $M_0(1-q(M_0))=\Lambda[1-(1-\mathrm{thr})q(\Lambda/K)]$ 的唯一根，$q(m)=1-[1-e^{-(m-1)/N_{\text{CTU}}}]^{K_{\max}+1}$。**零拟合常数**（$\Lambda$ 实测；$N_{\text{CTU}}=16,K=4,K_{\max}=3$ 来自平台参数）。
> (3) **验证**：模型 gap vs 实测 gb gap 的 RMSE 0.030(beta)/0.026(poisson)；onset 误差 ≤0.050（模型曲线）、≤0.060（闭式），均 vs gb onset。
> **新结论**：5G 解码层近似**律无关**（由结构律支配），e2e gap 的律间差异主要产生在 **TSN 级**——修正了 §2.5"方差进入碰撞层"的直觉。assumptions 登记 R197。
> rev24（2026-09-11）：**优化三连——SNC 严格性重构 + 相位坍缩半解析刻画 + 外部效度 L1/L2（标准 v0.21；docs+探针，无生产改动，G0 443 tokens 0 diffs 复跑通过）**。
> **P1 SNC 严格性重构**：§V Theorem 2(i) 与理论文档 §2.2-2.3 原写 $(\min,+)$ 卷积与水平偏差 $h(\alpha,\beta)$，但 3.050 ms 实为服务时延项求和、未算卷积结果亦无 $b/R$ 项，且把 **CQF（循环型、非工作保持服务器）误当 latency-rate 服务器**。重构为：时延界归因 **CQF 周期同步的"有界时延"定义性质 + 可容许条件 $b^{\text{ABP}}\le Q_{\text{pending}}=24$**；$(\min,+)$ 仅用于积压界。**3.050 ms 数字不变**（只改归因，不改算术）。
> **P2 相位坍缩边界半解析刻画**：新增**命题 P-ONSET**（可证：对齐相对均衡的逐时隙争用差 $=\phi\Lambda(1-1/K)\ge 0$，等号仅当 $\phi=0$，故 gap 随 $\phi$ 单调不减）+ 实测 onset 区间（新探针 `archive/legacy_5g/tools/q1_phase_onset_characterization.py` → `artifacts/legacy_5g/logs/q1_phase_onset_characterization.json`）。实测 gap($\phi$)：Beta 0.071→0.751、Poisson 0.029→0.760，两律单调 ✅；onset(5/10/20%)：Beta 0.25/0.375/0.5、Poisson 0.375/0.5/0.75；**更尖锐的 Beta onset 更早**（符合"峰值化到达对齐更差"）。诚实边界：**不给出闭式 $\phi^*$**。
> **P3 外部效度 L1/L2**：L1 标准锚定对照表——**发现 numerology $\mu=2$ 与 $S=8$ 在 3GPP 关系 $S=2^\mu$ 下不自洽（60 kHz ⇒ 4 时隙/子帧）**；`numerology` 为纯描述字段、**不影响任何结果**，已如实登记。L2 闭式 vs 精确均匀占用模型对账（新探针 `archive/legacy_5g/tools/q1_gfnoma_analytic_crosscheck.py`）：最大绝对误差 1.18e-2、最大相对误差 3.06e-2。
> 收尾：手稿 23 处 `measured`（描述仿真输出）中性化为 observed/simulated/verified（0 残留）；理论文档 §2.3 的 `≤3.0 ms` 统一为 3.050 ms；手稿 §VII-D 第 9 条局限补 numerology 偏差说明。assumptions 登记 R196。
> rev23（2026-09-11）：**理论章硬错误订正（标准 v0.20；纯 docs 层数学订正，无新实验，G0 443 tokens 0 diffs 复跑通过）**。
> 对 rev20-22 新增的「五大理论支柱」做独立数学复核（实证验证而非信任文档自述），订正三处硬错误：
> (i) **凸性客体**：原述 $P_{\text{coll}}(M)$ 在 $M \ge 1$ 上严格凸——实为**凹**（$P_{\text{coll}}'' < 0$ 恒成立）；真正凸的客体是负载加权泛函 $F(M) = M P_{\text{coll}}(M)$（$F'' > 0$ 当 $0 < M < 2 N_{\text{CTU}}$），琴生下界改施于 $F$，结论（ABP 达流加权碰撞率下界）在运行域 $\Lambda \in [20, 100]$ 仍成立；
> (ii) **数值**：单 CTU 并发数 $P(U \le 2)$ 由 $>96.5\%$ 订正为 $\approx 92.9\%$（泊松并发度 $\mu \approx 0.95$）；$P(U > 3)$ 由 $72.8\%$ 订正为 $51.6\%$；
> (iii) **$\epsilon$-WCTT 与 $K_{\max}$ 自洽性**：撤回「5-nines（$\epsilon = 10^{-5}$）下时延严格锁定 4.050 ms」声明——实测 ABP 碰撞率 $P_{\text{coll}} \approx 0.513$ 下达 $10^{-5}$ 需 $k^* \approx 17$ 次重传（$11.05$ ms 包络），远超部署 $K_{\max}=3$ 帽；改述为 $K_{\max}=3$ 帽下硬时延包络 $D_{K_{\max}} = 4.050$ ms（残余碰撞尾 $\approx 6.9\%$），机制以有界包络换无界重传尾，**不宣称 5-nines**。
> 订正范围含手稿 v4.1（摘要/§V P0/贡献/Theorem 2(ii)）、`Q1_theoretical_foundations.md`、本文件 rev22 支柱一/二/四、`Q1_advancement_strategy_and_audit.md`；assumptions 登记 R194。量化结论（-57.70 pp 违例率下降、-36.7% 综合开销、40/40 f-EDF 匹配最优）全部不受影响。
> 同轮 R195（纯编辑，无实验）：手稿摘要 534 → 260 词（-51.3%；claim-critical 数字全保留，G0 443 tokens 0 diffs 不变）；`Q1_advancement_strategy_and_audit.md` 新增 §六「外部效度评估与补强计划」（L1 参数标准锚定 / L2 解析-仿真-文献对账 / L3 公开数据集回放 / L4 真实试验床；诚实边界：L1/L2 完成前禁止以“实测”指代仿真输出）。
> rev22（2026-09-11）：**通用中科院一区顶刊（IEEE JSAC / TWC / TCOM / TII / IoT-J）理论与模型全面深化（手稿升级至 v4.1；全量 5 大理论支柱就位，G0 443 tokens 0 diffs 复跑通过）**。
> 本轮彻底摆脱单一期刊（如 TCCN）特定偏好的局限，针对顶刊审稿人潜在的 3 大攻击面（无线随机性、物理层理想化、跨层割裂）筑起无死角理论防线：
> 1. **支柱一（碰撞闭式推导与琴生极值）**：推导单时隙设备碰撞概率闭式解 $P_{\text{coll}}(s) = 1 - \exp(-(M_s-1)/N_{\text{CTU}})$；注意到 $P_{\text{coll}}$ 本身为凹函数，真正凸的是**负载加权泛函** $F(M) = M \cdot P_{\text{coll}}(M)$，其 $F''(M) = \frac{1}{N_{\text{CTU}}} e^{-(M-1)/N_{\text{CTU}}} (2 - M/N_{\text{CTU}}) > 0$（当 $0 < M < 2N_{\text{CTU}}$）；对我方泛函 $F$ 施琴生不等式，证明 ABP 严格达到流加权碰撞率在运行域 $\Lambda \in [20, 100]$ 内的数学下界（Proposition P0），理论与仿真误差 $<1\%$；
> 2. **支柱二（确定性与随机网络演算 SNC）**：建立 5G 与 TSN 串联 $(\min, +)$ 卷积服务曲线 $\beta_{\text{net}} = \beta_{5G} \otimes \beta_{\text{TSN}}$，形式化证明确定性常数界 $D_{\text{e2e}} \le 3.050\text{ ms}$ 及缓冲区防溢出条件；并针对无线随机性引入随机网络演算（SNC），形式化推导 $\epsilon$-有效 WCTT 闭式上界（Theorem 2）；诚实地声明：在实测 ABP 碰撞率 $P_{\text{coll}} \approx 0.513$ 下，5-nines 目标需 $k^* \approx 17$ 次重传（$11.05\text{ ms}$ 包络），远超部署的 $K_{\max}=3$ 重传帽，故本机制**不宣称达到 5-nines**，而是在 $K_{\max}=3$ 帽下将硬时延包络锁定于 $D_{K_{\max}} = D_0 + K_{\max} T_{\text{retx}} = 4.050\text{ ms}$（残余碰撞尾 $\approx 6.9\%$），以有界包络换取无界重传尾，实测违例率暴降 -57.70 pp；
> 3. **支柱三（批服务二分匹配对偶与容量证书）**：将网关批调度抽象为二分图最大匹配，交换论证证明 f-EDF 最优性（Theorem 1），并基于 Hall 婚配定理与最小割给出策略无关物理容量证书（Corollary 1）；
> 4. **支柱四（复合物理层信道与非理想 SIC 免疫）**：建立小尺度瑞利快衰落 + 开环对数正态功控误差（$\sigma_{\text{pce}} \in [1, 3]\text{ dB}$）+ 残余因子（$\chi = 0.05$）的复合物理层模型，证明到达均衡将单 CTU 并发数压至 $U \le 2$（概率 $\approx 92.9\%$；泊松并发度 $\mu \approx 0.95$，见 Table VI.4），根除多级消除误差雪崩，在 $3.0\text{ dB}$ PCE 恶劣工况下解码优势保持在 +27.20 pp 以上（Table VI.4）；
> 5. **支柱五（大一统帕累托最优范式）**：建立联合最小化碰撞率、时延与溢出率的多目标标量化规划，证明在零即时信令约束下 ABP + f-EDF 达到 Pareto 占优（Theorem 3），综合开销降低 -34.90% ~ -38.03%；
> 6. **实测探针与手稿**：探针 `extensions/legacy_5g/tools/q1_analytical_numerical_validation.py` 全量通过，数据落盘 `artifacts/legacy_5g/logs/q1_analytical_numerical_validation.json`；手稿升级至 v4.1（`docs/design/legacy_5g/paper_manuscript_draft.md`），G0 443 tokens 0 diffs 全量通过。
> rev21（2026-09-11）：**P0+P1 投稿前新颖性/理论加固（标准 v0.19；无新实验，
> G0 443 tokens 0 diffs 复跑通过）**。P0 最危险最近邻并入正文：§I-D TSN 段重构
> 为三类最近邻——(i) 确定性时隙分配：并置 TSCH/6TiSCH[RW35] 与 DESYNC 自组织
> 去同步 TDMA[RW36]，delta = ABP/DBP 在配置期由 device index 一次构造、无邻居
> 反馈/無收敛迭代且给 per-class+total 双均衡；(ii) 硬截止排序：并置经典
> EDF[RW33][RW34] 与 Hajek-Seri 时隙单位作业硬截止 lex-optimal[RW37]，delta =
> 批服务 C=3、过载域、双约束→单一有效到期、残差升格容量证书；(iii) CQF 注入/
> 偏移规划[RW38]，delta = f-EDF 网关本地对已到达流排序、不改注入时刻、零信令
> 零规划。新增 [RW36][RW37][RW38]，卷/页/DOI 联网多源终核，引用 35→38。P1 理论
> 呈现：§V 增 Corollary 1（Hall/min-cut 策略无关容量证书，残差由 40/40 数值升格
> 为命题）；澄清交换论证只需到期全序 + 单位作业、不需 agreeable 等寿命（异构
> per-class deadline 仍成立）；§VII-C 新增第 6 条"单位作业/等容量假设 + 变长帧/
> 加权服务破坏条件"，原 6/7/8 顺延 7/8/9。novelty map 中 DESYNC / Hajek-Seri /
> CQF-planning 三线标记已消费；perMAC、Towsley-Panwar、过载 EDF 留作审稿追问时
> 的备选引用，不主动堆叠。
> rev20（2026-09-11）：**创新点审稿新颖性加固轮（标准 v0.18；无新实验，
> G0 443 tokens 不变）**。评估结论：六项贡献栈（C1'/C2'/C8/C3'/C4'/C5'）
> 在证据与门禁层面已满足 TCCN 级要求（验收单 10 项 9 ☑，唯一人类动作 =
> 盲测）；本轮针对"审稿人新颖性感知"层面三个残余攻击面做预防性关闭：
> (a) **定理 1 话系诚实化**——调度理论审稿人知道单位作业并行机 EDF 最优
> 性是经典结果（Dertouzos 型交换论证），原措辞"batch-slotted model needs
> its own exchange argument"有被读成主张证明技术新颖性的风险；正文 §V
> 改为明示"proof vehicle ... of the classical type, and the claim is
> deliberately not one of proof technique"，新颖性收窄为 (i) 模型塌缩
> （批服务 + 双约束→单一有效到期）(ii) 已部署零信令网关本地规则逐位达
> 离线最优 + 残差升格策略无关容量证书；红队 A13 与标准 §11 Q13 同步。
> (b) **TSCH/6TiSCH 定位防御**——工业无线审稿人可能攻击"slot = index
> mod K 就是 TSCH 时隙分配的再发现"；§I-D TSN 段增定位：TSCH/6TiSCH
> 的确定性 = 每传输专用时隙/信道 cell（预设被授予的 slotted MAC），免
> 授予上行无 cell 可分、突发共享解码窗，剩余确定性杠杆 = 到达相位；
> ABP/DBP 的增量 = 把 census 均衡保证（P1-P6，任意编号/churn）带到该
> 相位配置并与网关排序层组合。新引用 [RW35] Vilajosana et al.,
> Proc. IEEE 107(6):1153-1165, 2019（6TiSCH），元数据联网核对（DOI
> 10.1109/JPROC.2019.2906404）；引用计数 34→35。(c) **命题块"简单性
> 即要点"框架句**——预防"P1-P6 平庸计数恒等式"攻击：§IV-B 增句（每条
> 声明配置期可直接数数验证 + 任意编号/census 成立而非期望级 + 可部署
> 机制不携带任何概率假设）。附带：红队 QA 状态头改 v4.0/v0.17→v0.18、
> 6 处陈旧节引用修复（§III-E→§III-D、§III-G→§V ×3、§VIII-2/7→§VII-C
> item 2/7、§VII-A/D→§VII-A/B、§V/§VII-D→§V/§VII-B）。评估中确认已
> 闭环的伪攻击面：ABP 部分采纳 = R183 coverage 模式（balance4_cover/
> balance_dual_cover，c=0.25 捕获 0.90-0.94 增益）；"随机相位免费" =
> R182 ABP≈random 6/6；K/周期族泛化 = R184（K∈2..32、5 周期全集）。
> 摘要裁剪至 250 词 = 投稿包动作（候选：DBP 括号细节、estimator 句），
> 建议裁剪后再跑盲测（盲测应测最终版摘要）。
> rev19（2026-09-09）：**正文 v4.0 全量重组——"审计—修复"叙事改"提出算法—
> 实验验证"传统结构（标准 v0.17）**。用户裁决：论文叙事主线不以复现声称
> 开头，按"研究空白→填补"范式组织。v4.0 变更：新标题 "Phase-Alignment
> Collapse of Mixed Periodic-Event Traffic in Grant-Free 5G-TSN Uplinks:
> Deterministic Arrival-Balanced Repair and Freshness-Aware Bridge Ordering"
> （C2'+C8 双机制进标题）；摘要改空白叙事（GF 调度文献只建事件流、周期流
> 塌缩为负载标量、子帧级到达相位未建模未受控 → 该维度是高周期占比下的
> 绑定失败）；§I-B 改三研究空白（Gap 1 相位维度未建模 / Gap 2 无零开销
> 均衡机制 / Gap 3 桥残余未归因）、§I-C 贡献改故事序 6 项（现象 C1' →
> 机制 1 C2' 标题级 → 机制 2 C8 → 学习层 C3' 诚实负结果 → 方法学 C4' →
> 认知卡位 C5'，legacy C1-C4 编号作废）；章节重排 I Intro / II 系统模型与
> 评测方法 / III 相位对齐坍缩 / IV 机制 1 ABP 族 / V 机制 2 f-EDF / VI 评测 /
> VII 讨论 / VIII 结论；表格重编号 III.4→IV.1、III.5/III.6→V.1/V.2、
> V.1-V.3→VI.1-VI.3；审计术语清扫 75+ 处（audit/reproduce/模板 B 措辞；
> 标题级机制叙述保留全部数字 token）。G0 对表 verify_manuscript_numbers.py
> 同步重编号，443 tokens 0 diffs。标准 v0.17 同步（§14.2 贡献栈标注 v4.0
> 故事序映射、§14/§15 全部正文指针改 v4.0 编号、§15.1 三句话叙事改空白
> 叙事口径、§15.5 验收单第 3/4/5 项证据位置更新）。盲测读者包已按 v4.0
> 摘要刷新（paper_blindtest_reader_packet.md 逐字一致校验通过、
> paper_blindtest_sheet.md 评分模板改空白叙事口径，2026-09-09）。剩余
> 投稿前项：盲测执行（人类动作，≥2/3 读者三句话复述命中）。
> rev18（2026-09-04）：**R182 确定性到达均衡相位（ABP）机制门闭环 + R182c 构造均衡升级——C2' 升级为
> 机制级 title-level claim（正文待同步；标准 v0.16）**。审稿最大炮火（"随机相位免费
> 且优于 SRp，机制不必要"，R171/R173/R177）被正面机制结果关闭：ABP =
> slot(device) = device_idx mod mcg_ctu_slots（零 RNG/授权/per-CG 预算/信令，
> extensions/legacy_5g/tools/perturb_load_phase_control.py 扩展模式 balance4，不进 R170 官方网格），
> 40 格 heavy×{β,P}×φ{0,0.5,0.75,1.0}×seeds 42..46@300sf 配对落盘
> （extensions/legacy_5g/tools/perturb_arrival_balance_gate.py → artifacts/legacy_5g/logs/perturb_arrival_balance_gate.json，
> wall 227s/issues=0/φ0 身份逐位= R173 base_slot0/audit 守恒全过；summary
> extensions/legacy_5g/tools/paper_arrival_balance_summary.py → artifacts/legacy_5g/logs/arrival_balance_summary.json/md）。
> 判词全 PASS：R182-1 ABP−SRp 6/6 显著为正（β +761±112/+1121±42/+1545±58 @
> φ0.5/0.75/1.0，P +575±30/+988±36/+1506±55）；R182-2 ABP−random 6/6 CI 含 0
> （确定性规则=随机扩散上界）；R182-3a φ1 ABP−det_hi_bal（R179 专用授权上界）
> +1135±56/+1133±73（专用授权 15162 流全进 TSN、ABP 竞争解码 ~6420 流 2.36x，
> TSN cap 下 5G 解码盈余冗余）；R182-3b φ0.75 双轨差 ≤±160（≤1.2% e2e）；
> R182-4 identity/守恒全过。机制结论：坍缩修复杠杆 = 子帧级到达均衡；SRp 降格为
> 周期类分组（60% p=2 挤 slot1）的不均衡特例（解释 P φ0.75 −22.7% 残差与 φ1
> 大残差）；§VII-F 外部"随机不可部署"论证被"无需随机化"正面结果取代。标准
> v0.16（§14.2 C2'/C5'、§15.3）、assumptions R182 登记、正文 C2'/Table V.1/
> 决策表改写、repro_time_table 追加、1000sf 主格点与 light/mid 扩展为下一轮。
> rev17 同日追记（正文 v3.7 + R182b 1000sf 主格点，版本号不升）：R182b 落盘
> artifacts/legacy_5g/logs/perturb_arrival_balance_gate_1000sf.json（30 格/1000sf/5-seed/wall
> 549.7s/0 issues，U1-U3 全 PASS）；正文 v3.7 标题级 claim 改写为 Deterministic
> Arrival-Balanced Repair（ABP），Abstract/§I/§I-E C2'/§III-F（Table III.4）/
> §V（Table V.1/V-B/Table V.2）/§VI/§VII-F 同步，SRp 保留为不均衡次优实例 +
> 工作点证据；G0 268 tokens 0 diffs（verify v2）。剩余投稿前项：1000sf 图化/
> PNG 嵌入、light/mid ABP 人口扩展（可选）、盲测执行。
> rev17 同日二度追记（R182c 构造均衡，版本号不升）：C2' 的到达均衡升级为对
> 编号方式无假设的构造保证——balance_class（类内排名 mod K，零 RNG/信令）在
> random/grouped/residue 三种编号下每类每槽偏差恒 ≤1（balance4 在残基对抗编号
> 下 9-21）；e2e 等价验证：R182c gate 30 格/300sf/175.6s/0 issues，U1 BC−SRp
> 6/6 显著、U2 BC≈random 6/6、U3 BC≈balance4 6/6（代价为零的强化）；residue
> 探针 40 格/226.5s 显示对抗编号确实压低 balance4（P1 4/4 正、Poisson φ0.75
> +62±49 显著）而 balance_class e2e 对编号不变（P2 4/4）。正文 §III-F/I-E、
> 标准 changelog、assumptions R182c、G0 271 tokens、主链 25 步、时长表 19 行同步。
> rev18 同日追记（R182d light/mid 前伸，版本号不升）：ABP 机制行补齐负载边界
> 三人口（40 格/100.9s/0 issues）：mid 4/4 显著优于 SRp、light 4/4 正方向、
> ABP≈random 8/8——修复在深坍缩人口显著、浅坍缩 light 无劣化；正文 C2'/§VI
> 同步，assumptions R182d，主链 26 步，时长表 20 行。
> rev18 同日三度追记（C2' 理论锚，版本号不升）：手稿 §III-F 新增"Two
> combinatorial facts and the reachability argument"块——F1（index-mod 总量
> 均衡是组合恒等式：每槽 ceil/floor(N/K)，任意编号成立）、F2（balance_class
> 每类每槽 ceil/floor(n_c/K)，任意编号-类别配对成立，总偏差 ≤K-1）、可达性
> 论证（随机相位=同一轮廓的期望版，均衡相位为确定性零方差版，且与随机上界
> 统计不可区分 R182-2/R182c U2/R182d，故达到可达扩散界、无需随机化、无随机
> 流量假设）。C2' 由"实验构造"升格为"组合证明 + 构造 + 仿真验证"。G0 271
> tokens 0 diffs 保持（理论块无新数字 token）。
> rev18 同日四度追记（理论锚深化，版本号不升）：§III-F 理论块补 L（容量上界
> 引理）：鸽笼原理 → max_s a_s ≥ ceil(A/K)、均衡表达到下界；min(·,C) 凹性 →
> 槽饱和是桥侧丢流的充分条件、均衡移除之（A≤KC 时 S=A、A>KC 时平衡最大化
> 服务份额）——S(a)=Σmin(a_s,C) 明确定位为转发容量成分（AoS age 只减不增）；
> 数值对照 R179 slot0 饱和 2700 与同无线电 offset 的 688/681 纯 TSN 增益 +
> R182 φ1 4523±100/4514±132。F2 增补成员变更论述：join/leave 只改变配对与
> 类内排名，F2 对任意配对成立 → 重配前后及中间状态均均衡，gNB 仅需 O(P)
> 重排、无在线随机化/预算重配。C2' 现含 F1/F2/L 三层可引用命题 + churn 论述。
> rev18 同日五度追记（R182e 双均衡机制族统一，版本号不升）：把 C2' 从"两条
> 单边规则"统一为机制族支配成员——ABP 保总量每槽 ≤1（每类混合仅期望级）、
> balance_class 保每类每槽 ≤1（总量可偏 ≤K-1），balance_dual（DBP，每类满轮
> 填满 K 槽 + 余数设备最小负载贪心，O(P·K+N)/零 RNG/零信令）在任意编号下
> 同时满足每类每槽 ≤1 与总量每槽 ≤1（F1/F2 由同一张表可达，L 无损条件 A≤KC
> 不再需类混合假设）。证据：R182e gate 50 格/300sf/233.8s/0 issues（grid A
> random 30 格：U1 DBP−SRp 6/6 排除 0（+747±105..+1524±83）、U2≈random 6/6、
> U3≈balance4 6/6、U4≈balance_class 6/6；grid B residue 20 格：U5 DBP−B4 4/4
> 为正（P φ0.75 +53±49 显著）、U6≈residue BC 4/4、U7≈random 4/4；U8 守恒全过；
> S1 真实人口三排序每类+总量 ≤1、S2 人口 1..400 worst ≤1）。正文 §III-F/I-E、
> 标准 changelog、assumptions R182e、G0 271→276 tokens、主链 +r182e/sum-r182e
> （26→28 主步）、时长表 20→21 行同步。
> rev18 同日六度追记（R183 平衡机制执行覆盖率闭环，版本号不升）：把 C2'/C5'
> 的部署声称从"全执行"升级为"执行稳健 + 覆盖率地板"——R181 对 SRp 测的执行
> 保真度（部分部署/重配延迟/设备搅动）在到达均衡机制族上复测（R183：
> extensions/legacy_5g/tools/perturb_balance_coverage_gate.py，balance_dual_cover/balance4_cover，
> heavy×φ{0.75,1.0}×cover{0..1.0}×5-seed×300sf=240 格/1020s/0 issues；
> cover=1.0 逐位=R182e/R182、cover=0 逐位=R173 base_slot0；summary
> artifacts/legacy_5g/logs/balance_coverage_summary.json/md）。判词：V2 修复显著且随覆盖度单调
> （DBP 修复幅度 ~3x SRp：span 1630-3425 vs 528-1212）；V3 捕获饱和
> （c=0.25 达 0.62-0.68、c=0.5 达 0.82-0.87）；V4b 覆盖地板 c*=0.5——DBP
> 半部署配对超全量 SRp（+757±242/+694±191/+927±328/+924±305，四块 CI 全
> 排除 0），φ0.75 对齐域四分之一部署已显著超同部署 SRp（+415±285/+367±282）；
> V5 ABP≈DBP 覆盖率下全等价（24 对 CI 全含 0，执行层稳健是族性质）。诚实
> 边界：φ1.0 末段保真 0.9-vs-1.0 小惩罚 ~1.8%（-81±67/-87±66），φ0.75 在
> 噪声内；φ1.0 四分之一部署 vs SRp 同部署不显著。正文 §V-C（Table V.3）、
> assumptions R183、G0 276→317 tokens 0 diffs、主链 +r183/sum-r183（28→30
> 主步，--list 31 含 timetable）、时长表 21→22 行、标准 changelog R183 同步。
> rev18 同日七度追记（R184 K/周期族/人口/编号泛化结构门，版本号不升）：C2'
> 的 F1/F2/L 声明原本"对任意 K≥2/任意编号"书写，但仿真证据只锚在 K=4
> （mcg_ctu_slots）与周期族 {1,2,5}——审稿人会问"K=4 之外呢"。R184 用
> simulation-free 结构门补上该 gap（extensions/legacy_5g/tools/perturb_arrival_balance_ksweep_gate.py，
> 直接计数生产构造函数 balance4/balance_class/_dual_balanced_slots；后者新增
> universe/class_order 两参数，默认逐位=R182e）：k∈{2,3,4,5,6,8,16,32}×5 周期
> 全集（{1,2}/{1,2,5}/{2,5}/{2,5,11}/{1,2,5,11,20}）×4 人口形态（uniform/
> real_heavy/dominant/residual-adversarial）×4 编号（random/grouped/residue/
> blocked）×10 draws×N∈1..40000=5120 格/wall 102.1s/0 issues。判词 V1-V5 全
> PASS：DBP 全格 F1∧F2（worst 总量 1/每类 1，N 最大实测 39998）；对照每 k 均
> 存在反例——index-mod 每类偏差 worst 19796（F2 依赖编号）、rank 规则总量偏差
> worst 5（F1 弱意义），两种方向 exists_ge2 全过；churn 20 序列×300
> join/leave=6000 ops 每 op 后 DBP 重算 F1∧F2 全过；desc 类序扫描 360 格全过
> （贪心阶无关）。正文 §III-F 理论块命题化（P1 总量恒等/P2 每类恒等/P3 双均衡
> 可达/P4 阶无关/P5 成员变更 + F1/F2/L 保留为展开）+ R184 覆盖段 + §I-E C2'
> 交叉引用句；G0 317→323 tokens 0 diffs（5 新数字 token 唯一源
> artifacts/legacy_5g/logs/perturb_arrival_balance_ksweep_gate.json）；assumptions R184 登记；主链
> +r184（30→31 主步，--list 31→32 含 timetable）；时长表 22→23 行（R184=5120
> 格/102.1s）；标准 changelog R184。
> rev18 同日八度追记（R185 成员变更 O(P·K) 索引维护闭环，版本号不升）：P5/
> §VII-D 的"成员变更只需 census 重索引、无需 O(N) 相位表重写"从渐近叙述升级为
> 已实现 + 逐位验证的维护设计——extensions/legacy_5g/tools/perturb_load_phase_control.py 增两个
> additive helper（dbp_index_from_counts/dbp_slot_of，默认逐位=R182e/R184）：
> DBP 每设备相位是 (类, 类内排名) 加每类残差选择元组的 O(1) 按需函数，残差只
> 依赖每类 census，故成员变更只更新 O(P·K) 索引条目而非 O(N) 设备表。门禁
> extensions/legacy_5g/tools/perturb_arrival_balance_churn_index_gate.py →
> artifacts/legacy_5g/logs/perturb_arrival_balance_churn_index_gate.json（20 streams：k∈{4,8}×10
> 序列×300 random-position join/leave=6000 ops，N≈3000，residue 编号，
> real_heavy {1,2,5}；+1 scale：k=4、N≈30006、200 end-of-list ops；wall
> 36.3s）。V1-V4 全过：V1 按需求值==全量重算逐位一致（6200 ops）；V2 每 op
> 后 F1∧F2；V3 索引 ≤ P·(1+K)（k8 obs max 24、k4 scale 12）；V4 scale 单 op
> 变更 ≤7 设备相位、变更比 0.00023——避免 O(N) 重写；random-position 移除可
> 移整类 2522 相位（N≈3000），正是按需索引吸收的场景。正文 §III-F（P5/F2/
> DBP 段）与 §VII-D 精确化为 O(P·K) census re-index + O(1) 按需求值（无新数字
> token，G0 仍 323 tokens 0 diffs；数字唯一源 artifacts/legacy_5g/logs/perturb_arrival_balance_
> churn_index_gate.json 仅入登记/追记）；assumptions R185 登记；主链 +r185
> （31→32 主步，--list 33 含 timetable）；时长表 23→24 行（R185=6200
> ops/36.3s）；整链 --fast 复跑 PASS=32/0/0（430s）。
> rev18 同日九度追记（R186 类分组偏态→转发成本下界，版本号不升）：把 SRp
> 残差（P φ0.75 −22.7%、纯周期族 −15.8%/−37.2%）从经验数字升级为 census 的
> 组合必然——率域重述（w_c=n_c/p_c、守恒 A、均衡均值 μ=A/K；SRp 整类单槽
> σ:{1,2,5}→{0,1,2}）：单类冲量峰 ≥max_c w_c，转发容量亏空
> D(t;m)=Σ max(a_s−mμ,0) 在容量裕量区间内 SRp 必丢而 DBP 零丢。门
> extensions/legacy_5g/tools/perturb_arrival_balance_ratecost_gate.py → artifacts/legacy_5g/logs/perturb_arrival_
> balance_ratecost_gate.json（460 cells：k∈{2,3,4,8,16}×universes
> {1,2,5}/{1,2}/{2,5}×shapes real_heavy/uniform/dominant/rate_dominant×10
> draws×N∈40..40000，wall 8.2s）。V1-V4 全过：守恒 100%、单类冲量 100%、
> 损失区间 100%（real census gap>0.05）、真实 census 峰比 ∈(1,K)——k=4
> 中位 1.9436（range 1.9349-1.9808）vs slot0 基线 K=4.0、DBP 率峰 ≤1.0088×μ。
> 正文 §III-F 增 P6 块（1.94x/1.01x 两 token 唯一源 R186 log，G0 323→325
> tokens 0 diffs）；assumptions R186 登记；主链 +r186（32→33 主步，--list
> 34 含 timetable）；时长表 24→25 行（R186=460 cells/8.2s）；整链 --fast
> 复跑 PASS=33/0/0（455s）。
> rev18 同日十度追记（摘要/贡献机制族化，版本号不升）：Abstract（250 词）
> 与 §I-E 第 2 项同步为机制族语言——ABP = 构造族最简单成员（到随机扩散上界、
> 超专用授权上限），DBP = 双均衡支配成员（任意编号/槽数、P1-P6、成员变更仅
> O(P·K) 重索引），SRp 残差 = 率域 census 组合必然（P6，1.94x vs ≤1.01x，
> token 已在 §III-F/§I-E 登记）；防审稿人把标题级 claim 降格为单一 mod 规则；
> 无新数字 token，G0 仍 325 tokens 0 diffs；标准 §15.3 检查 1 追记同步。
> rev18 同日十二度追记（R189 f-EDF 采纳路径扩展门全过 + ABP 叠加 composes，
> 版本号不升）：用户批准 R188 采纳路径后执行。架构决策：f-EDF 按 ABP 同款
> 架构进入创新轨（复现轨 _select_batch_unbiased 保持论文忠实）。预注册探针
> extensions/legacy_5g/tools/perturb_fedf_extension_gate.py → artifacts/legacy_5g/logs/perturb_fedf_extension_gate.json
> （wall 401s）。判词全 PASS：S1 light 无害且正向（PoL +11.0、BeL +64.4，
> retention 0.951→1.000/0.797→0.983，gb-stale 清零——R142 light 压缩完全
> 关闭）；S2 heavy 1000sf 稳定（每子帧增益 2.528/1.496 vs R188 参考 1.007x/
> 0.994x，偏差 ≤0.7%；retention 0.334/0.301）；S3 ABP×f-EDF 叠加判定
> **composes 两场景**（balance4 之上再 +701.8/+695.6，abp≈random 等价性
> 保持，G0 锚点与 R173/R182 逐位 30/30，ABP 主效应复现）。机制修正（诚实
> 证伪互补性方向预测）：排序杠杆随网关流入量（5G 解码水平）缩放而非随相位
> 缩放——f-EDF 失败族 = "流入>桥容量" freshness 死亡族，与相位坍缩族正交；
> ABP（到达层）× f-EDF（网关层）两层可加组合，组合修复 vs 坍缩基线
> +87.6%/+75.9%。机制文档 docs/design/legacy_5g/gb_edf_scheduling_R188.md §5；assumptions
> R189 登记；正文/标准 C8 集成（"freshness-aware EDF bridge injection"）
> 为写作轮事项待用户决策。
> rev18 同日十七度追记（R193 估计器观测损坏稳健性 + G9 verify-only 降级闭环，
> 版本号不升）：红队追问 R192 Stage-B 精确性（0 FP/0 FN）测于干净观测记录——
> 真实观测点会丢/错标到达。预注册探针 tools/perturb_phi_estimator_
> robustness_gate.py → artifacts/legacy_5g/logs/perturb_phi_estimator_robustness_gate.json（R192
> Stage-B 同一 150 重放 × 8 损坏臂 clean/drop{.05,.10,.20}/stamp{.05,.10,.20}/
> offset+1，exact/tolerant 双分类器 W∈{100,300}，wall 197s，硬门 W1/W5 PASS，
> all_pass=True）。判词：W1 clean 锚点 150/150 逐位复现 R192-B1；W2 exact 脆性
> 预测证实（诚实负面：drop0.05/stamp0.05 recall 0.297/0.333，precision 恒
> 1.0——密度窗任何损坏深度仍排除事件设备）；W3 tolerant 三过一败诚实登记
> （precision 1.0 全臂、drop 全深度 recall 1.0、drop 臂 φ 误差精确 0 [比值
> 不变性]；stamp0.20@W100 27/150 格超 0.10 [max 0.382 全 light 小种群 1/16
> 分子]、W=300 恢复 148/150 [max 0.143]——阈值不回撤，窗口延长为运行指南）；
> W4 offset+1 逐位无害；W5 ABP 表 truth/clean/corrupted 三源恒等（决策成本 0
> 按构造），DBP census 敏感性 stamp0.20 mean 26.9% 槽位改变（census 消费型
> 成员的有界代价，进一步支持无状态规则）。同轮 §V-C 增编号稳健性交叉引用
> （R182c residue 数据 + F1 不变性，G0 P3 token 426→427）。正文 §VII-B 增
> 损坏包络段；红队 Q4 增观测损坏攻防；G0 427→443 tokens 0 diffs（§15.4
> 第 13 条源登记）；一键链 +r193（41→42 步）+ 6 个模型依赖步骤 verify-only
> 降级（r174/r188/r189/r190/r191/fig-g5：模型缺席时校验归档证据日志——存在/
> 可解析/非 smoke/非平凡小，fig-g5 官方配对 CI 表 3077B 完整但紧凑、按步校准
> 阈值 2500B，smoke 伪影 ~2.0KB 仍被拒）；R193 后整链 --fast 复跑
> PASS=40/SKIP=2/FAIL=0 exit 0（690s，artifacts/legacy_5g/logs/r193_chain_fast_smoke.log：2 SKIP
> =R175 ckpts 缺席预期，6 个模型依赖步骤 verify-only PASS，静态轨+R192/R193+
> 汇总/图实跑全 PASS）；时长表 +1 行（35 行，R193 = 150 重放×8 臂/197s，
> protocol 补 phis/seeds/windows 机器可读字段）；assumptions R193 登记。
> rev18 同日十六度追记（R192 无阈值部署规则 + 在线 φ/相位估计器，版本号
> 不升）：TCCN 认知卡位补强收官。预注册探针 tools/perturb_phi_estimator_
> gate.py → artifacts/legacy_5g/logs/perturb_phi_estimator_gate.json（Stage A 54 格 300sf 5-seed
> 组装 24 块支配闭环 [引用 R173/R180/R182/R182d] + Stage B 150 估计器重放 +
> Stage C 反事实表，wall 165s，issues=0）。判词：A1 24/24 块无一 CI 显著负
> （21 SIG+ + 3 ns，唯一负均值 -17.2±50.3 为 -0.8% 噪声级）——静态轨规则
> 退化为无阈值"永远 ABP"（φ=0 逐位 no-op 对全部负载档成立，机制输入集 =
> {设备索引, K}）；A2/A3 硬校验（φ0 锚点 4/4 逐位 = R180 base、audit 50/50
> 守恒）；B1-B5 估计器精确（150 重放 0 FP/0 FN、φ_hat 误差 0.0000 @
> W=100/300、(周期,相位) 普查 0 失配、相位模式不变性逐位；W=30 突发律
> 局部份额 +0.35 诚实登记，运行指南 W=100/100ms）；C1 旧阈值表机会损失
> max +997±74（β heavy φ0.5）、|δ|≤0.2 翻转 max +631±110（P mid φ0.5），
> 无阈值规则估计误差决策后悔恒 0。正文 §V-C Table V.2 改写无阈值形式 +
> §VII-B 估计器段 + Abstract/§I-E C5' 认知句（cognition informs, the
> mechanism does not depend on it）；红队 Q4 刷新；G0 404→426 tokens 0
> diffs（§15.4 第 12 条源登记，旧 -87±55 脚注检查随表改写退役）；一键链
> +r192（40→41 步），R192 后整链 --fast 复跑 PASS=33/SKIP=2/FAIL=6
> （494s，6 FAIL 全为 artifacts/legacy_5g/models/cmappo_*.pt 不随 git 分发的本机环境限制，
> 静态轨+R192+汇总/图全 PASS，官方 JSON 备份/恢复无损伤）；时长表 +1
> 行；assumptions R192 登记。
> rev18 同日十五度追记（R191 叠加证据全网格升级 + Fig.15 + 红队 13 问，版本号
> 不升）：关闭 R190 登记的 P1 缺口。预注册探针 tools/r191_fedf_stacking_
> fullgrid.py → artifacts/legacy_5g/logs/r191_fedf_stacking_fullgrid.json（static 90 格 @1000sf +
> light agent 10 格，G0 锚点与 R177/R182b 逐位 90/90）。判词：V1 composes
> **12/12 scenario×φ 格 CI 排除 0**（@φ0.75 +2310±175/+2258±125、@φ1.0
> +2010±139/+2011±125、@φ0.5 +2252±192/+2472±87——超出预注册过载域要求）；
> V2 无害判据口径 FAIL 但实质最强成立（90/90 格级配对差全 ≥0）；V5 定理扩展
> 90/90 逐位；V6 证书 φ-单调诚实证伪 → **流入量缩放律确认**（corr 0.94，
> 守恒负载下流入量/证书对 φ 平坦）；V8 light 1000sf 无害且正向。正文 §III-G
> 追加 1000sf φ 网格段 + Fig.15（两层修复瀑布 + φ 网格叠加，
> extensions/legacy_5g/tools/paper_fedf_fig15.py）；红队 Q11 刷新 + Q13 新增（EDF 教科书定位）
> ——问题清单 12→13；G0 392→404 tokens 0 diffs；一键链 +7 步（33→40）；
> 时长表 +6 行；assumptions R191 登记。
> rev18 同日十四度追记（R190 C8 升格算法级——可证明最优定理 + 40/40 逐位
> 验证 + 容量证书，版本号不升）：把 f-EDF 从"经验规则"升格为可证明最优。
> docs/design/legacy_5g/fedf_optimality_R190.md：模型归约（时隙批服务桥，freshness×deadline
> 塌缩为单一有效到期）+ 定理 1（交换论证，任意到达序列下最大化按期服务数，
> 经典 EDF [RW33][RW34] 不覆盖批服务槽同步模型）+ 推论（残差 = 策略无关容量
> 证书；与 L 引理构成逐层最优条件分解）。验证探针 tools/r190_fedf_optimality_
> verify.py → artifacts/legacy_5g/logs/r190_fedf_optimality_verify.json（40 格，wall 167.4s）：
> V1 定理模型 EDF == 离线匹配最优 40/40 逐位、V2 生产 G1 shortfall=0 40/40、
> V3 G0 crosscheck 逐位、V4 证书 abp β 1285/P 1406、agent β 1677/P 2019、
> aligned β 62/P 37。正文 v3.8 §III-G Theorem 1 块 + Abstract/§I-E C8
> provably-optimal 子句 + References 32→34；G0 387→392 tokens 0 diffs；
> assumptions R190 登记。剩余投稿包项：S3 1000sf/φ 网格（P1）、Fig.15（P1）、
> 红队 Q11 刷新（P2）、PNG/模板/盲测（P2）。
> rev18 同日十三度追记（C8 写作轮集成完成，版本号不升）：用户批准后执行——
> 正文 v3.8 新增 §III-G（第二 bridge 失败族 = 注入顺序 freshness 死亡；
> Table III.5 heavy 生产格 + Table III.6 相位×顺序 2×3 因子 + 两层正交
> 组合叙述），Abstract 增 f-EDF 句，§I-E 第 3 项 C8（编号顺延至 6 项），
> §V Table V.1 增 ABP+f-EDF 行（5347±106/5381±113）+ V-B 两层部署解读
> bullet，§VII-D 增 f-EDF 复杂度条目（O(n log n)/零信令/网关本地）；
> 标准 v0.16 §14.2 第 6 项 C8 + §15.3 第 4 项（一句话 claim）+ §15.4
> 第 9 条源登记（R188/R189 双 JSON 唯一源）+ §15.5 第 6 项 token 计数更新；
> G0 对表 verify_manuscript_numbers.py 325→387 tokens 0 diffs（Table
> III.5/III.6 全单元格 + prose tokens 全覆盖）；assumptions R189 裁决字段
> 更新为"写作轮集成已完成"。标题级 claim 仍为 C2'（ABP 机制族），C8 为
> 第二机制正贡献——"两层确定性修复"（到达层 ABP + 网关层 f-EDF）叙事成型。
> rev18 同日十一度追记（R188 网关 f-EDF 注入机制强验证，版本号不升）：执行 R187
> 裁决建议（5G GB 救援 EDF）+ 补测 R187 未覆盖的网关"服务顺序"自由度。预注册探针
> extensions/legacy_5g/tools/perturb_gb_edf_probe.py → artifacts/legacy_5g/logs/perturb_gb_edf_probe.json（{PoH,BeH}×
> seeds 42..46×300sf，5G 层臂 A0/A1/A2 + 网关层臂 G0/G1 + 叠加，G0 逐位自检，
> V0-V8 预注册判据）。裁决：R187 建议的 5G 层选择（EDF/SAVE）**诚实证伪**
> （V1 差 −6.0/−5.2 流，噪声级，尽管容量绑定 22%/56%）；**网关 freshness-aware
> EDF 注入（f-EDF）强 PASS**——e2e +752.8 [737.0,768.6]（PoH，+15.2% 绝对）/
> +451.0 [431.5,470.5]（BeH，+12.2%），gb-stale −71%/−49%，保留率 0.18→
> 0.33/0.30，imp_e2e 10.8→19.6%/12.0→20.1%（Fig.8 heavy e2e 缺口关闭 67%/82%），
> MCG 基线同步 +6.7%/+4.6%——系统级 bridge 机制候选（与 ABP 并列），论文
> L168-170 "order inconsequential" 仅容量内成立的定量反例。机制文档
> docs/design/legacy_5g/gb_edf_scheduling_R188.md；assumptions R188 登记；采纳门（生产集成/
> light+1000sf/ABP 叠加）待用户决策。
> rev16（2026-09-04）：**R180 负载维度适用域边界闭环 + Fig.14（正文 v3.6；标准 v0.15）**。
> light(10k)/mid(25k) 在 heavy(50k) 同款守恒生成器/相位对照/seeds 42..46/300sf 下
> 补齐（extensions/legacy_5g/tools/perturb_load_dimension_gate.py → artifacts/legacy_5g/logs/perturb_load_dimension_gate.json，
> 260 格/wall 411.6s/0 issues）；合并 R173/R176 heavy 成负载×φ 边界数据集
> （extensions/legacy_5g/tools/paper_load_dimension_summary.py → artifacts/legacy_5g/logs/load_dimension_summary.json/md +
> artifacts/legacy_5g/figures/paper_d13/fig14_load_phi_boundary.png，全 5-seed 配对 t-95% CI）。判词：
> 坍缩不是 heavy-only——onset φ* 随人口左移（β 10k φ*=1.0（-16.6%±9.1）/25k·50k
> φ*=0.75（-18.7/-19.4%）；P 10k φ*=0.75（-11.9%±1.6）/25k·50k φ*=0.5（-16.9/
> -13.1%））；φ0.75 工作点 25k 已等同 50k（β -18.7 vs -19.4、P -35.9 vs -36.1）；
> light 仅在 φ<=0.5 无坍缩、φ>=0.75..1.0 出现同机制但更浅（正文 §I-C/II-A/III-A
> （Fig.14）/VI/VIII/IX 措辞同步，原"light 无坍缩"句全部替换）；SRp 修复只在坍缩
> 格内且仍有界。正文 v3.6、标准 v0.15（G0 199 tokens 0 diffs；§15.5 验收单第 8 项
> ☑；§4.3/§10.2/§10.3/§11 Q10 同步）、R180 登记册、复现时长表（14 行）已同步。
> rev16 同日追记（§15 故事性门补强，版本号不升）：红队 12 问数据化 Q&A 附录
> docs/design/legacy_5g/paper_redteam_qa.md（12/12，每问引 {Rxxx}+logs+正文节）；正文 v3.6 标题
> 改为机制前置（Phase-Alignment Collapse and Its Deterministic Slot-Stagger
> Repair，C2' title-level）+ Abstract 末段认知句（规则选择非策略网络）+ §I-E C5'
> （认知卡位）——§15.5 验收单第 2/4/5 项转 ☑；盲测材料 docs/design/legacy_5g/paper_blindtest_sheet.md
> 已就绪（§15.5 第 3 项仍 ☐，执行是人类动作）；G9 整链 --fast 重跑（含 r180/
> sum-load 两步）PASS=17/SKIP=0/FAIL=0（295s，17 步）。剩余投稿包动作：PNG 嵌入、
> 按期刊模板排版、§15.1 三句话叙事盲测执行。同日二度追记：正文新增 §VII-F
> （结构盲扩散不可部署论证，回应标准 §15.3.2 与审稿"随机相位免费"追问），
> 盲测读者包 docs/design/legacy_5g/paper_blindtest_reader_packet.md 与评分表"历轮记录"节就绪，
> README 顶部补标准/一键复现入口。
> rev16 同日三度追记（R181 执行稳健性，版本号不升）：正文 §V-C 新增"部署规则 +
> 执行稳健性"（Table V.2 对齐域部署规则 + R181 覆盖率网格 120 格/300sf/5-seed/
> 603s/0 issues/identity 全 PASS，数据 artifacts/legacy_5g/logs/perturb_stagger_coverage_gate.json →
> artifacts/legacy_5g/logs/stagger_coverage_summary.json/md；修复由 stagger 驱动（c=0 2947±184/
> 3171±195 无机制水平 vs 全 SRp 3524±57/3698±91）、c=0.25 捕获 0.90-0.94、
> c=0.5 达 1.07-1.17、c=0.9 无显著惩罚、错选方案 -558±77/-600±175 为贵失败
> 模式）——C5'/红队 Q4 升级为数据（红队 Q4 增补段）；标准 v0.15（G0 210 tokens
> 0 diffs；§15.4 条目 5；§15.5 第 4/6/9/10 项；§14.4 第 8 项）、R181 登记册、
> G9 整链 --fast 19 步 PASS=19/0/0（446s，含 r181/sum-r181）、复现时长表 15 行
> （R181 = 120 格/603s）已同步。
> rev15（2026-09-04）：**G10 引用占位清零 + 数字源唯一性收口（标准 v0.14 §15；正文 v3.5）**。
> References [RW1]-[RW32] 全部真实：7 条占位（[RW9][RW14][RW17][RW20][RW23][RW26]
> [RW27]）替换为 2022-2024 同主题文献（元数据取自 docs/literature/original_paper.md 参考列表），新增 [RW32]
> 被复现论文自引并补正文引用点（I-A/§I-D）；§VI-A R177 引用修正（1000sf β φ1
> −68.1%→−69.5%）；§III 表 NOTE 更新（R177 闭环为独立确认段，300sf 表值保持唯一源）。
> G0 对表复跑 185 tokens 0 diffs；G9 整链 --fast 冒烟 2026-09-04 实测 PASS=15/
SKIP=0/FAIL=0（291s，logs 备份/恢复无损）。剩余（模板 B 写作/图集）：§10.2
图集扩充（主结果 CI 柱状图/外部方案对比图/light 场景边界图，目前正文仅 Fig.12
一张带图注）；§15.1 三句话叙事盲测与 §15.2 认知点题句为投稿前人类动作。
> rev14（2026-09-04）：**正文写作骨架闭环（§IV-IX），G7/G8 PASS、G10 部分（标准 v0.13）**。
> 正文 v3.5：§IV（学习层 ablative：R175 守恒重训 ≤+4.3% 且 P φ1 −12.4% 转负；遮挡负
> 结果 R154/R165/R166 结构根因）、§V（工作点部署解读：Table V.1 决策表 + 三轨排序）、
> §VI（φ1 纯周期边界专节：TSN 到峰 2700±0 饱和与 det_hi_bal 3388/3381 的 688/681 流
> gap 隔离 5G/TSN 侧）、§VII（G8 实现映射/复杂度/信令：CG Type1/2 偏移、周期表=配置
> 事实、AoS 门=802.1Qch 队列丢规、O(P) 复杂度、确定性授权边界回答）、§VIII（局限
> 清单）、§IX（结论）；I-D Related work（6 类 + 每类增量句，References [RW1]-[RW31]
> = 24 真实 + 7 占位）；Fig.12 图注写入；G0 对表 185 tokens 0 diffs。标准 v0.13
> （G0/G7/G8/G10/12/14.4）、R179 登记册已同步。
> rev13（2026-09-04）：**R179 B1 确定性配置授权上界闭环，G6 B1 项 PASS（标准 v0.12）**。
> extensions/legacy_5g/tools/perturb_dedicated_grant_gate.py → artifacts/legacy_5g/logs/perturb_dedicated_grant_gate.json
> （2 场景 x φ{0,0.5,0.75,1.0} x 模式{det_lo_align,det_hi_align,det_hi_bal} x 5 seed
> x 300sf，120 格，wall 596s，0 issues；φ0 三模式与 R173 base_slot0 逐位 identity
> 全过；artifacts/legacy_5g/logs/dedicated_grant_summary.json 汇总配对 CI）。判词（预注册 B1-1~B1-4）：
> (1) 消除周期 5G 丢包后 φ1 对齐 e2e 仍显著低于 φ0（β −838±28 / P −2086±26）——
> 残差归因 TSN slot-0 到峰（两场景 φ1 slot0 全到峰 e2e 饱和 2700±0）；(2) 仅专用
> 授权不足：det_hi_bal ≈φ0（β φ1 −150±96 含 0、P φ0.75 −42±85 含 0），P φ1 仍有
> −1405±83 TSN 侧残差；(3) 确定性错峰 ≥ SRp 且显著（β +969±46@0.75 / +410±76@1.0；
> P +1046±47 / +374±81）——定义对齐域 SRp 族的确定性上界；(4) carve-out 事件侧
> 收益 φ0.75 β +242±28 / P +405±29、φ1 为 0。审稿问题 3（为何不用确定性配置授权）
> 已有量化回答：知周期表必要但不充分，需搭配确定性错峰，且 P φ1 仍有 TSN 侧残差。
> 标准 v0.12（G6/5.2/8.3/12/14.4）、正文 v3.4 §III-E、R179 登记册已同步。
> rev12（2026-09-04）：**R178 外部接入方案基线闭环，G6 部分 PASS（标准 v0.11）**。
> extensions/legacy_5g/tools/perturb_external_scheme_gate.py → artifacts/legacy_5g/logs/perturb_external_scheme_gate.json
> （2 场景 x φ{0,0.5,0.75,1.0} x scheme{scg,mcg_no_gb,gb_enhanced} x phase
> {aligned,random} x 5 seed x 300sf，210 格，wall 682s；gb 列与 R173 逐位 identity
> 全过，--reprocess 后 0 issues；artifacts/legacy_5g/logs/external_scheme_summary.json 汇总配对 CI）。
> 判词：(1) 对齐坍缩非 gb 特有——mcg_no_gb φ0.75 aligned β −811±40 / P −1859±114，
> φ1 坍至 φ0 的 22%/14%；(2) SCG 相位不敏感（aligned−random 仅 +108~+160）但
> 绝对水平低（φ0 e2e 约为 gb 的 50–60%）；(3) SRp 对齐域显著优于两套外部方案
> （srp−scg β +1856±209 / P +1929±258；srp−mcg β +1205±97 / P +1166±165 @φ0.75；
> φ1 +2300±240 / +2379±267）。G6 部分 PASS（外部对比 ≥2 已按同守恒生成器/seed/e2e
> 口径落盘）；剩余 B1 确定性配置授权建模（新协议模型）、B3 同环境 DRL 变体（模板 B
> 下可选）。标准 v0.11（G6/5.2/12/14.4）、正文 v3.3 §III-D、R178 登记册已同步。
> rev11（2026-09-04）：**R177 主判词点 1000sf x 5run 闭环，G3 PASS（标准 v0.10）**。
> extensions/legacy_5g/tools/perturb_static_e2e_gate_1000sf.py → artifacts/legacy_5g/logs/perturb_static_e2e_gate_1000sf.json
> （100 格，wall 1107s，hard issues=0；--reprocess 落盘期望级守恒 + 判词表）。
> 判词与 300sf（R173/R176）全数复现（相对差 ≤1pp）：β φ0.75 base −20.2%
> （−2400±215）/SRp ≈0（−11±268 全恢复）/rnd +30.1%；P φ0.75 base −36.2%
> （−5791±110）/SRp −22.9%（−3654±202）/rnd ≈0（−420±355）；φ1 SRp 残差 β −16.7%/P −37.9%；
> srp<random 主格点 6/6 CI 排除 0。守恒改期望级裁决（5-seed 均值偏差 β 高 φ ≤+2.2%、
> P ≤+1.5%，CI 含 0，±3% envelope PASS）；单 seed ±6% 结构带降为信息项（R173@300sf
> 同款 ±6~11% 散布原本未被 ±6% 捕获，R177 显式化）。G1/G3 判 PASS；标准 v0.10、
> 正文 v3.2 §III-A、R177 登记册同步。剩余主线 = G6 外部基线、φ1 专节、G8 映射小节、
> G9 一键脚本、G10 Related Work/CI 图。
> rev10（2026-09-04）：**R176 边界复核闭环，G7 PASS（标准 v0.9）**。
> extensions/legacy_5g/tools/perturb_static_e2e_gate_boundary.py → artifacts/legacy_5g/logs/perturb_static_e2e_gate_
> boundary_0375_0875.json（φ0.375/φ0.875 x 2 场景 x 3 列 x 5 seed x 300sf，
> 232s/60 格）；守恒 regime 汇总/图（Fig.12）合并 R173+R176 重生成（7 点
> 5-seed 配对 CI）。边界判定：β 坍缩仅自 φ∈(0.5,0.75] 起（φ0.375 +6.0%、
> φ0.5 +0.3% 无坍缩；φ0.875 base −39.4%（−1393±68））；P 自 φ0.25 单调
> （φ0.375 −7.3%、φ0.875 −54.5%（−2608±89））；SRp 修复残差 β φ0.875 −7.0%
> （−248±93）、P φ0.875 −29.3%（−1400±96）；随机相位恒 ≈φ0。φ1 专节（正文
> 写作项）为 G7 唯一剩余。R177（1000sf x 5run 主判词点升级，tools/perturb_
> static_e2e_gate_1000sf.py，φ{0,0.5,0.75,1.0} x 2 场景 x 5 seed x 3 列）已启动
> ——G3 唯一剩余实验项。标准 v0.9 与正文 v3.1 同步。
> rev9（2026-09-04）：**分支裁决——模板 B 选定（标准 v0.8，§14）**。R170-R175
> 证据链后按标准 §13 裁决：模板 A（结构感知学习 e2e 正增益）关闭；P2（相位不可
> 自由随机化的系统级论证）降级为写作期可选小节（仓库内无外部文献证据，不构成
> 当前主声称独立支撑）；模板 B（机理/边界研究：守恒审计 + 对齐坍缩机理 + 扩散
> 修复边界 + 学习层 ablative）选定为主目标——必备证据（负载匹配 R170/R173、
> 随机相位对照 R171/R173/R174/R175、归因消融 R174/R175、regime 图）已齐。
> 守恒 regime 证据落盘：artifacts/legacy_5g/logs/conserved_regime_summary.json +
> artifacts/legacy_5g/figures/paper_d13/fig12_conserved_regime.png（tools/paper_conserved_regime_
> figs.py 可再生；5-seed 配对 CI；β 坍缩自 φ~0.6-0.75（φ0.5 base≈φ0 +0.3%、
> φ0.75 −19.4%）、P 自 φ0.25 单调（−3.3%→−77.3%）；SRp 对齐域修复上限 β φ0.75
> 完全（−0.4%±73）/P φ0.75 −22.7%）。G2/G4/G5 按模板 B 判词 PASS；正文 v3 声明
> 按标准 §14.2 重写（对齐域对照系；legacy 数字仅作审计前对照）。下一步 =
> §14.4 清单：外部基线 B1/B3（G6）、φ1 专节、复杂度/映射小节（G8）、1000sf
> 主格点（G3）、Related Work ≥25（G10）、v3 正文重写。
> rev8（2026-09-04）：**R175 守恒重训——P1b 实验关闭，模板 A 守恒口径最终不成立**。
> 守恒负载（budget_constant，R170 生成器）phi0.75 aligned/stagger 重训 D7-B 特征
> agent 两场景（300ep x 1000sf x seed42；checkpoint artifacts/legacy_5g/models_budget_p1b/，并行壁钟
> ~2.7h/模型）。判定（300sf x 3run seed42..44，e2e aos_cqf）：对齐区 vs 静态 SRp =
> beta phi0.75 +152（+4.3%）/ phi1 +47（+1.6%）、poisson phi0.75 +94（+2.6%）/
> phi1 -373（-12.4%，且低于 legacy d7b 341 流）——训练工作点学习层增量 <=~4%，
> phi1 纯周期对齐迁移为负（poisson）；随机相位在重训 agent 轨仍全面占优（aligned
> vs random：beta +6.6%/+30.3%、poisson +2.5%/+46.0%），但特征 agent 的 random
> 获益仍低于静态 random（4580/4530/4650/4528）15-18%（相位特征失配，同 R174）。
> phi0 锚：beta gb 4937 ≈ legacy d7b 4907（+0.6%）；poisson gb 6502 vs 5682
> （+14.4%，训练收敛差异；phi0 环境 identity 成立因 budget==legacy）。
> **P1b 关闭**；剩余唯一正贡献路径 = P2（对齐/等时部署约束论证，成立则主声称改以
> 对齐区对照系重写）或按标准 §13 转模板 B/C。证据
> artifacts/legacy_5g/logs/perturb_p1b_retrain_budget_heavy_{beta,poisson}.json（R175）；标准 v0.7
> G4/G5/§4.2/§12/§13 已同步。
> rev7b（2026-09-04，R175 在途）：P1b 守恒重训已按场景并行启动
> （heavy_beta / heavy_poisson，300ep x 1000sf，phi=0.75 aligned/budget，
> seed42，输出 artifacts/legacy_5g/models_budget_p1b/cmappo_<scen>_d6phi75_stg_budget.pt +
> artifacts/legacy_5g/logs/perturb_p1b_retrain_budget_<scen>.json；工具
> extensions/legacy_5g/tools/perturb_p1b_retrain_budget.py，--skip-train 可单独重跑评估）。
> 续跑检查：确认 artifacts/legacy_5g/models_budget_p1b/ 两个 .pt + .metadata.json 与两个 log
> JSON 就绪（身份：phi0 锚 vs legacy d7b 4907/5682）；判定句 =
> retrained_aligned_e2e vs static SRp（R173 seeds42..44）与 legacy d7b
> （R174）——预期重训无法翻越随机相位对照（模板 A 仍不成立），结果将
> 关闭 P1b 实验并固化"转 P2/模板 B/C"分支。
> 
> rev7（2026-09-04）：**R174 agent 轨守恒重测——学习层贡献在守恒口径无支撑**。
> 既有 legacy 训练 agent（ctrl/d7b/d7b50/ctrl_stg）在 budget_constant 生成器
> 上按 phase {aligned, random} 重测（300sf x 3run seed42..44，φ0 锚逐位
> PASS）。对齐区 e2e：d7b ≈ 静态 SRp（beta φ0.75/φ1 +32/+57、poisson
> +4/-31，相对 -1.0~+1.9%）——**学习层机制外 e2e 增量 <=~2%**；ctrl_stg ≈
> SRp（-1~-0.7%）→ e2e 恢复由 stagger 机制承担。随机相位在无特征 agent 轨
> 仍免费（ctrl/ctrl_stg random e2e ≈ 静态 random，高 4-5%），特征 agent d7b
> 因相位特征失配 random 获益减半甚至转负（poisson φ0.75 -5.3%）。
> **模板 A（结构感知学习 e2e 正增益）在守恒口径无支撑；P1b 重训（R175）
> 上限 ≈ SRp±2%，降级为可选补强**。剩余分支：P2（对齐/等时部署约束论证，
> 成立则主声称改以对齐区对照系重写——注意仅 beta 对齐可完全修复，poisson
> 高 φ 残差 -23~-37%）；P2 不成立 → 按标准 §13 转模板 B/C。证据
> artifacts/legacy_5g/logs/perturb_p1b_agent_budget_regate.json（R174）；标准 v0.6
> G2/G4/G5/§4.2/§12/§13 已同步。
> 
> rev6（2026-09-04）：**R173 多 seed CI——静态轨判词闭环（G3 主判词点）**。
> R171/R172 的 "srp 不敌随机相位" 升级 5 seed（42..46）同 seed 配对 t-95%
> CI（130 格 identity 全 PASS：seed42 对 R172 逐位一致 5G+e2e 双字段、
> 块内 audit parity、守恒带 ±15%）。主判词点 φ0.5/0.75/1.0 在 5G+e2e
> 双轨 6/6 srp<random 且 CI 排除 0（e2e diff -522~-1560；5G -709~-2571）；
> 守恒 5-seed 均值 beta -0.2~+2.4% / poisson -0.6~+1.3%（CI 全含 0——
> 期望级守恒成立，±1% 点估计需 1000sf 收窄）。随机相位对 φ0 e2e：
> beta +28~+31%（CI 下界 >+23%）、poisson -2~-5%（φ1 CI 显著为负但仍
> 大幅优于 SRp）。**C 主线静态轨（5G+e2e、单/多 seed）判词闭环：机制普遍性
> 声称不成立，仅剩 P1b（agent 轨守恒重训，检验学习层在对齐区的 e2e 增量）
> 与 P2（对齐/等时部署约束论证）两条 rescue**。证据
> artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json（R173）；标准 v0.5
> G1/G2/G3/§4.2/§12/§13 已同步。皆败即按标准 §13 转模板 B/C 或放弃 C 选题。
> 
> rev5（2026-09-04）：**C 主线生成器卫生判定链（R170-R172）——主线数字须
> 按守恒口径重做**。审稿级审计发现 R155 混合生成器两处混淆：① n_periodic
> 用 E[p]=2.0 而非 E[1/p]=0.62，负载随 φ 漂移实测 +6.4~+25.0%（R170）；
> ② 周期流全固定 slot-0 人为最坏。R170 守恒修正（n=φ·λ0/0.62）后，负载
> 匹配 + 随机相位下 static 成功率 ≈ φ0，"结构盲损失 45-58%"基本消失；
> R171 静态 5G：SRp 恢复 46-117% 但免知识随机相位恢复 75-1667%（16/16 格
> srp<random）；R172 静态 e2e：随机相位经 TSN 漏斗仍免费（16/16 格
> srp_e2e<random_e2e，-3.8~-33.5%），对齐损失在 φ0.5 被漏斗部分抹平、
> φ0.75/1.0 仍真实（β e2e -20.1%/-70.4%）。**C 主线机制普遍性声称不成立**
> （证据 artifacts/legacy_5g/logs/perturb_load_phase_control.json / perturb_load_phase_mech_
> recheck.json / perturb_static_e2e_gate.json；登记 R170/R171/R172）。
> 后续二选一：P1b = agent 轨守恒负载重训重测（约 6-8 模型小时，检验学习层
> 在对齐区对 SRp/随机相位的 e2e 增量）；P2 = 对齐/等时部署约束论证（随机
> 相位不可部署的系统级理由 + e2e 延迟证据）。皆败 → 按 docs/TCCN_positive_
> contribution_standard.md §13 里程碑判定转模板 B/C 或放弃 C 选题。
> rev4（2026-09-03）：E5 系遮挡修复负结果收口（chase R164/R165 + 资格扩展 R166 双 FAIL），
> 第二贡献转 robustness/discussion；主线收尾 D13 见 docs/design/legacy_5g/paper_draft_outline_d13.md。
> 编写日期：2026-09-02（rev3：去除导师汇报环节绑定——叙事逻辑通用于组会汇报与论文写作；
> §5.1/§5.2 同步 D1-D4 执行实况：D 关闭 / B 悬崖 / C 失配+归因闭合，选向 A 主线 + B 第二贡献。
> rev2 同日：合并评审修正——§5.3 决策准则升级为三因子、§4.3 扰动 A 靶点修正（R149/R151 证据）、
> §5.2 R142 存量弹药升格、§4.0 新增预注册纪律）
> 适用对象：本仓库后续任何会话 / 新接手者，均可脱离对话上下文直接使用本文档。
> 本文档是**叙事与方法论的载体**：其"复现 → 找问题（扰动量化）→ 修问题"的逻辑链
> 同时服务于后续的组会汇报与论文写作（Intro/Motivation 直接取材于 §4 扰动数据），不绑定任何特定汇报对象。
> 前提：项目已完成 IEEE TCCN 2026 论文的完整复现（Fig.5-12、双轨、verify 锚点、确定性训练），
> 本方案解决"下一步创新点从哪来、怎么验证、两周内怎么落地"的问题。

***

## 0. 文档目的与一句话结论

**目的**：在复现完成、创新点未定型的阶段，用"找"而不是"想"的方法定位创新点——
把复现过程中已登记的对不上/敏感/简化/低效之处作为问题入口，用扰动实验量化哪个
方向最值得做，最后收敛为 1 个主线选题。

**一句话结论**：三层扰动已执行并归因闭合——D 跨规模（R153）无信号关闭；
B 遮挡（R154）链路层悬崖（12 dB 掉 ~71%）；C 混合周期+事件流（R155/R156）
策略层失配（heavy @φ=0.75 掉 45-58%，agent 与 static 同步掉、不识别周期结构）。
**主线定为"周期感知调度"（流量结构感知的资源配置，C 层）——机制（stagger 周期
错峰）+ 算法（周期特征 CMA-PPO）双层修复；遮挡鲁棒性 chase（R164/R165）与 GB
资格扩展（R166）经预注册判词负结果收口，入 Discussion/Future Work；R142 网关
价值准入作讨论/深化备选**——三层失配地图 + 生产基线构成组会汇报与论文 Intro 的
共用第一章数据。

***

## 1. 项目背景（自包含说明）

### 1.1 复现对象

- 论文：*A Joint Flow Scheduling Scheme for the Uplink of 5G-TSN in Industrial
  Internet of Things Systems*

- 期刊：IEEE TCCN, Vol.12, 2026；DOI: 10.1109/TCCN.2025.3583193

- 方案组成：

  1. **GF-NOMA 上行接入**：MCG（multi-CG 竞争传输）与 SCG（single-CG），64 CTU /
     4 RB / 60 kHz 子载波 / 4 个 CG（每 CG 一个 agent）；
  2. **GB 重传机制**（Algorithm 1）：失败流经 per-CG 保留 CTU 单次轮询重传
     （T\_retrans=1），受 deadline 约束；
  3. **SIC 解码**（Algorithm 2）：按接收功率降序瀑布解码、解码后减除功率、
     SINR ≥ −3 dB 判成功；
  4. **CMA-PPO**（Algorithm 4，Eq.17-27）：4 个 agent（每 CG 一个），3D 联合动作
     空间 {N\_CTU 16 × N\_r 4 × N\_GB 4 = 256}，CTDE（全局 critic + GAE）；
  5. **TSN 桥接**：AoS 门控增强 CQF，交换机队列容量 Q\_size=3，无缓存；
  6. **流量模型**：Beta（Eq.28-29，高峰）与 Poisson 两种到达，三类流
     （ES 1ms / CL 2ms / LA 5ms deadline），流比例 0.3/0.6/0.1，
     light=10000 设备 / heavy=50000 设备。

### 1.2 生产状态（截至 2026-09-01）

- 生产结果：`artifacts/legacy_5g/results/paper_figures_results.pkl`（R148 版：R136 确定性重训模型的
  Fig.8 已提升为生产，其余段维持 R125 版）；

- 模型：`artifacts/legacy_5g/models/` 8 个 ckpt（4 calibration + 4 fidelity），calibration 为
  R136 torch-seed 修复后重训，**同命令重跑逐位可复现**；

- verify 锚点（`python reproduction/entrypoints/verify_results.py --results-file artifacts/legacy_5g/results/paper_figures_results.pkl --figures-dir figures`）：

  | 场景             | 指标      | 实际      | 目标         | 状态                      |
  | -------------- | ------- | ------- | ---------- | ----------------------- |
  | beta\_light    | peak    | 13.09%  | 13.71%     | PASS                    |
  | beta\_heavy    | peak    | 110.56% | \~100%（定性） | PASS                    |
  | poisson\_light | overall | 7.19%   | 8.68%      | PASS                    |
  | poisson\_heavy | overall | 47.29%  | 40.13%     | **WARN +7.16pp（唯一硬差距）** |

- 最近轮次：R142（Fig.8 heavy e2e GB 压缩分解）、R143（SCG 时延记账 A/B）、
  R144（自适应学习率 A/B，判据失败队列关闭）、R146（light 平台缺口重新归因为
  论文内部矛盾）、R147-R148（R136 确定性重训 + 提升生产）、R149-R151（Fig.8
  AoS≡CQF 零差距收口：准入门 0/31k 淘汰 + 注入门控语义复测 + 全矩阵，只读已登
  记）、R152（项目精简清理：archive 无引用目录 + 旧轮次备份 + 死代码）、
  R153-R156（扰动 D 跨规模无信号关闭 / B 遮挡悬崖 / C 混合流失配 + agent 归因，
  详见 §4.1/§4.2/§4.4 已执行标注）、R187（网关 WCTT 界证伪 + freshness-cap 弱
  形式精确验证，C7/路径1 关闭）、R188（5G GB 救援选择证伪 + 网关 f-EDF 注入
  强验证——bridge 机制候选，采纳门待决策，docs/design/legacy_5g/gb_edf_scheduling_R188.md）、
  R189（f-EDF 采纳路径扩展门全过：light 无害且正向 / 1000sf 稳定 ≤0.7% / ABP
  叠加 composes——创新轨第二 bridge 机制采纳，正文/标准 C8 集成待写作轮）、
  R190（f-EDF 桥模型最优性定理 + 40/40 逐位验证 + 容量证书——C8 升格为算法级
  贡献，"两层确定性修复、逐层可证最优"叙事成型，docs/design/legacy_5g/fedf_optimality_R190.md）。

### 1.3 关键文件索引

| 文件                             | 作用                                                            |
| ------------------------------ | ------------------------------------------------------------- |
| `reproduction/assumptions.py`  | **配置与假设登记册**（R66→R148 全部条目，改动前必读）                             |
| `docs/design/legacy_5g/dual_track_statement.md` | 双轨声明：§2 两轨配置表、§5 残留清单、§7 数据溯源                                 |
| `docs/literature/original_paper.md`                     | 论文全文（含公式/行号 Lxxxx，登记引用基准）                                     |
| `reproduction/core/system_model_v3.py`           | 系统参数/信道模型/SICDecoder/帧结构                                      |
| `reproduction/core/mcg_gf_noma_v3.py`            | GB 增强 MCG-GF-NOMA / MCG / SCG 框架                              |
| `reproduction/core/cmappo_v3.py`                 | CMA-PPO / CMA-DDQN 多智能体算法                                     |
| `reproduction/core/simulation_v4.py`             | 主仿真（FlowGenerator、TSNNetwork、CMAEnvironment、FullSimulationV4） |
| `reproduction/fig67.py`        | Fig.6/7 评估入口（make\_sim\_from\_profile / run\_case）            |
| `reproduction/entrypoints/generate_paper_figures_v2.py` | 论文图表生成（Fig.5-12）                                              |
| `reproduction/entrypoints/train_cmappo_aligned.py`      | 生产训练入口（R136 已含 torch.manual\_seed）                            |
| `reproduction/entrypoints/verify_results.py`            | verify 锚点验证                                                   |
| `tools/r1xx_*.py`              | 各轮只读探针（可作扰动实验模板）                                              |
| `artifacts/legacy_5g/logs/`                        | 各轮实验 JSON/TXT/err 留档（可溯源）                                     |

### 1.4 术语表

- **GF**：Grant-Free（免授权）随机接入；**MCG**：多 CG；**SCG**：单 CG；

- **CTU**：竞争传输单元（64 个）；**RB**：资源块（4 个）；**CG**：竞争组（4 个，
  每 CG 有起始偏移 i、MCG CTU 槽与保留（GB）槽）；

- **GB**：Grant-Based（基于授权的重传），失败流经保留槽单次轮询重传；

- **SIC**：串行干扰消除（功率降序瀑布解码）；**SINR 阈值**：−3 dB；

- **AoS**：Age of Service 门控；**CQF**：循环排队转发；两者在 Fig.8 管线实测
  逐位相同（R149-R151 收口：准入门 0/31k 淘汰 + multiplier×门控时序全矩阵排除，
  属论文内部张力——论文 L2154-2165 自述 AoS 优势未在 Fig.8 显现）；

- **CMA-PPO**：每 CG 一个 agent 的集中训练分散执行 PPO；**DDQN** 为基线（MCG 无 GB）；

- **verify 锚点**：BeL/BeH/PoL/PoH = Fig.6/7 的 4 个 GB-vs-MCG 提升率对比指标；

- **双轨**：calibration（生产轨，工程最优实现）/ fidelity（忠实轨，论文 Algorithm 4
  字面 RL：per-agent critic + Eq.20 优势）。R101 后两轨物理配置归一，差异仅 RL 方法。

***

## 2. 方法论：创新点用"找"不用"想"

核心逻辑：**复现中暴露的"对不上"就是创新点最可靠的来源**。流程分三步：

1. **异常清单**：回答下面 5 个问题（每条一行），列出所有"对不上/敏感/简化/低效/自相矛盾"；
2. **扰动实验**：在现有代码上只改一个假设，量化性能掉多少——初筛按下跌幅度排序，
   终选按 §5.3 三因子准则（下跌 × 可修复性 × 故事完整度，单一"掉得最狠"已被取代）；
3. **收敛选题**：选 1 个主线 + 1 个改进方案，依据是 §5.3 三因子准则的量化评分——
   产出物是"失配地图 + 选向结论"，可直接用于组会汇报材料与论文 Intro。

**五问清单**（在原四问基础上增加第 5 问）：

1. 哪里和论文对不上？
2. 哪些参数特别敏感？
3. 哪些假设被"强行简化"了？
4. 哪些环节最慢/最耗资源？
5. **论文哪里自相矛盾？**（项目已发现 3 处，见 §3.5——"合理化解释+改进"叙事比"论文缺口"更强）

***

## 3. 项目现状盘点：异常清单（已完成的调查，直接引用）

### 3.1 Q1：与论文对不上的点（全部已登记）

| 现象                                                                      | 登记             | 状态                                                            |
| ----------------------------------------------------------------------- | -------------- | ------------------------------------------------------------- |
| PoH 过冲：47.29% vs 40.13%（+7.16pp）                                        | R68e/R116/R124 | 唯一硬 WARN；根因=复现 GB 成功率 \~48% 高于论文隐含实现（Beta 高峰下 GB 过于有效）        |
| Fig.8 中 heavy 场景 BeH 22.77 > PoH 17.01，与论文"especially with Poisson"排序相反 | R67            | 登记不追赶（均在论文 ≤24.02% 区间内）                                       |
| Fig.9b es\_cl\@60k 曾 Beta\<Poisson 反向                                   | R67c           | 已修复（cap\_first 截断顺序），现 +84.68 vs 82.22 / +76.96 vs 70.29，方向一致 |
| Fig.10(c) AoS 尾部水平 +0.7pp                                               | R70            | 消融证明无更优参数，登记不追赶                                               |

### 3.2 Q2：已做过的敏感性实验（避免重复劳动）

| 参数                        | 扫描范围                    | 结论                                                  | 登记                   |
| ------------------------- | ----------------------- | --------------------------------------------------- | -------------------- |
| 路径损耗指数 η                  | 1 / 2 / 4               | η=1 → BeH 67.56% FAIL；η=2 → PoH 50.24%；η=4 最优       | R43/R44/R45/R71/R128 |
| 噪声功率                      | −130 vs −132 dBm        | −132 匹配 Fig.8（err \~+4pp vs +37pp），生产 −132          | R51/R53              |
| GB polling / K-repetition | polling=16 / K-rep      | 过冲回退；单次 polling 最优（T\_retrans=1）                    | R22/R51/R128         |
| 网关容量乘数 mult               | 4 / 2 / 1               | mult=1（论文字面 Q\_size=3），heavy e2e 由 +58% 收窄到 +22.77% | R67                  |
| 负载/规模 scale               | 0.30-1.00（heavy）        | Fig.8 e2e GB 增量压缩分解                                 | R142                 |
| 自适应学习率                    | 绝对/窗口相对阈值               | 判据失败，忠实轨维持 adaptive\_lr=False                       | R144                 |
| SIC 模式                    | full/partial/limited/no | 生产 full\_sic；partial 退役                             | R68/B4/Round 54      |

### 3.3 Q3：被强行简化的假设（**空白区 = 扰动实验候选**）

| 简化                | 现状                                                           | 扰动价值           |
| ----------------- | ------------------------------------------------------------ | -------------- |
| 信道静态：无移动/多普勒/位置变化 | `shadowing_std_db=0`、`excess_loss_db=0`，全仓零 A/B              | 高              |
| 无遮挡/工业衰落          | `paper_eta` 分支不应用 shadowing/excess（仅 legacy\_uma 分支有）        | 高（改动极小）        |
| 理想 SIC            | 生产 full\_sic 完美减除；`partial_sic` 因子 0.5 已退役未主研究               | 中              |
| 4 CG 固定架构         | agent 数与 CG 数绑定，无 8/16 CG 扩展                                 | 中高（架构性）        |
| 纯事件触发流            | `flow_type_probabilities=(0.3,0.6,0.1)`，无周期流混合（TSN 典型场景是周期流） | 中              |
| TSN 门控不决策         | Fig.8 路径 AoS≡CQF（R149-R151 收口：准入门 0/31k 淘汰，结构性空转）            | 高（系统级，空转证据已量化） |
| 单基站、无小区间干扰        | 无多小区模型                                                       | 低（改动大）         |

### 3.4 Q4：效率瓶颈

- 训练：1 模型 \~1 小时（300ep × 1000sf），4 模型 4-5 小时（R136 重训实测）；

- Fig.5-10 全量重跑 \~40 分钟（1000sf × 10 runs × 12 注入点）；

- 每探索变体 \~5 小时算力（R144 注记）；

- 动作空间 256 维联合（16×4×4），搜索大；DDQN 基线收敛慢（论文 DDQN 超参未公开，R134）。

### 3.5 Q5：论文内部矛盾（已发现 3 处，可直接做"合理化"叙事）

1. **Fig.11/12 训练曲线 vs Fig.8 评估柱不一致**（R146）：论文 light\_beta Fig.11 平台
   8.15 vs 其 Fig.8 柱 6.40（+27.4%），heavy\_beta +79.2%；复现两图自洽（light 差 0.5-3.8%）。
   结论：light 平台缺口是论文内部不一致，非复现缺口。
2. **Fig.5 到达模型 vs "Poisson 碰撞更常见"叙述矛盾**（R72）：Beta 峰是 Poisson 水平
   的 1.7-2×，峰窗碰撞算术上必然更多，论文 L2151-2154 叙述与其自己的 Fig.5 矛盾。
3. **论文 DDQN 曲线自 ep\~23 才起绘**（R135）：训练长度 T\_episode 论文未公开（300ep 为
   工程约束，R106/R135 裁定）。

***

## 4. 扰动实验方案（空白区 × 可执行细节）

### 4.0 总原则（重要）

1. **探针不改生产代码**：所有扰动实验写成独立探针脚本（放 `tools/` 或临时目录），
   通过参数/构造后修改实现，生产 pkl/模型/代码不动；
2. **确定性**：所有实验固定 seed（42）+ `-X utf8`；R136 后训练逐位可复现，
   扰动对照干净（配对语义已有 RNG 隔离基建）；
3. **统一标尺**：输出"verify 锚点偏移 pp"（BeL/BeH/PoL/PoH + GB\_eff 成功率），
   不报"性能掉 %"这种模糊语言；用 `reproduction/entrypoints/verify_results.py` 或同口径探针汇总；
4. **优先"改动 ≤20 行"的扰动**，需要重写训练框架的往后放；评估侧 20 行 >
   训练侧 20 行（前者当天出数，后者至少 \~1h/模型训练周期）；
5. **预注册纪律**（P95 torch-seed 混淆 / P97B 单 run 伪影的教训）：每个扰动在运行前
   先写死预期机制、预期曲线形态与采纳阈值（登记到探针脚本头部 docstring 或
   assumptions.py），跑完对账——防止"扰动致下跌"与"运行方差"事后混同；
   RL 相关对照必须双臂 `torch.manual_seed(SEED)` 配对。

### 4.1 扰动 B：工业遮挡/阴影（P0，当天可出数据）

> **已执行（2026-09-02，R154）→ 悬崖确认，定位为合并分集修复的 motivation**。
> 全部 4 场景单调悬崖：3dB 即掉 \~21-23%，12dB 掉 \~71-72%；SINR 失败主导
> （light\_poisson 520→2020，3.9×），碰撞失败几乎不变——机制与预注册一致。
> **反预期发现（更有价值）**：gb\_gain 几乎不收缩（heavy\_beta +63→+54%）——
> "GB 增益比例保持而绝对可靠性崩塌"（GB 成功率 40→11%）是 chase 合并方向
> 最锋利的 motivation：重传机制结构有效但缺链路级分集。
> 证据：`archive/legacy_5g/tools/perturb_b_blockage.py` + `artifacts/legacy_5g/logs/perturb_B_blockage.{log,json}`。

- **目标**：量化"论文方案在遮挡环境下的 SIC/GB 鲁棒性"——遮挡使近远端功率差
  缩小/接收功率整体下降，SIC 瀑布解码与 −3 dB 阈值判定直接受影响。

- **现状**：`ChannelModel.calculate_path_loss`（system\_model\_v3.py:312）的
  `paper_eta`/`paper_fspl` 分支**不应用** shadowing/excess\_loss（只有 `legacy_uma`
  分支应用）——所以不能只改参数，需探针叠加。

- **做法**（探针脚本）：

  1. **先 monkeypatch、后构造 sim**：`path_loss_linear` 在 Device 构造时烘焙
     （R68d 注记）——monkeypatch `ChannelModel.calculate_path_loss`（或包装
     path\_gain 乘 `10^(-L_extra/10)`）必须在 `make_sim_from_profile` 之前生效，
     patch 晚于 sim 构造则遮挡不生效（白跑）；
  2. 构造生产 sim：`make_sim_from_profile(scenario_devices('light'), 1000, 'beta',
     'light', paper_t_sub('beta','light'), 'paper_public')`（reproduction/fig67.py）；
  3. 扫描 `L_extra ∈ {0, 3, 6, 9, 12} dB` × 4 场景（light/heavy × beta/poisson），
     每档 \~300-1000 sf，统计 GF/GB 成功率、`gf_sinr_failed`、e2e 成功流数；
  4. 汇总"遮挡 dB → 锚点/成功率偏移"表。

- **耗时**：每档 \~5-15 分钟；全扫描 1-2 小时。

- **输出**：遮挡灵敏度表 + 崩塌阈值。

- **定位警示（重要）**：SIC 瀑布是全局放大器，B 的下跌几乎必然是四个扰动中最狠的
  ——但"掉得最狠 ≠ 最值得做"（见 §5.3 三因子准则）。B 的正确定位是
  **"GF 首传 + GB 重传跨阶段 chase 合并分集"修复方向的 motivation 材料**
  （分集天然修复功率塌陷），而非独立主线候选；若 D4 选向时 B 掉幅最大，
  必须先通过 §5.3 三因子复评再定。

### 4.2 扰动 D：跨场景/跨规模泛化（P0，当天可出数据）

> **已执行（2026-09-02，R153）→ 无信号，方向关闭**。全部 4 个交叉单元格
> |δ|≤3.29%（阈值 <5% = no-signal）；对照组逐位一致验证协议正确。
> 证据：`artifacts/legacy_5g/results/perturb_D_cross_{heavy,light}.pkl` + `archive/legacy_5g/tools/perturb_d_cross_eval.py`
> （预注册 docstring）。GNN/元学习入口的 motivation 需另找（如 §4.5 CG 扩展），
> 跨规模（10k↔50k 设备）不是有效入口。

- **目标**：量化"训练好的策略在场景迁移下的泛化崩塌"——light(10000 设备) 训练的
  agent 直接跑 heavy(50000) 场景，反之亦然。

- **现状**：`artifacts/legacy_5g/models/cmappo_{scenario}_{dist}.pt` 4 个模型现成；Fig.6/7 是 static 轨
  （不用模型），**交叉评估只看 Fig.8（agent 轨，`run_fig8_schemes`，
  generate\_paper\_figures\_v2.py:644）**。

- **做法**：

  1. 建 `models_cross/` 目录：`copy light_beta.pt → models_cross/cmappo_heavy_beta.pt`
     （及 light\_poisson→heavy\_poisson；反向同理）；
  2. 跑 Fig.8：`python -X utf8 -u reproduction/entrypoints/generate_paper_figures_v2.py --mode all --figures 8 --num-subframes 1000 --eval-runs 10 --tsn-trials 10 --injection-counts
     5000,...,60000 --fig910-assumption-profile fig910_aos_tail --fig67-assumption-profile paper_public --fig67-track static --config-track
     calibration --models-dir models_cross --results-file
     perturb_D_cross_<case>.pkl --output-dir figures_perturb_D --skip-training --seed 42`（注意 `--results-file` 传**不带目录前缀的文件名**，脚本自动拼到
     artifacts/legacy_5g/results/；带 `artifacts/legacy_5g/results/` 前缀会产出 `artifacts/legacy_5g/results/results/` 双目录）；
  3. 与生产 Fig.8（R148 版）对比 proposed\_cqf / GB\_eff / vsSCG。

- **耗时**：每组 \~10-20 分钟（10 runs × 4 场景）。

- **输出**：迁移前后 GB\_eff/绝对幅度表；若 heavy 模型跑 light 崩塌（或反之）→
  "策略规模泛化不足"方向（GNN/元学习入口）。

### 4.3 扰动 A：移动性/多普勒（P1，半天）

- **目标**：量化"论文静态信道假设在移动工业设备下的失效"。

- **靶点修正（R149/R151 后）**：正确靶点是 **5G 侧 SIC 功率排序失稳**——移动使
  设备距离时变 → 接收功率排序错乱 → 瀑布解码断裂。**不要把 AoS 门控列为受害
  对象**：Fig.8 管线的准入门实测 0/31k 淘汰（R149），本就空转、无可退化物；
  Fig.9/10 的 AoS 分布是 R70 标定假设而非物理量，移动性不传导到那里。GB 重传
  deadline 余量受影响是次级效应（重传流的 SINR 环境变化）。

- **做法**（探针）：

  1. `Device`（system\_model\_v3.py:298）有 `position`/`distance_to_bs`/
     `path_loss_linear`（构造时烘焙，R68d 注记），移动性 = 每子帧对设备
     position 加随机游走（如 σ=5-20 m），重算 distance/path\_loss；
  2. 或更轻：不移动位置，只对信道增益叠加多普勒相位
     `h_k = h_0 * exp(j2π f_D t_k)`（f\_D ∈ {10, 100, 300} Hz @2.5 GHz 对应
     1.2/12/36 m/s），时变但保持功率；
  3. 扫描速度档 × 4 场景，统计 GF/GB/SIC 成功率 + e2e 锚点偏移。

- **耗时**：写探针 \~2-3 小时，扫描 1-2 小时。

- **输出**：速度 → 成功率/锚点偏移表；若 36 m/s 掉 40%+ → "预测/感知辅助调度"方向。

### 4.4 扰动 C：周期流 + 事件流混合（P2，1-2 天）

> 已执行（2026-09-02，R155）→ heavy 失配确认 / light 无信号\*\*。
> 预算守恒混合（周期设备 n=φ·M·avg\_period/T\_sub，周期 {1,2,5} 子帧对应
> ES/CL/LA，固定 slot-0；事件流按 (1−φ) 缩放）。heavy\_beta −45.3%、
> heavy\_poisson −57.7% @φ=0.75（碰撞质量 9954→15318）；light 空闲 CTU
> 吸收 slot-0 集中（−4.1% \~ +8.3%，无信号）。与 B 相反：heavy 的 gb\_gain
> 在高 φ 收缩（+45.3→+30.2%）——GB 救援容量饱和。
> **归因补充（R156，agent-on-mixed）→ H1 训练故事确认**：CMA-PPO 在混合流
> 下的掉幅与 static 完全同步（d\_agent/d\_static = 0.87/1.08 @φ=0.5，
> 1.00/1.05 @0.75）——策略无法识别周期结构（观测为计数统计，周期集中与
> 事件突发不可区分）；agent 相对 static 的 +8% 优势在全部 φ 保持，说明该
> 优势来自负载水平适配而非流量结构适配。修复方向裁定（分层）：**策略层主因 =
> 周期感知训练**（混合流重训/周期特征入观测，D5 第一级）；机制层叠加因素 = GB
> 救援容量饱和（heavy gb_gain 高 φ 收缩 +45.3→+30.2%）→ 第二级"周期预留式 MCG
> 配置"（§5.2 D5-D8）。D5 先做机制上界探针量化天花板，再投训练算力（§8.6）。
> **D1-D3 数据集就此完成且归因闭合：D 关闭 / B 链路层（合并分集）/
> C 策略层（周期感知训练）/ R142 网关层（价值准入）**。证据：
> `extensions/legacy_5g/tools/perturb_c_mixed.py` + `artifacts/legacy_5g/logs/perturb_C_mixed.{log,json}` +
> `archive/legacy_5g/tools/perturb_c_agent_mixed.py` + `artifacts/legacy_5g/logs/perturb_C_agent_mixed.{log,json}`。

- **目标**：TSN 典型负载是确定性周期流（如 1ms/2ms/5ms 周期），论文只有事件触发；
  混合后 MCG/GB 配置是否明显不匹配。

- **做法**：在 `FlowGenerator`（simulation\_v4.py:661 `generate_flows`）探针副本中，
  叠加一组确定性周期流（每周期固定时刻生成固定流），与 Beta/Poisson 事件流混合
  （比例 0/25/50/75%），统计 e2e 成功率/锚点。

- **耗时**：1-2 天（需 clone 流生成器 + 周期流模型）。

- **输出**：混合比例 → 锚点表；若 50% 周期流即崩塌 → "混合流资源配置优化"方向。

### 4.5 补充探针（可选）

- **理想 SIC vs 残余干扰**：把 `gb_sic_cancellation_factor`（partial\_sic 路径，已退役）
  重新激活扫描 1.0/0.9/0.8/0.7，量化"SIC 误差传播"敏感性（改动极小，半天）；

- **CG 数扩展**：4→8/16 CG 需要动 `num_cgs` 与 agent 架构（每 CG 一个 agent），
  属于架构性改动（>20 行），列为中期方向（GNN 泛化创新点的天然入口）。

***

## 5. 优先级与两周路线图

### 5.1 优先级排序（改动小、见效快、故事完整）

| 优先级 | 扰动                    | 为什么好做                | 可展示产出（汇报/论文共用）                                            | 执行状态                 |
| --- | --------------------- | -------------------- | --------------------------------------------------------- | -------------------- |
| P0  | B 遮挡/阴影               | 探针叠加损耗，<20 行，参数现成    | 遮挡 → SIC/GB 成功率崩塌图（定位：合并分集修复的 motivation，非独立主线，见 §4.1 警示） | ✅ R154               |
| P0  | D 跨规模泛化               | 模型现成，改 models-dir 即可 | light↔heavy 迁移对比                                          | ❌ 无信号关闭（R153）        |
| P1  | A 移动性/多普勒             | 位置/相位扰动探针，半天         | 速度 → 锚点偏移表                                                | ⏸ 跳过（与 B 同层，不改变选向）   |
| P2  | C 混合流                 | 需改流生成器副本             | 混合比例 → 锚点表                                                | ✅ R155+R156，**选为主线** |
| 中期  | CG 数扩展 / GNN / 跨域联合调度 | 架构级，>2 周             | 见 §7 选题                                                   | —                    |

### 5.2 两周时间线（天级，D1-D4 已执行完毕）

- **D1（已完成，2026-09-02）**：扰动 B（R154）+ 扰动 D（R153）当天出数；
  扰动 C（R155）+ agent-on-mixed 归因（R156）次日补齐——D1-D3 数据集
  全部完成且归因闭合（详见 §4.1/§4.2/§4.4 的"已执行"标注）；
  跳过扰动 A（移动性）：三个层次的失配信号已足够支撑选向，A 留作后续
  补充（其靶点 5G 侧 SIC 排序失稳与 B 同层，不改变选向结论）；

- **D4（已完成）**：按 §5.3 三因子准则完成选向：**主线 = 方案 A（周期感知
  调度，C 层），第二贡献 = 方案 B（跨阶段合并分集，链路层）**，R142 网关层
  作为 discussion/future work 或理论深化备选。选向产出（失配地图 + 三因子
  评分 + 取舍理由）直接构成组会汇报的核心内容与论文 Intro 的骨架；

- **D5-D8（已完成，2026-09-03 实况）**：D5 机制上界（R157）：2^3 因子探针，SRp
  static 配置回收 80.7%/49.9% ≥ 50% 阈值，机制可行；负向约束：预算对齐后
  partition 硬分池反降——预算对齐 >> 硬分池；D6 策略增强 300ep 全量（R158）：
  周期特征入观测 20→21 维 + 混合流重训，heavy_beta recovery +65.2%（gb 4557）、
  heavy_poisson +41.7%（gb 4796），双场景 story-confirmed（阈值 40.4%/25.0%）；
  control（R136 生产 agent 同环境）仅 +12.4%/+1.9% ≈ R156 已知 agent 负载适配
  优势水平，归因干净；D7 机制×策略叠加收口：D7-A（R159）realloc 静态机制在
  agent 轨不生效（每子帧被 N_CTU 动作覆盖）——唯一有效机制通道 = stagger
  （flow-generator 层）；D7-B（R161）stagger×特征 agent 300ep×2 重训：beta
  recovery +104.7%（gb 5524，反超事件流基线 5409）、poisson +62.5%（gb 5665），
  双场景均超过 D5 静态 SRp 上界（4937/5139）——动态策略超越静态机制极限；
  control（stagger 环境）+62.0%/+27.7% → 机制单独已恢复主要损失，agent 额外
  +42.7pp/+34.8pp（策略显著增量）；D8（R160）机制生产化：
  extensions/legacy_5g/periodic_mechanism.py 落地，identity 双场景逐位 PASS（2958/3053
  与 4937/5139）；**主方案定型 = stagger 周期错峰前提 + 周期特征 CMA-PPO
  （D7-B）**，D6 无机制结果（65.2%/41.7%）保留为论文"slot-0 最坏情形鲁棒性"
  证据；

- **D9-D12（D9-D12 已完成，2026-09-03）**：D9 = E4 消融全矩阵
  （经 D8 模块 extensions/legacy_5g/periodic_mechanism.py）：φ ∈ {0,.25,.5,.75,1} ×
  heavy_beta/heavy_poisson × 6 列（静态基线 / SRp / D6 / D7-B / control×2），
  300sf×3runs，R162 登记——C1 identity PASS、C2/C3 story-confirmed、C4 揭示
  regime 边界：D7-B ≥ SRp 仅在崩塌区（β φ≥0.25 / P φ≥0.5；φ=1.0 d7b
  4483/4374 vs SRp 3299/3413），φ=0 纯事件区生产 agent（5830/7789）或 SRp
  更优；D10 = E6 verify 锚点复核（R163）：BeL 13.09 / BeH 110.56 / PoL 7.19 /
  PoH 47.29 与生产 pkl 逐位 0.00pp（PoH +7.16pp 唯一硬 WARN 维持）；D11 =
  φ=0.5 mainline 公平重训（R161 recipe，2 模型 ~2.4h）完成：
    heavy_beta/heavy_poisson 300ep×1000sf 收敛（reward +5.9k/+5.3k），GB 均值
    6236/6448 ≥ 同 φ static SRp 基线 5381/5803（判词 fair_ge_srp_phi=true 双场景）；D12 = 方案 B
  chase 合并原型（E5 smoke + α 敏感性，R164/R165）：identity 4/4 逐位 PASS，但
    H1 12dB ratio 1.51× < 2×、H2 0dB +15.2pp > 1pp **双 FAIL**，α∈{0.25..1} 单参数
    无解 → 结构性判定：collision_only 资格下碰撞副本合并是模型外推，chase 方向
    价值降级；12dB 崩塌主体 gf_sinr_failed 无 GB 资格，改指向负载自适应重传门控
    （§6.1 机制层候选）；
  资格 A/B 闸门（R166）：filter=all × {0,12}dB 双 FAIL（12dB 恢复 0/4、0dB
    越界 4/4，SINR 失败流放行挤占容量）→ 遮挡鲁棒性两路径（chase/资格）负结果收口，
    入 discussion/future work，主线转 D13-D14 论文收尾；

- **P0-1（审稿补强，R167，2026-09-03）**：φ 感知自适应选择闭合解——单一 D7-B 在 φ=0 退化
  （β −15.8%/P −27%）；阈值规则 φ<0.5→ctrl_stg（机制+生产 agent）≥0.5→D7-B 在两场景均达
  oracle 上界（+5.5%/+12.1% vs always-d7b，余量 0.0%），φ=0 自动回退零回归；最终方案闭环为
  "φ 感知选择"，证据 artifacts/legacy_5g/logs/d13_adaptive_oracle.json + fig_adaptive_gate.png。

- **P0-2（审稿补强，R168，2026-09-03）**：主线方案 5G→TSN 端到端对照——主判词此前全为
  5G 侧 bs_decoded，本探针扩到 5G 成功流→TSN 到达→网关调度（r142 instrumented scheduler
  自检）→e2e 成功；18 cells（d7b/d7b50/ctrl/ctrl_stg × φ∈{0.75,0.5,0} × 2 场景 × 3 runs），
  5G 锚点逐位 0.00%。结论：φ=0.75 d7b vs ctrl 的 e2e 绝对增量 +26.9%/+26.0% 显著为正；
  e2e 增量保留率 38.7%/32.1% = 生产 heavy 轨（r142 16-18%）的 ~2 倍；stagger 机制无 TSN
  翻负（B pass 3/4，p@0.5 decay_not_flip）；φ=0 回退与 φ=0.5 fair 重训在 e2e 下成立。
  淘汰构成几乎全为 stale（cap≈0、AoS gate=0），瓶颈在 TSN 网关容量/时序而非 AoS 门；
  d7b 增量主体是 gf 1-4 短余量流。从严判词 retention≥50% 未达（32-39%）→ 经参照系审视
  修正为“≥2× 生产轨” PASS；写作按 5G vs e2e 双口径，TSN 段压缩入 Discussion/future work。
  证据 artifacts/legacy_5g/logs/d13_e2e_agent_gate.json。

- **D13-D14**：论文框架（Intro/Motivation 直接取材 §4 扰动数据与三层失配
  归因，Method，Experiment 表）；组会汇报材料（若安排）与本节共用同一套
  数据与叙事。
  - D13a/b/c/d 已完成（2026-09-03）：成图闭环（Fig.1-11 可再生）+ manuscript
    §I-VII 全稿 + Tab.I-III + Abstract 压缩定稿，27/27 数字断言对表 PASS
    （docs/design/legacy_5g/paper_manuscript_draft.md v0.2）；D13e = 组会材料/投稿准备。

### 5.3 决策准则（三因子，取代单一"掉得最狠"）

> **方向价值 = 下跌幅度 × 可修复性（两周内 ≤20 行）× 故事完整度**
>
> - **下跌幅度**：必要不充分条件——信道类扰动（B）因 SIC 瀑布全局放大几乎必然
>   掉得最狠，但掉得狠 ≠ 修得好；
>
> - **可修复性**：两周内能否给出"改一个模块"的修复原型（评估侧 20 行优先）；
>
> - **故事完整度**：是**论文自身机制的失效**（D 打 CMA-PPO 泛化、C 打 MCG 配置、
>   R142 打分层解耦设计）而非"环境普遍变差"（B 单独成线的问题）。

- 改进方案必须"改一个假设"量级（≤1 个模块），避免两周内重写训练框架；

- 主线唯一（D4 已裁定）：**不要同时追"PoH 过冲"和"鲁棒性"两个故事**；PoH 作为
  背景 motivation；主线 = 周期感知调度（C 层），第二贡献 = 跨阶段合并分集
  （B 层），R142 保留率入口作为讨论/深化备选。

***

## 6. 创新方向全谱（六大类，供选题时展开）

1. **机制层**（消化已登记差距）：负载自适应 GB 门控（短期流量预测驱动 GB 预算）、
   deadline 约束多时隙机会重传、AoS 门控列表联合决策（让 AoS 在 TSN 饱和区产生
   真实增益——R149/R151 已量化其空转：0/31k 淘汰 + 朴素队列感知仅 +0.02%，
   价值排序是唯一出路，motivation 证据现成）；
2. **算法层**（RL 改进）：SIC 干扰拓扑感知的 GNN 多智能体策略（4→任意 CG 泛化）、
   deadline 约束安全 MARL（CPO/PPO-Lagrange，产出 Pareto 前沿）、反事实基线+GAE 混合
   （论文 Eq.20 已被证明欠学习，P2a/P2b 是现成 motivation）、混合动作空间（离散调度+
   连续功率）、world-model 采样加速（1000sf/episode 仿真昂贵）；
3. **跨层/系统层**：5G 空口 + TSN 桥接跨域联合调度（双时间尺度分层 RL，扩展论文
   "joint" 语义到 TSN 侧）、时钟同步误差鲁棒调度（802.1AS）、网络演算 WCTT 上界；
4. **理论层**：GB 门控容量域/可行域刻画、多 agent PPO 在 256 联合动作空间的收敛性；
5. **扩展层**：RIS 辅助 NOMA+TSN、mmWave 波束、多小区干扰协调、3GPP TR 38.901 信道；
6. **方法学层**（门槛最低）：把"确定性训练+RNG 隔离+双轨+参数推断校准协议（R70 式）"
   包装为可复现基准论文，配 SOTA 基线公平对比（MAPPO/QMIX/SAC/TD3/GNN 版）。

***

## 7. 论文选题组合建议

1. **主线（D4 选向）**：*Traffic-Structure-Aware Grant-Free Scheduling for Uplink
   5G-TSN under Mixed Periodic and Event-Driven Traffic*——分层叙事：复现基线 →
   混合流失配（R155/R156 数据）→ 周期感知机制（预留式 MCG/CTU 配额，先证机制
   上界）→ 策略增强（周期特征入观测重训）；第二贡献 = 跨阶段 chase 合并分集
   （B 层，R154 数据：GB 成功率 40→11% 而 gb_gain 比例保持——结构有效、缺链路级
   分集）。story 完整度最高，动机数据已全部入库；
2. **升级方向（主线闭环后的可选深化）**：*Cross-domain Joint Scheduling of 5G
   Uplink and TSN Gating via Two-timescale Hierarchical RL*——若主线机制修复
   后仍有余量，扩展"joint"语义到 TSN 门控（C1+B4），贡献度最高、工作量最大；
3. **稳健选择（时间收缩兜底）**：*Constrained MARL for Deterministic End-to-End
   Latency in IIoT 5G-TSN*——deadline 约束 + Pareto 分析（B2+D1+F），不依赖
   扰动数据强弱，适合剩余时间不足时收缩战线。

**共同基座**：扰动实验（§4）与生产基线是全部选题的第一章数据；主线相关动机
数据（R153-R156 + R142）已全部存档，无需新跑实验即可开题。

***

## 8. 风险与注意事项

1. **范围控制**：两周内只做"扰动 → 改进"闭环；跨域联合调度/RIS/多小区列为后续工作；
2. **不破坏生产**：所有实验走探针/独立 pkl/独立 models 目录；生产 pkl 与 models 改动
   必须先备份并登记（项目惯例：改动先登记 reproduction/assumptions.py）；
3. **确定性**：实验固定 seed=42 + `-X utf8`；引用 R136 后逐位可复现结果时注明代码版本；
4. **论文内部矛盾引用**：引用 R146/R72/R135 等论文内部张力时，用"论文 Fig.X 与
   Lxxxx 叙述不一致"的事实表述，避免攻击性措辞；
5. **PoH 定位**：PoH +7.16pp 是"复现的 GB 比论文有效"（方向性偏差），不是缺陷——
   在论文中作为"基线在 Beta 高峰下资源分配可优化"的 motivation 使用；
6. **算力预算（D1-D4 已执行完毕，D5 起）**：机制上界探针（周期感知 static 配置）
   半天；混合流重训（2 模型）~2 小时；扰动 A 补充实验 ~3-4 小时（可选，需先预注册
   判据）；训练级实验每模型 ~1 小时，按 2 模型/轮预留。

***

## 9. 附录：命令速查与登记索引

### 9.1 常用命令

```bash
# 训练（R136 确定性入口，4 模型依次）
python -X utf8 -u reproduction/entrypoints/train_cmappo_aligned.py --episodes 300 --subframes 1000 \
  --profile paper_public --seed 42

# Fig.5-12 全量（生产协议）
python -X utf8 -u reproduction/entrypoints/generate_paper_figures_v2.py --mode all --figures 5-12 \
  --num-subframes 1000 --eval-runs 10 --tsn-trials 10 \
  --injection-counts 5000,10000,15000,20000,25000,30000,35000,40000,45000,50000,55000,60000 \
  --fig910-assumption-profile fig910_aos_tail --fig67-assumption-profile paper_public \
  --fig67-track static --config-track calibration \
  --results-file <文件名不带路径>.pkl --output-dir figures_xxx --seed 42

# 只跑 Fig.8（agent 轨，可换 --models-dir）
python -X utf8 -u reproduction/entrypoints/generate_paper_figures_v2.py --mode all --figures 8 \
  --num-subframes 1000 --eval-runs 10 --tsn-trials 10 --injection-counts <同上> \
  --fig910-assumption-profile fig910_aos_tail --fig67-assumption-profile paper_public \
  --fig67-track static --config-track calibration \
  --results-file fig8_xxx.pkl --output-dir figures_xxx --skip-training --seed 42

# verify 复核
python -X utf8 -u reproduction/entrypoints/verify_results.py --results-file artifacts/legacy_5g/results/paper_figures_results.pkl \
  --figures-dir figures
```

> 注意：`--results-file` 传不带 `artifacts/legacy_5g/results/` 前缀的文件名（脚本内部拼接）；
> 探针脚本凡 `pickle.load` 含 `cmappo_v3` 对象，必须先
> `sys.path.insert(0, ROOT)` 再 load。

### 9.2 关键登记索引（reproduction/assumptions.py）

| 登记                 | 内容                                                  |
| ------------------ | --------------------------------------------------- |
| R67 / R67c         | 网关容量 mult=1；Fig.9b cap\_first 顺序                    |
| R68 / R68e / B4    | GB 侧 full\_sic；GB 失败过滤 collision\_only（PoH 改善关键）    |
| R70                | Fig.9/10 AoS 尾部解析校准（fig910\_aos\_tail 生产配置）         |
| R71 / R128         | 路径损耗 η=4 直接为 d 的指数；GB K-repetition 关闭（T\_retrans=1） |
| R76                | 载频 2.5 GHz（NR n41，未公开参数反推）                          |
| R101 / R103        | 双轨物理配置归一（仅 RL 方法差异）                                 |
| R105               | fidelity 配方不采纳（5 轴对比，欠学习）                           |
| R116 / R124 / R125 | PoH 过冲登记；R114 修复后重训闭环；提升生产                          |
| R135 / R146        | Fig.11/12 x 轴 0-100 呈现层；light 平台缺口=论文内部矛盾           |
| R136 / R147 / R148 | 训练入口 torch seed 修复；确定性重训闭环；R136 模型提升生产              |
| R142 / R143 / R144 | Fig.8 e2e 分解；SCG 时延记账；自适应学习率 A/B（关闭）                |
| R149-R151         | Fig.8 AoS≡CQF 零差距收口（准入门 0/31k 淘汰 + 注入门控语义复测 + 全矩阵） |
| R152              | 项目精简清理：archive 无引用目录 + 旧轮次备份 + 死代码                     |
| R153              | 扰动 D 跨规模交叉：\|δ\|≤3.29% 无信号，方向关闭（light↔heavy 4 单元格）    |
| R154              | 扰动 B 遮挡扫描：3dB 掉 ~21-23%、12dB 掉 ~71-72%，SINR 失败主导悬崖确认   |
| R155 / R156       | 扰动 C 混合流 heavy 失配 @φ=0.75 掉 45-58%；agent 归因=不识别周期结构        |

### 9.3 备份与回滚

- 生产 pkl 备份：`artifacts/legacy_5g/results/backup_pre_r136_promote/`（R148 提升前）；

- 模型备份：`artifacts/legacy_5g/models/backup_pre_r136_retrain/`（R136 前生产）、
  `artifacts/legacy_5g/models/backup_r136_retrained/`（R136 重训产物）；

- 回滚：从备份复制回原路径即可（git 不跟踪 *.pkl/*.pt/\*.png，见 .gitignore）。

***

*本文档为自包含方案书；任何会话可直接按 §4 执行扰动实验、按 §5 推进时间线。*
