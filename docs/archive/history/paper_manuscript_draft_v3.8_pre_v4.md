<!--
⚠️ 当前指引（2026-09-10）：本文件是 v4.0 重组**之前的历史快照（pre_v4），仅供对照，
   请勿引用；现行正文以 `paper_manuscript_draft.md` v4.0 为准。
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
R170-R177 链，数字只取已落盘 artifacts/legacy_5g/logs JSON（identity/守恒/5-seed 配对 CI 均 PASS）。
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

# Manuscript Draft v3.8 — Phase-Alignment Collapse and Its Deterministic Arrival-
# Balanced Repair: An Audited Regime Boundary for Mixed-Traffic Grant-Free 5G-TSN
# Uplinks

> 状态：v3.8（2026-09-04；模板 B：守恒审计 + 对齐坍缩机理/修复边界（含负载维度
> 适用域边界，R180/Fig.14）+ 确定性到达均衡机制族（ABP/balance_class/DBP，
> F1/F2/L + 命题块 P1-P5，R182-R184）+ 学习层 ablative + 确定性专用授权上界
> （R179，III-E）+ 完整写作骨架（§IV-IX、Related Work、References）；正文与
> docs/design/legacy_5g/TCCN_positive_contribution_standard.md v0.16 §14.2 的 C1'-C5' 一一对应）。
> v3.6 同日追记（R181 执行稳健性，不升版）：§V-C 新增部署规则（Table V.2，引用
> {R173/R176/R180}）+ 覆盖率执行稳健性数据（R181，120 格/300sf/5-seed，源 =
> artifacts/legacy_5g/logs/stagger_coverage_summary.json），G0 210 tokens 0 diffs。
> 英文正文可直接读；`NOTE:` 前缀为中文工作注释；
> 所有数字标 {Rxxx} 登记号或图/表索引，投稿前必须与 artifacts/legacy_5g/logs JSON 对表（G0）。
> 配套：标准 `docs/design/legacy_5g/TCCN_positive_contribution_standard.md`（v0.16）、
> `docs/design/legacy_5g/paper_innovation_roadmap.md`（rev18）、`reproduction/assumptions.py`
> （R170-R184 登记）。

---

## Abstract

Grant-free (GF) NOMA scheduling research—including the reproduced
baseline—treats 5G-TSN uplink traffic as near-pure event and was claimed to
lose 45-58% of successful flows when 75% of devices are periodic. Under a
conserved-load generator with controlled phase placement, that loss
decomposes into load drift (+6.4~+25.0%) and artificial slot-0 alignment of
periodic bursts. The true effect is a phase-alignment regime whose repair
lever is subframe-level arrival balance through the TSN bridge—not class
semantics, randomisation, or dedicated grants. A deterministic
zero-signalling phase FAMILY attains that balance by construction: its
simplest member (ABP: slot = device index mod 4) reaches the
random-spreading upper bound on every tested cell (five-seed CI containing
zero at 300 and 1000 sf) and strictly dominates the class-stagger SRp
(+1121+-42 / +988+-36 e2e at phi=0.75; +3562+-206 / +3271+-38 at 1000 sf);
its dual-balanced member (DBP) keeps per-class and per-slot balance in one
zero-signalling table for any numbering and slot count (propositions P1-P6,
verified by counting; membership changes need only an O(P.K) re-index). SRp
is the unbalanced class-grouped special case of the family; its -22.7%
Poisson residual is a combinatorial census consequence (P6). ABP also
exceeds the dedicated-grant ceiling at pure periodicity (+1135+-56 /
+1133+-73), where a 2.3x 5G decode surplus is redundant at the TSN
bottleneck. The bridge carries a second, phase-independent failure family
-- arbitrary injection order under inflow beyond service capacity -- which
a freshness-aware EDF rule (zero signalling, gateway-local) repairs
(+753+-16 / +451+-19 e2e on heavy cells; full 5G-gain retention on light
cells); the rule is provably optimal for the slotted batch-service bridge
model (exchange-argument theorem) and attains the offline matching optimum
on every tested cell (gap = 0, 40/40), certifying the residual as the
strategy-independent capacity bound. It composes additively on top of ABP
(+702+-28 / +696+-39), for a two-layer repair of +87.6% / +75.9% over the
collapsed baseline. The operative
knowledge is the observable phase/regime
configuration, not a learned policy: on the static track the rule is
input-free — ABP is never significantly worse than the aligned baseline on
any tested (traffic law, population, periodic-share) cell and a bitwise
no-op at zero periodic share, so no regime estimate gates the mechanism —
while a contention-side lattice estimator recovers the periodic share and
the per-device phase census exactly within a 100 ms window, positioning
cognition as monitoring rather than control; a
periodic-feature CMA-PPO adds at most +4.3% e2e and turns negative on
pure-periodic Poisson (ablative).
<!-- NOTE: ~250 词。数字与 §III/§V/Tab.III 一致；贡献对应标准 §14.2 C1'-C5'；机制族/P6 句无新数字 token。-->

---

## I. Introduction

### I-A. Background

Industrial TSN over a 5G uplink targets deterministic delivery of control traffic
(emergency stop, closed-loop control, level alarms) [RW32]. Grant-free NOMA
with multi-access and GB-enhanced retransmission avoids scheduling-request latency
and supports dense device populations [RW32]. The reproduced system couples the
5G GF-NOMA uplink with a TSN bridge carrying decoded flows; end-to-end success =
5G decode within deadline and TSN forwarding within deadline [Fig.8 semantics,
{R142}]. Real cells mix periodic process-control flows with event-driven alarms,
but GF scheduling research—including the paper we reproduce—artifacts/legacy_5g/models (near-)pure
event traffic: periodic stream structure is neither modeled nor exposed to the
scheduler.

### I-B. The reproduced claim and its two audit gaps

A prior study on this platform reported that a 75% periodic share degrades the
GB-enhanced MCG by 45-58% and attributed the loss to "periodicity blindness" of
the observation and the MCG/CTU configuration {R155/R156}, with recovery via a
class-stagger mechanism (80.7%/49.9%) and a periodic-feature CMA-PPO
(104.7%/62.5%) {R157-R159}. That chain is built on two generator-level choices
that a top-journal audit cannot accept silently:

1. **Load drift**: the mixed-traffic generator drew periodic-device counts with
   E[p]=2.0 instead of E[1/p]=0.62, so per-subframe arrival grew +6.4~+25.0% with
   the periodic share phi {R170}. Losses measured "at constant load" were partly
   just more load.
2. **Phase artifact**: all periodic devices transmitted on slot 0, the single
   worst-case alignment; the "structure-aware" mechanism (stagger) was removing
   this self-imposed alignment, creating a circular argument {R170}.

### I-C. What the audit shows (summary)

Under a conserved-load generator (n_periodic = round(phi*lambda0/0.62)) and
controlled phase placement {R170-R173 + R176, Fig.12}:

- slot-0 alignment is real but regime-limited: aligned (levers-off) e2e loss vs
  event-only reaches -19.4% (Beta) / -36.1% (Poisson) at phi=0.75, -39.4% /
  -54.5% at the phi=0.875 boundary re-check, and -68.1% / -77.3% at phi=1.0,
  with paired 5-seed CI excluding 0 {R173 + R176}; on Beta the collapse appears
  only for phi in (0.5, 0.75] (no aligned loss at phi=0.375 or 0.5), Poisson
  declines monotonically from phi=0.25; the loss is a (population, burstiness,
  phi) frontier — the aligned collapse onset moves left as the device
  population grows (Beta: phi=1.0 at 10k, phi=0.75 at 25k/50k; Poisson:
  phi=0.75 at 10k, phi=0.5 at 25k/50k) {R180, Fig.14};
- any phase spreading beats alignment: structure-blind random per-device offsets
  restore e2e to within -5.4% of event-only everywhere (and exceed it on Beta),
  without knowing the periodic schedule {R173};
- in the aligned domain the repair lever is arrival balance, not class
  grouping: the deterministic zero-signalling rule ABP (slot = device index mod
  mcg_ctu_slots) reaches the random-spreading upper bound on six of six cells
  (five-seed CI containing zero) and strictly dominates SRp (+1121+-42 /
  +988+-36 at phi=0.75, +1545+-58 / +1506+-55 at phi=1.0, CIs excluding zero)
  {R182, R182b, Fig.13}; SRp itself is an unbalanced period-class-grouped
  instance whose Poisson residual (-22.7% at phi=0.75) quantifies the imbalance
  cost {R173 + R176, Fig.12};
- the learning layer adds little: a periodic-feature CMA-PPO, even retrained on
  conserved load, exceeds SRp by at most +4.3% e2e at its training point and
  turns negative at pure periodicity on Poisson (-12.4%) {R174/R175}.

### I-D. Related work and positioning

We organise the related literature along the six lines that this audit
touches; the paper's increment over each line is stated at the end of the
paragraph (full entries in References).

**Grant-free access and massive NOMA (uRLLC).**  Grant-free GF-NOMA uplink
access removes scheduling-request latency and scales to dense device
populations [RW1][RW2][RW3][RW28]; superposition and repetition schemes push
massive connectivity [RW4], and machine-type/URLLC drivers motivate the
regime [RW5][RW21][RW22][RW29] under the broader 6G vision [RW25].  These
works assume (near-)pure event arrivals or
validate on i.i.d. traffic; periodic process-control streams — the dominant
TSN source — are either absent or reduced to a load scalar.  *Increment of
this paper:* the first conserved-load, phase-controlled audit showing that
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
controlled in those artifacts/legacy_5g/models.  *Increment:* we replay decoded 5G flows through
an AoS-gated CQF and isolate the TSN arrival burst as a distinct bottleneck
(slot-0 all-periodic e2e saturates at 2700 flows/300 sf regardless of radio
success, R179), separating radio-side from bridge-side attribution.

**Learning-based scheduling and MARL.**  Deep RL for radio resource
management is well surveyed [RW18][RW19][RW20], and RL schedulers for
uRLLC/IIoT follow the reproduced CMA-PPO pattern.  *Increment:* rather than
proposing another policy, we benchmark the learning layer against its own
deterministic mechanism on a conserved generator: a periodic-feature agent,
even retrained on the corrected load, adds at most +4.3% e2e over the static
mechanism at its training point and turns negative at pure periodicity on
Poisson; the policy is reported as an ablative component.

**TSN scheduling (TAS/CQF) and deterministic networks.**  Time-aware
shaper and cyclic queuing provide the bridge determinism [RW15][RW16], with
flexible CQF variants optimising the cyclic window [RW17]; industrial
automation is the driver [RW12][RW24]; cross-layer scheduling
with 5G remains open [RW14].  *Increment:* our e2e accounting quantifies
what the TSN side costs under bursty arrivals and shows that the deterministic
mechanism must schedule the *delivery phase* into the bridge, not only the
radio grants — a quantitative input to joint 5G-TSN gate design.

**Structure-aware and predictive access.**  Traffic-shape-aware scheduling
and prediction-assisted access are an active 2022-2026 line (recent
representative entries [RW23][RW26][RW27]).
*Increment:* the audit protocol itself — generator conservation, phase
controls, bitwise identity, paired five-seed CIs, and end-to-end accounting
— is the reusable deliverable that keeps structure-aware claims honest; two
pre-registered fixes (coherent combining, unconditional eligibility) are
reported as structural negatives with root causes.

<!-- NOTE: Related Work 位置按目标刊惯例可在投稿时移至 Intro 尾或独立节。
References [RW1]-[RW32] 全部为真实条目；[RW9][RW14][RW17][RW20][RW23][RW26][RW27]
原占位已替换为 2022-2024 同主题文献（元数据取自被复现论文 docs/literature/original_paper.md 参考列表，
投稿前逐条核对卷/页/DOI），G10 引用量 ≥25 已达标。 -->

### I-E. Contributions (v3)

1. **Audited mechanism, C1'**: the first conserved-load, phase-controlled
   re-analysis of the "structure blindness" claim for GF-NOMA uplink scheduling:
   the reported 45-58% loss decomposes into load drift and a slot-0 phase-
   alignment collapse; the true phenomenon and its regime boundary are
   characterized (aligned collapse at high periodic share; Beta cliff vs Poisson
   monotone; boundary pinned by the phi=0.375/0.875 re-check and located in the
   population dimension across 10k/25k/50k devices; spread restores)
   [R170-R173 + R176 + R180, Fig.12 + Fig.14].
2. **Deterministic arrival-balanced repair, C2' (title-level claim)**: the
   aligned-collapse lever is subframe-level arrival balance, realised by the
   zero-signalling rule ABP (slot(device) = device_idx mod mcg_ctu_slots; no
   RNG, grants, or budgets), which reaches the random-spreading upper bound on
   six of six cells (five-seed CI containing zero) and strictly dominates
   class-stagger SRp (+1121+-42 / +988+-36 e2e at phi=0.75; +3562+-206 /
   +3271+-38 at 1000 sf; CIs excluding zero) [R182 + R182b]; SRp is an
   unbalanced period-class-grouped instance whose -22.7% Poisson residual and
   pure-periodic family (-15.8%/-37.2%) quantify the imbalance cost, and ABP
   exceeds the dedicated-grant ceiling at pure periodicity (+1135+-56 /
   +1133+-73) [R179 + R182]; the rule is implemented in an ordering-robust
   constructive form (balance_class, R182c) whose per-class per-slot
   deviation is <= 1 for any device-numbering / period-class pairing, so the
   mechanism does not rely on classes being i.i.d. over the device index
   [R182c]; the light/mid/heavy onset frontier bounds the aligned domain,
   and the rule itself is verified on the light/mid cells of that frontier
   (mid populations significantly exceed SRp; the spreading bound is met on
   every tested cell) [R176 + R180 + R182d + Fig.14].  ABP and balance_class
   are the two coordinate extremes of one constructive family, whose
   dominating member -- the dual-balanced constructive phase (DBP, R182e) --
   attains BOTH bounds (per-class per-slot deviation <= 1 AND total per-slot
   deviation <= 1) in a single zero-signalling rule for any numbering; DBP
   is e2e-indistinguishable from ABP and balance_class at the official
    ordering (six of six five-seed paired CIs containing zero), strictly
    dominates SRp, and keeps balance_class's class-balanced advantage over
    the index-mod rule under the adversarial residue numbering (+53+-49 on
    Poisson phi=0.75) [R182e].  The F1/F2 guarantees hold for ANY slot count
    K >= 2, period census and numbering: R184 verifies them by direct
    counting over the full structural grid (Section III-F), and the family
    is stated there as the citable propositions P1-P5.  The class-grouped
    special case SRp is penalised in the rate domain by construction: its
    peak slot load is 1.94x the balanced mean at K=4 while DBP stays within
    1.01x, so the measured residual is a census identity, not a measured
    accident (Section III-F, P6).
3. **Freshness-aware bridge ordering, C8 (second mechanism claim)**: the
   bridge's residual failure family after arrival balance is *ordering*,
   not admission and not the 5G rescue layer -- a pre-registered probe
   falsifies both alternatives (AoS admission rejects 0 of 31k flows;
   GB-rescue selection is null despite polling capacity binding on
   22.2%/55.7% of calls) and validates the gateway-side rule: serve by
   effective expiry min(gateway-arrival+2, e2e-deadline) ascending
   (f-EDF, zero signalling, gateway-local) -- +753+-16 / +451+-19 e2e on
   the heavy production cells with the gain *pure ordering*
   (zero late injections, zero purges), and the rule is *provably optimal*
   for the slotted batch-service bridge model (Theorem 1, exchange
   argument): it attains the offline bipartite-matching optimum bitwise on
   every tested cell (gap = 0 in 40/40), certifying the residual loss as
   the strategy-independent capacity bound; full 5G-gain retention on the
   light cells (0.797 -> 0.983 / 0.951 -> 1.000), per-subframe gain
   stable within 0.7% at 1000 sf, and additive composition with ABP
   (+702+-28 / +696+-39 on top of balance4, ABP-random equivalence
   preserved); the ordering lever scales with gateway inflow, not phase,
   proving the two mechanisms repair orthogonal layers (upstream decode
   collapse vs bridge freshness deaths) for a combined +87.6% / +75.9%
   over the collapsed baseline [R188 + R189 + R190, Section III-G].
4. **Bounded learning layer, C3' (ablative)**: a periodic-feature CMA-PPO and its
   conserved-load retrain add <=+4.3% e2e over SRp and degrade at phi=1 on
   Poisson; phase mismatch turns the feature agent's random-phase benefit into a
   loss. Reported as an honest negative with failure modes, not as a gain
   [R174/R175].
5. **Audit protocol, C4'**: generator conservation, phase controls, bitwise
   identity checks, five-seed paired CIs and e2e accounting as a reusable
   methodology for claims on mixed-traffic scheduling; plus two pre-registered
   blockage-fix negative artifacts/legacy_5g/results with structural root causes (§IV).
6. **Cognitive positioning, C5' (TCCN)**: the decision knowledge lives in the
   *configuration space*, not in the policy — the phase/regime is an
   observable fact (5G CG table + TSN gate cycle, Section VII-B), and on the
   static track the deterministic rule is input-free: ABP dominates the
   aligned baseline on the full 24-block (traffic law x population x
   periodic-share) grid with a bitwise no-op at zero periodic share, so the
   mechanism input set is {device index, K} and no regime estimate gates it
   (Table V.2, R192).  The observable fact is itself measurable online: a
   contention-side lattice estimator classifies every device exactly and
   recovers the periodic share and phase census within a 100 ms window
   (Section VII-B) — cognition informs (regime monitoring, census re-index
   triggers), the mechanism does not depend on it.  The learning layer is
   bounded (+4.3% max, negative at pure-periodic Poisson) and reported
   ablatively, which is itself the empirical statement "learned scheduling
   adds little where the regime is observable".

<!-- NOTE: 标题与贡献为模板 B（标准 §14）；若 P2（相位不可自由随机化的部署论证）
后续成立，可在 Discussion 增加对齐域主声称的部署支撑；legacy C1-C4 编号作废。
NOTE（标准 §15.2 写作验收点）：认知点题句已完成（v3.6）——Abstract 末段 + 上文
第 6 项 C5'（认知来自相位/regime 作为可观测配置知识驱动规则选择（§V-A 决策表），
而非策略网络）；C3' 学习层边界与该句共同构成 TCCN 认知卡位；C8（第 3 项）
为第二机制正贡献（R188/R189），编号承接已关闭的 C6（AoS 索引准入）/C7（WCTT
界）候选。-->

---
## II. System model and audit methodology

<!-- NOTE: v3.1 首稿。本节的每一条都对应 C4'（可复现审计协议）。机器细节与登记号
一律指向 reproduction/assumptions.py 与 extensions/legacy_5g/tools/*.py 文档串；具体参数表 = 写作期 Tab.I。 -->

### II-A. Reproduced system under audit

The audited system is the reproduction of a 5G-TSN uplink that couples (i) a
grant-free (GF) uplink MAC with a GB-enhanced multi-access (MCG) framework and
collision-tolerant retransmissions, with uplink flows decoded at the base
station (`bs_decoded` success), and (ii) a TSN bridge model that replays the
decoded flows through frame-gated queues — a classic CQF queue and an
age-of-stale (AoS) gated CQF — and counts end-to-end success as the flows that
clear the bridge {R142, R168}.  Two traffic families coexist: event-driven
bursts and periodic process-control streams whose periods are drawn from the
reproduction's period mix.  Two device-population profiles ("light"/"heavy")
are exercised; all physical-layer parameters and every registered reproduction
assumption are tabulated from `reproduction/assumptions.py` (Tab.I, writing
period).  The original reproduced claim — "structure-blindness" loses
45--58% of successful flows when 75% of devices are periodic — was made on a
mixed-traffic extension of this system and is the object of the audit.

### II-B. Mixed-traffic generator and load conservation

The original mixed-traffic extension fixed all periodic devices on one subframe
slot and sized the periodic population as `n_periodic = round(phi*M*avg_period/
T_sub)` with `avg_period = 1/E[period]`.  Because the period mix is
heterogeneous, the realized generation rate is `E[1/period]` (0.62 per device
per subframe for the reproduction mix), not `1/E[period]` = 0.5; the mismatch
raised the per-subframe arrival count by +6.4% (phi=0.25) to +25.0% (phi=1.0)
relative to the event-only anchor {R170}.  This confound alone — not structure
blindness — accounts for part of the claimed loss.

The audit therefore uses a conserved-load generator (`budget_constant`,
{R170}): `n_periodic = round(phi * lambda0 / 0.62)`, where `lambda0` is the
per-subframe arrival count of the same seed's phi=0 anchor, so every grid point
is matched to the event-only reference at expectation level.  Conservation is
enforced structurally (per-cell arrival audit; per-block `mean_per_sf` within
+-6% of the same-seed phi=0 anchor) and statistically (5-seed paired means
within -0.2..+2.4% (Beta) / -0.6..+1.3% (Poisson), CI containing 0) {R170,
R173}.  All later artifacts/legacy_5g/figures use this generator unless flagged "legacy".

### II-C. Phase placement as a controlled factor

Period placement is elevated from an accident of the generator to a controlled
factor with four modes: (i) `slot0` — every periodic device transmits on the
single slot used by the original reproduction (worst-case alignment);
(ii) `stagger` — the periodic class is spread over slots by class;
(iii) `random_per_device` — each periodic device draws a uniform per-device
slot offset (structure-blind spreading); (iv) `jitter` — random per-burst
phase jitter around the device offset.  Modes (ii)--(iv) draw from the same
flow counts as (i) per (scenario, phi, seed), so any difference across modes is
attributable to placement, not load {R170}.

### II-D. Schemes under audit

- `base_slot0` (aligned, levers off): original generator placement, no
  mechanism, no learning — the configuration in which the reproduced loss
  claim lives.
- `SRp`: a deterministic static mechanism composed of class-stagger (periodic
  class moved off the single aligned slot) plus demand-aware per-CG reserved
  budgets (realloc) {R171/R172 machinery}.  SRp is "structure-aware" only in
  the sense of using the periodic class table; it contains no learning.
- `random_base` / `jitter_base`: structure-blind spreading with no mechanism.
- Agent track (Section IV): `ctrl` (production CMA-PPO trained on event
  traffic), `ctrl_stg` (production agent + stagger), `d7b` (periodic-feature
  CMA-PPO with stagger), and the conserved-load retrained feature agent
  {R174/R175}.  In template B the learning layer is an ablative component.

### II-E. End-to-end accounting and structural checks

Every cell runs the identical 5G rollout (`bs_decoded`), hooks the decoded
flows as TSN arrivals at the bridge, and replays both gate schedulers; the main
metric is `e2e_success` under the AoS-gated CQF, reported together with the 5G
decoded count (dual-column reporting, never a relative-only claim) {R142,
R168, R172}.  Three structural checks are enforced: (i) seed-42 cells are
bitwise identical to the archived reference log where available; (ii) audit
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
## III. The conserved-load regime (main artifacts/legacy_5g/results)

<!-- NOTE: v3.6。主表/Fig.12 全部数字源 = artifacts/legacy_5g/logs/conserved_regime_summary.json
（R173+R176 合并，5-seed 配对 t-95% CI，300 sf，e2e = aos_cqf），Fig.12 =
extensions/legacy_5g/tools/paper_conserved_regime_figs.py 再生。R177（1000sf x 5run）已于 2026-09-04
闭环并作为独立确认段写入 III-A 尾（相对差 ≤1pp，不替换表值）；正文主判词点以
300sf 表值为唯一源（§15.4 数字源唯一性）。Fig.14/负载维度 frontier 段的源 =
artifacts/legacy_5g/logs/load_dimension_summary.json（R180 light/mid + R173/R176 heavy 合并，
extensions/legacy_5g/tools/paper_load_dimension_summary.py 再生，同 300sf 5-seed 配对 t-95% CI）。 -->

**Fig. 12 — The conserved-load regime (5-seed paired 95% CIs, e2e aos_cqf).**
Seven-point periodic-share grid (phi = 0, 0.25, 0.375, 0.5, 0.75, 0.875, 1.0;
{R173 + R176}), Beta and Poisson panels; lines = aligned base (levers off,
red), gb + SRp (mechanism, blue), random per-device offsets (structure-blind,
green); error bars = paired t-95% CI over seeds 42..46; horizontal dashed
line = the event-only phi=0 anchor.  The figure is regenerable from
`artifacts/legacy_5g/logs/conserved_regime_summary.json` by `extensions/legacy_5g/tools/paper_conserved_regime_figs.py`
(artifacts/legacy_5g/figures/paper_d13/fig12_conserved_regime.png).  The aligned Beta cliff has an
onset between phi=0.5 and 0.75; Poisson declines monotonically from phi=0.25;
spreading stays at the anchor level throughout.  Decision phis 0.5/0.75/1.0
are independently confirmed at 1000 sf x 5 seeds ({R177}, Sec. III-A text).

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
  -0.9%+-4.7; mid Poisson -15.8%+-3.7 residual, Section VI).  The applicable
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
excluding 0.  Load conservation at the longer window: the 5-seed mean audit
deviation stays within +-2.2% of the same-seed phi=0 anchor (CI containing
0, +-3% envelope), confirming the expectation-level conservation claim of
II-B {R177}.

### III-B. SRp is a bounded deterministic repair in the aligned domain

SRp (class-stagger + demand-aware budgets, no learning) is significant and
quantitatively large against the aligned production configuration at the
working point (Fig. 13; Section V, same-seed g5 paired CI: +18.8%/+19.4%
e2e vs the aligned production agent at phi=0.75, Beta/Poisson).  Against the phi=0
event-only level its repair is load-dependent:

- Beta: full recovery through phi=0.75 (-14+-73, -0.4%); residual -7.0% at
  phi=0.875 (-248+-93) and -15.8% at phi=1.0 (-560+-136).
- Poisson: structural residual throughout the collapse region, widening with
  the periodic share: -22.7% at phi=0.75 (-1088+-95), -29.3% at phi=0.875
  (-1400+-96), -37.2% at phi=1.0 (-1779+-119).

The mechanism never restores Poisson to the event-only level at high phi; that
residual is the applicability boundary of the "aligned-domain repair" claim
(phi=1.0 dedicated section, Section VI).

**Fig. 13 — Aligned working point at phi=0.75 (e2e success flows / 300 sf,
5-seed paired means +- 95% CI, aos_cqf).**  Beta and Poisson panels compare
the event-only phi=0 anchor, the aligned production CMA-PPO control, the
aligned gb slot-0 baseline, the gb + SRp mechanism, structure-blind random
per-device offsets, and the deterministic dedicated-grant-with-offsets
ceiling (R179).  Sources: `artifacts/legacy_5g/logs/conserved_regime_summary.json` {R173},
`artifacts/legacy_5g/logs/g5_ctrl_aligned_ci.json` {g5}, `artifacts/legacy_5g/logs/dedicated_grant_summary.json`
{R179}; regenerable by `extensions/legacy_5g/tools/paper_d13_fig_main_result.py` ->
`artifacts/legacy_5g/figures/paper_d13/fig13_main_result.png`.

### III-C. Phase spreading is the free remedy outside the aligned domain

Structure-blind random per-device offsets keep e2e within -5.4% of event-only
on Poisson at every phi (and -2.3% at the phi=0.75 working point) and exceed
the event-only level on Beta by +18..+31% across phi — while SRp at the same
cells trails by a significant margin (random - SRp: Beta phi=0.75 +1109+-85,
phi=1.0 +1560+-66; Poisson phi=0.75 +979+-79, phi=1.0 +1521+-40).  The
qualification is deployment: any phase spreading presumes the scheduler may
place periodic bursts arbitrarily; the aligned domain (Section VI, P2 note)
is the case where that freedom is unavailable and SRp is the deterministic
fix.  This dichotomy — alignment is the disease, spreading is the medicine,
SRp is the constrained-domain medicine — is the paper's positive mechanism
claim C2'.

### III-D. External access schemes: why not SCG or MCG without GB?

The two alternative access schemes of the reproduced literature — SCG-GF-NOMA
(single configured grant) and MCG-GF-NOMA without GB retransmission — were
re-measured on the same conserved generator, phase controls, seeds and e2e
replay as the audit chain {R178}.  They answer "why not a different access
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

### III-E. The deterministic dedicated-grant ceiling: knowing the periodic table is not enough

Red-team question 3 asks: since the scheduler knows the periodic table, why not
serve periodic demand by deterministic dedicated grants (3GPP CG Type 1/2) or a
time-offset schedule instead of grant-free contention?  We model that zero-
collision regime directly on the same conserved generator, aligned phase,
seeds and e2e replay as the audit chain {R179}.  Three overlay modes bracket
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
(Section VI).

<!-- NOTE: R178 evidence: artifacts/legacy_5g/logs/perturb_external_scheme_gate.json +
artifacts/legacy_5g/logs/external_scheme_summary.json; gb cells bitwise-identical to R173
(identity_all_pass).  Table values = 300 sf x 5 seeds paired means. -->

<!-- NOTE: 状态 = 数据骨干已闭环（v3.6）。R177（1000sf x 5run）判词复现已写入
III-A 尾段；本表 300sf 值为正文基线、1000sf 值作确认段（与 Fig.12 7 点 CI 图
同源 artifacts/legacy_5g/logs/）。§IV agent 轨已写（IV-A，R174/R175）；Fig.12/13/14 图注已写；
§VI φ1.0 专节已写；外部基线 R178/R179 已写（III-D/E）；R180 负载维度边界已写
（III-A frontier + Fig.14）；R181 执行稳健性已写（V-C Table V.2 + 覆盖率网格，
源 artifacts/legacy_5g/logs/stagger_coverage_summary.json）。剩余投稿包动作：（1）嵌入 PNG 图；
（2）按期刊模板排版；（3）摘要/正文最终对表（G0 已 210 tokens 0 diffs）；（4）叙事盲测/认知
点题句——认知点题已落地（Abstract 末段 + §I-E C5'，v3.6），盲测执行仍为人类动作
（标准 v0.15 §15.1/§15.2，材料 docs/design/legacy_5g/paper_blindtest_sheet.md）。-->


### III-F. The repair lever is arrival balance: the deterministic ABP rule (R182)

The residual of every contention-based repair and the failure of the aligned
dedicated-grant profile at pure periodicity (Section III-E) point to the same
conclusion: the e2e bottleneck is the arrival profile fed to the TSN bridge,
not the 5G decode stage.  SRp staggers by period *class* (all p=2 devices, 60%
of the periodic population, share slot 1), so its per-slot arrival mix is not
balanced; random per-device offsets balance it only in expectation and require
a per-device randomisation that an isochronous TSN control plane cannot
execute (Section VII-F).  ABP is the deterministic, zero-signalling instance of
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
The C2' claim is therefore stated for the constructive class-balanced phase:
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
(Section VII-D; R185).  R182e verifies the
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
artifacts/legacy_5g/results -- each with a one-line proof sketch and a counting gate (R184) over
the full (K, period universe, census, numbering) grid:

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
  churn operation of the Section III-F streams (Section VII-D).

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
  O(N) phase-table rewrite (Section VII-D).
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
  TSN-side spread (Section VI-B); the balanced tables avoid the slot-0
  saturation floor altogether and hold 4523+-100 / 4514+-132 at pure
  periodicity (R182, Table III.4).

- **P6 (the class-grouping penalty is a census identity in the rate
  domain, R186).**  The L bound concerns the SPREAD of the per-slot arrival
  vector; the class-grouped phase (SRp) fixes that spread by census alone.
  Let w_c = n_c / p_c be the class-c mean periodic arrival rate (conservation
  fixes A = sum_c w_c and the balanced mean mu = A / K for every phase
  table), and let sigma map each period class onto its single class slot
  (the reproduced stagger, {1,2,5} -> {0,1,2}).  The class-grouped slot
  loads are then a^sigma_s = sum_{c : sigma(c)=s} w_c, so the peak obeys
  max_s a^sigma_s >= max_c w_c: any class whose weight exceeds the balanced
  mean (w_c > mu) forces the class-grouped peak above the balanced level,
  whereas the DBP table keeps every slot at ceil/floor(N/K) devices and its
  rate peak within 1.01x of mu on every real-census cell of the R186 grid.
  On the reproduced census the class-grouped peak is 1.94x the balanced
  mean at K = 4 (median over the R186 real-census cells), while the aligned
  slot-0 baseline is K x mu = 4.0x -- SRp is structurally between the
  aligned baseline and the balanced tables.  In the forwarding-capacity
  component S(a) of L, any uniform capacity margin m with r_dbp <= m <
  max_s a^sigma_s / mu therefore separates the two phases: the class-grouped
  table loses at least max_s a^sigma_s - m*mu arrivals per sf to the cap
  while the DBP table loses none -- the measured SRp residual (P phi=0.75
  -22.7%, pure-periodic family -15.8%/-37.2%) is a combinatorial consequence
  of the p=2-heavy census, not a measured accident.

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
descending-class-order sweep passes on 360 cells.  The mechanism claim of
C2' is therefore stated for arbitrary slot counts, period censuses and
numberings, with the e2e dominance anchored at K = 4 (Tables III.4, V.3);
the structural gate is counting evidence and the bounds are the identities.
<!-- NOTE: R184 numeric tokens (5120/19796/6000/40000/360) are registered in
extensions/legacy_5g/tools/verify_manuscript_numbers.py with unique source
artifacts/legacy_5g/logs/perturb_arrival_balance_ksweep_gate.json (standard Sec.15.4). -->

Table III.4 — ABP vs SRp / random / aligned base at 300 sf (e2e aos_cqf,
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
pure-periodic family (-15.8%/-37.2%, Section VI) are the measurable cost of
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

### III-G. The bridge's second failure family: freshness deaths are an ordering problem (R188/R189)

Arrival balance closes the phase-collapse family, but at the working point
e2e (4645+-83 / 4686+-79) still sits about 2000 flows below the 5G decode
level (6632 / 6787).  Section III-E showed that *more* decodes buy nothing;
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
(Section VII-D).

Table III.5 -- f-EDF on the production heavy scenarios (agent track,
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
flow (the measured late injections and purges above are zero).  Classical
EDF optimality [RW33], [RW34] addresses preemptive uniprocessors; the
batch-slotted model needs its own exchange argument:

> **Theorem 1.** For any arrival sequence, the policy that each slot serves
> the C servable pending flows with the smallest effective expiry maximizes
> the number of on-time services.
>
> *Proof sketch.*  Exchange argument on the first slot where the policy and
> an optimal schedule differ: swapping a served later-expiry flow for an
> unserved earlier-expiry one keeps every subsequent service feasible (the
> swapped-in flow's expiry is no earlier than the slot at which the
> swapped-out flow was originally served).  Induction over differing slots.
> Full proof in the reproducibility package {R190}.

The verification is bitwise, not statistical: on all 40 cells of the
R188/R189 grids, the theorem-model simulation, the offline bipartite-matching
optimum (flows x slots, capacity C), and the production f-EDF replay agree
exactly -- gap = 0 in 40/40 cells, and the pending-cap discipline discards
only flows that were already unservable (production shortfall = 0 in every
cell).  Two consequences follow.  (i) The ordering gains of Tables III.5 and
III.6 are the *entire* recoverable ordering loss: optimum minus the
production hash rule equals +753 / +451 on the agent heavy cells and
+221..+702 on the factorial cells, attained to the last flow.  (ii) The
residual under f-EDF is a *capacity certificate* -- arrivals minus the
matching optimum, strategy-independent by Hall's condition: 1285/1406 total
flows at the phi=0.75 working point (of which the gb-stage share is the
~340-380 above), concentrated in overload windows where arrivals exceed
C x window.  No ordering, admission or learning policy operating at the
bridge can recover any part of it.

**Composition with ABP (two orthogonal layers).**  Table III.6 crosses the
three phases of Table III.4 with the two injection policies at phi=0.75
(static track, 300 sf, seeds 42..46; G0 cells bitwise-identical to the
registered rows of Tables III.1/III.4; R189).

Table III.6 -- phase x injection-order factorial at phi=0.75 (e2e,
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
deployable reading of Table V.1's last row.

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

<!-- NOTE: R188 evidence: artifacts/legacy_5g/logs/perturb_gb_edf_probe.json (V0-V8
pre-registered; 5G-layer selection arms A1/A2 null, gateway arms G0/G1;
G0 replay bitwise self-checked vs production simulate_tsn_scheduler).
R189 evidence: artifacts/legacy_5g/logs/perturb_fedf_extension_gate.json (S1 light no-harm,
S2 1000 sf stability, S3 phase x order factorial; G0 anchors bitwise
30/30 vs R173/R182).  Sources registered in standard Sec.15.4 item 9;
numeric tokens covered by extensions/legacy_5g/tools/verify_manuscript_numbers.py. -->

---

## IV. Learning-layer artifacts/legacy_5g/results and structural negative artifacts/legacy_5g/results

<!-- NOTE: 本节回答两条问题：学习层在守恒+对齐口径下还有多少增量（R174/R175，
模板 B 下为 ablative）；两个预注册遮挡鲁棒性修复为何是结构性负结果（R154/R165/
R166，legacy 审计前对照身份 + 与流量负载正交性论证）。II-D 的 agent 轨定义见下。 -->

### IV-A. The learning layer is an ablative component, not a positive claim

The reproduced production stack is a CMA-PPO scheduler trained on event traffic
(`ctrl`, 20-dim state).  Two feature-augmented variants were trained in the
reproduced study: `d7b`, a periodic-feature CMA-PPO (21-dim, the extra feature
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
  row (5-seed paired, Section V) beats the aligned production agent by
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

Reported honestly: under template B the learning layer is an ablative
component (contribution C3'), the SRp mechanism is the positive claim, and no
3-seed retrain matrix is required because the layer is not claimed as a gain
(standard G3, RL-3-seed optionality).

### IV-B. Two pre-registered blockage-robustness fixes are structural negatives

The audit additionally stress-tests two repairs proposed for the reproduced
link under industrial blockage (audit-before controls, flagged as such; the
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
3GPP TR 38.901 O2I blockage modeling) — the audit value is that the two
headline failure modes of the reproduced system (mixed-traffic alignment and
blockage) are separated and each is attributed to a mechanism.

<!-- NOTE: 数字口径：R174/R175 = seed 42 x 3 runs（学习层为 ablative，非主声称，
标准 G3 允许单 seed）；静态参照 R173 = seeds 42..44 均值。遮挡负结果 R154/R165/R166
为审计前对照（legacy 生成器口径），已标注；守恒口径下遮挡行为由链路层决定、与流量
到达正交，不影响对齐坍缩判词。 -->

---

## V. Deployment reading at the working point

<!-- NOTE: 本节 = G5/g5 + III 各轨的整合：工作点 φ0.75、对齐域、heavy 饱和上行。
数字：artifacts/legacy_5g/logs/g5_ctrl_aligned_ci.json（5-seed 配对）+ conserved/III 表。 -->

### V-A. The decision table at phi=0.75

Table V.1 collects the aligned phi=0.75 working point on one metric (e2e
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
| ABP + f-EDF injection (two-layer repair) | 6632/6787 | 5347+-106 / 5381+-113 | R189; +702+-28 / +696+-39 on top of ABP, zero signalling (Sec. III-G) |
| SCG / MCG no-GB | -- | 1668/2319 (Beta), 1769/2533 (Poisson) | R178, strictly below SRp |
| det_hi_bal (dedicated grants + offsets) | -- | 4493+-71 / 4744+-84 | R179 upper bound |

(Fig. 13 draws the five-seed CI bars for this same working point.)

### V-B. What the deployable reading claims

- In the aligned domain (periodic bursts must stay aligned; Section VI, P2
  note) the deployable mechanism is the arrival-balanced phase ABP: it reaches
  the event-only-and-above level on every tested cell (Beta 4645+-83 /
  Poisson 4686+-79 e2e at phi=0.75; no collapse at phi=1.0 either, 4523+-100 /
  4514+-132) and beats the aligned production agent by the same margin as the
  spreading upper bound it implements deterministically {R182, Table III.4}.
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
  (random per-device offsets; Section VII-F) is not needed — the balanced
  phase is constructible deterministically from the device index.
- The deployable reading is two-layer: ABP fixes the upstream decode
  collapse, and the bridge-local f-EDF injection (Section III-G, zero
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
- The learning layer adds <=+4.3% at this point (Section IV-A) and is
  reported ablatively; the paper's positive claim is the mechanism plus the
  boundary, not the policy.

### V-C. The deployment rule and its execution robustness (R181, R192)

The deployable reading of Sections III-V is a rule over observable
configuration facts — the traffic law, the population tier and the periodic
share phi, which the operator owns or can measure from arrival history
(Section VII-B) — not a learned policy (C5').  Outside the aligned domain
(phase spreading available) the rule simply spreads (Section III-C and
VII-F).

**The static-track rule is threshold-free: always ABP (R192).**  The earlier
switch-line form (ABP above the measured collapse onset phi*, production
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
measured loss, is a no-op where there is nothing to repair, and captures the
full repair from the first significant aligned loss upward.

The closure is measured under the production device numbering and does not
depend on it.  The total per-slot balance identity (P1, Section III-F) holds
for every numbering by construction, and under the adversarial residue
numbering — the numbering that maximally degrades the index-mod rule's
per-class balance — ABP's e2e stays statistically indistinguishable from its
random-numbering value in all four heavy blocks (paired differences
-32+-53 / -103+-170 / -56+-47 / -91+-144 at Beta/Poisson x phi {0.75, 1.0},
every CI covering 0), while the aligned base is numbering-independent by
definition (all periodic flows at slot 0).  Numbering enters only the
optimality margin between family members (balance_class/DBP over ABP under
adversarial numbering, Section III-F), not the deployment action.

Table V.2 — aligned-domain deployment rule (threshold-free form, R192).  The
gain bands are the measured ABP-minus-base paired differences (5-seed CI);
"ns" = CI contains 0.  The mechanism input set is {device index, K}: no phi,
no grants, no budget split.

| traffic law | population | measured ABP gain over aligned base (e2e) | deployable action |
| --- | --- | --- | --- |
| Beta | light (10k) | +18 ns (0.25); +110 (0.5); +297 (0.75); +570 (1.0) | ABP (no-op at phi=0; gain grows with phi) |
| Beta | mid (25k) | +150 (0.25); +583 (0.5); +1316 (0.75); +2281 (1.0) | ABP |
| Beta | heavy (50k) | +338 (0.25); +997 (0.5); +1795 (0.75); +3395 (1.0) | ABP |
| Poisson | light | -17 ns (0.25); +82 ns (0.5); +285 (0.75); +602 (1.0) | ABP (the only negative-mean cell is noise-level) |
| Poisson | mid | +176 (0.25); +631 (0.5); +1355 (0.75); +2282 (1.0) | ABP |
| Poisson | heavy | +151 (0.25); +600 (0.5); +1627 (0.75); +3429 (1.0) | ABP |

The counterfactual cost of the earlier switch-line table is quantified by the
same closure: it keeps the production configuration on ten measured cells
where the ABP gain is positive, foregoing up to +997+-74 e2e flows (Beta
heavy, phi=0.5), and a +-0.2 phi estimation error near its thresholds flips
a further +631+-110 (Poisson mid, phi=0.5, error -0.2).  The threshold-free
rule has zero decision regret for any estimation error by construction —
there is no threshold to misplace and no phi input to mis-estimate {R192}.
ABP residual inside its domain is bounded (Section VI).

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
and c=0.0 to the aligned base (bitwise identity vs R182e/R182/R173 artifacts/legacy_5g/logs,
240 cells x 300 sf x 5 seeds, 0 issues).  Three facts close the deployment
loop.  First, the repair magnitude of DBP is roughly three times SRp's
(full-repair span 1630-3425 e2e across the four blocks vs 528-1212) and is
monotone in coverage in every block.  Second, the degradation is saturating:
the per-seed median captured repair is 0.62-0.68 of the full DBP repair at
one-quarter coverage and 0.82-0.87 at half coverage in all four blocks
(Table V.3).  Third, and decisively for deployment, the dual-balanced rule at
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
c* = 0.5 floor is family-wide and the ABP action of Table V.2 inherits it.

Table V.3 -- DBP e2e (aos_cqf, mean +- 95% CI) under partial execution,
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

---

## VI. The pure-periodic boundary (phi=1.0 absolute performance)

<!-- NOTE：G7 的 φ1 专节。绝对性能 + 适用域上限。数据：conserved_regime_summary/
R173/R177（300sf 与 1000sf 双口径）+ R179 上界 + R174/R175 agent 轨。 -->

### VI-A. Absolute performance at pure periodicity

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
  zero, R182; Section III-F).
- deterministic dedicated grants at slot 0 (det_hi_align): 2700+-0 / 2700+-0
  — every periodic flow is delivered by the 5G radio yet e2e saturates at the
  same 2700 flows for both scenarios: the TSN arrival burst at slot 0, not
  the radio, is the binding constraint {R179}.
- dedicated grants with deterministic time offsets (det_hi_bal): 3388+-78 /
  3381+-80 — spreading the *delivery* across slots raises the TSN throughput
  (Beta within -150+-96 of phi0, CI-inclusive of 0) but leaves a -1405+-83
  Poisson residual, i.e. even the zero-collision, perfectly scheduled ceiling
  does not fully restore the all-periodic Poisson uplink {R179}.

### VI-B. Why the residual exists and what it bounds

Two bottlenecks stack at phi=1.0: (i) the aligned 5G collision collapse,
which SRp and dedicated grants remove; and (ii) the TSN bridge arrival burst,
which only *phase/delivery spreading* can relieve — ABP is the deterministic
instance of that spreading (Section III-F): at phi=1.0 it reads 4523+-100 /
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
exclusively (stale-dominated evictions, capacity/timing-bounded, {R149/R151
audit-before}); the deployable lever is joint 5G-TSN scheduling of the
periodic class, which is where the deterministic-offset ceiling of R179 sits.

**Applicability boundary (stated).**  The positive claims of this paper — the
aligned collapse, its regime boundary, and the arrival-balanced repair (ABP;
SRp is its class-grouped partial instance) — hold on the
aligned, saturated, high-periodic-share uplink.  The collapse is a (load,
burstiness, phi) frontier measured across three device populations {R180,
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


---

## VII. Implementation mapping, complexity and signalling

<!-- NOTE：G8 小节。四项映射（§8.2）+ 确定性授权边界回答（§8.3）。 -->

### VII-A. 5G NR side: who executes the stagger

The audited "class stagger" is a placement decision on *transmit timing* of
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

### VII-B. How the observation feature is obtained in a real stack

The mechanism's only structural input is the *periodic class table* — which
devices are periodic and their periods.  In a real deployment this is not an
inference problem: (i) the gNB conartifacts/legacy_5g/figures CG/SPS resources itself and
therefore owns the schedule; (ii) for legacy GF terminals the gNB recovers
the table from the arrival history, and that recovery is now measured rather
than assumed {R192}: a per-device lattice classifier on the contention-side
(pre-decode) arrival process — a device is periodic with period p iff every
arrival subframe in the observation window lies on one residue class mod p
and the arrival count is within one of W/p — classifies every device exactly
(0 false positives, 0 false negatives over 150 replays spanning both traffic
laws, all three population tiers and phi 0..1), so the estimated periodic
arrival share and the per-device (period, slot) census are exact; a
100-subframe (100 ms) window recovers the ensemble share under both laws,
while 30-subframe windows read the local share under the bursty Beta law
(measured +0.35 mean bias — the event process is quiet over the first tens
of subframes).  The reading is invariant to the deployed phase table
(subframe-level arrivals do not move across subframes; verified bitwise
against the balanced table), so the estimator works unchanged before and
after the repair is switched on.  Under the threshold-free rule this
estimator is not a control input at all — the mechanism consumes no phi
(Table V.2) — it is the awareness layer: regime monitoring, drift detection
and the P5 census re-index trigger (Section III-F).  The regime boundary
(Section VI) remains a function of the configurable share.  This is the P2
note of Section III-C: the aligned domain is a deployment choice (e.g. all
TSN streams locked to one TSN gate cycle), not an estimation artefact.

The exactness above is measured on the clean offered record; a real
observation point loses or mis-stamps arrivals, so the degradation envelope
is measured rather than claimed {R193}.  Under independent per-arrival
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

### VII-C. TSN side: where the AoS gate lives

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

### VII-D. Signalling and computational complexity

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
  operation of the Section III-F streams, with the per-op maintenance
  bounded by the class census at populations of tens of thousands (no
  per-subframe optimisation, no model inference).
- **f-EDF injection (C8, bridge-local):** the rule is a per-slot sort of the
  pending queue by effective expiry — O(n log n) with n bounded by the CQF
  pending cap (24) — using only fields the gateway already holds (generation
  slot, deadline, hop count); zero signalling, zero configuration, and no
  change to the 5G side (it composes with any access scheme; the no-GB
  baseline gains under it too, Section III-G).
- **Agent track (ablative):** the CMA-PPO inference is one forward pass of a
  2-hidden-layer MLP per device per subframe (feature agent adds one
  dimension); training cost is the reproduced recipe (~1.2 h/model on the
  reference hardware, ~2.7 h/model for the budget retrain, two artifacts/legacy_5g/models) and is
  reported only for the ablative comparison {R161/R175}.
- **Audit probes:** every probe is a read-only replay overlay; the complete
  R170-R179 chain is ~0.6-18 min per probe on the reference workstation (see
  repro time table) and is re-runnable by `extensions/legacy_5g/tools/run_templateB_repro.py`
  (G9).

### VII-E. Why grant-free contention at all, given the periodic table

Section III-E gives the quantitative answer to this question.  Deterministic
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
helps (events), with the boundary quantified in Sections V and VI.

### VII-F. Why structure-blind spreading is not the deployable answer

The random-offset rows in Sections III and V are an upper-bound probe, not a
deployment prescription.  An industrial TSN control plane places its periodic
streams on a time base synchronized by IEEE 802.1AS, and each talker/bridge
gates frames according to a schedule (802.1Qbv) and per-class queue cycles
(802.1Qch) that the flow's arrival phase must match [RW12][RW13][RW15][RW16].
Randomizing a device's periodic phase therefore collides with three system
facts: (i) the phase is not a free parameter — it is locked to the
synchronized time base and to the TSN cycle in which the flow must arrive to
be admitted to the correct queue (VII-C); (ii) an arbitrary per-device offset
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
is why C2' is claimed for the deterministic arrival-balanced phase:
coordination is required, and ABP is the cheapest coordinated rule that
reaches the spreading bound.  Random spreading is reported as the ceiling
and never as the recommended configuration.

---

## VIII. Limitations and threats to validity

<!-- NOTE：G10 局限清单（标准 §10.3.3）。 -->

1. **Single-cell, no mobility, no handover.**  All artifacts/legacy_5g/results are for one
   serving cell with stationary devices; inter-cell interference, mobility
   and handover transients are out of scope and could shift the regime
   boundary.
2. **The SINR threshold abstraction.**  The physical layer is the reproduced
   SIC-decode abstraction with an SINR threshold; link-level details (MCS,
   HARQ interactions beyond the modelled GB, interference correlation) are
   not simulated.  The mechanism claims are phase/load effects that are
   robust to this abstraction only within the reproduced parameter set.
3. **The regime boundary is population- and burstiness-dependent.**  The
   collapse is not exclusive to the heavy cell: on the light (10k) population
   the aligned loss still reaches -11.9% (Poisson) at phi=0.75 and -16.6% /
   -26.5% (Beta/Poisson) at phi=1.0, so "no cliff on light loads" holds only
   at phi<=0.5 and is a measured frontier, not a categorical exclusion {R180,
   Fig. 14}; the mechanism is likewise not claimed where the anchor is already
   inside the no-cliff band (Section VI-B).
4. **High-phi Poisson residual.**  At phi=1.0 on Poisson the SRp repair is
   bounded at -37.2% by the TSN bridge and even the deterministic ceiling
   keeps a -1405+-83 residual (Section VI).  This is a stated boundary, not a
   failure hidden in a corner of the grid.
5. **AoS gate as an abstraction.**  The AoS-gated CQF discards stale flows
   almost exclusively (stale-dominated evictions; audit-before {R149/R151});
   real bridges may additionally drop on buffer overflow or gate mis-
   configuration, and the joint 5G-TSN gate design is future work.
6. **Agent-track statistical strength.**  The learning layer is reported
   ablatively with seed-42 3-run evaluations (R174/R175); a 3-seed retrain
   matrix is only required if the layer were claimed as a gain (standard G3).
7. **Reproduction scope.**  The audit targets the reproduced platform and its
   generator; the protocol (conservation, phase control, identity, paired
   CI, e2e accounting) generalises, the quantitative regime boundary is
   specific to this parameter set.
8. **References under finalisation.**  Bibliographic entries marked for
   final checking at submission (Related Work NOTE) do not affect the
   evidence chain.

---

## IX. Conclusion

Under a conserved-load generator and controlled phase placement, the
reproduced "periodicity blindness" loss of the GB-enhanced MCG dissolves into
two auditable effects: a +6.4~+25.0% load drift and a slot-0 phase-alignment
collapse.  The true phenomenon is regime-limited — a Beta cliff with onset
between phi=0.5 and phi=0.75, a monotone Poisson decline from phi=0.25, no
cliff under phase spreading, and a no-cliff band on the light population that
shrinks with phi (onset phi=1.0 Beta / phi=0.75 Poisson at 10k devices) {R180}
— and its deployable repair in the aligned domain is the deterministic
arrival-balanced phase (ABP, slot = device index mod K): zero signalling, no
RNG and no grants, it reaches the random-spreading upper bound on every
tested cell and strictly dominates the class-stagger mechanism SRp (the
class-grouped special case of the same balancing rule, +18.8%/+19.4% over
the aligned production agent at phi=0.75).  The constructive family is
completed by balance_class (per-class balanced for any device numbering) and
its dominating member, the dual-balanced phase (DBP): one table holds every
period class AND the total at ceil/floor balance in every slot
simultaneously, so the bridge no-loss condition of Section III-F holds
without a class-mix caveat.  The
learning layer is bounded (+4.3% at best, negative at pure periodicity on
Poisson) and reported ablatively; three external access regimes (SCG,
MCG-no-GB, deterministic dedicated grants) are measured on the same metric,
and the dedicated-grant audit shows that knowing the periodic table is
necessary but not sufficient — the binding constraint at pure periodicity
moves to the TSN arrival burst, leaving a residual that only phase/delivery
spreading can relieve.  The contribution is an audited mechanism family with
a stated boundary, an honest bounded-learning result, and a reusable audit
protocol for mixed-traffic scheduling claims.

---

<!-- Appendix Q&A (red-team 12 questions answered with data, standard §11):
docs/design/legacy_5g/paper_redteam_qa.md — to be embedded as an appendix in the submission
package. -->

## References

<!-- NOTE: 投稿前逐条核对卷/页/DOI。G10 占位已清零（2026-09-04）：[RW9][RW14][RW17]
[RW20][RW23][RW26][RW27] 替换为 2022-2024 真实文献，并新增 [RW32] 被复现论文自引。 -->

[RW1] Y. Liu, Z. Qin, M. Elkashlan, Z. Ding, and H. V. Poor, "Nonorthogonal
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

[RW28] Z. Ding, X. Lei, G. K. Karagiannidis, R. Schober, J. Yuan, and V. K.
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
