# Manuscript Draft — Traffic-Structure-Aware Grant-Free Scheduling for Uplink 5G-TSN under Mixed Periodic and Event-Driven Traffic

> 状态：v0.1（2026-09-03，D13b 开始）。本文件是**正文工作台**：英文正文可直接读，
> 中文注释（`NOTE:` 前缀）留给作者；所有数字标注来源登记号（`{Rxxx}`）或图/表索引，
> 定稿前必须与 logs JSON 对表（D13d 全稿一致性校对）。
> 配套：`docs/paper_draft_outline_d13.md`（框架/图表清单）、`docs/paper_innovation_roadmap.md`
> （数据与判词）、`reproduction/assumptions.py`（复现假设登记册）。
> 图件：`figures/paper_d13/`（Fig.1–Fig.11 已全部可生成）。

---

## Abstract（草稿，定稿后压缩）

Mixed periodic and event-driven traffic is a realistic load for industrial uplink
5G-TSN, yet the grant-free scheduling literature — including the reproduced baseline —
assumes (near-)pure event traffic. We show that a periodic/event mix degrades the
baseline end-to-end successful flows by up to 45–58% at a 75% periodic share, and trace
the root cause to two mismatches: the observation fed to the reinforcement-learning
scheduler carries no periodic-structure information, and the MCG/CTU configuration is
period-blind. We introduce a two-layer, traffic-structure-aware fix: (i) a
flow-generator-level class-staggering mechanism that separates periodic classes onto
distinct subframe slots (recovering 80.7%/49.9% of the loss on heavy beta/poisson
scenarios at fixed budget), and (ii) a periodic-feature-extended CMA-PPO (a per-CG
expected-periodic-arrival feature appended to the 20-dim state) retrained on the mixed
distribution. On top of the mechanism, the feature policy recovers 104.7%/62.5% of the
loss and exceeds the best static mechanism ceiling. A phi-aware selector (mechanism +
production agent for phi<0.5, feature agent for phi>=0.5) reaches the per-phi oracle at
every grid point, closing a phi=0 regression of the feature agent. An end-to-end gate
(5G success -> TSN gateway scheduling) confirms that the mainline gains persist
through the TSN funnel (+26.9%/+26.0% e2e increment vs the production agent), with an
increment-retention rate 2x that of the reproduced production GB track. We also report
two pre-registered negative results (blockage-robust chase combining and GB eligibility
extension) with structural root causes, as a systematic robustness study.

<!-- NOTE: 负结果在 Abstract 只点一句，正文 §IV 展开。-->

---

## I. Introduction

### I-A. Background

Industrial time-sensitive networking (TSN) over 5G uplink targets deterministic
delivery of control traffic (emergency stop, closed-loop control, level alarms) [paper
refs]. Grant-free (GF) NOMA with multi-access and GB-enhanced retransmission is a
promising uplink access scheme because it avoids scheduling request latency and
supports dense device populations [paper]. The reproduced baseline system couples the
5G GF-NOMA uplink with a TSN bridge carrying the decoded flows, with end-to-end
success defined as 5G decode within deadline plus TSN forwarding within deadline
[Fig.8 semantics, {R142}].

### I-B. Gap

Real industrial cells mix **periodic** process-control streams with **event-driven**
alarms. In the reproduced baseline — and, per our audit, in the paper's evaluation —
traffic is treated as (near-)pure event traffic: no periodic stream structure is
modeled, scheduled, or exposed to the scheduler. We show this assumption is not
harmless:

- **Perturbation B (blockage)** and **D (scale)** are robustness checks; perturbation
  **C (mixed traffic)** is the mechanism-level failure: with a 75% periodic share the
  baseline's GB-enhanced MCG loses 45.3% (heavy beta) and 57.8% (heavy poisson) of its
  event-traffic performance [Fig.1(b), Fig.3; {R155}], and the production CMA-PPO agent
  trained on event traffic drops together with the static track [Fig.3; {R156}].

### I-C. Why it happens (root cause)

Two structure-blindness layers {R156 attribution}:
1. **Observation layer**: the per-CG state is a 5-dim count statistic over the last 4
   subframes (collision/singleton/idle/success/failed CTUs and flows). A periodic burst
   concentrated on the slot-0 CG is indistinguishable from an event burst at high load,
   and the training distribution never contained the pattern;
2. **Configuration layer**: the reserved MCG/CTU configuration is period-blind — no
   staggering of periodic classes across subframes, no demand-driven per-CG budget.

The load-scale perturbation (devices x2) shows no cliff {R153}; the blockage
perturbation (12 dB extra path loss) collapses the chain by ~71–72% {R154} and is
treated as a robustness study (§IV), not the main story. Fig.1 summarizes the three
perturbations [Fig.1].

### I-D. Idea and contributions

We keep the paper's physical layer untouched and change only what the scheduler sees
and how periodic traffic is placed:

- **C2 mechanism**: class-staggered periodic slots (ES/CL/LA -> subframe slots 0/1/2)
  plus demand-aware per-CG reallocated GF CTU budget (stagger+realloc = "SRp" lever);
  static track recovers 80.7%/49.9% of the loss {R157/D5, Fig.4};
- **C3 algorithm**: a 21-dim observation (20-dim counts + 1 periodic-schedule feature =
  expected periodic arrivals on this agent's CG at the subframe to act on) and a
  retrained CMA-PPO on the mixed distribution. D6 recovers 65.2%/41.7%
  (production agent control: 12.4%/1.9%) {R158, Fig.5}; D7-B (staggered env + feature
  agent) recovers 104.7%/62.5% and exceeds the static SRp ceiling
  {R159, Fig.6}; a **phi-aware selector** (phi<0.5: mechanism+production agent;
  phi>=0.5: feature agent) reaches the per-phi oracle and removes a phi=0 regression of
  the single feature agent {R167, Fig.10};
- **E2E gate**: the mainline verdicts hold under 5G->TSN end-to-end accounting, with
  e2e increment retention ~2x the reproduced production GB track {R168, Fig.11};
- **C1/C4**: first systematic quantification of the mixed-traffic mismatch (C1) and two
  pre-registered negative robustness fixes with structural root causes (C4, §IV).

<!-- NOTE: 贡献编号与 outline §1 的 C1–C4 对齐；Abstract 顺序同。-->

---

## II. System Model

### II-A. Network and traffic

We adopt the reproduced system model and its published assumptions (see
`reproduction/assumptions.py` for the registered audit trail): N devices in a cell
upload to a base station over GF-NOMA; successful 5G flows enter a TSN bridge and are
forwarded under CQF with a gateway AoS admission gate (paper Algorithm 3). The
end-to-end deadline is per flow type (ES 1 ms / CL 2 ms / LA 10 ms class, matching the
paper's flow set).

- Baseline traffic: Beta or Poisson inter-arrival for event streams {paper_public
  profile}.
- **Mixed traffic extension (this paper)**: a fraction phi of devices generates
  *periodic* flows with class periods (ES/CL/LA -> period 1/2/5 subframes), and the
  remaining 1-phi fraction generates event flows (same Beta/Poisson laws). phi in
  [0,1]; phi=0 recovers the event-only baseline exactly (identity checked bitwise
  {R155}).
- Occlusion perturbation: an extra 0-12 dB path-loss penalty on a subset of devices
  (§IV) {R154}.

### II-B. 5G uplink and GB-enhanced MCG-GF-NOMA

We keep the paper's decode pipeline: SIC decoding of collided GF transmissions,
collision-only GB eligibility (registered deviation {R68e}), repetition-based GB
retransmission, and the paper's path-loss exponent (eta=4) and noise floor
({R71}/{R53}; see assumptions table Tab.I). End-to-end observation semantics follow
the paper's Eq.(17) counting and the R114 alignment {R114}.

### II-C. TSN bridge model

Gateway egress capacity = paper-literal switch queue size (Q_size, mult=1 {R67});
AoS = 5G-side latency of the flow (paper Eq.2/Algorithm 3). Flows that miss the CQF
deadline are dropped (stale); the gateway drops (cap) and AoS gate account for the
remaining funnel losses. In this reproduction cqf and aos_cqf give identical success on
all production combos {R142}; we report aos_cqf numbers and note the AoS gate is
selective only in saturated regimes (see Discussion {R149/R151}).

### II-D. Success metric and eval protocol

- 5G-side metric: number of flows successfully decoded (bs_decoded), the paper's
  reward basis.
- E2E metric: 5G-decoded flows that also pass the TSN gateway scheduler (R168 gate
  reuses the instrumented scheduler, self-checked bitwise against the production one
  {R168}).
- Deterministic training/eval protocol: seed_all(42) per run, run r uses seed 42+r,
  evaluation-only env rebuild per run {R136 discipline, R105d RNG isolation}.

---

## III. Problem, Approach, and Mechanism

### III-A. Problem statement

With mixed traffic, find the per-subframe GF CTU budget and periodic-slot placement
that maximize the end-to-end successful flows within the paper's fixed physical-layer
budget. We decompose the problem into a mechanism layer (where periodic classes are
placed and how the reserved budget is split) and a policy layer (which per-CG N_CTU
actions the CMA-PPO agent takes per subframe).

### III-B. Mechanism: class-staggered periodic placement + realloc (C2)

Key design constraints (from factor probes {R157}):
- **stagger** is a flow-generator-level lever: it moves the periodic generation of
  class c to slot s_c (ES/CL/LA -> 0/1/2), so bursts no longer collapse on one CG and
  the GF channel sees separated periodic arrivals. It never conflicts with the CMA-PPO
  N_CTU action space {R159}.
- **realloc** distributes the fixed 64-CTU GF budget per CG by realised demand
  (sum=64). On the agent track the policy already implements dynamic realloc through
  its per-subframe N_CTU actions; static realloc is a *static-track* lever only
  {R159}.
- **partition** (per-class reserved CTU pool) is negative after budget alignment
  (SRP 66.2%/45.1% < SRp 80.7%/49.9%) — reported for factor completeness, not
  recommended {R157, Fig.4}.

Static-track result (2^3 factor scan, phi=0.75): levers-off gb = 2958/3053 (the R155
mixed-traffic baseline); stagger+realloc (SRp) = 4937/5139, recovering 80.7%/49.9% of
the phi=0-level loss. SRP (stagger+realloc+partition) regresses to 4580/4938 —
partition harms. [Fig.4]

### III-C. Algorithm: periodic-feature CMA-PPO (C3)

Observation change (isolated, consumes no RNG — bit-identical traffic with the
no-feature control {R158}): append one scalar per agent = expected periodic arrivals on
that agent's CG at the subframe about to be acted on (the schedule is deterministic and
known, exactly as the TSN gating knows its periodic streams). State: 20-dim (5 count
stats x 4 history, paper order {R110}) + 1 feature = 21. Retrain protocol:
300 episodes x 1000 sf, seed 42, reward = paper e2e-deadline count during training
{eval uses bs_decoded}. Control: production R136 agent evaluated on the same mixed
traffic/seed stays near its event-traffic recovery (12.4%/1.9%) — validating the env
harness before trusting feature-agent gains.

Results (phi=0.75): D6 feature agent (no stagger env) recovers 65.2%/41.7% vs the
half-mechanism threshold 40.4%/25.0% — training story confirmed on both scenarios
{R158, Fig.5}. D7-B (staggered env + feature agent) recovers 104.7%/62.5%, i.e. gb
5524/5665 exceeding the static SRp ceiling (4937/5139) and (beta) even the phi=0
event-traffic level (5409) {R159, Fig.6}. Mechanism alone in a staggered env (ctrl_stg)
recovers 62.0%/27.7%; the feature policy adds +42.7pp/+34.8pp over mechanism-alone —
the policy layer contributes beyond the mechanism {R159}.

### III-D. Phi-aware adaptive selection (final scheme)

The single feature agent regresses at phi=0 (pure event traffic): 4907/5682 vs
production agent 5830/7789 (-15.8%/-27%) — its retraining distribution did not cover
the event-only regime {R167}. The deployable rule closes the loop without new training:

- phi < 0.5: use the mechanism + production agent (ctrl_stg). At phi=0, ctrl_stg ==
  ctrl by construction (stagger has no periodic stream to act on), so the fallback is
  regression-free;
- phi >= 0.5: use the D7-B feature agent.

Across the phi grid, the rule reaches the per-phi oracle {max(ctrl, ctrl_stg, d7b)} on
both scenarios with zero residual (+5.5%/+12.1% over always-d7b) {R167, Fig.10}. A
fair-retraining variant trained and evaluated at phi=0.5 (d7b50) also beats the SRp
ceiling at that phi {R161}, used as the phi=0.5 working point in Fig.11.

### III-E. End-to-end gate (R168) — why 5G gains are not a simulation artefact

The mainline verdicts above are 5G-side. Since stagger moves flow arrival times at the
TSN gateway, we verify the end-to-end accounting: 5G-decoded flows are converted to
TSN arrivals and replayed through the instrumented gateway scheduler (self-checked
bitwise against production; mult=1; aos_cqf) {R168, Fig.11}:

- phi=0.75: mainline e2e increment vs production agent = +26.9%/+26.0%
  (3587/3718 vs 2827/2952), statistically clean over 3 runs (5G anchors bitwise
  reproduce the E4 matrix);
- increment retention (e2e inc / 5G inc) = 38.7%/32.1%, about 2x the reproduced
  production GB track at the same load (16-18% {R142});
- mechanism-alone (ctrl_stg vs ctrl) never flips sign in e2e (retention 25-55%);
- phi=0 fallback and the phi=0.5 fair-retrained mainline also hold in e2e.

The funnel is dominated by stale drops (deadline misses at the gateway), not by the
AoS gate or queue caps: mainline adds ~1900 flows/300sf over the production agent and
the gateway drops the marginal long-latency subset. This is the entry point for
gateway-aware joint scheduling (Discussion).

<!-- NOTE: φ=0.5 工作点的 e2e 增量保留率在 poisson 侧只有 11.2%（fair-retrain 模型），
正文必须如实呈现：绝对 e2e 增量仍为正（+3.3%），但低于 φ=0.75；这是 Fig.11(b) 右侧
两点的现状，写作口径：主工作点取 φ=0.75；φ=0.5 作为 regime 边界的公平性复核。-->

---

## IV. Robustness Study（负结果，骨架先行 — 详细数据待 D13c 填）

- Blockage cliff {R154}: 12 dB extra path loss collapses GB-over-MCG e2e gain
  ~71-72% across scenarios; GB per-copy success drops 40%->11% on heavy beta while the
  bulk of failures are GF SINR failures without GB eligibility {Fig.2}.
- Fix A (chase combining, E5): pre-registered H1 (12 dB recovery ratio >= 2x) and H2
  (0 dB overreach <= 1 pp) both FAIL for every alpha in [0.25, 1.0]; root cause:
  collision-only eligibility leaves no clean entry for cross-copy combining {R165,
  Fig.9a}.
- Fix B (GB eligibility extension, E6/R166): filter=all overreach 2.3-6.9% at 0 dB and
  ~0 recovery at 12 dB; SINR-failed weak flows consume capacity without net gains
  {R166, Fig.9b}.
- Verdict: both directions closed as negative results with structural root cause;
  future work: conditional eligibility, LLR-domain soft combining, 3GPP TR 38.901 O2I
  blockage modeling.

---

## V. Evaluation（骨架 — D13c 填表）

Planned figures/tables and their data sources are indexed in
`docs/paper_draft_outline_d13.md` §4 (Fig.1-11, Tab.I-III). Verify anchors:
beta-light 13.09 (paper 13.71), beta-heavy 110.56 (>100 qualitative), poisson-light
7.19 (8.68), poisson-heavy 47.29 vs 40.13 — the single hard WARN (+7.16 pp) is
attributed in Discussion {R163}.

---

## VI. Discussion（骨架）

- TSN-funnel compression: 5G-side GB gains retain only 16-18% on the reproduced heavy
  production track vs ~60% implied by the paper; the structure-aware mainline raises
  retention to 32-39%. We attribute the paper-level gap to gateway AoS/queue modeling
  ({R142}; gateway AoS distribution is unpublished and constrained only indirectly,
  R70 note) — a faithful-reproduction caveat, not a claim about the mainline.
- AoS gate idles in this reproduction (0/31k rejections; naive queue-aware gating
  +0.02% {R149/R151}): the gate only becomes selective in saturation; joint
  gateway-aware admission is future work.
- PoH +7.16 pp over paper: overall-vs-peak caliber and GB capacity configuration
  ({R108/R111}, Tab.I).
- Negative robustness results (C4) as methodologically positive: pre-registered gates
  prevent overfitting the fix to the failure mode.

---

## VII. Conclusion（占位 — D13d 写）

<!-- NOTE: 3-5 句，从 §I-D 贡献倒推。-->

---

## 附录 A：本稿引用登记号速查（写作/校对用，勿删）

| 登记号 | 内容 | 数据文件 |
|---|---|---|
| R110 | 观测顺序论文对齐（cc,sc,ic,suc,fail） | assumptions.py |
| R114 | e2e 观测覆盖统一（训练/评估三条路径） | simulation_v4 |
| R136 | 生产 agent（事件流重训）确定性纪律 | models/cmappo_* |
| R142 | Fig.8 heavy e2e GB 增量压缩分解（生产轨保留 16-18%） | logs/r142_*.json |
| R153 | 跨规模扰动无信号 | results/perturb_D_cross_*.pkl |
| R154 | 遮挡扰动（12 dB 悬崖 ~71-72%） | logs/perturb_B_blockage.json |
| R155/R156 | 混合流失配 static/agent | logs/perturb_C_*.json |
| R157/D5 | 机制 2^3 因子扫描，SRp 80.7%/49.9% | logs/perturb_D5_period_reservation.json |
| R158/D6 | 特征 agent 重训恢复 65.2%/41.7% | logs/perturb_D6_mixed_retrain.json |
| R159/D7 | D7-B 叠加 +104.7%/+62.5% 超 SRp | logs/perturb_D7_mech_policy_combo.json + E4 |
| R161 | φ=0.5 公平重训（d7b50） | logs/perturb_E4_fair_retrain_phi50.json |
| R162/E4 | φ 全矩阵 regime 边界 | logs/perturb_E4_phi_matrix.json |
| R163/E6 | verify 锚点（3 PASS + PoH WARN） | logs/perturb_E6_verify_anchors.json |
| R165/R166 | chase α 无解 / 资格扩展双 FAIL | logs/perturb_E5_*.json |
| R167 | φ 感知自适应选择（oracle 闭合） | logs/d13_adaptive_oracle.json |
| R168 | 主线 5G→TSN e2e 门 | logs/d13_e2e_agent_gate.json |
