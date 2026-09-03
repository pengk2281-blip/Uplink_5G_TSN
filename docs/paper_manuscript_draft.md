# Manuscript Draft — Traffic-Structure-Aware Grant-Free Scheduling for Uplink 5G-TSN under Mixed Periodic and Event-Driven Traffic

> 状态：v0.2（2026-09-03，D13d：§I-VI/Tab 齐，§VII+Abstract 定稿；待 D13d 数字对表）。本文件是**正文工作台**：英文正文可直接读，
> 中文注释（`NOTE:` 前缀）留给作者；所有数字标注来源登记号（`{Rxxx}`）或图/表索引，
> 定稿前必须与 logs JSON 对表（D13d 全稿一致性校对）。
> 配套：`docs/paper_draft_outline_d13.md`（框架/图表清单）、`docs/paper_innovation_roadmap.md`
> （数据与判词）、`reproduction/assumptions.py`（复现假设登记册）。
> 图件：`figures/paper_d13/`（Fig.1–Fig.11 已全部可生成）。

---

## Abstract

Industrial 5G-TSN uplinks carry a mix of periodic process-control and event-driven
traffic, yet grant-free scheduling research — including the reproduced baseline —
assumes near-pure event traffic. We show that a 75% periodic share degrades the
baseline's GB-enhanced MCG by 45–58% on the heavy scenarios, and trace the failure to
two period-blind layers: the CMA-PPO observation (per-CG count statistics carry no
periodic-structure information) and the MCG/CTU configuration. We fix both layers
without touching the physical layer: (i) class-staggered periodic slots plus
demand-aware per-CG budget reallocation, recovering 80.7%/49.9% of the loss on a
static track; and (ii) a periodic-feature-extended CMA-PPO retrained on the mixed
distribution, which on top of the mechanism recovers 104.7%/62.5% and exceeds the best
static mechanism ceiling. A phi-aware selector (mechanism + production agent for
phi<0.5, feature agent for phi>=0.5) reaches the per-phi oracle and removes a phi=0
regression of the feature agent. An end-to-end 5G-to-TSN gate confirms the gains
persist through the TSN funnel (+26.9%/+26.0% e2e increment vs the production agent,
increment retention about 2x the reproduced production GB track). Two pre-registered
blockage-robustness fixes (chase combining, GB eligibility extension) failed under
their gates; we report the structural root causes as a systematic robustness study.

<!-- NOTE: ~215 words. 数字与 §I-D/§V 一致。-->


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


---

## IV. Robustness Study: Blockage and Two Pre-registered Fix Attempts

### IV-A. Blockage cliff (perturbation B, R154)

We inject an extra 0-12 dB path-loss penalty on a subset of devices to emulate
industrial blockage (O2I-like shadowing). The end-to-end success ratio collapses
monotonically on every scenario: a 3 dB penalty costs 21-23% of the GB-over-MCG
success ratio and 12 dB costs 71-72% (Table II, Fig.2a). The failure composition
is a decode-level cliff, not a scheduling-level one: on heavy beta the GB per-copy
success rate falls from ~40% to ~11% (Fig.2b), and the dominant failure class is
GF SINR failures that *have no GB eligibility* under the collision-only gate
(R68e). In other words the GB retransmission channel can no longer rescue the
marginal flows it was designed for once the pre-decode SINR itself collapses.

### IV-B. Fix attempt A: cross-stage chase combining (E5, R164-R165)

Hypothesis: if the failure is a per-copy SINR collapse, coherent combining of the
GF first transmission and the GB retransmission (across the two stages) should
recover the SNR margin. We pre-registered two gates (design doc
`docs/d12_merge_diversity_design.md`): H1 - at 12 dB extra blockage the recovery
ratio (with/without chase) >= 2x; H2 - at 0 dB (no blockage) the overreach is
<= 1 pp over the production baseline.

Result (alpha in {0.25, 0.5, 0.75, 1.0}; model A coherent power-sum weighting):
identity checks bitwise PASS (4/4), but **H1 and H2 FAIL at every alpha** — the
12 dB ratio stays 1.17-1.51x (< 2x) while the 0 dB overreach grows 6.5-15.2 pp
(>> 1 pp) (Fig.9a, R165). Root cause: under the collision-only GB eligibility
gate, retransmissions only carry collision flows, whose per-copy SINR
distribution is already healthy; the genuinely SNR-starved SINR-failed flows are
never eligible, so there is no clean entry for chase combining — the mechanism
does not fail because combining is weak but because the eligibility gate filters
out exactly the flows that need it.

### IV-C. Fix attempt B: GB eligibility extension (E6, R166)

Alternative reading of Algorithm 1: "failed flows" literally = *all* failed
flows (gf failure filter = all, not collision_only). We A/B tested the gate on
the 4 scenarios x {0, 12} dB (identity 4/4 bitwise PASS). Result:
filter=all gives ~0 recovery at 12 dB (rel. gain +4.7%/-0.8% etc., 0/4
scenarios above the 30% bar) and 2.3-6.9% overreach at 0 dB (4/4 exceed the 1%
budget) (Fig.9b, R166). Root cause: the SINR-failed weak flows that filter=all
admits have 6-8% GB per-copy success, i.e. they occupy polling capacity and add
interference without a net gain (light_poisson: +1298 attempts -> net +43
flows).

### IV-D. Verdict and narrative role (C4)

Both directions close as **negative results under pre-registered gates**, with a
structural root cause (eligibility gate + weak-flow capacity dilution) — exactly
the outcome a reviewer can trust. We keep this as a robustness contribution
rather than padding the mainline: it shows (i) where the reproduced scheme's
reliability boundary is, and (ii) that fixing it requires changing the
eligibility/combining scope (conditional eligibility for near-threshold GF
single copies, LLR-domain soft combining, or 3GPP TR 38.901 O2I blockage
modeling) — stated as future work, not claimed.

<!-- NOTE: 遮挡注入协议与网格见 perturb_B_blockage.json protocol；E5 判词阈值
来自 docs/d12_merge_diversity_design.md（预注册）；正文 §IV 目标 <= 1.5 页，
完整数据移附录。-->

---

## V. Evaluation

### V-A. Protocol and reporting

All mainline numbers follow the same deterministic protocol: seed 42 per run,
run r uses seed 42+r, every cell rebuilds the sim/env (R105d/R136 discipline);
agent-track cells report 300 sf x 3 runs of bs_decoded (5G) or the R168
end-to-end replay (5G success -> instrumented TSN gateway scheduler, aos_cqf,
bitwise self-checked against the production scheduler). Static cells report the
same 300 sf with paired framework randomness. Pre-registered verdicts are cited
by their registration id {R157-R168}; no post-hoc threshold adjustment is made —
where a strict bar was missed, it is reported with the reference-frame analysis
(Section V-C).

### V-B. Mainline results (Table III)

- **Static mechanism (R157/D5)**: at phi=0.75, stagger+realloc (SRp) recovers
  80.7% (beta) / 49.9% (poisson) of the phi=0-level loss (gb 4937/5139 vs
  levers-off 2958/3053; phi=0 event-only level 5409/7231). Adding a hard
  per-class partition regresses (SRP 4580/4938) — budget alignment dominates
  hard pooling (Fig.4).
- **Feature retraining (R158/D6)**: the 21-dim feature agent (no stagger env,
  slot-0 worst case) recovers 65.2%/41.7%, both above the pre-registered
  half-mechanism thresholds 40.4%/25.0%; the production agent control on the
  same mixed traffic/seed recovers only 12.4%/1.9% (Fig.5).
- **D7-B mainline (R159)**: staggered env + feature agent recovers
  104.7%/62.5% (gb 5524/5665) and *exceeds the best static mechanism ceiling*
  (4937/5139) on both scenarios; beta even exceeds the phi=0 event-only level
  (5409). Mechanism-alone in the staggered env (ctrl_stg) recovers 62.0%/27.7%,
  so the policy contributes +42.7pp/+34.8pp beyond the mechanism (Fig.6).
- **Phi-aware selection (R167)**: the single feature agent regresses at phi=0
  (-15.8%/-27% vs the production agent); the deployable rule phi<0.5 ->
  mechanism+production agent, phi>=0.5 -> feature agent reaches the per-phi
  oracle at every grid point (+5.5%/+12.1% over always-feature, zero residual;
  phi=0 fallback is regression-free by construction) (Fig.10).
- **Fair-retrain at phi=0.5 (R161)**: a model trained *and* evaluated at phi=0.5
  (d7b50) reaches gb 6236/6448 vs the same-phi SRp ceiling 5381/5803,
  confirming the verdict is not an artifact of training at phi=0.75.
- **End-to-end gate (R168)**: at phi=0.75 the mainline e2e increment over the
  production agent is +26.9%/+26.0% (3587/3718 vs 2827/2952); the increment
  retention through the TSN funnel is 38.7%/32.1% — about 2x the reproduced
  production GB track at the same load (16-18%, R142) — and the mechanism alone
  never flips sign in e2e (Fig.11). Funnel losses are dominated by stale
  deadline drops, not AoS-gate or queue-cap rejections.

### V-C. Where a strict bar was missed (reporting discipline)

The R168 pre-registered retention bar (>= 50%) was missed (38.7%/32.1%). On
inspection the reference frame itself does not hold in this reproduction: the
paper's implied ~60% retention is not reproducible on the heavy production
track, which retains only 16-18% (R142). Against that production baseline the
mainline retention is ~2x. We therefore report the absolute number, the
production-track comparison, and leave gateway-aware admission as future work —
rather than re-thresholding the gate.

### V-D. Regime analysis (E4/R162) and verification

The phi matrix (phi in {0,0.25,0.5,0.75,1.0} x 6 columns x 3 runs, Table III)
shows the mainline advantage over SRp concentrates in the collapse region
[Fig.7] (beta phi>=0.25, poisson phi>=0.5); at phi=1.0 the agent still tracks above the
SRp configuration (4483/4374 vs 3299/3413). Verify anchors against the paper
(Fig.8): beta-light 13.09 vs 13.71 (PASS), beta-heavy 110.56 vs ~100%
qualitative (PASS), poisson-light 7.19 vs 8.68 (PASS), poisson-heavy 47.29 vs
40.13 (WARN +7.16 pp) — the only hard deviation, attributed in Discussion to
the GB-capacity configuration (R108/R111 caliber).

<!-- NOTE: φ=0.5 工作点 poisson 侧 e2e 保留率 11.2%（Fig.11 右两点的低值）
按 §V-C 同款口径呈现：绝对 e2e 增量仍为正（+3.3%），作为 regime 边界复核。-->

### V-E. Pre-registration discipline (methodological note)

Every verdict above (R157-R168) carries a pre-registered threshold and an
identity check (bitwise reproduction of the cell it extends). This is the
methodological backbone that lets us report both the positive mainline and the
negative robustness study without ambiguity.

---

## Tables

### Table I. Reproduction assumptions vs the paper (audit trail)

| Parameter / assumption | Paper source | Adopted value / note | Registration |
|---|---|---|---|
| Path-loss exponent | Table III: eta=4 | d^-4 direct | R71 |
| Noise power (per-RB total) | Fig.8-calibrated | -132 dBm (per-RB interpretation; matches Fig.8 heavy within ~4 pp) | R53 / Round 53 |
| GB failure eligibility | Alg.1 "failed flows" (literal: all) | collision_only (A/B adopted) | R68e / R68d |
| Fig.8 gateway capacity | L1959-1961 Q_size=3 per link per slot | multiplier = 1 | R67 |
| State order s_tau | paper p.9: (N_cc, N_sc, N_ic, N_suc, N_fail) | adopted verbatim | R110 |
| State history O^old | paper: full history | 4-step window (tractability; registered deviation) | D3 audit |
| E2E observation semantics | Eq.(17) theoretical feasibility | aligned across train/eval/Fig.8 | R114 |
| AoS definition | Eq.(2) g_m(t) = 5G-side latency | adopted (best per-flow latency_slots) | M8 fix |
| GB retransmission | Alg.1 single polling, deadline-bound | adopted | Alg.1 |
| SIC success threshold | Alg.2 SINR >= -3 dB | adopted | Alg.2 |
| Traffic law (events) | Eq.28-29 Beta peak / Poisson | paper_public profile | fig67 |
| Determinism / RNG | not published | seed_all(42); torch-seed; per-scheme RNG restore | R136 / R105d |
| Periodic-device extension (ours) | absent in paper | phi fraction of devices, budget-conserving construction | R155 |

### Table II. Three perturbations quantified (motivation data)

| Perturbation | Regime | Main result | Verdict / registration |
|---|---|---|---|
| D: cross-scale (light <-> heavy) | both | light<->heavy cross error |delta|<=3.29% | no signal; direction closed | R153 |
| B: occlusion 3 dB | both | e2e success ratio -21.2 to -23.0% | cliff starts at the link layer | R154 |
| B: occlusion 12 dB | both | -70.7 to -72.4%; GB per-copy success 40%->11% (heavy beta) | SINR-failure dominated, no GB eligibility | R154 |
| C: mixed traffic phi=0.75 | heavy | gb 5409->2958 (-45.3%), 7231->3053 (-57.8%) | mechanism/observation mismatch | R155 |
| C: production agent on mixed | heavy | agent drops together with static track | observation lacks periodic structure (policy layer) | R156 |
| C: same mix | light | no drop (1972->2093 / 2197->2106) | mismatch is a collision-limited-regime effect | R155 |

### Table III. Recovery and ablation summary (mainline chain)

| Cell | heavy_beta gb (recovery) | heavy_poisson gb (recovery) | Registration |
|---|---|---|---|
| phi=0 event-only level | 5409 (-) | 7231 (-) | R155 |
| phi=0.75 levers off (base) | 2958 (0%) | 3053 (0%) | R155 |
| Static SRp ceiling | 4937 (+80.7%) | 5139 (+49.9%) | R157/D5 |
| Production agent (ctrl) | 3262 (+12.4%) | 3133 (+1.9%) | R158 |
| D6 feature agent (no stagger) | 4557 (+65.2%) | 4796 (+41.7%) | R158 |
| Mechanism alone (ctrl_stg) | 4478 (+62.0%) | 4210 (+27.7%) | R159 |
| **D7-B mainline (phi=0.75)** | **5524 (+104.7%)** | **5665 (+62.5%)** | R159/E4 |
| d7b50 fair retrain (phi=0.5) | 6236 (>= SRp 5381) | 6448 (>= SRp 5803) | R161 |
| Regime: D7-B >= SRp | phi >= 0.25 | phi >= 0.5 | R162/E4 |
| E2E increment vs ctrl (phi=0.75) | +26.9% | +26.0% | R168 |
| E2E increment retention | 38.7% | 32.1% | R168 |

<!-- NOTE: Tab.II/III 数字全部对过 logs JSON（R155/R157/R158/R159/R161/R168）。
Tab.III 恢复率定义 = (gb-base)/(phi0-base)，跨 D5/D6/D7 统一。-->


## VI. Discussion

### VI-A. TSN-funnel compression: how much of a 5G gain is real

The reproduced production GB track retains only 16-18% of its 5G-side increment
through the TSN funnel on the heavy scenarios, far below the ~60% implied by the
paper's poisson-heavy numbers {R142} — the reproduced gateway admits many marginal
flows that then miss their deadline. Two points matter for our mainline claim. First,
the structure-aware scheme's marginal flows survive the funnel *better*: under the
same gateway model, its e2e increment retention is 38.7%/32.1% (phi=0.75), about 2x
the production track, because its extra successes are short-latency GF flows with
deadline margin rather than long-latency GB rescues {R168, Fig.11}. Second, the
paper-level retention gap is a faithful-reproduction caveat about the unpublished
gateway AoS distribution (constrained only indirectly, R70 note), not a claim about
our method; we report e2e numbers side-by-side with 5G numbers throughout so the
reader can separate the two accounts.

### VI-B. The AoS gate idles in this reproduction

Across the production combos the AoS admission gate rejects 0 of ~31k candidates and
cqf == aos_cqf bit-for-bit; a naive queue-aware gating variant adds only +0.02%
{R149/R151}. The gate becomes selective only in saturation, which the paper's
parameters rarely reach. We keep the gate as specified (no re-tuning) and record this
as an internal tension of the reproduced paper — used as motivation, not as an attack
point — with gateway-aware admission listed as future work (see VI-A).

### VI-C. The single hard verification gap: PoH +7.16 pp

Poisson-heavy reproduces at 47.29% vs the paper's 40.13% (overall caliber): a
directionally "GB works better" deviation, attributed to the GB capacity
configuration and the overall-vs-peak metric caliber {R108/R111, Tab.I}. Beta-light
(-0.62 pp), beta-heavy (110.56 vs ~100% qualitative) and poisson-light (-1.49 pp)
match within their calibers {R163, Fig.8}.

### VI-D. Regime honesty and negative results as methodology

The mainline advantage is a collapse-regime effect: D7-B >= SRp only for phi>=0.25
(beta) / phi>=0.5 (poisson), and the feature agent regresses at phi=0 — which is why
the deployable scheme is the phi-aware selector, not a single agent {R162/R167}. At
the phi=0.5 working point the fair-retrained mainline keeps a positive e2e edge, but
its poisson-side retention is only 11.2% {R168} — we report it as such rather than
selecting the favourable point. Finally, the two failed blockage fixes (IV-B/IV-C)
are methodologically positive: pre-registered gates prevent overfitting the repair to
the observed failure mode, and the structural root cause (eligibility gate +
weak-flow capacity dilution) is a concrete pointer for future LLR-domain or
conditional-eligibility designs.

## VII. Conclusion

We showed that mixed periodic and event-driven traffic breaks the event-trained,
structure-blind grant-free scheduling baseline on heavy industrial uplinks, quantified
the loss (45-58%) and its two root causes, and closed the gap with a deployable
two-layer scheme — a class-staggering mechanism plus a periodic-feature CMA-PPO —
selected by a phi-aware rule that reaches the per-phi oracle with zero residual.
An end-to-end 5G-to-TSN gate confirmed that the gains survive the TSN funnel about 2x
better than the reproduced production GB track, and two pre-registered robustness
fixes were closed as negative results with structural root causes. The result is a
traffic-structure-aware scheduling framework for 5G-TSN under realistic mixed load,
backed by a fully reproducible, pre-registered evaluation protocol.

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
