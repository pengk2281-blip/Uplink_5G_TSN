> [!WARNING]
> **SUPERSEDED PRE-`v5.1` BLUEPRINT (OLD `OARC-v3` FRONTEND — DO NOT MIX WITH `v5.1` NUMBERS!)**
> 本蓝图撰写于旧前端 `P1/P2` 阶段，混含 `P1 DEV` 与旧版 `P2 CERT14` 数值、旧 `3.26 KB` 权重口径及旧版跨版本消融引用。待统一跨层版本 `v5.1 (OARC-v4)` 最终冻结单一正式数据源后，须以唯一冻结数据源重写投稿蓝图与正文，**严禁将本文件数字与 `v5.1` 结果混用**。最新理论、复杂度、文献边界与口径修正见 [`P0_HYGIENE_THEORY_AND_ERRATA_20261130.md`](P0_HYGIENE_THEORY_AND_ERRATA_20261130.md)。

# IEEE GLOBECOM 2027 6-Page Conference Paper Blueprint (Mainline B — Final P0 Convergence)

> **Status**: Finalized Pre-Confirmation Storyline & Exact Evidence Mapping (`2026-11-30`).  
> **Primary Spine (Mainline B)**: **Virtual-Queue-Guided Training–Deployment Decoupled Safe Reinforcement Learning for Mixed-Flow Industrial NR–TSN Uplink Scheduling** (`AsymCredit-CPPO + OARC-DynV + Lex-BBF`).  
> **Title & Scoping Constraint**: Retain **"6G-TSN"** and **"Virtual-Queue-Guided RL"** in the aligned Master's thesis title per [`THESIS_GOALS.md`](../THESIS_GOALS.md#L15-L29), while opening Section II with an explicit 1-sentence scoping statement clarifying that this is a **5G-Advanced / 6G-envisioned discrete-time NR–TSN scheduling abstraction** (not full Rel-20 PHY standardization or hardware testbed validation).

---

## 1. Locked Titles & Clean Scientific Framing (Zero Internal Version History!)

- **Aligned Chinese Master's Thesis Title**: 《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》
- **IEEE GLOBECOM 2027 Conference Title**:  
  ***Virtual-Queue-Guided Decoupled Safe Reinforcement Learning for Mixed-Flow Industrial 6G-TSN Uplink Scheduling***
- **Strict Manuscript Hygiene Rules**:
  - **NEVER** mention internal lineage (`v4`, `v4.5`, `v4.6`, `CERT1..13`, `P1-1..P1-4`) or promotional adjectives in the manuscript.
  - **NEVER** report finite-sample zero-violation outcomes as "guarantees" or "zero slips guaranteed"; always state *"no protected SLA violations observed across $N$ evaluated rollouts"*.
  - **NEVER** report `d_z` or raw bootstrap floor `"p < 2.5e-4"` alone; always report **mean difference + 95% episode-clustered paired bootstrap CI + within-family Holm-Bonferroni significance (`FWER <= 0.05`)**.

### Canonical Method Roster (Pure Scientific Roles)

| Manuscript Name | Internal Code / Bundle | Scientific Role in Paper |
|---|---|---|
| **Proposed (`VQ-CPPO + OARC-DynV`, `r = 5 / r = 3`)** | `AsymCredit_CPPO` (`p1_b1_trained_bundle.json`) | Clean, zero-staleness decoupled Safe-RL backbone (`Exact grant_batch` async rewards + `K = 3` periodic miss cost, `225` params / `3.26 KB`) + orthogonal risk control (`OARC-DynV + Lex-BBF`) |
| **High-Robustness Pareto Variant (`VQ-CPPO-RD`)** | `Learned_RD` (`p1_1_2_trained_bundle.json`) | Same framework with RUDDER-style `W = 4` learned return/cost decomposition (`93.0%` 3-Stress, `11.0%` nominal `r=5` override, `99.9%` barrier-free autonomy) illustrating the credit-induced Efficiency–Robustness Pareto frontier |
| **Coupled Pre-Shielded RL (`Shield-in-Loop CPPO`)** | `ShieldInLoop_r5_CPPO` (`p1_b1_trained_bundle.json`) | Alshiekh-style on-policy `Lex-BBF` pre-shielding during training (direct ablation of training–deployment decoupling; exposes *Shield Addiction*) |
| **Static-Utility Ablation (`w/o DynV`)** | `AsymCredit_Static` (`C5_STATIC_R5_CFG`) | Identical trained weights with `OARC-DynV` disabled (`V(t) ≡ V_max`), isolating risk-driven dynamic utility modulation |
| **Equal-Budget Linear Index (`Linear-Index`)** | `LinearIdx_CEM` (`40` params, `968` eps) | Non-neural priority index over the exact same `18` causal features and `OARC-DynV + Lex-BBF` frontend (answers *"Why nonlinear RL?"*) |
| **Practical Hybrid CG+EDF (`Hybrid-CG-Slack` / `Strict`)** | `Hybrid_CG_Slack_EDF` (`14`p) / `Hybrid_CG_Strict_EDF` (`10`p, `968` eps) | Industrial deployment baseline: periodic CG reservation + tuned TSN-gate-aware EDF for async flows |
| **3GPP Standard Baseline (`3GPP CG-T1 + PF`)** | `CG_Type1_PF` (`0` trained params) | Standard Rel-16/18 Configured-Grant Type-1 periodic reservation + Proportional Fair dynamic grants |
| **Additional Ablations (Compact Table / Text)** | `NoVQ` (`v4.6` / `v4`), `CEM-ES` (`225`p), `Naive-Settlement` / `UnifBack-3` | Isolates VQ efficiency/fairness lever (`+9..13 pp`), gradient vs. derivative-free search (`+5.6 pp`), and 2×2 credit decomposition |

---

## 2. Three Crisp Contributions (End of Section I — Strictly Converged!)

1. **Bounded-Utility VQ Actor + Orthogonal Risk Control Resolving the Efficiency–Robustness Dilemma (Prop. 1 & Prop. 2)**:
   - Identifies a structural trade-off in mixed-flow NR–TSN scheduling: adding Lyapunov SLA virtual queues (`VQ`) unlocks **`+9.0 to +13.1 pp`** aperiodic timely delivery by eliminating static periodic over-provisioning, but compresses stress margin relative to an unprotected `NoVQ` anchor.
   - Couples a lightweight **`225`-parameter (`3.26 KB`)** permutation-equivariant bounded-utility actor ($V_u(t)\tanh(\Delta\ell / V_u(t))$) with a zero-nominal-tax risk controller (`OARC-DynV`) and discrete-time lexicographic budget-barrier filter (`Lex-BBF`, deploy-time tunable risk knob $r \in \{2,3,4,5\}$). Formally proves bounded-utility VQ dominance (Prop. 1: **`10.85×`** threshold compression $Q_{\mathrm{dom}}(\mathrm{U0}): 5.653 \to 0.521$ under stress) and establishes `Lex-BBF`'s non-preemption & Binomial stochastic non-invariance boundary under random BLER (Prop. 2).
2. **Training–Deployment Decoupling with Clean Asymmetric Delayed-Credit Attribution**:
   - Exposes **"Shield Addiction"** in coupled pre-shielded Safe-RL (`Shield-in-Loop CPPO`): while pre-shielding during training specializes to the single nominal `5 s` `r=5` operating point (`+2.09 pp` nominal async), it collapses Lagrangian pressure ($\lambda \to 0.25$), destroys barrier-free autonomy (**`66.7%` vs. `98.7%`**, `-32.0 pp`), degrades `10 s` recovery resilience even under its own `r=5` shield (`-11.8 pp`), and breaks deploy-time knob transfer (`-9.06 pp` 3-Stress and `6×` more overrides at `r=3`).
   - Completes a 2×2 delayed-credit study showing that exact parent-grant async reward attribution (`lag <= 1`) paired with a `K = 3` periodic miss-cost window (`lag <= 2`, zero cross-cycle staleness, exact undiscounted conservation) recovers full efficiency and worst-UE fairness, while broader reward/cost smoothing (`VQ-CPPO-RD`) shifts cleanly to a conservative, low-override operating point on the same physical Pareto frontier.
3. **Comprehensive End-to-End Causal Validation Across Realistic PHY, Control-Channel, Load, and Non-BLER Regimes**:
   - Under equal `960`-episode optimization budgets on a strictly causal message-level NR–TSN simulator, outperforms 3GPP `CG-T1 + PF` (`+20.0..+21.0 pp` async), `Hybrid-CG-Strict` (`+13.1..+14.5 pp`), `Hybrid-CG-Slack` (`+4.7..+5.0 pp` async, `+12.9 pp` 3-Stress, `98.7% vs. 82.0%` barrier-free compliance), and equal-feature `Linear-Index` (`+3.8..+4.4 pp` async, `+3.4 pp` worst-UE, `+6.5 pp` 3-Stress).
   - Verifies zero-retrain transfer across **continuous SINR-margin logistic BLER + physical Chase combining + real closed-loop OLLA** (`+15.0 pp` per-UE compliance and `+16.6 pp` async over `CG-T1 + PF`; `+6.25 pp` `OARC-DynV` gain over `Static` under OLLA miscalibration), **PDCCH `4/6/8` DCI** sweeps, **5-level load curves (`0.50×–1.50×`)** with capacity references, and **two non-BLER disturbances** (async burst storms and TSCAI clock skew), with exact analytical complexity of **`7,040` (`16 UE`) / `14,080` (`32 UE`) FLOPs** in a zero-heap-allocation ISO C99 kernel.

---

## 3. TS 22.104-Aligned Traffic Semantics (Closing Reviewer Attack A4 & Erratum D3)

| Paper Class Name | Code Identifier | UEs | Period / Inter-Arrival | App Payload (IP Bytes) | Deadline | Per-Flow SLA | Standard Provenance & Scope |
|---|---|---:|---|---|---|---|---|
| **Cyclic Process Telemetry (`CPT`)** | `motion_plc` | 4 | `20 ms` periodic | `100 B` (`128 B`) | `15 ms` | `>= 98%` (tighten test: `99%`) | 3GPP TS 22.104 Table 5.2-1 *Process Automation / Cyclic Monitoring* (relaxed non-SIS availability tier; explicitly **not** `99.9999%` discrete motion control) |
| **Periodic Visual Inspection (`PVI`)** | `vision_sensor` | 4 | `40 ms` (`25 fps`) | `1000 B` (`1028 B`) | `30 ms` | `>= 90%` | Industrial camera inspection frames (multi-TB fragmented under low MCS) |
| **Aperiodic Event Telemetry (`AET`)** | `async_event` | 8 | `Uniform(20, 50) ms` (mean `35 ms`) | `{200, 400} B` | `{15, 20} ms` | Maximize timely rate & worst-UE fairness | Best-effort event-driven industrial telemetry (explicitly **not** life-safety emergency stop) |

- **Radio & TSN Timing (Exact Canonical Values — Closing D3/D4/D5/D6)**:
  - `4 GHz` InF-DH NLOS path-loss (3GPP TR 38.901) + **Gauss-Markov (`ρ = 0.85`, `σ = 4.2 dB`) correlated shadowing** (never "Gilbert-Elliott"); `30 kHz` SCS, `20 MHz` (`51 PRB/slot`), `5 ms` TDD (`DDDDDDDSUU`, `U0 = +4.0 ms`, `U1 = +4.5 ms`), Rel-19 TS 38.211 / 38.214 MCS Table 1 (`min_mcs = 5, max_mcs = 16`), default `16 CCE` = `4` DCI/batch (swept over `4 / 6 / 8` DCI = `16 / 24 / 32` CCE).
  - Co-located NW-TT IEEE 802.1Qbv TAS gate (`100 Mbps`, `5 ms` cycle, wireless slice **`[+0.10, +0.42) ms`** = `320 µs` = `4,000 B` wire/cycle): `U0` catches the current gate; `U1` misses close and waits `+4.60 ms` for the next cycle.
  - Horizons: `2 s` (`400` batches) training rollouts, `4 s` (`800` batches) validation selection, `5 s` (`1,000` batches) primary evaluation (`10 s` = `2,000` batches for `Recov28%`).

---

## 4. Strict 6-Page IEEE Double-Column Budget (`IEEEtran`)

| Section | Budget | Required Core Content | Explicit Cuts (Anti-Bloat Rule) |
|---|---:|---|---|
| **Title + Abstract** | `0.30` pg | 150 words: mixed industrial NR–TSN coupling -> VQ efficiency–robustness trade-off & Shield Addiction -> `VQ-CPPO + OARC-DynV + Lex-BBF` -> headline confirmed results | Zero version tags, zero internal protocol jargon |
| **I. Introduction** | `0.85` pg | Industrial mixed-flow uplink + TSN gate coupling -> 2 concrete gaps (VQ stress exposure; Shield Addiction in coupled Safe-RL) -> concise literature contrast (JointFlow, WISE, DeepScheduler, Lyapunov-DRL, Alshiekh shielding) -> 3 bullet contributions | Fold Related Work into 2 crisp paragraphs |
| **II. System Model & CMDP** | `0.95` pg | 1-sentence 6G-TSN scoping -> `5 ms` TDD (`U0/U1`) + 1-batch CQI/SR/BSR lag + 802.1Qbv TAS timing -> TS 22.104 traffic table (3 classes) -> CMDP formulation -> **Fig. 1** (Timing & Decoupled Architecture) | Compact notation; state `min_mcs=5` & `16 CCE` explicitly as configurable parameters |
| **III. Methodology** | `1.55` pg | **III-A**: `225`-param equivariant bounded-utility VQ actor + **Prop. 1** (dominance threshold compression `10.85×`) + clean `AsymCredit` (`grant_batch` + `K=3` cost, 3-line formula, zero staleness). **III-B**: Training–deployment decoupling (`OARC-DynV` quadratic Freedman-Bernstein + RTT + auxiliary `EMRI` integrator, compact equations; `Lex-BBF` + **Prop. 2** Binomial non-invariance bound). **III-C**: Analytical complexity (`7,040 / 14,080` FLOPs, `3.26 KB`, ISO C99 kernel) | **ONLY 2 formal Propositions** (drop old Props. 2, 3, 5 & all `1e-15` identity checks); no CPython timing claims |
| **IV. Performance Evaluation** | `1.80` pg | Setup (`10` seeds, equal `960`-ep budget, `N = 64` blind `CERT14`, Holm `FWER <= 0.05`) + **Table I** (Main comparison: Proposed `r=5/r=3`, `VQ-CPPO-RD`, `Shield-in-Loop`, `w/o DynV`, `Linear-Index`, `Hybrid-CG-Slack/Strict`, `CG-T1+PF`, including `Raw Met%` & `CBF Ovr%`) + **Fig. 2** (4-knob `r=2..5` Pareto + Shield Addiction autonomy/knob breakdown) + **Fig. 3** (5-level Load Sweep `0.50×–1.50×` + Capacity Ceiling + PDCCH `4/6/8` DCI) + **Table II / Fig. 4** (Continuous SINR-BLER + Real OLLA & Non-BLER Burst / TSCAI-Drift + `20–32 UE` / 2-hop TSN) | Every number in Main Tables comes strictly from the single fresh `CERT14` confirmation (plus historical `20–32 UE` / 2-hop TSN if included in `CERT14` or clearly scoped) |
| **V. Operating Envelope & Conclusion** | `0.30` pg | Transparent Applicability Boundaries paragraph + 3-sentence Conclusion | Must include all 6 honest boundaries below |
| **References** | `0.25` pg | 16–18 verified references (3GPP TS 22.104, TS 38.211/214/321, TR 38.901/38.760-1, IEEE 802.1Qbv, Neely, Stooke PID-Lag, Alshiekh Shielding, RUDDER, JointFlow, WISE, DeepScheduler, Zhang Lyapunov-MARL) | Strict `<= 6.0` pages total |

---

## 5. Planned 4 Publication Figures + 2 Core Tables (To Be Generated From Single Final `CERT14`)

| Slot | Content | Primary Reviewer Question Answered |
|---|---|---|
| **Fig. 1** | Cross-domain `5 ms` TDD (`U0/U1`) + IEEE 802.1Qbv TAS gate (`[+0.10,+0.42) ms`) + Decoupled Training vs. Deployment Architecture | *"What is the exact causal timing and system architecture?"* |
| **Fig. 2** | 2-Panel Mechanism Figure: **(a)** 4-knob `r = 2..5` 2D Pareto (`AsymCredit`, `VQ-CPPO-RD`, `Shield-in-Loop`, `w/o DynV`, `Linear-Index`, `Hybrid-CG-Slack`, `CG-T1+PF`); **(b)** Shield Addiction breakdown (`Raw Met%`, `10 s Recov28%`, `r=3` 3-Stress & Override Rate) | *"Why decoupling? Why VQ + DynV? How does credit shift the Pareto frontier?"* |
| **Fig. 3** | 2-Panel Scalability & Contention Figure: **(a)** 5-level Load Sweep `0.50×–1.50×` with `AsyncOnly-EDF` capacity ceiling; **(b)** PDCCH `4 / 6 / 8` DCI sweep | *"Why is nominal AET ~73–80%? Where does nonlinear RL beat a linear index?"* (Closes **A2, A3, A4**) |
| **Fig. 4** | 2-Panel Realism & Robustness Figure: **(a)** Continuous SINR-Margin BLER + Real Closed-Loop OLLA (`SINR-Nom` & `SINR-OLLA`, highlighting cell-edge `PVI` rescue & `OARC-DynV` `+6.25 pp` gain); **(b)** Non-BLER Disturbances (`Async Burst` & `TSCAI Clock Drift`) | *"Does it survive realistic SINR-BLER/OLLA and non-BLER shocks?"* (Closes **A3, B3**) |
| **Table I** | Primary `N = 64` Blind Confirmation Table (`r = 5` & `r = 3`, `Met%`, `AET%`, `W-UE%`, `3-Stress`, `Tighten`, `Nom Override%`, `Raw No-BBF Met%`, with 95% CIs & Holm markers) | Full apples-to-apples primary comparison (Closes **A2, B1, B7**) |
| **Table II** | Compact Generalization & Complexity Summary (`SINR-BLER`, `PDCCH 4/6/8`, `Non-BLER`, `FLOPs / Params / KB`, zero-heap C99 kernel) | Real-world deployment & PHY validity summary (Closes **A3, B6**) |

---

## 6. Mandatory Honest Operating Envelope & Applicability Boundaries (Verbatim Disclosure in Paper)

1. **Nonlinear RL vs. Linear Index Boundary (`PDCCH 4 vs. 6–8 DCI` & `0.50×` Light Load)**: Nonlinear MLP gains (`+3.8..+4.6 pp`) concentrate in tight multi-flow contention (`4` DCI and `>= 0.75×` load); under relaxed `6–8` DCI or `0.50×` light load, an equal-budget 40-parameter linear index over the same `VQ + OARC-DynV + Lex-BBF` frontend converges to similar efficiency (`~89.5%`), while the shared framework still maintains `+6.6..+10.2 pp` over 3GPP CG and Hybrid CG+EDF.
2. **Training–Deployment Decoupling Trade-Off**: Coupled `Shield-in-Loop` pre-shielding edges out decoupled training on the single nominal `5 s` `r=5` point (`+2.09 pp`) by specializing exclusively to that shield, at the cost of collapsing barrier-free autonomy (`66.7% vs. 98.7%`), `10 s` recovery (`-11.8 pp`), and `r=3/r=2` knob transfer (`-9.1/-11.7 pp`).
3. **Credit-Induced Efficiency–Robustness Frontier**: Exact parent-grant async attribution (`AsymCredit`) maximizes efficiency and worst-UE fairness (`73.5% / 65.0%` at `r=5`, `89.2%` 3-Stress, `61.4%` nominal `r=5` override of which `46.6%` is `U1->U0` slot preference; `4.9%` at `r=3`), whereas broader learned decomposition (`VQ-CPPO-RD`) trades `-2.5 pp` async and `-4.6 pp` worst-UE for `93.0%` 3-Stress and `11.0%` `r=5` override.
4. **Physical-Layer Cell-Edge Floor (`min_mcs = 5`)**: Under continuous Gauss-Markov correlated SINR-margin BLER (`11.5%` mean BLER), clamping `min_mcs = 5` (`+2.0 dB` threshold) causes unavoidable cell-edge `CPT` deep-fade outages across *all* schedulers including strict 3GPP `CG-T1 + PF` (`51.6%` per-UE compliance), while `VQ + OARC-DynV` rescues cell-edge fragmented `PVI` flows to achieve `66.6%` (`+15.0 pp`).
5. **TSCAI Clock-Skew Physical Limit**: Uncompensated `+4.15 ms` periodic BAT drift arriving after `U0` caps all schedulers (including `CG-T1 + PF`) at `97.53%` `CPT` delivery; `OARC-DynV`'s auxiliary `EMRI` integrator still responds to non-BLER periodic misses (`+1.64 pp` `PVI` vs. `Static`).
6. **Compute & Modeling Scope**: Discrete-time NR–TSN abstraction (no link-level LDPC/OFDM waveforms, power control, or hardware testbed); equal `960`-episode sample budget across RL/ES baselines, with higher wall-clock training time for gradient CPPO (`~930 s/seed` pure Python) than derivative-free `CEM-ES` (`~263 s/seed`).
