# P0 Hygiene, Trimmed Structural Theory, Literature Boundaries & Errata Ledger (`v5.1` — `2026-11-30`)

> **Purpose**: Consolidates all formal-theory corrections, memory/complexity accounting, modeling-scope qualifications, direct-neighbor literature differentiation, and historical errata (`P0-6`, `P1-3`, `P1-4`, `P1-5`, `P1-8`, `P1-9`, `P2`) with **ZERO edits to any of the `96/96` frozen SHA-256 locked files** (`83` prior `v4..v4.6` + `13` `P2 CERT14`).

---

## 1. Structural Design Properties (Honest Scope — Zero Overstated Formal Guarantees)

Old algebraic identity checks (Freedman quadratic residual `1e-15`, `EMRI` telescoping residual `1e-15`, credit conservation `0.0`) remain **implementation sanity checks**, not formal theorems. The two design properties retained in Section III are framed strictly as **Structural Lemmas / Design Properties** of our specific scoring & barrier architecture:

### Structural Property 1 — Bounded-Utility Asymmetric Virtual-Queue Dominance Threshold
For eligible UE $u$ on slot $p \in \{0, 1\}$ with PRB width $w \in \{1, \dots, W_{\max}\}$, completion fraction $f_{u,p} \in (0, 1]$, and neural logit advantage $\Delta\ell_{u,p} = \ell_{u,p} - \ell_{u,\mathrm{skip}}$:
$$\tilde{u}_{u,p}(t) = V_u(t)\tanh\!\left(\frac{\Delta\ell_{u,p}}{V_u(t)}\right), \qquad V_u(t) = \begin{cases} V_{\max}, & u \in \mathcal{U}_{\mathrm{prot}} \land \Delta\ell_{u,p} \ge 0, \\ V(t) \in [V_{\min}, V_{\max}], & \text{otherwise.} \end{cases}$$
$$S_{u,p}(t) = \tilde{u}_{u,p}(t)\,(0.35 + 0.65 f_{u,p}) - w_{\mathrm{PRB}}\frac{w}{W_{\max}} + \mathbb{I}[u \in \mathcal{U}_{\mathrm{prot}} \land \text{feasible}]\, w_{\mathrm{vq}}\, g_{u,p}\, Q^{\mathrm{buf}}_u(t).$$

**Property (specific to this scoring function).** Let $u \in \mathcal{U}_{\mathrm{prot}}$ be causally estimated as feasible on slot $p$ with $g_{u,p} > 0$, and let $v \in \mathcal{U}_{\mathrm{async}}$ be any eligible aperiodic UE on slot $p'$.
1. Whenever $Q^{\mathrm{buf}}_u(t) > Q_{\mathrm{dom}}(t, g_{u,p}) := \frac{2V(t) + w_{\mathrm{PRB}}}{w_{\mathrm{vq}}\, g_{u,p}}$, we have $S_{u,p}(t) > S_{v,p'}(t)$ regardless of MLP logit magnitudes (including arbitrary OOD logit scaling $k \to \infty$).
2. When $\Delta\ell_{u,p} \ge 0$, $Q^{\mathrm{buf}}_u(t) > \frac{V(t) + w_{\mathrm{PRB}}}{w_{\mathrm{vq}}\, g_{u,p}}$ suffices.

**Empirical Instantiation on the `10` Frozen `AsymCredit-CPPO` Checkpoints (`p1_b1_trained_bundle.json`) — NOT a universal constant:**
- Learned checkpoint range: $w_{\mathrm{vq}} \in [1.4211,\; 2.0791]$, $w_{\mathrm{PRB}} \in [0.02430,\; 0.05581]$.
- Nominal ($V(t) = 4.0$, $g_{\mathrm{U0}} = 1.0$): $\max_s Q_{\mathrm{dom}}(\mathrm{U0}) = \mathbf{5.6531}$ ($\mathbf{2.8384}$ when $\Delta\ell \ge 0$).
- Stress ($V(t) = 0.35$, $g_{\mathrm{U0}} = 1.0$): $\max_s Q_{\mathrm{dom}}(\mathrm{U0}) = \mathbf{0.5212}$ ($\mathbf{0.2755}$ when $\Delta\ell \ge 0$) — a checkpoint-specific **`10.85×` dominance-threshold ratio** under `V_max / V_min = 4.0 / 0.35`.

### Structural Property 2 — Discrete-Time Budget-Barrier Filter (`Lex-BBF`) Non-Preemption & Stochastic Tail Boundary
Define the strictly causal remaining miss-budget barrier $h_u(t) := B_u - M_u^{\mathrm{pub}}(t) \in \mathbb{Z}$ and active guard region $\mathcal{G}_u(r) := \{0 \le h_u(t) \le r\}$ for $u \in \mathcal{U}_{\mathrm{prot}}$.

**Property.**
1. **Deterministic Non-Preemption**: Whenever $h_u(t) \in \mathcal{G}_u(r)$ and UE $u$ passes the causal multi-batch mean-capacity feasibility check (`multibatch_mean_capacity_feasibility`, a mean-reverting full-PRB heuristic rather than exact multi-UE joint reachability) with TSN-gate and PRB/DCI availability, `Lex-BBF` enforces strict precedence `(is_crit = 1) > (is_crit = 0)` so no non-critical aperiodic UE can preempt $u$.
2. **Stochastic Non-Invariance & Exact Coupling Condition (Corrected per P1-3)**: Because random wireless BLER induces irreducible cycle outage probability $p_{\mathrm{phy}}(u, t) > 0$, deterministic forward invariance ($\mathbb{P}(h_u(T) \ge 0) = 1$) does **not** hold.
   - **Uniform Conditional Bound**: If there exists a uniform step-wise conditional upper bound $\mathbb{P}(\text{miss}_k \mid \mathcal{F}_{k-1}) \le \bar{p}_{\mathrm{cond}}$ across all $n_{\mathrm{rem}}$ remaining cycles from $h_u(t) = r$, then standard stochastic-dominance coupling preserves the Binomial tail bound **even under dependent cycles**:
     $$\mathbb{P}(h_u(T) < 0 \mid \mathcal{F}_t) \le \mathbb{P}\bigl(\mathrm{Bin}(n_{\mathrm{rem}}, \bar{p}_{\mathrm{cond}}) > r\bigr).$$
   - **Marginal/Average Probability Caveat**: In contrast, if one substitutes only a *marginal or time-averaged* outage rate $\bar{p}_{\mathrm{avg}}$ rather than a uniform conditional upper bound, correlated Gauss–Markov deep fades violate $\mathbb{P}(\text{miss}_k \mid \mathcal{F}_{k-1}) \le \bar{p}_{\mathrm{avg}}$ during deep-fade clusters (where instantaneous conditional outage spikes sharply above $\bar{p}_{\mathrm{avg}}$); consequently, empirical correlated-fade tail risk can exceed $\mathrm{Bin}(n_{\mathrm{rem}}, \bar{p}_{\mathrm{avg}})$. `Lex-BBF` therefore acts as an operational risk-reduction filter, not a hard formal safety certificate.

---

## 2. Exact Parameter, State Footprint & Analytical Complexity Accounting (Closing B6, D7 & P2)

All storage footprints separate **learned weights only** from **weights + online runtime state** (`192` FP64 calibrator/VQ/RTT scalars in `_estimate_memory_kb`), and mark DSP latency strictly as an **analytical projection** (not hardware-measured):

| Scheduler | Learned Params | Weights Only (FP64 / FP32) | Weights + Online State (`+192` scalars, FP64 / FP32) | Analytical FLOPs / Batch (`16 UE` / `32 UE`) | Online Time Complexity | Implementation Status |
|---|---:|---:|---:|---:|---|---|
| **`AsymCredit-CPPO` (`OARC-v4`)** | `225` | **`1.76 KiB` (`1.80 KB`)** / `0.88 KiB` | **`3.26 KiB`** / `1.63 KiB` | `7,040` / `14,080` | $O(N \cdot G)$ greedy | Pure Python + portable zero-heap ISO C99 ref [`oarc_ec_scheduler_ref.c`](../r20_6g_tsn/std_rl/c_kernel/oarc_ec_scheduler_ref.c) |
| **`Linear-Index` (`OARC-v4`)** | `40` | `0.31 KiB` / `0.16 KiB` | `1.81 KiB` / `0.91 KiB` | `1,152` / `2,304` | $O(N \cdot G)$ greedy | Same `OARC-v4` frontend |
| **`Hybrid-CG-Slack` (`OARC-v4`)** | `14` | `0.11 KiB` / `0.05 KiB` | `1.61 KiB` / `0.80 KiB` | `< 600` / `< 1,200` | $O(N \cdot G)$ greedy | Same `OARC-v4` frontend |
| **`VQ-DPP` / `M-LWDF` (`OARC-v4`)** | `7` / `3` | `< 0.06 KiB` | `~1.55 KiB` | `< 600` / `< 1,200` | $O(N \cdot G)$ greedy | `120`-ep `TRAIN`-tuned rules on `OARC-v4` |
| **`Exact B&B` (Score-Optimal Ref)** | `0` (reuses frozen `225`p score) | Same (`1.76 KiB`) | Same (`3.26 KiB`) | Combinatorial search | Exponential worst-case | Feasibility reference only (fixes **D7** copy bug) |

*(Latency Disclosure: Uncompiled pure-CPython `FastOARCv3Scheduler` was benchmarked at `~186 µs` (`16 UE`) and `~268 µs` (`32 UE`) P99 `< 500 µs` slot budget; any `< 5 µs` figure on a 2 GHz gNB ARM/x86 DSP core is an **analytical FLOPs projection** (`7–14 kFLOPs`), **not yet measured on hardware**.)*

---

## 3. Direct-Neighbor Literature Differentiation Matrix (Closing P1-5)

We explicitly acknowledge prior foundations in Safe-RL shielding, Lyapunov-guided RL, and wireless-TSN scheduling. **We do NOT claim first invention of virtual queues, Safe-RL, or safety shielding.** Our specific contribution is domain adaptation to strictly causal mixed-uplink 5G-Advanced/6G-TSN scheduling, training–deployment decoupling, empirical diagnosis of *Shield Addiction*, and unified cross-layer `OARC-v4` co-design:

| Direct Neighbor | Domain & Method | Key Overlap | Concrete Technical Differentiation in Our Work |
|---|---|---|---|
| **Sheng et al. (IEEE TWC 2026)** | 6G HRLLC + TSN cross-layer scheduling via MAPPO | 6G-TSN + RL for industrial wireless | Our work isolates strictly causal (`pub_ns < cut_ns`) per-batch PDCCH/PRB/HARQ/802.1Qbv TAS coupling under finite-horizon narrow periodic budgets, diagnoses training–deployment *Shield Addiction* (`+34 pp` raw autonomy gap), and couples causal link/TSCAI cross-layer tracking without heavy multi-agent critics (`225` params). |
| **HoL-Enhanced Hybrid Lyapunov (arXiv 2609.26011)** | 5G-TSN indoor factory mixed traffic, non-learning hybrid Lyapunov | 5G-TSN InF + mixed periodic/async + Lyapunov queues | Direct non-learning Lyapunov baseline paradigm; our unified `v5.1` suite evaluates `120`-ep `TRAIN`-tuned buffered `VQ-DPP` and `M-LWDF` **equipped with the identical `OARC-v4` cross-layer frontend** (`VQDPP_v5_r5`, `MLWDF_v5_r5`) to isolate the exact added value of learned nonlinear credit-assigned policies over tuned queue rules. |
| **Zhang et al. (arXiv 2411.01766)** | Lyapunov-Guided MARL for delay-sensitive wireless | Virtual queues + RL policy shaping | Prior methodological precedent for VQ-guided RL (not TSN/802.1Qbv); we adapt finite-horizon safety-buffered VQ (`kappa`) with bounded asymmetric dynamic $V(t)$ and explicitly ablate `NoVQ_v5_r5` on the same frontend. |
| **Alshiekh et al. (AAAI 2018)** | Safe-RL via Shielding (pre/post-shielding) | Safety barrier / action projection for RL | Foundational shielding precedent; we demonstrate empirically in mixed-uplink wireless-TSN that training *inside* the post-shield induces severe *Shield Addiction* (collapsing raw SLA satisfaction and degrading unmodeled wireless shock resilience), motivating decoupled training + minimal-intervention / Pareto-characterized deployment. |

---

## 4. Explicit Modeling Scope, Threshold Provenance & Reproducibility History (Closing P1-8, P1-9 & P2)

1. **"6G-TSN" Scope Qualification**: Framed strictly as **6G-envisioned industrial deterministic uplink**, grounded in **3GPP Rel-19 / 5G-Advanced normative MAC/PHY abstractions** (`TS 38.211 V19.4.0`, `TS 38.214 V19.2.0`, `TS 38.321 V19.4.0`, `TS 22.104` Table 5.2-1, `TR 38.901` InF-DH NLOS) and IEEE 802.1Qbv TAS gating, while separating Rel-20 study items (`TR 38.760-1`, `TR 38.914`). Not a full-stack ns-3/OAI or hardware testbed evaluation.
2. **Traffic & PHY Abstraction Qualifications**:
   - `CPT` (`100 B, 20 ms, 15 ms deadline, 98%`) maps to TS 22.104 Table 5.2-1 cyclic process telemetry.
   - `PVI` (`1000 B, 40 ms / 25 fps, 30 ms deadline, 90%`) represents **compressed ROI / feature / bounding-box inspection telemetry** (NOT raw uncompressed industrial camera frames).
   - `AET` (`200/400 B, [20,50] ms, 15/20 ms deadline`) is a **synthetic industrial event-telemetry operating point**; claims on `AET` and `W-UE` are strictly **relative improvements over equal-frontend baselines** (contextualized by unconstrained `AsyncOnly_EDF` and analytical periodic-SLA-constrained grant bounds), not universal absolute QoS sufficiency.
   - Continuous PHY `Chase` combining uses an **effective SINR combining gain** (`+3.01 log2(attempt)` dB) over a logistic SINR-margin BLER curve, NOT soft-LLR bit-level LDPC decoding.
   - `multibatch_mean_capacity_feasibility` is a **strictly causal mean-reverting full-PRB capacity feasibility estimator**, NOT an exact joint multi-UE/PRB/DCI/TSN reachability solver.
3. **Evaluation Threshold Provenance**:
   - `All-Met >= 99.5%` (nominal in-distribution) = pre-registered point-estimate screening criterion accompanied by episode-clustered 95% CIs and exact rollout slip counts (NOT a statistical lower-bound safety guarantee).
   - `95%` (`m0 SINR-Nom`), `80%` (`m0 SINR-OLLA`), `90%` (`TSCAI-Drift`) = regime-specific stress-recovery mechanism thresholds chosen to test substantial rescue over collapsing baselines (`25% / 1.6%`), NOT deployment-grade 99.9% absolute reliability guarantees.
   - `15%` batch override = pre-registered engineering autonomy target (not a universal ops cost threshold); both batch-level and grant-level override fractions are reported separately.
4. **Transparent Development–Freeze–Confirmation History (Appendix / Reproducibility Statement — P1-9)**:
   - Historical exploration progressed across `v4` (`CERT1..11`), `v4.5/v4.6` (`CERT12..13`), and Mainline B (`P2` on `CERT14`), where earlier blind slices informed mechanism diagnoses (e.g., `FixMB`, `OARC-LA`, `CausalTSCAI`) rather than checkpoint retraining.
   - **Manuscript Integrity Rule**: Main paper tables must report **ONE unified frozen version** (never mixing `P2` old-frontend `CERT14` numbers with `v5/v5.1` `DEV64` numbers!), and the Appendix / Reproducibility Statement must transparently disclose the multi-round development–freeze–confirmation history rather than hiding it.

---

## 5. Historical Errata Ledger (Frozen Files Left Untouched)

| ID | Issue / Historical Discrepancy | Resolution |
|---|---|---|
| **D1** | Test-count drift across historical docs | Report exact live pytest/unittest counts at freeze time; emphasize scientific validity over test count. |
| **D2** | Proposition numbering mismatch | Unified to **Structural Property 1** (Bounded-Utility VQ Dominance) and **Structural Property 2** (`Lex-BBF` Non-Preemption & Stochastic Coupling Boundary). |
| **D3** | Outdated header docstring in frozen `config.py` (`99%`, `25 ms/900 B`, `[+0.15,+0.55) ms`) | **Erratum Logged (Frozen File Untouched)**: Canonical `V4_CLASSES` & `TSNGateConfig` values are `98%` (`CPT`), `40 ms / 1000 B / 30 ms` (`PVI`), `[+0.10, +0.42) ms` (`320 µs` TAS). |
| **D4** | Frozen manifest wrote "Gilbert-Elliott" | **Erratum Logged**: True channel is 3GPP TR 38.901 InF-DH NLOS + Gauss-Markov (`ρ = 0.85, σ = 4.2 dB`). |
| **D5** | Episode horizon distinction | Explicitly distinguished: `2 s` train / `4 s` val / `5 s` standard eval (`10 s` `Recov28%`). |
| **D6** | Standard version provenance | Rel-19 normative TS (`38.211/38.214/38.321`, `TS 22.104`) separated from Rel-20 study items (`TR 38.760-1`, `TR 38.914`). |
| **D7** | `Exact_BnB` params/train-time copy bug in old report | Fixed in Section 2 (`0` trained params). |
| **P0-6** | Legacy `docs/manuscript_cn_conference_draft.md` contains superseded `v4.6` numbers (`0/1920`, `Global 28-Test`, `39.03%`) | Explicit archival deprecation banner added to top of legacy draft; strictly banned from submission reuse. |
