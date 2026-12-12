# Companion Technical Appendix & Forensic Audit Trail (`PredVQ-RL`)

This companion document accompanies the 6-page IEEE conference manuscript (`main.tex` / `main.pdf`) and collects all cryptographic provenance ledgers, cluster-level Clopper-Pearson intervals, selection-checkpoint micro-deltas, historical C++17 HARQ bug-fix forensics, two-pool bootstrap tables, and 16-constant sensitivity analyses so the main manuscript remains focused on the core scheduling mechanism, main comparisons, and applicability boundaries.

> **Epistemic Separation Policy:** Only the primary pre-registered within-set Holm-Bonferroni family ($m = 6$, $N = 104$ blind episodes) and the post-primary fresh-slice mechanism replication ($m = 5$, retaining $H_1$ plus four Linear-46/predecessor checks and omitting $H_2$--$H_6$) are **confirmatory**. All read-only blind supplementary evaluations (centralized `Lyap-CPPO-PID`, disjoint-seed blind retraining, optimizer-matched `CPPO Linear-46`, Hou-Borkar-Kumar `Standard_LDF` / `HARQ-LDF`, zero-RL `PredVQ+1B/2B B&B` including equal-budget and 10x-candidate feasibility-first CEM, `3-Batch RHC-LP`, `1-Batch Non-Causal Reference`, byte-conserving C++17 HARQ-fix audit, and five read-only mechanism diagnostics) and non-blind development runs ($N = 64$) are **non-confirmatory**, with pointwise confidence intervals and $p$-values reported as **exploratory and unadjusted for multiplicity**.

---

## 1. Historical Multi-Slice Provenance & Split Isolation

- **Split isolation (16--32 UEs):**
  - Training pool: `train[0..887]` (original frozen weights and `v9.2`/`v9.3` zero-RL comparators: zero overlap with validation);
  - Validation pool: `VAL_PAIRS_12 [900..911]` (12 disjoint 5.0 s episodes);
  - Non-blind development diagnostic slice: `dev[1016..1079]` ($N = 64$);
  - Primary blind confirmation slice: `cert[3000..3103]` ($N = 104$, 10 seeds $\times$ 3 in-distribution regimes = 3,120 rollouts);
  - Disjoint blind replication slice: `cert[4000..4103]` ($N = 104$, 10 seeds $\times$ 3 in-distribution regimes = 3,120 rollouts).
- **Retired earlier-iteration slices (preserved untouched, never overwritten):**
  1. `cert[2768..2831]` ($N = 64$): early unconditional-penalty iteration (`10/12` Holm);
  2. `cert[2832..2895]` ($N = 64$): single-TB threshold-gated iteration (`5/5` Holm);
  3. `cert[2896..2999]` ($N = 104$): 246-weight unconditioned-risk predecessor (`5/6` Holm; left $H_1$ unrecovered at $+4.39$ pp, $p_{\mathrm{Holm}} = 0.0602$, binomial sign test $p = 3.14 \times 10^{-9}$).
- **Pre-registration boundary:** Pre-registered protocol files and results first appeared together in the public archive commit history; hash locks verify exact current record integrity and deterministic reproducibility, whereas Git timestamps alone do not independently attest pre-execution registration.

---

## 2. Exact Cluster-Joint Clopper-Pearson Bounds & Checkpoint Selection Audit

- **Episode-cluster joint event vs. Eq. (3):** Our cluster-joint feasibility event requires *all* 10 seeds $\times$ 3 in-distribution regimes in an episode cluster to pass simultaneously, which is strictly more stringent than single-model single-regime feasibility in Eq. (3).
- **Frozen `PredVQ-RL Adapt` (10 seeds):**
  - Primary blind set: `0 / 3,120` nominal violations (`104/104` clean clusters; exact 95% two-sided Clopper-Pearson lower bound `96.52%`, one-sided `97.16%`; `312/312` episode-subregime clusters: `98.82%`).
  - Replication blind set: `1 / 3,120` violations (`99.97%` nominal SLA).
  - Combined (`208` clusters, `6,240` rollouts): `207 / 208` clean clusters (`99.98%` SLA; exact two-sided 95% CP lower bound `97.35%`).
  - `FinalIter` vs. `Val-Sel.` gap on `PredVQ-RL`: $\le 0.13$ pp across all main metrics.
- **Disjoint 10-seed retraining (`seeds 101..1010`):**
  - **Overlap disclosure:** The standalone retraining script shuffled `TRAIN [0..911]`, overlapping `VAL_PAIRS_12 [900..911]` during `Val-Sel.` (while both blind sets `[3000..3103]` and `[4000..4103]` remained 100% isolated). We therefore anchor all retraining claims on **validation-free `IndepRetrain_FinalIter`** (`0` dependence on `VAL_PAIRS_12`):
    - Combined nominal SLA: `99.94%` (`205 / 208` clean clusters; two-sided 95% CP lower bound `95.84%`);
    - Primary / replication Async: `75.83% / 75.54%`;
    - Primary / replication 3-Stress SLA: `93.11% / 91.38%` (SD `0.63 / 0.70` pp; $-0.90 / -1.22$ pp vs. frozen, 20k two-pool bootstrap $p_{\mathrm{2p}} = 0.0577, 0.0428$);
    - Primary / replication Tight 99/95: `91.54% / 93.37%`; EESM-Nom Async: `66.89% / 65.88%`; Py EESM-BLER20 SLA: `84.42% / 79.52%`; C++17 EESM-BLER20: `90.77% / 82.79%`; C++17 Exog. BLER20: `91.63% / 96.15%`;
    - Cross-language parity: `0 / 96` mismatches (`2` checkpoints $\times$ `48` snapshots).
- **Optimizer-matched `CPPO Linear-46` (10 seeds):**
  - `BestVal`: `203 / 208` (`97.60%`) clean clusters (two-sided 95% CP LB `94.48%`, one-sided `95.01% >= 95%`); `FinalIter`: `207 / 208` (two-sided CP LB `97.35%`).
  - Cross-seed 3-Stress SD: `BestVal` `2.05 / 2.58` pp (min seed `84.62%`), `FinalIter` `1.65 / 2.23` pp (min seed `84.94%`) vs. frozen `PredVQ-RL` `0.66 / 0.86` pp (min `91.35%`) and `IndepRetrain_FinalIter` `0.63 / 0.70` pp.
  - **20,000-draw two-pool independent-seed bootstrap (`IndepRetrain_FinalIter` minus `CPPO Linear-46 BestVal` [and `FinalIter`]):**
    - Async: `+1.31 / +1.44` pp (`+1.39 / +1.48` vs. `FinalIter`), $p_{\mathrm{2p}} \ge 0.0713$ (non-significant);
    - 3-Stress SLA: `+0.87 / +1.25` pp, $p_{\mathrm{2p}} \ge 0.1700$ (non-significant);
    - EESM-Nom Async: **`+1.45 / +1.74` pp** (`+1.83 / +1.94` vs. `FinalIter`), $p_{\mathrm{2p}} \le 0.0019$;
    - EESM-BLER20 SLA: **`+4.33 / +5.29` pp** vs. `BestVal`, $p_{\mathrm{2p}} \le 0.0247$.

---

## 3. Byte-Conserving C++17 HARQ Bug-Fix Forensics

- **Pre-fix defect:** Whereas the Python stack uses a byte-conserving deque, the initial standalone C++17 simulator overwrote remaining unsent bytes in `hp.segs` when a partial-retransmission TB received a NACK and remained retryable. Across the primary blind set, this defect fired `83,018` times and dropped `32.5 MB`, suppressing C++17 `Exog. BLER20` to `64.6%` and `EESM-BLER20` to `81.8%`, creating a spurious reversal against the 246w predecessor, and inflating the synchronized Python-to-C++17 delta to `-7.98 pp`.
- **Byte-conserving fix (`indep_nr_tsn_stack_sim_v9_2_harqfix.cpp`):** Routing partial-retransmission leftovers to an idle HARQ process achieves **`0 B` lost** and **`0` byte-conservation imbalances across 100% of episodes**, with **`0 / 384` cross-language action mismatches** (`8` arms $\times$ `48` snapshots).
- **Post-fix C++17 outcome:**
  - `Exog. BLER20` rises from `64.6%` to **`93.2%`** (vs. `Hard-PLC+RL` `94.0%`, narrowing the gap from `-16.9 pp` to `-0.87 pp`; replication `97.5%` vs. `98.1%`);
  - `EESM-BLER20` rises from `81.8%` to **`90.5%`** (`+30.0 pp` vs. `Lyap-CPPO-PID`, `+6.4 pp` vs. `Linear-46`; 246w predecessor `92.9%` at `-4.68 pp` Async);
  - Synchronized Python-to-C++17 stack-mechanics delta shrinks to **`-2.31 pp`** on *both* blind sets (`84.62% -> 82.31%`, with `+8.17 / +6.92 pp` PRNG channel-realization shift on primary / replication);
  - Counterexample retained transparently: on C++17 `32-UE Tight-6`, `Lyap-CPPO-PID Val-Sel.` achieves `74.28%` Async vs. `PredVQ-RL` `73.26%` (replication `74.13%` vs. `73.12%`; `Lyap FinalIter` `70.68%`).

---

## 4. Mechanism Diagnostics, Calibration, & Sensitivity Ledgers

- **Proposition 1 critical window (`[14.60, 14.92] ms`):** Across `10,560,671` single-TB protected evaluations (`5` frozen seeds $\times$ `104` primary episodes $\times$ regimes), **`0` (`0.00%`)** enter the open-to-close egress gap `[14.60, 14.92] ms` under the evaluated periodic arrival grid.
- **Online risk $s_u(b)$ & shared shell layer decomposition (`520` rollouts/regime):**
  - Activation rates: Nominal `2.9%` (mean `0.020`), Tight `52.8%` ($s_{\mathrm{bud}}$ `51.2%`), BLER20 `95.8%` (SPRT `95.7%`, mean `1.400`), EESM20 `75.9%` ($s_{\mathrm{la}}$ `67.6%`, SPRT `13.0%`).
  - Active batches are `82.3%--98.2%` nontrivial scheduling choices (`0.00%` post-hoc override; $n_{\mathrm{att}}(u,U_0)=0$ infeasibility gating `0.53%--2.88%`).
  - Layer gains: `0.00 pp` 1-band shell tax; online $s_u(b)$ adds `+8.08 pp` on `InF-BLER20` and `+5.38 pp` on `Tight 99/95`; on `EESM-BLER20`, shared `VQ-LA` adds `+61.35 pp` SLA (`80.1%` active, `2.01 dB` mean backoff), while adding online $s_u(b)$ on top of `s=0 + shell` incurs a slight **`-1.34 pp` negative trade-off** (`86.15% -> 84.81%`).
  - Non-blind dev ($N=64$) ablations: VQ scoring `+11.93 pp` 1-band / `+26.88 pp` EESM20 ($\eta_{\mathrm{pred}}$ `-0.05 pp`, $V_t$ redundant); removing cross-batch credit `-1.24 pp` Async ($p_{\mathrm{boot}}=0.010$) and `-1.98 pp` 3-Stress; removing $U_1$/skip shaping `-5.52 pp`; $\Delta\ell_{u,U_0} \ge 0$ in `99.54%` of `3.87M` checks (`99.99%` preempt AET).
- **16-Constant $\pm 20\%$ Sensitivity (`dev[1016..1079]`, $N = 64$, zero retrain):**
  - 32-arm One-At-a-Time (OAT) max absolute shifts: `0.00` (SLA) / `0.15` (Async) / `0.47` (3-Stress) / `2.97` (Tight) / `0.28` (EESM-Nom) / `2.50 pp` (EESM20).
  - 64 simultaneous uniform $\pm 20\%$ joint draws (Wilks `96.25%` coverage of 95th percentile within the $\pm 20\%$ box): P95 shifts `0.00 / 0.17 / 0.57 / 2.34 / 0.38 / 1.56 pp`, max shifts `0.00 / 0.21 / 0.68 / 3.12 / 0.49 / 2.50 pp` (`64/64` margins preserved vs. CEM/Lyap).
- **Survival probability $P_{\mathrm{surv}}$ calibration (`11.49M` protected grants):**
  - Single-TB (`8.79M`): predicted `0.9836` vs. empirical `0.9801` (bias `+0.0034`, Brier `0.0182`, 10-bin ECE `0.0077`).
  - Multi-TB (`2.69M`): predicted `0.9573` vs. empirical `0.9002` (optimistic bias `+0.0571`, Brier `0.0790`, 10-bin ECE `0.0609`, omitting multi-batch contention; $U_0$ ECE `0.0119` vs. $U_1$ `0.0376`; stale CQI `0.0211` vs. underest. `0.0164`).
- **NW-TT feedback impairments (`520` rollouts/cell):**
  - Delay-aware lag up to `+3` batches (`+15 ms`): `100.0%` nominal SLA, `-0.19 pp` Tight, `-1.54 pp` BLER20 (`+1` batch uncompensated: `-3.46 pp` BLER20, `-1.68 pp` Async).
  - Timestamp jitter `+-0.50 ms`: `-1.54 / -2.12 / -5.77 pp` SLA.
  - Unrecovered `10% / 20%` callback drops: `100.0%` nominal SLA, but Async drops **`-15.40 / -16.96 pp`** and BLER20 SLA drops `-5.77 / -11.15 pp` due to false debt inflation.

---

## 5. Hou-Borkar-Kumar LDF & 10x-Budget Feasibility-First Zero-RL Audit (`v9.3`)

All arms below share the exact same pre-actor shell (`CausalTSCAI v2` + `VQ-LA`), zero class IDs, zero neural weights, and `0.00%` post-hoc override, evaluated strictly read-only on both frozen 104-episode blind sets (`summary_v9_3_ldf_and_highbudget_zerorl.json`):

| Policy (`0` Neural, `0.00%` Ovr.) | Primary SLA / Async / 3-Stress / Tight / Bal. (%) | Repl. SLA / Async / 3-Stress / Tight / Bal. (%) | EESM20 SLA (Pri. / Repl.) |
| :--- | :--- | :--- | :--- |
| `Standard_LDF` (Hou-Borkar-Kumar + Fading, 0 tuned) | `100.00 (0)` / `59.16` / `89.10` / `88.46` / `74.13` | `100.00 (0)` / `58.86` / `84.94` / `88.46` / `71.90` | `50.96%` / `41.35%` |
| `HARQ_LDF_Strict` (HARQ-TAS Survival LDF, 0 tuned) | `100.00 (0)` / `60.13` / `93.59` / `92.31` / `76.86` | `100.00 (0)` / `59.61` / `92.63` / `94.23` / `76.12` | `81.73%` / `76.92%` |
| `HARQ_LDF_Tuned` (6-param greedy, 2,160 cands FF-CEM) | `100.00 (0)` / `71.77` / `86.22` / `91.35` / `79.00` | `98.72 (4)` / `71.34` / `86.54` / `94.23` / `78.94` | `78.85%` / `74.04%` |
| `PredVQ+1B B&B FF16` (10x cands = `2,160`/seed, `5.184M` b/s, Val-Sel.) | `99.42 (18)` / `76.56` / `80.03` / `88.37` / `78.30` | `98.40 (50)` / `76.32` / `77.50` / `90.29` / `76.91` | `76.92%` / `67.40%` |
| `PredVQ+1B B&B FF16` (10x cands = `2,160`/seed, `5.184M` b/s, FinalIter) | `99.49 (16)` / `76.57` / `81.19` / `88.85` / `78.88` | `98.17 (57)` / `76.29` / `77.92` / `90.00` / `77.10` | `77.02%` / `67.02%` |
| `PredVQ+1B B&B FF16` (Best-of-10-Val, `51.84M` total b.) | `98.40 (5)` / `78.15` / `72.12` / `85.58` / `75.13` | `97.44 (8)` / `78.22` / `69.55` / `86.54` / `73.89` | `74.04%` / `56.73%` |

- **Key mechanistic takeaways:**
  1. **HARQ-TAS survival in debt queues (`Standard_LDF` -> `HARQ_LDF_Strict`):** Upgrading textbook Hou-Borkar-Kumar LDF with multi-TB HARQ-TAS survival lifts 3-Stress by `+4.49 / +7.69 pp` and EESM-BLER20 by **`+30.77 / +35.57 pp`** at zero tuning cost, isolating survival-gated debt as the core safety mechanism.
  2. **Greedy LDF vs. RL (`HARQ_LDF_Tuned` vs. `PredVQ-RL`):** Letting $O(G_b K_{\mathrm{ue}})$ greedy HARQ-LDF defer slack protected flows lifts Async to `71.77% / 71.34%`, yet sacrifices 3-Stress (`86.22% / 86.54%`); `PredVQ-RL` leads by `+4.46 / +4.64 pp` Async, `+7.79 / +6.06 pp` 3-Stress, and `+5.77 / +5.77 pp` EESM20.
  3. **10x-candidate (`14.6x`-batch) feasibility-first zero-RL B&B (`FF16`):** All `10/10` CEM seeds achieve `100.00%` SLA on `VAL_PAIRS_12 [900..911]` (compared to `5/10` in the equal-budget `355.2k` run), and `FF16` slightly edges `PredVQ-RL` on nominal Async (`76.56% / 76.32%`, `+0.33 pp` in favor of `FF16`, $p_{\mathrm{2p}} \ge 0.43$) and EESM-Nom Async (`+1.46 pp`, $p_{\mathrm{2p}} \le 0.0029$). Yet it still incurs `18 / 50` nominal SLA violations (`16 / 57` FinalIter; CP LB `84.21% / 85.40%`), suffers `3.76 / 4.80 pp` 3-Stress SD, and under 20k two-pool bootstrap trails validation-free `IndepRetrain_FinalIter` by **`+13.08 / +13.88 pp` (`+11.92 / +13.46 pp` vs. FinalIter) on 3-Stress ($p_{\mathrm{2p}} = 0.0001$)**, `+3.17 / +3.08 pp` on Tight ($p_{\mathrm{2p}} \le 0.014$), and **`+7.50 / +12.12 pp` on EESM-BLER20 ($p_{\mathrm{2p}} = 0.0001$)** (frozen `PredVQ-RL`: `+13.97 / +15.10 pp` Stress, `+7.69 / +12.40 pp` EESM20, $p_{\mathrm{2p}} = 0.0001$).
  4. **Equal-budget `355.2k` 16-param CEM (`v9.2`) historical reference:** `98.62% / 97.98%` SLA (`43 / 63` viol., `5/10` seeds `100%` on val.), `75.31% / 74.91%` Async, `77.18% / 75.71%` 3-Stress (`Best-1`: `71.15% / 69.87%`), EESM20 `77.21% / 68.27%`.
  5. **Balanced operating dominance:** Under $J_w = w\bar{D}_{\mathrm{asy}} + (1-w)S_{\mathrm{3\text{-}Stress}}$, `PredVQ-RL Adapt` ranks #1 across all Table I deployable comparators (including `10x FF16 BestVal`/`FinalIter`, `HARQ-LDF`, `CPPO Linear-46`, `Lyap-CPPO-PID`, and `NoVQ`) for every $w \in [0.00, 0.97]$ on primary (`Bal. = 85.12%`) and $w \in [0.01, 0.97]$ on replication (`Bal. = 84.29%`) — and remains #1 for $w \in [0.00, 0.91]$ (`[0.01, 0.91]` replication) even if single-seed `FF16 Best-of-10-Val` (`98.40% / 97.44%` SLA) is included.

---

## 6. Cryptographic Lock Ledger & Cleanroom Verification

All raw summaries, weight checkpoints, and reproduction scripts are pinned by SHA-256 lock manifests verified automatically by `tools/audit_v9_3_ldf_highbudget.py` and `tools/verify_paper_numbers_v9_1.py` (total locks: `405` prior + `4` `v9.3` = `409/409`), and packaged into the zero-PII cleanroom reproduction archive (`tools/build_anonymous_artifact.py`, `leaks = 0`).
