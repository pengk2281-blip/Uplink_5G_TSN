# `v7.3` Surgical Main-Track Closure — Publication Figures & Single-Slice Tables (`1 Core + 1 Supporting` Hierarchy)

All figures and tables in this directory are generated deterministically (`0.00 pp` transcription drift, zero hardcoded constants, zero mixed-slice rows) from [`summary_v7_3.json`](../../r20_6g_tsn/artifacts/v7_3_maintrack_surgical_closure_20261205/summary_v7_3.json) via [`tools/generate_v7_3_maintrack_figures.py`](../../tools/generate_v7_3_maintrack_figures.py).

## 1. Strict Thesis Contribution Hierarchy (`THESIS_GOALS.md` §1)

1. **`CORE-1` (Primary Thesis Contribution — ~70% Manuscript Weight)**:
   - **Causal Hetero-VQ Guided + Slot-Aligned Zero-Fallback Exact-Message Credit Autonomous RL Scheduling**: Achieves `100.00%` nominal & unshielded Raw SLA at `0.26%` batch override (`>99.7%` RL autonomy), shifting the efficiency–autonomy frontier over same-collector `NoVQ` (`F1: +5.27 pp` AET, `Holm < 4e-4`) and outperforming 10-seed Two-Tier `LGQP_QMIX_2Tier_Adapt` MARL (`F2: +5.76 pp` AET) and 10-seed `Becker2025_HybridCG_DynResidual` two-stage hybrid CG+dynamic schedulers (`F3: +9.94 pp` AET).
2. **`SUPP-1` (Single Supporting Contribution — ~20% Manuscript Weight)**:
   - **Shared VQ-Risk-Coupled Cross-Layer Link Adaptation (`OARC-LA-VQ`) & Sub-`500 µs` Zero-Heap ISO C99 Slot-Budget Feasibility**: Couples public VQ SLA-deficit risk to causal MCS backoff and executes in zero-heap ISO C99 (`0 / 12,240` exceedances over `500 µs` for both `225p` [`1,888 B` ctx, `32 UE` P99 `8.29 µs` / Max `195.82 µs`] and `909p` [`7,376 B` ctx, `32 UE` P99 `24.31 µs` / Max `37.04 µs`], with `100.000%` `decision_trace_sha256` bit-identity).
3. **`VER-1..4` (Verification & Scope Boundaries — ~10% Manuscript Weight, Explicitly NOT Standalone Algorithmic Claims)**:
   - `VER-1`: Parity-verified standalone C++17 3GPP-MAC / 8-HARQ / Short-BSR / IEEE 802.1Qbv stack (`0 / 480` grant mismatches across all `10` policy configs; `F4: +5.93 pp` Nom AET & `+4.38 pp` Raw SLA; repairs `v7.2` `DeepMLP` & `CG_Type1_PF` porting errata to `100.00%` / `99.84%`).
   - `VER-2`: Zero-constant Two-Profile Operating-Point Selector (`SlotAligned_OARCv5_225p_VQ` selected for both Profile A and Profile B under strict `override <= 1.0%`; `External_DeepMLP_10s_VQ` achieves highest `EESM-BLER20 = 78.75%` at `4.00%` override when `override <= 5%` is relaxed).
   - `VER-3`: Tier-matched `10-vs-10 Strict_100pct` training-time shielding boundary (`+0.31 pp` Raw null, `11.44% vs 0.26%` override inflation, stress degradation; "Raw collapse" claim retracted).
   - `VER-4`: Reconciled 5-regime `BLER20` table & relaxed protected-only non-causal reference (`96.88%`) showing single-link causal scheduling cannot guarantee `>99%` pass under `20%` BLER / `-3 dB` `C=3` CB fades (requiring multi-TRP / PDCP duplication; scoped as Rel-18..20 NR-TSN toward 6G-TSN).

## 2. Generated Assets

- [`fig1_confclean64_and_parity_cpp17_frontier.svg`](fig1_confclean64_and_parity_cpp17_frontier.svg): Virgin `CONF_CLEAN64 [1400..1463]` Python (`In-Dist AET` vs `BLER20`) & parity-verified C++17 stack (`Nom AET` vs `Raw All-Met`).
- [`fig2_c99_225_909_latency_and_selector_profiles.svg`](fig2_c99_225_909_latency_and_selector_profiles.svg): `32-UE` empirical latency quantiles (`C99 225p/909p` vs `Python 225p/909p`) & zero-constant operating-point candidate audit.
- [`TABLES_V7_3_MAINTRACK_SINGLE_SLICE.md`](TABLES_V7_3_MAINTRACK_SINGLE_SLICE.md): Side-by-side All-4-Confirmatory-Families ledger (`Table 0`), single-slice Python & C++17 `CONF_CLEAN64` tables (`Table 1A/1B`), and zero-constant selector table (`Table 2`).
