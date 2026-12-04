# `docs/figures_v7_1_maintrack/` — Focused 6-Page IEEE ICC / GLOBECOM Main-Track Package

All figures and tables in this directory are generated strictly read-only from frozen JSON artifacts (`summary_v7_cert.json`, `summary_v7_dev.json`, `summary_v7_1.json`, and `v7_1_suiteC_forensics_latency_and_claims.json`) via:

```powershell
python tools/generate_v7_1_maintrack_figures.py
```

Every SVG passes `assert_publication_svg_quality()` (zero margin overflow, zero pairwise text overlap, zero internal development tokens).

## Files

1. `fig1_maintrack_vq_autonomy_frontier.svg` — **(a)** Unconfounded true same-collector (`beta_u1 = 0.25 + ZeroFallbackExactMsg`, `0` fallbacks) `VQ` vs `NoVQ_v71` (`+5.16 / +6.99 pp` AET), 10-seed `DeepMLP` (`+8.76 pp` AET), and genuinely independent `Ext_RHC_LP_3Step` / `Ext_RawState_LagPPO` (`DEV64`); **(b)** Frozen `CERT16` AET vs unshielded `Raw` autonomy & override.
2. `fig2_maintrack_shield_tier_and_latency.svg` — **(a)** `NoShield` vs `Shield` decomposition across all 10 seeds (`Identical Raw-Validation Selection Rule`) and the exact 6 `Strict_100pct` tier-matched seeds (`CERT16`); **(b)** Bit-exact `OARCv5FastInferencePolicy` (`219.0 µs` @ 16 UE, `316.2 µs` @ 32 UE Congested, `100.000%` `decision_trace_sha256` match) vs strict `500 µs` 3GPP slot budget.
3. `fig3_maintrack_indep_eesm_extval.svg` — Pre-registered single-shot Independent 6-Subband Frequency-Selective EESM + TS 38.212 LDPC CB-Segmented External Validation (`DEV_HELD64 [1200..1263]`, `allow_cert=False`, Holm `m=3`: `2/3` passed).
4. `table1_compact_9arm_maintrack.md` & `.csv` — Compact 10-row ICC/GLOBECOM main comparison table separating frozen `CERT16` arms from zero-CERT `DEV64 + DEV_HELD64` supplementary arms.
5. `table2_baseline_parity_and_negative_results.md` — Complete training/architecture/frontend parity table + mandatory verbatim negative-results & scope disclosure table (`NR-1..NR-6`).
