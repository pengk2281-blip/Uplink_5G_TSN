# Path-Loss Eta Audit - 2026-06-11

## Question

The proposed hypothesis is that the unpublished path-loss exponent eta may be
the largest remaining free parameter for Fig. 6/7 reproduction quality.

## Verdict

The direction is reasonable, but the original interpretation needed two
corrections:

1. Eta is indeed not published in the simulation setup, even though Eq. (8)
   defines it as a path-loss attenuation factor.
2. The current `paper_eta` implementation does not mean literal `d^-4` when
   `eta=4.0`; it uses `eta / 2` as the effective distance exponent, so `eta=4`
   maps back to the Eq. (7) FSPL `d^-2` order.

Therefore, changing the default eta by hand would be another hidden fitting
parameter. The correct fix is to make eta scanning explicit and reproducible.

## Code Changes

- Added `scan_path_loss_eta.py`.
- Added tests for eta-grid parsing and normalized error helpers in
  `tests/test_paper_assumptions.py`.
- Corrected misleading comments in `system_model_v3.py` that previously implied
  `eta=4` was a Table III value.

## Scan Command

```bash
python scan_path_loss_eta.py --etas 1.0-5.0:1.0 --num-subframes 80 --eval-runs 1 --output results/path_loss_eta_scan_80sf.json
```

The scan compares four Fig. 6/7 targets:

| Case | Metric | Paper target |
|---|---|---:|
| Poisson heavy | overall GB vs MCG | 40.13 |
| Beta heavy | peak GB vs MCG | 100.00 |
| Poisson light | overall GB vs MCG | 8.68 |
| Beta light | peak GB vs MCG | 13.71 |

## 80-Subframe Smoke Result

This smoke scan is only directional. It is not enough to select a final eta.

| eta | normalized L1 | absolute L1 | Notes |
|---:|---:|---:|---|
| 1.0 | 0.9566 | 52.94 | Best in this smoke run, but Beta heavy still only 61.15 |
| 5.0 | 1.6725 | 80.41 | Beta heavy worsens |
| 3.0 | 1.8727 | 95.98 | Beta heavy worsens |
| 2.0 | 2.6221 | 104.85 | Beta light becomes too high |
| 4.0 | 4.3228 | 115.48 | Noisy smoke run; not conclusive |

## Interpretation

The hypothesis that eta is worth scanning is valid. The stronger claim that
`eta ~= 2-3` will likely align Beta heavy and light scenarios is not yet
supported by the smoke evidence.

Also, path-loss eta does not change CTU collision probability. It changes SINR
success/failure after CTU selection. Therefore the causal chain should be:

```text
eta -> received power/SINR -> singleton decoding and SIC outcomes -> GF failures
     -> GB candidate pool and rescue opportunity
```

not:

```text
eta -> CTU collision rate
```

## Next Recommended Run

For a less noisy result, run:

```bash
python scan_path_loss_eta.py --etas 1.0-5.0:0.5 --num-subframes 300 --eval-runs 3 --output results/path_loss_eta_scan_300sf_3runs.json
```

If that scan still cannot raise Beta heavy near 100 while keeping Poisson heavy
near 40, then eta alone should be ruled out and the next suspects are flow-type
mix, GB polling capacity, or CG allocation details.

## Follow-Up Scan - 2026-06-12

Command:

```bash
python scan_path_loss_eta.py --etas 1.0-5.0:0.5 --num-subframes 120 --eval-runs 2 --output results/path_loss_eta_scan_120sf_2runs.json
```

Best row:

| eta | normalized L1 | absolute L1 |
|---:|---:|---:|
| 1.0 | 1.3141 | 65.08 |

Best-row case values:

| Case | Metric | Value | Target | Abs error |
|---|---|---:|---:|---:|
| Poisson heavy | overall | 32.74 | 40.13 | 7.39 |
| Beta heavy | peak | 48.00 | 100.00 | 52.00 |
| Poisson light | overall | 13.28 | 8.68 | 4.60 |
| Beta light | peak | 14.80 | 13.71 | 1.09 |

Conclusion:

- Eta remains a real unpublished sensitivity parameter.
- Eta alone does not explain the remaining Fig. 6/7 mismatch. Even the best
  scanned eta leaves Beta heavy far from the paper's approximate 100% peak
  improvement.
- Do not change the default eta based on this scan. Treat eta as a sensitivity
  axis and move the main investigation to GB polling capacity, flow-type mix,
  CG allocation details, and Beta peak comparison methodology.
