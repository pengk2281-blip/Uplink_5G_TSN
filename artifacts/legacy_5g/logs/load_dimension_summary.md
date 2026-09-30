# Load-dimension applicability boundary (R180 light/mid + R173 heavy)
Metric: aligned gb slot-0 `e2e_success[aos_cqf]` **paired rel% vs the same-seed phi=0 anchor** (mean ± t-95% CI over seeds 42..46, 300 sf).  Bands: `no_cliff` (CI contains 0 or mean > −5%), `mild` (≤ −5%, > −10%), `collapse` (≤ −10%, CI excludes 0).
| load | dist | φ=0.25 | φ=0.5 | φ=0.75 | φ=1.0 | φ* (first collapse) |
| --- | --- | --- | --- | --- | --- | --- |
| light (10k) | beta | +5.5% (±3.6) (no_cliff) | +2.6% (±3.7) (no_cliff) | -4.7% (±4.8) (no_cliff) | -16.6% (±9.1) (collapse) | 1 |
| light (10k) | poisson | +2.2% (±4.3) (no_cliff) | -3.9% (±3.8) (no_cliff) | -11.9% (±1.6) (collapse) | -26.5% (±3.6) (collapse) | 0.75 |
| mid (25k) | beta | +6.8% (±2.2) (no_cliff) | +1.5% (±4.4) (no_cliff) | -18.7% (±5.5) (collapse) | -50.6% (±4.8) (collapse) | 0.75 |
| mid (25k) | poisson | -4.6% (±1.6) (no_cliff) | -16.9% (±1.5) (collapse) | -35.9% (±3.4) (collapse) | -62.4% (±3.4) (collapse) | 0.5 |
| heavy (50k) | beta | +9.9% (±4.2) (no_cliff) | +0.3% (±1.3) (no_cliff) | -19.4% (±1.2) (collapse) | -68.1% (±3.5) (collapse) | 0.75 |
| heavy (50k) | poisson | -3.3% (±0.6) (no_cliff) | -13.1% (±1.1) (collapse) | -36.1% (±1.5) (collapse) | -77.3% (±3.0) (collapse) | 0.5 |

## SRp (aligned + class-stagger + realloc) rel% vs phi0
| load | dist | φ=0.25 | φ=0.5 | φ=0.75 | φ=1.0 |
| --- | --- | --- | --- | --- | --- |
| light (10k) | beta | +6.4% (±3.7) | +5.3% (±7.0) | +9.1% (±6.9) | +10.4% (±10.4) |
| light (10k) | poisson | +3.3% (±3.2) | +0.7% (±5.1) | -0.9% (±4.7) | -2.3% (±7.1) |
| mid (25k) | beta | +7.7% (±2.7) | +10.8% (±4.2) | +7.5% (±4.1) | -0.7% (±4.0) |
| mid (25k) | poisson | -3.5% (±1.8) | -8.5% (±1.4) | -15.8% (±3.7) | -25.5% (±3.3) |
| heavy (50k) | beta | +10.9% (±4.3) | +7.0% (±3.1) | -0.4% (±2.1) | -15.8% (±3.7) |
| heavy (50k) | poisson | -5.5% (±1.3) | -12.6% (±0.7) | -22.7% (±2.0) | -37.2% (±2.4) |

## Load-conservation audit (5-seed mean per-sf deviation vs same-seed φ0, %)
| load | dist | φ=0.25 | φ=0.5 | φ=0.75 | φ=1.0 |
| --- | --- | --- | --- | --- | --- |
| light (10k) | beta | +2.4% | +0.5% | +1.5% | +1.7% |
| light (10k) | poisson | +0.6% | -2.3% | -2.5% | -4.1% |
| mid (25k) | beta | -2.2% | -2.6% | -2.8% | -3.8% |
| mid (25k) | poisson | -2.5% | -3.7% | -4.1% | -5.7% |
| heavy (50k) | beta | -0.2% | -0.3% | +1.7% | +2.4% |
| heavy (50k) | poisson | -0.1% | -0.6% | +0.8% | +1.2% |
