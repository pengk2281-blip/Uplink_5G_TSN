# `v7.6` Reviewer Fortification Report (`TRAIN -> DEV64` + Read-Only `CERT17` Diagnostics)

- **Completed UTC**: `2026-12-06T03:19:03Z` · **Prior SHA-256 Locks Verified**: `310/310` · **New `CERT` Rollouts**: `0`

## 1. Cross-Timing Parametric Formula Transfer (`kappa_U1 = 2 -> 3` Batches, `DEV64`)
- Co-located DU (`Delta_fb = 0.50 ms`, `kappa_U1 = 2`): `tau_U0 = 14.60 ms`, plateau `(14.50, 19.50] ms`.
- Split-MAC / Midhaul (`Delta_fb = 5.50 ms`, `kappa_U1 = 3`): Eq. (5) predicts **`tau_U0 = 19.60 ms`**, shifted plateau `(19.50, 24.50] ms` (`tau=19.6` vs `tau=22.0` bit-identical: `True`).

| `tau_U0` (ms) | Role under `kappa_U1 = 3` | `DEV64` Raw SLA (%) | `DEV64` Raw Async (%) | `InF-BLER20` Raw SLA (%) | `InF-BLER20` Backstop SLA (%) |
|---|---|---|---|---|---|
| `14.6` | Old `kappa_U1=2` constant (under-threshold) | `100.00%` | `76.91%` | `54.06%` | `42.81%` |
| `19.6` | **Eq. (5) closed-form prediction** | `100.00%` | `74.22%` | `48.59%` | `42.50%` |
| `22.0` | Shifted plateau interior `(19.5, 24.5]` | `100.00%` | `74.22%` | `48.59%` | `42.50%` |
| `25.0` | Over-threshold (`> 24.5 ms`) | `100.00%` | `74.88%` | `48.28%` | `44.38%` |

## 2. Heterogeneous Intra-Class Deadlines: `HARQSlack` vs. `StaticClassCredit` (`DEV64`)
| Collector Variant | `DEV64` Raw SLA (%) | `DEV64` Raw Async (%) | `InF-BLER20` Raw SLA (%) | `InF-BLER20` Backstop SLA (%) |
|---|---|---|---|---|
| `HARQSlack_14.6ms` | `98.12%` | `85.30%` | `74.53%` | `58.91%` |
| `StaticClassCredit_CPT_Only` | `98.59%` | `86.22%` | `79.84%` | `60.78%` |
| `Unconditional_U1_AllProt` | `98.44%` | `83.50%` | `76.41%` | `59.06%` |

## 3. Secondary Hyperparameter Sensitivity (`DEV64`, 10 Seeds)
| Config | `DEV64` Raw SLA (%) | `DEV64` Raw Async (%) | `DEV64` Raw W-UE (%) | `InF-BLER20` Raw SLA (%) |
|---|---|---|---|---|
| `nominal_b0.25_K3_fw0.25` | `100.00%` | `81.47%` | `76.04%` | `76.09%` |
| `beta_u1_0.15` | `100.00%` | `81.55%` | `75.83%` | `74.84%` |
| `beta_u1_0.40` | `100.00%` | `80.86%` | `75.20%` | `79.22%` |
| `lookback_K2` | `99.84%` | `82.09%` | `76.71%` | `74.53%` |
| `lookback_K4` | `100.00%` | `82.73%` | `77.45%` | `73.91%` |
| `fair_w_0.15` | `99.84%` | `81.50%` | `76.17%` | `75.78%` |
| `fair_w_0.35` | `100.00%` | `81.28%` | `75.75%` | `77.50%` |
