# R209-B -- the collapse as a dimensionless mid-load phenomenon

`mu = Lambda / (K * N_CTU)`  (per-slot arrival in units of the contention pool).  The onset depends on the platform only through (mu, K, K_max, thr), which is what makes it transferable.

Production operating point: K=4, N_CTU=16, K_max=3, Lambda=49.702 => **mu = 0.777**, inside the window: **True**.

## Collapse window in mu (K = 4, N_CTU = 16)

| K_max | thr | mu_min | mu_max | window width | phi* @ production mu |
|---|---|---|---|---|---|
| 0 | 0.05 | 0.05 | 60.0 | 59.950 | None |
| 0 | 0.1 | 0.05 | 60.0 | 59.950 | None |
| 0 | 0.2 | 0.1 | 60.0 | 59.900 | None |
| 1 | 0.05 | 0.1 | 60.0 | 59.900 | None |
| 1 | 0.1 | 0.15 | 60.0 | 59.850 | None |
| 1 | 0.2 | 0.2 | 60.0 | 59.800 | None |
| 2 | 0.05 | 0.15 | 60.0 | 59.850 | None |
| 2 | 0.1 | 0.2 | 60.0 | 59.800 | None |
| 2 | 0.2 | 0.25 | 60.0 | 59.750 | None |
| 3 | 0.05 | 0.2 | 60.0 | 59.800 | None |
| 3 | 0.1 | 0.25 | 60.0 | 59.750 | None |
| 3 | 0.2 | 0.3 | 60.0 | 59.700 | None |
| 5 | 0.05 | 0.25 | 60.0 | 59.750 | None |
| 5 | 0.1 | 0.35 | 60.0 | 59.650 | None |
| 5 | 0.2 | 0.4 | 60.0 | 59.600 | None |
| 10 | 0.05 | 0.4 | 60.0 | 59.600 | None |
| 10 | 0.1 | 0.45 | 60.0 | 59.550 | None |
| 10 | 0.2 | 0.55 | 60.0 | 59.450 | None |

## Why a LEFT edge must exist (structural, not fitted)

- **mu -> 0** (no contention): q -> 1, so the aligned loss M0(1-q) -> 0 while the right-hand side stays Lambda*thr > 0.  **No onset** -- spreading cannot help when nothing collides.  This is the edge the probe measures: it sits at mu_min and RISES with K_max and with thr.
- A right edge is expected in the limit mu -> infinity (saturation): q(Lambda/K) -> 0 too, so the condition degenerates to w0(phi*) = thr, and since w0 >= 1/K an onset then needs thr >= 1/K.  **Honest status**: within the swept grid (mu <= 60.0) the onsets found at high mu are DEGENERATE -- phi* pins at the boundary 1.0 rather than moving inward (degenerate: True), so the closure is asymptotic and this probe does NOT demonstrate it.  The claim carried forward is the LEFT edge only.

## Structural conditions (necessary)

| id | condition | if absent |
|---|---|---|
| C1 | aligned phase | random phase = phi 0 (fully spread) => no onset |
| C2 | periodic arrivals | arrivals have no frame structure to concentrate on |
| C3 | shared contention pool | no cross-device interference => no collapse |
| C4 | BOUNDED retransmission | no_cap => q = 1 => collapse vanishes (R209-A) |
| C5 | no clock randomisation | random phase = phi 0 => no onset |

**Transferable claim (what this probe does support)**: the onset depends on the platform only through the dimensionless group mu = Lambda/(K*N_CTU) together with (K_max, thr), and a collapse onset requires mu above a threshold mu_min that RISES with the retransmission cap.  Any system with an aligned time lattice, periodic arrivals and a shared contention pool with a FINITE retry cap sits in the same picture.  The production 5G-TSN configuration sits at mu = 0.777.  This is a parameterised prediction, not a measurement of other systems -- each instantiation is a falsifiable target for future work.

Generated 2026-09-14T21:03:06.
