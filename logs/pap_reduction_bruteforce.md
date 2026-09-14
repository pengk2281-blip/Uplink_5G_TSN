# R208 -- brute-force audit of the PAP hardness reduction

Exhaustive enumeration of every frame-phase (K=1) and slot-phase (phi=0, K=m) map on small instances; the claim under test is the two-sided equivalence, not one direction.

| m | items | solvable | expect | frame-dim = mF(B) | slot-dim = mF(B) | convex ok | equivalence |
|---|---|---|---|---|---|---|---|
| 2 | 33 33 34 33 33 34 | True | True | True | True | True | True |
| 2 | 31 31 31 31 31 45 | False | False | False | False | True | True |
| 3 | 33 34 33 33 34 33 33 34 33 | True | True | True | True | True | True |
| 3 | 33 33 33 33 33 33 33 33 36 | False | False | False | False | True | True |

all cases verified: **True**

Generated 2026-09-14T20:08:00.
