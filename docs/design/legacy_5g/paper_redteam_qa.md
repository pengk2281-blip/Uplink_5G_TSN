# Appendix Q&A — Red-team questions answered with data (standard §11)

> Status: 2026-09-11 (manuscript v4.0 / standard v0.17; Q11 refreshed and Q13
> added after C8/R190; Q4 refreshed after R192 — threshold-free rule + measured
> online estimator — and after R193 — observation-corruption robustness;
> 2026-09-11 v4.0 同步：全部正文节引用改 v4.0 编号，Q13 增话系诚实条款——交换
> 论证技术属经典类型，新颖性主张在模型塌缩 + 逐位达优 + 容量证书，非证明技术
> 本身).
> Each answer cites the
> registered probe {Rxxx}, the manuscript section and the authoritative log.
> Convention: e2e = `e2e_success[aos_cqf]`, paired t-95% CI over seeds 42..46,
> 300 sf unless stated; "aligned base" = gb enhanced slot-0 levers-off;
> "phi0" = the same seed's phi=0 event-only anchor under the conserved
> generator (budget_constant, R170).

---

## Q1. 混合流的到达强度是否与 phi=0 完全一致？请给出守恒证据图。

**A1 (conservation is expectation-level, audited per seed and per grid).**
The legacy generator over-generates because it uses `1/E[period]` instead of
`E[1/period]` (+6.4% at phi=0.25 to +25.0% at phi=1.0, {R170}).  The audit
generator sets `n_periodic = round(phi*lambda0/0.62)` so every grid point is
matched to the same-seed phi=0 anchor at expectation level {R170}.  Measured
deviations (5-seed mean of per-subframe arrival count vs the same-seed phi=0
anchor): R173@300sf heavy beta -0.2..+2.4% / poisson -0.6..+1.3%; R177@1000sf
heavy beta -0.42/+1.46/+2.16%, poisson -0.65/+1.02/+1.45% (CIs contain 0,
±3% envelope); R180@300sf light/mid 10k/25k +2.4%..-5.7% (worst cell
mid-poisson phi=1.0; every verdict is a same-seed paired difference, so
seed-level drift cancels).  Per-cell audit rows and per-seed deviations are
saved in every gate JSON (`audit.mean_per_sf`), and Fig.12 (heavy 7-point
grid) and Fig.14 (light/mid/heavy frontier) show the e2e responses on the
same conserved generator.  Sources: `artifacts/legacy_5g/logs/perturb_load_phase_control.json`,
`artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json`,
`artifacts/legacy_5g/logs/perturb_static_e2e_gate_1000sf.json`,
`artifacts/legacy_5g/logs/perturb_load_dimension_gate.json`, manuscript §II-B/§III-A.

## Q2. 周期流全部对齐 slot 0 是否人为构造？随机相位/抖动下损失还剩多少？

**A2 (alignment is the *original claim's* configuration, and the phase
control isolates it).**  Slot-0 alignment is exactly the placement used by the
reproduced "periodicity blindness" claim {R170}; it is not an artefact of our
choice but the audited hypothesis.  The four phase modes draw the *same* flow
counts per (scenario, phi, seed), so column differences are purely
attributable to placement {R170}.  Under structure-blind random per-device
offsets the aligned loss disappears everywhere: Beta *exceeds* its phi0 anchor
by +18..+31% across phi (random-base e2e +1109+-85 over SRp at Beta phi=0.75),
Poisson stays within -5.4% of phi0 (and -2.3% at phi=0.75); the jitter column
(random per-burst phase jitter) provides the same spreading control {R171,
R173, Fig.12}.  Conclusion: phase placement, not load or traffic family, is
the operative factor; "aligned domain" is a deployment configuration, not a
generator accident (manuscript §II-C/III-C/§VII-B).

## Q3. 已知周期表后，为什么不直接用确定性配置授权/时分错峰？学习层的增量 e2e 价值是多少（vs ctrl_stg）？

**A3 (R179 quantitative answer; learning layer ablative).**  (i) Knowing the
periodic table is necessary but not sufficient: dedicated grants at slot 0
(`det_hi_align`) remove all periodic 5G losses yet e2e still saturates at the
TSN slot-0 bound 2700+-0 flows (Beta phi=1.0 and Poisson phi=1.0), because
the binding constraint moves to the TSN arrival burst (B1-1: aligned residual
with 5G loss removed stays -838+-28 Beta / -2086+-26 Poisson at phi=1.0).
(ii) Deterministic time-offset delivery (`det_hi_bal`) is the strict upper
bound of the SRp family: it exceeds SRp by +969+-46 (Beta) / +1046+-47
(Poisson) at phi=0.75 and reaches the phi0 level at Beta phi=1.0 (-150+-96,
CI-inclusive of 0) and Poisson phi=0.75 (-42+-85), with a residual TSN-side
gap in the all-periodic Poisson cell (-1405+-83).  (iii) The learning layer
adds at most +4.3% e2e over static SRp at its training point (R175: Beta
phi=0.75 +152 flows/+4.3%, Poisson phi=0.75 +94/+2.6%) and turns negative at
Poisson phi=1.0 (-373 flows, -12.4%); versus the production aligned agent the
deterministic SRp row gains +18.8%/+19.4% {g5}.  Sources: R179 /
`artifacts/legacy_5g/logs/dedicated_grant_summary.json`, R175, manuscript §III-D/IV-A/IV.

## Q4. phi 在部署中如何获得？估计误差 0.1 时方案性能如何？阈值 0.5 两侧是否悬崖？

**A4 (phi is a configuration fact under template B; the online estimator is
now measured and the rule no longer needs it; the cliff is
quantified).**  The mechanism's input is the periodic class table, which the
gNB owns (CG Type 1 RRC / Type 2 DCI) or can recover from per-device arrival
history — and that recovery is itself a measured result (R192, §VII-B): a
per-device lattice classifier on the contention-side (pre-decode) arrival
process classifies every device exactly (0 FP / 0 FN over 150 replays, both
laws x three tiers x phi 0..1), the estimated periodic arrival share has
error 0.0000 at both W=100 and W=300, and the (period, slot) census is exact;
a 100-subframe (100 ms) window recovers the ensemble share under both laws
(30-subframe windows read the local share under the bursty Beta law, mean
+0.35 — honest operating guidance).  The reading is invariant to the deployed
phase table.  Observation corruption is measured, not assumed away (R193):
under independent per-arrival drops or +-1 mis-stamps the exact rule is
brittle exactly as its form predicts (device recall 0.297 / 0.333 at a 5%
drop / mis-stamp rate; precision 1.0 under every arm — the density window
keeps excluding event devices), while a tolerant form of the same observable
(modal residue >= 0.75n, density window [0.55, 1.05] W/p) keeps precision
1.0 and recall 1.0 up to 20% drops, recall >= 0.99 up to 10% mis-stamps, and
a drop-arm phi error of exactly 0.000 (uniform loss cancels in the share
ratio); its honest boundary is registered — at 20% mis-stamps the
100-subframe reading fails for small populations (27/150 replays exceed
0.10, worst 0.382 at the light tier) and recovers with the window (300
subframes: 148/150 within 0.10, worst 0.143) — and a systematic
+1-subframe clock offset is bitwise harmless.  Moreover, under the R192 dominance closure the static-track
rule is threshold-free — ABP is never significantly worse than the aligned
base on the full 24-block (law x tier x phi) grid (21 SIG+, 3 ns, 0 SIG-;
only negative mean -17.2+-50.3, noise-level) and a bitwise no-op at phi=0 at
every tier — so the mechanism consumes no phi at all and estimation error has
zero decision cost by construction; the old threshold table's counterfactual
cost is quantified (up to +997+-74 foregone at Beta heavy phi=0.5; a +-0.2
error near a threshold flips up to +631+-110, Poisson mid phi=0.5).  The
regime boundary remains a *function of a configurable share*: on Beta (heavy
50k) the aligned loss is not significant at phi=0.5 (+0.3%) and collapses by
phi=0.75 (-19.4%); on Poisson the aligned loss is already significant at
phi=0.25 (-3.3%) and grows monotonically (-13.1% at phi=0.5) — so the "cliff"
is real only on Beta and sits inside (0.5, 0.75], while Poisson degrades
continuously (R173/R176 7-point grid, Fig.12).  The load frontier (R180,
Fig.14) shifts the Beta onset to phi=1.0 at 10k devices and phi=0.75 at
25k/50k; Poisson onset shifts to phi=0.75 at 10k and phi=0.5 at 25k/50k.  A
phi-placement rule (production agent / SRp / spreading) is exercised at the
working point in Table V.1.  Execution robustness of an
already-chosen SRp is quantified by R181 (manuscript Table V.2): at c=0.9
coverage the rule is never significantly worse than perfect execution (paired
differences exclude 0 only in the positive direction in three of four cells),
one-quarter coverage already captures 0.90-0.94 of the full repair and half
coverage reaches or exceeds it (1.07-1.17), while mis-choosing the scheme
(production instead of SRp at aligned phi=0.75) costs -558+-77 / -600+-175
and zero coverage (c=0) lands at the same no-mechanism level (2947+-184 /
3171+-195) — not executing the mechanism at all is the expensive failure
mode, while any partial execution from c=0.25 up already captures >=0.90 of
the repair; execution of a rule, not estimation of phi, is therefore the
binding practical risk.

## Q5. 模型选择为什么用 5G 侧指标？phi=0.5/Poisson 的 e2e 排序反转如何解释？

**A5 (dual-track accounting, no single-metric selection).**  Every cell
reports the 5G decoded count (gb) *and* the e2e flow count under the AoS-gated
CQF bridge (dual-column reporting, §II-E); the agent rows are evaluated with
both, and the mechanism verdicts are made on e2e.  The e2e orderings can
differ from the 5G ordering because the TSN bridge is the second bottleneck:
e.g. at high phi the aligned 5G collapse and the slot-0 TSN arrival burst
stack, so a scheme that repairs only the radio (dedicated grants at slot 0,
2700+-0) still saturates at the bridge (R179), while phase spreading that
relieves both sides reaches ~4538/4529 flows at phi=1.0 (R173).  The
phi=0.5/Poisson inversion cases follow from AoS-gate eviction of stale
bursts — the bridge, not the radio, binds (§VI-B, R179).  Model selection
criteria are documented per track; the learning layer is reported ablatively
and its 5G-selected checkpoints are re-gated on e2e in R174/R175.

## Q6. "oracle 零残差"是否只是在 5 个离散点对 3 条自研曲线取 max？genie 上界是多少？

**A6 (no max-over-own-curves oracle is claimed).**  The paper never uses an
oracle that selects among own schemes.  Two *measured, independently
motivated* upper references exist: (i) structure-blind random per-device
offsets (R173, a physical placement, not a curve fit — Beta phi=0.75
4633+-136 / Poisson 4677+-153 e2e) and (ii) the deterministic time-offset
dedicated-grant ceiling `det_hi_bal` (R179, 4493+-71 / 4744+-84 at phi=0.75),
which exceeds SRp with CI excluding 0 and is itself below random spreading at
high Poisson phi (bounding what a "periodic-table upgrade" can buy before the
TSN side binds).  Neither is a fit to our curves; both are independent
baselines on the same conserved generator.  An even higher "genie" (e.g.
lossless 5G + ideal TSN gate) is explicitly out of scope and is not used to
inflate SRp's gap.

## Q7. phi=1.0（纯周期，工业 TSN 主场景）为什么修复后仍比 phi=0 低 23-39%？方案适用域的上限在哪里？

**A7 (two stacked bottlenecks, quantified split).**  At phi=1.0 the aligned
5G collision collapse alone removes ~68%/77% of flows (Beta/Poisson,
R173/R176; 1000sf confirmation -69.5%/-77.3%, R177).  SRp removes the 5G-side
loss (5G decoded 3859/3883) but the residual e2e gap vs phi0 is -15.8%/-37.2%
(300sf; -16.7%/-37.9% at 1000sf) because the *TSN slot-0 arrival burst*
saturates the bridge: dedicated grants with slot-0 delivery saturate at
2700+-0 for both scenarios, while the identical radio with offset delivery
(det_hi_bal) reaches 3388/3381 — the 688/681-flow gap is purely TSN-side
(R179).  Applicability upper bound (stated): no contention-based scheme
reaches the event-only level on all-periodic Poisson; only phase/delivery
spreading does, and even the deterministic ceiling retains a -1405+-83
Poisson residual.  On Beta the mechanism restores the anchor fully through
phi=0.75 and keeps the pure-periodic residual at -15.8%.  (§VI, Fig.12/14.)

## Q8. 300sf x 3run、单训练种子的结论在 1000sf x 10run、3 seed 下是否保持？给 CI。

**A8 (300sf verdicts replicate at 1000sf x 5 seeds within <=1 pp; RL single
seed is ablative by design).**  The main-verdict cells (aligned base / SRp /
random at phi=0.5/0.75/1.0 x Beta/Poisson) were upgraded to 1000 sf x 5 seeds
(5000 sf-equivalent per point, R177, 100 cells, wall 1107 s): Beta phi=0.75
aligned base -20.2% (-2400+-215), SRp -11+-268 (full recovery), random
+3567+-428 (+30.1%); Poisson phi=0.75 base -36.2% (-5791+-110), SRp -22.9%
(-3654+-202), random -420+-355 (within noise of phi0); relative differences
vs the 300sf grid are <=1 pp at every decision cell.  The agent track is
reported ablatively with seed-42 3-run evaluations (labelled), and standard
G3 makes a 3-seed RL retrain matrix mandatory only if the layer is claimed as
a gain — it is not (§IV-A).  All static mechanism claims use 5 seeds 42..46.

## Q9. 遮挡负结果是否被 SINR 阈值抽象与"保锚 <=1pp"自设门限制？真实 LLR/软合并下结论是否仍成立？

**A9 (negatives are structural, not tuning artefacts; boundary stated).**
R154/R165/R166 were pre-registered fixes for the reproduced blockage channel
and failed for structural reasons: deep blockage (12 dB) leaves the collapse
mass in `gf_sinr_failed` flows that never gain GB eligibility; chase combining
as coherent power-summing violates the 0 dB overreach bound (+6.5 pp vs the
1 pp limit) whenever the 12 dB gain is meaningful, because the production
`gb_failure_filter = collision_only` admits only collision-failed flows; and
unconditional eligibility expansion recovers ~0 at 12 dB while overreaching
at 0 dB (+2.3..+6.9 pp) because SINR-failed copies are individually weak
(6.1-7.5% vs 16.7-18.6% single-copy success).  These cells are flagged as
audit-before (legacy-generator) controls and are orthogonal to the conserved
traffic claims.  The SINR-threshold abstraction is listed as a limitation
(§VII-C item 2): LLR/soft-combining would change absolute link numbers, which is
why no mechanism claim is made on absolute blockage performance; the
mixed-traffic alignment claims are phase/load effects on the reproduced
physical layer and are stated as specific to its parameter set (§VII-C item 7).

## Q10. light 场景为什么只在 φ>=0.75..1.0 才失配、坍缩深度为何随人口加深？

**A10 (R180 load frontier; the mismatch is a (load, burstiness, phi)
boundary, not a heavy-only property).**  Light (10k), mid (25k) and heavy
(50k) were run on the same conserved generator, phase controls and seeds
(300 sf, R180, 260 cells).  Collapse onset phi* (aligned rel mean <= -10%,
CI excluding 0, vs each population's own phi0) moves left as the population
grows: Beta 10k phi*=1.0 (-16.6%+-9.1) vs 25k/50k phi*=0.75 (-18.7%+-5.5 /
-19.4%); Poisson 10k phi*=0.75 (-11.9%+-1.6) vs 25k/50k phi*=0.5 (-16.9%+-1.5
/ -13.1%+-1.1).  At the phi=0.75 working point mid already equals heavy (Beta
-18.7% vs -19.4%; Poisson -35.9% vs -36.1%) while light stays in the no-cliff
band (-4.7%+-4.8 Beta).  The phi=1.0 depth grows monotonically with the
population (Beta -16.6 / -50.6 / -68.1%; Poisson -26.5 / -62.4 / -77.3%).
Interpretation: heavier populations saturate the shared grant-free pool
earlier, so the same aligned slot-0 burst causes proportionally more 5G
collisions and TSN stale evictions; the light cell only enters that regime at
phi>=0.75..1.0.  Sources: `artifacts/legacy_5g/logs/perturb_load_dimension_gate.json`,
`artifacts/legacy_5g/logs/load_dimension_summary.json/md`, Fig.14.

## Q11. AoS 门 0/31k 空转下，本文 e2e 结果与 CQF 有何区别？桥上是否有任何主动策略？

**A11 (AoS admission is idle; the bridge's active lever is the SERVICE
ORDER, and it is provably optimal — refreshed after C8/R190).**  Every gate
cell records both CQF-only and AoS-gated CQF (`e2e_cqf_eq_aos` flag); on the
conserved grid the AoS *admission* gate does not bind because decoded flows
are either fresh enough or already rejected at the radio/bridge deadline
({R149/R151}; audit-before controls and blockage negatives).  Two earlier
audit rounds additionally closed the other admission-shaped levers:
injection-time gating moves e2e by +0.02% {R150}, and a WCTT-style bound on
gateway wait is vacuous (measured W <= 2 in every regime, {R187}).  The
bridge is NOT therefore strategy-free: its service order under inflow beyond
capacity is a real lever, and the paper's C8 mechanism is exactly there —
freshness-aware EDF injection (effective expiry = min(gateway arrival + 2,
e2e deadline), ascending), which restores +753+-16 / +451+-19 e2e on the
heavy production cells with zero late injections and zero purges (pure
ordering), is provably optimal for the slotted batch-service bridge model
(Theorem 1, exchange argument) and attains the offline matching optimum
bitwise (40/40 cells, {R190}); the residual is a strategy-independent
capacity certificate.  The title leads with the audited collapse and its
deterministic arrival-balanced repair; the bridge-ordering result is the
second named mechanism (§V), each with quantified boundary and
complexity (§V/§VII-B) — no overclaim of an AoS/CQF admission gain.

## Q12. 复杂度与信令增量是多少？相对原方案的实际部署代价？

**A12 (O(P) static config; no per-subframe inference; CG-native
signalling).**  SRp = one periodic-class placement computed on membership
change, O(P) in the number of periodic devices, plus a gNB-side demand-aware
per-CG budget split (no UE change); signalling is one RRC (CG Type 1) or DCI
(CG Type 2) offset at set-up, no per-burst grants (§VII-A/B).  The agent track
is ablative: one 2-hidden-layer MLP forward pass per device per subframe if
deployed, training ~1.2 h/model (R161) or ~2.7 h/model for the budget
retrains (R175), not required for the mechanism claim.  The full evidence
chain re-runs in minutes per probe (see `artifacts/legacy_5g/logs/repro_time_table.md`, R170-R180)
via `extensions/legacy_5g/tools/run_templateB_repro.py` (G9).  Deployment cost vs the production
baseline is therefore one configuration field per periodic CG plus a resource
split — the same MAC/GF machinery with a placement change, verified bitwise
by the identity checks {R170/R173}.

## Q13. f-EDF 是不是教科书 EDF 的直接套用？

**A13 (no: different model, own optimality argument, and a capacity
certificate classic EDF does not provide).**  Classical EDF optimality
([RW33] Liu & Layland 1973; [RW34] Dertouzos 1974) is for preemptive
uniprocessors under feasible load; the bridge here is a *slotted batch
server* (one batch of C flows per slot, no intra-slot order) with a *dual
hard constraint* — the CQF freshness window (2 slots from gateway arrival)
and the e2e deadline — which collapse into a single effective expiry only
because the window binds first for essentially every flow (measured
deadline-miss = 0 and purge ~ 0, {R188/R189}).  Three things are new
relative to the textbook: (i) the model reduction itself (batch-slotted,
dual-constraint, agreeable deadlines — §V); (ii) an exchange-argument
optimality proof for that model — the exchange technique is of the
classical type and is claimed as such; the increment is the model it runs
on and the bitwise attainment, verified against the offline
bipartite-matching optimum on 40/40 cells — including the *overload* regime
the classical feasibility assumption excludes ({R190}); (iii) a capacity-loss certificate
(arrivals minus matching optimum, Hall/min-cut) that turns the residual into
a strategy-independent bound: no ordering, admission or learning policy at
the bridge can recover any part of it (1285/1406 flows at the phi=0.75
working point).  The reproduced paper's own claim that queue order is
"inconsequential" (L168-170) is true only at capacity; the paper quantifies
exactly where it stops being true.  Sources: `docs/design/legacy_5g/fedf_optimality_R190.md`,
`artifacts/legacy_5g/logs/r190_fedf_optimality_verify.json`, manuscript §V.

---

*All numbers trace to the logs listed above; G0 keeps every claim-critical
token of the manuscript in exact agreement with those logs (392 tokens, 0
diffs, `extensions/legacy_5g/tools/verify_manuscript_numbers.py`; Q13 numbers share the R190
source registered in standard §15.4 item 10).*
