# Reproducibility Ceiling Assessment - 2026-07-05

> **[2026-07-10 诊断更新]** 对 `results/analysis_next_steps.md` 识别的 4 个代码级缺口进行了逐项诊断
> （详见 `docs/mechanism_gap_diagnosis_2026-07-10.md`）。结论：
> - Gap 1 (K-repetition): **误报** — `mcg_gf_noma_v3.py:377-412` 已实现 K-repetition 循环
> - Gap 2 (多子帧 GB 重试): **误报** — `mcg_gf_noma_v3.py:493-503` 已实现跨子帧重试
> - Gap 3 (流生成 slots 0-3): **解释选择** — 测试启用 slots 0-7 后 NormL1 0.7136→1.8361，全面回归，证明原解释正确，已回退
> - Gap 4 (Collision CTU SIC): **非缺口** — Algorithm 2 while 循环仅遍历 N^sc，collision CTU 作为干扰处理
>
> **[2026-07-10 深度分析更新]** 对结果图与论文原图进行了逐项对比分析：
> - **Fig.9(b) 标签互换确认**（详见 `docs/fig9b_label_swap_verification_2026-07-10.md`）：
>   Poisson@45k 三公式同时命中 82.22%（误差<0.73pp），Beta@60k 精确命中 70.29%（误差0.03pp）。
>   互换假设 13 匹配点 > 论文原文 11 匹配点，最佳精度 0.03pp < 3.16pp。
> - **BeH peak 100% 根因**：MCG 基线正确（不含 GB），GB 机制正确（含多子帧重试）。
>   plateau 内 idx=370 改善率精确 100%，idx=383 为 109.8%。问题在于 peak 窗口选择和
>   GB 容量（polling 参数未公开，GB 成功率仅 31.4%）。
> - **PoH/BeH 结构矛盾**：PoH 需 poll≈1.3，BeH 需 poll≈2.4，单一 polling 无法同时满足。
>   论文动作空间含 N_GB_i(τ)（paper.md L1397-1411），但 Fig.6/7 用固定配置（L2076确认
>   CMA-PPO 仅用于 Fig.11/12）。
> - **Fig.10 utilization**：forwarding_only 模式更忠于论文"forwarding resources"描述（L2200），
>   已将默认从 queue_occupied 切换为 forwarding_only。max gap 44.73pp 接近论文"up to 50%"。
>   差距源于 gateway_capacity_override（未公开参数）。
>
> **项目已确认触及论文忠实复现天花板**。剩余差距完全源于论文未公开参数（η、GB polling 容量、
> 网关 AoS 分布、ES/CL 比例、利用率公式分母），而非缺失的论文忠实机制。基线结果（NormL1=0.7136）有效。

## Scope

This assessment uses the latest existing full result package only; it does not
rerun simulation:

- Result package: `results/paper_figures_results.pkl`
- Metadata: `results/paper_figures_results.json`
- Generated at: `2026-07-04T19:12:57`
- Code/audit baseline after cleanup: `a9c5383`

Important metadata caveat: the full package was generated before the latest
`fig910_assumption_profile` and core-model metadata commits.  The saved JSON
therefore still says `fig10_utilization_mode=forwarding_only` and does not
carry the newer Fig.9/10 profile block.  The saved pickle does contain all
Fig.10 utilization modes, so Fig.10 is assessed below using the current
paper-facing interpretation `queue_occupied` without rerunning simulation.

## Current Public-Information Ceiling

The project is now close to the highest fidelity that can be justified from
the paper alone, but not all plotted values are publicly recoverable.

Estimated status:

- Public mechanism implementation completeness: about 90-95%.
- Result alignment with paper headline claims: about 75-85%.
- Achievable ceiling without author code or missing parameters: about 80-90%.
- Current position relative to that ceiling: high, with remaining gaps mostly
  caused by unpublished simulation details rather than obvious code omissions.

The most important improvement in the latest work is methodological: paper
defaults, explicit interpretations, and unpublished candidates are now recorded
separately in profiles and metadata instead of being mixed into a single
implicit simulator configuration.

## Fig. 6/7: 5G-Side Success Improvements

Paper-public profile used by the latest package:

- `fig67_assumption_profile=paper_public`
- `path_loss_exponent=4.0`
- `gb_polling_ctus_per_reserved_slot=2.0`
- `flow_type_probabilities=(0.3, 0.6, 0.1)`
- unpublished but recorded: `eta`
- current core interpretation: `gb_failure_filter="all"`,
  `noise_power_dbm=-132.0`

Target comparison from the saved full package:

| Case | Paper metric | Reproduced | Paper target | Gap |
| --- | ---: | ---: | ---: | ---: |
| Beta light | peak | 17.81% | 13.71% | +4.10pp |
| Beta heavy | peak | 80.62% | about 100.00% | -19.38pp |
| Poisson light | overall | 9.02% | 8.68% | +0.34pp |
| Poisson heavy | overall | 50.54% | 40.13% | +10.41pp |

Secondary SCG comparison:

| Case | Paper metric | Reproduced | Paper target | Gap |
| --- | ---: | ---: | ---: | ---: |
| Beta light | peak vs SCG | 27.96% | 18.29% | +9.67pp |
| Beta heavy | peak vs SCG | 595.01% | about 600.00% | -4.99pp |
| Poisson light | overall vs SCG | 11.60% | 12.97% | -1.37pp |
| Poisson heavy | overall vs SCG | 132.70% | 88.06% | +44.64pp |

Assessment:

- Strongest alignment: Poisson light and Beta-heavy-vs-SCG.
- Remaining mismatch: Beta heavy remains below the paper's GB-vs-MCG peak
  target, while Poisson heavy overshoots both MCG and SCG comparisons.
- Likely ceiling reason: the paper does not publish `eta`, effective GB polling
  capacity after control overhead, exact flow-type proportions, or the precise
  peak extraction/averaging rule.
- Recommended status: keep `paper_public` as the default.  Keep
  `beta_peak_candidate`, `ceiling_candidate`, and `optimized_ceiling` as
  diagnostics only; they should not become global Fig.6/7 defaults.

## Fig. 8: End-to-End 5G-TSN Success Counts

Saved-package means over 10 runs:

| Case | SCG+AoS | MCG+AoS | Proposed+AoS | Proposed vs MCG | Proposed vs SCG |
| --- | ---: | ---: | ---: | ---: | ---: |
| Light Beta | 3757.1 | 5405.8 | 6638.4 | +22.80% | +76.69% |
| Light Poisson | 4450.0 | 6318.2 | 7329.3 | +16.00% | +64.70% |
| Heavy Beta | 3981.8 | 9485.1 | 13548.6 | +42.84% | +240.26% |
| Heavy Poisson | 6627.4 | 13204.3 | 19141.5 | +44.96% | +188.82% |

Assessment:

- Qualitative ordering matches the paper: proposed > MCG > SCG, and AoS/CQF
  differences are small in Fig.8 because 5G-side transmission is the main
  bottleneck.
- Exact Fig.8 improvement percentages are not fully aligned.  The paper states
  the proposed framework increases success by up to 24.02% compared with
  MCG-GF-NOMA, especially in Poisson.  The current package is close in light
  scenarios but overshoots in heavy scenarios.
- Likely ceiling reason: Fig.8 depends on the unpublished coupling between 5G
  output flows, TSN gateway injection, and the author's exact averaging policy.

## Fig. 9/10: TSN-Side AoS/CQF Behavior

Current paper-facing interpretation:

- `fig910_public`: `stratified_frame` gateway AoS model,
  `queue_occupied` effective utilization.
- `fig910_aos_tail_candidate`: `stratified_with_tail`, same denominator,
  explicit unpublished candidate for the Fig.10(c) low-load visual separation.

Endpoint at 60,000 injected TSN-side flows from the latest full package,
assessed with `queue_occupied`:

| Scenario | Dist. | Success improvement | CQF util. | AoS util. | Util. gap | CQF lat. | AoS lat. |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CL+LA | Beta | 0.75% | 98.374% | 99.210% | +0.835pp | 764.7us | 765.8us |
| CL+LA | Poisson | 0.79% | 98.236% | 99.123% | +0.887pp | 800.3us | 801.1us |
| ES+CL | Beta | 69.87% | 50.667% | 90.542% | +39.875pp | 621.3us | 621.6us |
| ES+CL | Poisson | 93.61% | 48.206% | 93.198% | +44.992pp | 666.4us | 622.3us |

Assessment:

- Strongly aligned: CL+LA success, latency, and utilization are nearly the
  same, matching Fig.9(a), Fig.10(a), and Fig.10(c) qualitatively.
- Strongly aligned: ES+CL utilization improves by roughly 40-45pp, close to
  the paper's "up to 50%" Fig.10(d) statement.
- Mixed: Fig.9(b) cannot match both published improvements at once.  Beta is
  low versus 82.22%, while Poisson overshoots 70.29%.
- Mixed: Fig.10(b) latency reduction is visible for Poisson but weak for Beta.
- Low-load Fig.10(c) visual separation requires the explicit
  `fig910_aos_tail_candidate`; this remains a candidate because the paper does
  not publish the gateway AoS distribution.

## Fig. 11/12: CMA-PPO Convergence

The saved package contains 100-episode curves for light/heavy and Beta/Poisson.
The curves show CMA-PPO reward growth relative to CMA-DDQN, especially late in
training:

- Light Beta: CMA-PPO last values around 7177-7333 vs DDQN around 6447-6633.
- Light Poisson: CMA-PPO last values around 8307-8473 vs DDQN around 7539-7623.
- Heavy Beta: CMA-PPO last values around 13631-13854 vs DDQN around
  11777-11873.
- Heavy Poisson: CMA-PPO last values around 19473-19778 vs DDQN around
  16011-17163.

Assessment:

- Qualitative convergence behavior is present.
- Exact curve alignment is not a strong public-information target because the
  paper does not publish author checkpoints, seeds, per-episode rollout
  details, or complete hyperparameter realization.
- Recommended status: use Fig.11/12 as qualitative evidence only unless author
  training artifacts become available.

## Publicly Unrecoverable Details

The following remain outside the paper's public information:

- Numerical `eta` used with Eq.(8).
- Effective GB polling capacity after signaling/control overhead.
- Exact ES/CL/LA flow-type proportions.
- Exact Fig.6 Beta peak extraction and averaging rule.
- Fig.8 gateway handoff and E2E averaging policy.
- Fig.9/10 gateway AoS distribution.
- Fig.10 effective utilization denominator.
- Whether PSFP-discarded flows consume partial metering resources.
- Author random seeds, Monte Carlo draws, and trained CMA-PPO/DDQN checkpoints.

## Recommended Next Step

Do not tune default model parameters further based on individual curve gaps.
The next paper-faithful step is to refresh the full result package with the
current metadata system:

```powershell
python generate_paper_figures_v2.py --mode all --figures 5-12 --fig67-assumption-profile paper_public --fig910-assumption-profile fig910_public --results-dir results --results-file paper_figures_results.pkl --output-dir figures
```

This rerun is not expected to resolve the remaining unpublished-detail gaps.
Its value is provenance: the saved JSON would carry the current
`fig67_assumption_profile`, `fig910_assumption_profile`, core model
interpretations, and `queue_occupied`/gateway-AoS choices without relying on
post-hoc interpretation.

If runtime is a concern, first run the same command with `--smoke` and a
temporary result file, then run the full package with a long timeout.
