"""诊断 Fig.6/7 峰值改善 vs 论文期望.

论文:
- Fig.6(a) Light Beta: +13.71% (vs MCG), +18.29% (vs SCG) — "at the flow peak"
- Fig.6(b) Heavy Beta: "more than about one and six times at the flow peak"
  = +100% (vs MCG), +600% (vs SCG) — 峰值处 GB ≈ 2× MCG
- Fig.7(a) Light Poisson: +8.68% (vs MCG), +12.97% (vs SCG) — "for all subframes"
- Fig.7(b) Heavy Poisson: +40.13% (vs MCG), +88.06% (vs SCG) — "for all subframes"

当前实现 (NON-SIC GB + Round 21 fix) 平均改善:
- Light Beta:      +11.56% (paper +13.71%)  OK
- Light Poisson:   +5.77%  (paper +8.68%)   偏低
- Heavy Beta:      +24.89% (paper +100%!)   严重偏低 4x
- Heavy Poisson:   +19.83% (paper +40.13%)  偏低 2x

关键问题: Heavy 场景平均改善远低于论文. 检查峰值改善是否匹配.
"""
import numpy as np
from generate_paper_figures_v2 import run_5g_for_figure

np.random.seed(42)

scenarios = [
    ("beta", "light", "Light Beta", 13.71, 18.29),
    ("poisson", "light", "Light Poisson", 8.68, 12.97),
    ("beta", "heavy", "Heavy Beta", 100.0, 600.0),  # "more than one time"
    ("poisson", "heavy", "Heavy Poisson", 40.13, 88.06),
]

print("=" * 100)
print("Fig.6/7 峰值改善诊断 (NON-SIC GB + Round 21 fix)")
print("=" * 100)

for dist, scen, label, paper_mcg, paper_scg in scenarios:
    print(f"\n--- {label} ---")
    np.random.seed(42)
    result = run_5g_for_figure(
        distribution=dist,
        scenario=scen,
        num_subframes=1000,
        num_runs=1,
        track="agent",
        models_dir="models",
    )

    gb = np.array(result["gb_enhanced"])
    mcg = np.array(result["mcg_no_gb"])
    scg = np.array(result["scg"])
    flow_counts = np.array(result["flow_counts"])

    # 整体平均
    gb_total = gb.sum()
    mcg_total = mcg.sum()
    scg_total = scg.sum()
    avg_improv_mcg = (gb_total - mcg_total) / mcg_total * 100 if mcg_total > 0 else 0
    avg_improv_scg = (gb_total - scg_total) / scg_total * 100 if scg_total > 0 else 0

    # 峰值窗口 (与代码一致: Beta 用 0.4*T, Poisson 用 argmax)
    if dist == "beta":
        peak_idx = int(0.4 * len(flow_counts))
    else:
        peak_idx = int(np.argmax(flow_counts))
    window = 5
    lo = max(0, peak_idx - window)
    hi = min(len(flow_counts), peak_idx + window + 1)

    gb_peak = np.mean(gb[lo:hi])
    mcg_peak = np.mean(mcg[lo:hi])
    scg_peak = np.mean(scg[lo:hi])
    flow_peak = np.mean(flow_counts[lo:hi])
    peak_improv_mcg = (gb_peak - mcg_peak) / mcg_peak * 100 if mcg_peak > 0 else 0
    peak_improv_scg = (gb_peak - scg_peak) / scg_peak * 100 if scg_peak > 0 else 0

    # 最大瞬时改善 (单子帧)
    valid = mcg > 0
    if valid.any():
        instant_improv = (gb[valid] - mcg[valid]) / mcg[valid] * 100
        max_instant_idx = np.argmax(instant_improv)
        max_instant = instant_improv[max_instant_idx]
        max_instant_subframe = np.where(valid)[0][max_instant_idx]
    else:
        max_instant = 0
        max_instant_subframe = -1

    print(f"  峰值窗口子帧: {lo}-{hi} (中心 #{peak_idx}), 峰值到达流数: {flow_peak:.1f}")
    print(f"  峰值处 GB={gb_peak:.1f}, MCG={mcg_peak:.1f}, SCG={scg_peak:.1f}")
    print(f"  峰值改善: vs MCG={peak_improv_mcg:+.2f}% (paper {paper_mcg:+.2f}%), vs SCG={peak_improv_scg:+.2f}% (paper {paper_scg:+.2f}%)")
    print(f"  整体平均: vs MCG={avg_improv_mcg:+.2f}%, vs SCG={avg_improv_scg:+.2f}%")
    print(f"  最大瞬时改善: {max_instant:+.2f}% @ subframe {max_instant_subframe} (GB={gb[max_instant_subframe]:.0f}, MCG={mcg[max_instant_subframe]:.0f})")

    # 检查 GB/MCG 比率分布
    ratios = gb[valid] / mcg[valid]
    print(f"  GB/MCG 比率: mean={ratios.mean():.3f}, max={ratios.max():.3f}, p95={np.percentile(ratios, 95):.3f}")

print("\n" + "=" * 100)
print("诊断结论:")
print("若 Heavy Beta 峰值改善 ≈ +100% 则匹配论文 'one time'")
print("若 Heavy Poisson 整体改善 ≈ +40% 则匹配论文")
print("=" * 100)
