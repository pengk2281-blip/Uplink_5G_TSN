"""Round 22 修复验证: SIC + ctu_density 容量."""
import numpy as np
from generate_paper_figures_v2 import run_5g_for_figure
from mcg_gf_noma_v3 import _reserved_ctu_capacity
from system_model_v3 import create_system

np.random.seed(42)

# 验证 GB 容量变化
params, _, frame_structure, _ = create_system()
base_configs = frame_structure.get_cg_configurations()
print("=" * 80)
print("Round 22 修复验证: SIC + ctu_density 容量")
print("=" * 80)
print(f"\ngb_polling_ctus_per_reserved_slot = {params.gb_polling_ctus_per_reserved_slot}")

# 测试 Fig.6/7 (Heavy 场景优先, 这是差距最大的)
scenarios = [
    ("beta", "heavy", "Heavy Beta", 100.0, 600.0),
    ("poisson", "heavy", "Heavy Poisson", 40.13, 88.06),
    ("beta", "light", "Light Beta", 13.71, 18.29),
    ("poisson", "light", "Light Poisson", 8.68, 12.97),
]

print("\n--- Fig.6/7 峰值+整体改善 ---")
results_summary = {}
for dist, scen, label, paper_mcg, paper_scg in scenarios:
    print(f"\n=== {label} (paper: vs MCG {paper_mcg}%, vs SCG {paper_scg}%) ===")
    np.random.seed(42)
    result = run_5g_for_figure(
        distribution=dist, scenario=scen, num_subframes=1000,
        num_runs=1, track="agent", models_dir="models",
    )

    gb = np.array(result["gb_enhanced"])
    mcg = np.array(result["mcg_no_gb"])
    scg = np.array(result["scg"])

    # 整体平均
    gb_total, mcg_total, scg_total = gb.sum(), mcg.sum(), scg.sum()
    avg_mcg = (gb_total - mcg_total) / mcg_total * 100 if mcg_total > 0 else 0
    avg_scg = (gb_total - scg_total) / scg_total * 100 if scg_total > 0 else 0

    # 峰值
    if dist == "beta":
        peak_idx = int(0.4 * len(gb))
    else:
        peak_idx = int(np.argmax(gb))
    w = 5
    lo, hi = max(0, peak_idx - w), min(len(gb), peak_idx + w + 1)
    gb_pk, mcg_pk, scg_pk = np.mean(gb[lo:hi]), np.mean(mcg[lo:hi]), np.mean(scg[lo:hi])
    pk_mcg = (gb_pk - mcg_pk) / mcg_pk * 100 if mcg_pk > 0 else 0
    pk_scg = (gb_pk - scg_pk) / scg_pk * 100 if scg_pk > 0 else 0

    print(f"  整体: GB={gb_total:.0f} MCG={mcg_total:.0f} SCG={scg_total:.0f}")
    print(f"    vs MCG: {avg_mcg:+.2f}%  vs SCG: {avg_scg:+.2f}%")
    print(f"  峰值(#{peak_idx}): GB={gb_pk:.1f} MCG={mcg_pk:.1f} SCG={scg_pk:.1f}")
    print(f"    vs MCG: {pk_mcg:+.2f}% (paper {paper_mcg}%)  vs SCG: {pk_scg:+.2f}% (paper {paper_scg}%)")

    results_summary[label] = {
        "avg_mcg": avg_mcg, "avg_scg": avg_scg,
        "pk_mcg": pk_mcg, "pk_scg": pk_scg,
        "paper_mcg": paper_mcg, "paper_scg": paper_scg,
    }

print("\n" + "=" * 80)
print("对比总结")
print("=" * 80)
print(f"{'Scenario':<18} {'Metric':<10} {'Current':>10} {'Paper':>10} {'Gap':>10}")
print("-" * 62)
for label, r in results_summary.items():
    for metric in ["pk_mcg", "pk_scg"]:
        cur = r[metric]
        paper = r[f"paper_{metric.split('_')[1]}"]
        gap = cur - paper
        print(f"{label:<18} {metric:<10} {cur:>+9.2f}% {paper:>+9.2f}% {gap:>+9.2f}%")
