"""诊断 GB 容量计算细节."""
import numpy as np
from system_model_v3 import SystemParameters, FrameStructure, create_system
from mcg_gf_noma_v3 import _reserved_ctu_capacity, project_cg_action_configs

params, _, frame_structure, _ = create_system()

print("=" * 80)
print("GB 容量诊断")
print("=" * 80)

# 基础 CG 配置
base_configs = frame_structure.get_cg_configurations()
print("\n基础 CG 配置 (Fig.3):")
print(f"{'CG':>4} {'offset':>7} {'mcg_slots':>10} {'reserved':>9} {'ctu_count':>10} {'total_slots':>12}")
for c in base_configs:
    print(f"CG{c['cg_id']:>2} {c['start_offset']:>7} {c['mcg_ctu_slots']:>10} {c['reserved_ctu_slots']:>9} {c['ctu_count']:>10} {c.get('total_slot_count', 0):>12}")

# Agent 动作 (Heavy Beta 典型)
print("\n参数:")
print(f"  gb_polling_ctus_per_reserved_slot = {params.gb_polling_ctus_per_reserved_slot}")
print(f"  ctu_allocation_mode = {params.ctu_allocation_mode}")
print(f"  total_ctus = {params.total_ctus}")

# 测试不同的 N_GB 组合
test_actions = [
    {"name": "Heavy Beta 典型 (3,2,2,0)", "gb": [3, 2, 2, 0]},
    {"name": "最大 N_GB (3,3,3,3)", "gb": [3, 3, 3, 3]},
    {"name": "论文 Fig.3 默认 (0,1,2,3)", "gb": [0, 1, 2, 3]},
]

for test in test_actions:
    print(f"\n--- {test['name']} ---")
    action_dicts = [
        {"ctu": 16, "offset": i, "repetition": base_configs[i]["max_repetitions"], "gb": test["gb"][i]}
        for i in range(4)
    ]
    projected = project_cg_action_configs(params, frame_structure, action_dicts, "paper_dynamic_repetition")

    total_capacity_1 = 0  # polling=1.0 (current)
    total_capacity_density = 0  # polling=ctu_density (proposed)

    print(f"{'CG':>4} {'N_GB_raw':>9} {'N_GB_capped':>12} {'ctu_count':>10} {'total_slots':>12} {'ctu_density':>12} {'cap(p=1)':>10} {'cap(p=density)':>15}")
    for c in projected:
        n_gb_raw = test["gb"][c['cg_id']]
        n_gb_capped = c['reserved_ctu_slots']
        ctu_count = c['ctu_count']
        total_slots = c.get('total_slot_count', c['mcg_ctu_slots'] + c['reserved_ctu_slots'])
        ctu_density = max(1, ctu_count // max(1, total_slots)) if total_slots > 0 else 1

        # Current: polling=1.0
        cap_1 = _reserved_ctu_capacity(params, n_gb_capped, ctu_count, c['mcg_ctu_slots'], total_slots)
        # Proposed: polling=ctu_density (remove 1.0 cap)
        cap_density = n_gb_capped * ctu_density if n_gb_capped > 0 else 0

        total_capacity_1 += cap_1
        total_capacity_density += cap_density

        print(f"CG{c['cg_id']:>2} {n_gb_raw:>9} {n_gb_capped:>12} {ctu_count:>10} {total_slots:>12} {ctu_density:>12} {cap_1:>10} {cap_density:>15}")

    print(f"  Total GB capacity (polling=1.0, current):     {total_capacity_1}")
    print(f"  Total GB capacity (polling=ctu_density, new): {total_capacity_density}")
    print(f"  Ratio: {total_capacity_density / max(1, total_capacity_1):.1f}x")

# Heavy Beta 峰值场景分析
print("\n" + "=" * 80)
print("Heavy Beta 峰值场景分析")
print("=" * 80)
peak_arrival = 103  # 诊断显示的峰值到达流数
gf_success_rate = 0.279  # 诊断显示的 GF 成功率
gf_failed = int(peak_arrival * (1 - gf_success_rate))
mcg_peak = 17.8  # 诊断显示的 MCG 峰值成功

print(f"峰值到达: {peak_arrival} flows")
print(f"GF 成功率: {gf_success_rate*100:.1f}%")
print(f"GF 失败: {gf_failed} flows")
print(f"MCG 峰值成功: {mcg_peak}")

for cap_name, cap in [("polling=1.0 (current)", 3), ("polling=ctu_density (proposed)", 12)]:
    for success_rate in [0.48, 0.80, 1.00]:
        gb_additional = cap * success_rate
        gb_total = mcg_peak + gb_additional
        improv = (gb_total - mcg_peak) / mcg_peak * 100
        print(f"  {cap_name}: cap={cap}, success={success_rate*100:.0f}% → +{gb_additional:.1f} flows, GB={gb_total:.1f}, improvement={improv:+.1f}%")

print(f"\n  Paper target: improvement = +100% (GB ≈ 2× MCG = {mcg_peak*2:.1f})")
print(f"  Required: +{mcg_peak:.1f} additional flows")
print(f"  With NON-SIC (48% success): need cap = {mcg_peak/0.48:.0f} GB flows")
print(f"  With SIC (100% success): need cap = {mcg_peak:.0f} GB flows")
