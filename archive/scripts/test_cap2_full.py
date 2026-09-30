"""Quick comparison: cap=3 vs cap=2 for Fig.9/10 TSN simulation."""
import sys, time, pickle, json, numpy as np
sys.path.insert(0, '.')
from reproduction.core.system_model_v3 import SystemParameters
from reproduction.fig910 import (
    _build_tsn_arrivals, _simulate_tsn_scheduler,
    TSN_GROUPS, UTILIZATION_MODE_IDS
)

params = SystemParameters()
injection_counts = [5000, 10000, 15000, 20000, 25000, 30000, 35000, 40000, 45000, 50000, 55000, 60000]
num_subframes = 1000
num_trials = 10
mode = 'queue_occupied'

for group_name, (ft1, ft2) in TSN_GROUPS.items():
    print(f'\n=== {group_name} ===')
    print(f'{"inj":>6s}  cap3_CQF  cap3_AoS  gap3    cap2_CQF  cap2_AoS  gap2    suc_CQF2  suc_AoS2')
    for inj in injection_counts:
        results = {}
        for cap in [3, 2]:
            cqf_vals, aos_vals = [], []
            cqf_suc, aos_suc = [], []
            for t in range(num_trials):
                arrivals = _build_tsn_arrivals(params, inj, 'beta', (ft1, ft2),
                    num_subframes=num_subframes, gateway_aos_model='stratified_frame', age_mod=10)
                for sched, vlist, slist in [('cqf', cqf_vals, cqf_suc), ('aos_cqf', aos_vals, aos_suc)]:
                    r = _simulate_tsn_scheduler(params, arrivals, sched,
                        preserve_arrival_slot=True, aos_priority_order=False,
                        gateway_capacity_override=cap)
                    vlist.append(r['utilization_modes'][mode])
                    slist.append(r['success'])
            results[cap] = {
                'cqf_util': np.mean(cqf_vals), 'aos_util': np.mean(aos_vals),
                'cqf_suc': np.mean(cqf_suc), 'aos_suc': np.mean(aos_suc),
                'gap': np.mean(aos_vals) - np.mean(cqf_vals)
            }
        r3, r2 = results[3], results[2]
        print(f'{inj:>6d}  {r3["cqf_util"]:7.2f}%  {r3["aos_util"]:7.2f}%  {r3["gap"]:+5.2f}pp  '
              f'{r2["cqf_util"]:7.2f}%  {r2["aos_util"]:7.2f}%  {r2["gap"]:+5.2f}pp  '
              f'{r2["cqf_suc"]:7.0f}  {r2["aos_suc"]:7.0f}')
    print()

# Also test Poisson
for group_name, (ft1, ft2) in TSN_GROUPS.items():
    print(f'\n=== {group_name} (poisson) ===')
    print(f'{"inj":>6s}  cap3_CQF  cap3_AoS  gap3    cap2_CQF  cap2_AoS  gap2')
    for inj in [5000, 10000, 20000, 30000, 45000, 60000]:
        results = {}
        for cap in [3, 2]:
            cqf_vals, aos_vals = [], []
            for t in range(num_trials):
                arrivals = _build_tsn_arrivals(params, inj, 'poisson', (ft1, ft2),
                    num_subframes=num_subframes, gateway_aos_model='stratified_frame', age_mod=10)
                for sched, vlist in [('cqf', cqf_vals), ('aos_cqf', aos_vals)]:
                    r = _simulate_tsn_scheduler(params, arrivals, sched,
                        preserve_arrival_slot=True, aos_priority_order=False,
                        gateway_capacity_override=cap)
                    vlist.append(r['utilization_modes'][mode])
            results[cap] = {'cqf': np.mean(cqf_vals), 'aos': np.mean(aos_vals)}
        r3, r2 = results[3], results[2]
        print(f'{inj:>6d}  {r3["cqf"]:7.2f}%  {r3["aos"]:7.2f}%  {r3["aos"]-r3["cqf"]:+5.2f}pp  '
              f'{r2["cqf"]:7.2f}%  {r2["aos"]:7.2f}%  {r2["aos"]-r2["cqf"]:+5.2f}pp')
    print()

print('Done.')
