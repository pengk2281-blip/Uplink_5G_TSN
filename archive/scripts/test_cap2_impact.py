"""Test gateway capacity=2 vs capacity=3 for Fig.10(c/d)."""
import sys, numpy as np
sys.path.insert(0, '.')
from reproduction.core.system_model_v3 import SystemParameters
from reproduction.fig910 import (
    _build_tsn_arrivals, _simulate_tsn_scheduler, TSN_GROUPS
)

params = SystemParameters()
trials = 5

for group_name, (ft1, ft2) in TSN_GROUPS.items():
    for dist in ['beta', 'poisson']:
        print(f'=== {group_name} ({dist}) ===')
        print(f'{"inj":>6s}  cap3_CQF  cap3_AoS  gap3   cap2_CQF  cap2_AoS  gap2   cap2_suc  cap2_aoS')
        for inj_count in [5000, 10000, 15000, 20000, 30000, 45000, 60000]:
            rows = []
            for cap in [3, 2]:
                vals_cqf = []
                vals_aos = []
                for trial in range(trials):
                    orig = params.tsn_queue_size
                    params.tsn_queue_size = cap
                    arrivals = _build_tsn_arrivals(
                        params, inj_count, dist, (ft1, ft2),
                        num_subframes=1000,
                        gateway_aos_model='stratified_frame', age_mod=10)
                    for sched, lst in [('cqf', vals_cqf), ('aos_cqf', vals_aos)]:
                        r = _simulate_tsn_scheduler(
                            params, arrivals, sched,
                            preserve_arrival_slot=True,
                            aos_priority_order=False,
                            gateway_capacity_multiplier=1)
                        lst.append(r['utilization_modes']['queue_occupied'])
                    params.tsn_queue_size = orig
                rows.append((np.mean(vals_cqf), np.mean(vals_aos)))
            
            c3, a3 = rows[0]
            c2, a2 = rows[1]
            print(f'{inj_count:>6d}  {c3:7.2f}%  {a3:7.2f}%  {a3-c3:+5.2f}pp  {c2:7.2f}%  {a2:7.2f}%  {a2-c2:+5.2f}pp')
        print()
