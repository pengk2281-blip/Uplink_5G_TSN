"""Sweep noise power with d^-4 (urban macro) to find best combination."""
import sys; sys.path.insert(0, '.')
import numpy as np
from reproduction.fig67 import make_sim_from_profile, scenario_devices, paper_t_sub

class NullDev:
    def write(self, s): pass
    def flush(self): pass

targets = [('beta','heavy','peak',100.0), ('poisson','heavy','overall',40.13)]
noise_values = [-115.0, -120.0, -125.0, -128.0, -130.0, -132.0, -135.0, -140.0]

old_stdout = sys.stdout
sys.stdout = NullDev()
print("Noise(dBm)   BeH_peak   PoH_overall   BeH_delta   PoH_delta")
print("-" * 65)

for noise_dbm in noise_values:
    row = {}
    for dist, scen, metric, target in targets:
        np.random.seed(42)
        sim = make_sim_from_profile(scenario_devices('heavy'), num_subframes=200,
            distribution=dist, scenario=scen, t_sub=paper_t_sub(dist, scen))
        sim.params.path_loss_exponent = 4.0
        sim.params.noise_power_dbm = noise_dbm
        sim.params.noise_power_mw = 10 ** (noise_dbm / 10)
        results = sim.run_5g_side_comparison(num_runs=1, success_metric='deadline_satisfied')
        gb = results.get('gb_enhanced_total', 0)
        mcg = results.get('mcg_no_gb_total', 0)
        if metric == 'peak':
            val = float(np.mean(results.get('run_peak_improvements', [0])))
        else:
            val = (gb - mcg) / max(1, mcg) * 100
        row[dist] = val
    beh = row['beta']
    poh = row['poisson']
    sys.stdout = old_stdout
    print(f"  {noise_dbm:>7.2f}   {beh:>8.2f}%   {poh:>10.2f}%   {beh-100:>+8.2f}   {poh-40.13:>+8.2f}")
    sys.stdout.flush()
    sys.stdout = NullDev()

sys.stdout = old_stdout
