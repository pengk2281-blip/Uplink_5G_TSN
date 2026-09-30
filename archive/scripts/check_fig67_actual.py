"""Check actual Fig.6/7 reproduction values vs paper targets."""
import pickle
import numpy as np

p = pickle.load(open('artifacts/legacy_5g/results/paper_figures_results.pkl', 'rb'))
f67 = p['fig6_7']

paper_targets = {
    ('beta', 'light'): 13.71,
    ('beta', 'heavy'): 100.0,
    ('poisson', 'light'): 8.68,
    ('poisson', 'heavy'): 40.13,
}

print("=== Fig.6/7 actual reproduction vs paper targets ===\n")
header = "{:<12} {:>10} {:>10} {:>10} {:>12} {:>10} {:>10}".format(
    "Scenario", "GB_MCG", "MCG", "SCG", "peak_imp%", "paper%", "diff_pp")
print(header)
print('-' * 78)

results = {}
for dist in ['beta', 'poisson']:
    for scen in ['light', 'heavy']:
        d = f67[dist][scen]
        mcg_arr = np.array(d['gb_enhanced'])  # GB-enhanced MCG
        mcg_no_gb_arr = np.array(d['mcg_no_gb'])  # MCG baseline
        scg_arr = np.array(d['scg'])
        pw = d['raw']['peak_window'] if 'raw' in d and 'peak_window' in d['raw'] else d.get('peak_window', (0, len(mcg_arr)-1))

        mcg_peak = float(np.mean(mcg_arr[pw[0]:pw[1]+1]))
        mcg_no_gb_peak = float(np.mean(mcg_no_gb_arr[pw[0]:pw[1]+1]))
        scg_peak = float(np.mean(scg_arr[pw[0]:pw[1]+1]))
        peak_imp = (mcg_peak - mcg_no_gb_peak) / mcg_no_gb_peak * 100

        target = paper_targets[(dist, scen)]
        diff = peak_imp - target
        label = f"{dist[:3]}_{scen[:3]}"
        print(f"{label:<12} {mcg_peak:>10.2f} {mcg_no_gb_peak:>10.2f} {scg_peak:>10.2f} {peak_imp:>11.2f}% {target:>9.2f}% {diff:>+9.2f}pp")
        results[(dist, scen)] = {
            'mcg_peak': mcg_peak, 'mcg_no_gb_peak': mcg_no_gb_peak,
            'scg_peak': scg_peak, 'peak_imp': peak_imp, 'target': target
        }

# Also compute overall average improvement (not just peak)
print("\n=== Overall average improvement (all subframes) ===\n")
for dist in ['beta', 'poisson']:
    for scen in ['light', 'heavy']:
        d = f67[dist][scen]
        mcg_arr = np.array(d['gb_enhanced'])
        mcg_no_gb_arr = np.array(d['mcg_no_gb'])
        overall_imp = (np.sum(mcg_arr) - np.sum(mcg_no_gb_arr)) / np.sum(mcg_no_gb_arr) * 100
        print(f"  {dist}_{scen}: overall_imp = {overall_imp:.2f}%")

# Compute NormL1 from peak improvements
print("\n=== NormL1 (normalized abs error, peak improvement) ===")
norm_l1_sum = 0
norm_l1_count = 0
for key, r in results.items():
    target = r['target']
    value = r['peak_imp']
    if target > 0:
        norm_err = abs(value - target) / abs(target)
        norm_l1_sum += norm_err
        norm_l1_count += 1
        print(f"  {key}: |{value:.2f} - {target:.2f}| / {target:.2f} = {norm_err:.4f}")
print(f"\n  NormL1 = {norm_l1_sum / norm_l1_count:.4f}")
