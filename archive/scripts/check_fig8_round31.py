"""Check Fig.8 Round 31 results."""
import pickle

p = pickle.load(open('artifacts/legacy_5g/results/paper_figures_results.pkl', 'rb'))
f8 = p['fig8']

print("=== Fig.8 Round 31 results (after RB fix) ===")
header = "{:<15} {:>10} {:>10} {:>12} {:>10}".format(
    "Scenario", "MCG", "Proposed", "Improvement", "Paper")
print(header)
print('-' * 60)

paper_targets = {
    'light_beta': 10.2, 'light_poisson': 9.7,
    'heavy_beta': 25.4, 'heavy_poisson': 23.3
}

for scen in ['light_beta', 'light_poisson', 'heavy_beta', 'heavy_poisson']:
    mcg = f8[scen]['mcg_aos_cqf'][0]
    prop = f8[scen]['proposed_aos_cqf'][0]
    imp = (prop - mcg) / mcg * 100
    paper = paper_targets[scen]
    diff = imp - paper
    print(f"{scen:<15} {mcg:>10.2f} {prop:>10.2f} {imp:>11.2f}% {paper:>9.2f}% (diff {diff:+.2f}pp)")

# Also check Fig.6/7
print("\n=== Fig.6/7 Round 31 results ===")
f67 = p['fig6_7']
import numpy as np

paper_targets_67 = {
    ('beta', 'light'): 13.71, ('beta', 'heavy'): 100.0,
    ('poisson', 'light'): 8.68, ('poisson', 'heavy'): 40.13,
}

for dist in ['beta', 'poisson']:
    for scen in ['light', 'heavy']:
        d = f67[dist][scen]
        gb = np.array(d['gb_enhanced'])
        mcg = np.array(d['mcg_no_gb'])
        pw = d['raw']['peak_window']
        gb_peak = float(np.mean(gb[pw[0]:pw[1]+1]))
        mcg_peak = float(np.mean(mcg[pw[0]:pw[1]+1]))
        peak_imp = (gb_peak - mcg_peak) / mcg_peak * 100
        overall_imp = (np.sum(gb) - np.sum(mcg)) / np.sum(mcg) * 100
        target = paper_targets_67[(dist, scen)]
        print(f"{dist}_{scen}: peak={peak_imp:.2f}%, overall={overall_imp:.2f}%, target={target:.2f}%")
