"""Quick diagnostic: inspect Fig.8 and Fig.6/7 numbers from pkl."""
import pickle
import numpy as np

p = pickle.load(open('results/paper_figures_results.pkl', 'rb'))
f8 = p['fig8']

print('=== Fig.8 Round 31 detailed numbers ===')
print(f'{"Scenario":<15} {"Scheme":<20} {"Count":>10}')
print('-' * 50)
for scen in ['light_beta', 'light_poisson', 'heavy_beta', 'heavy_poisson']:
    for scheme in ['scg_cqf', 'scg_aos_cqf', 'mcg_cqf', 'mcg_aos_cqf', 'proposed_cqf', 'proposed_aos_cqf']:
        vals = f8[scen].get(scheme, [0])
        print(f'{scen:<15} {scheme:<20} {np.mean(vals):>10.1f}')
    print()

print('=== 5G-side vs Fig.8 comparison ===')
f67 = p['fig6_7']
for dist in ['beta', 'poisson']:
    for scen in ['light', 'heavy']:
        d = f67[dist][scen]
        gb = np.array(d['gb_enhanced'])
        mcg = np.array(d['mcg_no_gb'])
        overall_5g = (np.sum(gb) - np.sum(mcg)) / np.sum(mcg) * 100

        scen_key = f'{scen}_{dist}'
        mcg_e2e = np.mean(f8[scen_key].get('mcg_aos_cqf', [0]))
        prop_e2e = np.mean(f8[scen_key].get('proposed_aos_cqf', [0]))
        e2e_imp = (prop_e2e - mcg_e2e) / mcg_e2e * 100

        print(f'{scen_key:<15} 5G-side={overall_5g:+.2f}%  Fig8={e2e_imp:+.2f}%  TSN_filter={overall_5g - e2e_imp:+.2f}pp')

# Also check CQF vs AoS+CQF difference (should be ~0 per paper)
print('\n=== AoS gain within Fig.8 (should be ~0 per paper L2159-2162) ===')
for scen in ['light_beta', 'light_poisson', 'heavy_beta', 'heavy_poisson']:
    for access in ['scg', 'mcg', 'proposed']:
        cqf = np.mean(f8[scen].get(f'{access}_cqf', [0]))
        aos = np.mean(f8[scen].get(f'{access}_aos_cqf', [0]))
        if cqf > 0:
            aos_gain = (aos - cqf) / cqf * 100
            print(f'{scen:<15} {access:<10} CQF={cqf:.0f} AoS={aos:.0f} gain={aos_gain:+.2f}%')
