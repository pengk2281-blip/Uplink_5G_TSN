"""Extract Round 40 figure results from pickle for verification."""
import pickle
import numpy as np

with open('results/paper_figures_results.pkl', 'rb') as f:
    data = pickle.load(f)

print('=' * 70)
print('Fig.6/7 Results (5G side comparison) vs Paper Targets')
print('=' * 70)
paper_targets = {
    ('beta', 'light'): {'target': 13.71, 'metric': 'peak'},
    ('beta', 'heavy'): {'target': 100.0, 'qualitative': True, 'paper_wording': 'more than about one time'},
    ('poisson', 'light'): {'target': 8.68, 'metric': 'overall'},
    ('poisson', 'heavy'): {'target': 40.13, 'metric': 'overall'},
}

fig67 = data.get('fig6_7', {})
for dist in ['beta', 'poisson']:
    for scenario in ['light', 'heavy']:
        key = (dist, scenario)
        if dist not in fig67 or scenario not in fig67[dist]:
            continue
        s = fig67[dist][scenario]
        gb = s.get('gb_total', sum(s.get('gb_enhanced_avg', [])))
        mcg = s.get('mcg_total', sum(s.get('mcg_no_gb_avg', [])))
        scg = s.get('scg_total', sum(s.get('scg_avg', [])))
        if mcg > 0:
            imp_mcg = (gb - mcg) / mcg * 100
            imp_scg = (gb - scg) / scg * 100
            target = paper_targets.get(key, {})
            target_val = target.get('target', '?')
            print(f'\n{dist}/{scenario}:')
            print(f'  GB={gb:.1f}, MCG={mcg:.1f}, SCG={scg:.1f}')
            print(f'  GB vs MCG: {imp_mcg:.2f}%  (paper target: {target_val}%)')
            print(f'  GB vs SCG: {imp_scg:.2f}%')

print()
print('=' * 70)
print('Fig.8 Results (5G+TSN E2E) - avg over 10 runs')
print('=' * 70)
fig8 = data.get('fig8', {})
for scenario_dist in ['light_beta', 'light_poisson', 'heavy_beta', 'heavy_poisson']:
    if scenario_dist not in fig8:
        continue
    schemes = fig8[scenario_dist]
    print(f'\n{scenario_dist}:')
    for scheme in ['scg_cqf', 'scg_aos_cqf', 'mcg_cqf', 'mcg_aos_cqf', 'proposed_cqf', 'proposed_aos_cqf']:
        if scheme in schemes:
            val = np.mean(schemes[scheme])
            print(f'  {scheme}: {val:.1f}')

print()
print('=' * 70)
print('Fig.9(b) Results - AoS vs CQF success at key injection counts')
print('=' * 70)
fig910 = data.get('fig9_10', {})
for config in ['cl_la', 'es_cl']:
    if config not in fig910:
        continue
    config_data = fig910[config]
    inj_counts = config_data.get('injection_counts', [])
    for dist in ['beta', 'poisson']:
        if dist not in config_data:
            continue
        d = config_data[dist]
        aos = d.get('aos_cqf_success', [])
        cqf = d.get('cqf_success', [])
        print(f'\n{config}/{dist}:')
        for i, inj in enumerate(inj_counts):
            if i < len(aos) and i < len(cqf):
                a, c = aos[i], cqf[i]
                imp = (a - c) / c * 100 if c > 0 else 0
                print(f'  inj={inj}: AoS={a:.1f}, CQF={c:.1f}, imp={imp:+.1f}%')

print()
print('=' * 70)
print('Fig.10 Utilization (psfp_metered) at key injection counts')
print('=' * 70)
for config in ['cl_la', 'es_cl']:
    if config not in fig910:
        continue
    config_data = fig910[config]
    inj_counts = config_data.get('injection_counts', [])
    for dist in ['beta', 'poisson']:
        if dist not in config_data:
            continue
        d = config_data[dist]
        aos_util = d.get('aos_cqf_utilization', [])
        cqf_util = d.get('cqf_utilization', [])
        aos_modes = d.get('aos_cqf_utilization_modes', {})
        cqf_modes = d.get('cqf_utilization_modes', {})
        aos_psfp = aos_modes.get('psfp_metered', aos_util)
        cqf_psfp = cqf_modes.get('psfp_metered', cqf_util)
        print(f'\n{config}/{dist} (psfp_metered):')
        for i, inj in enumerate(inj_counts):
            if i < len(aos_psfp) and i < len(cqf_psfp):
                print(f'  inj={inj}: AoS={aos_psfp[i]:.1f}%, CQF={cqf_psfp[i]:.1f}%')
