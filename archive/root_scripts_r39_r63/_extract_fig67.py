"""Extract Fig.6/7 results - sum per-subframe lists."""
import pickle
import numpy as np

with open('results/paper_figures_results.pkl', 'rb') as f:
    data = pickle.load(f)

fig67 = data.get('fig6_7', {})
paper_targets = {
    ('beta', 'light'): 13.71,
    ('beta', 'heavy'): 100.0,
    ('poisson', 'light'): 8.68,
    ('poisson', 'heavy'): 40.13,
}

print('=' * 70)
print('Fig.6/7 Results (5G side) vs Paper Targets')
print('=' * 70)
for dist in ['beta', 'poisson']:
    for scenario in ['light', 'heavy']:
        if dist not in fig67 or scenario not in fig67[dist]:
            continue
        s = fig67[dist][scenario]
        gb = sum(s.get('gb_enhanced', []))
        mcg = sum(s.get('mcg_no_gb', []))
        scg = sum(s.get('scg', []))
        if mcg > 0:
            imp_mcg = (gb - mcg) / mcg * 100
            imp_scg = (gb - scg) / scg * 100
            target = paper_targets.get((dist, scenario), '?')
            print(f'\n{dist}/{scenario}:')
            print(f'  GB={gb:.1f}, MCG={mcg:.1f}, SCG={scg:.1f}')
            print(f'  GB vs MCG: {imp_mcg:.2f}%  (paper target: {target}%)')
            print(f'  GB vs SCG: {imp_scg:.2f}%')
            # Also check raw for totals
            raw = s.get('raw', {})
            if isinstance(raw, dict):
                for rk in ['gb_enhanced_avg', 'mcg_no_gb_avg', 'scg_avg']:
                    if rk in raw:
                        print(f'  raw.{rk}: sum={sum(raw[rk]):.1f}, len={len(raw[rk])}')
