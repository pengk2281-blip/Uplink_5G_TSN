"""R114: compare pre-fix vs post-fix Fig.6/7/8 key metrics."""

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

TRACK = sys.argv[1] if len(sys.argv) > 1 else 'calibration'
SUFFIX = '_fidelity' if TRACK == 'fidelity' else ''


def peak_beta_theory(series, flow_counts):
    """Registered peak-window metric: beta theoretical peak 0.4N, +-5 sf."""
    n = len(series)
    theory_peak_idx = int(0.4 * n)
    lo, hi = max(0, theory_peak_idx - 5), min(n, theory_peak_idx + 6)
    return float(np.mean(series[lo:hi]))


def overall(series):
    return float(np.mean(series))


d = pickle.load(open(f'artifacts/legacy_5g/results/paper_figures_results{SUFFIX}.pkl', 'rb'))
b = pickle.load(open(f'artifacts/legacy_5g/results/backup_pre_r114/paper_figures_results{SUFFIX}.pkl', 'rb'))
print(f'--- track: {TRACK} ---')

print('=== Fig.6/7 GB-enhanced improvement over MCG (%) ===')
for dist in ('beta', 'poisson'):
    for scen in ('light', 'heavy'):
        gb_n = np.array(d['fig6_7'][dist][scen]['gb_enhanced'])
        mcg_n = np.array(d['fig6_7'][dist][scen]['mcg_no_gb'])
        gb_o = np.array(b['fig6_7'][dist][scen]['gb_enhanced'])
        mcg_o = np.array(b['fig6_7'][dist][scen]['mcg_no_gb'])
        fc_n = np.array(d['fig6_7'][dist][scen]['flow_counts'])
        fc_o = np.array(b['fig6_7'][dist][scen]['flow_counts'])
        imp_n = float(np.sum(gb_n - mcg_n) / np.sum(mcg_n) * 100)
        imp_o = float(np.sum(gb_o - mcg_o) / np.sum(mcg_o) * 100)
        if dist == 'beta':
            vn, vo = peak_beta_theory(gb_n, fc_n), peak_beta_theory(gb_o, fc_o)
            metric = 'peak'
        else:
            vn, vo = overall(gb_n), overall(gb_o)
            metric = 'overall'
        print(f'{dist}_{scen}: GBvsMCG {imp_o:.2f}% -> {imp_n:.2f}%  |  '
              f'GB {metric} {vo:.2f} -> {vn:.2f}')

print()
print('=== Fig.8 gb_eff (GB-enhanced avg e2e per sf) ===')
for key in ('light_beta', 'light_poisson', 'heavy_beta', 'heavy_poisson'):
    n = d['fig8'][key]
    o = b['fig8'][key]
    def eff(x):
        for name in ('gb_enhanced', 'gb_enhanced_avg', 'proposed', 'proposed_cqf', 'aos_cqf_gb'):
            if name in x:
                v = x[name]
                return float(np.mean(v)) if isinstance(v, list) else float(v)
        return None
    en, eo = eff(n), eff(o)
    def mcg(x):
        for name in ('mcg_no_gb', 'mcg_no_gb_avg', 'mcg_cqf'):
            if name in x:
                v = x[name]
                return float(np.mean(v)) if isinstance(v, list) else float(v)
        return None
    mn, mo = mcg(n), mcg(o)
    print(f'{key}: gb_enh {eo:.2f} -> {en:.2f}   mcg {mo:.2f} -> {mn:.2f}')
