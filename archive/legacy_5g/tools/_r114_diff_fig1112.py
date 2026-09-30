
import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path
import pickle

d = pickle.load(open(r'artifacts/legacy_5g/results/paper_figures_results.pkl', 'rb'))
b = pickle.load(open(r'artifacts/legacy_5g/results/backup_pre_r114/paper_figures_results.pkl', 'rb'))
x = d['fig11_12']['light']['beta']
y = b['fig11_12']['light']['beta']
print('subkeys:', list(x.keys()))
for k in x:
    xv = x[k]
    yv = y.get(k)
    if isinstance(xv, dict):
        for kk in xv:
            a = xv[kk]
            c = yv.get(kk)
            eq = a == c
            extra = ''
            if not eq and hasattr(a, '__len__'):
                extra = f' len={len(a)}'
            print(f'  {k}/{kk}: type={type(a).__name__} identical={eq}{extra}')
    else:
        print(f'  {k}: type={type(xv).__name__} identical={xv == yv}')
