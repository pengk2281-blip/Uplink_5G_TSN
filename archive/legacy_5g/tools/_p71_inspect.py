
import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path
import json

d = json.load(open(r'logs\p71_fig9_raw.json', encoding='utf-8'))
for k in ('5', '6'):
    tag = 'a' if k == '5' else 'b'
    print(f'=== frame{k} (Fig.9{tag}) ===')
    for c in d['curves'][k]:
        print(' color=', c['color'], 'n=', c['n_pts'])
        print(' pts=', c['pts'])
    print(' ticks_x=', sorted(d['ticks'].get(f'{k}_x', [])))
    print(' ticks_y=', sorted(d['ticks'].get(f'{k}_y', [])))
print('=== labels near frames 5/6 ===')
for lb in d['labels']:
    if lb['frame'] in (5, 6):
        print(f"  f{lb['frame']} ({lb['x0']},{lb['top']}) {lb['text']}")
