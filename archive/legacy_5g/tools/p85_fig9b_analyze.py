"""P85: analyze fig9b object structure from p84 JSON — solid vs dashed per curve."""

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path
import json
from collections import Counter

d = json.load(open('artifacts/legacy_5g/logs/p84_fig9_objects.json'))
for panel in ("fig9a", "fig9b"):
    fig = d[panel]
    print(f"{'='*80}\n=== {panel} ===")
    for key in sorted(fig, key=lambda k: -len(fig[k])):
        objs = fig[key]
        objs = sorted(objs, key=lambda o: -o["w"])
        total = sum(o["w"] for o in objs)
        wc = Counter(round(o["w"]) for o in objs)
        print(f"\n[{key}] n={len(objs)} total_w={total:.0f}pt")
        print(f"  width histogram: {dict(sorted(wc.items()))}")
        for o in objs[:10]:
            print(f"   w={o['w']:5.1f} x0={o['x0']:6.1f} "
                  f"v=[{o['v_bot']:6d}..{o['v_top']:6d}] pts={o['n_pts']}")
