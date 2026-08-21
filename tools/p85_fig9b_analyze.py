"""P85: analyze fig9b object structure from p84 JSON — solid vs dashed per curve."""
import json
from collections import Counter

d = json.load(open('logs/p84_fig9_objects.json'))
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
