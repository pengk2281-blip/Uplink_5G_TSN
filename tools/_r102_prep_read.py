"""R102 prep v3: fig11_12 structure + heavy gate baselines."""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

with open(ROOT / "results" / "paper_figures_results.pkl", "rb") as f:
    pkg = pickle.load(f)

f1112 = pkg.get("fig11_12", {})
print("fig11_12 top keys:", sorted(f1112.keys()))
for scen in sorted(f1112.keys()):
    d = f1112[scen]
    if not isinstance(d, dict):
        print(f"{scen}: {type(d)}")
        continue
    print(f"{scen}: keys={sorted(d.keys())}")
    for dist in sorted(d.keys()):
        c = d[dist]
        if not isinstance(c, dict):
            print(f"  {dist}: {type(c)}")
            continue
        print(f"  {dist}: keys={sorted(c.keys())}")
        for k, v in c.items():
            if isinstance(v, list) and v and isinstance(v[0], (int, float)):
                arr = np.asarray(v, dtype=float)
                print(f"    {k}: n={len(arr)} last10mean={arr[-10:].mean():.1f} "
                      f"max={arr.max():.1f}")
