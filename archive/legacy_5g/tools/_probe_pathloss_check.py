"""实证: fidelity 轨 make_sim 后, params 与设备烘焙的 path_loss_linear 是否一致为 d^-2。"""

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path
import numpy as np
from reproduction.entrypoints import generate_paper_figures_v2 as g

np.random.seed(0)
sim = g.make_sim(100, 50, "beta", "light", 1000, config_track="fidelity")
p = sim.params
print("params.path_loss_model =", p.path_loss_model)
print("params.path_loss_exponent =", p.path_loss_exponent)

dev = sim.flow_generator.devices[0]
print("device0 radius_km =", dev.radius_km if hasattr(dev, "radius_km") else "?")
print("device0 path_loss_linear =", dev.path_loss_linear)

wavelength = p.carrier_wavelength_m
ref = (wavelength / (4 * np.pi)) ** 2
d_m = max(getattr(dev, "radius_km", 0.5) * 1000, 1.0)
print(f"predict d^-2: {ref / d_m**2:.3e}")
print(f"predict d^-4: {ref / d_m**4:.3e}")
