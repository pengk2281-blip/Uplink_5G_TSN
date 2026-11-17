from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path


HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
BASE = ROOT / "r20_6g_tsn/research/thesis_candidate_r3_e0_e1_long_running_v1.py"
PROTOCOL = ROOT / "r20_6g_tsn/docs/THESIS_CANDIDATE_R3_E0_E1_LONG_RUNNING_V1_1_PROTOCOL_20261019.md"
OUT = ROOT / "r20_6g_tsn/artifacts/thesis_candidate_r3_e0_e1_long_running_v1_1"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


spec = importlib.util.spec_from_file_location("thesis_candidate_r3_v1_base", BASE)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot load frozen V1 implementation")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

module.FRAME_BUDGET = 10
module.PROTOCOL = PROTOCOL
module.OUT = OUT
module.actions_for.cache_clear()

# Let the inherited manifest identify this wrapper as the executed script.
module.__file__ = str(HERE)
module.main()

results_path = OUT / "results.json"
results = json.loads(results_path.read_text(encoding="utf-8"))
results["schema"] = "thesis-candidate-r3-e0-e1-long-running-v1.1"
results["setup_correction"] = {
    "from_frame_budget": 8,
    "to_frame_budget": 10,
    "basis": "first strict full-mode CMDP feasible budget; V1 and setup failure retained",
}
results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

manifest_path = OUT / "manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
manifest["base_implementation"] = {
    "path": str(BASE.relative_to(ROOT)),
    "sha256": digest(BASE),
}
manifest["outputs"]["results.json"] = digest(results_path)
manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
