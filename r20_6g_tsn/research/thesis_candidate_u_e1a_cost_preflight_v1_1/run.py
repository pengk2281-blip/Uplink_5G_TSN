"""Sorting-only repair for candidate U E1-A cost preflight v1."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import json

from r20_6g_tsn.research.thesis_candidate_u_e1a_cost_preflight_v1 import run as V1


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_u_e1a_cost_preflight_v1_1"
PROTOCOL = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_U_E1A_COST_PREFLIGHT_V1_1_PROTOCOL_20261020.md"
FREEZE = ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_u_e1a_cost_preflight_v1_1.json"
SCRIPT = Path(__file__).resolve()
SPEC = json.loads(FREEZE.read_text(encoding="utf-8"))
BASE_STATE_KEY = V1.U.state_key
BASE_VALIDATE_BINDINGS = V1.validate_bindings


def stable_state_key(env):
    return repr(BASE_STATE_KEY(env))


def validate_bindings():
    actual = BASE_VALIDATE_BINDINGS()
    paths = {
        "v1_freeze_sha256": ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_u_e1a_cost_preflight_v1.json",
        "v1_protocol_sha256": ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_U_E1A_COST_PREFLIGHT_V1_PROTOCOL_20261020.md",
        "v1_script_sha256": Path(V1.__file__),
        "v1_results_sha256": ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_u_e1a_cost_preflight_v1" / "results.json",
    }
    repair_actual = {key: sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    if repair_actual != SPEC["repair_bindings"]:
        raise AssertionError(f"repair binding mismatch: {repair_actual}")
    return {**actual, **repair_actual}


def configure_v1_runner():
    V1.OUT = OUT
    V1.PROTOCOL = PROTOCOL
    V1.FREEZE = FREEZE
    V1.SCRIPT = SCRIPT
    V1.SPEC = SPEC
    V1.UES = tuple(SPEC["candidate_ues"])
    V1.MAX_SECONDS = float(SPEC["hard_budget"]["wall_seconds"])
    V1.MAX_TRANSITIONS = int(SPEC["hard_budget"]["exact_transitions"])
    V1.U.state_key = stable_state_key
    V1.validate_bindings = validate_bindings


def main():
    configure_v1_runner()
    return V1.main()


if __name__ == "__main__":
    raise SystemExit(main())
