"""Read-only Stage8 gate check.

This validator never rewrites Stage7 evidence or training artifacts.  G8 is
intentionally blocked when the software chain is valid but the research
increment is not established.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from .stage7_readiness import verified_stage7

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "docs/execution_20260930/stage_status.json"
EVIDENCE = ROOT / "artifacts/stage8/G8_review.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assess():
    errors = []
    status = json.loads(STATUS.read_text(encoding="utf-8"))
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    if status["gates"]["G8"]["status"] != "blocked":
        errors.append("G8 status is not blocked")
    if status["gates"]["G8"]["evidence_sha256"] != sha(EVIDENCE):
        errors.append("G8 evidence hash mismatch")
    if evidence.get("gate") != "G8" or evidence.get("passed") is not False:
        errors.append("G8 evidence does not record the intentional research block")
    if not verified_stage7():
        errors.append("G1-G7 protection/receipts are not currently verified")
    analysis = json.loads((ROOT / "artifacts/stage8/analysis/review.json").read_text(encoding="utf-8"))
    evaluation = json.loads((ROOT / "artifacts/stage8/evaluation/review.json").read_text(encoding="utf-8"))
    training = json.loads((ROOT / "artifacts/stage8/training/review.json").read_text(encoding="utf-8"))
    if not analysis.get("software_results_valid"):
        errors.append("stage8 analysis did not validate software results")
    if not evaluation.get("passed"):
        errors.append("stage8 evaluation review did not pass")
    if not training.get("passed"):
        errors.append("stage8 training review did not pass")
    if analysis.get("predictive_confidence_method_increment_verified"):
        errors.append("confidence calibration unexpectedly marked as an independent increment")
    return {
        "gate": "G8",
        "technical_passed": not errors,
        "research_increment_verified": False,
        "passed": False,
        "g1_to_g7_verified": verified_stage7(),
        "errors": errors,
        "blockers": evidence["blockers"],
        "evidence_sha256": sha(EVIDENCE),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    result = assess()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["technical_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
