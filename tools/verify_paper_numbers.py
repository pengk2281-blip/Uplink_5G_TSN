r"""Canonical Manuscript Provenance, Cryptographic Lock, Bolding-Integrity, & 6-Page Audit Entrypoint (`tools/verify_paper_numbers.py`).

Verifies historical `v4..v8` `326/326` locks via `run_audit_v8()` and delegates active manuscript verification of
`paper/icc_globecom_maintrack/main.tex` + `main.pdf` + `COMPANION_FORENSICS.md` across all `409/409` SHA-256 locks
(`v4..v9.1-cert19`, `DEV64` fortification, `REP20` disjoint-episode replication, `Lyap-CPPO-PID` adapted centralized
baseline, `DEV64` 32-arm OAT + C++17 stack-mechanics root-cause diagnostic, `DEV64` optimizer-matched RL/credit
attribution + 16-constant simultaneous random perturbation, `DEV64` 10-disjoint-seed from-scratch independent
retraining + Wilks-95% 64-draw simultaneous perturbation, blind 10-disjoint-seed independent retraining on
`CERT19`+`REP20`, read-only blind supplementary RL-necessity controls on `CERT19`+`REP20`, byte-conserving C++17
`v9_2_harqfix` & 20k two-pool bootstrap audit, `v9.2` equal-budget 16-param zero-RL & 5 mechanism diagnostics, and
`v9.3` Hou-Borkar-Kumar LDF / HARQ-LDF & 10x-candidate feasibility-first zero-RL B&B) to
`verify_paper_package_v9_1()`, ensuring both `tools/verify_paper_numbers.py` and `tools/verify_paper_numbers_v9_1.py`
stay unified and machine-verified.
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.verify_paper_numbers_v9_1 import verify_paper_package_v9_1


def verify_paper_package() -> dict:
    if (ROOT / "r20_6g_tsn" / "artifacts" / "hetero_vq_v4_stage_e3_3_20261125").exists():
        from tools.audit_v8_predvq_cert18 import run_audit_v8

        run_audit_v8()
    return verify_paper_package_v9_1()


if __name__ == "__main__":
    verify_paper_package()
