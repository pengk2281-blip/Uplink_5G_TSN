"""Read-Only Cryptographic & Scientific Consistency Audit for `v9.1` DEV64 OAT & C++17 Root-Cause Diagnostic (`379 + 2 = 381` Locks)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import sha256_file
from r20_6g_tsn.std_rl.v9_1_dev64_oat_and_cpp_mech_diag import (
    DIAG_LOCK_PATH,
    DIAG_SUMMARY_PATH,
    verify_all_379_prior_locks_untouched,
)
from tools.audit_v9_1_ext_lyap_cppo import run_audit_v91_ext_lyap_cppo


def run_audit_v91_dev64_diag() -> dict:
    full_repo = (ROOT / "r20_6g_tsn" / "artifacts" / "hetero_vq_v4_stage_e3_3_20261125").exists()
    if full_repo:
        prior = verify_all_379_prior_locks_untouched()
        assert prior["total_all_prior"] == 379
        n_prior = 379
    else:
        ext_r = run_audit_v91_ext_lyap_cppo()
        n_prior = ext_r["total_locks"]

    lock_doc = json.loads((ROOT / DIAG_LOCK_PATH).read_text(encoding="utf-8"))
    files = lock_doc["files"]
    assert len(files) == 2
    for rel_p, exp_h in files.items():
        cur_h = sha256_file(ROOT / rel_p)
        if cur_h != exp_h:
            raise AssertionError(f"SHA-256 mismatch on locked DEV64 diag file {rel_p}: expected {exp_h}, got {cur_h}")

    s = json.loads((ROOT / DIAG_SUMMARY_PATH).read_text(encoding="utf-8"))
    assert s["slice"] == "dev[1016..1079]"
    assert s["allow_cert"] is False
    assert s["n_constants_oat_tested"] == 16
    assert s["n_oat_arms"] == 32
    assert len(s["ranked_constants_by_max_abs_delta_pp"]) == 16

    td = s["cpp17_eesm_bler20_telescopic_root_cause_dev64"]["telescopic_by_arm"]
    for arm_k in ("PredVQ_v9_1_Adapt", "PredVQ_v8_Adapt"):
        d = td[arm_k]
        lhs = round(d["mac_8harq_ledger_delta_pp"] + d["mcs_thresh_16qam_eesm_delta_pp"], 2)
        rhs = round(d["total_sync_stack_mechanics_delta_pp"], 2)
        assert abs(lhs - rhs) <= 0.02, f"Telescopic sum mismatch on {arm_k}: {lhs} vs {rhs}"

    tot = n_prior + len(files)
    prior_tag = "379/379" if full_repo else f"standalone({n_prior})"
    om = s["oat_32arms_max_abs_deltas_pp"]
    v91_d = td["PredVQ_v9_1_Adapt"]
    v8_d = td["PredVQ_v8_Adapt"]
    print(
        f"AUDIT V9.1 DEV64 OAT & C++17 DIAG: PASS | prior_locks={prior_tag} | diag_locks=2 | total_locks={tot} | "
        f"OAT32_max_abs_d(SLA/Asy/3Str/Tight/EESM20)="
        f"{om['max_abs_nom_sla_delta_pp']:.2f}/{om['max_abs_nom_async_delta_pp']:.2f}/"
        f"{om['max_abs_stress3_sla_delta_pp']:.2f}/{om['max_abs_tighten_sla_delta_pp']:.2f}/"
        f"{om['max_abs_eesm_bler20_sla_delta_pp']:.2f} pp | "
        f"C++17_root_cause_v91={v91_d['total_sync_stack_mechanics_delta_pp']:+.2f} pp "
        f"(MCS_tab={v91_d['mcs_thresh_16qam_eesm_delta_pp']:+.2f}, MAC_8HARQ={v91_d['mac_8harq_ledger_delta_pp']:+.2f}) vs "
        f"v8={v8_d['total_sync_stack_mechanics_delta_pp']:+.2f} pp "
        f"(MCS_tab={v8_d['mcs_thresh_16qam_eesm_delta_pp']:+.2f}, MAC_8HARQ={v8_d['mac_8harq_ledger_delta_pp']:+.2f})"
    )
    return {"status": "PASS", "prior_locks": n_prior, "diag_locks": 2, "total_locks": tot}


if __name__ == "__main__":
    run_audit_v91_dev64_diag()
