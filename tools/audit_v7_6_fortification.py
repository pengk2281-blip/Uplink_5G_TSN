"""Read-Only Cryptographic & Scientific Consistency Audit for `v7.6` (`310` Prior + `3` `v7.6` Locks = `313/313`)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import DECODE_FORWARD_NS, US, sha256_file
from r20_6g_tsn.std_rl.v7_6_reviewer_fortification import (
    V76_LOCK_PATH,
    V76_SUMMARY_PATH,
    clopper_pearson_zero_failure_lb,
    compute_generalized_harq_slack_timing,
    verify_all_310_prior_locks_untouched,
)
from tools.audit_v7_5_cert17 import run_audit_v75


def run_audit_v76() -> dict:
    run_audit_v75()
    prior = verify_all_310_prior_locks_untouched()
    if prior["total"] != 310:
        raise AssertionError(f"Expected 310 prior locks, got {prior}")

    lock_doc = json.loads(V76_LOCK_PATH.read_text(encoding="utf-8"))
    files = lock_doc["files"]
    for rel_p, exp_h in files.items():
        cur_h = sha256_file(Path(rel_p))
        if cur_h != exp_h:
            raise AssertionError(f"SHA-256 mismatch on locked v7.6 file {rel_p}: expected {exp_h}, got {cur_h}")

    s = json.loads(V76_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert s["smoke_mode"] is False
    assert s["zero_cert_episodes_simulated"] is True
    assert s["evaluation_slice_for_new_runs"] == "dev[1016..1079]"

    t_k2 = compute_generalized_harq_slack_timing(DECODE_FORWARD_NS)
    t_k3 = compute_generalized_harq_slack_timing(5_500 * US)
    assert t_k2["kappa_u1_batches"] == 2 and t_k2["tau_u0_gate_open_ms"] == 14.6
    assert t_k3["kappa_u1_batches"] == 3 and t_k3["tau_u0_gate_open_ms"] == 19.6

    p1 = s["pillar1_cross_timing_kappa3_transfer_dev64"]
    assert p1["shifted_plateau_19p6_vs_22p0_bit_identical"] is True

    p4 = s["pillar4_cert17_readonly_diagnostics"]
    cp = p4["cluster_valid_clopper_pearson_bounds"]
    assert abs(cp["n64_independent_episodes_two_sided_95_lb_pct"] - round(clopper_pearson_zero_failure_lb(64, 0.05, True) * 100.0, 2)) < 1e-6
    assert abs(cp["n192_episode_subregimes_two_sided_95_lb_pct"] - round(clopper_pearson_zero_failure_lb(192, 0.05, True) * 100.0, 2)) < 1e-6

    tot_locks = prior["total"] + len(files)
    print(
        f"AUDIT V7.6 FORTIFICATION: PASS | prior_locks={prior['total']}/310 | v76_locks={len(files)} | "
        f"total_locks={tot_locks} | shifted_plateau_identical={p1['shifted_plateau_19p6_vs_22p0_bit_identical']}"
    )
    return {"status": "PASS", "prior_locks": prior["total"], "v76_locks": len(files), "total_locks": tot_locks}


if __name__ == "__main__":
    run_audit_v76()
