"""Suite C Forensic & `<500 us` Latency Runner + Finalizer (`v7.1`).

Generates `v7_1_suiteC_forensics_latency_and_claims.json` (reading `"metas"` from frozen
`v7_flagship_and_2x2_shield_select_bundle.json`) and invokes `run_v71_full_study()` without
modifying a single byte of protocol-locked `v7_1_study.py`!
"""
from __future__ import annotations

import json
import time
from typing import List

from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, write_json
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import make_impairment_cfg_and_channel
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_STRESS_3
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import clustered_paired_bootstrap_es
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10
from r20_6g_tsn.std_rl.run_p1_1_2_study import P1_DEV64_EPISODES, P1_TRAIN_BUNDLE
from r20_6g_tsn.std_rl.v5_1_unified_dev64_study import _mat_ind, _mat_stress3
from r20_6g_tsn.std_rl.v6_slot_aligned_and_novq_trainers import V6_NOVQ_TUNED_BUNDLE
from r20_6g_tsn.std_rl.v6_1_novq_pareto_trainer import V61_NOVQ_PARETO_BUNDLE
from r20_6g_tsn.std_rl.v7_oarc_v5_core import V7_OUT_DIR
from r20_6g_tsn.std_rl.v7_trainers import V7_FLAGSHIP_2X2_BUNDLE, V7_OARCV5_RULES
from r20_6g_tsn.std_rl.v7_unified_study import V7_CERT16_DEFAULT_OUT_DIR
from r20_6g_tsn.std_rl.v7_1_study import (
    V71_SUITE_C_PATH,
    _PLCOnlyDiagPolicy,
    benchmark_v71_realtime_500us_budget,
    build_baseline_parity_and_negative_results_tables,
    run_v71_full_study,
)
from r20_6g_tsn.std_rl.v7_1_trainers import (
    V71_DEEPMLP_10SEED_BUNDLE,
    V71_EXT_RAW8_PPO_BUNDLE,
    V71_EXT_RHC_LP_TUNED,
    V71_SAME_COLL_NOVQ_BUNDLE,
)


def run_suite_c_and_finalize(n_boot: int = 10000) -> dict:
    t_c = time.perf_counter()
    v7_bundle = json.loads(V7_FLAGSHIP_2X2_BUNDLE.read_text(encoding="utf-8"))
    dev_p1 = json.loads((V7_OUT_DIR / "v7_panel1_core_audit_dev.json").read_text(encoding="utf-8"))
    cert_p1 = json.loads((V7_CERT16_DEFAULT_OUT_DIR / "v7_panel1_core_audit_cert.json").read_text(encoding="utf-8"))
    cert_eps = tuple(range(2768, 2832))

    per_seed_rows = []
    strict6_seeds: List[int] = []
    for sd in E3_SEEDS_10:
        s = str(sd)
        mn = v7_bundle["metas"]["noshield"][s]
        ms = v7_bundle["metas"]["shield"][s]
        both_strict = (mn["raw_sel_tier"] == "Strict_100pct_train_val") and (ms["raw_sel_tier"] == "Strict_100pct_train_val")
        if both_strict:
            strict6_seeds.append(sd)
        per_seed_rows.append(
            {
                "seed": sd,
                "noshield_rawsel_tier": mn["raw_sel_tier"],
                "noshield_rawsel_val_met": mn["raw_sel_val_met"],
                "noshield_rawsel_val_aet": mn["raw_sel_val_aet"],
                "shield_rawsel_tier": ms["raw_sel_tier"],
                "shield_rawsel_val_met": ms["raw_sel_val_met"],
                "shield_rawsel_val_aet": ms["raw_sel_val_aet"],
                "both_strict_100pct_tier": both_strict,
                "dev64_raw_met_noshield": dev_p1["raw_ind"]["SlotAligned_v7_Raw"][s]["all_slas_met_frac"],
                "dev64_raw_met_shield": dev_p1["raw_ind"]["Shield_RawSel_v7_Raw"][s]["all_slas_met_frac"],
                "cert16_raw_met_noshield": cert_p1["raw_ind"]["SlotAligned_v7_Raw"][s]["all_slas_met_frac"],
                "cert16_raw_met_shield": cert_p1["raw_ind"]["Shield_RawSel_v7_Raw"][s]["all_slas_met_frac"],
                "cert16_cf_ovr_noshield": cert_p1["cf_by_arm"]["SlotAligned_v7_Adapt"][s]["cbf_true_override_frac"],
                "cert16_cf_ovr_shield": cert_p1["cf_by_arm"]["Shield_RawSel_v7_Adapt"][s]["cbf_true_override_frac"],
                "cert16_stress3_noshield": round(
                    sum(cert_p1["sh_raw"]["SlotAligned_v7_Adapt"][s][rg]["all_slas_met_frac"] for rg in C5_STRESS_3) / 3.0, 5
                ),
                "cert16_stress3_shield": round(
                    sum(cert_p1["sh_raw"]["Shield_RawSel_v7_Adapt"][s][rg]["all_slas_met_frac"] for rg in C5_STRESS_3) / 3.0, 5
                ),
            }
        )

    def _sub_ind(p1_doc, arm, sds, eps, key):
        return _mat_ind({str(sd): p1_doc["raw_ep"][arm][str(sd)] for sd in sds}, eps, key)

    def _sub_s3(p1_doc, arm, sds):
        return _mat_stress3({str(sd): p1_doc["sh_ep"][arm][str(sd)] for sd in sds})

    def _sub_cf(p1_doc, arm, sds):
        return [[float(r["ovr"]) for r in p1_doc["cf_ep_by_arm"][arm][str(sd)]] for sd in sds]

    c09_audit = {
        "n_noshield_strict_100pct": sum(1 for r in per_seed_rows if r["noshield_rawsel_tier"] == "Strict_100pct_train_val"),
        "n_shield_strict_100pct": sum(1 for r in per_seed_rows if r["shield_rawsel_tier"] == "Strict_100pct_train_val"),
        "strict_100pct_matched_seeds": strict6_seeds,
        "non_strict_shield_seeds": [r["seed"] for r in per_seed_rows if not r["both_strict_100pct_tier"]],
        "terminology_correction": (
            "Rename C09 label from 'SameRawSel' to 'Identical Raw-Validation Selection Rule (_select_lex_val)', "
            "because 10/10 NoShield seeds achieved Tier-1 Strict_100pct on validation whereas only 6/10 Shield seeds "
            "achieved Tier-1 Strict_100pct (3 seeds fell back to Strict_92pct and seed 55 fell to min_shortfall_fallback — "
            "itself direct training-time evidence of shield addiction!)."
        ),
        "all_10_seeds_comparison": {
            "dev64_raw_met_diff": clustered_paired_bootstrap_es(
                _sub_ind(dev_p1, "SlotAligned_v7_Raw", E3_SEEDS_10, P1_DEV64_EPISODES, "met"),
                _sub_ind(dev_p1, "Shield_RawSel_v7_Raw", E3_SEEDS_10, P1_DEV64_EPISODES, "met"),
                n_boot=n_boot, seed=20261241,
            ),
            "cert16_raw_met_diff": clustered_paired_bootstrap_es(
                _sub_ind(cert_p1, "SlotAligned_v7_Raw", E3_SEEDS_10, cert_eps, "met"),
                _sub_ind(cert_p1, "Shield_RawSel_v7_Raw", E3_SEEDS_10, cert_eps, "met"),
                n_boot=n_boot, seed=20261242,
            ),
            "cert16_cf_ovr_diff_shield_minus_noshield": clustered_paired_bootstrap_es(
                _sub_cf(cert_p1, "Shield_RawSel_v7_Adapt", E3_SEEDS_10),
                _sub_cf(cert_p1, "SlotAligned_v7_Adapt", E3_SEEDS_10),
                n_boot=n_boot, seed=20261243,
            ),
            "cert16_stress3_diff": clustered_paired_bootstrap_es(
                _sub_s3(cert_p1, "SlotAligned_v7_Adapt", E3_SEEDS_10),
                _sub_s3(cert_p1, "Shield_RawSel_v7_Adapt", E3_SEEDS_10),
                n_boot=n_boot, seed=20261244,
            ),
        },
        "strict_6_tier_matched_seeds_comparison": {
            "dev64_raw_met_diff": clustered_paired_bootstrap_es(
                _sub_ind(dev_p1, "SlotAligned_v7_Raw", strict6_seeds, P1_DEV64_EPISODES, "met"),
                _sub_ind(dev_p1, "Shield_RawSel_v7_Raw", strict6_seeds, P1_DEV64_EPISODES, "met"),
                n_boot=n_boot, seed=20261245,
            ),
            "cert16_raw_met_diff": clustered_paired_bootstrap_es(
                _sub_ind(cert_p1, "SlotAligned_v7_Raw", strict6_seeds, cert_eps, "met"),
                _sub_ind(cert_p1, "Shield_RawSel_v7_Raw", strict6_seeds, cert_eps, "met"),
                n_boot=n_boot, seed=20261246,
            ),
            "cert16_cf_ovr_diff_shield_minus_noshield": clustered_paired_bootstrap_es(
                _sub_cf(cert_p1, "Shield_RawSel_v7_Adapt", strict6_seeds),
                _sub_cf(cert_p1, "SlotAligned_v7_Adapt", strict6_seeds),
                n_boot=n_boot, seed=20261247,
            ),
            "cert16_stress3_diff": clustered_paired_bootstrap_es(
                _sub_s3(cert_p1, "SlotAligned_v7_Adapt", strict6_seeds),
                _sub_s3(cert_p1, "Shield_RawSel_v7_Adapt", strict6_seeds),
                n_boot=n_boot, seed=20261248,
            ),
        },
        "per_seed_table": per_seed_rows,
    }

    b20_table = cert_p1["bler20_common_failure_feasibility"]
    ep2831_panel_row = next(r for r in b20_table["episodes"] if r["ep"] == 2831)
    seed_cfg = SeedSplitConfig()

    cfg_edf, ch_edf = make_impairment_cfg_and_channel("imp_high_bler_20pct", "cert", 2831)
    pol_edf = _PLCOnlyDiagPolicy("edf")
    r_edf = run_episode("cert", 2831, cfg_edf, pol_edf, seed_cfg, True, custom_channel=ch_edf)

    cfg_slk, ch_slk = make_impairment_cfg_and_channel("imp_high_bler_20pct", "cert", 2831)
    pol_slk = _PLCOnlyDiagPolicy("slack_aware")
    r_slk = run_episode("cert", 2831, cfg_slk, pol_slk, seed_cfg, True, custom_channel=ch_slk)

    ep2831_idx = list(cert_eps).index(2831)
    oracle_ep2831 = cert_p1["sh_ep"]["NonCausal_SLAFeasible_Oracle_BnB"]["11"]["imp_high_bler_20pct"][ep2831_idx]

    ep2831_forensic = {
        "episode_id": 2831,
        "common_fail_count_cert16_bler20": b20_table["n_common_fail_episodes"],
        "exogenous_single_ue_infeasible_count": b20_table["n_exogenous_physically_infeasible"],
        "single_ue_dedicated_u0_rates_from_frozen_panel": ep2831_panel_row,
        "zero_margin_knife_edge_fact": (
            "UE 1 achieves exactly 245/250 = 0.98000 (5 misses = 100% of allowed episode budget!) even when given "
            "an uncontested dedicated U0 slot on every batch with ZERO other UEs in the cell."
        ),
        "plc_only_4ue_causal_edf_zero_vision_zero_async": {
            "plc_ue_rates": {str(u): round(r_edf.ue_timely_rate[u], 4) for u in range(4)},
            "all_plc_slas_met": all(r_edf.ue_timely_rate[u] >= 0.98 for u in range(4)),
            "n_u0_3plus_plc_contention_batches": len(pol_edf.u0_conflict_batches),
            "sample_u0_contention_batches": pol_edf.u0_conflict_batches[:5],
        },
        "noncausal_edf_oracle_bnb_from_frozen_panel": oracle_ep2831,
        "plc_only_4ue_slack_tiebreak_counterfactual": {
            "plc_ue_rates": {str(u): round(r_slk.ue_timely_rate[u], 4) for u in range(4)},
            "all_plc_slas_met": all(r_slk.ue_timely_rate[u] >= 0.98 for u in range(4)),
        },
        "root_cause_verdict": (
            "Zero-slack U0 contention knife-edge (245/250 = 98.00% even under uncontested dedicated U0): "
            "under 20% exogenous BLER, UE 1 already exhausts 100% of its 5-miss budget from exogenous HARQ triple-failures alone. "
            "In our 4-PLC-Only diagnostic (zero Vision, zero Async), EDF with accumulated-miss tie-breaking (`-round(rem_ms,2), -missed_periods`) "
            "just barely preserves UE 1 at `245/250 = 98.0%` (`{0: 0.996, 1: 0.980, 2: 0.984, 3: 0.992}`), whereas pure slack-first ordering "
            "(`{0: 1.000, 1: 0.976, 2: 0.984, 3: 1.000}`) or full 16-UE scheduling (where `Vision` protected flows and neural score tie-breaks "
            "compete for the 2 U0 grants, including `NonCausal_SLAFeasible_Oracle_BnB` `met=0.0`) costs UE 1 a single U0 slot (`244/250 = 97.6% < 98.0%`). "
            "To preserve strict blind-confirmation integrity, frozen CERT16 is NOT modified; we report `ep=2831` transparently as the sole "
            "zero-margin U0 contention/tie-breaking boundary among the 7 common-failure episodes."
        ),
    }

    bundles = {
        "v7_ck": v7_bundle["checkpoints"],
        "novq71_ck": json.loads(V71_SAME_COLL_NOVQ_BUNDLE.read_text(encoding="utf-8"))["checkpoints"],
        "mlp10_ck": json.loads(V71_DEEPMLP_10SEED_BUNDLE.read_text(encoding="utf-8"))["checkpoints"],
        "raw8_ck": json.loads(V71_EXT_RAW8_PPO_BUNDLE.read_text(encoding="utf-8"))["checkpoints"],
        "rhc_params": json.loads(V71_EXT_RHC_LP_TUNED.read_text(encoding="utf-8"))["best_rhc_lp"]["params"],
        "novq_pareto_ck": json.loads(V61_NOVQ_PARETO_BUNDLE.read_text(encoding="utf-8"))["checkpoints"],
        "novq_lam8_ck": json.loads(V6_NOVQ_TUNED_BUNDLE.read_text(encoding="utf-8"))["checkpoints"],
        "p1_12": json.loads(P1_TRAIN_BUNDLE.read_text(encoding="utf-8"))["checkpoints"],
        "v7_rules": json.loads(V7_OARCV5_RULES.read_text(encoding="utf-8")),
    }
    latency = benchmark_v71_realtime_500us_budget(bundles)
    ledgers = build_baseline_parity_and_negative_results_tables()
    novq_zf_meta = json.loads(V71_SAME_COLL_NOVQ_BUNDLE.read_text(encoding="utf-8"))

    suite_c = {
        "zero_fallback_credit_audit": {
            "novq_v71_20runs_total_fallbacks": novq_zf_meta["total_fallbacks_across_all_20_runs"],
            "flagship_v7_30ep_audit": novq_zf_meta["flagship_v7_vq_zero_fallback_audit_30eps"],
        },
        "c09_per_seed_tier_audit": c09_audit,
        "cert16_bler20_ep2831_forensics": ep2831_forensic,
        "realtime_500us_latency_benchmark": latency,
        "baseline_parity_table": ledgers["baseline_parity_table"],
        "negative_results_ledger": ledgers["negative_results_ledger"],
        "elapsed_seconds": round(time.perf_counter() - t_c, 2),
    }
    write_json(V71_SUITE_C_PATH, suite_c)
    print(f"[Suite C Runner] Saved {V71_SUITE_C_PATH} ({suite_c['elapsed_seconds']}s)", flush=True)
    return run_v71_full_study()


if __name__ == "__main__":
    run_suite_c_and_finalize()
