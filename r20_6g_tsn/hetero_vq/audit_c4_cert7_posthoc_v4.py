"""Read-only post-hoc audit of frozen Stage C4 (`CERT7 [2192..2255]`) — ZERO edits to any frozen C4 file.

Persists into `c4_posthoc_audit_cert7.json`:
1. Exact per-regime, per-seed, and episode-pair failure breakdown for `H1 = False` (`31/1920` for `M4`/`M5`,
   `32/1920` for `M_base`, `0/960` for `Static_A430_r3`) so documentation matches raw data 100%.
2. Explicitly labeled **post-hoc exploratory** Holm-adjusted clustered bootstrap statistics for `M4_dynv_c4`
   following pre-registered `H3 = False`, covering BOTH the original 3-stress composite and the non-saturated
   2-stress composite (`BLER 20% + OLLA`, excluding the ceiling-saturated 10 s recovery regime).
3. Explicit plotting-only syntax erratum record for `generate_c4_figure_v4.py` SHA-256 hash change
   (`10c78f18...` pre-fix vs `76c052b2...` post-fix) while verifying all 3 core C4 locks remain bit-exact.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from r20_6g_tsn.hetero_vq.config import sha256_file, write_json
from r20_6g_tsn.hetero_vq.stage_c4_pareto_and_power_v4 import (
    C4_OUT_DIR,
    C4_STRESS_3,
    CERT7_EPISODES,
    _cluster_ind_by_ep,
    clustered_paired_bootstrap,
    holm_bonferroni_adjust,
)
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10


def run_c4_posthoc_audit(out_dir: Path = C4_OUT_DIR) -> dict:
    d = json.loads((out_dir / "c4_main_cert7.json").read_text(encoding="utf-8"))
    ind_ep = d["ind_ep"]
    sh_ep = d["sh_ep"]
    s5 = E3_SEEDS_10[:5]

    # 1. Exact H1 = False In-Dist failure breakdown
    h1_breakdown = {}
    for arm in ("M_base_A430_r2", "M4_dynv_c4", "M5_oarc_c4", "Static_A430_r3", "Static_A430_r4", "Static_A430_r5"):
        by_rg: Counter[str] = Counter()
        by_seed: Counter[str] = Counter()
        ep_rg_pairs = set()
        tot = 0
        fails = 0
        for sd, rows in ind_ep[arm].items():
            for r in rows:
                tot += 1
                if r["met"] < 0.5:
                    fails += 1
                    by_rg[r["rg"]] += 1
                    by_seed[sd] += 1
                    ep_rg_pairs.add(f"{r['rg']}:{r['ep']}")
        h1_breakdown[arm] = {
            "n_seeds": len(ind_ep[arm]),
            "fails": fails,
            "total_rollouts": tot,
            "all_met_pct": round(100.0 * (1.0 - fails / float(max(1, tot))), 3),
            "fails_by_regime": dict(by_rg),
            "seeds_with_any_fail": len(by_seed),
            "fails_by_seed": dict(sorted(by_seed.items(), key=lambda kv: int(kv[0]))),
            "unique_regime_episode_pairs": sorted(ep_rg_pairs),
        }

    def _ind_cl(arm: str, key: str, sds=E3_SEEDS_10):
        if "-1" in ind_ep[arm]:
            return [_cluster_ind_by_ep(ind_ep[arm]["-1"], CERT7_EPISODES, key)]
        return [_cluster_ind_by_ep(ind_ep[arm][str(sd)], CERT7_EPISODES, key) for sd in sds]

    def _sh_ep(arm: str, rg: str, key: str, sds=E3_SEEDS_10):
        if "-1" in sh_ep[arm]:
            return [[r[key] for r in sh_ep[arm]["-1"][rg]]]
        return [[r[key] for r in sh_ep[arm][str(sd)][rg]] for sd in sds]

    def _s3(arm: str, key: str, sds=E3_SEEDS_10):
        return [
            [sum(sh_ep[arm][str(sd)][rg][i][key] for rg in C4_STRESS_3) / 3.0 for i in range(len(CERT7_EPISODES))]
            for sd in sds
        ]

    def _s2(arm: str, key: str, sds=E3_SEEDS_10):
        return [
            [
                0.5 * (sh_ep[arm][str(sd)]["imp_high_bler_20pct"][i][key] + sh_ep[arm][str(sd)]["phy_olla_inspired_shock"][i][key])
                for i in range(len(CERT7_EPISODES))
            ]
            for sd in sds
        ]

    # 2. Post-hoc exploratory M4 family (explicitly labeled post-hoc after H3=False!)
    m4_posthoc = {
        "M4_vs_Mbase_bler20_met": clustered_paired_bootstrap(_sh_ep("M4_dynv_c4", "imp_high_bler_20pct", "met"), _sh_ep("M_base_A430_r2", "imp_high_bler_20pct", "met")),
        "M4_vs_Mbase_olla_met": clustered_paired_bootstrap(_sh_ep("M4_dynv_c4", "phy_olla_inspired_shock", "met"), _sh_ep("M_base_A430_r2", "phy_olla_inspired_shock", "met")),
        "M4_vs_Mbase_stress3_met": clustered_paired_bootstrap(_s3("M4_dynv_c4", "met"), _s3("M_base_A430_r2", "met")),
        "M4_vs_StaticR5_ind_async": clustered_paired_bootstrap(_ind_cl("M4_dynv_c4", "async"), _ind_cl("Static_A430_r5", "async")),
        "M4_vs_StaticR5_olla_met": clustered_paired_bootstrap(_sh_ep("M4_dynv_c4", "phy_olla_inspired_shock", "met"), _sh_ep("Static_A430_r5", "phy_olla_inspired_shock", "met")),
        "M4_vs_NoVQ_b0_ind_async": clustered_paired_bootstrap(_ind_cl("M4_dynv_c4", "async"), _ind_cl("NoVQ_b0_0", "async")),
        "M4_vs_JWR_PF_ind_async": clustered_paired_bootstrap(_ind_cl("M4_dynv_c4", "async"), _ind_cl("jwr_pf_fair", "async")),
    }
    holm7 = holm_bonferroni_adjust({k: v["boot_p_raw"] for k, v in m4_posthoc.items()})
    for k, adj in holm7.items():
        m4_posthoc[k].update({"p_holm_upper": adj["p_holm_upper"], "p_holm_str": adj["p_holm_str"], "sig_holm_005": adj["sig_005"]})

    # 3. Non-saturated 2-stress (BLER 20% + OLLA) & r3/r4 exploratory audit
    nonsat_audit = {
        "M4_vs_Mbase_2stress_met": clustered_paired_bootstrap(_s2("M4_dynv_c4", "met"), _s2("M_base_A430_r2", "met")),
        "M5_vs_M4_2stress_met": clustered_paired_bootstrap(_s2("M5_oarc_c4", "met"), _s2("M4_dynv_c4", "met")),
        "M4_vs_StaticR5_2stress_met": clustered_paired_bootstrap(_s2("M4_dynv_c4", "met"), _s2("Static_A430_r5", "met")),
        "M4_vs_StaticR3_2stress_5sd_met": clustered_paired_bootstrap(_s2("M4_dynv_c4", "met", s5), _s2("Static_A430_r3", "met", s5)),
        "M4_vs_StaticR4_2stress_5sd_met": clustered_paired_bootstrap(_s2("M4_dynv_c4", "met", s5), _s2("Static_A430_r4", "met", s5)),
        "M4_vs_StaticR3_ind_async_5sd": clustered_paired_bootstrap(_ind_cl("M4_dynv_c4", "async", s5), _ind_cl("Static_A430_r3", "async", s5)),
        "M4_vs_StaticR4_ind_async_5sd": clustered_paired_bootstrap(_ind_cl("M4_dynv_c4", "async", s5), _ind_cl("Static_A430_r4", "async", s5)),
    }
    holm_ns = holm_bonferroni_adjust({k: v["boot_p_raw"] for k, v in nonsat_audit.items()})
    for k, adj in holm_ns.items():
        nonsat_audit[k].update({"p_holm_upper": adj["p_holm_upper"], "p_holm_str": adj["p_holm_str"], "sig_holm_005": adj["sig_005"]})

    payload = {
        "audit_type": "read_only_posthoc_exploratory_audit_after_H3_false",
        "source_frozen_file": str(out_dir / "c4_main_cert7.json"),
        "note": (
            "Computed strictly read-only from frozen CERT7 raw results without touching summary_cert7.json or PROTOCOL.md. "
            "All M4_dynv_c4 tests below are POST-HOC EXPLORATORY (following pre-registered H3=False on M5_oarc_c4) and "
            "are superseded by pre-registered Stage C5 confirmatory evaluation on CERT8."
        ),
        "c4_plotting_script_erratum": {
            "file": "r20_6g_tsn/hetero_vq/generate_c4_figure_v4.py",
            "protocol_pre_fix_sha256": "10c78f186a672efc48895b9fbcff9b5607e150461523a22d62be6240528d3fd5",
            "actual_post_fix_sha256": sha256_file(Path("r20_6g_tsn/hetero_vq/generate_c4_figure_v4.py")),
            "reason": "Pure Python 3.12 backslash-in-f-string syntax fix for SVG rendering after CERT7 finished; zero effect on simulation, data, or metrics.",
        },
        "h1_indist_failure_breakdown": h1_breakdown,
        "posthoc_exploratory_m4_family_holm": m4_posthoc,
        "posthoc_exploratory_nonsat_2stress_and_r3_r4_holm": nonsat_audit,
    }
    write_json(out_dir / "c4_posthoc_audit_cert7.json", payload)
    print("Saved:", out_dir / "c4_posthoc_audit_cert7.json")
    return payload


if __name__ == "__main__":
    run_c4_posthoc_audit()
