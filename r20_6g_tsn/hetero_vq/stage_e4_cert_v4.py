"""Stage E4 One-Shot Blind Confirmation on Unseen CERT [2000..2031] (User-Approved Protocol).

Executes the pre-registered, frozen Stage E4 blind confirmation protocol:
  `r20_6g_tsn/artifacts/hetero_vq_v4_stage_e4_cert_20261125/PROTOCOL.md`

Strict Scientific & Engineering Guarantees:
1. ZERO new training, ZERO weight modifications, ZERO rule re-selection.
2. Pre-flight SHA-256 verification of all 11 locked frozen checkpoint & core code files before
   touching a single CERT episode (aborts immediately on any mismatch).
3. Evaluates all 15 frozen arms across CERT [2000..2031] (32 unseen episodes = 2x DEV):
   - 3 in-distribution regimes (96 episodes/seed = 960 paired episodes across 10 seeds)
   - 4 zero-retraining OOD regimes (128 episodes/seed = 1,280 paired OOD episodes across 10 seeds)
   - Dual-channel clean same-state causal audit on unseen CERT [2000..2007] (64 snapshots/seed)
4. Saves per-phase intermediate JSON caches so OS interruption cannot waste blind compute,
   and requires explicit `--i-confirm-approved-one-shot-cert` flag to unlock `allow_cert=True`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple

from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    DECISION_OFFSET_NS,
    PERIOD_NS,
    SeedSplitConfig,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import EpisodeResult, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import (
    HierarchicalLyapunovVQPolicy,
    episode_allowed_miss_budget,
)
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel
from r20_6g_tsn.hetero_vq.probes_e1 import _aggregate
from r20_6g_tsn.hetero_vq.stage_e3_1_v4 import _avg_multidim_3reg
from r20_6g_tsn.hetero_vq.stage_e3_3_controls_v4 import CONTROLS_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_e3_3_fair_rules_and_diag_v4 import hierarchical_paired_bootstrap
from r20_6g_tsn.hetero_vq.stage_e3_3_v4 import E3_3_OUT_DIR, SAFETY_KAPPA
from r20_6g_tsn.hetero_vq.stage_e3_4_v4 import (
    CBF_GAIN,
    CBF_GUARD_R,
    E3_4_OUT_DIR,
    build_e3_4_cbf_rule_grid,
    build_fixed_reference_rules,
)
from r20_6g_tsn.hetero_vq.stage_e3_5_v4 import E3_5_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_e3_v4 import (
    E3_SEEDS_10,
    IN_DIST_REGIMES,
    OOD_REGIMES,
    _benchmark_latency_us,
    _mean_std,
    exact_paired_stats,
    make_ood_config_and_sinr,
)
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


E4_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_e4_cert_20261125")
CERT_EPISODES: Tuple[int, ...] = tuple(range(2000, 2032))  # 32 blind episodes = 2x DEV
CERT_CAUSAL_EPISODES: Tuple[int, ...] = tuple(range(2000, 2008))  # 8 eps x 8 batches = 64 snapshots/seed

EXPECTED_SHA256: Dict[str, str] = {
    "r20_6g_tsn/artifacts/hetero_vq_v4_stage_e3_3_20261125/e3_3_checkpoints.json": "c2aaaff89f18657a4045678d6b4b229b53dc8d5e3f0b5eb5ed7a3b1c4151e85d",
    "r20_6g_tsn/artifacts/hetero_vq_v4_stage_e3_3_controls_20261125/novq_buf_train_checkpoints.json": "4e01719c8237d74dab39050221ec428b3fde038236c92296c842f39b869327eb",
    "r20_6g_tsn/artifacts/hetero_vq_v4_stage_e3_5_20261125/e3_5_checkpoints.json": "5839297b36e6dc47e05651e3b4cdab567fe8473a5129a54b18593736683a6e87",
    "r20_6g_tsn/artifacts/hetero_vq_v4_stage_e3_4_20261125/e3_4_checkpoints.json": "efbd33397edcdcd5085b9a4fcaa398dbc925658aeed5aa0b2f7911de7ed6a749",
    "r20_6g_tsn/artifacts/hetero_vq_v4_stage_e3_4_20261125/train_cbf_rule_sweep.csv": "32bef17d9591c50c7204000ee62482e86818949595eee5e1d22185e2a46c02f2",
    "r20_6g_tsn/hetero_vq/config.py": "e1e0db0115a1f0a653b34979a2e715198a0bdb273bef2a8d8477fc46a7621b00",
    "r20_6g_tsn/hetero_vq/physics.py": "03ac0bb88dd5abf9f4de6627d126cbb7cfd8d1c3f924ec7c80b37cc283b28de9",
    "r20_6g_tsn/hetero_vq/vq_ledger.py": "e0bca12e05183d4b075a7dfd221735fd8a7d045891eff3091496a2e54c92ef27",
    "r20_6g_tsn/hetero_vq/env.py": "069927d7bc46d6f8f10b9f48f42b7fb87f66a0316fca6098c019eaa46d4b1aa5",
    "r20_6g_tsn/hetero_vq/hlg_vq_rl.py": "0f6cc6f6505c4898ddfb09050de5e9b782784e78266e0e7fb84ec5b117fe0708",
    "r20_6g_tsn/hetero_vq/stage_e3_3_controls_v4.py": "2ae9db44f25c7f6fd877159155f7c2ac582cc7149ac9c6869f0dd4fe5320c377",
}


def verify_locked_artifacts() -> Dict[str, str]:
    """Verify exact SHA-256 of all 11 frozen protocol dependencies before touching CERT."""
    verified: Dict[str, str] = {}
    for rel, expected in EXPECTED_SHA256.items():
        p = Path(rel)
        if not p.exists():
            raise FileNotFoundError(f"Missing locked artifact: {rel}")
        actual = sha256_file(p)
        if actual != expected:
            raise RuntimeError(f"SHA-256 mismatch on {rel}: expected {expected}, got {actual}")
        verified[rel] = actual
    return verified


def _run_cert_regime_episode(
    ep_id: int,
    regime: str,
    cfg: CellConfig,
    pol: object,
    seed_cfg: SeedSplitConfig,
) -> EpisodeResult:
    custom_m = None
    custom_c = None
    sinr_off = -2.0 if regime == "harsh_clutter_inf" else 0.0
    if regime == "drift_surge_inf":
        custom_m, custom_c = build_v4_drift_surge_episode("cert", ep_id, cfg)
    return run_episode(
        split="cert",
        episode_id=ep_id,
        cfg=cfg,
        policy=pol,  # type: ignore[arg-type]
        seed_cfg=seed_cfg,
        allow_cert=True,
        sinr_offset_db=sinr_off,
        custom_messages=custom_m,
        custom_channel=custom_c,
    )


def _eval_cert_indist_worker(args: Tuple[str, int, object, CellConfig, SeedSplitConfig]) -> Tuple[str, int, dict, List[dict]]:
    arm, sd, pol, cfg, seed_cfg = args
    by_rg: Dict[str, dict] = {}
    flat_eps: List[dict] = []
    for rg in IN_DIST_REGIMES:
        eps = [_run_cert_regime_episode(ep, rg, cfg, pol, seed_cfg) for ep in CERT_EPISODES]
        by_rg[rg] = _aggregate(eps, cfg.total_batches)
        for r in eps:
            flat_eps.append({
                "rg": rg, "ep": r.episode_id,
                "sf": r.sla_shortfall_sum,
                "met": 1.0 if r.all_protected_slas_met else 0.0,
                "async": r.class_timely_rate["async_event"],
                "wue": r.class_worst_ue_rate["async_event"],
                "overall": r.overall_timely_rate,
                "p99": r.p99_e2e_delay_ms,
                "prb": r.prb_utilization,
                "exp_kb": r.costs["expired_ip_bytes"] / 1024.0,
            })
    return arm, sd, {"three_regime": _avg_multidim_3reg(by_rg), "by_regime": by_rg}, flat_eps


def _eval_cert_ood_worker(args: Tuple[str, int, object, CellConfig, SeedSplitConfig]) -> Tuple[str, int, dict, Dict[str, List[dict]], dict]:
    arm, sd, pol, base_cfg, seed_cfg = args
    by_rg: Dict[str, dict] = {}
    ep_by_rg: Dict[str, List[dict]] = {}
    tight_diag: dict = {}
    for rg in OOD_REGIMES:
        ood_cfg, sinr_off = make_ood_config_and_sinr(rg, base_cfg)
        eps: List[EpisodeResult] = [
            run_episode("cert", ep, ood_cfg, pol, seed_cfg=seed_cfg, allow_cert=True, sinr_offset_db=sinr_off)  # type: ignore[arg-type]
            for ep in CERT_EPISODES
        ]
        by_rg[rg] = _aggregate(eps, ood_cfg.total_batches)
        ep_by_rg[rg] = [
            {
                "ep": r.episode_id,
                "sf": r.sla_shortfall_sum,
                "met": 1.0 if r.all_protected_slas_met else 0.0,
                "async": r.class_timely_rate["async_event"],
                "wue": r.class_worst_ue_rate["async_event"],
                "p99": r.p99_e2e_delay_ms,
                "prb": r.prb_utilization,
            }
            for r in eps
        ]
        if rg == "ood_sla_tighten":
            n = float(len(eps))
            plc_fail = vis_fail = 0
            plc_sf = vis_sf = 0.0
            for r in eps:
                psf = sum(max(0.0, 0.99 - r.ue_timely_rate[u]) for u in range(0, 4))
                vsf = sum(max(0.0, 0.95 - r.ue_timely_rate[u]) for u in range(4, 8))
                plc_sf += psf
                vis_sf += vsf
                if psf > 1e-12:
                    plc_fail += 1
                if vsf > 1e-12:
                    vis_fail += 1
            tight_diag = {
                "all_met_frac": sum(1.0 for r in eps if r.all_protected_slas_met) / n,
                "plc_all_met_frac": 1.0 - plc_fail / n,
                "vis_all_met_frac": 1.0 - vis_fail / n,
                "mean_total_sf": sum(r.sla_shortfall_sum for r in eps) / n,
                "mean_plc_sf": plc_sf / n,
                "mean_vis_sf": vis_sf / n,
                "mean_plc_rate": sum(r.class_timely_rate["motion_plc"] for r in eps) / n,
                "mean_vis_rate": sum(r.class_timely_rate["vision_sensor"] for r in eps) / n,
                "mean_plc_wue": sum(r.class_worst_ue_rate["motion_plc"] for r in eps) / n,
                "mean_vis_wue": sum(r.class_worst_ue_rate["vision_sensor"] for r in eps) / n,
                "mean_async_rate": sum(r.class_timely_rate["async_event"] for r in eps) / n,
            }
    return arm, sd, by_rg, ep_by_rg, tight_diag


def run_cert_dual_causal_audit(
    ckpts: Dict[str, List[float]],
    cfg: CellConfig,
    safety_kappa: float = SAFETY_KAPPA,
    cbf_gain: float = CBF_GAIN,
    cbf_guard_r: int = CBF_GUARD_R,
    cbf_use_ref_horizon: bool = False,
) -> dict:
    """Clean 10-seed dual-channel same-state causal audit on unseen CERT [2000..2007] (64 snapshots/seed)."""
    snapshots = []
    for ep in CERT_CAUSAL_EPISODES:
        ch = InFCorrelatedChannel("cert", ep, cfg.num_ues, cfg.total_batches, cfg.channel)
        for batch in (40, 120, 200, 320, 440, 560, 680, 800):
            snapshots.append((ep, batch, ch))

    budgets = [
        episode_allowed_miss_budget(cfg.class_of_ue(u).sla_target_timely, cfg.class_of_ue(u).period_ns, cfg.episode_duration_ns)
        if (cfg.class_of_ue(u).is_periodic and cfg.class_of_ue(u).is_protected_sla)
        else 0
        for u in range(cfg.num_ues)
    ]

    per_seed = []
    for sd in E3_SEEDS_10:
        pol = HierarchicalLyapunovVQPolicy(
            ckpts[str(sd)], True, f"cert_ca_s{sd}", "full",
            safety_kappa=safety_kappa, cbf_gain=cbf_gain, cbf_guard_r=cbf_guard_r,
            cbf_use_ref_horizon=cbf_use_ref_horizon,
        )
        pt = pp_vq = pu0_vq = pp_cbf = pu0_cbf = at = ap = 0
        for _, batch, ch in snapshots:
            cut_ns = batch * PERIOD_NS + DECISION_OFFSET_NS
            ledger = HeteroVQLedger(cfg)
            for u in range(8, 14):
                ledger.ues[u].observe_sr(cut_ns - 500_000, cut_ns - 1_000_000, 0)
                ledger.ues[u].since_ns = cut_ns - 6_000_000
            ledger.sync_all(cut_ns)
            for st in ledger.ues:
                st.vq_sla_debt = 0.0
                st.vq_starvation = 0.0
                st.public_completed_periods = 0
                st.public_missed_periods = 0
            pol.reset(cfg)
            base_map = {u: pos for u, pos in pol.select_grants(batch, cut_ns, ledger, ch, cfg)}

            for u in range(0, 8):
                if ledger.ues[u].estimate()[0] <= 0 or base_map.get(u) == 0:
                    continue
                pt += 1
                old_pos = base_map.get(u, -1)

                ledger.ues[u].vq_sla_debt = 1.5
                pol.reset(cfg)
                new_map_vq = {ue: pos for ue, pos in pol.select_grants(batch, cut_ns, ledger, ch, cfg)}
                ledger.ues[u].vq_sla_debt = 0.0
                np_vq = new_map_vq.get(u, -1)
                if (old_pos == -1 and np_vq in (0, 1)) or (old_pos == 1 and np_vq == 0):
                    pp_vq += 1
                if np_vq == 0:
                    pu0_vq += 1

                ledger.ues[u].public_missed_periods = max(0, budgets[u] - 1)
                pol.reset(cfg)
                new_map_cbf = {ue: pos for ue, pos in pol.select_grants(batch, cut_ns, ledger, ch, cfg)}
                ledger.ues[u].public_missed_periods = 0
                np_cbf = new_map_cbf.get(u, -1)
                if (old_pos == -1 and np_cbf in (0, 1)) or (old_pos == 1 and np_cbf == 0):
                    pp_cbf += 1
                if np_cbf == 0:
                    pu0_cbf += 1

            for u in range(8, 14):
                if u in base_map:
                    continue
                at += 1
                ledger.ues[u].vq_starvation = 4.5
                pol.reset(cfg)
                new_map = {ue: pos for ue, pos in pol.select_grants(batch, cut_ns, ledger, ch, cfg)}
                ledger.ues[u].vq_starvation = 0.0
                if u in new_map:
                    ap += 1

        per_seed.append({
            "seed": sd,
            "prot_states_tested": pt,
            "vq_prot_promoted_rate": round(pp_vq / float(max(1, pt)), 4),
            "vq_prot_to_u0_rate": round(pu0_vq / float(max(1, pt)), 4),
            "cbf_prot_promoted_rate": round(pp_cbf / float(max(1, pt)), 4),
            "cbf_prot_to_u0_rate": round(pu0_cbf / float(max(1, pt)), 4),
            "async_states_tested": at,
            "async_promoted_rate": round(ap / float(max(1, at)), 4),
        })

    n = float(len(per_seed))
    return {
        "n_snapshots_per_seed": len(snapshots),
        "mean_vq_prot_promoted_rate": round(sum(r["vq_prot_promoted_rate"] for r in per_seed) / n, 4),
        "mean_vq_prot_to_u0_rate": round(sum(r["vq_prot_to_u0_rate"] for r in per_seed) / n, 4),
        "mean_cbf_prot_promoted_rate": round(sum(r["cbf_prot_promoted_rate"] for r in per_seed) / n, 4),
        "mean_cbf_prot_to_u0_rate": round(sum(r["cbf_prot_to_u0_rate"] for r in per_seed) / n, 4),
        "mean_async_promoted_rate": round(sum(r["async_promoted_rate"] for r in per_seed) / n, 4),
        "per_seed": per_seed,
    }


def _build_all_arms(cfg: CellConfig) -> Tuple[Dict[str, object], Dict[str, Dict[str, List[float]]]]:
    e33_all = json.loads((E3_3_OUT_DIR / "e3_3_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
    nvb_ckpts = json.loads((CONTROLS_OUT_DIR / "novq_buf_train_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
    e34_ckpts = json.loads((E3_4_OUT_DIR / "e3_4_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]["cem_hlg_cbf_vq_rl"]
    e35_ckpts = json.loads((E3_5_OUT_DIR / "e3_5_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]["cem_hlg_hccbf_vq_rl"]

    rule_map: Dict[str, object] = {pol.name: pol for _, pol in build_e3_4_cbf_rule_grid()}  # type: ignore[attr-defined]
    for _, pol in build_fixed_reference_rules():
        rule_map[pol.name] = pol  # type: ignore[attr-defined]

    ckpt_bundle = {
        "e3_3_buf": e33_all["cem_hlg_buf_vq_rl"],
        "e3_3_novq": e33_all["cem_rl_no_vq"],
        "novq_buf_train": nvb_ckpts,
        "e3_4_cbf": e34_ckpts,
        "e3_5_hccbf": e35_ckpts,
    }
    return rule_map, ckpt_bundle


def run_stage_e4_cert(out_dir: Path = E4_OUT_DIR, max_workers: int = 8) -> dict:
    t0 = time.perf_counter()
    proto_path = out_dir / "PROTOCOL.md"
    if not proto_path.exists():
        raise FileNotFoundError(f"Frozen protocol missing: {proto_path}")

    verified_hashes = verify_locked_artifacts()
    cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    rule_map, ckpts = _build_all_arms(cfg)

    reg = {
        "stage": "Stage_E4_v4_one_shot_blind_cert_confirmation",
        "artifact_id": out_dir.name,
        "approved_by_user_timestamp": "2026-11-25T19:02:58+08:00",
        "primary_candidate": "e3_3_plus_cbf_shield",
        "safety_kappa": SAFETY_KAPPA,
        "cbf_gain": CBF_GAIN,
        "cbf_guard_r": CBF_GUARD_R,
        "cert_episodes": [CERT_EPISODES[0], CERT_EPISODES[-1]],
        "n_cert_episodes": len(CERT_EPISODES),
        "cert_causal_episodes": [CERT_CAUSAL_EPISODES[0], CERT_CAUSAL_EPISODES[-1]],
        "protocol_sha256": sha256_file(proto_path),
        "runner_sha256": sha256_file(Path("r20_6g_tsn/hetero_vq/stage_e4_cert_v4.py")),
        "verified_locked_artifacts_sha256": verified_hashes,
        "seeds_10": list(E3_SEEDS_10),
        "cert_unlocked_for_one_shot_confirmation": True,
    }
    write_json(out_dir / "registration.json", reg)
    print(f"[E4 CERT] All 11 SHA-256 locks verified & registration frozen in {out_dir}", flush=True)

    eval_rules = ("cbf_gvq_g1_h", "cbf_la_ag1_h", "cbf_la_l3_h", "bgvq_g1_h", "gate_vq_g4", "gate_vq_pack_p3", "protected_first_witness", "edf")

    # Phase 1: CERT [2000..2031] 3-Regime In-Distribution Blind Evaluation (96 eps/seed)
    ind_cache = out_dir / "cert_indist_raw.json"
    t_ind0 = time.perf_counter()
    if ind_cache.exists():
        saved_ind = json.loads(ind_cache.read_text(encoding="utf-8"))
        raw_cert_ind, ep_cert_ind, t_ind_s = saved_ind["raw"], saved_ind["ep"], float(saved_ind["seconds"])
        print(f"[E4 Phase 1] Loaded cached CERT in-dist results ({t_ind_s:.1f}s).", flush=True)
    else:
        ind_jobs: List[Tuple[str, int, object, CellConfig, SeedSplitConfig]] = [(nm, -1, rule_map[nm], cfg, seed_cfg) for nm in eval_rules]
        for sd in E3_SEEDS_10:
            s = str(sd)
            ind_jobs.append(("e3_3_plus_cbf_shield", sd, HierarchicalLyapunovVQPolicy(ckpts["e3_3_buf"][s], True, f"e4_sh_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=CBF_GAIN, cbf_guard_r=CBF_GUARD_R), cfg, seed_cfg))
            ind_jobs.append(("e3_3_plus_cbf_shield_zeroed", sd, HierarchicalLyapunovVQPolicy(ckpts["e3_3_buf"][s], False, f"e4_zr_s{sd}", "no_vq", safety_kappa=0.0, cbf_gain=0.0), cfg, seed_cfg))
            ind_jobs.append(("cem_rl_no_vq_buf_train", sd, HierarchicalLyapunovVQPolicy(ckpts["novq_buf_train"][s], False, f"e4_nvb_s{sd}", "no_vq", safety_kappa=0.0, cbf_gain=0.0), cfg, seed_cfg))
            ind_jobs.append(("cem_rl_no_vq", sd, HierarchicalLyapunovVQPolicy(ckpts["e3_3_novq"][s], False, f"e4_nv_s{sd}", "no_vq", safety_kappa=0.0, cbf_gain=0.0), cfg, seed_cfg))
            ind_jobs.append(("e3_3_hlg_buf", sd, HierarchicalLyapunovVQPolicy(ckpts["e3_3_buf"][s], True, f"e4_e33_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=0.0), cfg, seed_cfg))
            ind_jobs.append(("e3_5_hlg_hccbf_vq_rl", sd, HierarchicalLyapunovVQPolicy(ckpts["e3_5_hccbf"][s], True, f"e4_e35_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=CBF_GAIN, cbf_guard_r=CBF_GUARD_R, cbf_use_ref_horizon=True), cfg, seed_cfg))
            ind_jobs.append(("e3_4_hlg_cbf_vq_rl", sd, HierarchicalLyapunovVQPolicy(ckpts["e3_4_cbf"][s], True, f"e4_e34_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=CBF_GAIN, cbf_guard_r=CBF_GUARD_R), cfg, seed_cfg))

        raw_cert_ind = {}
        ep_cert_ind = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, rec, flat_eps in pool.map(_eval_cert_indist_worker, ind_jobs):
                raw_cert_ind.setdefault(arm, {})[str(sd)] = rec
                ep_cert_ind.setdefault(arm, {})[str(sd)] = flat_eps
        t_ind_s = time.perf_counter() - t_ind0
        write_json(ind_cache, {"seconds": round(t_ind_s, 3), "raw": raw_cert_ind, "ep": ep_cert_ind})
        print(f"[E4 Phase 1] CERT [2000..2031] 3-regime in-dist ({len(ind_jobs)} jobs x 96 eps) done in {t_ind_s:.1f}s.", flush=True)

    # Phase 2: CERT [2000..2031] 4-Regime Zero-Retraining OOD Evaluation (128 eps/seed)
    ood_cache = out_dir / "cert_ood_raw.json"
    t_ood0 = time.perf_counter()
    if ood_cache.exists():
        saved_ood = json.loads(ood_cache.read_text(encoding="utf-8"))
        raw_cert_ood, ep_cert_ood, tight_raw, t_ood_s = saved_ood["raw"], saved_ood["ep"], saved_ood["tight"], float(saved_ood["seconds"])
        print(f"[E4 Phase 2] Loaded cached CERT OOD results ({t_ood_s:.1f}s).", flush=True)
    else:
        ood_jobs: List[Tuple[str, int, object, CellConfig, SeedSplitConfig]] = [(nm, -1, rule_map[nm], cfg, seed_cfg) for nm in eval_rules]
        for sd in E3_SEEDS_10:
            s = str(sd)
            ood_jobs.append(("e3_3_plus_cbf_shield", sd, HierarchicalLyapunovVQPolicy(ckpts["e3_3_buf"][s], True, f"e4_sh_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=CBF_GAIN, cbf_guard_r=CBF_GUARD_R), cfg, seed_cfg))
            ood_jobs.append(("cem_rl_no_vq_buf_train", sd, HierarchicalLyapunovVQPolicy(ckpts["novq_buf_train"][s], False, f"e4_nvb_s{sd}", "no_vq", safety_kappa=0.0, cbf_gain=0.0), cfg, seed_cfg))
            ood_jobs.append(("cem_rl_no_vq", sd, HierarchicalLyapunovVQPolicy(ckpts["e3_3_novq"][s], False, f"e4_nv_s{sd}", "no_vq", safety_kappa=0.0, cbf_gain=0.0), cfg, seed_cfg))
            ood_jobs.append(("e3_3_hlg_buf", sd, HierarchicalLyapunovVQPolicy(ckpts["e3_3_buf"][s], True, f"e4_e33_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=0.0), cfg, seed_cfg))
            ood_jobs.append(("e3_5_hlg_hccbf_vq_rl", sd, HierarchicalLyapunovVQPolicy(ckpts["e3_5_hccbf"][s], True, f"e4_e35_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=CBF_GAIN, cbf_guard_r=CBF_GUARD_R, cbf_use_ref_horizon=True), cfg, seed_cfg))
            ood_jobs.append(("e3_4_hlg_cbf_vq_rl", sd, HierarchicalLyapunovVQPolicy(ckpts["e3_4_cbf"][s], True, f"e4_e34_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=CBF_GAIN, cbf_guard_r=CBF_GUARD_R), cfg, seed_cfg))

        raw_cert_ood = {}
        ep_cert_ood = {}
        tight_raw = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, by_rg, ep_by_rg, tdiag in pool.map(_eval_cert_ood_worker, ood_jobs):
                raw_cert_ood.setdefault(arm, {})[str(sd)] = by_rg
                ep_cert_ood.setdefault(arm, {})[str(sd)] = ep_by_rg
                tight_raw.setdefault(arm, []).append(tdiag)
        t_ood_s = time.perf_counter() - t_ood0
        write_json(ood_cache, {"seconds": round(t_ood_s, 3), "raw": raw_cert_ood, "ep": ep_cert_ood, "tight": tight_raw})
        print(f"[E4 Phase 2] CERT [2000..2031] 4-regime OOD ({len(ood_jobs)} jobs x 128 eps) done in {t_ood_s:.1f}s.", flush=True)

    # Phase 3: Blind Dual-Channel Causal Audit (CERT [2000..2007]) & Pure Decision Latency
    t_ca0 = time.perf_counter()
    causal_primary = run_cert_dual_causal_audit(ckpts["e3_3_buf"], cfg, SAFETY_KAPPA, CBF_GAIN, CBF_GUARD_R, cbf_use_ref_horizon=False)
    causal_e35 = run_cert_dual_causal_audit(ckpts["e3_5_hccbf"], cfg, SAFETY_KAPPA, CBF_GAIN, CBF_GUARD_R, cbf_use_ref_horizon=True)
    pol_lat = HierarchicalLyapunovVQPolicy(ckpts["e3_3_buf"][str(E3_SEEDS_10[0])], True, "e3_3_plus_cbf_shield", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=CBF_GAIN, cbf_guard_r=CBF_GUARD_R)
    lat_rl_map = _benchmark_latency_us(cfg, pol_lat)  # type: ignore[arg-type]
    lat_gvq_map = _benchmark_latency_us(cfg, rule_map["cbf_gvq_g1_h"])  # type: ignore[arg-type]
    lat_la_map = _benchmark_latency_us(cfg, rule_map["cbf_la_ag1_h"])  # type: ignore[arg-type]
    lat_rl_us = float(lat_rl_map["e3_3_plus_cbf_shield"])
    lat_gvq_us = float(lat_gvq_map["cbf_gvq_g1_h"])
    lat_la_us = float(lat_la_map["cbf_la_ag1_h"])
    speedup_la = round(lat_la_us / max(1e-6, lat_rl_us), 2)
    t_ca_s = time.perf_counter() - t_ca0
    print(f"[E4 Phase 3] Blind dual causal audit & latency done in {t_ca_s:.1f}s | lat={lat_rl_us:.1f}us ({speedup_la:.2f}x vs cbf_la_ag1_h).", flush=True)

    # Phase 4: Full Multi-Dimensional Aggregation, Hierarchical Bootstrap (B=4000) & Gate Adjudication
    metric_keys = (
        "mean_sla_shortfall", "all_slas_met_frac", "motion_plc_rate", "motion_plc_worst_ue",
        "vision_sensor_rate", "vision_sensor_worst_ue", "async_event_rate", "async_worst_ue",
        "overall_timely_rate", "mean_e2e_delay_ms", "p99_e2e_delay_ms", "mean_expired_kb",
        "gate_flips", "prb_utilization",
    )
    arm_summary: Dict[str, dict] = {}
    for arm, sd_map in raw_cert_ind.items():
        recs = list(sd_map.values())
        arm_summary[arm] = {}
        for k in metric_keys:
            m, s = _mean_std([r["three_regime"][k] for r in recs])
            arm_summary[arm][f"{k}_mean"] = round(m, 5)
            arm_summary[arm][f"{k}_std"] = round(s, 5)

    ood_summary: Dict[str, Dict[str, dict]] = {rg: {} for rg in OOD_REGIMES}
    for rg in OOD_REGIMES:
        for arm, sd_map in raw_cert_ood.items():
            recs = [v[rg] for v in sd_map.values()]
            ood_summary[rg][arm] = {}
            for k in ("mean_sla_shortfall", "all_slas_met_frac", "motion_plc_rate", "vision_sensor_rate", "async_event_rate", "async_event_worst_ue", "overall_timely_rate", "p99_e2e_delay_ms", "prb_utilization"):
                m, s = _mean_std([r[k] for r in recs])
                ood_summary[rg][arm][f"{k}_mean"] = round(m, 5)
                ood_summary[rg][arm][f"{k}_std"] = round(s, 5)

    tight_breakdown: Dict[str, dict] = {}
    for arm, recs in tight_raw.items():
        n = float(len(recs))
        tight_breakdown[arm] = {
            k: round(sum(r[k] for r in recs) / n, 5)
            for k in ("all_met_frac", "plc_all_met_frac", "vis_all_met_frac", "mean_total_sf", "mean_plc_sf", "mean_vis_sf", "mean_plc_rate", "mean_vis_rate", "mean_plc_wue", "mean_vis_wue", "mean_async_rate")
        }

    def _mat_ind(arm: str, key: str) -> List[List[float]]:
        if "-1" in ep_cert_ind[arm]:
            vals = [row[key] for row in ep_cert_ind[arm]["-1"]]
            return [vals for _ in E3_SEEDS_10]
        return [[row[key] for row in ep_cert_ind[arm][str(sd)]] for sd in E3_SEEDS_10]

    def _mat_ood(arm: str, rg: str, key: str) -> List[List[float]]:
        if "-1" in ep_cert_ood[arm]:
            vals = [row[key] for row in ep_cert_ood[arm]["-1"][rg]]
            return [vals for _ in E3_SEEDS_10]
        return [[row[key] for row in ep_cert_ood[arm][str(sd)][rg]] for sd in E3_SEEDS_10]

    def _s10_ind(arm: str, key: str) -> List[float]:
        return [raw_cert_ind[arm][str(sd)]["three_regime"][key] for sd in E3_SEEDS_10]

    def _s10_ood(arm: str, rg: str, key: str) -> List[float]:
        return [raw_cert_ood[arm][str(sd)][rg][key] for sd in E3_SEEDS_10]

    P = "e3_3_plus_cbf_shield"
    boot_ind = {
        "primary_vs_novq_buf_async": hierarchical_paired_bootstrap(_mat_ind(P, "async"), _mat_ind("cem_rl_no_vq_buf_train", "async")),
        "primary_vs_novq_buf_wue": hierarchical_paired_bootstrap(_mat_ind(P, "wue"), _mat_ind("cem_rl_no_vq_buf_train", "wue")),
        "primary_vs_novq_buf_met": hierarchical_paired_bootstrap(_mat_ind(P, "met"), _mat_ind("cem_rl_no_vq_buf_train", "met")),
        "primary_vs_novq_buf_p99": hierarchical_paired_bootstrap(_mat_ind(P, "p99"), _mat_ind("cem_rl_no_vq_buf_train", "p99")),
        "primary_vs_novq_buf_exp_kb": hierarchical_paired_bootstrap(_mat_ind(P, "exp_kb"), _mat_ind("cem_rl_no_vq_buf_train", "exp_kb")),
        "primary_vs_cbf_gvq_g1_h_async": hierarchical_paired_bootstrap(_mat_ind(P, "async"), _mat_ind("cbf_gvq_g1_h", "async")),
        "primary_vs_cbf_gvq_g1_h_wue": hierarchical_paired_bootstrap(_mat_ind(P, "wue"), _mat_ind("cbf_gvq_g1_h", "wue")),
        "primary_vs_cbf_la_ag1_h_async": hierarchical_paired_bootstrap(_mat_ind(P, "async"), _mat_ind("cbf_la_ag1_h", "async")),
        "primary_vs_cbf_la_l3_h_async": hierarchical_paired_bootstrap(_mat_ind(P, "async"), _mat_ind("cbf_la_l3_h", "async")),
        "primary_vs_gate_vq_g4_async": hierarchical_paired_bootstrap(_mat_ind(P, "async"), _mat_ind("gate_vq_g4", "async")),
        "primary_vs_gate_vq_pack_p3_async": hierarchical_paired_bootstrap(_mat_ind(P, "async"), _mat_ind("gate_vq_pack_p3", "async")),
        "primary_vs_gate_vq_pack_p3_wue": hierarchical_paired_bootstrap(_mat_ind(P, "wue"), _mat_ind("gate_vq_pack_p3", "wue")),
        "primary_vs_e3_3_noshield_async": hierarchical_paired_bootstrap(_mat_ind(P, "async"), _mat_ind("e3_3_hlg_buf", "async")),
        "e35_vs_novq_buf_async": hierarchical_paired_bootstrap(_mat_ind("e3_5_hlg_hccbf_vq_rl", "async"), _mat_ind("cem_rl_no_vq_buf_train", "async")),
        "e35_vs_cbf_gvq_g1_h_async": hierarchical_paired_bootstrap(_mat_ind("e3_5_hlg_hccbf_vq_rl", "async"), _mat_ind("cbf_gvq_g1_h", "async")),
        "interaction_2x2_async": hierarchical_paired_bootstrap(
            [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(_mat_ind(P, "async"), _mat_ind("cem_rl_no_vq_buf_train", "async"))],
            [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(_mat_ind("cbf_gvq_g1_h", "async"), _mat_ind("protected_first_witness", "async"))],
        ),
    }

    zeroed_paired = exact_paired_stats(_s10_ind("e3_3_plus_cbf_shield_zeroed", "mean_sla_shortfall"), _s10_ind(P, "mean_sla_shortfall"))

    boot_ood: Dict[str, dict] = {}
    exact_ood_vs_novq: Dict[str, dict] = {}
    exact_ood_vs_novq_buf: Dict[str, dict] = {}
    for rg in OOD_REGIMES:
        boot_ood[rg] = {
            "primary_vs_novq_buf_sf": hierarchical_paired_bootstrap(_mat_ood(P, rg, "sf"), _mat_ood("cem_rl_no_vq_buf_train", rg, "sf")),
            "primary_vs_novq_buf_met": hierarchical_paired_bootstrap(_mat_ood(P, rg, "met"), _mat_ood("cem_rl_no_vq_buf_train", rg, "met")),
            "primary_vs_novq_buf_async": hierarchical_paired_bootstrap(_mat_ood(P, rg, "async"), _mat_ood("cem_rl_no_vq_buf_train", rg, "async")),
            "primary_vs_cbf_gvq_g1_h_async": hierarchical_paired_bootstrap(_mat_ood(P, rg, "async"), _mat_ood("cbf_gvq_g1_h", rg, "async")),
            "primary_vs_e3_3_noshield_met": hierarchical_paired_bootstrap(_mat_ood(P, rg, "met"), _mat_ood("e3_3_hlg_buf", rg, "met")),
        }
        exact_ood_vs_novq[rg] = {
            "shortfall": exact_paired_stats(_s10_ood(P, rg, "mean_sla_shortfall"), _s10_ood("cem_rl_no_vq", rg, "mean_sla_shortfall")),
            "all_met": exact_paired_stats(_s10_ood(P, rg, "all_slas_met_frac"), _s10_ood("cem_rl_no_vq", rg, "all_slas_met_frac")),
            "async": exact_paired_stats(_s10_ood(P, rg, "async_event_rate"), _s10_ood("cem_rl_no_vq", rg, "async_event_rate")),
        }
        exact_ood_vs_novq_buf[rg] = {
            "shortfall": exact_paired_stats(_s10_ood(P, rg, "mean_sla_shortfall"), _s10_ood("cem_rl_no_vq_buf_train", rg, "mean_sla_shortfall")),
            "all_met": exact_paired_stats(_s10_ood(P, rg, "all_slas_met_frac"), _s10_ood("cem_rl_no_vq_buf_train", rg, "all_slas_met_frac")),
            "async": exact_paired_stats(_s10_ood(P, rg, "async_event_rate"), _s10_ood("cem_rl_no_vq_buf_train", rg, "async_event_rate")),
        }

    # Pre-registered E4 Primary Gates (`PROTOCOL.md` §5.2)
    def _sig_pos(b: dict, alpha: float) -> bool:
        return b["mean_diff"] > 0.0 and b["ci95_low"] > 0.0 and b["boot_p_two_sided"] < alpha

    ps = arm_summary[P]
    nvb_s = arm_summary["cem_rl_no_vq_buf_train"]
    nv_s = arm_summary["cem_rl_no_vq"]

    g1_strict = ps["all_slas_met_frac_mean"] >= 0.90 and ps["mean_sla_shortfall_mean"] <= 0.005
    g1_lat = lat_rl_us < 500.0 and speedup_la >= 5.0
    g1_ok = bool(
        g1_strict and g1_lat
        and _sig_pos(boot_ind["primary_vs_cbf_gvq_g1_h_async"], 0.01) and _sig_pos(boot_ind["primary_vs_cbf_gvq_g1_h_wue"], 0.05)
        and _sig_pos(boot_ind["primary_vs_cbf_la_ag1_h_async"], 0.01)
        and _sig_pos(boot_ind["primary_vs_cbf_la_l3_h_async"], 0.01)
        and _sig_pos(boot_ind["primary_vs_gate_vq_g4_async"], 0.01)
        and _sig_pos(boot_ind["primary_vs_gate_vq_pack_p3_async"], 0.01)
        and _sig_pos(boot_ind["primary_vs_gate_vq_pack_p3_wue"], 0.01)
    )
    g2_ok = bool(
        g1_strict and nvb_s["all_slas_met_frac_mean"] >= 0.90 and nvb_s["mean_sla_shortfall_mean"] <= 0.005
        and _sig_pos(boot_ind["primary_vs_novq_buf_async"], 0.01) and _sig_pos(boot_ind["primary_vs_novq_buf_wue"], 0.01)
    )
    g3_fade = ood_summary["ood_severe_fade"][P]["mean_sla_shortfall_mean"] <= 0.005 and ood_summary["ood_severe_fade"][P]["all_slas_met_frac_mean"] >= 0.90 and _sig_pos(boot_ood["ood_severe_fade"]["primary_vs_novq_buf_async"], 0.05)
    g3_storm = ood_summary["ood_async_storm_2x"][P]["mean_sla_shortfall_mean"] <= 0.005 and ood_summary["ood_async_storm_2x"][P]["all_slas_met_frac_mean"] >= 0.90 and _sig_pos(boot_ood["ood_async_storm_2x"]["primary_vs_novq_buf_async"], 0.05)
    g3_relax = ood_summary["ood_sla_relax"][P]["mean_sla_shortfall_mean"] <= 0.005 and ood_summary["ood_sla_relax"][P]["all_slas_met_frac_mean"] >= 0.90 and _sig_pos(boot_ood["ood_sla_relax"]["primary_vs_novq_buf_async"], 0.01)
    g3_tight = ood_summary["ood_sla_tighten"][P]["mean_sla_shortfall_mean"] <= 0.005 and ood_summary["ood_sla_tighten"][P]["all_slas_met_frac_mean"] >= 0.80 and _sig_pos(boot_ood["ood_sla_tighten"]["primary_vs_novq_buf_async"], 0.05)
    g3_causal = zeroed_paired["wins"] == len(E3_SEEDS_10) and zeroed_paired["exact_perm_p"] < 0.01 and causal_primary["mean_vq_prot_promoted_rate"] >= 0.80 and causal_primary["mean_cbf_prot_promoted_rate"] >= 0.80
    g3_ok = bool(g3_fade and g3_storm and g3_relax and g3_tight and g3_causal)

    # Literal Original Non-Narrowed E3.3 Gates on Blind CERT (`PROTOCOL.md` §5.3)
    p_nv_ind = exact_paired_stats(_s10_ind(P, "async_event_rate"), _s10_ind("cem_rl_no_vq", "async_event_rate"))
    p_g4_ind = exact_paired_stats(_s10_ind(P, "async_event_rate"), [arm_summary["gate_vq_g4"]["async_event_rate_mean"]] * len(E3_SEEDS_10))
    p_pk_a = exact_paired_stats(_s10_ind(P, "async_event_rate"), [arm_summary["gate_vq_pack_p3"]["async_event_rate_mean"]] * len(E3_SEEDS_10))
    p_pk_w = exact_paired_stats(_s10_ind(P, "async_worst_ue"), [arm_summary["gate_vq_pack_p3"]["async_worst_ue_mean"]] * len(E3_SEEDS_10))
    orig_g1 = bool(g1_strict and p_g4_ind["mean_diff"] > 0 and p_g4_ind["exact_perm_p"] < 0.01 and p_pk_a["mean_diff"] > 0 and p_pk_a["exact_perm_p"] < 0.01 and p_pk_w["mean_diff"] > 0 and p_pk_w["exact_perm_p"] < 0.01)
    orig_g2 = bool(g1_strict and nv_s["all_slas_met_frac_mean"] >= 0.90 and nv_s["mean_sla_shortfall_mean"] <= 0.005 and p_nv_ind["mean_diff"] > 0 and p_nv_ind["exact_perm_p"] < 0.05)
    sf_f_nv = exact_ood_vs_novq["ood_severe_fade"]["shortfall"]
    sf_t_nv = exact_ood_vs_novq["ood_sla_tighten"]["shortfall"]
    orig_g3 = bool(
        ood_summary["ood_sla_relax"][P]["mean_sla_shortfall_mean"] <= 0.005
        and exact_ood_vs_novq["ood_sla_relax"]["async"]["mean_diff"] > 0 and exact_ood_vs_novq["ood_sla_relax"]["async"]["exact_perm_p"] < 0.05
        and ood_summary["ood_async_storm_2x"][P]["mean_sla_shortfall_mean"] <= 0.005
        and sf_f_nv["mean_diff"] < 0.0 and sf_t_nv["mean_diff"] < 0.0 and (sf_f_nv["exact_perm_p"] < 0.05 or sf_t_nv["exact_perm_p"] < 0.05)
        and zeroed_paired["wins"] == len(E3_SEEDS_10) and zeroed_paired["exact_perm_p"] < 0.01
        and causal_primary["mean_vq_prot_promoted_rate"] >= 0.80
    )

    per_seed_rows: List[dict] = []
    for arm in (P, "cem_rl_no_vq_buf_train", "cem_rl_no_vq", "e3_3_hlg_buf", "e3_5_hlg_hccbf_vq_rl", "e3_4_hlg_cbf_vq_rl", "e3_3_plus_cbf_shield_zeroed"):
        for sd in E3_SEEDS_10:
            row = {"arm": arm, "seed": sd}
            row.update({k: round(v, 5) for k, v in raw_cert_ind[arm][str(sd)]["three_regime"].items()})
            per_seed_rows.append(row)
    with (out_dir / "cert_per_seed_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
        w.writeheader()
        w.writerows(per_seed_rows)

    summary = {
        "artifact_id": out_dir.name,
        "primary_candidate": P,
        "cert_episodes": [CERT_EPISODES[0], CERT_EPISODES[-1]],
        "n_cert_episodes": len(CERT_EPISODES),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "cert_indist_seconds": round(t_ind_s, 3),
        "cert_ood_seconds": round(t_ood_s, 3),
        "cert_causal_latency_seconds": round(t_ca_s, 3),
        "e4_gates": {
            "E4_G1_beats_cbf_matched_and_legacy_rules_with_latency": g1_ok,
            "E4_G1_strict_prot": g1_strict,
            "E4_G1_latency_ok": g1_lat,
            "E4_G2_matched_strict_vq_ablation_sig": g2_ok,
            "E4_G3_complete_ood_and_dual_causal": g3_ok,
            "E4_G3_ood_severe_fade": g3_fade,
            "E4_G3_ood_async_storm_2x": g3_storm,
            "E4_G3_ood_sla_relax": g3_relax,
            "E4_G3_ood_sla_tighten_met80": g3_tight,
            "E4_G3_clean_dual_causal_80pct": g3_causal,
            "E4_ALL_PASS": bool(g1_ok and g2_ok and g3_ok),
        },
        "literal_original_e3_3_gates_on_cert": {
            "OrigE33_G1": orig_g1,
            "OrigE33_G2": orig_g2,
            "OrigE33_G3": orig_g3,
            "OrigE33_ALL_PASS": bool(orig_g1 and orig_g2 and orig_g3),
        },
        "b_tier_confirmed": bool(g1_ok and g2_ok and g3_ok and orig_g1 and orig_g2 and orig_g3),
        "arm_summary_3reg": arm_summary,
        "hierarchical_bootstrap_indist_4000": boot_ind,
        "zeroed_shortfall_exact_paired_10seed": zeroed_paired,
        "ood_summary": ood_summary,
        "hierarchical_bootstrap_ood_4000": boot_ood,
        "exact_ood_vs_novq_10seed": exact_ood_vs_novq,
        "exact_ood_vs_novq_buf_10seed": exact_ood_vs_novq_buf,
        "ood_sla_tighten_per_class_breakdown": tight_breakdown,
        "clean_dual_causal_audit_primary_cert": causal_primary,
        "clean_dual_causal_audit_e35_cert": causal_e35,
        "pure_decision_latency_us": {
            "e3_3_plus_cbf_shield": lat_rl_us,
            "cbf_gvq_g1_h": lat_gvq_us,
            "cbf_la_ag1_h": lat_la_us,
            "lookahead_l3": float(lat_rl_map["lookahead_l3"]),
            "edf": float(lat_rl_map["edf"]),
            "speedup_vs_cbf_la_ag1_h": speedup_la,
        },
        "inherited_development_cost_record": {
            "primary_model_single_training_run": "E3.3: 10 seeds x (896 2s train + 72 4s val) = 9,680 eps (758.9 s wall on 8 workers); deployment CBF shield = 0 training eps",
            "inherited_e3_history_note": "Includes frozen E3 (10 CEM + 5 PPO + 15 ablations), E3.1 (20 CEM), E3.2 (20 CEM), E3.3 (20 CEM + 10 no_vq_buf + 33 rule sweep), E3.4 (10 CEM + 24 CBF rule sweep), E3.5 (10 CEM) — all preserved untouched, none reset by renaming.",
        },
    }
    write_json(out_dir / "summary.json", summary)
    _write_e4_report(out_dir / "REPORT.md", summary)

    g = summary["e4_gates"]
    og = summary["literal_original_e3_3_gates_on_cert"]
    print(
        f"[E4 CERT] DONE in {summary['elapsed_seconds']}s | "
        f"E4(G1={g['E4_G1_beats_cbf_matched_and_legacy_rules_with_latency']}, G2={g['E4_G2_matched_strict_vq_ablation_sig']}, G3={g['E4_G3_complete_ood_and_dual_causal']}) | "
        f"OrigE33(G1={og['OrigE33_G1']}, G2={og['OrigE33_G2']}, G3={og['OrigE33_G3']}) | "
        f"B_TIER_CONFIRMED={summary['b_tier_confirmed']}",
        flush=True,
    )
    return summary


def _write_e4_report(path: Path, s: dict) -> None:
    g = s["e4_gates"]
    og = s["literal_original_e3_3_gates_on_cert"]
    a = s["arm_summary_3reg"]
    bi = s["hierarchical_bootstrap_indist_4000"]
    os_ = s["ood_summary"]
    bo = s["hierarchical_bootstrap_ood_4000"]
    en = s["exact_ood_vs_novq_10seed"]
    enb = s["exact_ood_vs_novq_buf_10seed"]
    tb = s["ood_sla_tighten_per_class_breakdown"]
    ca = s["clean_dual_causal_audit_primary_cert"]
    ca35 = s["clean_dual_causal_audit_e35_cert"]
    zp = s["zeroed_shortfall_exact_paired_10seed"]
    lat = s["pure_decision_latency_us"]
    P = s["primary_candidate"]

    lines = [
        f"# Stage E4 One-Shot Blind `CERT [2000..2031]` Confirmation Report (`{s['artifact_id']}`)",
        "",
        f"- **Blind Confirmation Split**: **`CERT [2000..2031]`** (`32` unseen episodes = `2× DEV`: `96` in-dist + `128` OOD eps/seed; `960` paired in-dist & `1,280` paired OOD episodes across 10 seeds; ZERO retraining, ZERO re-selection)",
        f"- **Elapsed Time**: `{s['elapsed_seconds']} s` (CERT in-dist: `{s['cert_indist_seconds']} s`; CERT OOD: `{s['cert_ood_seconds']} s`; Dual causal + latency: `{s['cert_causal_latency_seconds']} s`)",
        f"- **Primary Candidate**: **`{P}`** (Two-Stage Decoupled Shielded Safe-RL: frozen `E3.3` weights + canonical deployment CBF `kappa=1.28, cbf_gain=1.0, guard_r=3`)",
        f"- **Pure Online Decision Latency**: `{P} = {lat['e3_3_plus_cbf_shield']:.1f} us/batch` vs `cbf_la_ag1_h = {lat['cbf_la_ag1_h']:.1f} us/batch` (**`{lat['speedup_vs_cbf_la_ag1_h']:.2f}x`** faster) and `cbf_gvq_g1_h = {lat['cbf_gvq_g1_h']:.1f} us/batch` (budget: `5000 us/batch`)",
        "",
        "## Pre-Registered One-Shot Blind Gate Adjudication (NO Claim Narrowing, NO Threshold Reduction)",
        "",
        f"- **`E4-G1` (Strict Protection + Beats CBF-Matched & Legacy Rules + Latency)**: **`{g['E4_G1_beats_cbf_matched_and_legacy_rules_with_latency']}`** (`strict_prot={g['E4_G1_strict_prot']}`, `latency_ok={g['E4_G1_latency_ok']}`)",
        f"- **`E4-G2` (Matched Strict-Protection 10-Seed VQ+CBF vs `cem_rl_no_vq_buf_train`)**: **`{g['E4_G2_matched_strict_vq_ablation_sig']}`**",
        f"- **`E4-G3` (4-Regime Zero-Retraining OOD incl. `tighten >= 80%` + Unreduced `>= 80%` Dual Causal)**: **`{g['E4_G3_complete_ood_and_dual_causal']}`** (`fade={g['E4_G3_ood_severe_fade']}`, `storm={g['E4_G3_ood_async_storm_2x']}`, `relax={g['E4_G3_ood_sla_relax']}`, `tighten={g['E4_G3_ood_sla_tighten_met80']}`, `causal={g['E4_G3_clean_dual_causal_80pct']}`)",
        f"- **Literal Original Non-Narrowed `E3.3` Protocol on Blind `CERT` (`vs cem_rl_no_vq`)**: **`G1={og['OrigE33_G1']}, G2={og['OrigE33_G2']}, G3={og['OrigE33_G3']}` -> `OrigE33_ALL_PASS={og['OrigE33_ALL_PASS']}`**",
        f"- **Formal B-Tier Confirmation (`E4_ALL_PASS AND OrigE33_ALL_PASS`)**: **`{s['b_tier_confirmed']}`**",
        "",
        "## 1. Blind `CERT [2000..2031]` 3-Regime In-Distribution Comparison (All Cost Columns Included)",
        "",
        "| Method | Role | SF | All-Met% | PLC% | Vision% | Async% | W-UE% | Overall% | Mean Delay | P99 (ms) | Expired (KB) | Flips | PRB% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nm, role in (
        ("edf", "Unconstrained Ref"),
        ("protected_first_witness", "(Rule, No-VQ)"),
        ("gate_vq_g4", "Legacy Rule"),
        ("gate_vq_pack_p3", "Legacy Pack Rule"),
        ("bgvq_g1_h", "Buf Rule (No CBF)"),
        ("cbf_gvq_g1_h", "(Rule, Buf+CBF, TRAIN-sel)"),
        ("cbf_la_ag1_h", "(Lookahead, Buf+CBF, 90%)"),
        ("cbf_la_l3_h", "(Lookahead, Buf+CBF, 100%)"),
        ("cem_rl_no_vq", "Orig RL No-VQ (10s)"),
        ("cem_rl_no_vq_buf_train", "(RL, No-VQ+BufTrain, 10s)"),
        ("e3_3_hlg_buf", "Ablation: E3.3 No Shield (10s)"),
        ("e3_4_hlg_cbf_vq_rl", "Ablation: E3.4 2s-CBF (10s)"),
        ("e3_5_hlg_hccbf_vq_rl", "Ablation: E3.5 5s-CBF (10s)"),
        (P, "**Primary: Decoupled Shield (10s)**"),
        ("e3_3_plus_cbf_shield_zeroed", "Primary Zeroed Causal (10s)"),
    ):
        if nm not in a:
            continue
        r = a[nm]
        lines.append(
            f"| `{nm}` | {role} | {r['mean_sla_shortfall_mean']:.4f} | {r['all_slas_met_frac_mean']*100:.1f}% | "
            f"{r['motion_plc_rate_mean']*100:.2f}% | {r['vision_sensor_rate_mean']*100:.2f}% | "
            f"{r['async_event_rate_mean']*100:.2f}% | {r['async_worst_ue_mean']*100:.2f}% | "
            f"{r['overall_timely_rate_mean']*100:.2f}% | {r['mean_e2e_delay_ms_mean']:.2f} | {r['p99_e2e_delay_ms_mean']:.2f} | "
            f"{r['mean_expired_kb_mean']:.1f} | {r['gate_flips_mean']:.1f} | {r['prb_utilization_mean']*100:.1f}% |"
        )

    lines += [
        "",
        "## 2. Two-Level Hierarchical `(10 Seeds × 96 Blind CERT Episodes)` Paired Bootstrap (`B = 4000`)",
        "",
        "| Comparison | Mean Diff | 95% Bootstrap CI | Two-Sided Boot p |",
        "|---|---:|---|---:|",
    ]
    for k, st in bi.items():
        if k.endswith("_p99"):
            sc, unit = 1.0, " ms"
        elif k.endswith("_exp_kb"):
            sc, unit = 1.0, " KB"
        else:
            sc, unit = 100.0, " pp"
        lines.append(
            f"| `{k}` | {st['mean_diff']*sc:+.3f}{unit} | [{st['ci95_low']*sc:+.3f}, {st['ci95_high']*sc:+.3f}]{unit} | {st['boot_p_two_sided']:.5f} |"
        )

    lines += [
        "",
        "## 3. Blind `CERT [2000..2031]` 4-Regime Zero-Retraining OOD Comparison (`32` Eps/Regime)",
        "",
        "| OOD Regime | `Primary Shield` SF (Met) / Async | `no_vq_buf` SF (Met) / Async | `no_vq` SF (Met) / Async | `cbf_gvq_g1_h` SF (Met) / Async | `E3.3 NoShield` Met | `E3.5 5s-CBF` Met | `E3.4 2s-CBF` Met | Δ SF vs `no_vq` (`exact_p`) | Δ Async vs `no_vq_buf` (`boot_p`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rg in OOD_REGIMES:
        rp = os_[rg][P]
        rnb = os_[rg]["cem_rl_no_vq_buf_train"]
        rnv = os_[rg]["cem_rl_no_vq"]
        rru = os_[rg]["cbf_gvq_g1_h"]
        r33 = os_[rg]["e3_3_hlg_buf"]
        r35 = os_[rg]["e3_5_hlg_hccbf_vq_rl"]
        r34 = os_[rg]["e3_4_hlg_cbf_vq_rl"]
        s_nv = en[rg]["shortfall"]
        ba = bo[rg]["primary_vs_novq_buf_async"]
        lines.append(
            f"| `{rg}` | {rp['mean_sla_shortfall_mean']:.4f} ({rp['all_slas_met_frac_mean']*100:.1f}%) / {rp['async_event_rate_mean']*100:.2f}% | "
            f"{rnb['mean_sla_shortfall_mean']:.4f} ({rnb['all_slas_met_frac_mean']*100:.1f}%) / {rnb['async_event_rate_mean']*100:.2f}% | "
            f"{rnv['mean_sla_shortfall_mean']:.4f} ({rnv['all_slas_met_frac_mean']*100:.1f}%) / {rnv['async_event_rate_mean']*100:.2f}% | "
            f"{rru['mean_sla_shortfall_mean']:.4f} ({rru['all_slas_met_frac_mean']*100:.1f}%) / {rru['async_event_rate_mean']*100:.2f}% | "
            f"{r33['all_slas_met_frac_mean']*100:.1f}% | {r35['all_slas_met_frac_mean']*100:.1f}% | {r34['all_slas_met_frac_mean']*100:.1f}% | "
            f"{s_nv['mean_diff']:+.4f} (`p={s_nv['exact_perm_p']:.5f}`) | "
            f"{ba['mean_diff']*100:+.2f} pp (`p={ba['boot_p_two_sided']:.4f}`) |"
        )

    lines += [
        "",
        "## 4. Blind `CERT` `ood_sla_tighten` (`PLC>=99%, Vis>=95%, -1.5 dB`) Per-Class Breakdown",
        "",
        "| Policy | All-Met% | PLC All-Met% | Vis All-Met% | Total SF | PLC SF | Vis SF | PLC Rate (W-UE) | Vis Rate (W-UE) | Async% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nm in (P, "e3_5_hlg_hccbf_vq_rl", "e3_4_hlg_cbf_vq_rl", "e3_3_hlg_buf", "cem_rl_no_vq_buf_train", "cem_rl_no_vq", "cbf_gvq_g1_h", "bgvq_g1_h", "protected_first_witness"):
        if nm not in tb:
            continue
        d = tb[nm]
        lines.append(
            f"| `{nm}` | {d['all_met_frac']*100:.1f}% | {d['plc_all_met_frac']*100:.1f}% | {d['vis_all_met_frac']*100:.1f}% | "
            f"{d['mean_total_sf']:.4f} | {d['mean_plc_sf']:.4f} | {d['mean_vis_sf']:.4f} | "
            f"{d['mean_plc_rate']*100:.2f}% ({d['mean_plc_wue']*100:.2f}%) | "
            f"{d['mean_vis_rate']*100:.2f}% ({d['mean_vis_wue']*100:.2f}%) | {d['mean_async_rate']*100:.2f}% |"
        )

    lines += [
        "",
        "## 5. Blind `CERT [2000..2007]` Dual-Channel Causal Audit (64 Snapshots/Seed × 10 Seeds)",
        "",
        f"- **Primary (`{P}`) Zeroing Shortfall Degradation**: `{zp['mean_diff']:+.4f}` (`wins = {zp['wins']}/10`, `exact_perm_p = {zp['exact_perm_p']:.5f}`)",
        f"- **Primary Same-State VQ Injection (`0 -> 1.5, CBF=0`)**: **`{ca['mean_vq_prot_promoted_rate']*100:.1f}%`** (`to U0: {ca['mean_vq_prot_to_u0_rate']*100:.1f}%`)",
        f"- **Primary Same-State CBF Injection (`R_u -> 1, Q=0`)**: **`{ca['mean_cbf_prot_promoted_rate']*100:.1f}%`** (`to U0: {ca['mean_cbf_prot_to_u0_rate']*100:.1f}%`)",
        f"- **Primary Same-State Async Starvation Injection**: **`{ca['mean_async_promoted_rate']*100:.1f}%`**",
        f"- *(Secondary Ablation `e3_5_hlg_hccbf_vq_rl` on identical CERT snapshots)*: VQ **`{ca35['mean_vq_prot_promoted_rate']*100:.1f}%`**, CBF **`{ca35['mean_cbf_prot_promoted_rate']*100:.1f}%`**",
        "",
        "## 6. Inherited Offline Development & Training Cost Record (`THESIS_GOALS.md` §6)",
        "",
        f"- **Primary Candidate Single Training Run**: {s['inherited_development_cost_record']['primary_model_single_training_run']}",
        f"- **Inherited Development History**: {s['inherited_development_cost_record']['inherited_e3_history_note']}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage E4 One-Shot Blind CERT [2000..2031] Confirmation")
    parser.add_argument("--verify-only", action="store_true", help="Verify all 11 SHA-256 locks and arm instantiation WITHOUT touching CERT")
    parser.add_argument("--i-confirm-approved-one-shot-cert", action="store_true", help="Explicit guard unlocking approved one-shot CERT run")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()
    if args.verify_only:
        hashes = verify_locked_artifacts()
        cfg = make_v4_cell_config()
        rule_map, ckpts = _build_all_arms(cfg)
        print(f"[E4 preflight] OK: verified {len(hashes)} SHA-256 locks, {len(rule_map)} rule configs, {len(ckpts)} RL checkpoint bundles (ZERO CERT access).", flush=True)
        return
    if not args.i_confirm_approved_one_shot_cert:
        raise SystemExit("Refusing to unlock CERT without --i-confirm-approved-one-shot-cert.")
    run_stage_e4_cert(max_workers=args.max_workers)


if __name__ == "__main__":
    main()
