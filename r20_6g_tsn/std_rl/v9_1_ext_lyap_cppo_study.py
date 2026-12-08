r"""Supplementary Peer-Reviewed Centralized Constrained-RL Study (`Lyap-CPPO-PID`, `293` params).

Executes the three strictly separated phases for the centralized `Lyap-CPPO-PID` external baseline
(Bi et al., *IEEE Trans. Wireless Commun.*, 2021 + Stooke et al., *Proc. ICML*, 2020):
  1. `--train-and-dev` (`allow_cert=False` strictly enforced):
     - Verifies all `370/370` prior SHA-256 locks untouched.
     - Trains 10 seeds (`E3_SEEDS_10`) across `cfg1..cfg4` strictly on `TRAIN [0..911]` (`355.2k` batches/seed)
       and saves frozen checkpoints + learning curves to `v9_1_ext_lyap_cppo_10seeds.json`.
     - Sanity-checks convergence and non-strawman feasibility on non-blind `DEV [1016..1079]` (`N = 64`),
       writing `summary_v9_1_ext_lyap_cppo_dev64.json`.
  2. `--freeze-protocol`:
     - Hash-freezes all code, C++17 extension source, and 10-seed weights into `PROTOCOL_EXT_LYAP_CPPO_LOCKED.md`
       BEFORE any blind slice is read.
  3. `--execute-blind-once` (and `--dry-run-smoke` on `train[0..3]`):
     - Enforces irreversible ONE-SHOT empty-receipt guard (`EXECUTION_RECEIPT_EXT_LYAP_CPPO.json`).
     - Verifies `0/288` (`6` arms x `48` snapshots) cross-language Python <-> C++17 grant parity.
     - Evaluates frozen `Lyap-CPPO-PID` read-only on the exact same frozen `CERT19 = cert[3000..3103]` (`N = 104`)
       and `REP20 = cert[4000..4103]` (`N = 104`) episodes across Python (Panel A, Panel B `cfg1..cfg4`,
       Panel C `11` generalization regimes) and standalone C++17 (`7` regimes + synchronized `EESM-BLER20` split),
       computing 10,000-draw clustered bootstrap and exact sign-test head-to-head comparisons against locked
       `PredVQ_v9_1_Adapt` without altering the frozen primary Holm families (`CERT19` m=6, `REP20` m=5).
     - Permanently locks all supplementary code, protocol, weights, summaries, and receipt (`9` files) in
       `V9_1_EXT_LYAP_CPPO_SHA256_LOCK.json` (`370 + 9 = 379` total SHA-256 locks).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import (
    MS,
    SeedSplitConfig,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.external_validity_c6_v4 import (
    MultiCellICIChannel,
    make_shifted_mix_cfg,
    run_episode_c6_custom_tsn,
)
from r20_6g_tsn.hetero_vq.fair_baselines_and_offpol_c7_v4 import UnalignedTwoHopTandemTSNPort
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import make_scaled_cell_config
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_STRESS_3
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_SHIFTS, _run_c8_regime_eps
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10, IN_DIST_REGIMES
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import make_congested_scaled_cell_config
from r20_6g_tsn.std_rl.v5_1_unified_dev64_study import (
    _mat_ind,
    _mat_shift,
    _mat_stress3,
    _rollout_slip_counts_ind,
    clustered_mean_ci95,
)
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import make_indep_eesm_cfg_and_channel
from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import paired_dual_stats_v75
from r20_6g_tsn.std_rl.v7_oarc_v5_core import CausalExact1BatchBnBv2Policy
from r20_6g_tsn.std_rl.v8_baselines_and_c99 import export_python_sync_episodes_for_cpp_v8
from r20_6g_tsn.std_rl.v8_cert18_core_and_study import (
    CPP_V8_REGIMES_7,
    TIMING_CFGS_4,
    _run_episode_indep_eesm_v8,
)
from r20_6g_tsn.std_rl.v8_predvq_core import (
    build_nonaligned_phase_messages,
    make_timing_regime_cell_config,
    run_episode_with_tscai_bats,
)
from r20_6g_tsn.std_rl.v9_1_baselines_and_c99 import (
    HardPLCPredVQHybridV91Policy,
    LinearIdxV91Policy,
    PredVQv91NativeC99Policy,
    v91_hyper_vector,
)
from r20_6g_tsn.std_rl.v9_1_cert19_study import (
    CERT19_DETAILS_PATH,
    CERT19_EPISODES,
    CERT19_SEED_CFG,
    CERT19_SUMMARY_PATH,
    REL_CPP_V91_SRC,
)
from r20_6g_tsn.std_rl.v9_1_dev104_study import V91_FROZEN_ARCH, V91_STAGE2_BUNDLE
from r20_6g_tsn.std_rl.v9_1_ext_lyap_cppo import (
    LYAP_CPPO_NUM_PARAMS,
    LyapCPPOPIDCausalPolicy,
    compile_v91_ext_cpp_stack,
    ensure_v91_ext_cpp_source,
    make_cpp_lyap_cppo_spec,
    run_standalone_cpp17_stack_v91_ext,
    train_lyap_cppo_pid_seed,
    verify_cross_language_grant_parity_v91_ext,
)
from r20_6g_tsn.std_rl.v9_1_predvq_core import PredVQv91CausalPolicy
from r20_6g_tsn.std_rl.v9_1_rep20_replication_study import (
    REP20_DETAILS_PATH,
    REP20_EPISODES,
    REP20_LOCK_PATH,
    REP20_SEED_CFG,
    REP20_SUMMARY_PATH,
    _rollout_fail_counts_shift,
    _seed_dispersion_stats,
    verify_all_365_prior_locks_untouched,
)
from r20_6g_tsn.std_rl.v9_baselines_and_c99 import compile_v9_c99_kernel
from r20_6g_tsn.std_rl.v9_dev104_study import GEN_SCENARIOS_11

EXT_OUT_DIR = Path("r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209")
EXT_WEIGHTS_PATH = EXT_OUT_DIR / "v9_1_ext_lyap_cppo_10seeds.json"
EXT_DEV64_SUMMARY_PATH = EXT_OUT_DIR / "summary_v9_1_ext_lyap_cppo_dev64.json"
EXT_PROTOCOL_PATH = EXT_OUT_DIR / "PROTOCOL_EXT_LYAP_CPPO_LOCKED.md"
EXT_BLIND_DETAILS_PATH = EXT_OUT_DIR / "v9_1_ext_lyap_cppo_blind_details.json"
EXT_BLIND_SUMMARY_PATH = EXT_OUT_DIR / "summary_v9_1_ext_lyap_cppo_blind.json"
EXT_RECEIPT_PATH = EXT_OUT_DIR / "EXECUTION_RECEIPT_EXT_LYAP_CPPO.json"
EXT_LOCK_PATH = EXT_OUT_DIR / "V9_1_EXT_LYAP_CPPO_SHA256_LOCK.json"

REL_EXT_CORE = Path("r20_6g_tsn/std_rl/v9_1_ext_lyap_cppo.py")
REL_EXT_STUDY = Path("r20_6g_tsn/std_rl/v9_1_ext_lyap_cppo_study.py")
REL_CPP_V91_EXT_SRC = Path("r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v9_1_ext.cpp")

DEV64_EPISODES: Tuple[int, ...] = tuple(range(1016, 1080))


def verify_all_370_prior_locks_untouched() -> Dict[str, int]:
    """Verify all `365` pre-REP20 locks + `5` REP20 locks = `370/370` untouched."""
    base = verify_all_365_prior_locks_untouched()
    out = dict(base)
    doc = json.loads((ROOT / REP20_LOCK_PATH).read_text(encoding="utf-8"))
    files = doc["files"]
    if len(files) != 5:
        raise RuntimeError(f"Expected 5 lock entries in {REP20_LOCK_PATH}, found {len(files)}")
    for k, exp_h in files.items():
        rel = k.split("Uplink_5G_TSN/")[-1]
        cur_h = sha256_file(ROOT / rel)
        if cur_h != exp_h:
            raise RuntimeError(f"Prior REP20 lock mismatch on {rel}: expected {exp_h}, got {cur_h}")
    out["v9_1_rep20"] = len(files)
    out["total_all_prior"] = base["total_all_prior"] + out["v9_1_rep20"]
    if out["total_all_prior"] != 370:
        raise RuntimeError(f"Expected 370 total prior locks, got {out}")
    return out


def _required_ext_pre_lock_inputs() -> Tuple[Path, ...]:
    return (
        REL_EXT_CORE,
        REL_EXT_STUDY,
        REL_CPP_V91_SRC,
        REL_CPP_V91_EXT_SRC,
        EXT_WEIGHTS_PATH,
        EXT_DEV64_SUMMARY_PATH,
        V91_STAGE2_BUNDLE,
        CERT19_SUMMARY_PATH,
        REP20_SUMMARY_PATH,
    )


def _train_worker(args: Tuple[str, int, bool]) -> Tuple[str, int, List[float], List[float], dict]:
    rg_tag, sd, smoke = args
    tb, tf, meta = train_lyap_cppo_pid_seed(seed=sd, timing_regime=rg_tag, smoke=smoke)
    return rg_tag, sd, tb, tf, meta


def _main_slice_worker(args):
    arm, sd, th, split_nm, eps, allow_cert, cert_hi = args
    pol = LyapCPPOPIDCausalPolicy(th, name=f"{arm}_s{sd}")
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig(cert_episodes=(2000, cert_hi)) if allow_cert else SeedSplitConfig()
    ind_rows = []
    for rg in IN_DIST_REGIMES:
        _, rows = _run_c8_regime_eps(rg, pol, split_nm, eps, allow_cert, base_cfg, seed_cfg)
        ind_rows.extend(rows)
    sh_rows: Dict[str, List[dict]] = {}
    for rg in C8_SHIFTS:
        _, rows = _run_c8_regime_eps(rg, pol, split_nm, eps, allow_cert, base_cfg, seed_cfg)
        sh_rows[rg] = rows
    return arm, sd, ind_rows, sh_rows


def _gen_slice_worker(args) -> Tuple[str, str, int, List[float], List[float], List[float]]:
    scen, arm, sd, th, split_nm, eps, allow_cert, cert_hi = args
    pol = LyapCPPOPIDCausalPolicy(th, name=f"{arm}_{scen}_s{sd}")
    sc = SeedSplitConfig(cert_episodes=(2000, cert_hi)) if allow_cert else SeedSplitConfig()
    if scen in ("eesm_nom", "eesm_olla", "eesm_bler20"):
        mm = {"eesm_nom": "eesm_nom", "eesm_olla": "eesm_olla_shock", "eesm_bler20": "eesm_bler20"}
        mets, asys, prbs = [], [], []
        for ep in eps:
            ce, che = make_indep_eesm_cfg_and_channel(mm[scen], split_nm, ep)
            r = _run_episode_indep_eesm_v8(split_nm, ep, ce, pol, sc, che, allow_cert)
            mets.append(1.0 if r.all_protected_slas_met else 0.0)
            asys.append(float(r.class_timely_rate["async_event"]))
            prbs.append(float(r.prb_utilization))
        return scen, arm, sd, mets, asys, prbs

    if scen == "fixed_res_20ue":
        cfg = make_scaled_cell_config("load_20ue")
    elif scen in ("congested_24ue", "congested_32ue"):
        cfg = make_congested_scaled_cell_config(scen)
    elif scen == "scale_24ue":
        cfg = make_scaled_cell_config("bw30_24ue")
    elif scen == "scale_32ue":
        cfg = make_scaled_cell_config("bw40_32ue")
    elif scen == "mix_plc_heavy":
        cfg = make_shifted_mix_cfg("mix_plc_heavy")
    elif scen in ("multicell_ici_surge", "unaligned_2hop_tsn"):
        cfg = make_v4_cell_config(5_000 * MS)
    else:
        raise ValueError(f"Unknown scenario={scen!r}")

    mets, asys, prbs = [], [], []
    for ep in eps:
        if scen == "multicell_ici_surge":
            ch_i = MultiCellICIChannel(split_nm, ep, cfg.num_ues, cfg.total_batches, cfg.channel)
            r = run_episode(split_nm, ep, cfg, pol, sc, allow_cert, custom_channel=ch_i)
        elif scen == "unaligned_2hop_tsn":
            port = UnalignedTwoHopTandemTSNPort(cfg.tsn, split_nm, ep, cfg)
            r = run_episode_c6_custom_tsn(split_nm, ep, cfg, pol, port, sc, allow_cert, wired_xt_frames_per_cycle=3, wired_xt_wire_bytes=400).base
        else:
            r = run_episode(split_nm, ep, cfg, pol, sc, allow_cert)
        mets.append(1.0 if r.all_protected_slas_met else 0.0)
        asys.append(float(r.class_timely_rate["async_event"]))
        prbs.append(float(r.prb_utilization))
    return scen, arm, sd, mets, asys, prbs


def _timing_slice_worker(args) -> Tuple[str, str, int, dict]:
    rg_tag, arm_nm, sd, th, split_nm, eps, allow_cert, cert_hi = args
    pol = LyapCPPOPIDCausalPolicy(th, name=f"tim_{arm_nm}_{rg_tag}_{sd}")
    sc = SeedSplitConfig(cert_episodes=(2000, cert_hi)) if allow_cert else SeedSplitConfig()
    eval_cfg = make_timing_regime_cell_config(rg_tag, 5_000 * MS)
    bler_cfg = replace(eval_cfg, channel=replace(eval_cfg.channel, bler_init=0.20, min_mcs=5))
    nonaligned = rg_tag == "cfg4_continuous_nonaligned"
    ns_l, na_l, nw_l, bs_l, ba_l = [], [], [], [], []
    for ep in eps:
        cm, bats = (build_nonaligned_phase_messages(split_nm, ep, eval_cfg) if nonaligned else (None, None))
        rn = run_episode_with_tscai_bats(split_nm, ep, eval_cfg, pol, sc, allow_cert, bats_ns=bats, custom_messages=cm)
        ns_l.append(1.0 if rn.all_protected_slas_met else 0.0)
        na_l.append(float(rn.class_timely_rate["async_event"]))
        nw_l.append(float(rn.class_worst_ue_rate["async_event"]))
        rb = run_episode_with_tscai_bats(split_nm, ep, bler_cfg, pol, sc, allow_cert, bats_ns=bats, custom_messages=cm)
        bs_l.append(1.0 if rb.all_protected_slas_met else 0.0)
        ba_l.append(float(rb.class_timely_rate["async_event"]))
    return rg_tag, arm_nm, sd, {"nom_sla": ns_l, "nom_asy": na_l, "nom_wue": nw_l, "bler20_sla": bs_l, "bler20_asy": ba_l}


def _cpp_ext_worker(args):
    rg_nm, pol_specs, out_str, ep_s, ep_c, sync_str = args
    doc = run_standalone_cpp17_stack_v91_ext(
        pol_specs,
        Path(out_str),
        ep_start=ep_s,
        ep_count=ep_c,
        regime=rg_nm,
        sync_episodes_path=(Path(sync_str) if sync_str else None),
    )
    return rg_nm, doc["results"]


def _load_json_or_gz(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    gz = path.with_suffix(path.suffix + ".gz")
    if gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8") as gf:
            return json.load(gf)
    raise FileNotFoundError(f"Missing required details artifact: {path}")


def _aggregate_panel_a_arm(ind_by_sd: Dict[str, list], sh_by_sd: Dict[str, dict], eps: Sequence[int], n_seeds: int, seed_base: int) -> dict:
    slips, tot_roll = _rollout_slip_counts_ind(ind_by_sd)
    s3_fail, s3_tot = _rollout_fail_counts_shift(sh_by_sd, C5_STRESS_3)
    ti_fail, ti_tot = _rollout_fail_counts_shift(sh_by_sd, ("ood_sla_tighten_pure",))
    return {
        "n_seeds": int(n_seeds),
        "nom_sla": clustered_mean_ci95(_mat_ind(ind_by_sd, eps, "met"), seed=seed_base + 1),
        "nom_violations": int(slips),
        "nom_total_rollouts": int(tot_roll),
        "nom_async": clustered_mean_ci95(_mat_ind(ind_by_sd, eps, "async"), seed=seed_base + 2),
        "nom_wue": clustered_mean_ci95(_mat_ind(ind_by_sd, eps, "wue"), seed=seed_base + 3),
        "stress3_sla": clustered_mean_ci95(_mat_stress3(sh_by_sd), seed=seed_base + 4),
        "stress3_failures": int(s3_fail),
        "stress3_total_rollouts": int(s3_tot),
        "bler20_sla": clustered_mean_ci95(_mat_shift(sh_by_sd, C5_STRESS_3[0], "met"), seed=seed_base + 6),
        "olla_sla": clustered_mean_ci95(_mat_shift(sh_by_sd, C5_STRESS_3[1], "met"), seed=seed_base + 7),
        "recov10s_sla": clustered_mean_ci95(_mat_shift(sh_by_sd, C5_STRESS_3[2], "met"), seed=seed_base + 8),
        "tighten_sla": clustered_mean_ci95(_mat_shift(sh_by_sd, "ood_sla_tighten_pure", "met"), seed=seed_base + 9),
        "tighten_failures": int(ti_fail),
        "tighten_total_rollouts": int(ti_tot),
        "tighten_async": clustered_mean_ci95(_mat_shift(sh_by_sd, "ood_sla_tighten_pure", "async"), seed=seed_base + 10),
    }


def _aggregate_cpp_rows(rows: List[dict]) -> Tuple[Dict[str, dict], Dict[str, Dict[str, dict]]]:
    by_a: Dict[str, List[dict]] = {}
    ep_by_a: Dict[str, Dict[str, dict]] = {}
    for r in rows:
        by_a.setdefault(r["arm"], []).append(r["agg"])
        ep_by_a.setdefault(r["arm"], {})[str(r["seed"])] = {
            "ep_met": [float(x) for x in r["ep_met"]],
            "ep_aet": [float(x) for x in r["ep_aet"]],
        }
    agg_rg: Dict[str, dict] = {}
    for anm, al in by_a.items():
        rec = {
            "n_seeds": len(al),
            "met": round(sum(x["met"] for x in al) / len(al), 6),
            "async_timely": round(sum(x["async"] for x in al) / len(al), 6),
            "wue": round(sum(x["wue"] for x in al) / len(al), 6),
            "prb": round(sum(x["prb"] for x in al) / len(al), 6),
            "emp_init_bler": round(sum(x["emp_init_bler"] for x in al) / len(al), 6),
            "pre_la_init_bler": round(sum(x.get("pre_la_init_bler", x["emp_init_bler"]) for x in al) / len(al), 6),
        }
        if "lat_p50_us" in al[0]:
            rec["cpp_lat_batches"] = int(al[0]["lat_batches"])
            rec["cpp_lat_p50_us"] = round(sum(x["lat_p50_us"] for x in al) / len(al), 3)
            rec["cpp_lat_p99_us"] = round(sum(x["lat_p99_us"] for x in al) / len(al), 3)
            rec["cpp_lat_p999_us"] = round(sum(x["lat_p999_us"] for x in al) / len(al), 3)
            rec["cpp_lat_max_us"] = round(max(x["lat_max_us"] for x in al), 3)
            rec["cpp_lat_gt500us_cnt"] = int(sum(x["lat_gt500us_cnt"] for x in al))
        agg_rg[anm] = rec
    return agg_rg, ep_by_a


# ---------------------------------------------------------------------------
# Phase 1: Train 10 Seeds on `TRAIN [0..911]` & Sanity-Check on `DEV [1016..1079]`
# ---------------------------------------------------------------------------

def execute_train_and_dev(workers: int = 24, smoke: bool = False) -> dict:
    t0 = time.perf_counter()
    locks = verify_all_370_prior_locks_untouched()
    ensure_v91_ext_cpp_source()
    compile_v91_ext_cpp_stack()

    if not smoke and EXT_PROTOCOL_PATH.exists():
        raise RuntimeError(f"Refusing to retrain after protocol freeze ({EXT_PROTOCOL_PATH} already exists)!")

    seeds = list(E3_SEEDS_10[:2] if smoke else E3_SEEDS_10)
    out_dir = Path(tempfile.mkdtemp()) if smoke else (ROOT / EXT_OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_jobs = [(rg_tag, sd, smoke) for rg_tag in TIMING_CFGS_4 for sd in seeds]
    print(f"[EXT LYAP-CPPO-PID PHASE 1] Training {len(train_jobs)} jobs (4 timing cfgs x {len(seeds)} seeds) strictly on TRAIN [0..911] (allow_cert=False) across {workers} workers...", flush=True)

    best_by_cfg: Dict[str, Dict[str, List[float]]] = {rg: {} for rg in TIMING_CFGS_4}
    final_by_cfg: Dict[str, Dict[str, List[float]]] = {rg: {} for rg in TIMING_CFGS_4}
    meta_by_cfg: Dict[str, Dict[str, dict]] = {rg: {} for rg in TIMING_CFGS_4}

    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_train_worker, jb): jb for jb in train_jobs}
        done_cnt = 0
        for f in as_completed(futs):
            rg_tag, sd, tb, tf, meta = f.result()
            ss = str(sd)
            best_by_cfg[rg_tag][ss] = tb
            final_by_cfg[rg_tag][ss] = tf
            meta_by_cfg[rg_tag][ss] = meta
            done_cnt += 1
            if done_cnt % max(1, len(seeds)) == 0 or done_cnt == len(train_jobs):
                print(f"  [TRAIN {done_cnt}/{len(train_jobs)}] last={rg_tag}/s{sd} tier={meta['selected_tier']} val_met={meta['val5s_met']:.4f} val_asy={meta['val5s_async_timely']*100:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Aggregate 7-point learning curve on main 16-UE cfg1_colocated_k2
    sd_strs = [str(s) for s in seeds]
    n_pts = len(meta_by_cfg["cfg1_colocated_k2"][sd_strs[0]]["curve"])
    learning_curve_cfg1 = []
    for p_idx in range(n_pts):
        pts = [meta_by_cfg["cfg1_colocated_k2"][ss]["curve"][p_idx] for ss in sd_strs]
        learning_curve_cfg1.append({
            "iter": int(pts[0]["iter"]),
            "train_batches": int(pts[0]["train_batches"]),
            "val5s_met_mean": round(sum(x["val5s_met"] for x in pts) / len(pts), 6),
            "val5s_async_mean": round(sum(x["val5s_async_timely"] for x in pts) / len(pts), 6),
            "pid_lam_mean": round(sum(x["pid_lam"] for x in pts) / len(pts), 4),
        })

    weights_doc = {
        "version": "v9_1_ext_lyap_cppo_20261209",
        "baseline_name": "Lyap_CPPO_PID",
        "citations": ["bi2020lydroo", "stooke2020pid", "schulman2016gae", "schulman2017ppo"],
        "num_active_params": LYAP_CPPO_NUM_PARAMS,
        "architecture": "14 -> 16 -> 3 tanh MLP + 2 softplus scalars (w_prb, w_vq)",
        "runtime_override_pct": 0.0,
        "train_split": "train[0..911]",
        "allow_cert": False,
        "batches_per_seed": 355200 if not smoke else 2400,
        "seeds": seeds,
        "checkpoints_best_val_by_timing": best_by_cfg,
        "checkpoints_final_iter_by_timing": final_by_cfg,
        "train_meta_by_timing": meta_by_cfg,
        "learning_curve_cfg1_mean": learning_curve_cfg1,
    }
    w_path = (out_dir / EXT_WEIGHTS_PATH.name) if smoke else (ROOT / EXT_WEIGHTS_PATH)
    write_json(w_path, weights_doc)

    # Sanity-check on non-blind DEV [1016..1079] (`allow_cert=False`)
    dev_eps = (0, 1, 2, 3) if smoke else DEV64_EPISODES
    dev_split = "train" if smoke else "dev"
    print(f"[EXT LYAP-CPPO-PID PHASE 1] Evaluating non-blind {dev_split}[{dev_eps[0]}..{dev_eps[-1]}] (N={len(dev_eps)}, allow_cert=False)...", flush=True)

    ind_dev: Dict[str, list] = {}
    sh_dev: Dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(seeds)))) as pool:
        f_dev = {
            pool.submit(_main_slice_worker, ("Lyap_CPPO_PID", sd, best_by_cfg["cfg1_colocated_k2"][str(sd)], dev_split, dev_eps, False, 3000)): sd
            for sd in seeds
        }
        for f in as_completed(f_dev):
            _, sd, ir, sr = f.result()
            ind_dev[str(sd)] = ir
            sh_dev[str(sd)] = sr

    dev_panel_a = _aggregate_panel_a_arm(ind_dev, sh_dev, dev_eps, len(seeds), seed_base=100)
    cpp_specs_dev = [make_cpp_lyap_cppo_spec(best_by_cfg["cfg1_colocated_k2"][str(sd)], sd) for sd in seeds]
    tmp_cpp_dev = out_dir / "tmp_cpp_dev64_lyap.json"
    cpp_dev_doc = run_standalone_cpp17_stack_v91_ext(
        cpp_specs_dev, tmp_cpp_dev, ep_start=int(dev_eps[0]), ep_count=len(dev_eps), regime="cpp_16ue_nom"
    )
    tmp_cpp_dev.unlink(missing_ok=True)
    cpp_dev_nom, _ = _aggregate_cpp_rows(cpp_dev_doc["results"])

    strict100_cnt = sum(
        1 for ss in sd_strs if str(meta_by_cfg["cfg1_colocated_k2"][ss]["selected_tier"]).startswith("Strict_100pct")
    )
    dev_summary = {
        "version": "v9_1_ext_lyap_cppo_dev64_20261209",
        "slice": f"{dev_split}[{dev_eps[0]}..{dev_eps[-1]}]",
        "n_episodes": len(dev_eps),
        "allow_cert": False,
        "prior_locks_verified": locks,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "weights_sha256": sha256_file(w_path),
        "cfg1_strict_100pct_val_seeds": f"{strict100_cnt}/{len(seeds)}",
        "learning_curve_cfg1_mean": learning_curve_cfg1,
        "dev64_panel_a_lyap_cppo_pid": dev_panel_a,
        "dev64_cpp17_nom_lyap_cppo_pid": cpp_dev_nom["Lyap_CPPO_PID"],
    }
    d_path = (out_dir / EXT_DEV64_SUMMARY_PATH.name) if smoke else (ROOT / EXT_DEV64_SUMMARY_PATH)
    write_json(d_path, dev_summary)
    print(
        f"[EXT LYAP-CPPO-PID PHASE 1 COMPLETE] wall={dev_summary['wall_seconds']}s | "
        f"val_Strict100={strict100_cnt}/{len(seeds)} | "
        f"DEV64 NomSLA={dev_panel_a['nom_sla']['mean']*100:.2f}% NomAsy={dev_panel_a['nom_async']['mean']*100:.2f}% "
        f"3Str={dev_panel_a['stress3_sla']['mean']*100:.2f}% Tight={dev_panel_a['tighten_sla']['mean']*100:.2f}%",
        flush=True,
    )
    return dev_summary


# ---------------------------------------------------------------------------
# Phase 2: Pre-Register Supplementary Read-Only Blind Evaluation Protocol
# ---------------------------------------------------------------------------

def freeze_ext_lyap_cppo_protocol() -> dict:
    locks = verify_all_370_prior_locks_untouched()
    ensure_v91_ext_cpp_source()
    for p_req in (EXT_WEIGHTS_PATH, EXT_DEV64_SUMMARY_PATH):
        if not (ROOT / p_req).exists():
            raise RuntimeError(f"Missing Phase-1 artifact {p_req} before protocol freeze!")
    for out_p in (EXT_BLIND_DETAILS_PATH, EXT_BLIND_SUMMARY_PATH, EXT_RECEIPT_PATH, EXT_LOCK_PATH):
        if (ROOT / out_p).exists():
            raise RuntimeError(f"Pre-registration violated: {out_p} already exists before protocol freeze!")

    hashes = {p.as_posix(): sha256_file(ROOT / p) for p in _required_ext_pre_lock_inputs()}
    lines = [
        "# Pre-Registered Read-Only Supplementary Blind Evaluation Protocol (`Lyap-CPPO-PID`, `CERT19` + `REP20`)",
        "",
        f"- **UTC Timestamp Locked**: `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        "- **Scientific Purpose & External Literature Grounding**:",
        "  - Evaluates a peer-reviewed centralized constrained-RL external baseline (`Lyap-CPPO-PID`, `293` active parameters, `0.00%` runtime override) anchored in Bi et al., *IEEE Trans. Wireless Commun.*, 2021 (`bi2020lydroo`, centralized Lyapunov VQ-guided DRL) and Stooke et al., *Proc. ICML*, 2020 (`stooke2020pid`, PID-Lagrangian PPO).",
        "  - Shares the exact centralized Plackett-Luce dual-slot grant menu, strict causal cutoff, causal TSCAI phase-drift gating, VQ-coupled SINR backoff (`CrossLayerCausalFrontendV45`), settled Freedman-buffered virtual queue `Q_u(b)` + `V_t` (`ExactFreedmanCausalCalibrator`), and `355.2k`-batch 10-seed training budget strictly on `TRAIN [0..911]` (`allow_cert=False`), while omitting `PredVQ-RL`'s multi-TB HARQ-802.1Qbv survival model, 1-step survival-weighted `PredVQ`, 4-observer risk perturbation `s_u(b)`, and cross-batch parent-grant credit.",
        "- **Strict Non-Modification & Statistical Discipline**:",
        "  - **ZERO new blind slices opened**: evaluates read-only on the exact same frozen `CERT19 = cert[3000..3103]` (`N = 104`) and `REP20 = cert[4000..4103]` (`N = 104`) episodes.",
        "  - **ZERO edits to `370/370` locked files** and **ZERO retroactive changes** to the frozen primary Holm-Bonferroni confirmatory families (`CERT19` `m = 6`, `REP20` `m = 5`).",
        "  - **Binding Honest-Reporting Rule**: Guarded by irreversible one-shot receipt (`EXECUTION_RECEIPT_EXT_LYAP_CPPO.json`). Once executed, ALL empirical metrics and paired head-to-head outcomes across Panel A, Panel B (`cfg1..cfg4`), Panel C (`11` Python generalization regimes), standalone C++17 (`7` regimes), and `REP20` (including any regime where `Lyap-CPPO-PID` ties or outperforms `PredVQ-RL`) MUST be reported transparently and permanently SHA-256 locked.",
        f"- **Prior Locks Verified Untouched**: `{json.dumps(locks)}`",
        "",
        "## Pre-Execution Input SHA-256 Hashes (`0` Post-Lock Edits Enforced)",
        "",
    ] + [f"- `{k}`: `{v}`" for k, v in hashes.items()]

    (ROOT / EXT_OUT_DIR).mkdir(parents=True, exist_ok=True)
    (ROOT / EXT_PROTOCOL_PATH).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "protocol_path": EXT_PROTOCOL_PATH.as_posix(),
        "protocol_sha256": sha256_file(ROOT / EXT_PROTOCOL_PATH),
        "inputs": hashes,
    }


def verify_ext_pre_exec_hashes() -> str:
    txt = (ROOT / EXT_PROTOCOL_PATH).read_text(encoding="utf-8")
    for p in _required_ext_pre_lock_inputs():
        cur = sha256_file(ROOT / p)
        if f"- `{p.as_posix()}`: `{cur}`" not in txt:
            raise RuntimeError(f"Post-lock modification detected for {p.as_posix()} against {EXT_PROTOCOL_PATH}!")
    return sha256_file(ROOT / EXT_PROTOCOL_PATH)


# ---------------------------------------------------------------------------
# Phase 3: One-Shot Read-Only Evaluation on Frozen `CERT19` + `REP20`
# ---------------------------------------------------------------------------

def _detect_6comp_dual_boundaries(c19_gen_summary: Dict[str, dict], lyap_gen_summary: Dict[str, dict]) -> dict:
    """Extend the 11-regime dual-tolerance boundary ledger from 5 comparators (`55` pairs) to 6 comparators (`66` pairs)."""
    comp_arms_6 = (
        "LinearIdxV91_46p",
        "FixedPLCPrio_PureVQDPP",
        "NoVQ_v9_1_lam6.0",
        "QMIX_2Tier_5s_Unshielded",
        "HardPLC_PredVQ_v9_1",
        "Lyap_CPPO_PID",
    )
    sla_hi: List[dict] = []
    asy_95_rule: List[dict] = []
    asy_strict_pareto: List[dict] = []
    for sc_n in GEN_SCENARIOS_11:
        g_base = c19_gen_summary[sc_n]
        r_sla = g_base["PredVQ_v9_1_Adapt"]["sla"]["mean"]
        r_asy = g_base["PredVQ_v9_1_Adapt"]["async_timely"]["mean"]
        for ba in comp_arms_6:
            rec_b = lyap_gen_summary[sc_n]["Lyap_CPPO_PID"] if ba == "Lyap_CPPO_PID" else g_base[ba]
            b_sla = rec_b["sla"]["mean"]
            b_asy = rec_b["async_timely"]["mean"]
            if b_sla - r_sla >= 0.01:
                sla_hi.append({"scenario": sc_n, "baseline_arm": ba, "ref_minus_base_sla_pp": round((r_sla - b_sla) * 100.0, 2)})
            if b_asy - r_asy >= 0.0025 and b_sla >= 0.95:
                row = {
                    "scenario": sc_n,
                    "baseline_arm": ba,
                    "ref_minus_base_async_pp": round((r_asy - b_asy) * 100.0, 2),
                    "ref_sla_pct": round(r_sla * 100.0, 2),
                    "baseline_sla_pct": round(b_sla * 100.0, 2),
                }
                asy_95_rule.append(row)
                if b_sla >= r_sla - 0.001:
                    asy_strict_pareto.append(row)
    return {
        "n_scenarios": len(GEN_SCENARIOS_11),
        "n_comparators": len(comp_arms_6),
        "n_pairs_total": len(GEN_SCENARIOS_11) * len(comp_arms_6),
        "comparators": list(comp_arms_6),
        "feasible95_non_losses": len(GEN_SCENARIOS_11) * len(comp_arms_6) - len(sla_hi) - len(asy_95_rule),
        "strict_pareto_losses": len(sla_hi) + len(asy_strict_pareto),
        "scenarios_where_baseline_sla_exceeds_proposed": sla_hi,
        "scenarios_where_feasible95_baseline_async_exceeds_proposed": asy_95_rule,
        "scenarios_where_strict_pareto_baseline_async_exceeds_proposed": asy_strict_pareto,
    }


def execute_ext_blind_oneshot(workers: int = 28, smoke_dir: Optional[Path] = None) -> dict:
    t0 = time.perf_counter()
    smoke_mode = smoke_dir is not None
    locks = verify_all_370_prior_locks_untouched()
    ensure_v91_ext_cpp_source()
    compile_v9_c99_kernel()
    compile_v91_ext_cpp_stack()

    if smoke_mode:
        # Run quick smoke train into smoke_dir first
        w_smoke_res = execute_train_and_dev(workers=min(workers, 8), smoke=True)
        prot_sha = "SMOKE_DRY_RUN"
        out_dir = smoke_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        # Re-train minimal 2-seed weights directly for smoke
        seeds = list(E3_SEEDS_10[:2])
        best_by_cfg = {rg: {} for rg in TIMING_CFGS_4}
        final_by_cfg = {rg: {} for rg in TIMING_CFGS_4}
        for rg in TIMING_CFGS_4:
            for sd in seeds:
                tb, tf, _ = train_lyap_cppo_pid_seed(sd, rg, smoke=True)
                best_by_cfg[rg][str(sd)] = tb
                final_by_cfg[rg][str(sd)] = tf
        _ = w_smoke_res
    else:
        prot_sha = verify_ext_pre_exec_hashes()
        out_dir = ROOT / EXT_OUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        w_doc = json.loads((ROOT / EXT_WEIGHTS_PATH).read_text(encoding="utf-8"))
        seeds = [int(s) for s in w_doc["seeds"]]
        best_by_cfg = w_doc["checkpoints_best_val_by_timing"]
        final_by_cfg = w_doc["checkpoints_final_iter_by_timing"]

    receipt_p = out_dir / EXT_RECEIPT_PATH.name
    details_p = out_dir / EXT_BLIND_DETAILS_PATH.name
    summary_p = out_dir / EXT_BLIND_SUMMARY_PATH.name
    lock_p = out_dir / EXT_LOCK_PATH.name

    if not smoke_mode:
        if receipt_p.exists():
            raise RuntimeError(f"ONE-SHOT GUARD TRIGGERED: {receipt_p} already exists! Refusing to re-run blind evaluation!")
        write_json(receipt_p, {
            "status": "STARTED",
            "utc_started": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "slices": ["cert[3000..3103]", "cert[4000..4103]"],
            "n_episodes_per_slice": 104,
            "allow_cert": True,
            "protocol_sha256": prot_sha,
        })

    v91_s2 = json.loads((ROOT / V91_STAGE2_BUNDLE).read_text(encoding="utf-8"))
    b91 = v91_s2["checkpoints_best_val"]["predvq_v9_1"]
    lin91 = v91_s2["linear_v9_1_46p_checkpoints"]
    novq91 = v91_s2["checkpoints_best_val"]["novq_v9_1_lam6.0"]
    hv = v91_hyper_vector(V91_FROZEN_ARCH)

    # Verify `0/288` 6-arm cross-language grant parity before running blind episodes
    v91_parity_pairs = [
        ({"arm": "PredVQ_v9_1_Adapt", "seed": 11, "kind": "predvq_v9_1_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": b91["11"], "hyper": hv},
         PredVQv91NativeC99Policy(b91["11"], name="par_pv91", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH)),
        ({"arm": "LinearIdxV91_46p", "seed": 11, "kind": "linear_idx_v9_1", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": lin91["11"], "hyper": hv},
         LinearIdxV91Policy(lin91["11"], name="par_lin91", arch=V91_FROZEN_ARCH)),
        ({"arm": "HardPLC_PredVQ_v9_1", "seed": 11, "kind": "hard_plc_predvq_v9_1", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": b91["11"], "hyper": hv},
         HardPLCPredVQHybridV91Policy(b91["11"], name="par_hplc91", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH)),
        ({"arm": "NoVQ_v9_1_lam6.0", "seed": 11, "kind": "predvq_v9_1_mlp", "mode_code": 2, "mask_class_id": 1, "use_vq": False, "fixed_risk_s": 0.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": novq91["11"], "hyper": hv},
         PredVQv91NativeC99Policy(novq91["11"], name="par_novq91", mode="no_vq", fixed_risk_s=0.0, arch=V91_FROZEN_ARCH, enable_la_vq_term=False)),
        ({"arm": "CausalExact1Batch_BnB_v2", "seed": 11, "kind": "causal_exact_1batch_bnb", "use_vq": True, "r_min": 3, "r_stress": 5, "hyper": [24.0, 4.5, 1.10, 0.16, 0.28, 0.25, 6.5, 3.0, 2.5]},
         CausalExact1BatchBnBv2Policy(name="par_bnb", r_stress=5)),
    ]
    lyap_par_pair = (
        make_cpp_lyap_cppo_spec(best_by_cfg["cfg1_colocated_k2"]["11"], seed=11),
        LyapCPPOPIDCausalPolicy(best_by_cfg["cfg1_colocated_k2"]["11"], name="par_lyap"),
    )
    with tempfile.TemporaryDirectory() as td_par:
        cpp_parity_6arms = verify_cross_language_grant_parity_v91_ext(
            v91_parity_pairs,
            lyap_par_pair,
            Path(td_par),
            arch=V91_FROZEN_ARCH,
            n_snapshots=(12 if smoke_mode else 48),
        )
    print(
        f"[EXT LYAP-CPPO-PID {'SMOKE' if smoke_mode else 'BLIND ONE-SHOT'}] 6-arm C++17 parity verified: "
        f"{cpp_parity_6arms['total_mismatches']}/{cpp_parity_6arms['total_snapshot_checks']} mismatches.",
        flush=True,
    )

    split_nm = "train" if smoke_mode else "cert"
    allow_cert = not smoke_mode
    c19_eps: Tuple[int, ...] = (0, 1, 2, 3) if smoke_mode else CERT19_EPISODES
    r20_eps: Tuple[int, ...] = (4, 5, 6, 7) if smoke_mode else REP20_EPISODES

    sync_c19 = out_dir / "tmp_sync_eesm_bler20_c19_ext.json"
    sync_r20 = out_dir / "tmp_sync_eesm_bler20_r20_ext.json"
    export_python_sync_episodes_for_cpp_v8(split_nm, c19_eps, "eesm_bler20", sync_c19, num_ues=16, allow_cert=allow_cert)
    export_python_sync_episodes_for_cpp_v8(split_nm, r20_eps, "eesm_bler20", sync_r20, num_ues=16, allow_cert=allow_cert)

    cpp_specs_both = []
    for sd in seeds:
        ss = str(sd)
        cpp_specs_both.append({"arm": "PredVQ_v9_1_Adapt", "seed": sd, "kind": "predvq_v9_1_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": b91[ss], "hyper": hv})
        cpp_specs_both.append(make_cpp_lyap_cppo_spec(best_by_cfg["cfg1_colocated_k2"][ss], seed=sd, arm="Lyap_CPPO_PID"))

    c19_ind: Dict[str, Dict[str, list]] = {}
    c19_sh: Dict[str, Dict[str, dict]] = {}
    c19_gen_raw: Dict[str, Dict[str, Dict[str, dict]]] = {sc_n: {} for sc_n in GEN_SCENARIOS_11}
    c19_tim_raw: Dict[str, Dict[str, Dict[str, dict]]] = {rg: {} for rg in TIMING_CFGS_4}
    r20_ind: Dict[str, Dict[str, list]] = {}
    r20_sh: Dict[str, Dict[str, dict]] = {}
    r20_eesm_raw: Dict[str, Dict[str, Dict[str, dict]]] = {"eesm_nom": {}, "eesm_bler20": {}}
    c19_cpp_res: Dict[str, dict] = {}
    c19_cpp_ep: Dict[str, Dict[str, Dict[str, dict]]] = {}
    r20_cpp_res: Dict[str, dict] = {}
    r20_cpp_ep: Dict[str, Dict[str, Dict[str, dict]]] = {}

    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        f_c19_main = {}
        f_r20_main = {}
        for arm_nm, ck_map in (("Lyap_CPPO_PID", best_by_cfg["cfg1_colocated_k2"]), ("Lyap_CPPO_PID_FinalIter", final_by_cfg["cfg1_colocated_k2"])):
            for sd in seeds:
                th = ck_map[str(sd)]
                f_c19_main[pool.submit(_main_slice_worker, (arm_nm, sd, th, split_nm, c19_eps, allow_cert, 3104))] = (arm_nm, sd)
                f_r20_main[pool.submit(_main_slice_worker, (arm_nm, sd, th, split_nm, r20_eps, allow_cert, 4104))] = (arm_nm, sd)

        f_c19_gen = {}
        for sc_n in GEN_SCENARIOS_11:
            for sd in seeds:
                th = best_by_cfg["cfg1_colocated_k2"][str(sd)]
                f_c19_gen[pool.submit(_gen_slice_worker, (sc_n, "Lyap_CPPO_PID", sd, th, split_nm, c19_eps, allow_cert, 3104))] = (sc_n, sd)

        f_c19_tim = {}
        for rg_tag in TIMING_CFGS_4:
            for sd in seeds:
                th = best_by_cfg[rg_tag][str(sd)]
                f_c19_tim[pool.submit(_timing_slice_worker, (rg_tag, "Lyap_CPPO_PID", sd, th, split_nm, c19_eps, allow_cert, 3104))] = (rg_tag, sd)

        f_r20_eesm = {}
        for scen in ("eesm_nom", "eesm_bler20"):
            for sd in seeds:
                th = best_by_cfg["cfg1_colocated_k2"][str(sd)]
                f_r20_eesm[pool.submit(_gen_slice_worker, (scen, "Lyap_CPPO_PID", sd, th, split_nm, r20_eps, allow_cert, 4104))] = (scen, sd)

        f_c19_cpp = {}
        f_r20_cpp = {}
        for rg_nm in CPP_V8_REGIMES_7:
            p19 = out_dir / f"tmp_cpp_ext_c19_{rg_nm}.json"
            p20 = out_dir / f"tmp_cpp_ext_r20_{rg_nm}.json"
            f_c19_cpp[pool.submit(_cpp_ext_worker, (rg_nm, cpp_specs_both, str(p19), int(c19_eps[0]), len(c19_eps), None))] = rg_nm
            f_r20_cpp[pool.submit(_cpp_ext_worker, (rg_nm, cpp_specs_both, str(p20), int(r20_eps[0]), len(r20_eps), None))] = rg_nm
        p19_sync = out_dir / "tmp_cpp_ext_c19_sync.json"
        p20_sync = out_dir / "tmp_cpp_ext_r20_sync.json"
        f_c19_sync = pool.submit(_cpp_ext_worker, ("cpp_16ue_eesm_bler20", cpp_specs_both, str(p19_sync), int(c19_eps[0]), len(c19_eps), str(sync_c19)))
        f_r20_sync = pool.submit(_cpp_ext_worker, ("cpp_16ue_eesm_bler20", cpp_specs_both, str(p20_sync), int(r20_eps[0]), len(r20_eps), str(sync_r20)))

        # If smoke_mode, also evaluate PredVQ_v9_1_Adapt on train[0..3] & train[4..7] so paired stats run end-to-end
        f_smoke_pv = {}
        if smoke_mode:
            for sd in seeds:
                th_pv = b91[str(sd)]
                pol_pv = PredVQv91CausalPolicy(th_pv, arch=V91_FROZEN_ARCH)
                f_smoke_pv[("c19_main", sd)] = (
                    [_run_c8_regime_eps(rg, pol_pv, split_nm, c19_eps, False, make_v4_cell_config(), SeedSplitConfig())[1] for rg in IN_DIST_REGIMES],
                    {rg: _run_c8_regime_eps(rg, pol_pv, split_nm, c19_eps, False, make_v4_cell_config(), SeedSplitConfig())[1] for rg in C8_SHIFTS},
                )
                f_smoke_pv[("r20_main", sd)] = (
                    [_run_c8_regime_eps(rg, pol_pv, split_nm, r20_eps, False, make_v4_cell_config(), SeedSplitConfig())[1] for rg in IN_DIST_REGIMES],
                    {rg: _run_c8_regime_eps(rg, pol_pv, split_nm, r20_eps, False, make_v4_cell_config(), SeedSplitConfig())[1] for rg in C8_SHIFTS},
                )

        for f in as_completed(f_c19_main):
            arm_nm, sd, ir, sr = f.result()
            c19_ind.setdefault(arm_nm, {})[str(sd)] = ir
            c19_sh.setdefault(arm_nm, {})[str(sd)] = sr
        for f in as_completed(f_r20_main):
            arm_nm, sd, ir, sr = f.result()
            r20_ind.setdefault(arm_nm, {})[str(sd)] = ir
            r20_sh.setdefault(arm_nm, {})[str(sd)] = sr
        print(f"  [DONE] CERT19 + REP20 Panel A Main + Stress + Tight in {time.perf_counter()-t0:.1f}s", flush=True)

        for f in as_completed(f_c19_gen):
            sc_n, _, sd, ms, asys, prbs = f.result()
            c19_gen_raw[sc_n].setdefault("Lyap_CPPO_PID", {})[str(sd)] = {"sla": ms, "async": asys, "prb": prbs}
        for f in as_completed(f_r20_eesm):
            scen, _, sd, ms, asys, prbs = f.result()
            r20_eesm_raw[scen].setdefault("Lyap_CPPO_PID", {})[str(sd)] = {"sla": ms, "async": asys, "prb": prbs}
        print(f"  [DONE] CERT19 11-Regime Gen + REP20 Python EESM in {time.perf_counter()-t0:.1f}s", flush=True)

        for f in as_completed(f_c19_tim):
            rg_tag, arm_nm, sd, d = f.result()
            c19_tim_raw[rg_tag].setdefault(arm_nm, {})[str(sd)] = d
        print(f"  [DONE] CERT19 Panel B 4-Timing in {time.perf_counter()-t0:.1f}s", flush=True)

        for f in as_completed(f_c19_cpp):
            rg_nm, rows = f.result()
            agg_rg, ep_rg = _aggregate_cpp_rows(rows)
            c19_cpp_res[rg_nm] = agg_rg
            c19_cpp_ep[rg_nm] = ep_rg
        for f in as_completed(f_r20_cpp):
            rg_nm, rows = f.result()
            agg_rg, ep_rg = _aggregate_cpp_rows(rows)
            r20_cpp_res[rg_nm] = agg_rg
            r20_cpp_ep[rg_nm] = ep_rg
        _, c19_sync_rows = f_c19_sync.result()
        _, r20_sync_rows = f_r20_sync.result()
        c19_sync_agg, _ = _aggregate_cpp_rows(c19_sync_rows)
        r20_sync_agg, _ = _aggregate_cpp_rows(r20_sync_rows)
        print(f"  [DONE] CERT19 + REP20 Standalone C++17 7-Regime + Sync Split in {time.perf_counter()-t0:.1f}s", flush=True)

    for p_tmp in (sync_c19, sync_r20, p19_sync, p20_sync):
        p_tmp.unlink(missing_ok=True)
    for rg_nm in CPP_V8_REGIMES_7:
        (out_dir / f"tmp_cpp_ext_c19_{rg_nm}.json").unlink(missing_ok=True)
        (out_dir / f"tmp_cpp_ext_r20_{rg_nm}.json").unlink(missing_ok=True)

    sd_strs = [str(s) for s in seeds]
    nb_h2h = 500 if smoke_mode else 10000

    # Aggregate Lyap-CPPO-PID summaries
    c19_panel_a = {
        arm_nm: _aggregate_panel_a_arm(c19_ind[arm_nm], c19_sh[arm_nm], c19_eps, len(seeds), seed_base=200)
        for arm_nm in ("Lyap_CPPO_PID", "Lyap_CPPO_PID_FinalIter")
    }
    r20_panel_a = {
        arm_nm: _aggregate_panel_a_arm(r20_ind[arm_nm], r20_sh[arm_nm], r20_eps, len(seeds), seed_base=1200)
        for arm_nm in ("Lyap_CPPO_PID", "Lyap_CPPO_PID_FinalIter")
    }

    c19_seed_disp = {
        "nom_sla": _seed_dispersion_stats([sum(r["met"] for r in c19_ind["Lyap_CPPO_PID"][ss]) / len(c19_ind["Lyap_CPPO_PID"][ss]) * 100.0 for ss in sd_strs]),
        "nom_async": _seed_dispersion_stats([sum(r["async"] for r in c19_ind["Lyap_CPPO_PID"][ss]) / len(c19_ind["Lyap_CPPO_PID"][ss]) * 100.0 for ss in sd_strs]),
        "stress3_sla": _seed_dispersion_stats([sum(r["met"] for rg in C5_STRESS_3 for r in c19_sh["Lyap_CPPO_PID"][ss][rg]) / (3 * len(c19_eps)) * 100.0 for ss in sd_strs]),
        "tighten_sla": _seed_dispersion_stats([sum(r["met"] for r in c19_sh["Lyap_CPPO_PID"][ss]["ood_sla_tighten_pure"]) / len(c19_eps) * 100.0 for ss in sd_strs]),
    }
    r20_seed_disp = {
        "nom_sla": _seed_dispersion_stats([sum(r["met"] for r in r20_ind["Lyap_CPPO_PID"][ss]) / len(r20_ind["Lyap_CPPO_PID"][ss]) * 100.0 for ss in sd_strs]),
        "nom_async": _seed_dispersion_stats([sum(r["async"] for r in r20_ind["Lyap_CPPO_PID"][ss]) / len(r20_ind["Lyap_CPPO_PID"][ss]) * 100.0 for ss in sd_strs]),
        "stress3_sla": _seed_dispersion_stats([sum(r["met"] for rg in C5_STRESS_3 for r in r20_sh["Lyap_CPPO_PID"][ss][rg]) / (3 * len(r20_eps)) * 100.0 for ss in sd_strs]),
        "tighten_sla": _seed_dispersion_stats([sum(r["met"] for r in r20_sh["Lyap_CPPO_PID"][ss]["ood_sla_tighten_pure"]) / len(r20_eps) * 100.0 for ss in sd_strs]),
    }

    c19_gen_summary: Dict[str, dict] = {}
    for sc_n in GEN_SCENARIOS_11:
        c19_gen_summary[sc_n] = {
            "Lyap_CPPO_PID": {
                "n_seeds": len(seeds),
                "sla": clustered_mean_ci95([c19_gen_raw[sc_n]["Lyap_CPPO_PID"][ss]["sla"] for ss in sd_strs], seed=301),
                "async_timely": clustered_mean_ci95([c19_gen_raw[sc_n]["Lyap_CPPO_PID"][ss]["async"] for ss in sd_strs], seed=302),
                "prb_util": clustered_mean_ci95([c19_gen_raw[sc_n]["Lyap_CPPO_PID"][ss]["prb"] for ss in sd_strs], seed=303),
            }
        }
    c19_tim_summary: Dict[str, dict] = {}
    for rg_tag in TIMING_CFGS_4:
        c19_tim_summary[rg_tag] = {
            "Lyap_CPPO_PID": {
                "nom_sla": clustered_mean_ci95([c19_tim_raw[rg_tag]["Lyap_CPPO_PID"][ss]["nom_sla"] for ss in sd_strs], seed=401),
                "nom_async": clustered_mean_ci95([c19_tim_raw[rg_tag]["Lyap_CPPO_PID"][ss]["nom_asy"] for ss in sd_strs], seed=402),
                "nom_wue": clustered_mean_ci95([c19_tim_raw[rg_tag]["Lyap_CPPO_PID"][ss]["nom_wue"] for ss in sd_strs], seed=403),
                "bler20_sla": clustered_mean_ci95([c19_tim_raw[rg_tag]["Lyap_CPPO_PID"][ss]["bler20_sla"] for ss in sd_strs], seed=404),
            }
        }
    r20_eesm_summary: Dict[str, dict] = {}
    for scen in ("eesm_nom", "eesm_bler20"):
        r20_eesm_summary[scen] = {
            "Lyap_CPPO_PID": {
                "n_seeds": len(seeds),
                "sla": clustered_mean_ci95([r20_eesm_raw[scen]["Lyap_CPPO_PID"][ss]["sla"] for ss in sd_strs], seed=1301),
                "async_timely": clustered_mean_ci95([r20_eesm_raw[scen]["Lyap_CPPO_PID"][ss]["async"] for ss in sd_strs], seed=1302),
                "prb_util": clustered_mean_ci95([r20_eesm_raw[scen]["Lyap_CPPO_PID"][ss]["prb"] for ss in sd_strs], seed=1303),
            }
        }

    # Synchronized EESM-BLER20 stack/PRNG split for Lyap_CPPO_PID
    c19_var_decomp = {
        "Lyap_CPPO_PID": {
            "python_eesm_sla": round(c19_gen_summary["eesm_bler20"]["Lyap_CPPO_PID"]["sla"]["mean"], 6),
            "cpp17_sync_realization_sla": round(c19_sync_agg["Lyap_CPPO_PID"]["met"], 6),
            "cpp17_indep_splitmix64_sla": round(c19_cpp_res["cpp_16ue_eesm_bler20"]["Lyap_CPPO_PID"]["met"], 6),
            "stack_mechanics_delta_pp": round((c19_sync_agg["Lyap_CPPO_PID"]["met"] - c19_gen_summary["eesm_bler20"]["Lyap_CPPO_PID"]["sla"]["mean"]) * 100.0, 2),
            "prng_realization_delta_pp": round((c19_cpp_res["cpp_16ue_eesm_bler20"]["Lyap_CPPO_PID"]["met"] - c19_sync_agg["Lyap_CPPO_PID"]["met"]) * 100.0, 2),
        }
    }
    r20_var_decomp = {
        "Lyap_CPPO_PID": {
            "python_eesm_sla": round(r20_eesm_summary["eesm_bler20"]["Lyap_CPPO_PID"]["sla"]["mean"], 6),
            "cpp17_sync_realization_sla": round(r20_sync_agg["Lyap_CPPO_PID"]["met"], 6),
            "cpp17_indep_splitmix64_sla": round(r20_cpp_res["cpp_16ue_eesm_bler20"]["Lyap_CPPO_PID"]["met"], 6),
            "stack_mechanics_delta_pp": round((r20_sync_agg["Lyap_CPPO_PID"]["met"] - r20_eesm_summary["eesm_bler20"]["Lyap_CPPO_PID"]["sla"]["mean"]) * 100.0, 2),
            "prng_realization_delta_pp": round((r20_cpp_res["cpp_16ue_eesm_bler20"]["Lyap_CPPO_PID"]["met"] - r20_sync_agg["Lyap_CPPO_PID"]["met"]) * 100.0, 2),
        }
    }

    # Exact paired head-to-head comparisons against locked PredVQ_v9_1_Adapt
    if smoke_mode:
        pv_c19_ind = {str(sd): [r for sub in f_smoke_pv[("c19_main", sd)][0] for r in sub] for sd in seeds}
        pv_c19_sh = {str(sd): f_smoke_pv[("c19_main", sd)][1] for sd in seeds}
        pv_r20_ind = {str(sd): [r for sub in f_smoke_pv[("r20_main", sd)][0] for r in sub] for sd in seeds}
        pv_r20_sh = {str(sd): f_smoke_pv[("r20_main", sd)][1] for sd in seeds}
        c19_h2h = {
            "v91_vs_lyap_nom_async": paired_dual_stats_v75(_mat_ind(pv_c19_ind, c19_eps, "async"), _mat_ind(c19_ind["Lyap_CPPO_PID"], c19_eps, "async"), n_boot=nb_h2h, seed=701),
            "v91_vs_lyap_stress3_sla": paired_dual_stats_v75(_mat_stress3(pv_c19_sh), _mat_stress3(c19_sh["Lyap_CPPO_PID"]), n_boot=nb_h2h, seed=702),
        }
        r20_h2h = {
            "v91_vs_lyap_nom_async": paired_dual_stats_v75(_mat_ind(pv_r20_ind, r20_eps, "async"), _mat_ind(r20_ind["Lyap_CPPO_PID"], r20_eps, "async"), n_boot=nb_h2h, seed=1701),
            "v91_vs_lyap_stress3_sla": paired_dual_stats_v75(_mat_stress3(pv_r20_sh), _mat_stress3(r20_sh["Lyap_CPPO_PID"]), n_boot=nb_h2h, seed=1702),
        }
        boundaries_6comp = {}
        cpp_regression_verified = True
    else:
        c19_sum_locked = json.loads((ROOT / CERT19_SUMMARY_PATH).read_text(encoding="utf-8"))
        r20_sum_locked = json.loads((ROOT / REP20_SUMMARY_PATH).read_text(encoding="utf-8"))
        c19_det = _load_json_or_gz(ROOT / CERT19_DETAILS_PATH)
        r20_det = _load_json_or_gz(ROOT / REP20_DETAILS_PATH)

        # Cross-verify C++17 `PredVQ_v9_1_Adapt` bit-exact match between `v9_1_ext` and locked CERT19/REP20 summaries
        for rg_nm in CPP_V8_REGIMES_7:
            assert abs(c19_cpp_res[rg_nm]["PredVQ_v9_1_Adapt"]["met"] - c19_sum_locked["panel_d_cpp17_7regimes"][rg_nm]["PredVQ_v9_1_Adapt"]["met"]) < 1e-6
            assert abs(c19_cpp_res[rg_nm]["PredVQ_v9_1_Adapt"]["async_timely"] - c19_sum_locked["panel_d_cpp17_7regimes"][rg_nm]["PredVQ_v9_1_Adapt"]["async_timely"]) < 1e-6
            assert abs(r20_cpp_res[rg_nm]["PredVQ_v9_1_Adapt"]["met"] - r20_sum_locked["panel_d_rep20_cpp17_7regimes"][rg_nm]["PredVQ_v9_1_Adapt"]["met"]) < 1e-6
            assert abs(r20_cpp_res[rg_nm]["PredVQ_v9_1_Adapt"]["async_timely"] - r20_sum_locked["panel_d_rep20_cpp17_7regimes"][rg_nm]["PredVQ_v9_1_Adapt"]["async_timely"]) < 1e-6
        cpp_regression_verified = True

        pv_c19_ind = c19_det["ind_r_by"]["PredVQ_v9_1_Adapt"]
        pv_c19_sh = c19_det["sh_r_by"]["PredVQ_v9_1_Adapt"]
        pv_c19_gen = c19_det["gen_raw"]
        pv_c19_tim = c19_det["timing_raw"]

        c19_h2h = {
            "v91_vs_lyap_nom_sla": paired_dual_stats_v75(_mat_ind(pv_c19_ind, c19_eps, "met"), _mat_ind(c19_ind["Lyap_CPPO_PID"], c19_eps, "met"), n_boot=nb_h2h, seed=700),
            "v91_vs_lyap_nom_async": paired_dual_stats_v75(_mat_ind(pv_c19_ind, c19_eps, "async"), _mat_ind(c19_ind["Lyap_CPPO_PID"], c19_eps, "async"), n_boot=nb_h2h, seed=701),
            "v91_vs_lyap_nom_wue": paired_dual_stats_v75(_mat_ind(pv_c19_ind, c19_eps, "wue"), _mat_ind(c19_ind["Lyap_CPPO_PID"], c19_eps, "wue"), n_boot=nb_h2h, seed=702),
            "v91_vs_lyap_stress3_sla": paired_dual_stats_v75(_mat_stress3(pv_c19_sh), _mat_stress3(c19_sh["Lyap_CPPO_PID"]), n_boot=nb_h2h, seed=703),
            "v91_vs_lyap_tighten_sla": paired_dual_stats_v75(_mat_shift(pv_c19_sh, "ood_sla_tighten_pure", "met"), _mat_shift(c19_sh["Lyap_CPPO_PID"], "ood_sla_tighten_pure", "met"), n_boot=nb_h2h, seed=704),
            "v91_vs_lyap_cfg4_nom_async": paired_dual_stats_v75([pv_c19_tim["cfg4_continuous_nonaligned"]["PredVQ_v9_1"][ss]["nom_asy"] for ss in sd_strs], [c19_tim_raw["cfg4_continuous_nonaligned"]["Lyap_CPPO_PID"][ss]["nom_asy"] for ss in sd_strs], n_boot=nb_h2h, seed=705),
            "v91_vs_lyap_cfg4_bler20_sla": paired_dual_stats_v75([pv_c19_tim["cfg4_continuous_nonaligned"]["PredVQ_v9_1"][ss]["bler20_sla"] for ss in sd_strs], [c19_tim_raw["cfg4_continuous_nonaligned"]["Lyap_CPPO_PID"][ss]["bler20_sla"] for ss in sd_strs], n_boot=nb_h2h, seed=706),
            "v91_vs_lyap_eesm_nom_async": paired_dual_stats_v75([pv_c19_gen["eesm_nom"]["PredVQ_v9_1_Adapt"][ss]["async"] for ss in sd_strs], [c19_gen_raw["eesm_nom"]["Lyap_CPPO_PID"][ss]["async"] for ss in sd_strs], n_boot=nb_h2h, seed=707),
            "v91_vs_lyap_eesm_bler20_sla": paired_dual_stats_v75([pv_c19_gen["eesm_bler20"]["PredVQ_v9_1_Adapt"][ss]["sla"] for ss in sd_strs], [c19_gen_raw["eesm_bler20"]["Lyap_CPPO_PID"][ss]["sla"] for ss in sd_strs], n_boot=nb_h2h, seed=708),
            "v91_vs_lyap_plc_heavy_async": paired_dual_stats_v75([pv_c19_gen["mix_plc_heavy"]["PredVQ_v9_1_Adapt"][ss]["async"] for ss in sd_strs], [c19_gen_raw["mix_plc_heavy"]["Lyap_CPPO_PID"][ss]["async"] for ss in sd_strs], n_boot=nb_h2h, seed=709),
            "v91_vs_lyap_cpp_nom_async": paired_dual_stats_v75([c19_cpp_ep["cpp_16ue_nom"]["PredVQ_v9_1_Adapt"][ss]["ep_aet"] for ss in sd_strs], [c19_cpp_ep["cpp_16ue_nom"]["Lyap_CPPO_PID"][ss]["ep_aet"] for ss in sd_strs], n_boot=nb_h2h, seed=710),
            "v91_vs_lyap_cpp_eesm_bler20_sla": paired_dual_stats_v75([c19_cpp_ep["cpp_16ue_eesm_bler20"]["PredVQ_v9_1_Adapt"][ss]["ep_met"] for ss in sd_strs], [c19_cpp_ep["cpp_16ue_eesm_bler20"]["Lyap_CPPO_PID"][ss]["ep_met"] for ss in sd_strs], n_boot=nb_h2h, seed=711),
        }

        pv_r20_ind = r20_det["ind_r_by"]["PredVQ_v9_1_Adapt"]
        pv_r20_sh = r20_det["sh_r_by"]["PredVQ_v9_1_Adapt"]
        pv_r20_eesm = r20_det["eesm_raw"]

        r20_h2h = {
            "v91_vs_lyap_nom_sla": paired_dual_stats_v75(_mat_ind(pv_r20_ind, r20_eps, "met"), _mat_ind(r20_ind["Lyap_CPPO_PID"], r20_eps, "met"), n_boot=nb_h2h, seed=1700),
            "v91_vs_lyap_nom_async": paired_dual_stats_v75(_mat_ind(pv_r20_ind, r20_eps, "async"), _mat_ind(r20_ind["Lyap_CPPO_PID"], r20_eps, "async"), n_boot=nb_h2h, seed=1701),
            "v91_vs_lyap_nom_wue": paired_dual_stats_v75(_mat_ind(pv_r20_ind, r20_eps, "wue"), _mat_ind(r20_ind["Lyap_CPPO_PID"], r20_eps, "wue"), n_boot=nb_h2h, seed=1702),
            "v91_vs_lyap_stress3_sla": paired_dual_stats_v75(_mat_stress3(pv_r20_sh), _mat_stress3(r20_sh["Lyap_CPPO_PID"]), n_boot=nb_h2h, seed=1703),
            "v91_vs_lyap_tighten_sla": paired_dual_stats_v75(_mat_shift(pv_r20_sh, "ood_sla_tighten_pure", "met"), _mat_shift(r20_sh["Lyap_CPPO_PID"], "ood_sla_tighten_pure", "met"), n_boot=nb_h2h, seed=1704),
            "v91_vs_lyap_eesm_nom_async": paired_dual_stats_v75([pv_r20_eesm["eesm_nom"]["PredVQ_v9_1_Adapt"][ss]["async"] for ss in sd_strs], [r20_eesm_raw["eesm_nom"]["Lyap_CPPO_PID"][ss]["async"] for ss in sd_strs], n_boot=nb_h2h, seed=1707),
            "v91_vs_lyap_eesm_bler20_sla": paired_dual_stats_v75([pv_r20_eesm["eesm_bler20"]["PredVQ_v9_1_Adapt"][ss]["sla"] for ss in sd_strs], [r20_eesm_raw["eesm_bler20"]["Lyap_CPPO_PID"][ss]["sla"] for ss in sd_strs], n_boot=nb_h2h, seed=1708),
            "v91_vs_lyap_cpp_nom_async": paired_dual_stats_v75([r20_cpp_ep["cpp_16ue_nom"]["PredVQ_v9_1_Adapt"][ss]["ep_aet"] for ss in sd_strs], [r20_cpp_ep["cpp_16ue_nom"]["Lyap_CPPO_PID"][ss]["ep_aet"] for ss in sd_strs], n_boot=nb_h2h, seed=1710),
            "v91_vs_lyap_cpp_eesm_bler20_sla": paired_dual_stats_v75([r20_cpp_ep["cpp_16ue_eesm_bler20"]["PredVQ_v9_1_Adapt"][ss]["ep_met"] for ss in sd_strs], [r20_cpp_ep["cpp_16ue_eesm_bler20"]["Lyap_CPPO_PID"][ss]["ep_met"] for ss in sd_strs], n_boot=nb_h2h, seed=1711),
        }
        boundaries_6comp = _detect_6comp_dual_boundaries(c19_sum_locked["panel_c_cert19_generalization_11regimes"], c19_gen_summary)

    summary_doc = {
        "version": "v9_1_ext_lyap_cppo_blind_20261209",
        "baseline_name": "Lyap_CPPO_PID",
        "citations": ["bi2020lydroo", "stooke2020pid", "schulman2016gae", "schulman2017ppo"],
        "num_active_params": LYAP_CPPO_NUM_PARAMS,
        "runtime_override_pct": 0.0,
        "slices": [f"{split_nm}[{c19_eps[0]}..{c19_eps[-1]}]", f"{split_nm}[{r20_eps[0]}..{r20_eps[-1]}]"],
        "n_episodes_per_slice": len(c19_eps),
        "allow_cert": allow_cert,
        "protocol_sha256": prot_sha,
        "prior_locks_verified": locks,
        "cpp17_regression_vs_locked_v91_verified": cpp_regression_verified,
        "cross_language_parity_6arms": cpp_parity_6arms,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "cert19": {
            "slice": f"{split_nm}[{c19_eps[0]}..{c19_eps[-1]}]",
            "panel_a_16ue": c19_panel_a,
            "seed_dispersion_10seeds": c19_seed_disp,
            "panel_b_4timing": c19_tim_summary,
            "panel_c_generalization_11": c19_gen_summary,
            "dual_boundaries_6comparators_66pairs": boundaries_6comp,
            "panel_d_cpp17_7regimes": {rg: {"Lyap_CPPO_PID": c19_cpp_res[rg]["Lyap_CPPO_PID"], "PredVQ_v9_1_Adapt": c19_cpp_res[rg]["PredVQ_v9_1_Adapt"]} for rg in CPP_V8_REGIMES_7},
            "panel_d_eesm_bler20_variance_decomposition": c19_var_decomp,
            "paired_h2h_predvq_v9_1_vs_lyap_cppo_pid": c19_h2h,
        },
        "rep20": {
            "slice": f"{split_nm}[{r20_eps[0]}..{r20_eps[-1]}]",
            "panel_a_16ue": r20_panel_a,
            "seed_dispersion_10seeds": r20_seed_disp,
            "panel_eesm_python": r20_eesm_summary,
            "panel_d_cpp17_7regimes": {rg: {"Lyap_CPPO_PID": r20_cpp_res[rg]["Lyap_CPPO_PID"], "PredVQ_v9_1_Adapt": r20_cpp_res[rg]["PredVQ_v9_1_Adapt"]} for rg in CPP_V8_REGIMES_7},
            "panel_d_eesm_bler20_variance_decomposition": r20_var_decomp,
            "paired_h2h_predvq_v9_1_vs_lyap_cppo_pid": r20_h2h,
        },
    }

    write_json(details_p, {
        "cert19": {"ind_r_by": c19_ind, "sh_r_by": c19_sh, "gen_raw": c19_gen_raw, "timing_raw": c19_tim_raw, "cpp_ep": c19_cpp_ep},
        "rep20": {"ind_r_by": r20_ind, "sh_r_by": r20_sh, "eesm_raw": r20_eesm_raw, "cpp_ep": r20_cpp_ep},
    })
    write_json(summary_p, summary_doc)
    write_json(receipt_p, {
        "status": "COMPLETED_ONCE",
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "slices": summary_doc["slices"],
        "n_episodes_per_slice": len(c19_eps),
        "allow_cert": allow_cert,
        "protocol_sha256": prot_sha,
        "summary_sha256": sha256_file(summary_p),
    })

    if not smoke_mode:
        lock_targets = (
            REL_EXT_CORE,
            REL_EXT_STUDY,
            REL_CPP_V91_EXT_SRC,
            EXT_WEIGHTS_PATH,
            EXT_DEV64_SUMMARY_PATH,
            EXT_PROTOCOL_PATH,
            EXT_BLIND_DETAILS_PATH,
            EXT_BLIND_SUMMARY_PATH,
            EXT_RECEIPT_PATH,
        )
        lock_files = {p.as_posix(): sha256_file(ROOT / p) for p in lock_targets}
        write_json(lock_p, {
            "version": "v9_1_ext_lyap_cppo_20261209",
            "prior_locks_verified": locks["total_all_prior"],
            "ext_lyap_cppo_locks": len(lock_files),
            "total_locks": locks["total_all_prior"] + len(lock_files),
            "files": lock_files,
        })

    pa19 = c19_panel_a["Lyap_CPPO_PID"]
    pa20 = r20_panel_a["Lyap_CPPO_PID"]
    print(
        f"[EXT LYAP-CPPO-PID {'SMOKE' if smoke_mode else 'BLIND ONE-SHOT'} COMPLETE] wall={summary_doc['wall_seconds']}s | "
        f"CERT19 Lyap={pa19['nom_sla']['mean']*100:.2f}%/{pa19['nom_async']['mean']*100:.2f}% "
        f"(3Str={pa19['stress3_sla']['mean']*100:.2f}%, Tight={pa19['tighten_sla']['mean']*100:.2f}%) | "
        f"REP20 Lyap={pa20['nom_sla']['mean']*100:.2f}%/{pa20['nom_async']['mean']*100:.2f}% "
        f"(3Str={pa20['stress3_sla']['mean']*100:.2f}%, Tight={pa20['tighten_sla']['mean']*100:.2f}%)",
        flush=True,
    )
    return summary_doc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run-smoke", action="store_true")
    ap.add_argument("--train-and-dev", action="store_true")
    ap.add_argument("--freeze-protocol", action="store_true")
    ap.add_argument("--execute-blind-once", action="store_true")
    ap.add_argument("--workers", type=int, default=28)
    args = ap.parse_args()
    if args.dry_run_smoke:
        with tempfile.TemporaryDirectory() as td:
            execute_ext_blind_oneshot(workers=min(args.workers, 8), smoke_dir=Path(td))
            print("EXT_LYAP_CPPO_DRY_RUN_SMOKE_PASS", flush=True)
    elif args.train_and_dev:
        execute_train_and_dev(workers=args.workers, smoke=False)
    elif args.freeze_protocol:
        res = freeze_ext_lyap_cppo_protocol()
        print(json.dumps(res, indent=2))
    elif args.execute_blind_once:
        execute_ext_blind_oneshot(workers=args.workers)
    else:
        ap.error("Specify --dry-run-smoke, --train-and-dev, --freeze-protocol, or --execute-blind-once")


if __name__ == "__main__":
    main()
