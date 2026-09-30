"""E5 probe (D12 design, docs/design/legacy_5g/d12_merge_diversity_design.md): cross-stage chase
combining of GF + GB copies under blockage — smoke first.

Pre-registered (design §1-§5; H1-H3 written BEFORE running):

  MECHANISM (Model A, coherent power sum, conservative):
    In the power-domain SINR-threshold model, chase combining of the GF
    first/retry copy (P_gf cached during the GF stage) with the GB retransmit
    copy (P_gb) is equivalent to re-judging decode with
        SINR_chase = (P_gf + P_gb) / (N + I_gb)
    where I_gb is the same-RB undecoded GB interference at the GB decision
    instant (the interference term used by the production full_sic branch).
    Only ONE hook: when the GB copy alone fails SINR < gamma_th in the
    full_sic SIC loop, try the merged SINR once. GF-stage flows that failed
    without GB eligibility are untouched (paper scheduling semantics kept).

  SCOPING NOTES (probe assumptions, R165 registration pending):
    - Production gb_failure_filter="collision_only" (R68e) means every GB
      candidate is a GF collision failure; their last GF-attempt copy power
      is cached by flow_id (probe-side wrapper only — production untouched).
      chase_scope="any_gf_copy" (default) treats that power as mergeable
      (Model-A power-domain approximation; real LLR combining for corrupted
      collision copies is future work). "sinr_only" is kept as a diagnostic
      scope and is expected to be near-zero under the collision_only filter.
    - GB copy power/interference are read inside the SIC loop (identical
      production RNG stream; the chase branch draws no randomness), so
      paired chase on/off cells share the same flow/channel realizations.
    - Probe patches ONLY the GBEnhancedMCGGFNOMA class (the gb_enhanced
      framework that feeds gb_total). Production code/pkl/models untouched.

  IDENTITY (design §3): 0 dB + chase off must reproduce the R154 baseline
  (artifacts/legacy_5g/logs/perturb_B_blockage.json) bit-for-bit. The probe also offers a copy
  fidelity self-check: the chase-hooked GB implementation with chase off
  must equal production bit-for-bit at 0 dB (guards against copy drift).

  H1 (validity): at 12 dB blockage, heavy scenarios, chase on vs off GB
                 success rate >= 2x (R154: GB 40% -> 11%).
  H2 (no overreach): at 0 dB, chase on vs off GB success-rate change
                 <= |1| pp AND gb_total relative change <= 1%.
  H3 (orthogonality note): not blocking in this probe; single-variable only.

  Grid (--smoke): identity {light,heavy}_beta@0dB (chase off, production),
  then heavy_beta x {0,12}dB x chase {off,on} (paired, hooked impl), plus an
  optional copy-fidelity cell (hooked impl with chase off at 0 dB).
  Grid (--full): 4 scenarios x 5 blockage dB x chase {off,on}; the 0 dB
  chase-off cells double as the identity anchors (bitwise vs R154 baseline).

Outputs: artifacts/legacy_5g/logs/perturb_E5_chase_combining.json. Read-only probe: no production
file is written; all patches are restored in finally blocks.
"""

from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402
from reproduction.core.system_model_v3 import ChannelModel  # noqa: E402
from reproduction import fig67  # noqa: E402
from reproduction.core.mcg_gf_noma_v3 import (  # noqa: E402
    GBEnhancedMCGGFNOMA,
    TransmissionResult,
    _reserved_ctu_capacity,
    _gb_result_latency_slots,
)

L_EXTRA_GRID = [0.0, 3.0, 6.0, 9.0, 12.0]
SCENARIOS = [("light", "beta"), ("light", "poisson"),
             ("heavy", "beta"), ("heavy", "poisson")]
NUM_SUBFRAMES = 300
SEED = 42
ALPHA_GRID = (0.25, 0.5, 0.75, 1.0)

R154_EVIDENCE = ROOT / "artifacts/legacy_5g/logs" / "perturb_B_blockage.json"
OUT_EVIDENCE = ROOT / "artifacts/legacy_5g/logs" / "perturb_E5_chase_combining.json"
OUT_ALPHA_EVIDENCE = ROOT / "artifacts/legacy_5g/logs" / "perturb_E5_chase_alpha_sweep.json"

# ---- probe-side chase accounting (module-level; reset between cells) -------
CHASE_STATS = {"attempts": 0, "cache_hits": 0, "cache_miss": 0,
               "rescued": 0, "scope_excluded": 0}

# production originals captured at import time (restored after every cell)
_ORIG_GB = GBEnhancedMCGGFNOMA._process_gb_retransmission_shared
_ORIG_GF = GBEnhancedMCGGFNOMA._process_gf_transmission
_ORIG_CHASE_TRY = getattr(GBEnhancedMCGGFNOMA, "_e5_chase_try", None)


def patched_path_loss_factory(original, l_extra_db: float):
    def patched(self, distance_km: float) -> float:
        gain = original(self, distance_km)
        return gain * (10 ** (-l_extra_db / 10.0))
    return patched


def _lookup_ctu_power(ctu_assignments, device_id: int):
    for ctu in ctu_assignments.values():
        for dev_id, power in ctu.received_powers:
            if dev_id == device_id:
                return float(power)
    return None


def _make_gf_recorder(original):
    """Wrap _process_gf_transmission to cache each failed flow's LAST-attempt
    GF received power (probe-side mapping flow_id -> (P_gf, reason))."""
    def recorder(self, cg_id, device_flow_pairs, ctu_assignments,
                 current_subframe, current_repetition=1):
        results, success_ids, failed_pairs = original(
            self, cg_id, device_flow_pairs, ctu_assignments,
            current_subframe, current_repetition)
        cache = getattr(self, "_e5_chase_gf_cache", None)
        if cache is None:
            cache = {}
            setattr(self, "_e5_chase_gf_cache", cache)
        for device, flow in failed_pairs:
            power = _lookup_ctu_power(ctu_assignments, device.device_id)
            if power is not None:
                # overwrite -> last attempt wins (final K-repetition copy)
                cache[flow.flow_id] = (power, getattr(flow, "gf_failure_reason", "sinr"))
        return results, success_ids, failed_pairs
    return recorder


def _e5_chase_try(self, flow_id: int, p_gb: float,
                  interference_power: float, chase_scope: str,
                  alpha: float = 1.0):
    """Model-A merged-SINR re-judge (GF copy weighted by alpha, R165 sweep).
    Returns SINR_chase if >= gamma_th else None."""
    cache = getattr(self, "_e5_chase_gf_cache", None)
    entry = None if cache is None else cache.get(flow_id)
    CHASE_STATS["attempts"] += 1
    if entry is None:
        CHASE_STATS["cache_miss"] += 1
        return None
    p_gf, reason = entry
    CHASE_STATS["cache_hits"] += 1
    if chase_scope == "sinr_only" and reason != "sinr":
        CHASE_STATS["scope_excluded"] += 1
        return None
    if p_gf is None or p_gf <= 0.0:
        return None
    merged_power = alpha * p_gf + p_gb
    sinr = merged_power / (self.params.noise_power_mw + interference_power)
    if sinr >= self.params.sinr_threshold_linear:
        CHASE_STATS["rescued"] += 1
        return float(sinr)
    return None


def _make_gb_chase_impl(chase_scope: str, alpha: float = 1.0):
    """Chase-hooked copy of GBEnhancedMCGGFNOMA._process_gb_retransmission_shared.

    Logic is line-for-line the production implementation (reproduction/core/mcg_gf_noma_v3.py
    L629-872) EXCEPT the full_sic failure point, which first asks the probe's
    _e5_chase_try for a merged-SINR rescue before breaking. When chase_scope
    is falsy / no cache exists, behaviour is identical to production (the copy
    fidelity cell at 0 dB asserts this bit-for-bit).
    """
    def chase_impl(self, eligible_pairs, current_subframe, total_reserved_slots,
                   cg_config=None):
        results = []
        success_ids = []
        failed_pairs = []

        cg_ctu_count = (cg_config or {}).get('ctu_count', 0)
        cg_mcg_slots = (cg_config or {}).get('mcg_ctu_slots', 1)
        total_slot_count = (cg_config or {}).get('total_slot_count', 0)
        gb_capacity = _reserved_ctu_capacity(
            self.params, total_reserved_slots, cg_ctu_count, cg_mcg_slots,
            total_slot_count
        )
        batch = eligible_pairs[:gb_capacity]

        num_rbs = self.params.num_rbs
        gb_assignment_mode = getattr(self.params, 'gb_assignment_mode', 'noma_round_robin')
        rb_groups = ({n: [] for n in range(num_rbs)}
                     if gb_assignment_mode != "orthogonal" else {})

        if gb_assignment_mode == "orthogonal":
            for i, (device, flow) in enumerate(batch):
                channel_gain = self.channel_model.generate_channel_gain(1)[0]
                received_power = self.channel_model.calculate_received_power(
                    self.params.transmit_power_mw,
                    device.path_loss_linear,
                    channel_gain
                )
                rb_groups[i] = [(received_power, device, flow)]
        else:
            for i, (device, flow) in enumerate(batch):
                channel_gain = self.channel_model.generate_channel_gain(1)[0]
                received_power = self.channel_model.calculate_received_power(
                    self.params.transmit_power_mw,
                    device.path_loss_linear,
                    channel_gain
                )
                rb_id = i % num_rbs
                rb_groups[rb_id].append((received_power, device, flow))

        sinr_map = {}
        decoded_flow_ids = []
        gb_sic_mode = getattr(self.params, 'gb_sic_mode', 'full_sic')

        for rb_id, group in rb_groups.items():
            sorted_group = sorted(group, key=lambda x: x[0], reverse=True)
            total_power = sum(p for p, _, _ in sorted_group)

            if gb_sic_mode == "collision_strict" and len(sorted_group) > 1:
                continue

            if gb_sic_mode == "limited_sic":
                for idx, (received_power, device, flow) in enumerate(sorted_group):
                    if idx == 0:
                        undecoded_power = total_power - received_power
                        interference_powers = [undecoded_power] if undecoded_power > 0 else []
                        sinr = self.channel_model.calculate_sinr(
                            signal_power=received_power,
                            interference_powers=interference_powers,
                            noise_power=self.params.noise_power_mw
                        )
                        if sinr >= self.params.sinr_threshold_linear:
                            sinr_map[flow.flow_id] = sinr
                            decoded_flow_ids.append(flow.flow_id)
                continue

            if gb_sic_mode == "no_sic":
                for received_power, device, flow in sorted_group:
                    other_power = total_power - received_power
                    interference_powers = [other_power] if other_power > 0 else []
                    sinr = self.channel_model.calculate_sinr(
                        signal_power=received_power,
                        interference_powers=interference_powers,
                        noise_power=self.params.noise_power_mw
                    )
                    if sinr >= self.params.sinr_threshold_linear:
                        sinr_map[flow.flow_id] = sinr
                        decoded_flow_ids.append(flow.flow_id)
                continue

            if gb_sic_mode == "partial_sic":
                sic_factor = float(getattr(self.params, 'gb_sic_cancellation_factor', 0.5))
                decoded_power = 0.0
                for received_power, device, flow in sorted_group:
                    undecoded_power = total_power - decoded_power - received_power
                    residual = (1.0 - sic_factor) * decoded_power
                    interference_powers = ([undecoded_power + residual]
                                          if (undecoded_power + residual) > 0 else [])
                    sinr = self.channel_model.calculate_sinr(
                        signal_power=received_power,
                        interference_powers=interference_powers,
                        noise_power=self.params.noise_power_mw
                    )
                    if sinr >= self.params.sinr_threshold_linear:
                        sinr_map[flow.flow_id] = sinr
                        decoded_flow_ids.append(flow.flow_id)
                        decoded_power += received_power
                    else:
                        break
                continue

            # Default: full_sic (production semantics) + E5 chase hook at the
            # sole SINR-failure point (design §2, Model A).
            decoded_power = 0.0
            for received_power, device, flow in sorted_group:
                undecoded_power = total_power - decoded_power - received_power
                interference_powers = [undecoded_power] if undecoded_power > 0 else []
                sinr = self.channel_model.calculate_sinr(
                    signal_power=received_power,
                    interference_powers=interference_powers,
                    noise_power=self.params.noise_power_mw
                )

                if sinr >= self.params.sinr_threshold_linear:
                    sinr_map[flow.flow_id] = sinr
                    decoded_flow_ids.append(flow.flow_id)
                    decoded_power += received_power
                else:
                    chased = None
                    chase_try = getattr(self, "_e5_chase_try", None)
                    if chase_try is not None:
                        chased = chase_try(flow.flow_id, received_power,
                                           undecoded_power, chase_scope, alpha)
                    if chased is not None:
                        sinr_map[flow.flow_id] = chased
                        decoded_flow_ids.append(flow.flow_id)
                        decoded_power += received_power
                    else:
                        break

        decoded_set = set(decoded_flow_ids)
        for device, flow in batch:
            if flow.flow_id in decoded_set:
                latency = _gb_result_latency_slots(self.params, flow, 1)
                result = TransmissionResult(
                    flow_id=flow.flow_id,
                    device_id=device.device_id,
                    success=True,
                    latency_slots=latency,
                    stage="gb",
                    sinr=sinr_map[flow.flow_id],
                    cg_id=flow.assigned_cg,
                    repetition=1,
                    deadline_satisfied=False,
                    flow_snapshot=flow
                )
                results.append(result)
                success_ids.append(device.device_id)
                flow.is_received_at_bs = True
                flow.gb_success_repetition = 1
            else:
                failed_pairs.append((device, flow))

        failed_pairs.extend(eligible_pairs[gb_capacity:])
        return results, success_ids, failed_pairs
    return chase_impl


def _install_patches(chase_on: bool, hooked_impl: bool, chase_scope: str,
                    alpha: float = 1.0):
    """Install GB-side patches only; path-loss patch is owned by run_cell."""
    if hooked_impl:
        GBEnhancedMCGGFNOMA._process_gb_retransmission_shared = (
            _make_gb_chase_impl(chase_scope, alpha))
    if chase_on:
        GBEnhancedMCGGFNOMA._process_gf_transmission = _make_gf_recorder(_ORIG_GF)
        GBEnhancedMCGGFNOMA._e5_chase_try = _e5_chase_try


def _restore_patches():
    ChannelModel.calculate_path_loss = _ORIG_PL
    GBEnhancedMCGGFNOMA._process_gb_retransmission_shared = _ORIG_GB
    GBEnhancedMCGGFNOMA._process_gf_transmission = _ORIG_GF
    if _ORIG_CHASE_TRY is not None:
        GBEnhancedMCGGFNOMA._e5_chase_try = _ORIG_CHASE_TRY
    elif hasattr(GBEnhancedMCGGFNOMA, "_e5_chase_try"):
        delattr(GBEnhancedMCGGFNOMA, "_e5_chase_try")


def run_cell(scenario: str, distribution: str, l_extra_db: float,
             chase_on: bool, hooked_impl: bool, chase_scope: str,
             alpha: float = 1.0) -> Dict:
    gp.seed_all(SEED)
    for key in CHASE_STATS:
        CHASE_STATS[key] = 0
    ChannelModel.calculate_path_loss = (
        _ORIG_PL if l_extra_db == 0.0
        else patched_path_loss_factory(_ORIG_PL, l_extra_db))
    _install_patches(chase_on, hooked_impl, chase_scope, alpha)
    try:
        sim = fig67.make_sim_from_profile(
            fig67.scenario_devices(scenario),
            NUM_SUBFRAMES, distribution, scenario,
            fig67.paper_t_sub(distribution, scenario),
            "paper_public",
        )
        with contextlib.redirect_stdout(io.StringIO()):
            results = sim.run_5g_side_comparison(
                num_runs=1, success_metric="bs_decoded",
                paired_framework_randomness=True)
        diag = {k: v for k, v in (results.get("diagnostics") or {}).items()
                if isinstance(v, (int, float))}
        gb_attempted = float(diag.get("gb_attempted", 0))
        cell = {
            "gb_total": float(results.get("gb_enhanced_total", 0)),
            "mcg_total": float(results.get("mcg_no_gb_total", 0)),
            "scg_total": float(results.get("scg_total", 0)),
            "flow_total": float(results.get("flow_counts_avg", [0]) and sum(
                results.get("flow_counts", [[0]])[0])),
            "gb_success_rate": (float(diag.get("gb_success", 0)) / gb_attempted
                                if gb_attempted > 0 else None),
            "diag": diag,
            "chase_stats": dict(CHASE_STATS),
        }
        return cell
    finally:
        _restore_patches()
        for key in CHASE_STATS:
            CHASE_STATS[key] = 0


def _bitwise_identical(a: Dict, b: Dict) -> bool:
    if a.get("gb_total") != b.get("gb_total"):
        return False
    if a.get("mcg_total") != b.get("mcg_total"):
        return False
    if a.get("scg_total") != b.get("scg_total"):
        return False
    da, db = a.get("diag", {}), b.get("diag", {})
    return all(da.get(k) == db.get(k) for k in set(da) | set(db))


def main() -> int:
    ap = argparse.ArgumentParser(description="E5 chase-combining probe (D12)")
    ap.add_argument("--smoke", action="store_true",
                    help="minimal smoke grid (identity + heavy_beta chase pair)")
    ap.add_argument("--full", action="store_true",
                    help="full grid: 4 scenarios x 5 dB x chase off/on")
    ap.add_argument("--chase-scope", default="any_gf_copy",
                    choices=["any_gf_copy", "sinr_only"])
    ap.add_argument("--copy-fidelity", action="store_true",
                    help="add 0 dB hooked-impl-vs-production fidelity cell")
    ap.add_argument("--alpha-sweep", action="store_true",
                    help="sweep chase alpha on heavy_beta {0,12} dB (R165)")
    args = ap.parse_args()

    if args.alpha_sweep:
        _CHASE_SCOPE_STATE["scope"] = args.chase_scope
        return run_alpha_sweep()

    r154 = json.loads(R154_EVIDENCE.read_text(encoding="utf-8"))

    # (scenario, distribution, l_extra, chase_on, hooked_impl, tag)
    cells = []
    if args.smoke:
        cells = [
            ("light", "beta", 0.0, False, False, "identity_light_beta_0dB"),
            ("heavy", "beta", 0.0, False, False, "identity_heavy_beta_0dB"),
        ]
        if args.copy_fidelity:
            cells.append(("light", "beta", 0.0, False, True,
                          "fidelity_light_beta_0dB_hooked_off"))
        for l_extra in (0.0, 12.0):
            cells.append(("heavy", "beta", l_extra, False, True,
                          f"paired_heavy_beta_{l_extra:g}dB_off"))
            cells.append(("heavy", "beta", l_extra, True, True,
                          f"paired_heavy_beta_{l_extra:g}dB_on"))
    elif args.full:
        for scenario, distribution in SCENARIOS:
            for l_extra in L_EXTRA_GRID:
                for chase_on in (False, True):
                    cells.append((scenario, distribution, l_extra, chase_on,
                                  True,
                                  f"chase_{'on' if chase_on else 'off'}"))
    else:
        ap.error("specify --smoke or --full")
    # 0 dB chase-off cells are the identity anchors in both grids; for --full
    # they use the hooked impl, so ALSO re-run them on production path to
    # keep the identity check meaningful.
    if args.full:
        id_cells = [(s, d, 0.0, False, False, "identity_0dB_production")
                    for s, d in SCENARIOS]
        cells = id_cells + cells

    t0 = time.time()
    out_cells = {}
    identity = {"passed": True, "checks": []}
    for idx, (scn, dist, l_extra, chase_on, hooked, tag) in enumerate(cells):
        key = f"{scn}_{dist}@{l_extra:g}dB/{tag}"
        cell = run_cell(scn, dist, l_extra, chase_on, hooked, args.chase_scope)
        out_cells[key] = cell
        rate = cell["gb_success_rate"]
        rate_str = "n/a" if rate is None else f"{rate:.4f}"
        print(f"[{idx + 1}/{len(cells)}] {key}: gb {cell['gb_total']:.0f} "
              f"mcg {cell['mcg_total']:.0f} gb_rate={rate_str} "
              f"| chase {cell['chase_stats']}", flush=True)
        if l_extra == 0.0 and not chase_on:
            anchor = r154.get(f"{scn}_{dist}", {}).get("0.0", {})
            bit = _bitwise_identical(cell, anchor)
            identity["checks"].append({
                "cell": key,
                "anchor": f"{scn}_{dist}/0.0",
                "bitwise_identical": bit,
            })
            if not bit:
                identity["passed"] = False

    elapsed = time.time() - t0
    out = {
        "probe": "perturb_e5_chase_combining",
        "design": "docs/design/legacy_5g/d12_merge_diversity_design.md",
        "model": "A_coherent_power_sum",
        "chase_scope": args.chase_scope,
        "grid": {"smoke": args.smoke, "full": args.full},
        "elapsed_s": round(elapsed, 1),
        "identity": identity,
        "cells": out_cells,
    }
    OUT_EVIDENCE.write_text(json.dumps(out, indent=1, default=str),
                            encoding="utf-8")

    # ---- verdicts ---------------------------------------------------------
    print(f"\nidentity: {'PASS' if identity['passed'] else 'FAIL'} "
          f"({len(identity['checks'])} checks vs R154 baseline)", flush=True)
    if args.smoke or args.full:
        off_key = on_key = None
        for k in out_cells:
            if "heavy_beta@12dB/chase_off" in k:
                off_key = k
            if "heavy_beta@12dB/chase_on" in k:
                on_key = k
        if off_key and on_key:
            off_rate = out_cells[off_key]["gb_success_rate"]
            on_rate = out_cells[on_key]["gb_success_rate"]
            if off_rate and on_rate is not None:
                ratio = on_rate / off_rate
                h1_hint = on_rate >= 2.0 * off_rate
                print(f"H1 hint (heavy_beta 12dB GB success rate): "
                      f"off={off_rate:.4f} on={on_rate:.4f} ratio={ratio:.2f} "
                      f"-> {'PASS(>=2x)' if h1_hint else 'FAIL(<2x)'} "
                      f"(final verdict at full E5)", flush=True)
    print(f"evidence -> {OUT_EVIDENCE}", flush=True)
    return 0 if identity["passed"] else 2


def run_alpha_sweep() -> int:
    """R165 alpha sensitivity: heavy_beta, 0/12 dB, chase off vs on per alpha.

    Finds the alpha that keeps the 0 dB overreach within H2 (<= |1| pp on the
    GB success rate) while maximising the 12 dB rescue ratio (H1 direction).
    """
    r154 = json.loads(R154_EVIDENCE.read_text(encoding="utf-8"))
    cells = [
        ("heavy", "beta", 0.0, False, True, "off_0dB"),
        ("heavy", "beta", 12.0, False, True, "off_12dB"),
    ]
    for alpha in ALPHA_GRID:
        for l_extra in (0.0, 12.0):
            cells.append(("heavy", "beta", l_extra, True, True,
                          f"on_a{alpha:g}_{l_extra:g}dB"))
    t0 = time.time()
    out_cells = {}
    identity = {"passed": True, "checks": []}
    for idx, (scn, dist, l_extra, chase_on, hooked, tag) in enumerate(cells):
        alpha = 1.0
        if tag.startswith("on_a"):
            alpha = float(tag.split("_a")[1].split("_")[0])
        cell = run_cell(scn, dist, l_extra, chase_on, hooked,
                        args_chase_scope_default(), alpha)
        out_cells[tag] = cell
        rate = cell["gb_success_rate"]
        rate_str = "n/a" if rate is None else f"{rate:.4f}"
        print(f"[{idx + 1}/{len(cells)}] {tag}: gb {cell['gb_total']:.0f} "
              f"mcg {cell['mcg_total']:.0f} gb_rate={rate_str} "
              f"| chase {cell['chase_stats']}", flush=True)
        if l_extra == 0.0 and not chase_on:
            anchor = r154.get(f"{scn}_{dist}", {}).get("0.0", {})
            bit = _bitwise_identical(cell, anchor)
            identity["checks"].append({"cell": tag, "anchor": f"{scn}_{dist}/0.0",
                                       "bitwise_identical": bit})
            if not bit:
                identity["passed"] = False
    off0 = out_cells["off_0dB"]["gb_success_rate"]
    off12 = out_cells["off_12dB"]["gb_success_rate"]
    summary = {}
    candidates = []
    for alpha in ALPHA_GRID:
        on0 = out_cells[f"on_a{alpha:g}_0dB"]["gb_success_rate"]
        on12 = out_cells[f"on_a{alpha:g}_12dB"]["gb_success_rate"]
        pp0 = (on0 - off0) * 100.0
        ratio12 = (on12 / off12) if off12 else None
        summary[f"alpha_{alpha:g}"] = {
            "gb_rate_0dB_off": off0, "gb_rate_0dB_on": on0,
            "pp_delta_0dB": round(pp0, 4),
            "gb_rate_12dB_off": off12, "gb_rate_12dB_on": on12,
            "ratio_12dB": (round(ratio12, 4) if ratio12 is not None else None),
            "rescued_12dB": out_cells[f"on_a{alpha:g}_12dB"]["chase_stats"]["rescued"],
        }
        print(f"alpha={alpha:g}: 0dB pp_delta={pp0:+.2f}pp | 12dB "
              f"on/off={on12:.4f}/{off12:.4f} ratio="
              f"{(ratio12 if ratio12 is not None else 0):.3f}", flush=True)
        if abs(pp0) <= 1.0 and ratio12 is not None:
            candidates.append((alpha, ratio12, -abs(pp0)))
    elapsed = time.time() - t0
    best = max(candidates, key=lambda x: (x[1], x[2])) if candidates else None
    out = {
        "probe": "perturb_e5_chase_combining.alpha_sweep",
        "design": "docs/design/legacy_5g/d12_merge_diversity_design.md",
        "model": "A_coherent_power_sum_weighted",
        "chase_scope": args_chase_scope_default(),
        "alpha_grid": list(ALPHA_GRID),
        "elapsed_s": round(elapsed, 1),
        "identity": identity,
        "summary": summary,
        "recommended_alpha": (best[0] if best else None),
        "cells": out_cells,
    }
    OUT_ALPHA_EVIDENCE.write_text(json.dumps(out, indent=1, default=str),
                                  encoding="utf-8")
    print(f"\nidentity: {'PASS' if identity['passed'] else 'FAIL'} "
          f"({len(identity['checks'])} checks vs R154 baseline)", flush=True)
    if best:
        print(f"recommended alpha = {best[0]:g} "
              f"(12dB ratio {best[1]:.3f}, 0dB |pp|<=1)", flush=True)
    else:
        print("no alpha satisfies 0dB |pp|<=1.0 while rescuing 12dB "
              "-> scope/mechanism adjustment needed", flush=True)
    print(f"evidence -> {OUT_ALPHA_EVIDENCE}", flush=True)
    return 0 if identity["passed"] else 2


_CHASE_SCOPE_STATE = {"scope": "any_gf_copy"}


def args_chase_scope_default() -> str:
    return _CHASE_SCOPE_STATE["scope"]



_ORIG_PL = ChannelModel.calculate_path_loss

if __name__ == "__main__":
    raise SystemExit(main())
