"""D5 mechanism-ceiling probe (roadmap §5.2 D5 / §4.4 / §8.6): period-aware
static MCG configuration under mixed periodic + event traffic.

Pre-registered expectations (roadmap §4.0 discipline - written BEFORE
running; reconcile after):

QUESTION:
  R155 (perturb_c_mixed) showed heavy phi=0.75 losses of -45.3% (beta,
  gb 5409->2958) and -57.7% (poisson, gb 7231->3053) at 300sf/bs_decoded/
  static track, with collision mass the dominant cause (slot-0 periodic
  concentration + GB rescue saturation).  Before spending RL training
  compute (D6-D8), D5 quantifies the mechanism ceiling: how much of the
  R155 loss can a STATIC, structure-aware MCG configuration recover
  while keeping total budget fixed (sum N_CTU_i = 64, Eq.16a)?

MECHANISMS UNDER TEST (three binary levers, 2^3 factorial):
  L1 stagger   : periodic flows transmit at a class-defined MCG slot
                 (ES@slot0->CG idx1, CL@slot1->CG idx2, LA@slot2->CG
                 idx3) instead of ALL at slot 0 (R155 worst case).
                 Same number of RNG draws as baseline => clean paired
                 comparison by construction.
  L2 realloc   : per-CG GF CTU budget redistributed proportionally to
                 the expected per-slot arrival mass (periodic classes +
                 uniform event share), sum preserved = 64.  Applied to
                 the proposed (gb_enhanced) framework only; baselines
                 keep their production static configs.
  L3 partition : within CGs that receive BOTH classes, periodic flows
                 draw CTUs only from a reserved prefix pool sized by
                 that CG's class arrival share; event flows from the
                 rest (inter-class interference eliminated).

EXPECTED CURVE SHAPE / MECHANISM:
  - stagger alone should help modestly (spreads slot-0 pile-up across
    CG2/CG3/CG4 pools, still 16 CTUs each).
  - realloc alone should help most at fixed slot-0 arrivals (moves CTU
    budget to the saturated slot-0 CG).
  - partition alone should help LEAST: with total class demand already
    >= pool at slot 0, isolation cannot create capacity.
  - stagger+realloc (+partition) = the static ceiling: budget matches
    structure, classes isolated.

ADOPTION THRESHOLDS (pre-registered, mirror roadmap §5.2 decision gate):
  recovery = (gb_mech - gb_base) / (gb_phi0 - gb_base) * 100  [%]
  where gb_base = R155 phi=0.75 gb (2958 beta / 3053 poisson),
        gb_phi0 = R155 phi=0   gb (5409 beta / 7231 poisson).
  - "mechanism viable  (mainline D6/D7)": max recovery >= 50% at phi=.75
  - "partial"                       : 20% <= max recovery < 50%
  - "mechanism weak (policy needed)": max recovery < 20%

RNG / CONFIRMATION DISCIPLINE:
  seed_all(42) per (scenario, cell); static track; 300sf; bs_decoded;
  1 run (R155 protocol).  phi=0.75 stagger=0 realloc=0 partition=0 cell
  MUST reproduce artifacts/legacy_5g/logs/perturb_C_mixed.json heavy values EXACTLY
  (identity assert) before mechanism cells are trusted.

Outputs: artifacts/legacy_5g/logs/perturb_D5_period_reservation.json + printed table.
Read-only probe: production code/pkl/models untouched (subclass +
factory monkeypatch inside this script only).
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
import importlib.util
import io
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(os.environ.get("TEMP", "/tmp")) / "mplcache_d5"),
)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402
from reproduction.core import mcg_gf_noma_v3 as mcg  # noqa: E402
from reproduction import fig67  # noqa: E402
from reproduction.core.simulation_v4 import Flow, FLOW_CONFIGS  # noqa: E402
from reproduction.core import simulation_v4  # noqa: E402

# ---- load R155 probe module by file path (extensions/legacy_5g/tools/ is not a package) ----
_pcm_path = tool_path("perturb_c_mixed.py")
_spec = importlib.util.spec_from_file_location("perturb_c_mixed", _pcm_path)
pcm = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(pcm)
MixedFlowGenerator = pcm.MixedFlowGenerator
PERIOD_TO_TYPE = pcm.PERIOD_TO_TYPE

NUM_SUBFRAMES = 300
SEED = 42
PHI = 0.75

# R155 logged baselines (artifacts/legacy_5g/logs/perturb_C_mixed.json) for identity asserts.
R155_GB_PHI0 = {"heavy_beta": 5409, "heavy_poisson": 7231}
R155_GB_BASE = {"heavy_beta": 2958, "heavy_poisson": 3053}

SCENARIO_SF = {"heavy_beta": 300, "heavy_poisson": 300}
# per-slot event share: event flows uniform over slots 0..3
EVENT_SLOT_FRAC = 0.25


class D5MixedFlowGenerator(MixedFlowGenerator):
    """Mixed generator + optional class-staggered periodic slots.

    stagger=False reproduces R155 exactly (all periodic at slot 0).
    stagger=True moves the deterministic periodic arrivals to a
    class-defined MCG slot: ES(period 1)->slot 0, CL(2)->slot 1,
    LA(5)->slot 2 (same RNG draw count as R155 => clean pairing).
    """

    SLOT_BY_PERIOD = {1: 0, 2: 1, 5: 2}

    def __init__(self, *args, stagger: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.stagger = stagger

    @classmethod
    def from_generator(cls, fg, phi: float,
                       stagger: bool = False) -> "D5MixedFlowGenerator":
        gen = super().from_generator(fg, phi)
        gen.stagger = stagger
        return gen

    def _create_periodic_flow(self, device_idx: int, current_subframe: int,
                              period: int):
        flow_type = PERIOD_TO_TYPE[period]
        cfg = FLOW_CONFIGS[flow_type]
        slot_in_subframe = self.SLOT_BY_PERIOD.get(period, 0) if self.stagger else 0
        generation_time = (
            current_subframe * self.params.T_frame + slot_in_subframe
        ) * self.params.slot_duration_ms
        flow = Flow(
            flow_id=self.flow_id_counter,
            device_id=device_idx,
            flow_type=flow_type,
            generation_time=generation_time,
            deadline=cfg.deadline_ms,
            deadline_slots=int(cfg.deadline_ms / self.params.slot_duration_ms),
            hop_count=0,
        )
        self.flow_id_counter += 1
        return flow


class D5ReservedGB(mcg.GBEnhancedMCGGFNOMA):
    """gb_enhanced framework with optional class partition at first access.

    partition cut p for a CG: periodic flows draw from reserved prefix
    [0, p), event flows from [p, ctus_for_cg).  K-repetition rounds keep
    the original CTU (existing_assignments) exactly like the base class.
    """

    def __init__(self, params, channel_model, frame_structure, sic_decoder,
                 n_periodic: int = 0,
                 partition_cuts: dict | None = None):
        super().__init__(params, channel_model, frame_structure, sic_decoder)
        self.n_periodic = int(n_periodic)
        self._cuts = partition_cuts or {}

    def _gf_noma_access(self, cg_id, device_flow_pairs,
                        existing_assignments=None):
        if existing_assignments is not None:
            # K-repetition: keep original CTU allocation (base semantics).
            return super()._gf_noma_access(
                cg_id, device_flow_pairs, existing_assignments)

        # First access - verbatim copy of base class with one change: the
        # random CTU draw is restricted by class when a cut is configured.
        cg_config = self.cg_configs[cg_id]
        num_mcg_slots = cg_config['mcg_ctu_slots']
        total_mcg_slots = sum(c['mcg_ctu_slots'] for c in self.cg_configs)
        default_ctus = round(num_mcg_slots / total_mcg_slots
                             * self.params.total_ctus)
        ctus_for_cg = max(1, int(cg_config.get('ctu_count', default_ctus)))

        ctu_assignments = mcg._build_ctu_pool(self.params, ctus_for_cg,
                                              num_mcg_slots)
        cut = self._cuts.get(cg_id)
        for device, flow in device_flow_pairs:
            is_periodic = device.device_id < self.n_periodic
            if cut is None or cut <= 0 or cut >= ctus_for_cg:
                ctu_id = np.random.randint(0, ctus_for_cg)
            elif is_periodic:
                ctu_id = np.random.randint(0, cut)
            else:
                ctu_id = cut + np.random.randint(0, ctus_for_cg - cut)
            ctu = ctu_assignments[ctu_id]
            ctu.devices.append(device.device_id)
            channel_gain = self.channel_model.generate_channel_gain(1)[0]
            received_power = self.channel_model.calculate_received_power(
                self.params.transmit_power_mw,
                device.path_loss_linear,
                channel_gain,
            )
            ctu.received_powers.append((device.device_id, received_power))
        return ctu_assignments


def _count_periodic_classes(gen) -> dict:
    """Realised per-period device counts from the seeded generator."""
    counts = {1: 0, 2: 0, 5: 0}
    for p in gen._device_periods.values():
        counts[int(p)] += 1
    return counts


def _event_slot_mean(sim, phi: float) -> float:
    """Mean event flows per slot per subframe (uniform over slots 0..3)."""
    return (1.0 - phi) * sim.num_devices / sim.flow_generator.t_sub * EVENT_SLOT_FRAC


def _cg_index_for_slot(slot: int) -> int:
    # assign_cg_to_flow mapping: 0->1, 1->2, 2->3, else->0
    return {0: 1, 1: 2, 2: 3}.get(slot, 0)


def _mechanism_config(sim, stagger: bool, realloc: bool, partition: bool):
    """Compute (partition_cuts, ctu_counts override) from the realised
    periodic device classes of the seeded mixed generator."""
    gen = sim.flow_generator
    n_periodic = len(gen._periodic_set)
    cls = _count_periodic_classes(gen)  # {period: n_devices}
    me = _event_slot_mean(sim, PHI)
    # mean periodic arrivals per subframe per class
    per_class_sf = {p: cls[p] / float(p) for p in (1, 2, 5)}

    if stagger:
        # ES@slot0 -> cg idx1, CL@slot1 -> cg idx2, LA@slot2 -> cg idx3
        # demand dict keyed by SLOT-IN-SUBFRAME, then mapped to the CG that
        # serves that slot (assign_cg_to_flow: 0->1, 1->2, 2->3, else->0).
        demand_by_slot = {
            0: per_class_sf[1] + me,                 # slot0: ES + event
            1: per_class_sf[2] + me,                 # slot1: CL + event
            2: per_class_sf[5] + me,                 # slot2: LA + event
            3: me,                                   # slot3: event only
        }
        cg_of_slot = {0: 1, 1: 2, 2: 3, 3: 0}
        demand_by_cg = {cg_of_slot[s]: d for s, d in demand_by_slot.items()}
        periodic_demand_by_cg = {
            1: per_class_sf[1], 2: per_class_sf[2], 3: per_class_sf[5],
        }
    else:
        # all periodic at slot 0 -> cg idx1
        periodic_sf = sum(per_class_sf.values())
        demand_by_cg = {
            1: periodic_sf + me,                     # slot0 cg
            0: me, 2: me, 3: me,
        }
        periodic_demand_by_cg = {1: periodic_sf}

    ctu_counts = None
    if realloc:
        total = sum(demand_by_cg.values())
        raw = {i: max(1.0, 64.0 * d / total) for i, d in demand_by_cg.items()}
        ctu_counts = {i: int(round(v)) for i, v in raw.items()}
        drift = 64 - sum(ctu_counts.values())
        # push drift onto the largest share to keep sum == 64
        ctu_counts[max(ctu_counts, key=lambda i: raw[i])] += drift
        ctu_counts = {i: max(1, v) for i, v in ctu_counts.items()}

    cuts = None
    if partition:
        cuts = {}
        for cg_i, pd in periodic_demand_by_cg.items():
            base_ctu = ctu_counts.get(cg_i) if ctu_counts else None
            if base_ctu is None:
                cfg0 = sim.params  # placeholder; read below via framework
                base_ctu = 16  # shared-mode default per CG
            share = pd / (pd + me)
            cut = int(round(base_ctu * share))
            cut = max(1, min(base_ctu - 1, cut))
            cuts[cg_i] = cut
    return cuts, ctu_counts, n_periodic


def build_factory(partition_cuts, ctu_counts, n_periodic):
    """Patch simulation_v4.create_mcg_frameworks so only gb_enhanced gets
    the mechanism; baseline frameworks stay untouched."""
    base_factory = mcg.create_mcg_frameworks

    def factory(params, channel_model, frame_structure, sic_decoder):
        fr = base_factory(params, channel_model, frame_structure, sic_decoder)
        gb = fr['gb_enhanced']
        new_gb = D5ReservedGB(
            params, channel_model, frame_structure, sic_decoder,
            n_periodic=n_periodic, partition_cuts=partition_cuts)
        # identical default config, then optional budget reallocation
        new_gb.cg_configs = [
            dict(c) for c in gb.cg_configs
        ]
        if ctu_counts:
            for cfg_d in new_gb.cg_configs:
                cg_i = cfg_d['cg_id']
                if cg_i in ctu_counts:
                    cfg_d['ctu_count'] = ctu_counts[cg_i]
        fr['gb_enhanced'] = new_gb
        return fr

    return factory


def run_cell(scenario: str, distribution: str, sf: int,
             stagger: bool, realloc: bool, partition: bool) -> dict:
    gp.seed_all(SEED)
    sim = fig67.make_sim_from_profile(
        fig67.scenario_devices(scenario), sf, distribution, scenario,
        fig67.paper_t_sub(distribution, scenario), "paper_public",
    )
    gen = D5MixedFlowGenerator.from_generator(
        sim.flow_generator, PHI, stagger=stagger)
    sim.flow_generator = gen
    cuts, ctu_counts, n_periodic = _mechanism_config(
        sim, stagger, realloc, partition)
    original_factory = simulation_v4.create_mcg_frameworks
    simulation_v4.create_mcg_frameworks = build_factory(
        cuts, ctu_counts, n_periodic)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            results = sim.run_5g_side_comparison(
                num_runs=1, success_metric="bs_decoded",
                paired_framework_randomness=True)
    finally:
        simulation_v4.create_mcg_frameworks = original_factory
    dg = results.get("diagnostics") or {}
    return {
        "gb_total": float(results.get("gb_enhanced_total", 0)),
        "mcg_total": float(results.get("mcg_no_gb_total", 0)),
        "scg_total": float(results.get("scg_total", 0)),
        "diag": {k: v for k, v in dg.items()
                 if isinstance(v, (int, float))},
        "cuts": cuts,
        "ctu_counts": ctu_counts,
        "n_periodic": n_periodic,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="run single scenario, 40 sf, baseline only")
    ap.add_argument("--sf", type=int, default=NUM_SUBFRAMES)
    args = ap.parse_args()

    if args.smoke:
        cells = [{"stagger": False, "realloc": False, "partition": False}]
        scenarios = [("heavy", "beta")]
        sf = 40
    else:
        cells = [
            {"stagger": s, "realloc": r, "partition": p}
            for s in (False, True)
            for r in (False, True)
            for p in (False, True)
        ]
        scenarios = [("heavy", "beta"), ("heavy", "poisson")]
        sf = args.sf

    out = {"protocol": {"sf": sf, "phi": PHI, "seed": SEED,
                        "metric": "bs_decoded",
                        "r155_loss_basis": R155_GB_PHI0},
           "cells": {}}
    for scenario, distribution in scenarios:
        key = f"{scenario}_{distribution}"
        out["cells"][key] = {}
        phi0 = R155_GB_PHI0[key]
        base = R155_GB_BASE[key]
        for cell in cells:
            tag = "".join(("S" if cell["stagger"] else "s",
                           "R" if cell["realloc"] else "r",
                           "P" if cell["partition"] else "p"))
            t0 = time.time()
            res = run_cell(scenario, distribution, sf,
                           cell["stagger"], cell["realloc"], cell["partition"])
            dt = time.time() - t0
            gb = res["gb_total"]
            entry = dict(cell)
            entry.update({k: res[k] for k in ("gb_total", "mcg_total",
                                              "scg_total", "diag",
                                              "cuts", "ctu_counts",
                                              "n_periodic")})
            if sf == 300:
                entry["identity_assert"] = (gb == base)
                recovery = (gb - base) / max(1e-9, phi0 - base) * 100.0
                entry["recovery_pct"] = recovery
            entry["wall_s"] = round(dt, 1)
            out["cells"][key][tag] = entry
            flag = ""
            if sf == 300 and tag == "srp":
                flag = ("IDENTITY-OK" if gb == base
                        else "IDENTITY-FAIL expected=%d" % base)
            elif "recovery_pct" in entry:
                flag = f"rec={entry['recovery_pct']:.1f}%"
            print(f"{key} {tag}: gb={gb:.0f} mcg={res['mcg_total']:.0f} "
                  f"coll={res['diag'].get('gf_collision_failed', 0)} "
                  f"sinr={res['diag'].get('gf_sinr_failed', 0)} "
                  f"[{flag}] {dt:.0f}s", flush=True)
    # summary rows (full factorial, 300 sf)
    if not args.smoke and sf == NUM_SUBFRAMES:
        print("\n=== D5 recovery summary (heavy, phi=0.75, 300sf) ===")
        for scenario, distribution in scenarios:
            key = f"{scenario}_{distribution}"
            base = R155_GB_BASE[key]
            phi0 = R155_GB_PHI0[key]
            loss = phi0 - base
            print(f"--- {key}: phi0={phi0} base={base} loss={loss} ---")
            for cell in cells:
                tag = "".join(("S" if cell["stagger"] else "s",
                               "R" if cell["realloc"] else "r",
                               "P" if cell["partition"] else "p"))
                gb = out["cells"][key][tag]["gb_total"]
                rec = (gb - base) / loss * 100.0
                out["cells"][key][tag]["recovery_pct"] = rec
                print(f"  {tag}: gb={gb:.0f}  recovery={rec:+.1f}%")

    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_D5_period_reservation.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"\nevidence -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

