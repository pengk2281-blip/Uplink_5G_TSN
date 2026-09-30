"""Perturbation C (roadmap §4.4): periodic + event-triggered mixed traffic.

Pre-registered expectations (roadmap §4.0 discipline — written BEFORE
running; reconcile after):

MECHANISM (expected):
  TSN's typical load is deterministic periodic traffic (1/2/5 ms
  cycles, per flow class). The paper's MCG frame structure and CMA-PPO
  policy were designed/trained for aperiodic event traffic only.
  Mixing in periodic flows creates:
  (a) STRUCTURED arrival patterns: periodic flows land on the same
      slot_in_subframe every period (deterministic), concentrating
      CTU contention in specific slots/CGs instead of spreading it;
  (b) the static MCG config (fixed N_CTU/N_s/N_r per CG) cannot track
      the periodic structure -> collision hot spots at period
      boundaries;
  (c) for the agent track, observations were never trained on the
      mixed pattern (but this probe runs STATIC track first to
      isolate the mechanism from policy adaptation).

TRAFFIC MODEL (fixed before running, corrected after smoke test):
  - BUDGET-CONSERVING MIX: production total arrivals over T sf ≈
    M*T/T_sub (Poisson mean w=M/T_sub per sf; Beta integrates to M
    per T_sub). Periodic devices each contribute T/period flows, so
    the periodic device count is n_periodic = round(phi * M *
    avg_period / T_sub) with avg_period = 0.3*1+0.6*2+0.1*5 = 2.0.
    (First smoke draft used n_periodic = phi*M devices -> ~100x
    offered-load explosion, caught by smoke: 152,974 GF failures at
    phi=0.5 on light/50sf. Corrected to budget-preserving split.)
  - Periods drawn once per device from {1, 2, 5} subframes
    (p = 0.3/0.6/0.1, matching ES/CL/LA class mix), always at
    slot_in_subframe=0 (contention concentration worst case), fixed
    flow type matching the period class (1ms->ES, 2ms->CL, 5ms->LA).
  - Event devices: production Beta/Poisson generation scaled by
    (1-phi) so total arrivals stay ~constant across phi.
  - phi=0 cell must reproduce the production static baseline exactly
    (same seed) — paired-by-construction control.

EXPECTED CURVE SHAPE:
  - e2e/degraded success grows monotonically with phi; periodic-slot
    collision concentration should hit CG1 (slot 0) hardest;
  - gb_gain (GB vs MCG) may RISE with phi (more collisions = more GB
    rescue) while absolute success falls — the "MCG misconfiguration"
    story requires absolute success to fall faster than the pure
    load-equivalent baseline would predict.

ADOPTION THRESHOLDS (pre-registered):
  - "mismatch confirmed": gb_total (or e2e success) drops >= 15%
    relative at phi >= 0.5 vs phi=0;
  - "weak": 5-15%;
  - "no-signal": < 5%.

RNG/CONFIRMATION DISCIPLINE:
  seed_all(42) per (scenario, phi) cell; static track; 300sf;
  bs_decoded metric; production code untouched (subclass probe).
  phi=0 identity check against the unmodified generator.

Outputs: artifacts/legacy_5g/logs/perturb_C_mixed.json + printed table.
"""

from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402
from reproduction import fig67  # noqa: E402
from reproduction.core.simulation_v4 import (Flow, FlowGenerator, FlowType,  # noqa: E402
                           FLOW_CONFIGS)
from reproduction.core.system_model_v3 import SystemParameters  # noqa: E402

PHI_GRID = [0.0, 0.25, 0.50, 0.75]
SCENARIOS = [("light", "beta"), ("light", "poisson"),
             ("heavy", "beta"), ("heavy", "poisson")]
NUM_SUBFRAMES = 300
SEED = 42

PERIOD_TO_TYPE = {1: FlowType.EMERGENCY_STOP,
                  2: FlowType.CLOSED_LOOP,
                  5: FlowType.LEVEL_ALARM}


class MixedFlowGenerator(FlowGenerator):
    """Periodic + event mix at constant total budget.

    Periodic devices: fixed set (first n_periodic), period in subframes
    drawn once (deterministic under the cell seed), slot 0, flow type
    matched to period class. Event devices: production Beta/Poisson
    pattern scaled by (1 - phi).
    """

    def __init__(self, *args, phi: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.phi = phi
        self._periodic_set: set[int] = set()
        self._device_periods: dict[int, int] = {}
        if phi > 0:
            # Deterministic split: first n devices are periodic.
            n_periodic = int(round(self.num_devices * phi))
            self._periodic_set = set(range(n_periodic))
            # Draw periods once — fixed draw count, deterministic under seed.
            periods = np.random.choice([1, 2, 5], size=n_periodic,
                                       p=[0.3, 0.6, 0.1])
            self._device_periods = {i: int(p) for i, p in zip(range(n_periodic), periods)}

    @classmethod
    def from_generator(cls, fg: "FlowGenerator", phi: float) -> "MixedFlowGenerator":
        """Build from an EXISTING generator: reuse its devices (positions
        already drawn from the seeded stream) instead of re-drawing."""
        mixed = cls.__new__(cls)
        mixed.params = fg.params
        mixed.channel_model = fg.channel_model
        mixed.num_devices = fg.num_devices
        mixed.distribution = fg.distribution
        mixed.t_sub = fg.t_sub
        mixed.flow_id_counter = fg.flow_id_counter
        mixed.devices = fg.devices          # same objects, no re-draw
        mixed.phi = phi
        mixed._periodic_set = set()
        mixed._device_periods = {}
        if phi > 0:
            # Budget-conserving count: n_periodic * T/avg_period ≈
            # phi * M * T/T_sub  =>  n_periodic = phi*M*avg_period/T_sub
            avg_period = 2.0  # 0.3*1 + 0.6*2 + 0.1*5
            n_periodic = int(round(phi * mixed.num_devices * avg_period
                                   / mixed.t_sub))
            mixed._periodic_set = set(range(n_periodic))
            periods = np.random.choice([1, 2, 5], size=n_periodic,
                                       p=[0.3, 0.6, 0.1])
            mixed._device_periods = {i: int(p)
                                     for i, p in zip(range(n_periodic), periods)}
        return mixed

    def generate_flows(self, current_subframe: int, total_subframes: int):
        flows = []
        # --- periodic flows (deterministic) ---
        if self._periodic_set:
            for idx in sorted(self._periodic_set):
                period = self._device_periods[idx]
                if current_subframe % period == 0:
                    device = self.devices[idx]
                    flows.append((device, self._create_periodic_flow(
                        idx, current_subframe, period)))
        # --- event flows: production pattern scaled by (1-phi) ---
        event_gen = (self._generate_beta_flows(current_subframe, total_subframes)
                     if self.distribution == "beta"
                     else self._generate_poisson_flows(current_subframe))
        n_event = int(round(len(event_gen) * (1.0 - self.phi)))
        if n_event < len(event_gen):
            event_gen = event_gen[:n_event]
        # drop periodic devices if they appear in the event draw
        event_gen = [(d, f) for (d, f) in event_gen
                     if f.device_id not in self._periodic_set]
        flows.extend(event_gen)
        return flows

    def _create_periodic_flow(self, device_idx: int, current_subframe: int,
                              period: int):
        flow_type = PERIOD_TO_TYPE[period]
        cfg = FLOW_CONFIGS[flow_type]
        generation_time = (current_subframe * self.params.T_frame + 0) * self.params.slot_duration_ms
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


def build_mixed_sim(sim, phi: float) -> None:
    """Replace the sim's flow generator with the mixed generator,
    reusing the existing devices (positions from the seeded stream)."""
    sim.flow_generator = MixedFlowGenerator.from_generator(
        sim.flow_generator, phi)


def main() -> int:
    out = {}
    for scenario, distribution in SCENARIOS:
        key = f"{scenario}_{distribution}"
        out[key] = {}
        for phi in PHI_GRID:
            gp.seed_all(SEED)
            sim = fig67.make_sim_from_profile(
                fig67.scenario_devices(scenario),
                NUM_SUBFRAMES, distribution, scenario,
                fig67.paper_t_sub(distribution, scenario),
                "paper_public",
            )
            if phi > 0:
                build_mixed_sim(sim, phi)
            with contextlib.redirect_stdout(io.StringIO()):
                results = sim.run_5g_side_comparison(
                    num_runs=1, success_metric="bs_decoded",
                    paired_framework_randomness=True)
            dg = results.get("diagnostics") or {}
            cell = {
                "gb_total": float(results.get("gb_enhanced_total", 0)),
                "mcg_total": float(results.get("mcg_no_gb_total", 0)),
                "scg_total": float(results.get("scg_total", 0)),
                "diag": {k: v for k, v in dg.items()
                         if isinstance(v, (int, float))},
            }
            out[key][str(phi)] = cell
            print(f"{key} @ phi={phi:.2f}: gb {cell['gb_total']:.0f} "
                  f"mcg {cell['mcg_total']:.0f} | "
                  f"coll {cell['diag'].get('gf_collision_failed', 0)} "
                  f"sinr {cell['diag'].get('gf_sinr_failed', 0)}",
                  flush=True)
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_C_mixed.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"\nevidence -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
