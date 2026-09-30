"""R170 load-conserving + phase-controlled mixed generator probe (TCCN G1/G2).

Status: 2026-09-03 stage-A first evidence round (docs/design/legacy_5g/TCCN_positive_contribution_standard.md
G1/G2, red-team Q1/Q2).

Problem being closed (reviewer audit of R155 = extensions/legacy_5g/tools/perturb_c_mixed.py):
  1. LOAD DRIFT (Jensen): the mixed generator budgets periodic devices as
     n_periodic = round(phi*M*avg_period/T_sub) with avg_period = E[p] = 2.0,
     while a periodic device's realised mean arrival rate is E[1/p] = 0.62
     (p in {1,2,5} w.p. {0.3,0.6,0.1}).  Realised offered load at heavy:
       legacy phi=0.75 -> 75 devices * 0.62 + 12.5 events ~= 59/sf (+18% vs 50)
       legacy phi=1.0  -> 100 * 0.62 = 62/sf (+24%)
     so "constant across phi" does not hold.
  2. PHASE CONFOUND: every periodic flow is generated at slot_in_subframe=0
     (worst-case CG-index-1 concentration), which the D5/D7 stagger mechanism
     then undoes -- a circular story.  Random-phase / jitter controls are
     missing from the C1 "structure-blind mismatch" claim (45-58% loss).

This probe makes both axes explicit and measurable without touching any
production code (subclass + importlib reuse, identical to R157-R168):

  load_mode
    r155_legacy      n_periodic = round(phi*M*avg_period/T_sub)   (R155 exact)
    budget_constant  n_periodic = round(phi*lambda0/E[1/p]) with lambda0=M/T_sub
                     -> EXPECTED total arrival = lambda0 per sf at every phi
  phase_mode (periodic slot_in_subframe, always < mcg_ctu_slots = 4)
    slot0_r155        all periodic flows at slot 0 (R155 / D5 stagger=False)
    stagger           class slots ES/CL/LA -> 0/1/2 (D5 stagger=True)
    random_per_device one uniform slot offset per device (dedicated phase RNG)
    balance_class     deterministic per-CLASS balanced phase (R182c):
                      devices of each period class are round-robined by
                      in-class rank (slot = rank_in_class mod K), so every
                      class is balanced across all K slots for ANY
                      device-index ordering, no RNG
    balance4          deterministic per-device round-robin phase
                      (device_idx mod mcg_ctu_slots): every period class is
                      spread across all K slots, no RNG, per-device phase
                      constant across periods (R182 mechanism probe)
    jitter            uniform slot re-drawn per transmission (phase RNG)
    balance4          EXTENDED (R182): deterministic per-device round-robin
                      phase (device_idx mod mcg_ctu_slots); no RNG / no grant /
                      no per-CG realloc -- validated through the e2e gate, not
                      through this probe's default grid
    balance_class     EXTENDED (R182c): per-class in-class-rank round-robin;
                      constructively balanced for any device ordering, no
                      RNG / no grant / no per-CG realloc -- run via the
                      R182c gate tool
    balance_dual      EXTENDED (R182e): dual-balanced constructive phase --
                      per-class in-class-rank round-robin with the residual
                      (n_c mod K) devices of each class placed by a least-
                      loaded-slot greedy: per-class per-slot deviation <= 1
                      AND total per-slot deviation <= 1 hold SIMULTANEOUSLY
                      for any device ordering, no RNG -- run via the R182e
                      gate tool
    balance4_cover    EXTENDED (R183): ABP partial-execution coverage --
                      only the stagger_cover fraction of periodic devices
                      actually receive the balance4 phase (the rest stay on
                      aligned slot 0), no budgets -- run via the R183 gate
    balance_dual_cover EXTENDED (R183): DBP partial-execution coverage --
                      same coverage semantics on the dual-balanced phase
                      (Table V.2 deployable rule), no budgets -- run via
                      the R183 gate
    stagger_cover     EXTENDED (R181): coverage-probe mode, run via the R181
                      gate tool

Design note (clean pairing): phase draws use a DEDICATED np.random.RandomState
that is never the traffic (np.random) stream.  Periodic arrival COUNT per sf
depends only on (periods, current_subframe % period), i.e. is phase-mode
independent.  Hence, within one (scenario, phi, load_mode) block the four
phase-mode cells differ ONLY in where periodic flows land inside the subframe;
their event streams are bit-identical.

Identity anchors (hard asserts in main()):
  (a) phi=0 cells reproduce the production static cell (heavy gb 5409 beta /
      7231 poisson @ 300 sf), every load/phase mode;
  (b) legacy/slot0_r155 @ phi=0.75 reproduces artifacts/legacy_5g/logs/perturb_C_mixed.json
      (2958 beta / 3053 poisson);
  (c) audit offered-load totals equal the sim flow_counts of the same cell.

Evidence: artifacts/legacy_5g/logs/perturb_load_phase_control.json.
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
    str(Path(os.environ.get("TEMP", "/tmp")) / "mplcache_lpc"),
)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402
from reproduction.core import simulation_v4  # noqa: E402
from reproduction import fig67  # noqa: E402
from reproduction.core.simulation_v4 import Flow, FLOW_CONFIGS  # noqa: E402

# ---- load R155/R157 probe modules by file path (extensions/legacy_5g/tools/ is not a package) ----
def _load_probe(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_pcm = _load_probe("perturb_c_mixed_probe", "perturb_c_mixed.py")
_d5 = _load_probe("perturb_d5_probe", "perturb_d5_period_reservation.py")

MixedFlowGenerator = _pcm.MixedFlowGenerator
PERIOD_TO_TYPE = _pcm.PERIOD_TO_TYPE
D5MixedFlowGenerator = _d5.D5MixedFlowGenerator

PERIODS = [1, 2, 5]
PERIOD_PROBS = {1: 0.3, 2: 0.6, 5: 0.1}
AVG_PERIOD = 2.0      # E[p] = 0.3*1 + 0.6*2 + 0.1*5   (R155 comment value)
E_INV_PERIOD = 0.62   # E[1/p] = 0.3/1 + 0.6/2 + 0.1/5 (true mean rate/device)


def _residue_class_order(periods: "np.ndarray", k: int) -> "np.ndarray":
    """R182c ordering probe: permute which device index owns each period so
    that each period class is packed onto as few mod-k residues as possible
    (the adversarial numbering for the index-mod rule of balance4).  The
    period MULTISET is preserved exactly, so phase-independent arrival counts
    and audit totals are unchanged; only the device-index <-> class pairing
    changes.  fill_seq visits residue pools in ascending residue order, so a
    class's indices live in contiguous leading segments of the fewest pools.
    """
    n = int(periods.size)
    counts = {p: int((periods == p).sum()) for p in PERIODS}
    fill_seq = []
    for r in range(k):
        fill_seq.extend(range(r, n, k))
    assert len(fill_seq) == n
    ordered = []
    for p in sorted(PERIODS, key=lambda x: -counts[x]):
        ordered.extend([p] * counts[p])
    out = np.empty(n, dtype=int)
    for i, p in zip(fill_seq, ordered):
        out[i] = p
    return out


def _dual_balanced_slots(periods: "np.ndarray", k: int,
                         universe: "list[int] | None" = None,
                         class_order: str = "asc") -> "np.ndarray":
    """R182e dual-balanced constructive phase (DBP) over a period vector.

    Per-class in-class-rank round-robin keeps every class balanced across
    the k slots (each class c holds ceil/floor(n_c/k) devices in every
    slot); the mod-k rule cannot additionally bound the TOTAL in general,
    because each class's residual (n_c mod k) devices land on one cyclic
    interval.  DBP removes that residual degree of freedom: a class of size
    n_c = q_c*k + r_c fills every slot q_c times with its first q_c*k ranks
    and places its last r_c devices on r_c DISTINCT slots chosen by a
    least-loaded greedy (ties -> smallest slot index) over the whole
    population.

    Guarantees (deterministic, no RNG, computable from the class census in
    O(P*k + N)):
      F1  per-slot totals hold ceil/floor(N/k) devices for ANY device-index
          <-> class pairing (greedy induction: after every class the loads
          differ by <= 1, and their sum is sum_c (n_c mod k));
      F2  every class holds ceil/floor(n_c/k) devices in every slot
          (full rounds fill all k slots q_c times; residuals are on r_c
          distinct slots by construction).
    balance_class attains F2 alone (totals may deviate up to k-1); the
    index-mod rule attains F1 alone (class mix only in expectation); DBP
    attains both bounds with the same zero-signalling / no-RNG property.

    R184 (K-generalisation): universe (default = the PERIODS constant) lets
    callers verify the F1/F2 guarantees over arbitrary period universes
    (e.g. {1,2}, {2,5,11}, {1,2,5,11,20}), and class_order ("asc"/"desc")
    sweeps the class-processing order of the greedy.  Both parameters only
    change the deterministic tie-breaking of WHICH balanced table is built;
    the F1/F2 guarantee holds for any universe and any class order (the
    greedy induction is order-independent), and the defaults reproduce the
    R182e table bitwise.
    """
    n = int(periods.size)
    out = np.empty(n, dtype=int)
    if n == 0:
        return out
    if universe is None:
        universe = PERIODS
    order = list(universe)
    if class_order == "desc":
        order = list(reversed(order))
    counts = {p: int((periods == p).sum()) for p in order}
    loads = [0] * k
    extra = {}
    # Fixed class order (ascending period): the table is a deterministic
    # function of the census, so any membership change yields a new balanced
    # table and both the pre- and post-recompute phases satisfy F1 and F2.
    for p in order:
        n_c = counts.get(p, 0)
        _q, r_c = divmod(n_c, k)
        if r_c == 0:
            extra[p] = ()
            continue
        chosen = sorted(range(k), key=lambda s: (loads[s], s))[:r_c]
        extra[p] = tuple(chosen)
        for s in chosen:
            loads[s] += 1
    rank = {p: 0 for p in order}
    for i in range(n):
        p = int(periods[i])
        n_c = counts[p]
        q_c, r_c = divmod(n_c, k)
        r = rank[p]
        rank[p] = r + 1
        if r < q_c * k:
            out[i] = int(r % k)
        else:
            out[i] = int(extra[p][r - q_c * k])
    return out


def dbp_index_from_counts(counts: dict, k: int,
                          universe: "list[int] | None" = None,
                          class_order: str = "asc") -> tuple:
    """R185: O(P*K) census index for ON-DEMAND DBP slot evaluation.

    DBP's per-device slot is a function of (class, in-class rank) plus the
    least-loaded residual choices of Section III-F.  The residual choices of
    every class depend only on the per-class census (classes are processed in
    a fixed order and the greedy reads only the cumulative loads), so the
    whole "table" reduces to an index of P entries -- each class stores its
    full-round count q_c = n_c // k and its residual slot tuple (length
    r_c = n_c mod k).  A membership change therefore updates O(P*K) index
    entries (recompute the residual choices from the changed counts) instead
    of rewriting an O(N) device table; each device's slot is then evaluated
    in O(1) on demand from its (class, rank).

    Returns (order, idx) where order is the class processing order and
    idx[p] = (q_c, extra) with extra = the residual slot tuple (() when
    r_c = 0).  The defaults reproduce the R182e/R184 index: universe default
    = PERIODS, class_order = "asc" (same tie-breaking as _dual_balanced_slots).
    """
    if universe is None:
        universe = PERIODS
    order = list(universe)
    if class_order == "desc":
        order = list(reversed(order))
    loads = [0] * k
    idx = {}
    for p in order:
        n_c = counts.get(p, 0)
        q_c, r_c = divmod(int(n_c), k)
        if r_c == 0:
            idx[p] = (q_c, ())
            continue
        chosen = tuple(sorted(range(k), key=lambda s: (loads[s], s))[:r_c])
        for s in chosen:
            loads[s] += 1
        idx[p] = (q_c, chosen)
    return order, idx


def dbp_slot_of(p: int, rank: int, k: int, idx: dict) -> int:
    """R185: O(1) on-demand DBP slot for one device (class p, in-class rank).

    rank < q_c*k  -> full round: slot = rank mod k; otherwise the device is
    one of the class's r_c residual devices and takes its precomputed
    least-loaded slot from the index.  Matches _dual_balanced_slots bitwise.
    """
    q_c, extra = idx[int(p)]
    if rank < q_c * k:
        return int(rank % k)
    return int(extra[int(rank) - q_c * k])

LOAD_MODES = ("r155_legacy", "budget_constant")
# R170 official audit grid (4 modes): artifacts/legacy_5g/logs/perturb_load_phase_control.json
# anchors on exactly this set (18 cells).  balance4 (R182 arrival-balance
# mechanism probe) and stagger_cover (R181 coverage probe) are EXTENDED modes
# and must NOT enter this grid -- gates call LoadPhaseFlowGenerator.
#from_generator with an explicit phase_mode instead, so the R170 bitwise
# anchors stay stable under re-runs.
PHASE_MODES = ("slot0_r155", "stagger", "random_per_device", "jitter")
EXTENDED_PHASE_MODES = {"balance4": "R182", "stagger_cover": "R181",
                        "balance_class": "R182c",
                        "balance_dual": "R182e",
                        "balance4_cover": "R183",
                        "balance_dual_cover": "R183"}

NUM_SUBFRAMES = 300
SEED = 42
SCENARIOS = [("heavy", "beta"), ("heavy", "poisson")]

# R155 logged anchors (artifacts/legacy_5g/logs/perturb_C_mixed.json, 300 sf, static, bs_decoded).
R155_GB_PHI0 = {"heavy_beta": 5409, "heavy_poisson": 7231}
R155_GB_PHI075 = {"heavy_beta": 2958, "heavy_poisson": 3053}


def n_periodic_legacy(phi: float, num_devices: int, t_sub: int) -> int:
    """R155 formula: round(phi*M*avg_period/T_sub), avg_period = E[p] = 2.0."""
    return int(round(phi * num_devices * AVG_PERIOD / float(t_sub)))


def n_periodic_budget(phi: float, num_devices: int, t_sub: int) -> int:
    """Load-conserving formula: round(phi*lambda0/E[1/p]), lambda0 = M/T_sub.

    A periodic device contributes E[1/p] = 0.62 flows/sf on average, so this
    count makes the EXPECTED periodic rate phi*lambda0 and total rate
    phi*lambda0 + (1-phi)*lambda0 = lambda0 at every phi (up to rounding)."""
    lambda0 = num_devices / float(t_sub)
    return int(round(phi * lambda0 / E_INV_PERIOD))


class LoadPhaseFlowGenerator(D5MixedFlowGenerator):
    """Mixed generator with explicit load_mode + phase_mode (R170).

    Construction mirrors MixedFlowGenerator.from_generator attribute-for-
    attribute (same devices, same RNG consumption order); only n_periodic is
    parametrised and periodic slot placement is controlled by phase_mode.
    Phase draws come from a dedicated RandomState and never touch the
    traffic np.random stream.
    """

    def __init__(self, *args, load_mode: str = "r155_legacy",
                 phase_mode: str = "slot0_r155", phase_seed: int = SEED,
                 stagger_cover: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.load_mode = load_mode
        self.phase_mode = phase_mode
        self.phase_seed = int(phase_seed)
        self.stagger_cover = float(stagger_cover)

    @classmethod
    def from_generator(cls, fg, phi: float, load_mode: str = "r155_legacy",
                       phase_mode: str = "slot0_r155",
                       phase_seed: int = SEED,
                       stagger_cover: float = 1.0,
                       order_mode: str = "random"
                       ) -> "LoadPhaseFlowGenerator":
        """Build from an existing generator, reusing devices/positions.

        order_mode (R182c EXTENDED probes only): "random" keeps the native
        draw order (historical cells unchanged); "grouped" sorts the period
        vector (period-class-contiguous device numbering); "residue" packs
        each class onto as few mod-k residues as possible (adversarial for
        the balance4 index-mod rule).  All modes preserve the period
        multiset, hence conservation/identity are unchanged."""
        mixed = cls.__new__(cls)
        mixed.params = fg.params
        mixed.channel_model = fg.channel_model
        mixed.num_devices = fg.num_devices
        mixed.distribution = fg.distribution
        mixed.t_sub = fg.t_sub
        mixed.flow_id_counter = fg.flow_id_counter
        mixed.devices = fg.devices  # same objects, no re-draw
        mixed.phi = float(phi)
        mixed.load_mode = load_mode
        mixed.phase_mode = phase_mode
        mixed.stagger = (phase_mode == "stagger")  # D5-compatible flag
        mixed.phase_seed = int(phase_seed)
        mixed.stagger_cover = float(stagger_cover)
        mixed._phase_rng = np.random.RandomState(int(phase_seed))
        mixed._cover_rng = np.random.RandomState(
            (int(phase_seed) * 1000003) % (2 ** 31))
        mixed._cover_u = {}
        mixed._periodic_set = set()
        mixed._device_periods = {}
        mixed._device_slots = {}
        n_periodic = 0
        if phi > 0:
            if load_mode == "r155_legacy":
                n_periodic = n_periodic_legacy(phi, fg.num_devices, fg.t_sub)
            else:
                n_periodic = n_periodic_budget(phi, fg.num_devices, fg.t_sub)
            n_periodic = max(0, min(int(n_periodic), fg.num_devices))
            mixed._periodic_set = set(range(n_periodic))
            # One period draw per device from the TRAFFIC stream (same order
            # as R155/R157), deterministic under the cell seed.
            periods = np.random.choice(
                PERIODS, size=n_periodic,
                p=[PERIOD_PROBS[p] for p in PERIODS])
            # R182c ordering probes: same period MULTISET, different pairing
            # of periods to device indices.  Ordering never touches the
            # traffic stream; per-sf arrival counts depend only on the
            # multiset, so audit totals and identity checks are unchanged.
            if order_mode == "grouped":
                periods = np.sort(periods)
            elif order_mode == "residue":
                periods = _residue_class_order(periods, int(
                    fg.params.mcg_ctu_slots))
            mixed._device_periods = {
                i: int(p) for i, p in zip(range(n_periodic), periods)}
            if phase_mode == "random_per_device":
                for i in range(n_periodic):
                    mixed._device_slots[i] = int(
                        mixed._phase_rng.randint(0, fg.params.mcg_ctu_slots))
            elif phase_mode in ("balance4", "balance_class",
                                "balance_dual",
                                "balance4_cover", "balance_dual_cover"):
                if phase_mode in ("balance4", "balance4_cover"):
                    # R182 ABP: deterministic round-robin across the K phase
                    # slots -- same per-device phase in every period, no RNG.
                    # Total per-slot device counts are balanced by the mod-K
                    # identity for ANY numbering (each residue holds
                    # ceil/floor(N/K) devices); the per-CLASS mix is balanced
                    # in expectation when classes are i.i.d. over the index.
                    # balance4_cover (R183) must use the SAME mod-K table as
                    # balance4 (coverage only decides who executes it), not
                    # the dual-balanced table.
                    for i in range(n_periodic):
                        mixed._device_slots[i] = int(
                            i % fg.params.mcg_ctu_slots)
                elif phase_mode == "balance_class":
                    # Per-class in-class-rank round-robin (R182c): count
                    # devices of each period class in index order and assign
                    # slot = rank_in_class mod K.  Every class is balanced
                    # across the K slots for ANY device-index <-> period
                    # pairing (no i.i.d.-over-index assumption), with the
                    # same per-device phase in every period and no RNG.
                    class_rank: dict = {}
                    for i in range(n_periodic):
                        p = mixed._device_periods[i]
                        r = class_rank.get(p, 0)
                        class_rank[p] = r + 1
                        mixed._device_slots[i] = int(
                            r % fg.params.mcg_ctu_slots)
                else:
                    # R182e dual-balanced constructive phase (DBP):
                    # per-class round-robin with the residual devices of each
                    # class placed by the least-loaded greedy (helper above),
                    # so per-class per-slot deviation <= 1 AND total per-slot
                    # deviation <= 1 hold simultaneously -- any numbering,
                    # no RNG, no grants, no per-CG budgets.  Covers the
                    # balance_dual and balance_dual_cover modes (R183 uses
                    # the same table; coverage only decides who executes it).
                    slots = _dual_balanced_slots(
                        periods, int(fg.params.mcg_ctu_slots))
                    for i in range(n_periodic):
                        mixed._device_slots[i] = int(slots[i])
                if phase_mode in ("balance4_cover", "balance_dual_cover"):
                    # R183 partial-execution coverage: a periodic device
                    # executes the balanced phase only if its dedicated
                    # coverage draw u_i < stagger_cover; otherwise it stays
                    # on the aligned slot 0.  Same nested monotone subsets
                    # as R181 (same seed -> same u_i), so coverage 1.0 ==
                    # the full balance mode and coverage 0 == aligned base.
                    for i in range(n_periodic):
                        mixed._cover_u[i] = float(mixed._cover_rng.random())
            elif phase_mode == "stagger_cover":
                # Deterministic per-device coverage draw (dedicated RNG so
                # random_per_device / jitter streams are untouched).  Same
                # (seed, phi, population) -> same u_i -> nested subsets as
                # the coverage threshold moves, monotone in stagger_cover.
                for i in range(n_periodic):
                    mixed._cover_u[i] = float(mixed._cover_rng.random())
        mixed._n_periodic = int(n_periodic)
        return mixed

    def _create_periodic_flow(self, device_idx: int, current_subframe: int,
                              period: int) -> Flow:
        """Periodic flow with phase_mode-dependent slot_in_subframe.

        The flow is emitted iff current_subframe % period == 0 (base
        generate_flows), so arrival COUNT is phase-independent; only the
        slot (hence CG) changes between phase modes.
        """
        if self.phase_mode == "stagger":
            slot = int(self.SLOT_BY_PERIOD.get(period, 0))
        elif self.phase_mode in ("balance4", "balance_class",
                                 "balance_dual",
                                 "balance4_cover", "balance_dual_cover"):
            if (self.phase_mode in ("balance4_cover", "balance_dual_cover")
                    and self._cover_u.get(device_idx, 0.0)
                    >= self.stagger_cover):
                slot = 0
            else:
                slot = int(self._device_slots.get(device_idx, 0))
        elif self.phase_mode == "stagger_cover":
            if self._cover_u.get(device_idx, 0.0) < self.stagger_cover:
                slot = int(self.SLOT_BY_PERIOD.get(period, 0))
            else:
                slot = 0
        elif self.phase_mode == "random_per_device":
            slot = int(self._device_slots.get(device_idx, 0))
        elif self.phase_mode == "jitter":
            slot = int(self._phase_rng.randint(0, self.params.mcg_ctu_slots))
        else:  # slot0_r155 (and unknown fallback: keep R155 semantics)
            slot = 0
        flow_type = PERIOD_TO_TYPE[period]
        cfg = FLOW_CONFIGS[flow_type]
        generation_time = (
            current_subframe * self.params.T_frame + slot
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


def audit_generator(gen, sf_total: int) -> dict:
    """Replay generate_flows over sf_total subframes and count arrivals.

    Snapshots and restores both np.random and the generator's dedicated
    phase RNG, so the caller can afterwards run the simulator and obtain a
    bit-identical offered stream (verified via flow_counts parity)."""
    np_state = np.random.get_state()
    phase_state = None
    if getattr(gen, "_phase_rng", None) is not None:
        phase_state = gen._phase_rng.get_state()
    gen.reset()
    periodic_total = 0
    event_total = 0
    by_slot = {s: 0 for s in range(gen.params.T_frame)}
    per_sf = []
    for sf in range(sf_total):
        flows = gen.generate_flows(sf, sf_total)
        n_per = 0
        for _dev, fl in flows:
            slot = int(fl.generation_time / gen.params.slot_duration_ms) \
                % gen.params.T_frame
            if fl.device_id in gen._periodic_set:
                n_per += 1
                by_slot[slot] += 1
            else:
                event_total += 1
                by_slot[slot] += 1
        periodic_total += n_per
        per_sf.append(len(flows))
    np.random.set_state(np_state)
    if phase_state is not None:
        gen._phase_rng.set_state(phase_state)
    arr = np.asarray(per_sf, dtype=float)
    total = int(periodic_total + event_total)
    return {
        "sf_total": int(sf_total),
        "periodic_total": int(periodic_total),
        "event_total": int(event_total),
        "total": total,
        "mean_per_sf": float(arr.mean()) if sf_total else 0.0,
        "std_per_sf": float(arr.std(ddof=1)) if sf_total > 1 else 0.0,
        "sem_per_sf": float(arr.std(ddof=1) / np.sqrt(sf_total))
        if sf_total > 1 else 0.0,
        "by_slot": {str(s): int(v) for s, v in by_slot.items()},
        "periodic_mean_per_sf": float(periodic_total / max(1, sf_total)),
        "event_mean_per_sf": float(event_total / max(1, sf_total)),
    }


def build_sim(scenario: str, distribution: str, sf: int, seed: int = SEED):
    gp.seed_all(seed)
    return fig67.make_sim_from_profile(
        fig67.scenario_devices(scenario), sf, distribution, scenario,
        fig67.paper_t_sub(distribution, scenario), "paper_public")


def run_cell(scenario: str, distribution: str, sf: int, phi: float,
             load_mode: str, phase_mode: str,
             seed: int = SEED, realloc: bool = False,
             partition: bool = False) -> dict:
    """Static-track cell: audit + 4-framework comparison.

    Optional static mechanism levers (R157/D5 semantics, gb_enhanced only):
    realloc  redistributes per-CG GF CTU budget to realised demand (sum=64);
    partition reserves a per-CG prefix pool for periodic classes.  The
    stagger lever is expressed by phase_mode == "stagger" (class slots), as
    in D5.  Baselines mcg_no_gb/scg are never patched."""
    key = f"{scenario}_{distribution}"
    sim = build_sim(scenario, distribution, sf, seed=seed)
    gen = LoadPhaseFlowGenerator.from_generator(
        sim.flow_generator, phi, load_mode=load_mode,
        phase_mode=phase_mode, phase_seed=seed)
    sim.flow_generator = gen
    audit = audit_generator(gen, sf)
    original_factory = simulation_v4.create_mcg_frameworks
    cuts = ctu_counts = None
    try:
        if realloc or partition:
            cuts, ctu_counts, _np = _d5._mechanism_config(
                sim, stagger=(phase_mode == "stagger"),
                realloc=realloc, partition=partition)
            simulation_v4.create_mcg_frameworks = _d5.build_factory(
                cuts, ctu_counts, int(len(gen._periodic_set)))
        with contextlib.redirect_stdout(io.StringIO()):
            results = sim.run_5g_side_comparison(
                num_runs=1, success_metric="bs_decoded",
                paired_framework_randomness=True)
    finally:
        simulation_v4.create_mcg_frameworks = original_factory
    dg = results.get("diagnostics") or {}
    flow_lists = results.get("flow_counts") or []
    sim_offered = int(sum(flow_lists[0])) if flow_lists else None
    gb = float(results.get("gb_enhanced_total", 0))
    mcg = float(results.get("mcg_no_gb_total", 0))
    scg = float(results.get("scg_total", 0))
    cell = {
        "scenario": key,
        "distribution": distribution,
        "phi": float(phi),
        "load_mode": load_mode,
        "phase_mode": phase_mode,
        "seed": seed,
        "n_periodic": int(getattr(gen, "_n_periodic", 0)),
        "audit": audit,
        "audit_matches_sim_offered": (audit["total"] == sim_offered),
        "sim_offered": sim_offered,
        "gb_total": gb,
        "mcg_total": mcg,
        "scg_total": scg,
        "success_rate_pct": (100.0 * gb / audit["total"])
        if audit["total"] else None,
        "diag": {k: v for k, v in dg.items()
                 if isinstance(v, (int, float))},
    }
    if key in R155_GB_PHI0 and abs(phi) < 1e-9:
        cell["identity_phi0"] = (gb == float(R155_GB_PHI0[key]))
        cell["identity_phi0_expected"] = R155_GB_PHI0[key]
    if (key in R155_GB_PHI075 and load_mode == "r155_legacy"
            and phase_mode == "slot0_r155"
            and abs(phi - 0.75) < 1e-9):
        cell["identity_r155_phi075"] = (
            gb == float(R155_GB_PHI075[key]))
        cell["identity_r155_phi075_expected"] = R155_GB_PHI075[key]
    if realloc or partition:
        cell["levers"] = {"stagger": phase_mode == "stagger",
                          "realloc": bool(realloc),
                          "partition": bool(partition)}
        if cuts:
            cell["partition_cuts"] = {str(k): int(v)
                                      for k, v in cuts.items()}
        if ctu_counts:
            cell["ctu_counts"] = {str(k): int(v)
                                  for k, v in ctu_counts.items()}
    return cell


def conservation_sweep(scenarios, sf: int, seed: int = SEED) -> dict:
    """Audit-only offered-load sweep: phi grid x load modes (no simulator)."""
    out = {}
    for scenario, distribution in scenarios:
        key = f"{scenario}_{distribution}"
        rows = {}
        baseline = None
        for load_mode in LOAD_MODES:
            for phi in (0.0, 0.25, 0.5, 0.75, 1.0):
                sim = build_sim(scenario, distribution, sf, seed=seed)
                gen = LoadPhaseFlowGenerator.from_generator(
                    sim.flow_generator, phi, load_mode=load_mode,
                    phase_mode="slot0_r155", phase_seed=seed)
                audit = audit_generator(gen, sf)
                if baseline is None:
                    baseline = audit["total"]
                row_key = f"{load_mode}|phi={phi:g}"
                rows[row_key] = {
                    "load_mode": load_mode,
                    "phi": phi,
                    "audit": audit,
                    "dev_vs_phi0_pct": (
                        100.0 * (audit["total"] - baseline) / baseline),
                    "target_total": int(baseline),
                }
        out[key] = rows
    return out


def multi_seed_conservation(scenarios, sf: int,
                            seeds=(SEED, 43, 44)) -> dict:
    """Per-seed realised offered load for the budget_constant generator.

    Single-seed dev from phi=0 is bounded by the finite period sample
    (sd(sigma 1/p over n draws) ~ sqrt(n*Var(1/p))), i.e. ~+/-2%/seed at
    heavy.  This section averages the same audit across seeds to show the
    expected-level conservation claimed by the closed-form n formula."""
    out = {}
    for scenario, distribution in scenarios:
        key = f"{scenario}_{distribution}"
        rows = {}
        for phi in (0.25, 0.5, 0.75, 1.0):
            devs = []
            totals = []
            for seed in seeds:
                sim = build_sim(scenario, distribution, sf, seed=seed)
                gen = LoadPhaseFlowGenerator.from_generator(
                    sim.flow_generator, phi, load_mode="budget_constant",
                    phase_mode="slot0_r155", phase_seed=seed)
                audit = audit_generator(gen, sf)
                sim0 = build_sim(scenario, distribution, sf, seed=seed)
                gen0 = LoadPhaseFlowGenerator.from_generator(
                    sim0.flow_generator, 0.0, load_mode="budget_constant",
                    phase_mode="slot0_r155", phase_seed=seed)
                audit0 = audit_generator(gen0, sf)
                totals.append(audit["total"])
                devs.append(100.0 * (audit["total"] - audit0["total"])
                            / audit0["total"])
            devs = np.asarray(devs, dtype=float)
            rows[f"phi={phi:g}"] = {
                "seed_totals": [int(t) for t in totals],
                "seed_dev_pct": [round(float(x), 3) for x in devs],
                "mean_dev_pct": round(float(devs.mean()), 3),
                "sd_dev_pct": round(float(devs.std(ddof=1)), 3),
                "ci95_halfwidth_pct": round(
                    float(1.96 * devs.std(ddof=1) / np.sqrt(len(devs))), 3),
            }
        out[key] = rows
    return out


def print_table(sim_cells: list) -> None:
    print("\n=== R170 sim cells (static levers-off, bs_decoded) ===")
    hdr = (f"{'scenario':<14} {'phi':<4} {'load':<15} {'phase':<18} "
           f"{'n':<4} {'offered':>7} {'per_sf':>6} {'gb':>5} {'gb%':>6} "
           f"{'id':<4}")
    print(hdr)
    for c in sim_cells:
        ok_flags = []
        if "identity_phi0" in c:
            ok_flags.append("A" if c["identity_phi0"] else "A!!")
        if "identity_r155_phi075" in c:
            ok_flags.append("B" if c["identity_r155_phi075"] else "B!!")
        if not c["audit_matches_sim_offered"]:
            ok_flags.append("offMismatch")
        print(
            f"{c['scenario']:<14} {c['phi']:<4} {c['load_mode']:<15} "
            f"{c['phase_mode']:<18} {c['n_periodic']:<4} "
            f"{c['audit']['total']:>7} "
            f"{c['audit']['mean_per_sf']:>6.2f} "
            f"{c['gb_total']:>5.0f} "
            f"{(c['success_rate_pct'] or 0):>6.2f} "
            f"{'/'.join(ok_flags) if ok_flags else '-':<4}", flush=True)


def build_sim_cells(args) -> list:
    cells = []
    scenarios = (SCENARIOS if not args.scenario
                 else [(args.scenario, args.distribution)])
    phis = [p for p in (0.0, 0.75, 1.0) if p >= args.phi_min]
    for scenario, distribution in scenarios:
        for phi in phis:
            if abs(phi) < 1e-9:
                # phi=0 is identical for every load/phase mode: one cell.
                cells.append((scenario, distribution, 0.0,
                              "r155_legacy", "slot0_r155"))
                continue
            for load_mode in LOAD_MODES:
                if args.fast and load_mode == "budget_constant" \
                        and phi > 0.75:
                    continue
                for phase_mode in PHASE_MODES:
                    if args.fast and phase_mode in ("stagger", "jitter") \
                            and (load_mode == "r155_legacy"
                                 or phi > 0.75):
                        continue
                    cells.append((scenario, distribution, phi,
                                  load_mode, phase_mode))
    return cells


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sf", type=int, default=NUM_SUBFRAMES)
    ap.add_argument("--fast", action="store_true",
                    help="subset: heavy_beta + legacy phases for smoke")
    ap.add_argument("--scenario", default="",
                    choices=("", "heavy", "light"))
    ap.add_argument("--distribution", default="",
                    choices=("", "beta", "poisson"))
    ap.add_argument("--phi-min", type=float, default=0.0)
    ap.add_argument("--no-conservation-sweep", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    out = {
        "protocol": {
            "probe": "R170 perturb_load_phase_control",
            "sf": args.sf, "seed": SEED, "metric": "bs_decoded",
            "load_modes": list(LOAD_MODES),
            "phase_modes": list(PHASE_MODES),
            "e_inv_period": E_INV_PERIOD,
            "avg_period_legacy_basis": AVG_PERIOD,
            "n_formula_legacy": "round(phi*M*avg_period/T_sub), avg=2.0",
            "n_formula_budget": "round(phi*M/(T_sub*E[1/p])), E[1/p]=0.62",
            "anchors": {
                "r155_phi0": R155_GB_PHI0,
                "r155_phi075_legacy_slot0": R155_GB_PHI075,
            },
        },
        "cells": [],
        "conservation_sweep": None,
    }
    cells = build_sim_cells(args)
    for scenario, distribution, phi, load_mode, phase_mode in cells:
        t0 = time.time()
        cell = run_cell(scenario, distribution, args.sf, phi,
                        load_mode, phase_mode, seed=SEED)
        cell["wall_s"] = round(time.time() - t0, 1)
        out["cells"].append(cell)
        print(f"cell {scenario}_{distribution} phi={phi:g} "
              f"{load_mode}/{phase_mode}: gb={cell['gb_total']:.0f} "
              f"offered={cell['audit']['total']} "
              f"per_sf={cell['audit']['mean_per_sf']:.2f} "
              f"[{cell['wall_s']}s]", flush=True)
    if not args.no_conservation_sweep:
        sweep_scenarios = [s for s in SCENARIOS
                           if not args.scenario or s[0] == args.scenario]
        out["conservation_sweep"] = conservation_sweep(
            sweep_scenarios, args.sf, seed=SEED)
        out["conservation_multiseed_budget"] = multi_seed_conservation(
            sweep_scenarios, args.sf, seeds=(SEED, 43, 44))
        for key, rows in out["conservation_multiseed_budget"].items():
            print(f"multiseed {key}:", flush=True)
            for phi_key, r in rows.items():
                print(f"  {phi_key}: mean_dev={r['mean_dev_pct']:+.2f}% "
                      f"sd={r['sd_dev_pct']:.2f} "
                      f"95CI=+/-{r['ci95_halfwidth_pct']:.2f} "
                      f"seeds={r['seed_dev_pct']}", flush=True)
    print_table(out["cells"])
    print(f"\nR170 total wall {time.time() - t_all:.0f}s")

    # hard identity asserts (exit code 2 on failure keeps the evidence JSON)
    ok = True
    for c in out["cells"]:
        if "identity_phi0" in c and not c["identity_phi0"]:
            ok = False
            print(f"IDENTITY-FAIL(A) {c['scenario']} phi0 "
                  f"gb={c['gb_total']:.0f} expected "
                  f"{c['identity_phi0_expected']}", flush=True)
        if "identity_r155_phi075" in c and not c["identity_r155_phi075"]:
            ok = False
            print(f"IDENTITY-FAIL(B) {c['scenario']} r155 phi0.75 "
                  f"gb={c['gb_total']:.0f} expected "
                  f"{c['identity_r155_phi075_expected']}", flush=True)
        if not c["audit_matches_sim_offered"]:
            ok = False
            print(f"AUDIT-OFFER-MISMATCH {c['scenario']} "
                  f"phi={c['phi']:g} {c['load_mode']}/{c['phase_mode']} "
                  f"audit={c['audit']['total']} "
                  f"sim={c['sim_offered']}", flush=True)
    out["identity_all_pass"] = bool(ok)

    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_load_phase_control.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"\nevidence -> {out_path} (identity_all_pass={ok})", flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())

