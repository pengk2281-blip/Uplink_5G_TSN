"""Continuous version of the fixed-phase, two-vehicle radio/TSN replay.

Only the most recent successful generation can affect the existing history
rules. A branch keeps its own live HARQ, gate, release, and observation state
until that entire state again equals the original path at the same slot.
"""

from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import math

import numpy as np

from tools import agv_loaded_radio_replay as old
from tools import check_agv_processing_retry as radio


service = radio.cal.service
CARS = old.CARS
SLOT = radio.D0
PERIOD = radio.PERIOD
START = (old.PHASE, old.PHASE + old.OFFSET)
GAINS = (0, 14)
PHASE_CYCLE = tuple(old.phase_actions()[g] for g in old.EVAL_GENS)


def slots_for(ngen):
    return ngen * (PERIOD // SLOT) + 64


def _uniform(encoded):
    # For these known ASCII coordinates this is exactly the frozen compact
    # JSON encoding in keyed_uniform, including its midpoint conversion.
    digest = hashlib.sha256(encoded).digest()
    return (int.from_bytes(digest[:8], "big") + 0.5) / 2**64


def _innovation(prefix):
    def normal(component):
        radius = _uniform(prefix + component + b',"box_muller_radius"]')
        angle = _uniform(prefix + component + b',"box_muller_angle"]')
        return math.sqrt(-2.0 * math.log(radius)) * math.cos(2.0 * math.pi * angle)

    return (1.0 / math.sqrt(2.0)) * complex(normal(b',"real"'), normal(b',"imag"'))


@dataclass
class Tape:
    seed: int
    slots: int
    sinr: dict
    channel: np.ndarray
    means: dict
    draw_prefix: tuple

    def prefix(self, slots):
        """Share the exact exogenous prefix of a longer tape, without copying it."""
        if not 0 < slots <= self.slots:
            raise ValueError("Requested prefix lies outside this tape")
        return Tape(self.seed, slots, {gain: a[:, :slots] for gain, a in self.sinr.items()},
                    self.channel[:, :slots], self.means, self.draw_prefix)

    def decoder(self, car, slot, attempt_index):
        return _uniform(self.draw_prefix[car] + str(slot).encode()
                        + b',"decoder",' + str(attempt_index).encode() + b']')

    def measured(self, car, slot, gain):
        """Previously measured SRS at an explicit slot; caller enforces visibility."""
        if not 0 <= slot < self.slots:
            raise ValueError("SRS slot is outside the tape")
        average = self.means[gain][car]
        variance = 1 / (average * 10 ** .9)
        error = math.sqrt(variance) * service.keyed_unit_complex_normal(
            service.NS, self.seed, car, "measurement", slot)
        scale = 1 / math.sqrt(1 + variance)
        return average * abs(scale * (complex(self.channel[car, slot]) + error)) ** 2


def make_world(seed, slots):
    """Extend the same keyed channel realization; both gains share innovations."""
    rho = service.correlation(3., 28., SLOT / 1e6)
    innovation_scale = math.sqrt(1 - rho * rho)
    bandwidth = service.allocated_bandwidth_hz(60, 120)
    power = 23 + 10 * math.log10(bandwidth / 100e6)
    noise = service.receiver_noise_dbm(bandwidth, -174., 7.)
    means = {gain: [] for gain in GAINS}
    sinr = {gain: np.empty((2, slots)) for gain in GAINS}
    channel = np.empty((2, slots), dtype=np.complex128)
    prefixes = tuple(f'["{service.NS}",{seed},{car},'.encode() for car in range(2))
    for car in range(2):
        for index in range(1000):
            x, y = (50 * (service.keyed_uniform(service.NS, seed, car, coord, index) - .5)
                    for coord in ("x", "y"))
            distance = math.hypot(x, y)
            if distance >= 1:
                break
        else:
            raise ValueError("No valid cell placement for this tape")
        loss = max(service.inf_dl_nlos_path_loss_db(distance, 28.),
                   33 + 25.5 * math.log10(distance) + 20 * math.log10(28))
        shadow = 7.2 * service.keyed_standard_normal(service.NS, seed, car, "shadow")
        h = service.keyed_unit_complex_normal(service.NS, seed, car, "initial")
        prefix = prefixes[car] + b'"innovation",'
        strength = np.empty(slots)
        for slot in range(slots):
            if slot:
                h = rho * h + innovation_scale * _innovation(prefix + str(slot).encode())
            channel[car, slot] = h
            strength[slot] = abs(h) ** 2
        for gain in GAINS:
            average = 10 ** ((power + gain - loss - shadow - noise) / 10)
            means[gain].append(average)
            sinr[gain][car] = average * strength
    for values in (channel, *sinr.values()):
        values.setflags(write=False)
    return Tape(seed, slots, sinr, channel, means, prefixes)


@dataclass(frozen=True)
class Traffic:
    ngen: int
    ready: tuple
    due: tuple
    sizes: tuple
    ordinary_flows: tuple


@lru_cache(maxsize=4)
def _traffic(ngen):
    if ngen % 4:
        raise ValueError("A whole number of 20-ms telemetry periods is required")
    example = old.make_blocks()
    flows = tuple(tuple(frame.flow for frame in example["A", g].frames[1:]) for g in range(4))
    sizes = tuple(1 + len(group) for group in flows)
    ready, due = [], []
    for gen in range(ngen):
        for start in START:
            born = start + gen * PERIOD
            ready.append((born + SLOT - 1) // SLOT)
            deadline = born + radio.cal.FAST_DUE
            if flows[gen % 4]:
                deadline = max(deadline, start + (gen // 4 + 1) * radio.cal.ORD_PERIOD)
            due.append(deadline)
    return Traffic(ngen, tuple(ready), tuple(due), sizes, flows)


@dataclass
class State:
    # Block ID is 2 * generation + car. Its order is exactly release order.
    next_new: int = 0
    retries: dict = field(default_factory=dict)
    pending: list = field(default_factory=list)
    in_gate: list = field(default_factory=list)
    last: list = field(default_factory=lambda: [-1, -1])
    free: int = 0
    deferred: int = -1

    def copy(self):
        return State(self.next_new, self.retries.copy(), self.pending.copy(),
                     self.in_gate.copy(), self.last.copy(), self.free, self.deferred)


class Segment:
    """Completed-frame accounting on one side of a single decision."""

    def __init__(self):
        self.grants = self.retries = 0
        self.fast = {}
        self.ordinary = set()
        self.log = None

    def delivery(self, car, gen, end, timely):
        self.fast[car, gen] = end
        self.ordinary.update((car, gen // 4, flow) for flow in timely)


class Run:
    def __init__(self, tape, gain, traffic, policy, eval_range, trace, audit):
        self.tape = tape
        self.gain = gain
        self.traffic = traffic
        self.policy = policy
        self.eval_range = eval_range
        self.grants = self.retries = 0
        self.fast_ns = np.full((2, traffic.ngen), -1, dtype=np.int64)
        self.ordinary = np.zeros((2, traffic.ngen // 4, 10), dtype=bool)
        self.forks = []
        self.log = [] if trace else None
        self.snapshots = {} if audit else None

    def delivery(self, car, gen, end, timely):
        self.fast_ns[car, gen] = end
        for flow in timely:
            self.ordinary[car, gen // 4, flow - 1] = True


def _advance(state, slot, run, outputs):
    cutoff = slot * SLOT
    traffic = run.traffic
    while state.pending and radio.publish(state.pending[0][0]) < cutoff:
        sent, key, attempt, ok, combined = state.pending.pop(0)
        if not ok:
            if attempt < 5 and traffic.due[key] > cutoff:
                state.retries[key] = (attempt, combined)
            continue
        gen, car = divmod(key, 2)
        times = radio.frame_times(sent, state.free, traffic.sizes[gen % 4])
        state.free = times[-1] + radio.cal.OLD["GAP"]
        state.in_gate.append((times[0], key))
        ordinary_due = START[car] + (gen // 4 + 1) * radio.cal.ORD_PERIOD
        timely = (flow for flow, end in zip(traffic.ordinary_flows[gen % 4], times[1:])
                  if end <= ordinary_due)
        outputs.delivery(car, gen, times[0], timely)
    while state.in_gate and state.in_gate[0][0] < cutoff:
        _, key = state.in_gate.pop(0)
        gen, car = divmod(key, 2)
        state.last[car] = max(state.last[car], gen)
    # Old gate departure coordinates before the current cutoff no longer
    # distinguish futures. All subsequent admissions occur at or after it.
    if state.free <= cutoff:
        state.free = 0
    if state.retries:
        for key in [key for key in state.retries if traffic.due[key] <= cutoff]:
            del state.retries[key]
    limit = len(traffic.due)
    while state.next_new < limit and traffic.due[state.next_new] <= cutoff:
        state.next_new += 1


def _public(state, gen):
    # At a fork, the fresh B[g] is still the first unissued block and A[g]
    # has one known NACK. Neither vehicle can have completed g or later.
    assert max(state.last) < gen
    confirmed = tuple(state.last)
    possible = list(confirmed)
    outstanding = []
    for _, key in state.in_gate:
        past, car = divmod(key, 2)
        if past < gen:
            possible[car] = max(possible[car], past)
    for sent, key, _, _, _ in state.pending:
        past, car = divmod(key, 2)
        if past < gen:
            possible[car] = max(possible[car], past)
            outstanding.append(sent)
    return confirmed, tuple(possible), tuple(outstanding)


def _action(run, gen, confirmed, possible):
    policy = run.policy
    if policy in CARS:
        return policy
    if policy == "inflight" and possible[0] != possible[1]:
        return "A" if possible[0] < possible[1] else "B"
    if policy in ("receipt", "inflight") and confirmed[0] != confirmed[1]:
        return "A" if confirmed[0] < confirmed[1] else "B"
    return PHASE_CYCLE[(gen - 8) % len(PHASE_CYCLE)]


def _serve(state, slot, run, outputs, *, record_forks=False, force=None):
    traffic = run.traffic
    ready = (state.next_new < len(traffic.ready) and traffic.ready[state.next_new] <= slot)
    key = -1
    if state.deferred >= 0:
        if state.deferred in state.retries or (ready and state.next_new == state.deferred):
            key = state.deferred
        state.deferred = -1
    if key < 0 and ready:
        key = state.next_new
        gen, car = divmod(key, 2)
        previous = state.retries.get(key - 1)
        if car == 1 and gen in run.eval_range and previous is not None and previous[0] == 1:
            confirmed, possible, outstanding = _public(state, gen)
            choice = force if force is not None else _action(run, gen, confirmed, possible)
            if record_forks:
                # Grant identity and attempt are public. The CRC of any row
                # still in pending is deliberately excluded from the record.
                pending_crc = [(s, CARS[k % 2], k // 2, n)
                               for s, k, n, _, _ in state.pending]
                decoded_in_gate = [(CARS[k % 2], k // 2, end)
                                   for end, k in state.in_gate]
                run.forks.append(dict(slot=slot, gen=gen, choice=choice,
                                      confirmed=list(confirmed), possible=list(possible),
                                      pending_slots=list(outstanding), cutoff_ns=slot * SLOT,
                                      pending_crc=pending_crc, decoded_in_gate=decoded_in_gate))
                if run.snapshots is not None:
                    run.snapshots[slot] = state.copy()
            if choice == "A":
                state.deferred = key
                key -= 1
            else:
                state.deferred = key - 1
    if key < 0 and state.retries:
        key = min(state.retries)
    if key < 0:
        return
    if key == state.next_new:
        state.next_new += 1
        attempt, combined = 0, 0.
    else:
        attempt, combined = state.retries.pop(key)
    gen, car = divmod(key, 2)
    combined += run.tape.sinr[run.gain][car, slot]
    p = service.failure(combined)
    ok = p <= 0 or run.tape.decoder(car, slot, attempt) >= p
    # A successful or exhausted TB can never combine another SINR sample.
    state.pending.append((slot, key, attempt + 1, ok, combined if not ok and attempt < 4 else 0.))
    outputs.grants += 1
    outputs.retries += attempt > 0
    if outputs.log is not None:
        outputs.log.append((slot, (CARS[car], gen), attempt + 1, bool(ok)))


def run(tape, gain, ngen, policy, eval_range=None, audit=False, trace=False, force=None):
    """Drain an entire realization. `force=(slot,car)` is for full-replay validation."""
    if policy not in ("phase", "receipt", "inflight", "A", "B"):
        raise ValueError(policy)
    if force is not None and force[1] not in CARS:
        raise ValueError("A forced choice must name one of the two cars")
    if tape.slots < ngen * 8 + 32:
        raise ValueError("Allow at least 20 ms after the last generation interval")
    evaluation = range(8, ngen - 1) if eval_range is None else eval_range
    data = Run(tape, gain, _traffic(ngen), policy, evaluation, trace, audit)
    state = State()
    for slot in range(tape.slots):
        _advance(state, slot, data, data)
        forced = force[1] if force is not None and force[0] == slot else None
        _serve(state, slot, data, data, record_forks=True, force=forced)
    assert state.next_new == 2 * ngen and not (state.pending or state.retries or state.in_gate or state.free)
    if force is not None:
        assert any((row["slot"], row["choice"]) == force for row in data.forks)
    return data


def alternatives(data, slots=None):
    """All one-decision interventions on this baseline, then the same policy.

    Both branches are replayed from an identical full snapshot. The first
    equality test is *after* their different choices and publication at the
    next cutoff. Equality covers all state that any supported policy or future
    decoder/egress uses. The exogenous radio tape and future releases are shared.
    """
    if data.snapshots is None:
        raise ValueError("Use audit=True to retain fork states")
    for fork in data.forks:
        start = fork["slot"]
        if slots is not None and start not in slots:
            continue
        other = "B" if fork["choice"] == "A" else "A"
        states = [data.snapshots[start].copy(), data.snapshots[start].copy()]
        segments = [Segment(), Segment()]
        for st, seg, who in zip(states, segments, (fork["choice"], other)):
            _serve(st, start, data, seg, force=who)
        rejoined = data.tape.slots
        for slot in range(start + 1, data.tape.slots):
            for st, seg in zip(states, segments):
                _advance(st, slot, data, seg)
            if states[0] == states[1]:
                rejoined = slot
                break
            for st, seg in zip(states, segments):
                _serve(st, slot, data, seg)
        ref, alt = segments
        changes = []
        for car, gen in sorted(ref.fast.keys() | alt.fast.keys()):
            before, after = ref.fast.get((car,gen), -1), alt.fast.get((car,gen), -1)
            if before != after:
                assert data.fast_ns[car,gen] == before
                changes.append([car, gen, before, after])
        saved = sorted(alt.ordinary - ref.ordinary)
        lost = sorted(ref.ordinary - alt.ordinary)
        assert all(data.ordinary[c,g,f-1] for c,g,f in lost)
        assert all(not data.ordinary[c,g,f-1] for c,g,f in saved)
        yield dict(gen=fork["gen"], slot=start, choice=fork["choice"], alternate=other,
                   rejoin_slot=rejoined, fast_changes=changes,
                   ordinary_saved=saved, ordinary_lost=lost,
                   grant_delta=alt.grants-ref.grants, retry_delta=alt.retries-ref.retries)


def check_short():
    blocks = old.make_blocks()
    comparisons = 0
    for seed in range(7100, 7116):
        tape = make_world(seed, service.STEPS)
        if seed == 7100:
            extended = make_world(seed, service.STEPS + 1).prefix(service.STEPS)
            assert np.array_equal(extended.channel, tape.channel)
            assert all(np.array_equal(extended.sinr[g], tape.sinr[g]) for g in GAINS)
        for gain in GAINS:
            reference = service.world(seed, gain)
            assert np.array_equal(tape.sinr[gain], reference.actual)
            for car in range(2):
                for slot in range(tape.slots):
                    assert tape.measured(car, slot, gain) == reference.measured[car, slot]
                    assert all(tape.decoder(car, slot, i) == reference.draws[car, slot, i]
                               for i in range(5))
            for policy in ("phase", "receipt", "inflight", "A", "B"):
                log, forks = old.replay(blocks, policy, world=reference)
                data = run(tape, gain, 20, policy, range(8,14), audit=True, trace=True)
                assert log == data.log and len(forks) == len(data.forks)
                assert all(row == {k: extended[k] for k in row}
                           for row, extended in zip(forks, data.forks))
                ends = radio.endpoint(blocks, log)
                ordinary = np.zeros_like(data.ordinary)
                for (ue, gen), block in blocks.items():
                    car = CARS.index(ue)
                    assert data.fast_ns[car, gen] == ends.get(block.frames[0], -1)
                    for frame in block.frames[1:]:
                        ordinary[car, gen//4, frame.flow-1] = frame in ends and ends[frame] <= frame.deadline
                assert np.array_equal(ordinary, data.ordinary)
                for d in alternatives(data):
                    other = run(tape, gain, 20, policy, range(8,14),
                                force=(d["slot"],d["alternate"]))
                    check_full_alternative(data, other, d)
                    comparisons += 1
    return comparisons


def check_full_alternative(data, other, difference):
    """Compare a checkpoint intervention with an independent full-length run."""
    changed = [(int(c), int(g)) for c,g in zip(*np.where(data.fast_ns != other.fast_ns))]
    expected = [[c, g, int(data.fast_ns[c,g]), int(other.fast_ns[c,g])] for c,g in changed]
    assert expected == difference["fast_changes"]
    def frames(bits):
        return [(int(c),int(g),int(f)+1) for c,g,f in zip(*np.where(bits))]
    assert frames(other.ordinary & ~data.ordinary) == difference["ordinary_saved"]
    assert frames(data.ordinary & ~other.ordinary) == difference["ordinary_lost"]
    assert other.grants - data.grants == difference["grant_delta"]
    assert other.retries - data.retries == difference["retry_delta"]


if __name__ == "__main__":
    print("Short-run match for every event; verified full alternative runs:", check_short())
