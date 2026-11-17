"""Peer receipt and ordinary-flow accounting on fixed two-car radio replays."""

import gzip
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from tools import agv_loaded_long_radio as radio
from tools import check_agv_processing_control_pairs as control


OUT = Path(__file__).resolve().parents[1] / "r20_6g_tsn/artifacts/agv_loaded_long_history_v1_20261115"
MISSING = 2**60
MODES = ("level", "once", "timer", "edge_timer")
POLICIES = ("phase", "receipt", "inflight")
SHIFTS = ((-1, -1), (-1, 0), (0, -1), (0, 0))
TICKS = 5_000_000_000 // radio.PERIOD


@lru_cache(maxsize=2)
def lags(n):
    return np.asarray([control.draws("fifo", 2601, car, n) + control.draws("dl", 2601, other, n)
                       for car, other in (("A", "B"), ("B", "A"))])


def suffix(values):
    return np.minimum.accumulate(values[:, ::-1], axis=1)[:, ::-1]


class Arrivals:
    def __init__(self, gates):
        n = gates.shape[1]
        self.horizon = n * radio.PERIOD + 40_000_000
        self.lags = lags(n)
        arr = np.where((gates >= 0) & (gates + self.lags <= self.horizon),
                       gates + self.lags, MISSING)
        ticks = np.full_like(arr, MISSING)
        ticks[:, ::TICKS] = arr[:, ::TICKS]
        timer = suffix(ticks)
        self.arrays = dict(once=arr, level=suffix(arr), timer=timer)

    def patches(self, changes):
        patches = [{}, {}]
        for car, gen, old, new in changes:
            def peer(t):
                val = int(self.lags[car, gen]) + t
                return val if t >= 0 and val <= self.horizon else MISSING
            assert self.arrays["once"][car, gen] == peer(old)
            if peer(old) != peer(new):
                patches[car][gen] = peer(new)
        return patches

    def receive(self, car, ix, mode, changes=None, timer_first=None):
        """The timer snapshots at wall time; its payload departs on a later sample."""
        if changes is None:
            changes = {}
        if mode in ("level", "once"):
            return self.edited(car, ix, mode, changes)
        # When the work completes AT sample i, the timer at i*PERIOD has
        # already fired. In a figure interval the completion may straddle it.
        first = ix + 1 if timer_first is None else timer_first
        timer = np.full(ix.shape, MISSING, dtype=np.int64)
        valid = first < self.arrays["once"].shape[1]
        if valid.any():
            timer[valid] = self.edited(car, first[valid], "timer", changes)
        if mode == "edge_timer":
            return np.minimum(timer, self.edited(car, ix, "once", changes))
        return timer

    def edited(self, car, ix, mode, changes):
        """First eligible peer receipt. ix can be a contiguous range or isolated generations."""
        baseline = self.arrays[mode][car, ix]
        if not changes:
            return baseline
        if mode == "once":
            affected = [g for g in changes if ix[0] <= g <= ix[-1]]
            if not affected:
                return baseline
            result = baseline.copy()
            for g in affected:
                result[ix == g] = changes[g]
            return result
        eligible = sorted(g for g in changes if g >= ix[0] and (mode == "level" or g % TICKS == 0))
        if not eligible:
            return baseline
        raw = self.arrays["once"][car]
        maximum = baseline.max()
        if all(min(raw[g], changes[g]) > maximum for g in eligible):
            return baseline
        # A new smaller value can simply be inserted. If an old winning value
        # disappears, find the minimum of the disjoint untouched intervals.
        result = baseline.copy()
        removed = np.zeros(ix.shape, dtype=bool)
        for g in eligible:
            if changes[g] > raw[g]:
                removed |= (ix <= g) & (baseline == raw[g])
        for j in np.flatnonzero(removed):
            start = int(ix[j])
            best = MISSING
            for g in eligible:
                if g < start:
                    continue
                first = start if mode == "level" else ((start + TICKS - 1) // TICKS) * TICKS
                if first < g:
                    step = 1 if mode == "level" else TICKS
                    best = min(best, int(raw[first:g:step].min()))
                start = g + 1
            if start < len(raw):
                best = min(best, int(self.arrays[mode][car, start]))
            result[j] = best
        for g in eligible:
            mask = ix <= g
            result[mask] = np.minimum(result[mask], changes[g])
        return result


def joint(ref, other):
    """Finite wait changes and uncompleted handshakes are distinct outcomes."""
    both = (ref < MISSING) & (other < MISSING)
    diff = ref[both] - other[both]
    return dict(faster=int((diff > 0).sum()), slower=int((diff < 0).sum()),
                tied=int((diff == 0).sum()), saved_ns=int(diff[diff > 0].sum()),
                added_ns=int(-diff[diff < 0].sum()),
                max_saved_ns=int(diff.max(initial=0)), max_added_ns=int(-diff.min(initial=0)),
                recovered=int(((ref == MISSING) & (other < MISSING)).sum()),
                lost=int(((ref < MISSING) & (other == MISSING)).sum()),
                both_incomplete=int(((ref == MISSING) & (other == MISSING)).sum()))


def two_axes(a, b):
    return np.maximum(a[:, None], b[None, :])


def accumulate(totals, counts):
    for name, value in counts.items():
        if name.startswith("max_"):
            totals[name] = max(totals[name], value)
        else:
            totals[name] += value


def read_run(seconds, seed, gain):
    prefix = OUT / "radio" / f"{seconds}s_{seed}_g{gain}"
    with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as data:
        records = {key: data[key] for key in data.files}
    with gzip.open(prefix.with_suffix(".jsonl.gz"), "rt", encoding="utf8") as f:
        forks = [json.loads(line) for line in f]
    assert int(records["receipt_forks"]) == len(forks)
    return records, forks


def network(records):
    rows = {}
    for p in POLICIES:
        gates = records[p + "_fast_ns"]
        ordinary = records[p + "_ordinary"]
        n = gates.shape[1]
        born = np.asarray(radio.START)[:, None] + np.arange(n) * radio.PERIOD
        rec = dict(ordinary=int(ordinary.sum()), ordinary_total=ordinary.size,
                   per_flow=ordinary.sum(axis=1).tolist(),
                   fast=int(((gates >= 0) & (gates <= born + radio.radio.cal.FAST_DUE)).sum()),
                   fast_total=gates.size)
        for name in ("grants", "retries", "forks"):
            rec[name] = int(records[p + "_" + name])
        for base in ("phase", "receipt"):
            prev = records[base + "_ordinary"]
            rec["against_" + base] = dict(saved=int((ordinary & ~prev).sum()),
                                          lost=int((prev & ~ordinary).sum()))
        rows[p] = rec
    return rows


def small_audit(records, forks, ledger, seed, gain):
    arrivals = {p: Arrivals(records[p + "_fast_ns"]) for p in POLICIES}
    ref = arrivals["receipt"]
    residual = {m: Counter() for m in MODES}
    patterns = {m: [Counter() for _ in SHIFTS] for m in MODES}
    continuous = {p: {m: Counter() for m in MODES} for p in ("phase", "inflight")}
    history = Counter()
    example = {}
    for row in forks:
        g = row["gen"]
        ix = np.asarray([g - 1, g])
        confirmed = row["confirmed"]
        possible = row["possible"]
        history["forks"] += 1
        history["both_prev"] += min(confirmed) == g - 1
        history["asymmetric_confirmed"] += confirmed[0] != confirmed[1]
        history["past_inflight"] += bool(row["pending_slots"])
        phase_action = radio.PHASE_CYCLE[(g - 8) % len(radio.PHASE_CYCLE)]
        inflight = ("AB"[int(possible[0] > possible[1])] if possible[0] != possible[1]
                    else row["choice"])
        history["receipt_disagrees_phase"] += phase_action != row["choice"]
        history["inflight_disagrees_receipt"] += inflight != row["choice"]
        patches = ref.patches(row["fast_changes"])
        protected = not row["ordinary_lost"]
        history["ordinary_protected"] += protected
        history["any_ordinary_lost"] += not protected
        history["any_ordinary_saved"] += bool(row["ordinary_saved"])
        history["ordinary_saved"] += len(row["ordinary_saved"])
        history["ordinary_lost"] += len(row["ordinary_lost"])
        check = {}
        for mode in MODES:
            base = two_axes(*(ref.receive(c, ix, mode) for c in range(2)))
            alt = two_axes(*(ref.receive(c, ix, mode, patches[c]) for c in range(2)))
            for p in continuous:
                other = two_axes(*(arrivals[p].receive(c, ix, mode) for c in range(2)))
                accumulate(continuous[p][mode], joint(base, other))
            c = joint(base, alt)
            for i, (b, a) in enumerate(zip(base.flat, alt.flat)):
                accumulate(patterns[mode][i], joint(np.asarray([b]), np.asarray([a])))
            faster, slower = c["faster"] > 0, c["slower"] > 0
            adverse = slower or c["lost"] > 0
            if protected and faster and slower and mode not in example:
                example[mode] = dict(gen=g, slot=row["slot"], confirmed=confirmed, possible=possible,
                                     choice=row["choice"], ref_ns=base.ravel().tolist(),
                                     alt_ns=alt.ravel().tolist(), grant_delta=row["grant_delta"])
            out = residual[mode]
            out["forks_any_shorter"] += faster
            out["forks_any_longer"] += slower
            out["opposite_finite_directions"] += faster and slower
            out["ordinary_safe_any_shorter"] += protected and faster
            out["ordinary_safe_any_recovered"] += protected and c["recovered"] > 0
            out["ordinary_safe_opposite"] += protected and faster and slower
            out["ordinary_safe_cost_nonincreasing_any_shorter"] += protected and row["grant_delta"] <= 0 and faster
            out["ordinary_safe_nonworse_every_pattern_and_shorter_some"] += protected and faster and not adverse
            out["ordinary_safe_strictly_shorter_all_four"] += protected and c["faster"] == 4
            accumulate(out, c)
            check[mode] = [[None if t == MISSING else int(t) for t in a.ravel()] for a in (base, alt)]
        ledger.write(json.dumps([seed, gain, row["slot"], check], separators=(",", ":")) + "\n")
    return dict(network=network(records), history=history, residual=residual, patterns=patterns,
                continuous_against_receipt=continuous, example=example)


def generation_range(seconds_range, car, mode):
    # Intervals in the source have been rounded outwards before this conversion.
    lo, hi = (int(round(t * 1_000_000_000)) for t in seconds_range)
    start = radio.START[car]
    first, last = (-((start - v) // radio.PERIOD) for v in (lo, hi))
    if mode in ("level", "once"):
        return np.arange(first, last + 1), None
    choices = []
    for g in range(first, last + 1):
        left = max(lo, start + (g - 1) * radio.PERIOD + 1)
        right = min(hi, start + g * radio.PERIOD)
        assert left <= right
        timer_ns = TICKS * radio.PERIOD
        for t in range(-(-left // timer_ns), -(-right // timer_ns) + 1):
            choices.append((g, t * TICKS))
    return tuple(np.asarray(choices, dtype=np.int64).T)


def beam_audit(records, forks, windows):
    arrivals = {p: Arrivals(records[p + "_fast_ns"]) for p in POLICIES}
    ref = arrivals["receipt"]
    report = []
    for stage, intervals in windows.items():
        for mode in MODES:
            indices, timers = zip(*(generation_range(intervals[c], c, mode) for c in range(2)))
            both = [ref.receive(c, indices[c], mode, timer_first=timers[c]) for c in range(2)]
            base = two_axes(*both)
            comp = {}
            for p in ("phase", "inflight"):
                result = two_axes(*(arrivals[p].receive(c, indices[c], mode, timer_first=timers[c]) for c in range(2)))
                comp[p] = joint(base, result)
            best = np.zeros(base.shape, dtype=np.int64)
            could_recover = np.zeros(base.shape, dtype=bool)
            worst = np.zeros_like(best)
            summary = Counter()
            witnesses = []
            largest = [v.max() for v in both]
            for row in forks:
                def matters(c, g, old, new):
                    if g < indices[c][0] or (old < 0 and new < 0):
                        return False
                    edge = g <= indices[c][-1]
                    repeated = mode == "level" or (g % TICKS == 0 and mode in ("timer", "edge_timer"))
                    if not ((edge and mode in ("once", "edge_timer")) or repeated):
                        return False
                    first = min(t for t in (old, new) if t >= 0)
                    return first + ref.lags[c, g] <= largest[c]
                if not any(matters(*change) for change in row["fast_changes"]):
                    continue
                patches = ref.patches(row["fast_changes"])
                vectors = [ref.receive(c, indices[c], mode, patches[c], timers[c]) for c in range(2)]
                if all(np.array_equal(vectors[c], both[c]) for c in range(2)):
                    continue
                alt = two_axes(*vectors)
                common = (base < MISSING) & (alt < MISSING)
                gain = np.where(common, base - alt, 0)
                shorter = gain > 0
                recovered = (base == MISSING) & (alt < MISSING)
                loss = (base < MISSING) & (alt == MISSING)
                if not np.any(shorter | recovered | loss | (gain < 0)):
                    continue
                summary["different_for_some_pair"] += 1
                if row["ordinary_lost"]:
                    summary["faster_but_loses_ordinary"] += bool(shorter.any())
                    continue
                if shorter.any() or recovered.any():
                    summary["ordinary_safe_faster_any"] += bool(shorter.any())
                    summary["ordinary_safe_recovery_any"] += bool(recovered.any())
                    summary["ordinary_safe_same_or_lower_grants_faster"] += bool(shorter.any() and row["grant_delta"] <= 0)
                    summary["one_fork_faster_for_every_pair"] += bool(shorter.all())
                    summary["one_fork_never_worse_and_sometimes_faster"] += bool(shorter.any() and not ((gain < 0) | loss).any())
                    idx = np.unravel_index(gain.argmax(), gain.shape)
                    witnesses.append(dict(slot=row["slot"], choice=row["choice"], grant_delta=row["grant_delta"],
                                          max_shorter_ns=int(gain.max()), any_recovery=bool(recovered.any()),
                                          pair_at_max=[int(indices[c][idx[c]]) for c in range(2)],
                                          snapshot_gen_at_max=[int(timers[c][idx[c]]) for c in range(2)] if timers[0] is not None else None,
                                          receipt_ref_alt_at_max=[int(base[idx]), int(alt[idx])]))
                np.maximum(best, gain, out=best)
                np.maximum(worst, -gain, out=worst)
                could_recover |= recovered
            report.append(dict(stage=stage, mode=mode, accepted_gens=[[int(i[0]), int(i[-1])] for i in indices],
                               pairs=base.size, ref_complete=int((base < MISSING).sum()), continuous=comp,
                               counts=summary, alignments_can_be_faster=int((best > 0).sum()),
                               alignments_can_recover=int(could_recover.sum()), maximum_ns=int(best.max()),
                               worst_increase_ns=int(worst.max()), min_of_best_ns=int(best.min()),
                               witnesses=witnesses))
    return report


def verify():
    # Test arbitrary out-of-order downlink receipts, erasures, a timer-boundary
    # removal, a recovery, and a delayed arrival. Rebuild full arrays independently.
    rng = np.random.default_rng(25)
    n = 2004
    raw = np.broadcast_to(np.arange(n) * radio.PERIOD, (2, n)).copy()
    raw += rng.integers(0, 9 * radio.PERIOD, raw.shape)
    raw[:, 400:422] = -1
    pristine = Arrivals(raw)
    revised = raw.copy()
    edits = []
    for car, gen, after in ((0, 1000, -1), (0, 402, 2_013_000_000), (1, 398, -1),
                            (1, 410, 2_060_000_000), (1, 1080, 5_465_000_000)):
        edits.append([car, gen, int(raw[car, gen]), after])
        revised[car, gen] = after
    full = Arrivals(revised)
    patches = pristine.patches(edits)
    for c in range(2):
        for mode in MODES:
            ix = np.arange(n)
            assert np.array_equal(pristine.receive(c, ix, mode, patches[c]), full.receive(c, ix, mode))
    for mode in MODES:
        for i in (0, 398, 405, 1000, 1001, 2003):
            allowed = [k for k in range(i, n) if mode == "level" or
                       (k == i and mode in ("once", "edge_timer")) or
                       (k > i and k % TICKS == 0 and mode in ("timer", "edge_timer"))]
            expected = min((full.arrays["once"][0, k] for k in allowed), default=MISSING)
            assert expected == full.receive(0, np.asarray([i]), mode)[0]
    ix, ti = generation_range([4.999, 5.003], 0, "edge_timer")
    assert set(zip(ix, ti)) == {(1000, 1000), (1000, 2000), (1001, 2000)}


def save(name, result):
    (OUT / name).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


def public_checks():
    """Descriptive cross-tab of stored forks. No new policy is fitted."""
    from collections import defaultdict
    result = {}
    with gzip.open(OUT / "fork_waits.jsonl.gz", "rt", encoding="utf8") as ledger:
        buckets = {gain: defaultdict(Counter) for gain in (0, 14)}
        for seed in range(7100, 7116):
            for gain in (0, 14):
                _, forks = read_run(60, seed, gain)
                for row in forks:
                    s, link, slot, ends = json.loads(next(ledger))
                    assert (s, link, slot) == (seed, gain, row["slot"])
                    gen = row["gen"]
                    # Use exact relative public records of the two history rules.
                    # Separate absolute identity and raw SRS are outside this comparison.
                    key = (gen % 12, *(gen - t for t in row["confirmed"]),
                           *(gen - t for t in row["possible"]),
                           tuple((slot - tx, car, gen - seq, attempt) for tx, car, seq, attempt in row["pending_crc"]),
                           tuple((car, gen - seq, t - row["cutoff_ns"]) for car, seq, t in row["decoded_in_gate"]))
                    a, b = ends["level"]
                    all_better = all(x is not None and y is not None and y < x for x, y in zip(a,b))
                    adverse = any(x is not None and (y is None or y > x) for x, y in zip(a,b))
                    bucket = buckets[gain][key]
                    bucket["forks"] += 1
                    bucket["safe_all_better"] += all_better and not row["ordinary_lost"]
                    bucket["harm_or_ordinary_lost"] += adverse or bool(row["ordinary_lost"])
        assert not ledger.readline()
    for gain, groups in buckets.items():
        result[str(gain)] = dict(public_groups=len(groups),
                    strict_safe=sum(g["safe_all_better"] for g in groups.values()),
                    strict_safe_in_groups_with_harm=sum(g["safe_all_better"] for g in groups.values()
                                                         if g["harm_or_ordinary_lost"]))
    figure = json.loads((OUT / "beam_phases.json").read_text(encoding="utf8"))
    beam = json.loads((OUT / "600s_beam_summary.json").read_text(encoding="utf8"))
    timer = []
    for k, run in beam.items():
        seed, gain = map(int, k.split("_"))
        records, forks = read_run(600, seed, gain)
        by_slot = {f["slot"]: f for f in forks}
        ref = Arrivals(records["receipt_fast_ns"])
        for stage in run["phases"]:
            if stage["mode"] != "timer":
                continue
            number = int(stage["stage"])
            ticks = [np.unique(generation_range(p["phase_entries"][number - 1]["interval_s"], c, "timer")[1])
                     for c, p in enumerate(figure["panels"])]
            for w in stage["witnesses"]:
                row = by_slot[w["slot"]]
                patch = ref.patches(row["fast_changes"])
                base = two_axes(*(ref.edited(c, ticks[c], "timer", {}) for c in range(2)))
                alt = two_axes(*(ref.edited(c, ticks[c], "timer", patch[c]) for c in range(2)))
                assert max(base.ravel()) < MISSING and max(alt.ravel()) < MISSING
                timer.append(dict(seed=seed, gain_db=gain, stage=number, cutoff_ns=row["cutoff_ns"],
                                  choice=row["choice"], gen=row["gen"], confirmed=row["confirmed"],
                                  possible=row["possible"], pending_crc=row["pending_crc"],
                                  ordinary_saved=row["ordinary_saved"], ordinary_lost=row["ordinary_lost"],
                                  grant_delta=row["grant_delta"], timer_generations=[x.tolist() for x in ticks],
                                  saving_ns_matrix=(base - alt).tolist()))
    save("public_history_checks.json", dict(level_history_groups=result, beam_timer_witnesses=timer))


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("test", "short", "beam", "public"))
    args = p.parse_args()
    verify()
    if args.part == "public":
        public_checks()
    if args.part == "short":
        result = {}
        with gzip.open(OUT / "fork_waits.jsonl.gz", "wt", encoding="utf8") as ledger:
            for seed in range(7100, 7116):
                for gain in (0, 14):
                    records, forks = read_run(60, seed, gain)
                    result[f"{seed}_{gain}"] = small_audit(records, forks, ledger, seed, gain)
        save("60s_summary.json", result)
    if args.part == "beam":
        with (OUT / "beam_phases.json").open(encoding="utf8") as f:
            figure = json.load(f)
        windows = {str(s): [panel["phase_entries"][s - 1]["interval_s"] for panel in figure["panels"]]
                   for s in (4, 5, 6)}
        result = {}
        for seed in (7100, 7101):
            for gain in (0, 14):
                records, forks = read_run(600, seed, gain)
                result[f"{seed}_{gain}"] = dict(network=network(records),
                                                phases=beam_audit(records, forks, windows))
        save("600s_beam_summary.json", result)


if __name__ == "__main__":
    main()
