"""Compare the two existing legal branches after one missing-car priority decision."""

import gzip
import json
from collections import Counter, defaultdict

import numpy as np

from tools import check_agv_loaded_long_history as old


OUT = old.OUT.parent / "agv_missing_confirmation_v1_20261115"
DELAYS = (0, 625_000, 5_000_000, 10_000_000)


def use_alternate(heard_a, heard_b, original):
    # A report from A has arrived: if B's has not, B gets the early slot.
    return (heard_a & ~heard_b) if original == "A" else (heard_b & ~heard_a)


def protected(change, use_alt):
    # Reversing a decision from the alternate back to the original has a
    # different cost: it removes the frames that the alternate saved.
    return np.where(use_alt, not change["ordinary_saved"], not change["ordinary_lost"])


def mask_stats(changes, base, alt, seen_a, seen_b, stats):
    choose_alt = use_alternate(seen_a, seen_b, changes["choice"])
    unique = seen_a ^ seen_b
    rule = np.where(choose_alt, alt, base)
    other = np.where(choose_alt, base, alt)
    safe = protected(changes, choose_alt)
    grant_change = np.where(choose_alt, -changes["grant_delta"], changes["grant_delta"])
    both = (rule < old.MISSING) & (other < old.MISSING)
    gain = np.where(both, rule - other, 0)
    positive = (gain > 0) & safe
    recovery = (rule == old.MISSING) & (other < old.MISSING) & safe
    stats["forks"] += 1
    stats["placements"] += base.size
    stats["unique_placements"] += int(unique.sum())
    stats["choose_alternate"] += int(choose_alt.sum())
    stats["forks_vacated_baseline_timely_ordinary"] += bool(choose_alt.any() and changes["ordinary_lost"])
    stats["forks_safe_faster_remaining"] += bool(positive.any())
    stats["forks_safe_faster_and_no_extra_grant"] += bool((positive & (grant_change <= 0)).any())
    stats["placements_safe_faster"] += int(positive.sum())
    stats["placements_safe_slower"] += int(((gain < 0) & safe).sum())
    stats["placements_safe_faster_unique"] += int((positive & unique).sum())
    stats["placements_safe_faster_tie"] += int((positive & ~unique).sum())
    stats["placements_safe_recovered"] += int(recovery.sum())
    stats["placements_safe_lost_completion"] += int(((other == old.MISSING) & (rule < old.MISSING) & safe).sum())
    stats["placements_both_incomplete"] += int(((rule == old.MISSING) & (other == old.MISSING)).sum())
    stats["max_safe_saving_ns"] = max(stats["max_safe_saving_ns"], int(gain[positive].max(initial=0)))


def write(name, data):
    dest = OUT / name
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(dest)


def short():
    result = {}
    with gzip.open(old.OUT / "fork_waits.jsonl.gz", "rt", encoding="utf8") as ledger:
        for seed in range(7100, 7116):
            for gain in (0, 14):
                records, rows = old.read_run(60, seed, gain)
                rec = old.Arrivals(records["receipt_fast_ns"])
                indices = np.arange(rec.lags.shape[1])
                arrivals = {m: [rec.receive(c, indices, m) for c in (0, 1)] for m in old.MODES}
                stats = {m: {str(d): Counter() for d in DELAYS} for m in old.MODES}
                for r in rows:
                    src, db, slot, values = json.loads(next(ledger))
                    assert (seed, gain, r["slot"]) == (src, db, slot)
                    g = r["gen"]
                    for m, (start_a, start_b) in arrivals.items():
                        # Keep the exact same prefix, including any reception that
                        # has occurred before the cutoff in either radio branch.
                        before = start_a[g-1:g+1, None]
                        across = start_b[None, g-1:g+1]
                        base, alt = (np.asarray([old.MISSING if x is None else x for x in v],
                                                dtype=np.int64).reshape((2, 2)) for v in values[m])
                        assert np.array_equal(base, np.maximum(before, across))
                        for d in DELAYS:
                            limit = r["cutoff_ns"] - d
                            mask_stats(r, base, alt, before < limit, across < limit, stats[m][str(d)])
                result[f"{seed}_{gain}"] = stats
        assert not ledger.readline()
    total = {}
    for gain in (0, 14):
        agg = {m: {str(d): Counter() for d in DELAYS} for m in old.MODES}
        for seed in range(7100, 7116):
            for m in agg:
                for d, target in agg[m].items():
                    old.accumulate(target, result[f"{seed}_{gain}"][m][d])
        total[str(gain)] = agg
    write("prefix_60s.json", dict(by_gain=total, by_seed=result))


def figure_intervals():
    fig = json.loads((old.OUT / "beam_phases.json").read_text(encoding="utf8"))
    return {phase: [panel["phase_entries"][phase - 1]["interval_s"] for panel in fig["panels"]]
            for phase in (4, 5, 6)}


def check_stage(ref, forks, intervals, mode):
    idx, timers = zip(*(old.generation_range(intervals[c], c, mode) for c in (0, 1)))
    if mode == "timer":
        # Four distinct pairs of reporting ticks cover the figure interval.
        idx = timers = [np.unique(x) for x in timers]
    ends = [ref.receive(c, idx[c], mode, timer_first=timers[c]) for c in (0, 1)]
    latest = [v.max() for v in ends]
    baseline = old.two_axes(*ends)
    best = np.zeros(baseline.shape, dtype=np.int64)
    recovered = np.zeros_like(best, dtype=bool)
    out = Counter()
    examples = []
    for r in forks:
        def relevant(c, g, prev, updated):
            if g < idx[c][0] or (not (idx[c][0] <= g <= idx[c][-1] and mode == "edge_timer") and
                                   not (g % old.TICKS == 0 and g >= timers[c][0])):
                return False
            earliest = min(x for x in (prev, updated) if x >= 0)
            return earliest + ref.lags[c, g] <= latest[c]
        if not any(relevant(*change) for change in r["fast_changes"]):
            continue
        patches = ref.patches(r["fast_changes"])
        changed = [ref.receive(c, idx[c], mode, patches[c], timers[c]) for c in (0, 1)]
        if all(np.array_equal(b, a) for b, a in zip(ends, changed)):
            continue
        cutoff = r["cutoff_ns"]
        for before, after in zip(ends, changed):
            present = (before < cutoff) | (after < cutoff)
            assert np.array_equal(before[present], after[present])
        alt = old.two_axes(*changed)
        aa, bb = ends[0][:, None] < cutoff, ends[1][None, :] < cutoff
        select = use_alternate(aa, bb, r["choice"])
        chosen = np.where(select, alt, baseline)
        other = np.where(select, baseline, alt)
        both = (other < old.MISSING) & (chosen < old.MISSING)
        delta = np.where(both, chosen - other, 0)
        safe = protected(r, select)
        good = (delta > 0) & safe
        if good.any():
            out["forks_safe_faster_remaining"] += 1
            out["forks_safe_faster_while_single_missing"] += bool((good & (aa ^ bb)).any())
            out["forks_safe_faster_while_tied"] += bool((good & ~(aa ^ bb)).any())
            extra = np.where(select, -r["grant_delta"], r["grant_delta"])
            out["forks_safe_faster_no_extra_grant"] += bool((good & (extra <= 0)).any())
            out["single_fork_strict_all_placements"] += bool(good.all())
            gains = np.where(good, delta, 0)
            np.maximum(best, gains, out=best)
            pos = np.unravel_index(gains.argmax(), gains.shape)
            chosen_ue = r["alternate"] if select[pos] else r["choice"]
            examples.append(dict(slot=r["slot"], cutoff_ns=cutoff, rule=chosen_ue,
                                 step_first=[int(idx[c][pos[c]]) for c in range(2)],
                                 first_ticks=[int(timers[c][pos[c]]) for c in range(2)],
                                 peer_arrival_on_old=[int(ends[c][pos[c]]) for c in range(2)],
                                 chosen_and_other_wait_end=[int(chosen[pos]), int(other[pos])],
                                 maximum_ns=int(gains[pos]), ordinary_harmed=0, grant_change=int(extra[pos])))
        recovered |= safe & (chosen == old.MISSING) & (other < old.MISSING)
        out["forks_safe_longer"] += bool(((delta < 0) & safe).any())
    return dict(placements=best.size, can_shorten=int((best > 0).sum()), could_restore=int(recovered.sum()),
                max_ns=int(best.max()), min_best_ns=int(best.min()), counts=out, examples=examples)


def beam():
    result = defaultdict(dict)
    for seed in (7100, 7101):
        for gain in (0, 14):
            records, forks = old.read_run(600, seed, gain)
            ref = old.Arrivals(records["receipt_fast_ns"])
            for phase, intervals in figure_intervals().items():
                result[f"{seed}_{gain}"][str(phase)] = {
                    mode: check_stage(ref, forks, intervals, mode) for mode in ("timer", "edge_timer")}
    write("prefix_600s.json", result)


def verify():
    a = np.asarray([False, False, True, True])
    b = np.asarray([False, True, False, True])
    assert use_alternate(a, b, "A").tolist() == [False, False, True, False]
    assert use_alternate(a, b, "B").tolist() == [False, True, False, False]
    r = dict(choice="A", ordinary_saved=[1], ordinary_lost=[], grant_delta=1)
    stats = Counter()
    mask_stats(r, np.array([8, 8, 8, old.MISSING]), np.array([5, 8, 15, 4]), a, b, stats)
    assert stats["placements_safe_faster"] == 1 and stats["placements_safe_recovered"] == 1
    assert stats["forks_safe_faster_and_no_extra_grant"] == 0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("verify", "short", "beam"))
    part = parser.parse_args().part
    verify()
    if part == "short":
        short()
    elif part == "beam":
        beam()
