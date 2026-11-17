"""Paired deterministic grant and egress accounting for the two-AGV processing cell."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
from io import StringIO
import json
from pathlib import Path

from tools import check_agv_processing_calendar as cal


DEST = Path(__file__).resolve().parents[1] / 'r20_6g_tsn/artifacts/agv_processing_retry_v1_20261115'
PERIOD, D0, STEP = cal.FAST_PERIOD, cal.D0, cal.PHYSICAL_SLOT
SLOTS = 50_000_000 // D0
GENERATIONS = 6


@dataclass(frozen=True)
class Block:
    ue: str
    gen: int
    ready: int
    last_due: int
    frames: tuple


def blocks_for(phase, offset, lead, *, send_offset_only=False):
    blocks = {}
    for ue in ('A', 'B'):
        ue_offset = offset if ue == 'B' else 0
        start = phase if send_offset_only else phase + ue_offset
        waiting = []
        for gen in range(GENERATIONS):
            born = start + gen * PERIOD
            if gen % 4 == 0:
                waiting.extend(cal.Frame(ue, f, born, cal.ORD_BYTES) for f in range(1, 11))
            frames = tuple(cal.pack(ue, born, cal.ORD_BYTES, waiting))
            assert len(frames) == [9, 3, 1, 1, 9, 3][gen]
            release_for_grant = born + (ue_offset if send_offset_only else 0)
            ready = max(0, (release_for_grant - lead + D0 - 1) // D0)
            assert born <= ready * D0 + lead and len(frames) * cal.OLD['UNIT'] <= cal.OLD['TB']
            blocks[ue, gen] = Block(ue, gen, ready, max(f.deadline for f in frames), frames)
        assert not waiting
    return blocks


def publish(slot):
    return (slot + 1) * D0 + cal.FORWARD


def simulate(blocks, first_faults=(), focal=None, old_first=False, extra=None):
    # Per-block HARQ state; a Grant stores (slot, (UE,generation), attempt, CRC).
    fresh = sorted(blocks, key=lambda key: (blocks[key].frames[0].born, key[0]))
    retries, in_flight, log, attempts = [], [], [], Counter()
    fork_slot, diagnosis, deferred = None, None, None
    for slot in range(SLOTS):
        cutoff = slot * D0
        while in_flight and publish(in_flight[0][0]) < cutoff:
            _, key, attempt, ok = in_flight.pop(0)
            if not ok and attempt < 5:
                retries.append(key)
        retries = [key for key in retries if blocks[key].last_due > cutoff]
        assert not fresh or blocks[fresh[0]].last_due > cutoff
        ready_new = fresh[0] if fresh and blocks[fresh[0]].ready <= slot else None
        chosen = None
        if slot == fork_slot:
            other = next((k for k in fresh if k[0] == 'B' and blocks[k].ready <= slot), None)
            if focal not in retries:
                diagnosis = ('old_expired', None, slot)
            elif other is not None:
                diagnosis = ('fork', other, slot)
                chosen, deferred = (focal, other) if old_first else (other, focal)
            else:
                peer = ('B', focal[1])
                category = 'peer_already_granted' if attempts[peer] else 'peer_not_ready'
                diagnosis = (category, None, slot)
        elif deferred is not None:
            if deferred in retries or (deferred in fresh and blocks[deferred].ready <= slot):
                chosen = deferred
            deferred = None
        if chosen is None:
            chosen = ready_new
            if chosen is None and retries:
                chosen = min(retries, key=lambda k: (blocks[k].frames[0].born, k[0]))
        if chosen is not None:
            if chosen in retries:
                retries.remove(chosen)
            else:
                fresh.remove(chosen)
            attempts[chosen] += 1
            n = attempts[chosen]
            first_failed = n == 1 and chosen in first_faults
            ok = not (first_failed or extra == (slot, chosen[0]))
            if chosen == focal and n == 1:
                assert first_failed
                fork_slot = publish(slot) // D0 + 1
            row = (slot, chosen, n, ok)
            log.append(row)
            in_flight.append(row)
        if not fresh and not retries and not in_flight and (fork_slot is None or slot >= fork_slot):
            break
    assert not fresh and not retries and not in_flight
    assert focal is None or diagnosis is not None
    return log, diagnosis


def endpoint(blocks, log):
    decoded = [(s, blocks[k].frames) for s, k, _, ok in log if ok]
    return cal.egress(decoded, True)


@lru_cache(maxsize=8192)
def frame_times(slot, free, size):
    ready = publish(slot)
    ends = []
    for _ in range(size):
        end = cal.finish(ready, free, cal.ORD_BYTES, True)
        ends.append(end)
        free = end + cal.OLD['GAP']
    return tuple(ends)


def all_ends(blocks, log):
    free, ends = 0, {}
    for s, key, _, ok in log:
        if ok:
            frames = blocks[key].frames
            ts = frame_times(s, free, len(frames))
            ends.update(zip(frames, ts))
            free = ts[-1] + cal.OLD['GAP']
    return ends


def name(f, blocks):
    gen = (f.born - blocks[f.ue, 0].frames[0].born) // PERIOD
    return f'{f.ue}/{gen}/{f.flow}'


@dataclass
class Outcome:
    timely: set
    counts: tuple
    both: int
    bad: int
    grants: int
    gap: int
    ends: dict

    def rank(self):
        return (-self.bad, sum(self.counts[:2]), sum(self.counts[2:]))

    def vector(self):
        return (*self.counts, self.both, self.bad, self.grants, self.gap)

    def timing(self):
        spreads = []
        for ue in ('A', 'B'):
            delays = [end - f.born for f, end in self.ends.items() if f.ue == ue and not f.flow]
            spreads.append(max(delays) - min(delays))
        return dict(fast_delay_span_ns=spreads,
                    max_ordinary_delay_ns=max(end - f.born for f, end in self.ends.items() if f.flow))


def evaluate(blocks, log, check=False):
    ends = all_ends(blocks, log)
    timely = {f for f, end in ends.items() if end <= f.deadline}
    seq = [[blocks[u, g].frames[0] in timely for g in range(GENERATIONS)] for u in ('A', 'B')]
    counts = tuple(map(sum, seq)) + tuple(sum(f.flow > 0 and f.ue == u for f in timely) for u in ('A', 'B'))
    both = sum(a and b for a, b in zip(*seq))
    bad = sum(not any(row[i:i + 3]) for row in seq for i in range(GENERATIONS - 2))
    latest, gap = {}, 0
    for f, _ in sorted(((f, t) for f, t in ends.items() if not f.flow), key=lambda pair: pair[1]):
        latest[f.ue] = max(latest.get(f.ue, -1), f.born)
        if len(latest) == 2:
            gap = max(gap, abs(latest['A'] - latest['B']))
    if check:
        assert ends == endpoint(blocks, log)
        admissions = [(publish(s), (s, pos)) for s, key, _, ok in log if ok
                      for pos in range(len(blocks[key].frames))]
        independent = cal.OLD['dispatch'](admissions)
        assert all(independent[s, pos] == ends[f] for s, key, _, ok in log if ok
                   for pos, f in enumerate(blocks[key].frames))
        assert max(ends.values()) <= SLOTS * D0
    return Outcome(timely, counts, both, bad, len(log), gap, ends)


def public_view(log, slot):
    # The Boolean CRC is removed even from offline rows for which it has not yet been published.
    return [(s, key, attempt, (ok if publish(s) < slot * D0 else None))
            for s, key, attempt, ok in log if s < slot]


def projection(blocks, public, slot, old, new):
    cutoff = slot * D0
    confirmed = all_ends(blocks, [r for r in public if r[3] is True])
    projected = [(s, k, n, ok is not False) for s, k, n, ok in public]
    history = {}
    for key in (old, new):
        ue, gen = key
        bits = []
        for g in range(max(0, gen - 2), gen):
            f = blocks[ue, g].frames[0]
            if f in confirmed and confirmed[f] < cutoff:
                bits.append(int(confirmed[f] <= f.deadline))
            else:
                bits.append(0 if f.deadline <= cutoff else None)
        history[ue] = bits
    scores = {}
    for label, order in [('A', (old, new)), ('B', (new, old))]:
        more = [(slot + j, k, 0, True) for j, k in enumerate(order)
                if blocks[k].last_due > (slot + j) * D0]
        ends = all_ends(blocks, projected + more)
        fast, ordinary, protected = 0, 0, 0
        for key in order:
            ue = key[0]
            for f in blocks[key].frames:
                if f in ends and ends[f] <= f.deadline:
                    if f.flow:
                        ordinary += 1
                    else:
                        fast += 1
                        protected += history[ue] == [0, 0]
        scores[label] = (protected, fast, ordinary)
    return ('A' if scores['A'] > scores['B'] else 'B'), scores, history


def sign(a, b):
    return (a > b) - (a < b)


def paired(blocks, faults, focal, log_b, diagnosis, extra=None, check=False):
    _, peer, slot = diagnosis
    if extra is not None:
        log_b, diag_b = simulate(blocks, faults, focal, False, extra)
        assert diag_b == diagnosis
    log_a, diag_a = simulate(blocks, faults, focal, True, extra)
    assert diag_a == diagnosis
    prefix = public_view(log_b, slot)
    assert prefix == public_view(log_a, slot)
    assert [r for r in log_a if r[0] < slot] == [r for r in log_b if r[0] < slot]
    assert next(r[1:3] for r in log_a if r[0] == slot) == (focal, 2)
    assert next(r[1:3] for r in log_b if r[0] == slot) == (peer, 1)
    pred, scores, history = projection(blocks, prefix, slot, focal, peer)
    a, b = evaluate(blocks, log_a, check), evaluate(blocks, log_b, check)
    moves = [a.ends[f] - b.ends[f] for f in a.ends.keys() & b.ends.keys() if f.flow]
    return dict(slot=slot, peer=peer, public_choice=pred, scores=scores, history=history,
                a=a.vector(), b=b.vector(), direction=sign(a.rank(), b.rank()),
                timing_a=a.timing(), timing_b=b.timing(),
                ordinary_earlier=sum(t < 0 for t in moves), ordinary_later=sum(t > 0 for t in moves),
                max_ordinary_move_ns=max(map(abs, moves)),
                saved=sorted(name(f, blocks) for f in a.timely - b.timely),
                lost=sorted(name(f, blocks) for f in b.timely - a.timely))


def aggregate(counter, pair):
    a, b = pair['a'], pair['b']
    counter['fork'] += 1
    counter[{1: 'rank_A', -1: 'rank_B', 0: 'rank_tie'}[pair['direction']]] += 1
    counter['public_strict_wrong'] += pair['direction'] * (1 if pair['public_choice'] == 'A' else -1) < 0
    counter['public_strict_right'] += pair['direction'] * (1 if pair['public_choice'] == 'A' else -1) > 0
    counter['window_changes'] += a[5] != b[5]
    counter['both_changes'] += a[4] != b[4]
    counter['cost_changes'] += a[6] != b[6]
    counter['age_gap_changes'] += a[7] != b[7]
    counter['ordinary_changes'] += any(not v.endswith('/0') for v in pair['saved'] + pair['lost'])
    counter['ordinary_retimed'] += pair['ordinary_earlier'] + pair['ordinary_later'] > 0
    counter['largest_ordinary_move_ns'] = max(counter['largest_ordinary_move_ns'], pair['max_ordinary_move_ns'])
    for key in ('timing_a', 'timing_b'):
        timing = pair[key]
        counter[key + '_max_ordinary_delay_ns'] = max(counter[key + '_max_ordinary_delay_ns'], timing['max_ordinary_delay_ns'])
        counter[key + '_both_fast_span_le_1ms'] += max(timing['fast_delay_span_ns']) <= 1_000_000
    nsave, nlose = len(pair['saved']), len(pair['lost'])
    counter[f'frame_gain{nsave}_loss{nlose}'] += 1
    counter['frame_gain'] += nsave
    counter['frame_loss'] += nlose


def send_phase_comparison():
    rows = []
    for mode, lead in [('post', 0), ('advance', cal.PUSCH_OFFSET)]:
        for name, offset, send_only in [('synchronous', 0, False), ('sampling_shift', 500_000, False),
                                        ('send_only', 500_000, True)]:
            for phase in range(0, PERIOD, STEP):
                blocks = blocks_for(phase, offset, lead, send_offset_only=send_only)
                normal, _ = simulate(blocks)
                one_failure = []
                for g in range(GENERATIONS):
                    old = ('A', g)
                    log, diagnosis = simulate(blocks, {old}, old)
                    assert diagnosis[0] == 'peer_already_granted'
                    first_b = next(s for s, key, n, _ in log if key == ('B', g) and n == 1)
                    assert first_b < diagnosis[2]
                    result = evaluate(blocks, log, check=True)
                    one_failure.append(result.vector())
                rows.append(dict(mode=mode, test=name, phase=phase, nominal=evaluate(blocks, normal).vector(),
                                 one_failure=one_failure))
    return rows


def build_results():
    stats, examples, files = defaultdict(Counter), {}, {}
    ref = {(u, n): cal.schedule(u, 'AAAAAA', 42, True, n)
           for u in (0, STEP) for n in (0, cal.PUSCH_OFFSET)}
    for mode, lead in [('post', 0), ('advance', cal.PUSCH_OFFSET)]:
        with StringIO() as stream:
            for phase in range(0, PERIOD, STEP):
                for offset in range(0, PERIOD, STEP):
                    blocks = blocks_for(phase, offset, lead)
                    nominal_log, _ = simulate(blocks)
                    nominal = evaluate(blocks, nominal_log, True)
                    assert tuple(len([f for b in blocks.values() for f in b.frames if f.ue == u and f.flow])
                                 for u in ('A', 'B')) == (20, 20)
                    if offset == 0 and (phase, lead) in ref:
                        assert nominal.counts == tuple(sum(ref[phase, lead]['fast'][u]) for u in 'AB') + (20, 20)
                        assert nominal.grants == ref[phase, lead]['grants']
                    healthy = nominal.counts == (6, 6, 20, 20)
                    keys = [mode + '/all', f'{mode}/offset_{offset}']
                    if healthy:
                        keys += [mode + '/nominal_full', f'{mode}/offset_{offset}/nominal_full']
                    for k in keys:
                        stats[k]['config'] += 1
                    all_rescued = True
                    all_fresh_rule = True
                    all_full_with_span = True
                    for gen in range(GENERATIONS):
                        old = ('A', gen)
                        faults = {old}
                        lb, diag = simulate(blocks, faults, old)
                        result = evaluate(blocks, lb)
                        feasible = result.counts == (6, 6, 20, 20)
                        full_with_span = feasible and max(result.timing()['fast_delay_span_ns']) <= 1_000_000
                        all_fresh_rule &= feasible
                        for k in keys:
                            s = stats[k]
                            s['single_fault_cases'] += 1
                            s[diag[0] if diag[0] != 'fork' else 'available_fork'] += 1
                            s['complete_B_first'] += feasible
                            s['ordinary_misses_B_first'] += 40 - sum(result.counts[2:])
                            s['window_violations_B_first'] += result.bad
                            s['grants_B_first_' + str(result.grants)] += 1
                        if diag[0] != 'fork':
                            all_rescued &= feasible
                            all_full_with_span &= full_with_span
                            for k in keys:
                                stats[k]['complete_either'] += feasible
                                stats[k]['full_and_six_sample_span_either'] += full_with_span
                            continue
                        pair = paired(blocks, faults, old, lb, diag, check=True)
                        best = feasible or sum(pair['a'][:4]) == 52
                        full_with_span |= (sum(pair['a'][:4]) == 52
                                           and max(pair['timing_a']['fast_delay_span_ns']) <= 1_000_000)
                        all_rescued &= best
                        all_full_with_span &= full_with_span
                        record = dict(phase=phase, offset=offset, gen=gen, healthy=healthy, base=pair)
                        for k in keys:
                            stats[k]['complete_either'] += best
                            stats[k]['full_and_six_sample_span_either'] += full_with_span
                            aggregate(stats[k], pair)
                        variants = {}
                        for u in 'AB':
                            alt = paired(blocks, faults, old, lb, diag, (diag[2], u))
                            assert (alt['scores'], alt['history']) == (pair['scores'], pair['history'])
                            variants[u] = alt
                            for k in keys:
                                aggregate(stats[k + '/extra_' + u], alt)
                        record['extra'] = variants
                        dirs = {pair['direction'], *(p['direction'] for p in variants.values())}
                        for k in keys:
                            stats[k]['opposite_unseen_futures'] += {-1, 1}.issubset(dirs)
                        histories = {}
                        if healthy and gen >= 2 and diag[1][1] >= 2:
                            for u, g in [old, diag[1]]:
                                past_faults = faults | {(u, g - 2), (u, g - 1)}
                                past_log, past_diag = simulate(blocks, past_faults, old)
                                if past_diag != diag:
                                    stats[mode + '/history']['unmatched'] += 1
                                    continue
                                alt = paired(blocks, past_faults, old, past_log, past_diag)
                                aggregate(stats[mode + '/history_' + u], alt)
                                histories[u] = alt
                            if len(histories) == 2:
                                s = stats[mode + '/history']
                                s['matched'] += 1
                                ds = {pair['direction'], *(p['direction'] for p in histories.values())}
                                s['opposite_history'] += {-1, 1}.issubset(ds)
                                s['any_window_change'] += any(p['a'][5] != p['b'][5] for p in histories.values())
                                s['history_changes_public_choice'] += any(p['public_choice'] != pair['public_choice'] for p in histories.values())
                                record['past'] = histories
                        stream.write(json.dumps(record, separators=(',', ':')) + '\n')
                        opposite_history = {p['direction'] for p in histories.values()} == {-1, 1}
                        candidates = {'ordinary': any(not f.endswith('/0') for f in pair['saved'] + pair['lost']),
                                      'exchange': bool(pair['saved'] and pair['lost']),
                                      'old_better': pair['direction'] == 1, 'new_better': pair['direction'] == -1,
                                      'future_flip': {-1, 1}.issubset(dirs),
                                      'history_window': any(p['a'][5] != p['b'][5] for p in histories.values()),
                                      'history_flip': opposite_history}
                        for label, present in candidates.items():
                            tag = f'{mode}/{healthy}/{label}'
                            if present and tag not in examples:
                                examples[tag] = dict(record, blocks={str(k): [name(f, blocks) for f in v.frames]
                                                                      for k, v in blocks.items()},
                                                     log_b=lb, log_a=simulate(blocks, faults, old, True)[0],
                                                     base_frame_ends_ns={
                                                         u: {name(f, blocks): t for f, t in all_ends(blocks, log).items()}
                                                         for u, log in [('A', simulate(blocks, faults, old, True)[0]), ('B', lb)]})
                    for k in keys:
                        stats[k]['all_six_faults_full_either'] += all_rescued
                        stats[k]['all_six_faults_full_B_first'] += all_fresh_rule
                        stats[k]['all_six_faults_full_and_six_sample_span_either'] += all_full_with_span
            files[f'{mode}_forks.jsonl.gz'] = stream.getvalue()
    files['counts.json'] = json.dumps(dict(stats), sort_keys=True)
    files['examples.json'] = json.dumps(examples)
    files['send_phase.json'] = json.dumps(send_phase_comparison())
    for mode in ('post', 'advance'):
        assert stats[mode + '/all']['single_fault_cases'] == 9600
    return files


def main():
    for name, result in build_results().items():
        expected = DEST / name
        if name.endswith('.gz'):
            with gzip.open(expected, 'rt', encoding='utf-8') as saved:
                assert saved.read() == result, name
        else:
            assert json.loads(expected.read_text(encoding='utf-8')) == json.loads(result), name
        print('verified', name)


if __name__ == '__main__':
    main()
