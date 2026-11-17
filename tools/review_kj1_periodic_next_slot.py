"""Price a fresh periodic update against urgent fresh event heads on archived K-J1 prefixes.

Read-only. Run with the project's Python from the repository root. Times in the output
are microseconds for generation/deadline and nanoseconds for port and egress timestamps.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import groupby, product
import json
from pathlib import Path

from tools import review_kj1_harq_contention_history as archive


def batch_capacity(profile, batch, heads, radio):
    """Joint enumeration of both slots. Four event DCIs; periodic placements are free to move.

    The private deadline and potential radio outcomes are used only for physical accounting.
    There is no grant to the next batch early enough for any head passed to this function.
    """
    ends = [archive.prior.finish(2 * batch + pos) for pos in (0, 1)]
    clocks = ('decode_assumed',) if radio is None else ('decode_assumed', 'keyed_radio')
    best = {clock: [0] * 7 for clock in clocks}
    examples = {}
    for positions in product((-1, 0, 1), repeat=len(heads)):
        count = len(positions) - positions.count(-1)
        if not 1 <= count <= 4:
            continue
        occupancy = [positions.count(pos) for pos in (0, 1)]
        if max(occupancy) * profile.event_width > 51:
            continue
        state_capacity = min(6, sum((51 - n * profile.event_width) // profile.state_width for n in occupancy))
        serial = [0, 0]
        schedule = []
        for head, pos in zip(heads, positions):
            if pos < 0:
                continue
            ue, seq, due = head
            end = ends[pos] + serial[pos] * 2160
            if end > due * archive.US:
                break
            serial[pos] += 1
            ok = None if radio is None else not radio.fails(ue, 2 * batch + pos, 1)
            schedule.append((ue, seq, pos, due, end, ok))
        else:
            for clock, values in best.items():
                if clock == 'keyed_radio' and not all(row[-1] for row in schedule):
                    continue
                for floor in range(state_capacity + 1):
                    if count > values[floor]:
                        values[floor] = count
                        examples[clock, floor] = schedule
                # When tied, show a witness with two states still in each slot if possible.
                if count == values[0] and occupancy == [2, 2]:
                    examples[clock, 0] = schedule
    return best, examples


def audit_episode(key, steps, attempts, journal):
    _, lag, seed, _ = key
    p = archive.p
    air = p.air
    profile = air.Profile.create('control', 7)
    assert (profile.state_width, profile.event_width, profile.lanes) == (9, 15, 1)
    state = p.harq.State(profile, p.harq.cross.Clock('freeze_500', notify_us=lag, freeze_us=500))
    radio = p.harq.Radio(seed + 100000, Fraction(7382, 82608), Fraction(1, 7380))
    arm = archive.indexed_arm(attempts, journal)
    assert all(ok == (not radio.fails(u, slot, attempt))
               for slot, u, _, _, _, attempt, _, ok in attempts if attempt)
    notices, _ = archive.public_messages(arm, steps, steps[-1][0])
    # Equal delivery times retain the physical order in the original port.
    notices = sorted(((time + (lag * air.US if msg[0] == 'radio' else 0), msg)
                      for time, msg in notices), key=lambda item: item[0])
    sources = defaultdict(list)
    states = {}
    for ue, seq, born, due, end, ok, _ in journal:
        if ue >= 12:
            sources[ue].append((seq, born, due, end, ok))
        else:
            assert born == seq * 10000 + ue // 6 * 5000 and due == born + 8000 and ok
            assert end == (born + 5500) * air.US + (ue % 6 + 1) * 1360
            states[ue, seq] = end
    assert len(states) == 1200 and sum(seq > 0 for ue, seq in states) == 1188
    counts = Counter(episodes=1, periodic=len(states), successive_windows=1188,
                     four_timely_now_too_late_next_from_public_bounds=0)
    example, joint_example = None, None
    trade_batches = []
    cursor = 0
    for batch, batch_steps in groupby(steps, key=lambda item: item[0]):
        cutoff = batch * air.CYCLE
        begin = cursor
        while cursor < len(notices) and notices[cursor][0] < cutoff:
            cursor += 1
        state.observe(cutoff + air.CONTROL, notices[begin:cursor])
        for _, micro, action, digest in batch_steps:
            assert state.history_digest.hex() == digest
            counts['public_decisions_verified'] += 1
            menu = {p.code(g): g for g in state.legal_actions()}
            assert all(g.ue >= 12 for g in menu.values())
            if micro == 0 and 2 <= batch < 200:
                counts['joint_source_batches'] += 1
                heads, certain_from_bounds = [], []
                early, next_early = (archive.prior.finish(2 * b) for b in (batch, batch + 1))
                for ue in sorted({g.ue for g in menu.values() if not g.retry}):
                    req = state.pending[ue]
                    min_due, max_due = req.low_us + 20000, req.high_us + 20000
                    if early <= min_due * air.US and max_due * air.US < next_early:
                        certain_from_bounds.append((ue, None, min_due))
                    for seq, born, due, _, _ in sources[ue]:
                        previous = arm['attempts'].get((ue, seq), [])
                        if (req.low_us <= born <= req.high_us and early <= due * air.US < next_early
                                and (not previous or previous[0][0] >= 2 * batch)):
                            heads.append((ue, seq, due))
                assert len(heads) == len({u for u, _, _ in heads})
                if len(certain_from_bounds) >= 4:
                    public_best, _ = batch_capacity(profile, batch, certain_from_bounds, None)
                    counts['four_timely_now_too_late_next_from_public_bounds'] += int(public_best['decode_assumed'][0] == 4)
                # Two events can always share a slot with two states, with the other
                # four states in the opposite slot. A physical trade needs at least three.
                if len(heads) >= 3:
                    best, assignments = batch_capacity(profile, batch, heads, radio)
                    for clock, value in best.items():
                        if value[0] > value[6]:
                            drop = 6 - max(floor for floor in range(7) if value[floor] == value[0])
                            counts[f'joint_{clock}_trade_batches'] += 1
                            counts[f'joint_{clock}_at_least_{drop}_states_for_max'] += 1
                            if clock == 'keyed_radio':
                                trade_batches.append(batch)
                                late_bounds = sum((state.pending[u].high_us + 20000) * air.US < next_early
                                                  for u, _, _ in heads)
                                counts['joint_keyed_four_latest_before_next'] += int(late_bounds >= 4)
                                counts[f'joint_keyed_events_{value[6]}_to_{value[0]}'] += 1
                                if joint_example is None:
                                    joint_example = dict(seed=seed, lag_us=lag, batch=batch, best_by_state_floor=value,
                                                         all_six=assignments[clock, 6], assignment=assignments[clock, 0],
                                                         fresh_bounds_us={u:[state.pending[u].low_us, state.pending[u].high_us]
                                                                          for u, _, _ in heads},
                                                         original_event_ues=[arm['rows'][s][1] for s in
                                                                             (2*batch,2*batch+1) if s in arm['rows']])
            # One original U0 commitment is kept. The three U1 states still fall inside
            # the finite source, and each has a preceding update of the very same flow.
            if micro == 1 and state.used == [1, 0] and 2 <= batch < 200:
                counts['last_u1_after_u0'] += 1
                slot = 2 * batch + 1
                first_end = archive.prior.finish(slot)
                second_end = air.wire_finish(first_end, False)
                next_end = archive.prior.finish(slot + 1)
                assert second_end == cutoff + 5514320 and next_end == cutoff + 10002160
                eligible = [g for g in menu.values() if g.slot == slot and not g.retry]
                if len(eligible) >= 2:
                    counts['two_public_fresh'] += 1
                    urgent, certified = [], []
                    possibly_last, definitely_too_late_next = 0, 0
                    for g in eligible:
                        req = state.pending[g.ue]
                        low_ns = (req.low_us + 20000) * air.US
                        high_ns = (req.high_us + 20000) * air.US
                        possibly_last += int(max(req.low_us + 20000, (second_end + air.US - 1) // air.US)
                                             <= min(req.high_us + 20000, (next_end - 1) // air.US))
                        definitely_too_late_next += int(second_end <= high_ns < next_end)
                        # The first positive SR in this interval may since have gone stale.
                        # A later head of that UE is never substituted for the indicated head.
                        heads = [row for row in sources[g.ue] if req.low_us <= row[1] <= req.high_us]
                        assert len(heads) <= 1
                        if not heads:
                            continue
                        seq, born, due, end, ok = heads[0]
                        earlier = arm['attempts'].get((g.ue, seq), [])
                        if earlier and earlier[0][0] < slot:
                            continue
                        if second_end <= due * air.US < next_end:
                            urgent.append(dict(ue=g.ue, seq=seq, birth_us=born, due_us=due,
                                               birth_bounds_us=[req.low_us, req.high_us],
                                               recorded_end_ns=end, recorded_timely=ok))
                            if low_ns >= second_end and high_ns < next_end:
                                certified.append(g.ue)
                    counts['two_public_possibly_last'] += int(possibly_last >= 2)
                    counts['two_public_latest_deadlines_before_next'] += int(definitely_too_late_next >= 2)
                    if len(urgent) >= 2:
                        counts['two_true_urgent'] += 1
                        counts['two_certified_urgent'] += int(len(certified) >= 2)
                        selected = next((h for h in urgent if action in menu and not menu[action].retry
                                         and menu[action].ue == h['ue'] and h['recorded_end_ns'] == first_end), None)
                        missed = [h for h in urgent if not h['recorded_timely']]
                        if selected and missed:
                            counts['one_received_another_missed'] += 1
                            can_decode = next((h for h in missed if not radio.fails(h['ue'], slot, 1)), None)
                            if can_decode:
                                counts['extra_would_decode_at_u1'] += 1
                            if can_decode and example is None:
                                ue = batch % 2 * 6 + 5  # outer U1 periodic lane, PRBs 18..26
                                seq = batch // 2
                                example = dict(seed=seed, lag_us=lag, batch=batch, u0_event_ue=arm['rows'][slot-1][1],
                                               periodic_ue=ue, periodic_seq=seq, previous_state_end_ns=states[ue,seq-1],
                                               state_end_ns=states[ue,seq], event_kept=selected, event_missed=can_decode,
                                               hypothetical_second_event_end_ns=second_end, earliest_deferred_end_ns=next_end)
            if action != p.STOP:
                state.commit(menu[action])
    counts['joint_keyed_successive_same_group_pairs'] = sum(b + 2 in trade_batches for b in trade_batches)
    return counts, example, joint_example, trade_batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Write the accounting file instead of printing JSON.')
    args = parser.parse_args()
    directory = archive.SOURCE
    # One original frozen policy/initialization on every source, evaluated under both
    # notification clocks of the primary failure reference. No search across methods.
    def selected(key, name):
        return key[0] == 'oai' and key[3] == 73 and name == 'vq'

    saved_steps = {tuple(key): steps for key, name, steps, _ in
                   archive.prior.records(directory / 'decisions.jsonl.gz') if selected(key, name)}
    totals, cases, seeds = defaultdict(Counter), {}, defaultdict(list)
    joint_cases, joint_batches = {}, defaultdict(dict)
    for key, name, _, attempts, journal in archive.prior.records(directory / 'continuous.jsonl.gz'):
        if not selected(key, name):
            continue
        lag, seed = key[1:3]
        counts, case, joint, batches = audit_episode(key, saved_steps.pop(tuple(key)), attempts, journal)
        totals[lag].update(counts)
        if case:
            seeds[lag].append(seed)
            cases.setdefault(lag, case)
        if joint:
            joint_batches[lag][seed] = batches
            joint_cases.setdefault(lag, joint)
    assert not saved_steps and all(totals[lag]['episodes'] == 24 for lag in (0, 500))
    result = dict(source=directory.name, method='vq', initialization=73, radio='oai',
                  counts=totals, source_seeds_with_extra_decode_witness=seeds,
                  first_example=cases, joint_batches_by_seed=joint_batches, joint_example=joint_cases)
    output = json.dumps(result, indent=2)
    if args.output is None:
        print(output)
    else:
        args.output.write_text(output + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
