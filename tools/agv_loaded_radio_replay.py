"""Fixed-phase uplink and TSN replay for two vehicles already carrying a load."""

from collections import Counter
from functools import lru_cache
import gzip
import json

from tools import check_agv_processing_calendar as calendar
from tools import check_agv_processing_retry as radio
from tools import review_agv_pid_public_history as pid_review


PHASE = 2_000_000
OFFSET = 1_625_000
EVAL_GENS = tuple(range(8, 14))
GENERATIONS = 20
SLOTS = calendar.service.STEPS
CARS = ('A', 'B')


def make_blocks():
    blocks = {}
    for ue, start in zip(CARS, (PHASE, PHASE + OFFSET)):
        waiting = []
        for gen in range(GENERATIONS):
            born = start + gen * calendar.FAST_PERIOD
            if gen % 4 == 0:
                waiting.extend(calendar.Frame(ue, f, born, calendar.ORD_BYTES) for f in range(1, 11))
            frames = tuple(calendar.pack(ue, born, calendar.ORD_BYTES, waiting))
            ready = (born + radio.D0 - 1) // radio.D0
            blocks[ue, gen] = radio.Block(ue, gen, ready, max(f.deadline for f in frames), frames)
            assert len(frames) == (9, 3, 1, 1)[gen % 4]
        assert not waiting
    return blocks


@lru_cache(maxsize=1)
def phase_actions():
    with gzip.open(pid_review.DEST / 'pid_public_review.json.gz', 'rt', encoding='utf8') as source:
        archive = json.load(source)
    actions = {}
    for row in archive['cases']:
        phase, offset, local_gen = map(int, row['case'].split('/'))
        if (phase, offset) == (PHASE, OFFSET):
            actions[EVAL_GENS[local_gen]] = row['predictions']['absolute_phase']['choices']['phase']
    assert set(actions) == set(EVAL_GENS)
    return actions


def _service_history(blocks, log, slot, gen):
    cutoff = slot * radio.D0
    public = radio.public_view(log, slot)
    decoded = [row for row in public if row[3] is True]
    ends = radio.all_ends(blocks, decoded)
    confirmed = [-1, -1]
    possible = [-1, -1]
    pending_slots = []
    for sent, key, _, outcome in public:
        ue, generation = key
        if generation >= gen or outcome is False:
            continue
        index = CARS.index(ue)
        if outcome is None:
            pending_slots.append(sent)
        elif ends[blocks[key].frames[0]] < cutoff:
            confirmed[index] = max(confirmed[index], generation)
        # Counts both a grant still awaiting CRC and a decoded sample queued at the gate.
        possible[index] = max(possible[index], generation)
    return confirmed, possible, pending_slots


def history_choice(policy, gen, confirmed, possible):
    if policy in CARS:
        return policy
    if policy == 'inflight' and possible[0] != possible[1]:
        return 'A' if possible[0] < possible[1] else 'B'
    if policy in ('receipt', 'inflight') and confirmed[0] != confirmed[1]:
        return 'A' if confirmed[0] < confirmed[1] else 'B'
    return phase_actions()[gen]


def replay(blocks, policy, *, world=None, focal=None, past=(0, 0), force=None, flip_slot=None):
    """Return the complete grant log and legal A-retry/B-first decision records.

    In a deterministic intervention, failures of the previous generation are
    assigned to transmissions issued before the nominal fork. Their CRCs may
    still be unpublished then. A natural radio replay uses the existing shared
    UE/slot/attempt tape and per-block Chase combination.
    """
    assert policy in ('phase', 'receipt', 'inflight', 'A', 'B')
    if world is not None and (focal is not None or flip_slot is not None or past != (0, 0)):
        raise ValueError('Natural and deterministic wireless conditions are separate.')
    if force is not None:
        assert force[0] in EVAL_GENS and force[1] in CARS
    if focal is not None:
        assert focal in EVAL_GENS and all(n in (0, 1, 5) for n in past)
        nominal_slot = radio.publish(blocks['A', focal].ready) // radio.D0 + 1

    fresh = sorted(blocks, key=lambda key: (blocks[key].frames[0].born, key[0]))
    retries = set()
    pending = []
    attempts = Counter()
    combined = Counter()
    deferred = None
    log, forks = [], []
    for slot in range(SLOTS):
        cutoff = slot * radio.D0
        while pending and radio.publish(pending[0][0]) < cutoff:
            _, key, attempt, ok = pending.pop(0)
            if not ok and attempt < 5:
                retries.add(key)
        retries = {key for key in retries if blocks[key].last_due > cutoff}
        fresh = [key for key in fresh if blocks[key].last_due > cutoff]
        ready_new = fresh[0] if fresh and blocks[fresh[0]].ready <= slot else None
        chosen = None
        if deferred is not None:
            if deferred in retries or (deferred in fresh and blocks[deferred].ready <= slot):
                chosen = deferred
            deferred = None
        if chosen is None and ready_new is not None:
            ue, gen = ready_new
            old = ('A', gen)
            if ue == 'B' and gen in EVAL_GENS and old in retries and attempts[old] == 1:
                confirmed, possible, pending_slots = _service_history(blocks, log, slot, gen)
                action = history_choice(policy, gen, confirmed, possible)
                if force is not None and force[0] == gen:
                    action = force[1]
                forks.append(dict(slot=slot, gen=gen, choice=action, confirmed=confirmed,
                                  possible=possible, pending_slots=pending_slots))
                chosen, deferred = (old, ready_new) if action == 'A' else (ready_new, old)
        if chosen is None:
            chosen = ready_new
            if chosen is None and retries:
                chosen = min(retries, key=lambda key: (blocks[key].frames[0].born, key[0]))
        if chosen is None:
            continue

        if chosen in fresh:
            fresh.remove(chosen)
        else:
            retries.remove(chosen)
        attempts[chosen] += 1
        number = attempts[chosen]
        ue, gen = chosen
        index = CARS.index(ue)
        if world is not None:
            combined[chosen] += world.actual[index, slot]
            chance = calendar.service.failure(combined[chosen])
            ok = bool(world.draws[index, slot, number - 1] >= chance)
        else:
            ok = True
            if focal is not None:
                prior_fault = gen == focal - 1 and slot < nominal_slot and number <= past[index]
                ok = not (prior_fault or (chosen == ('A', focal) and number == 1))
            if slot == flip_slot:
                ok = not ok
        row = (slot, chosen, number, ok)
        log.append(row)
        pending.append(row)
    assert not fresh and not retries and not pending
    return log, forks


def check_accounting(blocks, log):
    previous = {}
    for slot, key, attempt, ok in log:
        block = blocks[key]
        assert block.ready <= slot and block.last_due > slot * radio.D0
        if key in previous:
            last, count, prior_ok = previous[key]
            assert not prior_ok and attempt == count + 1 and radio.publish(last) < slot * radio.D0
        else:
            assert attempt == 1
        assert attempt <= 5
        previous[key] = (slot, attempt, ok)
    assert len({row[0] for row in log}) == len(log)
    ends = radio.all_ends(blocks, log)
    assert ends == radio.endpoint(blocks, log)
    admissions = [(radio.publish(s), (s, i)) for s, key, _, ok in log if ok
                  for i in range(len(blocks[key].frames))]
    independent = calendar.OLD['dispatch'](admissions)
    assert all(ends[frame] == independent[s, i] for s, key, _, ok in log if ok
               for i, frame in enumerate(blocks[key].frames))
    assert all(end <= SLOTS * radio.D0 for end in ends.values())


def selfcheck():
    blocks = make_blocks()
    legacy = radio.blocks_for(PHASE, OFFSET, 0)
    slot_shift = EVAL_GENS[0] * calendar.FAST_PERIOD // radio.D0
    for local_gen in (None, *range(radio.GENERATIONS)):
        for car in (('A',) if local_gen is None else CARS):
            focus = None if local_gen is None else ('A', local_gen)
            faults = set() if focus is None else {focus}
            old_log, _ = radio.simulate(legacy, faults, focus, car == 'A')
            focal = None if focus is None else EVAL_GENS[local_gen]
            log, _ = replay(blocks, car, focal=focal)
            check_accounting(blocks, log)
            middle = [(slot - slot_shift, (ue, gen - EVAL_GENS[0]), attempt, ok)
                      for slot, (ue, gen), attempt, ok in log if gen in EVAL_GENS]
            assert middle == old_log
            expected = radio.endpoint(legacy, old_log)
            actual = radio.all_ends(blocks, log)
            time_shift = slot_shift * radio.D0
            for frame, end in expected.items():
                translated = calendar.Frame(frame.ue, frame.flow, frame.born + time_shift, frame.payload)
                assert actual[translated] == end + time_shift
    return phase_actions()


if __name__ == '__main__':
    print('Translated legacy no-fault and 12 single-fault schedules and TSN exits match.', selfcheck())
