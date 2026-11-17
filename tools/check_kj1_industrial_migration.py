"""Reproduce the registered K-J1 industrial migration and paired rule audit."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import check_mixed_uplink_calendar as ref
from r20_6g_tsn.research.kj1_industrial_mixed_v1 import CYCLE, HORIZON, US, Episode, Profile
from r20_6g_tsn.research.kj1_industrial_rules_v1 import Rule

REGISTERED = [(p, s, mcs) for p in ('slow', 'control') for s in (0, 1) for mcs in (4, 7, 9)]
NEW = [('control', s, 7) for s in range(2, 6)]
BASELINES = ('oldest', 'last_service', 'newest', 'offline')
ADDITIONAL = ('interval', 'lookahead')
OUTPUT = ROOT / 'r20_6g_tsn/artifacts/kj1_industrial_mixed_migration_v1_20261113/results.json'


def equal(a, b, label):
    if a != b:
        raise ValueError(f'{label}: {str(a)[:250]} != {str(b)[:250]}')


def digest(items):
    data = json.dumps(items, separators=(',', ':'), sort_keys=True).encode('ascii')
    return hashlib.sha256(data).hexdigest()


def token(m):
    return f'{m.ue}/{m.seq}'


class OfflineReplay:
    """Evaluator only. This controller receives a schedule of UE/slot actions."""
    def __init__(self, timetable):
        self.schedule = defaultdict(list)
        for m, s in timetable.items():
            self.schedule[s // 2].append((m.ue, s))

    def choose(self, state):
        menu = {(a.ue, a.slot): a for a in state.legal_actions()}
        for decision in self.schedule[state.tick // CYCLE]:
            if decision[0] not in state.issued:
                if decision not in menu:
                    raise ValueError(f'unreplayable offline choice {decision}')
                return menu[decision]
        return None


class SingleBatchChange:
    def __init__(self, tick):
        self.tick = tick
        self.base = Rule('oldest')
        self.changed = Rule('last_service')

    def choose(self, state):
        return (self.changed if state.tick == self.tick else self.base).choose(state)


def execute(profile, messages, policy):
    episode = Episode(profile, messages, policy)
    checked_sr = 0
    while not episode.complete:
        index = episode.index
        episode.step()
        if index and not episode.complete:
            # Compare the public support with the actual UE head at its SR
            # snapshot from outside the controller. Include just-committed UEs.
            requests = dict(episode.public.pending)
            requests.update({u: r for u, (_, r) in episode.public.committed.items()})
            heads = episode.runtime.sr_heads[index - 1]
            equal(set(requests), set(heads), ('visible requests', index))
            for ue, m in heads.items():
                r = requests[ue]
                if not r.low_us <= m.born <= r.high_us:
                    raise ValueError(f'public support misses actual SR head {m}, {r}')
            checked_sr += len(heads)
    result = episode.result()
    equal(checked_sr, episode.runtime.resource['positive_sr'], 'all public support intervals checked')
    return episode, result


def reference_check(episode, events, states, name, bound):
    runtime = episode.runtime
    profile = runtime.profile
    trace = []
    plan = bound if name == 'offline' else None
    sent, empty, positives, cross_packet, max_run = ref.run_rule(
        events, profile.lanes, name, plan=plan, trace=trace)
    equal(runtime.trace, trace, 'all grants (including empty) and all SR identities per batch')
    equal(set(runtime.messages), set(states + events), 'private source denominator')
    messages_by_slot = defaultdict(list)
    expected = dict(sent)
    for m in states:
        expected[m] = 2 * (m.born // ref.CYCLE) + m.ue % 6 // 3
    equal(runtime.sent, expected, 'private identities at TX start')
    ready = [(ref.ready_at_slot(s), m) for m, s in expected.items()]
    for m, s in expected.items():
        equal(runtime.decoded[m], (ref.ready_at_slot(s) - 500) * US, ('RX', m))
        messages_by_slot[s].append(m)
    equal(runtime.egress.gated, ref.class_forward(ready), 'all gated FIFO frame finishes')
    equal(runtime.egress.always_open, ref.class_forward(ready, False), 'all open FIFO frame finishes')
    equal(runtime.resource['positive_sr'], positives, 'positive SR')
    equal(runtime.resource['empty_dg'], empty, 'empty DG')
    equal(runtime.max_run, max_run, 'longest SR run')
    equal(sum(ref.first_request(m) >= s // 2 for m, s in sent.items()), cross_packet, 'cross-packet grant')
    grant_rows = []
    for cycle, (grants, active) in enumerate(trace):
        offsets = Counter()
        for ue, slot in grants:
            rb = 3 * profile.state_width + offsets[slot] * profile.event_width
            grant_rows.append([cycle * 5000 + 500, ue, slot, rb, profile.event_width])
            offsets[slot] += 1
        both = messages_by_slot[2 * cycle] + messages_by_slot[2 * cycle + 1]
        state_count = sum(m.periodic for m in both)
        event_count = len(both) - state_count
        wanted = Counter(pdcch_reserved_cce=16, dci_cce=4 * len(grants), positive_sr=len(active),
                         sr_reserved_prb_symbols=24, cg_reserved_prb_symbols=6 * profile.state_width * 12,
                         cg_actual_prb_symbols=state_count * profile.state_width * 12,
                         dg_reserved_prb_symbols=len(grants) * profile.event_width * 12,
                         dg_actual_prb_symbols=event_count * profile.event_width * 12,
                         empty_dg=len(grants) - event_count)
        equal(runtime.batch_costs[cycle], wanted, ('per-batch resource', cycle))
    actual_rows = [[tick // US, ue, (start // CYCLE) * 2 + (start % CYCLE == 4500 * US), rb, width]
                   for (tick, ue, width, (start, _), _, _), rb in zip(episode.grant_log, runtime.dg_rbs, strict=True)]
    equal(actual_rows, grant_rows, 'control time, physical RB, width and UL slot')
    exact_public = []
    for cycle, (grants, active) in enumerate(trace):
        for slot in (2 * cycle, 2 * cycle + 1):
            successful = {m.ue for m in messages_by_slot[slot]}
            expected_ues = successful.union(u for u, s in grants if s == slot)
            ready_us = ref.ready_at_slot(slot)
            for ue in sorted(expected_ues):
                exact_public.append(((ready_us - 500) * US,
                                     ('radio', (ue, (ready_us - 1000) * US, ue in successful))))
        exact_public.append(((cycle + 1) * CYCLE,
                             ('sr', (cycle * CYCLE + 4500 * US, active, tuple(u for u, _ in grants)))))
    equal(runtime._public, exact_public, 'strict-before transport input and feedback contents')
    if name == 'offline':
        equal(sent, bound, 'offline schedule feasibility through same UE executor')


def outcomes(episode, results, oldest, details=None):
    r = episode.runtime
    ok = {m for m, (_, timely) in results.items() if timely and not m.periodic}
    status = [[m for m in sorted(results) if m.ue == u] for u in range(12)]
    status_ok = [sum(results[m][1] for m in flow) for flow in status]
    consecutive = [sum(not results[a][1] and not results[b][1] for a, b in zip(flow, flow[1:]))
                   for flow in status]
    rows = [[m.ue, m.seq, m.born, m.due, r.sent.get(m), r.decoded.get(m),
             end, r.egress.always_open.get(m), timely] for m, (end, timely) in sorted(results.items())]
    gate_flips = {token(m): dict(born_us=m.born, deadline_us=m.due, slot=r.sent[m],
                                 radio_ns=r.decoded[m], gated_ns=r.egress.gated[m],
                                 open_ns=r.egress.always_open[m])
                  for m, (_, t) in results.items() if
                  t != (m in r.egress.always_open and r.egress.always_open[m] <= m.due * US)}
    trace = [[c * 5000 + 500, grants, (c + 1) * 5000, active, dict(r.batch_costs[c])]
             for c, (grants, active) in enumerate(r.trace)]
    if details is not None:
        details.update(messages=rows, control_sr_resources=trace)
    return dict(event_ok=len(ok), status_ok_by_flow=status_ok, double_miss_by_flow=consecutive,
                gained=sorted(token(m) for m in ok - oldest), lost=sorted(token(m) for m in oldest - ok),
                event_misses=sorted(token(m) for m in results if not m.periodic and m not in ok),
                gate_flips=gate_flips, grants=len(episode.grant_log), resources=dict(r.resource),
                max_sr=r.max_run, batch_start_inflight=episode.public.max_inflight_at_control,
                messages_sha256=digest(rows), batch_sha256=digest(trace))


def cell(key, extra_rules, cell_result, details=None):
    traffic, seed, mcs = key
    states, events = ref.make_traffic(traffic, seed)
    sources = states + events
    profile = Profile.create(traffic, mcs)
    bound = ref.capacity_bound(events, profile.lanes)
    informed_upper = len(ref.capacity_bound(events, profile.lanes, own_request=False))
    upper = informed_upper if len(bound) == len(events) else min(informed_upper, len(events) - 1)
    cell_result.update(traffic=traffic, seed=seed, mcs=mcs, event_count=len(events), status_count=len(states),
                       lanes_per_slot=profile.lanes, offline_witness=len(bound), full_upper=upper)
    methods = cell_result.setdefault('methods', {})
    oldest = None
    for name in (('oldest',) + ADDITIONAL if extra_rules else BASELINES):
        policy = OfflineReplay(bound) if name == 'offline' else Rule(name)
        episode, results = execute(profile, sources, policy)
        if name in BASELINES:
            reference_check(episode, events, states, name, bound)
        if name == 'oldest':
            oldest = {m for m, (_, ok) in results.items() if ok and not m.periodic}
        detail = None if details is None else details.setdefault(name, {})
        row = outcomes(episode, results, oldest, detail)
        if name in methods:
            equal(methods[name], row, 'repeated oldest trajectory')
        methods[name] = row
        if row['event_ok'] > upper:
            raise ValueError('claimed upper bound violated')
    if not extra_rules:
        equal(methods['offline']['event_ok'], len(bound), 'all bound frames met actual deadlines')
    if extra_rules and key == ('control', 1, 7):
        tick = 640500 * US
        original, original_result = execute(profile, sources, Rule('oldest'))
        alt, result = execute(profile, sources, SingleBatchChange(tick))
        cycle = tick // CYCLE
        equal(original.runtime.trace[:cycle], alt.runtime.trace[:cycle], 'same preceding decisions and SR')
        changes = {token(m): [original_result[m][0], result[m][0]] for m in sources
                   if original_result[m] != result[m]}
        old_grants = original.runtime.trace[cycle][0]
        candidates = []
        for ue in original.runtime.trace[cycle - 1][1]:
            first = next((i for i in range(cycle - 1, -1, -1) if ue not in original.runtime.trace[i][1]), -1) + 1
            previous = max((t for m, t in original.runtime.decoded.items() if m.ue == ue and t < tick), default=None)
            candidates.append([ue, first * 5000 + 4500, previous // US if previous is not None else None])
        cell_result['single_batch'] = dict(control_us=tick // US, public_ue_first_sr_last_rx_us=candidates,
                                          oldest=old_grants, alternative=alt.runtime.trace[cycle][0],
                                          changed_finishes_ns=changes, endpoint=outcomes(alt, result, oldest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--details', type=Path, help='optional full message and batch JSON for all cells/methods')
    args = parser.parse_args()
    records, details = {}, {}
    started = time.monotonic()
    # No novel online rule is evaluated until all twelve original cells pass.
    for keys, extra_rules in ((REGISTERED, False), (NEW, False), (REGISTERED + NEW, True)):
        for key in keys:
            if time.monotonic() - started > 300:
                raise TimeoutError('registered five-minute audit budget')
            label = '/'.join(map(str, key))
            cell(key, extra_rules, records.setdefault(label, {}),
                 details.setdefault(label, {}) if args.details else None)
        print(f'completed {len(keys)} cells, additional rules={extra_rules}', flush=True)
    output = dict(identity='KJ1_INDUSTRIAL_MIXED_IDEAL_V1', cycles=HORIZON // CYCLE,
                  registered_cells=len(REGISTERED), new_development_cells=len(NEW), cells=list(records.values()))
    for path, data in ((args.output, output), (args.details, details)):
        if path:
            temp = path.with_suffix(path.suffix + '.tmp')
            temp.write_text(json.dumps(data, ensure_ascii=False, indent=None if path == args.details else 2) + '\n',
                            encoding='utf-8')
            temp.replace(path)
    print(f'registered audit elapsed {time.monotonic() - started:.2f} s')


if __name__ == '__main__':
    main()
