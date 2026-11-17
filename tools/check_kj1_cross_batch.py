"""Six registered K-J1 sources: compare causal cutoffs and single-batch changes."""
import argparse
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from r20_6g_tsn.research import kj1_industrial_mixed_v1 as base
from r20_6g_tsn.research.kj1_industrial_cross_batch_v1 import CLOCKS, Episode
from r20_6g_tsn.research.kj1_industrial_flow_profile_v1 import make_traffic
from r20_6g_tsn.research.kj1_industrial_rules_v1 import Rule
from tools.check_kj1_industrial_migration import SingleBatchChange, digest, token

ART = ROOT / 'r20_6g_tsn/artifacts'
OUTPUT = ART / 'kj1_industrial_cross_batch_v1_20261113/results.json'
PREVIOUS = ART / 'kj1_industrial_mixed_migration_v1_20261113/results.json'
CYCLES = base.HORIZON // base.CYCLE
PROFILE = base.Profile.create('control', 7)
RULES = ('oldest', 'last_service', 'interval', 'lookahead')


def equal(left, right, label):
    if left != right:
        raise AssertionError(f'{label}: {str(left)[:150]} != {str(right)[:150]}')


@lru_cache(maxsize=2*CYCLES)
def finish(slot):
    ready = (slot // 2 + 1) * base.CYCLE + slot % 2 * base.SLOT
    return base.wire_finish(ready, False)


class Change:
    """A fixed assignment in one batch; subsequent actions use the original rule."""
    def __init__(self, cycle, assignments, *, continuation=None):
        self.cycle, self.assignments = cycle, assignments
        self.continuation = continuation if continuation is not None else Rule('oldest')

    def choose(self, state):
        if state.tick // base.CYCLE != self.cycle:
            return self.continuation.choose(state)
        menu = {(a.ue, a.slot % 2): a for a in state.legal_actions()}
        return next((menu[pair] for pair in self.assignments if pair[0] not in state.issued), None)


def physical(clock, messages, policy):
    ep = Episode(PROFILE, messages, policy, clock)
    batches, first_seen = [], {}
    while not ep.complete:
        cycle = ep.index
        ep.step()
        if ep.complete:
            continue
        st = ep.public
        cutoff = st.tick - clock.freeze_us * base.US
        sr = (cutoff - 1) // base.CYCLE - 1
        unresolved = [g.ue for g in st.inflight_at_start]
        pending = st.pending_at_start
        eligible = tuple(sorted(set(pending) - set(unresolved)))
        for ue in eligible:
            msg = ep.runtime.sr_heads[sr][ue]  # evaluator only
            first_seen.setdefault(msg, cycle)
            req = st.pending.get(ue) or st.committed[ue][1]
            if not req.low_us <= msg.born <= req.high_us:
                raise ValueError('visible request support missed its source')
        batches.append((eligible, tuple(unresolved), st.periodic_inflight_at_start,
                        len(set(unresolved) & set(pending))))
    result = ep.result()
    ok = {m for m, (_, t) in result.items() if t and not m.periodic}
    miss = [m for m in messages if not m.periodic and m not in ok]
    earliest = {}
    for m in miss:
        cycle = first_seen.get(m)
        case = 'never_identified' if cycle is None else (
            'too_late_at_first_visible' if finish(2 * cycle) > m.due * base.US else 'timely_slot_at_first_visible')
        earliest[token(m)] = [case, cycle]
    summary = dict(ok=len(ok), status_ok_by_flow=[sum(t for m, (_, t) in result.items() if m.ue == u)
                                                  for u in range(12)],
                   misses=earliest, grants=len(ep.grant_log), empty=ep.runtime.resource['empty_dg'],
                   resource=dict(ep.runtime.resource), max_sr=ep.runtime.max_run,
                   pending_crc_events=sum(bool(x[1]) for x in batches),
                   pending_crc_event_count=sum(len(x[1]) for x in batches),
                   pending_crc_periodic=sum(bool(x[2]) for x in batches),
                   pending_crc_any=sum(bool(x[1] or x[2]) for x in batches),
                   prior_event_and_choice=sum(bool(x[1]) and bool(x[0]) for x in batches),
                   repeated_pending_ue=sum(x[3] for x in batches),
                   gate_flips=[token(m) for m, (_, timely) in result.items()
                               if timely != (m in ep.runtime.egress.always_open and
                                             ep.runtime.egress.always_open[m] <= m.due * base.US)],
                   batch_sha=digest(ep.runtime.trace),
                   endpoint_sha=digest([(token(m), *result[m]) for m in sorted(messages)]))
    # All 100 source messages must be timely per flow for a zero double-miss assertion.
    summary['double_miss_by_flow'] = [sum((not result[a][1]) and (not result[b][1])
                                          for a,b in zip(flow, flow[1:]))
                                      for flow in ([m for m in sorted(messages) if m.ue == u] for u in range(12))]
    return ep, result, ok, batches, summary


@dataclass
class Prefix:
    sent: int
    timely: int
    empty: int
    grants: int
    positive: int
    pending: dict
    last_issue: tuple
    snapshots: tuple


class Calendar:
    """Event-only MCS-7 equivalence for branching. One event per UL slot.

    CG/PDCCH/SR resources and FIFO service are fixed. CPU cost is reduced by
    caching private head lookups and copying only the oldest-rule prefix. The
    independent full executor verifies the actual baseline and improved samples.
    """
    def __init__(self, events, lag):
        self.events, self.lag = events, lag
        streams = [[(m.born, i) for i, m in enumerate(events) if m.ue == u] for u in base.EVENT_UES]
        births = [[b for b, _ in flow] for flow in streams]

        def heads(tick):
            row = {}
            for ue, flow, times in zip(base.EVENT_UES, streams, births):
                j = bisect_right(times, tick) - 1
                if j >= 0 and events[flow[j][1]].due > tick:
                    row[ue] = flow[j][1]
            return row

        self.slot_heads = [heads(c * 5000 + d) for c in range(CYCLES) for d in (4000, 4500)]
        self.ends = [finish(slot) for slot in range(2 * CYCLES)]
        self.timely_slots = [{i for i in row.values() if self.ends[s] <= events[i].due * base.US}
                             for s, row in enumerate(self.slot_heads)]
        self.prefixes = []
        self.menus = []
        self.trace = []
        self.slots = {}
        self.base = self.run()

    def run(self, changed_cycle=None, new_grants=()):
        start = changed_cycle or 0
        initial = (self.prefixes[start] if changed_cycle is not None else
                   Prefix(0, 0, 0, 0, 0, {}, (-1,) * 24, ((), ())))
        sent, timely, empty, grants, positive = initial.sent, initial.timely, initial.empty, initial.grants, initial.positive
        pending, last, snaps = dict(initial.pending), list(initial.last_issue), initial.snapshots
        for cycle in range(start, CYCLES):
            if changed_cycle is None:
                self.prefixes.append(Prefix(sent, timely, empty, grants, positive, pending.copy(), tuple(last), snaps))
            visible = cycle - self.lag
            eligible = {u: pending.get(u, visible) for u in snaps[-self.lag] if last[u] <= visible}
            usual = tuple((u, offset) for offset, u in enumerate(sorted(eligible, key=lambda u: (eligible[u], u))[:2]))
            plan = new_grants if cycle == changed_cycle else usual
            pending = eligible
            for ue, offset in plan:
                if ue not in pending:
                    raise ValueError('unavailable UE in diagnostic')
                del pending[ue]
                last[ue] = cycle
                slot = cycle * 2 + offset
                i = self.slot_heads[slot].get(ue)
                if i is None or sent & (1 << i):
                    empty += 1
                else:
                    sent |= 1 << i
                    if i in self.timely_slots[slot]:
                        timely |= 1 << i
                    if changed_cycle is None:
                        self.slots[self.events[i]] = slot
            grants += len(plan)
            active = tuple(u for u, i in self.slot_heads[2 * cycle + 1].items()
                           if last[u] != cycle and not sent & (1 << i))
            positive += len(active)
            snaps = snaps[1], active
            if changed_cycle is None:
                self.menus.append(tuple(sorted((*pending, *(u for u, _ in plan)))))
                self.trace.append((tuple((u, 2 * cycle + offset) for u, offset in plan), active))
        return timely, sent, grants, empty, positive

    def ids(self, mask):
        return [token(m) for i, m in enumerate(self.events) if mask & (1 << i)]

    def check(self, ep, ok, metrics, expected, whole=False):
        timely, sent, grants, empty, positive = expected
        equal(set(self.ids(timely)), {token(m) for m in ok}, 'all timely identities')
        equal(set(self.ids(sent)), {token(m) for m in ep.runtime.decoded if not m.periodic}, 'all decoded identities')
        equal((grants, empty, positive), (metrics['grants'], metrics['empty'], metrics['resource']['positive_sr']),
              'grants, empty and SR')
        if whole:
            equal(self.trace, ep.runtime.trace, 'all baseline grants and SR')
            equal(self.slots, {m: s for m, s in ep.runtime.sent.items() if not m.periodic}, 'baseline UL slots')
            for m, s in self.slots.items():
                equal(self.ends[s], ep.runtime.egress.gated[m], 'actual egress time')


def alternatives(menu, count):
    if count == 1:
        return [((ue, slot),) for ue in menu for slot in (0, 1)]
    if count == 2:
        return [((a, 0), (b, 1)) for a, b in permutations(menu, 2)]
    return []


def branch_audit(calendar, batches, clock, messages, old_ep, old_result, cache, end_limit):
    counts = Counter()
    gained_union, net_union = set(), set()
    changes, verified = [], None
    base_ok, _, base_grants, base_empty, base_sr = calendar.base
    for cycle, (menu, unknown_event, unknown_state, _) in enumerate(batches):
        if time.monotonic() > end_limit:
            raise TimeoutError(f'ten-minute probe stopped before cycle {cycle}')
        equal(menu, calendar.menus[cycle], 'per-UE eligibility')
        if not (unknown_event or unknown_state):
            continue
        original = tuple((u, s % 2) for u, s in calendar.trace[cycle][0])
        plans = [p for p in alternatives(menu, len(original)) if p != original]
        counts['batches_with_alternative'] += bool(plans)
        for plan in plans:
            key = cycle, plan
            if key not in cache:
                cache[key] = calendar.run(cycle, plan)
            ans = cache[key]
            ok, _, grants, empty, sr = ans
            gained, lost = calendar.ids(ok & ~base_ok), calendar.ids(base_ok & ~ok)
            counts['alternatives'] += 1
            if not gained and not lost:
                counts['same_timely_set'] += 1
                continue
            delta = len(gained) - len(lost)
            counts['net_positive' if delta > 0 else ('net_negative' if delta < 0 else 'redistribution')] += 1
            gained_union.update(gained)
            item = dict(cycle=cycle, original=original, alternative=plan, previous_unknown_event=unknown_event,
                        previous_unknown_periodic=unknown_state, gained=gained, lost=lost,
                        grant_delta=grants-base_grants, empty_delta=empty-base_empty, sr_delta=sr-base_sr,
                        dg_reserved_prb_symbols_delta=(grants-base_grants)*180,
                        dg_actual_prb_symbols_delta=(grants-empty-base_grants+base_empty)*180)
            changes.append(item)
            if delta > 0:
                net_union.update(gained)
                # Prefer an example where at least one previous event grant is unresolved.
                if verified is None or (unknown_event and not verified['previous_unknown_event']):
                    ep, result, p_ok, _, metrics = physical(clock, messages, Change(cycle, plan))
                    calendar.check(ep, p_ok, metrics, ans)
                    equal(old_ep.runtime.trace[:cycle], ep.runtime.trace[:cycle], 'identical grant prefix')
                    if not all(v == 100 for v in metrics['status_ok_by_flow']):
                        raise ValueError('changed periodic contract')
                    verified = dict(item, actual_changed_ns=[
                        [token(m), m.born, m.due, old_result[m][0], result[m][0]]
                        for m in messages if old_result[m] != result[m]],
                        full_result_sha=metrics['endpoint_sha'])
    return dict(counts=dict(counts), rescue_union=sorted(gained_union), rescue_on_net_gain_union=sorted(net_union),
                changes=changes, verified_witness=verified)


class WitnessSchedule:
    def __init__(self, assignments):
        self.by_cycle = {}
        self.number_requested = len(assignments)
        for slot, msg in assignments.items():
            self.by_cycle[(slot // 2, msg.ue)] = slot

    def choose(self, state):
        cycle = state.tick // base.CYCLE
        return next((g for g in state.legal_actions() if self.by_cycle.get((cycle, g.ue)) == g.slot), None)


class ScreenSwaps:
    """Register eligible swaps using only the public birth bounds and slots."""
    def __init__(self):
        self.rule = Rule('lookahead')
        self.checked, self.selected = set(), {}
        self.evidence = {}

    def choose(self, state):
        action = self.rule.choose(state)
        cycle = state.tick // base.CYCLE
        if cycle in self.checked or action is None:
            return action
        self.checked.add(cycle)
        plan = self.rule.plan
        if len(plan) != 2 or not (state.inflight_at_start or state.periodic_inflight_at_start):
            return action
        first = (finish(2 * cycle) + base.US - 1) // base.US - 20000
        last = (finish(2 * cycle + 1) + base.US - 1) // base.US - 20000 - 1
        if any(max(state.pending[g.ue].low_us, first) <= min(state.pending[g.ue].high_us, last)
               for g in plan):
            self.selected[cycle] = tuple((g.ue, g.slot % 2) for g in plan)
            self.evidence[cycle] = dict(previous_unknown_event=[g.ue for g in state.inflight_at_start],
                requests=[dict(ue=g.ue, first_us=state.pending[g.ue].first_us, low_us=state.pending[g.ue].low_us,
                               high_us=state.pending[g.ue].high_us, last_rx_us=state.last_rx.get(g.ue))
                          for g in plan])
        return action


def match_slots(events, lag, allow_old_sr):
    """Maximum cardinality matching under a relaxation of SR service/suppression."""
    occupied = {}
    for msg in sorted(events, key=lambda m: (m.due, m.ue, m.seq)):
        first_sr = max(0, (msg.born - 4500 + 4999) // 5000)
        first_cycle = first_sr + lag if not allow_old_sr else max(0, (msg.born - 4500) // 5000)
        for slot in range(2 * first_cycle, 2 * CYCLES):
            if finish(slot) > msg.due * base.US:
                break
            start = slot//2 * 5000 + 4000 + slot%2 * 500
            if start >= msg.born and slot not in occupied:
                occupied[slot] = msg
                break
    return occupied


def sample_compatible_upper(events, lag):
    """A timely TB needs a real live UE head at the snapshot driving this DCI.

    There is less than one minimum event interval from snapshot to PUSCH.
    Hence only this message or its immediate predecessor can have supplied SR.
    Ignoring grant suppression and permitting simultaneous eligibility makes
    this a cardinality upper bound, even with stale SR carrying a new head.
    """
    streams = {(m.ue, m.seq): m for m in events}
    edges = {}
    for msg in events:
        prior = streams.get((msg.ue, msg.seq - 1))
        allowed = []
        for slot in range(2 * lag, 2 * CYCLES):
            cycle = slot // 2
            start = cycle * 5000 + 4000 + 500 * (slot % 2)
            if finish(slot) > msg.due * base.US:
                break
            if start < msg.born:
                continue
            sample = (cycle - lag) * 5000 + 4500
            if msg.born <= sample or (prior and prior.born <= sample < prior.due):
                allowed.append(slot)
        edges[msg] = allowed
    owners = {}

    def assign(msg, tried):
        for slot in edges[msg]:
            if slot in tried:
                continue
            tried.add(slot)
            if slot not in owners or assign(owners[slot], tried):
                owners[slot] = msg
                return True
        return False

    for msg in events:
        assign(msg, set())
    return len(owners)


def check_strong_rule(clock, events, messages, reference, end_limit):
    public_rule = ScreenSwaps()
    original, results, ok, _, metrics = physical(clock, messages, public_rule)
    equal(reference['endpoint_sha'], metrics['endpoint_sha'], 'strong reference')
    own = match_slots(events, 2, False)
    informed = len(match_slots(events, 2, True))
    sampled = sample_compatible_upper(events, 2)
    # If T messages are timely, at most N-T distinct successors can borrow a
    # still-pending predecessor's request: issuing another grant after its SR
    # consumes that SR, and an unserved predecessor expires by the next birth.
    # Removing those borrowed-SR successes leaves a feasible own-SR matching.
    borrowed_loss_bound = (len(events) + len(own)) // 2
    upper = min(informed, sampled, borrowed_loss_bound)
    _, _, witness_ok, _, wm = physical(clock, messages, WitnessSchedule(own))
    row = dict(reference_ok=len(ok), own_sr_matching=len(own), relaxed_upper=upper,
               sampled_head_upper=sampled, informed_upper=informed, borrowed_loss_upper=borrowed_loss_bound,
               witness_grants=wm['grants'], witness_event_ok=len(witness_ok),
               witness_empty=wm['empty'], planned_entries=len(own),
               witness_status_ok=wm['status_ok_by_flow'],
               witness_gained=sorted(token(m) for m in witness_ok - ok),
               witness_lost=sorted(token(m) for m in ok - witness_ok),
               screened_cases=len(public_rule.selected), changes=[], outcome_counts=Counter())
    if max(len(witness_ok), len(ok)) > upper:
        raise ValueError('upper bound violated')
    for cycle, plan in public_rule.selected.items():
        if time.monotonic() > end_limit:
            raise TimeoutError(f'strong-rule swap budget before cycle {cycle}')
        swapped = tuple(sorted(((u, 1 - offset) for u, offset in plan), key=lambda pair: pair[1]))
        policy = Change(cycle, swapped, continuation=Rule('lookahead'))
        ep, changed, after, _, am = physical(clock, messages, policy)
        equal(original.runtime.trace[:cycle], ep.runtime.trace[:cycle], 'strong-rule pre-intervention prefix')
        equal(am['status_ok_by_flow'], metrics['status_ok_by_flow'], 'periodic contract after swap')
        gained, lost = after-ok, ok-after
        delta = len(gained) - len(lost)
        category = ('net_positive' if delta > 0 else 'net_negative' if delta < 0 else
                    'redistribution' if gained else 'same_set')
        row['outcome_counts'][category] += 1
        if gained or lost:
            row['changes'].append(dict(cycle=cycle, original=plan, alternate=swapped,
                public_before=public_rule.evidence[cycle],
                changed_timeliness=[[token(m), m.born, m.due, results[m][0], changed[m][0]] for m in sorted(gained|lost)],
                gained=sorted(token(m) for m in gained), lost=sorted(token(m) for m in lost),
                grant_delta=am['grants']-metrics['grants'], empty_delta=am['empty']-metrics['empty'],
                sr_delta=am['resource']['positive_sr']-metrics['resource']['positive_sr']))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    previous = {c['seed']:c for c in json.loads(PREVIOUS.read_text(encoding='utf-8'))['cells']
                if c['traffic']=='control' and c['mcs']==7}
    start = time.monotonic()
    records = []
    for seed in range(6):
        states, events = make_traffic('control', seed)
        messages = states + events
        calendars = {lag:Calendar(events, lag) for lag in (1, 2)}
        caches = {1:{}, 2:{}}
        for clock in CLOCKS:
            lag = 2 if clock.freeze_us else 1
            calendar = calendars[lag]
            own_solo = [token(m) for m in events
                        if finish(2*(max(0, (m.born - 4500 + 4999)//5000) + lag)) > m.due * base.US]
            row = dict(seed=seed, clock=clock.name, events=len(events), own_sr_no_solo_position=own_solo, methods={})
            for name in RULES:
                ep, result, ok, batches, metrics = physical(clock, messages, Rule(name))
                row['methods'][name] = metrics
                if clock.name=='original':
                    prior = previous[seed]['methods'][name]
                    equal((metrics['ok'], metrics['grants'], {token(m) for m in events if m not in ok}),
                          (prior['event_ok'], prior['grants'], set(prior['event_misses'])), 'registered predecessor')
                    equal(ep.runtime.resource, Counter(prior['resources']), 'predecessor resources')
                if name=='oldest':
                    oldest = ok
                    calendar.check(ep, ok, metrics, calendar.base, whole=True)
                    row['branches'] = branch_audit(calendar, batches, clock, messages, ep, result,
                                                    caches[lag], start + 600)
                    if seed == 1:
                        tick = 640500 * base.US
                        alt, ar, other, _, am = physical(clock, messages, SingleBatchChange(tick))
                        cy = tick // base.CYCLE
                        equal(alt.runtime.trace[:cy], ep.runtime.trace[:cy], 'history swap prefix')
                        row['history_swap'] = dict(old=ep.runtime.trace[cy][0], new=alt.runtime.trace[cy][0],
                            inflight_event=batches[cy][1], inflight_periodic=batches[cy][2],
                            gains=sorted(token(m) for m in other-oldest), losses=sorted(token(m) for m in oldest-other),
                            changed_ns=[[token(m), result[m][0], ar[m][0]] for m in messages if result[m]!=ar[m]],
                            grant_delta=am['grants']-metrics['grants'])
                metrics['gains'] = sorted(token(m) for m in ok-oldest)
                metrics['losses'] = sorted(token(m) for m in oldest-ok)
                if name == 'lookahead':
                    lookahead_ok = ok
            if clock.name == 'freeze_500':
                row['strong_rule_check'] = check_strong_rule(clock, events, messages, row['methods']['lookahead'],
                                                            start + 600)
            if clock.name in ('original', 'freeze_500'):
                _, _, combined_ok, _, cm = physical(clock, messages, Rule('lookahead_history'))
                cm['gains_vs_lookahead'] = sorted(token(m) for m in combined_ok-lookahead_ok)
                cm['losses_vs_lookahead'] = sorted(token(m) for m in lookahead_ok-combined_ok)
                row['history_tie_control'] = cm
            records.append(row)
        print('validated seed', seed, flush=True)
    args.output.write_text(json.dumps(records, separators=(',',':')) + '\n', encoding='utf-8')
    print(f'completed in {time.monotonic()-start:.1f} seconds')


if __name__ == '__main__':
    main()
