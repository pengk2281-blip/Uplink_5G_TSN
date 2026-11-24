"""Paired first-access accounting using only broadcast openings at the UE."""
import argparse
import gzip
import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from r20_6g_tsn.research import jf_industrial_mixed_access_v1 as air
from r20_6g_tsn.research.jf_crossframe_budget_v1 import BudgetPlanner
from r20_6g_tsn.research.jf_crossframe_evaluation_v1 import _coverage_margin
from r20_6g_tsn.research.jf_crossframe_signal_v1 import make_clock_profile
from r20_6g_tsn.research.jf_ctu_radio_v1 import _settle_rb
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import build_workload, cqf_settle, periodic_calendar
from tools.replay_jf_ctu_allocation import DESIGN, HORIZON, OUTCOME_FIELDS
from tools.replay_jf_industrial_mixed import ROOT, canonical, file_hash, write_row, zipped_rows


ART = ROOT / 'r20_6g_tsn/artifacts'
OLD = ART / 'jf_ctu_allocation_v1'
DEST = ART / 'jf_deferred_first_access_v1'
ARMS = ('fixed', 'debt', 'wait_clock', 'wait_history')
CONTRASTS = (('fixed', 'wait_clock'), ('debt', 'wait_history'), ('wait_clock', 'wait_history'))


def first_attempts(packets, frame, slot, radio):
    choices = defaultdict(lambda: defaultdict(list))
    for msg in packets:
        rb, code = air._contention_choice(msg, radio, frame, slot, range(air.RBS))
        choices[rb][code].append(msg)
    attempts = []
    for rb, by_code in sorted(choices.items()):
        received, _, _, _ = _settle_rb(frame, slot, rb, by_code, radio)
        attempts.extend(received)
    return attempts, len(choices)


def roll(source, radio, profile, planner, name):
    waiting = name.startswith('wait')
    online = name in ('debt', 'wait_history')
    messages = {m.mid: m for m in source}
    by_slot = defaultdict(list)
    for msg in source:
        if msg.kind == 'event':
            by_slot[air.access_frame_slot(msg.ready_ns)].append(msg)
    # pending is UE-local. The scheduler's only feedback is previous_decodes.
    pending, outcomes, frames = [], {}, []
    prior, served = {}, 0
    counts = Counter()
    for frame in range(HORIZON):
        freeze = (frame - 1) * air.FRAME_NS + air.FREEZE_OFFSET_NS
        if prior and (frame - 1) * air.FRAME_NS + air.OBSERVATION_OFFSET_NS >= freeze:
            raise ValueError('feedback unavailable at decision')
        prices = profile.current_costs(frame, prior) if online else None
        grants, served = planner.choose_frame(frame, served, prices)
        closed = {tile // air.RBS for tile in grants}
        decodes = {}
        frames.append(dict(grants=sorted(grants.items()), prior=prior, freeze_ns=freeze))
        counts['protected_groups'] += len(closed)
        for tile, mid in grants.items():
            msg = messages[mid]
            slot, rb = divmod(tile, air.RBS)
            if mid in outcomes or msg.ready_ns > frame * air.FRAME_NS + slot * air.SLOT_NS:
                raise ValueError('invalid periodic service')
            ok = _coverage_margin(radio, msg.ue, frame, tile) >= 1
            ingress = air.gateway_ingress_ns(frame, tile) if ok else None
            why = 'decoded' if ok else 'sinr'
            outcomes[mid] = [frame, slot, rb, None, why, ingress, None, why]
        for slot in range(air.DATA_SLOTS):
            incoming = by_slot.pop((frame, slot), ())
            if not waiting and slot in closed:
                for m in incoming:
                    outcomes[m.mid] = [frame, slot, None, None, 'pool_closed', None, None, 'pool_closed']
                continue
            pending.extend(incoming)
            now_ns = frame * air.FRAME_NS + slot * air.SLOT_NS
            selected, keep, active_ues = [], [], set()
            for m in sorted(pending, key=lambda p: (p.generated_ns, p.mid)):
                if m.ready_ns >= now_ns:
                    raise ValueError('premature first attempt')
                if waiting and now_ns >= m.deadline_ns:
                    outcomes[m.mid] = [None, None, None, None, 'expired_unsent', None, None, 'expired_unsent']
                elif slot in closed or (waiting and m.ue in active_ues):
                    keep.append(m)
                    if slot not in closed:
                        counts['same_ue_deferrals'] += 1
                else:
                    active_ues.add(m.ue)
                    selected.append(m)
            pending = keep
            if slot in closed:
                continue
            attempts, occupied = first_attempts(selected, frame, slot, radio)
            counts['event_occupied_rb'] += occupied
            counts['event_attempts'] += len(attempts)
            decodes[slot] = sum(a.success for a in attempts)
            for a in attempts:
                if a.mid in outcomes:
                    raise ValueError('first attempt sent twice')
                m = messages[a.mid]
                eligible = air.access_frame_slot(m.ready_ns)
                counts['deferred_attempts'] += (frame, slot) != eligible
                counts['deferred_across_frame'] += frame > eligible[0]
                outcomes[a.mid] = [frame, slot, a.rb, a.signature, a.reason, a.ready_ns, None, a.reason]
        prior = decodes
    if pending or by_slot or outcomes.keys() != messages.keys():
        raise ValueError('incomplete settlement')
    receipts = cqf_settle((messages[mid], r[5]) for mid, r in outcomes.items() if r[5] is not None)
    for mid, receipt in receipts.items():
        outcomes[mid][6:] = [receipt.completion_ns, receipt.reason]
    costs = dict(counts, all_rb=16 * HORIZON, open_rb=4 * (4 * HORIZON - counts['protected_groups']),
                 occupied_rb=served + counts['event_occupied_rb'], periodic_grants=served,
                 periodic_result_entries=served, signalling_slots=3 * HORIZON, guard_slots=HORIZON,
                 frame_configurations=HORIZON, anonymous_summaries=HORIZON, menu_bits=4 * HORIZON,
                 added_identity_reports=0, added_grants=0, added_result_entries=0, retransmissions=0)
    if counts['protected_groups'] != 616 or served != 1757:
        raise ValueError('resource budget changed')
    flows = {}
    reasons, crossed, deferred = Counter(), Counter(), Counter()
    for m in source:
        f, slot, _, _, _, _, end, reason = outcomes[m.mid]
        if m.kind == 'periodic':
            row = flows.setdefault(m.ue, dict(total=0, timely=0, max_ns=None))
            row['total'] += 1
            row['timely'] += reason == 'on_time'
            if end is not None:
                row['max_ns'] = max(row['max_ns'] or 0, end - m.generated_ns)
        else:
            reasons[reason] += 1
            nominal = air.access_frame_slot(m.ready_ns)
            if f is not None and (f, slot) != nominal:
                deferred[reason] += 1
                if f > nominal[0]:
                    crossed[reason] += 1
        if (end is not None and end <= m.deadline_ns) != (reason == 'on_time'):
            raise ValueError('endpoint mismatch')
    return outcomes, frames, dict(costs=costs, flows=flows, event_reasons=dict(reasons),
                                 delayed_first_outcomes=dict(deferred), crossed_frame_outcomes=dict(crossed))


def run_seed(family, seed, radio, frozen, profile, planner, msg_log, frame_log):
    source = build_workload(family, seed)
    if len(source) != len(frozen) or {m.mid for m in source} != frozen.keys():
        raise ValueError('different traffic source')
    outcomes, frames, stats = {}, {}, {}
    for name in ARMS:
        outcomes[name], frames[name], stats[name] = roll(source, radio, profile, planner, name)
        if name in ('fixed', 'debt') and any(outcomes[name][mid] != r['outcomes'][name]
                                             for mid, r in frozen.items()):
            raise ValueError(f'archived per-message reproduction mismatch: {seed} {name}')
    for frame in range(HORIZON):
        write_row(frame_log, dict(seed=seed, frame=frame, arms={a:frames[a][frame] for a in ARMS}))
    transitions = {f'{a}_to_{b}':Counter() for a,b in CONTRASTS}
    for m in source:
        rows = {a:outcomes[a][m.mid] for a in ARMS}
        write_row(msg_log, dict(seed=seed, mid=m.mid, kind=m.kind, ue=m.ue, generated_ns=m.generated_ns,
                                deadline_ns=m.deadline_ns, arms=rows))
        if m.kind != 'event':
            continue
        for a,b in CONTRASTS:
            transitions[f'{a}_to_{b}'][rows[a][7] + ' -> ' + rows[b][7]] += 1
    return dict(family=family, seed=seed, radio=radio, arms=stats, transitions=transitions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEST)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    files = ['messages.jsonl.gz', 'frames.jsonl.gz', 'results.json']
    if any((out / f).exists() for f in files):
        raise FileExistsError('Choose an unused output directory')
    registration = DEST / 'registration.json'
    calibration = ART / 'jf_crossframe_budget_v1/calibration.json'
    trace = OLD / 'messages.jsonl.gz'
    old_run = json.loads((OLD / 'run.json').read_bytes())
    verify = old_run['inputs']
    if any(file_hash(ROOT / k) != v for k,v in verify.items() if k.endswith('.py')) or (
        file_hash(trace) != old_run['results'][trace.name] or
        file_hash(calibration) != verify[calibration.relative_to(ROOT).as_posix()]
    ):
        raise ValueError('frozen model, trace or calibration changed')
    inputs = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in
              (calibration, trace, OLD / 'run.json', registration, Path(__file__).resolve())}
    model = json.loads(calibration.read_bytes())
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        results = []
        with gzip.open(trace, 'rt', encoding='utf8') as raw, zipped_rows(stage / files[0]) as mf, zipped_rows(stage / files[1]) as ff:
            seeds = groupby(map(json.loads, raw), key=lambda r:r['seed'])
            for family in ('beta', 'poisson'):
                profile = make_clock_profile(model, family, HORIZON)
                planner = BudgetPlanner(periodic_calendar(), HORIZON, profile.costs)
                for fam, seed, radio in DESIGN:
                    if fam != family:
                        continue
                    actual, group = next(seeds)
                    if actual != seed:
                        raise ValueError('unpaired seed')
                    results.append(run_seed(family, seed, radio, {r['mid']:r for r in group},
                                            profile, planner, mf, ff))
                    print(f'{seed} settled', flush=True)
            if next(seeds, None) is not None:
                raise ValueError('unexpected extra sources')
        hashes = {f:file_hash(stage / f) for f in files[:2]}
        result = dict(inputs=inputs, trace_hashes=hashes, outcome_fields=OUTCOME_FIELDS, results=results)
        (stage / files[2]).write_text(canonical(result) + '\n', encoding='utf8')
        for f in files:
            (stage / f).replace(out / f)


if __name__ == '__main__':
    main()
