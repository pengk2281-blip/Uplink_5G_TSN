"""Full-horizon three-rule comparison on the paired industrial development sources."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from fractions import Fraction
import gzip
import hashlib
import json
from itertools import product
from math import lcm
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from r20_6g_tsn.research import kj1_industrial_event_harq_v1 as h
from r20_6g_tsn.research.kj1_industrial_flow_profile_v1 import make_traffic

OUT = ROOT / 'r20_6g_tsn/artifacts/kj1_periodic_dynamic_v1_20261115'
ARMS = ('fixed', 'repack', 'history')
PAIRS = (('fixed', 'repack'), ('fixed', 'history'), ('repack', 'history'))
AIR = h.air


def destination(slot, rank):
    ready = (slot // 2 + 1) * AIR.CYCLE + slot % 2 * AIR.SLOT
    for _ in range(rank + 1):
        ready = AIR.wire_finish(ready, False)
    return ready


def joint_plans(state):
    """Plan once with each history priority on the *same* public menu."""
    batch = state.tick // AIR.CYCLE
    menu = {(g.ue, g.slot % 2, g.retry) for g in state.legal_actions()}
    allowed = defaultdict(set)
    states = sorted({ue for ue, _, _ in menu if ue < 12})
    if batch // 2 % 2:
        states.reverse()
    for ue, pos, retry in menu:
        if ue in AIR.EVENT_UES:
            allowed[ue, retry].add(pos)
    requests, slots = {}, {}
    for ue in sorted({key[0] for key in allowed}):
        retry = (ue, True) in allowed
        req = (state.retry_requests if retry else state.pending)[ue]
        requests[ue] = req
        slots[ue] = (retry, sorted(allowed[ue, retry]))
    ordered = sorted(requests, key=lambda u: (requests[u].low_us, requests[u].high_us,
                                               requests[u].first_us, state.last_rx.get(u, -1), u))
    weights = {u:3 ** (len(ordered) - 1 - i) for i, u in enumerate(ordered)}
    denominators = [r.high_us - r.low_us + 1 for r in requests.values()]
    scale = lcm(*denominators)
    next_end = destination(2 * batch + 2, 0)
    # At most two 15-PRB events fit above the 18 or 27 PRBs reserved for states.
    ends = [[destination(2 * batch + pos, rank) for rank in range(2)] for pos in (0, 1)]
    free = [51 - used for used in state.prbs_used]
    # Current event assignments. UE order is also the FIFO order on simultaneous arrivals.
    dp = {(0, 0): ((0, 0, 0), ())}
    for ue in sorted(requests):
        req = requests[ue]
        den = req.high_us - req.low_us + 1
        def opportunity(end):
            earliest = (end + AIR.US - 1) // AIR.US - 20000
            return max(0, req.high_us - max(req.low_us, earliest) + 1) * (scale // den)
        next_value = opportunity(next_end)
        retry, allowed_slots = slots[ue]
        updated = dp.copy()
        for occupancy, (score, path) in dp.items():
            for pos in allowed_slots:
                rank = occupancy[pos]
                if (rank + 1) * state.profile.event_width > free[pos]:
                    continue
                value = opportunity(ends[pos][rank])
                if value == 0:
                    continue
                counts = list(occupancy)
                counts[pos] += 1
                key = tuple(counts)
                candidate = (score[0] + value - next_value, score[1] + value,
                             score[2] + (2 - pos) * weights[ue])
                previous = updated.get(key)
                if previous is None or candidate > previous[0]:
                    updated[key] = (candidate, path + ((ue, pos, retry),))
        dp = updated
    best = {}
    for positions in product((-1, 0, 1), repeat=len(states)):
        state_plan = tuple((u, pos, False) for u, pos in zip(states, positions) if pos >= 0)
        if any(a not in menu for a in state_plan):
            continue
        retained = len(state_plan)
        protected = sum(state.previous_timely.get(u) is False for u, _, _ in state_plan)
        keep_tie = tuple(int(pos >= 0) for pos in positions)
        slot_tie = tuple(int(pos == u % 6 // 3) for u, pos in zip(states, positions))
        for counts, (event_score, path) in dp.items():
            size = sum(counts) + retained
            if size > 4 or any(counts[pos] * state.profile.event_width
                               + positions.count(pos) * state.profile.state_width > free[pos] for pos in (0, 1)):
                continue
            shared_score = (event_score[0], retained, event_score[1], -size,
                            event_score[2], keep_tie, slot_tie)
            for history in (False, True):
                score = (protected if history else 0, *shared_score)
                if history not in best or score > best[history][0]:
                    plan = sorted(path + state_plan, key=lambda a: (a[1], a[0]))
                    best[history] = score, plan
    return {history: plan for history, (_, plan) in best.items()}


class Policy:
    def __init__(self, arm):
        self.arm = arm
        self.tick = None
        self.plan = []
        self.batches = []

    def choose(self, state):
        if state.tick != self.tick:
            if self.plan:
                raise ValueError('unsubmitted grant at next batch')
            self.tick = state.tick
            plans = joint_plans(state)
            chosen = plans[self.arm == 'history']
            self.plan = list(chosen)
            self.batches.append(dict(batch=state.tick // AIR.CYCLE, digest=state.history_digest.hex(),
                                     last=dict(state.previous_timely), actual=chosen, blind=plans[False]))
        if not self.plan:
            return None
        ue, pos, retry = self.plan.pop(0)
        return next(g for g in state.legal_actions() if (g.ue, g.slot % 2, g.retry) == (ue, pos, retry))


def play(profile, messages, clock, radio, arm):
    from r20_6g_tsn.research import kj1_periodic_dynamic_v1 as d
    policy = Policy(arm)
    ep = d.Episode(profile, messages, policy, clock, radio)
    while not ep.complete:
        ep.step()
    journal = ep.result()
    assert not policy.plan
    rt = ep.runtime
    attempts = defaultdict(list)
    for row in rt.attempts:
        if row[6] is not None:
            attempts[row[1], row[6]].append(row)
    outcomes = {}
    for m in messages:
        k = m.ue, m.seq
        end, timely = journal[m]
        if not m.periodic:
            assert (end is not None) == any(r[7] for r in attempts[k])
        outcomes[k] = (m.born, m.due, end, bool(timely), rt.egress.always_open.get(m))
    costs = rt.resource.copy()
    for batch in policy.batches:
        gs = rt.grants_by_batch.get(batch['batch'], ())
        assert [(g.ue, g.slot % 2, g.retry) for g in gs] == batch['actual']
        batch['grants'] = [(g.ue, g.slot, g.rb, g.width, g.ndi, g.pid, g.retry) for g in gs]
    assert len(ep.grant_log) * 4 == costs['dci_cce']
    assert sum(g[3]*12 for b in policy.batches for g in b['grants']) == costs['dg_reserved_prb_symbols']
    flow = []
    for ue in range(12):
        series = [row[3] for (u, _), row in sorted(outcomes.items()) if u == ue]
        missing = [not ok for ok in series]
        run = longest = 0
        for miss in missing:
            run = run + 1 if miss else 0
            longest = max(longest, run)
        flow.append([ue, len(series), sum(series), sum(x and y for x,y in zip(missing, missing[1:])), longest])
    events = [v for (u, _), v in outcomes.items() if u >= 12]
    stats = dict(events=len(events), timely=sum(v[3] for v in events), flow=flow, cost=dict(costs),
                 max_sr=rt.max_run, direct=sum(b['actual'] != b['blind'] for b in policy.batches),
                 gate_flips=sum(v[3] != (v[4] is not None and v[4] <= v[1]*AIR.US) for v in events))
    return outcomes, attempts, stats, policy.batches, rt.attempts


def write_line(file, data):
    file.write(json.dumps(data, separators=(',', ':'))+'\n')


def run(output, seeds, seconds):
    from r20_6g_tsn.research import kj1_periodic_dynamic_v1 as d
    start = time.monotonic()
    summary = []
    profiles = {arm:d.Profile.create('control', 7, fixed=arm=='fixed') for arm in ARMS}
    output.mkdir(parents=True, exist_ok=True)
    names = ('episodes.jsonl.gz','decisions.jsonl.gz','differences.csv','per_source.json','run.json')
    if any((output/n).exists() for n in names):
        raise FileExistsError('output contains existing results')
    with ExitStack() as files:
        def gz(name):
            return files.enter_context(gzip.open(output / name,'xt',encoding='utf8',compresslevel=3))
        episodes, decisions = gz(names[0]), gz(names[1])
        changes = csv.writer(files.enter_context((output/names[2]).open('x',newline='',encoding='utf8')))
        changes.writerow(('lag_us','seed','left','right','kind','ue','seq','born_us','due_us','effect',
                          'left_end_ns','right_end_ns','left_event_attempts','right_event_attempts'))
        for seed in seeds:
            states, events = make_traffic('control',seed)
            messages = sorted(states + events)
            radio = h.Radio(seed+100000, Fraction(7382,82608), Fraction(1,7380))
            for lag in (0,500):
                clock = h.cross.Clock('freeze_500',notify_us=lag,freeze_us=500)
                arms = {}
                for arm in ARMS:
                    if time.monotonic() - start > seconds:
                        raise TimeoutError('registered budget reached')
                    outcomes, attempts, stats, batches, rows = play(profiles[arm], messages, clock, radio, arm)
                    key = [lag, seed, arm]
                    write_line(episodes,[key, stats, rows, [[*k,*v] for k,v in sorted(outcomes.items())]])
                    write_line(decisions,[key,batches])
                    arms[arm] = (outcomes, attempts, stats)
                pairs = {}
                for left,right in PAIRS:
                    counts = Counter()
                    lhs, rhs = arms[left], arms[right]
                    for k,v in lhs[0].items():
                        w = rhs[0][k]
                        assert v[:2] == w[:2]
                        if v[3] == w[3]:
                            continue
                        kind = 'state' if k[0]<12 else 'event'
                        effect = 'saved' if w[3] else 'lost'
                        counts[kind+'_'+effect] += 1
                        changes.writerow([lag,seed,left,right,kind,*k,*v[:2],effect,v[2],w[2],
                                          json.dumps(lhs[1].get(k,())),json.dumps(rhs[1].get(k,()))])
                    assert counts['event_saved'] - counts['event_lost'] == rhs[2]['timely'] - lhs[2]['timely']
                    pairs[right+'-'+left] = dict(counts)
                summary.append(dict(lag_us=lag,seed=seed,arms={k:v[2] for k,v in arms.items()},pairs=pairs))
            print(f'{seed} completed',flush=True)
    (output/names[3]).write_text(json.dumps(summary,separators=(',',':')),encoding='utf8')
    digest = lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = dict(episodes=len(summary)*len(ARMS),seconds=round(time.monotonic()-start,3),
                    seeds=seeds,outputs={n:digest(output/n) for n in names[:-1]},
                    executor_sha256=digest(Path(d.__file__)),runner_sha256=digest(Path(__file__)))
    if (output/'PROTOCOL.md').is_file():
        manifest['protocol_sha256']=digest(output/'PROTOCOL.md')
    (output/names[-1]).write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--first-seed',type=int,default=104000)
    parser.add_argument('--count',type=int,default=24)
    parser.add_argument('--seconds',type=int,default=1200)
    args = parser.parse_args()
    run(args.output,list(range(args.first_seed,args.first_seed + args.count)),args.seconds)
