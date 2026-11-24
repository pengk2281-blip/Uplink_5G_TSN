"""Frozen within-class, within-slot nominations using public two-batch opportunities."""
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from tools import trace_kj1_category_losses as trace

w = trace.w
policy = w.policy
old = w.look.old
OUT = w.OUT.with_name('industrial_terminal_recourse_20261117')
PROFILE = w.base.PROFILE
RADIO_OK = (1 - float(w.base.EVENT_RATE), 1 - float(w.base.RETRY_RATE))
LAST_BATCH = (policy.air.HORIZON - 1 - policy.air.CONTROL) // policy.air.CYCLE
EPS = 1e-10
ARMS = ('full', 'omit_debt', 'omit_old')


def fractions(req, ends):
    return old.fraction(old.bounds(req), ends)


def crc_before_next(g, state, batch):
    return g.interval[1] + state.clock.notify_us * policy.air.US < (batch + 1) * policy.air.CYCLE


def feasible(counts, space, controls, mandatory):
    left = [r - n * PROFILE.event_width for r, n in zip(space, counts)]
    return (min(left) >= 0 and sum(counts) + mandatory <= controls
            and sum(x // PROFILE.state_width for x in left) >= mandatory)


@lru_cache(maxsize=512)
def transitions(space, controls, current_required, next_required, has_next):
    available = 51 - PROFILE.configured_width
    limits = (space, (available, available))
    nodes = [(0, 0, 0, 0)]
    edges = []
    index = {nodes[0]: 0}
    for counts in nodes:
        row = []
        for slot in range(4 if has_next else 2):
            step = list(counts)
            step[slot] += 1
            if slot < 2:
                legal = feasible(step[:2], limits[0], controls, current_required)
            else:
                legal = feasible(step[2:], limits[1], 4, next_required)
            if legal:
                target = tuple(step)
                if target not in index:
                    index[target] = len(nodes)
                    nodes.append(target)
                row.append((slot, index[target]))
        edges.append(row)
    return edges


def pack(values, edges):
    # Each row is one UE/PID. Descending total occupancy prevents a second use.
    best = [float('-inf')] * len(edges)
    best[0] = 0.
    for row in values:
        for start in range(len(edges) - 2, -1, -1):
            prefix = best[start]
            if prefix == float('-inf'):
                continue
            for slot, end in edges[start]:
                if row[slot] > 0:
                    best[end] = max(best[end], prefix + row[slot])
    return max(best)


def choices(state, hist, grant):
    menu, _ = hist.menu(state)
    candidates = [h for h in menu.values() if h and h.ue >= 12 and
                  (h.slot, h.retry) == (grant.slot, grant.retry)]
    return menu, candidates


def nominate(state, hist, grant, menu, candidates):
    batch = hist.batch
    ends = policy.previous.window_ends(batch)
    pos = grant.slot % 2
    bank = state.retry_requests if grant.retry else state.pending
    current_legal = {(h.ue, h.retry, h.slot % 2) for h in menu.values() if h and h.ue >= 12}
    waiting = {}
    for retry, requests in ((False, state.pending), (True, state.retry_requests)):
        for u, req in requests.items():
            if u in state.committed or u in state.issued:
                continue
            f = fractions(req, ends)
            row = waiting.setdefault(u, [0.] * 4)
            for i, v in enumerate(f):
                if i >= 2 or (u, retry, i) in current_legal:
                    row[i] = max(row[i], RADIO_OK[retry] * v)
    pending_recovery = []
    old_ready = 0
    for u, (previous, req) in state.committed.items():
        if not crc_before_next(previous, state, batch):
            continue
        old_ready += 1
        # Value only the originally reported head being live and its first TB failing.
        # A later replacement head is not identified in the public request.
        row = [0.] * 4
        if not previous.retry:
            lo = max(req.low_us, previous.interval[0] // policy.air.US - 20000 + 1)
            if lo <= req.high_us:
                alive = (req.high_us - lo + 1) / (req.high_us - req.low_us + 1)
                f = old.fraction((lo, req.high_us), ends)
                row[2:] = [(1-RADIO_OK[0]) * RADIO_OK[1] * alive * v for v in f[2:]]
        if any(row):
            pending_recovery.append(row)
    now = len(hist.required - state.issued)
    nxt = old.upcoming_required(state, hist)
    space = [51-x for x in state.prbs_used]
    space[pos] -= grant.width
    controls = 3 - len(state.issued)
    has_next = batch < LAST_BATCH
    assert all(not crc_before_next(h, state, batch) for h in candidates)
    urgency, direct = {}, {}
    for h in candidates:
        f = fractions(bank[h.ue], ends)
        urgency[h.ue] = (f[pos]-f[2], f[pos])
        direct[h.ue] = RADIO_OK[h.retry] * f[pos]
    def select(scores, tie_key):
        highest = max(scores.values())
        best = [u for u,v in scores.items() if abs(v-highest) <= EPS]
        return grant.ue if grant.ue in best else max(best, key=tie_key)
    def tie_key(u):
        return (*urgency[u], -u)
    deadline = max(candidates, key=lambda h: tie_key(h.ue)).ue
    if urgency[deadline] == urgency[grant.ue]:
        deadline = grant.ue
    cache = {}
    selected, scores = {}, {}
    for arm in ARMS:
        debts = (0, 0) if arm == 'omit_debt' else (now, nxt)
        old_rows = pending_recovery if arm != 'omit_old' else []
        spec = (*debts, bool(old_rows))
        if spec not in cache:
            edges = transitions(tuple(space), controls, *debts, has_next)
            cache[spec] = {h.ue: direct[h.ue] + pack(
                [v for u,v in waiting.items() if u != h.ue] + old_rows, edges) for h in candidates}
        scores[arm] = cache[spec]
        selected[arm] = select(scores[arm], tie_key)
    return selected, deadline, scores, (now, nxt, old_ready, len(pending_recovery))


class Nominator:
    def __init__(self, model, arm):
        self.actor = w.Controller(model, True)
        self.arm = arm
        self.count = Counter()
        self.prefix = []
        self.focal = None

    def choose(self, state):
        g = self.actor.choose(state)
        hist = self.actor.context
        if g and g.ue >= 12:
            menu, candidates = choices(state, hist, g)
            if len(candidates) > 1:
                picks, deadline, scores, context = nominate(state, hist, g, menu, candidates)
                full = picks['full']
                self.count['multiple'] += 1
                self.count['fresh' if not g.retry else 'retry'] += 1
                for arm in ARMS:
                    self.count[arm+'_vs_original'] += picks[arm] != g.ue
                    self.count[arm+'_vs_full'] += picks[arm] != full
                self.count['full_vs_deadline'] += full != deadline
                self.count['strict_over_deadline'] += scores['full'][full] > scores['full'][deadline] + EPS
                self.count['with_due_protection'] += any(context[:2])
                self.count['old_ready'] += context[2] > 0
                self.count['old_retry_value'] += context[3] > 0
                options = {h.ue: h for h in candidates}
                if (self.arm == 'original' and self.focal is None and full != deadline and
                    scores['full'][full] > scores['full'][deadline] + EPS):
                    bank = state.retry_requests if g.retry else state.pending
                    self.focal = dict(prefix=tuple(self.prefix), batch=hist.batch,
                        micro=len(state.issued), digest=state.history_digest.hex(), action=g,
                        full=options[full], deadline=options[deadline], context=context,
                        requests={u: [bank[u].first_us, *old.bounds(bank[u])] for u in (full,deadline)},
                        scores=scores['full'])
                if self.arm in picks:
                    g = options[picks[self.arm]]
        if self.arm == 'original' and self.focal is None:
            self.prefix.append(g)
        return g


class Follow:
    def __init__(self, model, focal, label):
        self.actor = w.Controller(model, True)
        self.focal, self.label = focal, label
        self.other = focal['deadline' if label == 'full' else 'full']
        self.n = 0
        self.observed = Counter()

    def choose(self, state):
        k = self.n
        self.n += 1
        f = self.focal
        prefix = f['prefix']
        if k < len(prefix):
            return prefix[k]
        if k == len(prefix):
            assert (state.history_digest.hex(),len(state.issued)) == (f['digest'],f['micro'])
            g = f[self.label]
            assert g in policy.BatchHistory(state).menu(state)[0].values()
            self.observed['forced'] += 1
            return g
        g = self.actor.choose(state)
        b = self.actor.context.batch
        other = self.other
        if b in (f['batch'], f['batch']+1):
            req = (state.retry_requests if other.retry else state.pending).get(other.ue)
            stamp, lo, hi = f['requests'][other.ue]
            if req and req.first_us == stamp and max(lo,req.low_us) <= min(hi,req.high_us):
                menu,_ = self.actor.context.menu(state)
                ends = policy.previous.window_ends(b)
                legal = [h for h in menu.values() if h and h.ue==other.ue and h.retry==other.retry
                         and req.high_us+20000 >= ends[h.slot%2]]
                phase = 'next' if b>f['batch'] else 'same'
                self.observed[phase+'_public_opportunity'] |= int(bool(legal))
                self.observed[phase+'_selected'] |= int(g is not None and g in legal)
        return g


def baseline(result):
    return dict(result, on={tuple(r[:2]) for r in result['events'] if r[-1]})


def record(seed, model, rep, src, ref, receipt):
    data = {}
    original = baseline(receipt)
    for arm in ('original', *ARMS):
        ctrl = Nominator(model, arm)
        res = trace.play(src, ctrl)
        assert [i[:4] for i in res['events']] == [i[:4] for i in original['events']]
        entry = dict(count=ctrl.count, costs=res['cost'], flows=res['flows'],
                     vs_ppo=trace.delta(original,res), vs_short=trace.delta(ref,res))
        data[arm] = entry
        if arm == 'original':
            trace.match(res, original)
            focal = ctrl.focal
    fork = None
    if focal:
        results, obs = {}, {}
        for label in ('full','deadline'):
            ctrl = Follow(model, focal, label)
            results[label] = trace.play(src,ctrl)
            assert ctrl.observed['forced']==1
            obs[label] = ctrl.observed
        fork = {k:v for k,v in focal.items() if k not in ('prefix','full','deadline','action')}
        fork.update(chosen={k:policy.action_id(focal[k]) for k in ('full','deadline','action')},
                    observations=obs, delta=trace.delta(results['deadline'],results['full']))
    return dict(seed=seed,rep=rep,arms=data,fork=fork)


def run():
    w.scaled.setup()
    models = {}
    for rep in w.base.REPLICAS:
        ck = w.checkpoint(rep,'split_vq',64)
        meta = json.loads((w.OUT/f'train_{rep}_split_vq.json').read_text('utf8'))
        assert w.base.checksum(ck)==meta['weights'][ck.name]
        model = w.Actor(rep,True)
        model.load_state_dict(torch.load(ck,weights_only=True))
        models[rep] = model.eval()
    filename = OUT/'episodes.jsonl.gz'
    with gzip.open(filename.with_suffix('.part'),'wt',encoding='utf8') as stream:
        for seed in w.HELD:
            src = w.base.inputs(seed,500)
            expected = trace.read_expected(seed)
            ref = baseline(expected[0])
            trace.match(trace.play(src, trace.Observe()),ref)
            for rep,model in models.items():
                row = record(seed,model,rep,src,ref,expected[rep])
                stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            if (seed-w.HELD.start+1)%6==0:
                print('completed sources',seed-w.HELD.start+1,flush=True)
    filename.with_suffix('.part').replace(filename)
    print('finished frozen episodes',flush=True)


if __name__ == '__main__':
    run()
