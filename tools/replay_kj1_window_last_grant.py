"""Census and single-grant interventions on frozen H10 industrial development trajectories."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from tools import audit_kj1_window_contract_ppo as audit
from tools import run_kj1_window_contract_ppo as run

policy = run.policy
OUT = run.OUT.parent / 'industrial_window_last_grant_v1_20261116'
FRESH_SOURCES = range(761500, 761512)
SOURCES = (*run.HELD, *FRESH_SOURCES)
STOP = policy.STOP
CYCLE = run.AIR.CYCLE
US = run.AIR.US
RATES = (float(run.EVENT_RATE), float(run.RETRY_RATE))


def items(path):
    with gzip.open(path, 'rt', encoding='utf8') as f:
        for line in f:
            yield json.loads(line)


def write_line(stream, value):
    stream.write(json.dumps(value, separators=(',', ':'), allow_nan=False) + '\n')


def open_output(stack, name):
    return stack.enter_context(gzip.open(OUT/name, 'xt', encoding='utf8', compresslevel=1))


def mode(action):
    if 8 <= action < STOP:
        return 'retry' if (action-8) % 4 >= 2 else 'fresh'
    return 'stop' if action == STOP else 'state'


def ue_of(action):
    return 12 + (action-8)//4


def fraction(bounds, ends):
    lo, hi = bounds
    return tuple(max(0, min(hi-lo+1, hi-max(lo, end-20000)+1))/(hi-lo+1) for end in ends)


def bounds(req):
    return (req.low_us, req.high_us)


def model_registry():
    manifest = json.loads((run.OUT/'run.json').read_text('utf8'))
    assert manifest['status'] == 'complete'
    assert all(run.checksum(run.ROOT/k) == v for k,v in manifest['code'].items())
    assert run.checksum(run.OUT/'episodes.jsonl.gz') == manifest['archive_sha256']
    models = {}
    for rep in run.REPLICAS:
        name = f'vq_{rep}.pt'
        assert run.checksum(run.OUT/name) == manifest['frozen_weights'][name]
        net = policy.ppo.GrantNet(policy.RAW, policy.VQ)
        net.load_state_dict(torch.load(run.OUT/name, weights_only=True))
        models[rep] = net.eval()
    return models


def upcoming_required(state, history):
    count = 0
    for u in policy.dyn.flex_ues(history.batch+1):
        owed = history.debt[u]
        if history.unresolved[u]:
            issued = (u, history.batch-1) in state.state_grants
            owed = max(0, owed-1) if issued else policy.WINDOW-1
        count += owed > 0
    return count


def public_view(state, history, menu, chosen, model):
    batch = history.batch
    ends = list(policy.previous.window_ends(batch))
    raw, queues, mask = policy.encode(state, history, menu)
    with torch.inference_mode():
        scores = model(*(torch.from_numpy(v[None]) for v in (raw, queues, mask)))[0][0].tolist()
    assert int(np.argmax(scores)) == chosen
    options = [a for a in menu if mode(a) in ('fresh', 'retry')]
    return dict(batch=batch, micro=len(state.issued), orig=chosen, menu=sorted(menu),
                options=sorted(options), scores={a:scores[a] for a in options},
                history=state.history_digest.hex(), ends=ends,
                remaining=[51-r for r in state.prbs_used], issued=sorted(state.issued),
                debt=history.debt, next_required=upcoming_required(state, history),
                fresh={u:bounds(r) for u,r in state.pending.items()},
                retry={u:bounds(r) for u,r in state.retry_requests.items()},
                committed=[[u,g.slot,int(g.retry),*bounds(r)] for u,(g,r) in state.committed.items()],
                status_inflight=list(state.periodic_inflight_at_start), lag=state.clock.notify_us)


class CensusController(policy.Controller):
    def __init__(self, model):
        super().__init__(model, vq=True)
        self.mixed = []

    def choose(self, state):
        grant = super().choose(state)
        if not state.retry_requests or not state.pending:
            return grant
        menu, _ = self.context.menu(state)
        types = {mode(a) for a in menu}
        action = policy.action_id(grant)
        if {'fresh', 'retry'} <= types and (len(state.issued)==3 or mode(action) in ('fresh', 'retry')):
            self.mixed.append(public_view(state, self.context, menu, action, self.model))
        return grant


def normalize(value):
    return json.loads(json.dumps(value, separators=(',', ':')))


def mother_cases(ctrl):
    per_batch = Counter(b for b,_,a,*_ in ctrl.picks if a != STOP)
    positions = []
    for case in ctrl.mixed:
        b, m, a = case['batch'], case['micro'], case['orig']
        if m == 3:
            case['scope'] = 'fourth'
        elif m == per_batch[b]-1 and mode(a) in ('fresh','retry'):
            case['scope'] = 'earlier_last'
        else:
            continue
        f = [i for i in case['options'] if mode(i)=='fresh']
        r = [i for i in case['options'] if mode(i)=='retry']
        def best(choices, preferred=None):
            same = [i for i in choices if preferred is not None and i%2==preferred%2]
            return max(same or choices, key=lambda i:(case['scores'][i], -i))
        if a in r:
            fc,rc = best(f,a),a
        else:
            fc = a if a in f else best(f)
            rc = best(r,fc)
        case['nominations'] = (fc,rc)
        positions.append(case)
    return positions


def census():
    out = OUT/'census.json'
    if out.exists():
        raise FileExistsError(out)
    start = time.monotonic()
    models = model_registry()
    archived = (record for record in items(run.OUT/'episodes.jsonl.gz') if record[0][3]=='vq')
    counts, cells = Counter(), Counter()
    with ExitStack() as stack:
        cases_out = open_output(stack, 'public_cases.jsonl.gz')
        mothers_out = open_output(stack, 'mothers.jsonl.gz')
        for seed in SOURCES:
            for lag in run.CLOCKS:
                src = run.inputs(seed,lag)
                for rep in run.REPLICAS:
                    key = [seed,lag,rep]
                    ctrl = CensusController(models[rep])
                    ep,journal = run.rollout(src, ctrl)
                    block = normalize(run.capture(ep,journal,ctrl))
                    run.verify_contract(block['messages'])
                    if seed in run.HELD:
                        prior_key, old = next(archived)
                        assert prior_key==[*key,'vq']
                        for field in ('messages','attempts','grants','decoded','cost','max_sr'):
                            assert block[field]==old[field], (key, field)
                        assert [d[:5] for d in block['decisions']]==[d[:5] for d in old['decisions']]
                    selected = mother_cases(ctrl)
                    write_line(cases_out,[key,selected])
                    write_line(mothers_out,[key,block])
                    counts['mothers'] += 1
                    counts['batches'] += len({d[0] for d in block['decisions']})
                    for c in selected:
                        opt = c['options']
                        f = sum(mode(a)=='fresh' for a in opt)
                        counts[c['scope']] += 1
                        counts['branches'] += len(opt)-int(c['orig'] in opt)
                        counts['pairs'] += f*(len(opt)-f)
                        cells[c['scope'],lag,rep,mode(c['orig'])] += 1
    assert next(archived,None) is None and counts['batches']==205*len(SOURCES)*4
    run.save(out,dict(counts=counts, strata=[[list(k),n] for k,n in sorted(cells.items())],
                      seconds=round(time.monotonic()-start,2), protocol=run.checksum(OUT/'PROTOCOL.md'),
                      replay=run.checksum(Path(__file__)), source_archive=run.checksum(run.OUT/'episodes.jsonl.gz'),
                      models={r:run.checksum(run.OUT/f'vq_{r}.pt') for r in run.REPLICAS},
                      public=run.checksum(OUT/'public_cases.jsonl.gz'), mothers=run.checksum(OUT/'mothers.jsonl.gz')))
    print(dict(counts), 'census seconds', round(time.monotonic()-start,1), flush=True)


def original_grants(block):
    lookup, counts = {}, Counter()
    for u,s,rb,w,ndi,pid,retry in block['grants']:
        b = s//2
        lookup[b,counts[b]] = policy.dyn.harq.Grant(u,s,rb,w,ndi,pid,bool(retry))
        counts[b] += 1
    return lookup


class OneChange:
    collect = False

    def __init__(self, model, base, grants, focal, act):
        self.continuation = policy.Controller(model, vq=True)
        self.base, self.grants, self.focal, self.act = base,grants,focal,act
        self.target = focal['batch'],focal['micro']
        self.picks, self.forced = [], False
        self.stats = Counter()

    def choose(self, state):
        key = state.tick//CYCLE,len(state.issued)
        if key < self.target:
            row = self.base[key]
            grant = self.grants.get(key)
            assert policy.action_id(grant)==row[2]
            self.picks.append(row)
            return grant
        grant = self.continuation.choose(state)
        _,_,a,phys,hard,_ = self.continuation.picks[-1]
        if key == self.target:
            assert not self.forced and state.history_digest.hex()==self.focal['history']
            menu, _ = self.continuation.context.menu(state)
            assert sorted(menu)==self.focal['menu'] and a==self.focal['orig']
            a = self.act
            grant = menu[a]
            self.forced = True
        self.picks.append((*key,a,phys,hard,None))
        return grant


def receipt_delta(base, branch):
    # Store exact receipt differences, including changed exit times with equal timely status.
    diff = {k:branch[k] for k in ('cost','max_sr')}
    for k in ('messages','attempts','grants','decoded','decisions'):
        old, new = base[k],branch[k]
        start = 0
        common = min(len(old),len(new))
        while start<common and old[start]==new[start]:
            start += 1
        end = 0
        while end<common-start and old[-1-end]==new[-1-end]:
            end += 1
        diff[k] = [start,end,new[start:len(new)-end]]
    return diff


def expand_delta(base,diff):
    block = {k:diff[k] for k in ('cost','max_sr')}
    for k in ('messages','attempts','grants','decoded','decisions'):
        start,end,changed = diff[k]
        block[k] = base[k][:start]+changed+(base[k][-end:] if end else [])
    return block


def target_receipt(block, c, a):
    b,m = c['batch'],c['micro']
    grants = [g for g in block['grants'] if g[1]//2==b]
    u,s,rb,w,ndi,pid,r = grants[m]
    assert a==8+4*(u-12)+2*int(r)+s%2 and s//2==b
    attempt, = [t for t in block['attempts'] if t[0]==s and t[1]==u]
    return attempt


def replay():
    start = time.monotonic()
    reg = json.loads((OUT/'census.json').read_text('utf8'))
    assert reg['protocol']==run.checksum(OUT/'PROTOCOL.md')
    assert reg['public']==run.checksum(OUT/'public_cases.jsonl.gz') and reg['mothers']==run.checksum(OUT/'mothers.jsonl.gz')
    models = model_registry()
    results_file = OUT/'run.json'
    assert not results_file.exists()
    counts = Counter()
    with ExitStack() as stack:
        diffs = open_output(stack,'branches.jsonl.gz')
        for (key,cases),(base_key,base) in zip(items(OUT/'public_cases.jsonl.gz'),items(OUT/'mothers.jsonl.gz'),strict=True):
            assert key==base_key
            seed,lag,rep = key
            src = run.inputs(seed,lag)
            grants = original_grants(base)
            by_position = {(d[0],d[1]):d for d in base['decisions']}
            for c in cases:
                b,m = c['batch'],c['micro']
                before = {k for k in by_position if k<(b,m)}
                for a in c['options']:
                    if a==c['orig']:
                        continue
                    if reg['seconds']+time.monotonic()-start>40*60:
                        raise TimeoutError('registered wall-clock budget')
                    ctrl = OneChange(models[rep],by_position,grants,c,a)
                    ep,journal = run.rollout(src,ctrl)
                    branch = normalize(run.capture(ep,journal,ctrl))
                    assert ctrl.forced and [d for d in branch['decisions'] if tuple(d[:2]) in before]==[
                            d for d in base['decisions'] if tuple(d[:2]) in before]
                    nprior=sum(g[1]//2<b for g in base['grants'])+m
                    assert base['grants'][:nprior]==branch['grants'][:nprior]
                    assert [t for t in base['attempts'] if t[0]//2<b]==[t for t in branch['attempts'] if t[0]//2<b]
                    target_receipt(branch,c,a)
                    delta = receipt_delta(base,branch)
                    assert all(v==branch[k] for k,v in expand_delta(base,delta).items())
                    write_line(diffs,[key,b,m,a,delta])
                    counts['branches']+=1
                counts['positions']+=1
            counts['mothers']+=1
            if counts['mothers']%24==0:
                print('mothers settled',counts['mothers'],'branches',counts['branches'],flush=True)
    assert counts['branches']==reg['counts']['branches'] and counts['mothers']==reg['counts']['mothers']
    run.save(results_file,dict(status='complete',counts=counts,seconds=round(time.monotonic()-start,2),
             census=run.checksum(OUT/'census.json'),script=run.checksum(Path(__file__)),
             branches=run.checksum(OUT/'branches.jsonl.gz')))
    print(dict(counts), 'replay seconds',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('census','replay'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.command=='census':
        census()
    else:
        replay()

