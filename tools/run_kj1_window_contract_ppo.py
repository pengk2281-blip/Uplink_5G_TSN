"""Train, freeze and independently evaluate the K-J1 industrial H10 comparison."""
import argparse
from collections import Counter
import copy
from fractions import Fraction
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from r20_6g_tsn.research import kj1_window_contract_ppo_v1 as policy
from r20_6g_tsn.research import kj1_industrial_flow_profile_v1 as flow
from tools import check_kj1_window_budget as window
from tools.run_kj1_event_harq_ppo import initial_parity


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'r20_6g_tsn/artifacts/industrial_window_ppo_v1_20261116'
REPLICAS = (73, 137)
CLOCKS = (0, 500)
DEMO, TRAIN, HELD = range(761100,761124), range(761200,761264), range(761400,761424)
PROFILE = policy.dyn.Profile.create('control', 7, fixed=False)
EVENT_RATE = Fraction(7382,82608)
RETRY_RATE = Fraction(1,7380)
AIR = policy.air


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    partial = path.with_suffix(path.suffix+'.part')
    partial.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    partial.replace(path)


def check_budget(start):
    if time.monotonic()-start > 18*60:
        raise TimeoutError('18-minute business execution budget')


def inputs(seed, lag):
    states, events = flow.make_traffic('control',seed)
    clock = policy.dyn.harq.cross.Clock('freeze_500',notify_us=lag,freeze_us=500)
    return sorted(states+events), clock, policy.dyn.harq.Radio(seed+100000,EVENT_RATE,RETRY_RATE)


def rollout(source, ctrl):
    messages, clock, radio = source
    ep = policy.dyn.Episode(PROFILE,messages,ctrl,clock,radio)
    while not ep.complete:
        ep.step()
    journal = ep.result()
    chosen = ([d.action for d in ctrl.decisions] if ctrl.collect else [r[2] for r in ctrl.picks])
    if len(ep.grant_log) != sum(action != policy.STOP for action in chosen):
        raise ValueError('grant accounting differs from actions')
    return ep,journal


def verify_contract(rows):
    flow_counts = []
    for u in range(12):
        rows_u = rows[u*100:(u+1)*100]
        if [(m[0],m[1]) for m in rows_u] != [(u,n) for n in range(100)]:
            raise ValueError('missing periodic identity')
        delivered = [r[5] for r in rows_u]
        misses = [i for i,ok in enumerate(delivered) if not ok]
        if (u not in policy.FLEX and misses) or any(b-a<10 for a,b in zip(misses,misses[1:])):
            raise ValueError(f'per-flow contract violated at UE {u}')
        flow_counts.append(sum(delivered))
    return flow_counts


def capture(ep, journal, ctrl):
    rt = ep.runtime
    rows = [[m.ue,m.seq,m.born,m.due,end,int(ok),rt.egress.always_open.get(m)]
            for m,(end,ok) in sorted(journal.items())]
    grants = [[g.ue,g.slot,g.rb,g.width,g.ndi,g.pid,int(g.retry)]
              for group in rt.grants_by_batch.values() for g in group]
    return dict(messages=rows,grants=grants,attempts=rt.attempts,
                decoded=[[m.ue,m.seq,t] for m,t in rt.decoded.items()],
                decisions=ctrl.picks,policy_counts=dict(ctrl.stats),cost=dict(rt.resource),
                max_sr=rt.max_run)


def tests():
    # Independent enumeration of which placements remain for 0-2 distinct mandatory UEs.
    for space in itertools.product((0,3,6,8,9,12,15,18,24,30,33),repeat=2):
        for n in (0,1,2):
            for controls in range(5):
                brute = n<=controls and any(all(a.count(s)*9<=space[s] for s in (0,1))
                                            for a in itertools.product((0,1),repeat=n))
                assert policy.room_for_remaining(space,controls,n,9)==brute
    assert policy.remaining_obligation([-1]+[0]*8)==9
    assert policy.remaining_obligation([1]*8+[-1])==1
    assert policy.remaining_obligation([1]*9)==0
    assert not (set(DEMO)&set(TRAIN) or set(DEMO)&set(HELD) or set(TRAIN)&set(HELD))
    # Independent instrument-only source; the existing, unwrapped window chooses the same physical grants.
    for lag in CLOCKS:
        src = inputs(761001,lag)
        ctrl = policy.Controller(collect=True)
        ep,journal = rollout(src,ctrl)
        verify_contract(capture(ep,journal,ctrl)['messages'])
        other = policy.dyn.Episode(PROFILE,src[0],window.WindowPolicy(10,False),src[1],src[2])
        while not other.complete:
            other.step()
        assert journal==other.result() and ep.grant_log==other.grant_log
        assert ep.runtime.resource==other.runtime.resource
        for d in ctrl.decisions:
            assert np.isfinite(d.raw).all() and np.isfinite(d.queues).all() and d.mask[d.action]
    return dict(mask_exhaustive=True,window_unwrapped_grants_endpoints_costs=True,
                clock_lags_us=list(CLOCKS),fixture_seed=761001)


def train(start):
    demos, demo_stats = [],[]
    for i,seed in enumerate(DEMO):
        check_budget(start)
        lag = CLOCKS[i%2]
        ctrl = policy.Controller(collect=True)
        ep,journal = rollout(inputs(seed,lag),ctrl)
        demo_stats.append([seed,lag,len(ep.grant_log),sum(ok for m,(_,ok) in journal.items() if not m.periodic)])
        demos.extend(d for d in ctrl.decisions if d.mask.sum()>1)
    log = dict(demonstrations=demo_stats,replicas={},demo_seconds=round(time.monotonic()-start,3))
    for rep in REPLICAS:
        torch.manual_seed(rep)
        common = policy.ppo.GrantNet(policy.RAW,policy.VQ)
        section = log['replicas'][rep] = {}
        section['clone'] = policy.ppo.clone_teacher(common,demos,torch.Generator().manual_seed(rep))
        section['initial_probability_error'] = initial_parity(common,demos)
        torch.save(common.state_dict(), OUT/f'bc_{rep}.pt')
        print('shared initial policy',rep,section['clone'],flush=True)
        for name in ('no_vq','vq'):
            net = copy.deepcopy(common)
            opt = torch.optim.Adam(net.parameters(),lr=.0003)
            rng = torch.Generator().manual_seed(rep+1)
            log_updates = section[name] = []
            for off in range(0,len(TRAIN),4):
                batch, traces = [],[]
                for i in range(off,off+4):
                    check_budget(start)
                    seed,lag = TRAIN[i],CLOCKS[i%2]
                    ctrl = policy.Controller(net,vq=name=='vq',draw=f'{rep}/{seed}',collect=True)
                    ep,journal = rollout(inputs(seed,lag),ctrl)
                    batch.append((ctrl.decisions,journal))
                    traces.append([seed,lag,len(ep.grant_log),ep.runtime.max_run,
                                   sum(ok for m,(_,ok) in journal.items() if not m.periodic)])
                metrics = policy.ppo.update(net,opt,batch,name=='vq',rng,minibatches=8)
                log_updates.append(dict(**metrics,episodes=traces,optimizer_steps=32))
            if bool(torch.count_nonzero(net.queues.weight)) != (name=='vq'):
                raise ValueError('unmatched policy feature update')
            torch.save(net.state_dict(),OUT/f'{name}_{rep}.pt')
            save(OUT/'training.json',log)
            print('frozen',name,rep,'64 complete episodes',flush=True)
    return {p.name:checksum(p) for p in OUT.glob('*.pt')}


def evaluate(start, weights):
    frozen = {}
    for rep in REPLICAS:
        for name in ('bc','no_vq','vq'):
            p = OUT/f'{name}_{rep}.pt'
            assert checksum(p)==weights[p.name]
            model = policy.ppo.GrantNet(policy.RAW,policy.VQ)
            model.load_state_dict(torch.load(p,weights_only=True))
            frozen[rep,name] = model.eval()
    with gzip.open(OUT/'episodes.jsonl.gz','xt',encoding='utf-8',compresslevel=3) as archive:
        for seed in HELD:
            for lag in CLOCKS:
                src = inputs(seed,lag)
                configs = [(0,'window',None)]
                for rep in REPLICAS:
                    configs.extend((rep,name,frozen[rep,'vq' if name=='masked' else name])
                                   for name in ('bc','no_vq','vq','masked'))
                for rep,name,model in configs:
                    check_budget(start)
                    ctrl = policy.Controller(model,vq=name=='vq',probe=name=='vq')
                    ep,journal = rollout(src,ctrl)
                    block = capture(ep,journal,ctrl)
                    verify_contract(block['messages'])
                    archive.write(json.dumps([[seed,lag,rep,name],block],separators=(',',':'))+'\n')
            if (seed-HELD.start+1)%6==0:
                print('held-out sources settled',seed-HELD.start+1,flush=True)
    if any(checksum(OUT/name)!=h for name,h in weights.items()):
        raise ValueError('model changed in evaluation')


def run():
    manifest = OUT/'run.json'
    if manifest.exists() or (OUT/'episodes.jsonl.gz').exists() or any(OUT.glob('*.pt')):
        raise FileExistsError('registered output already contains a business run')
    start = time.monotonic()
    sources = [Path(__file__),Path(policy.__file__),Path(flow.__file__),Path(window.__file__),
               Path(window.base.__file__),Path(policy.ppo.__file__),Path(policy.previous.__file__),
               Path(policy.dyn.__file__),Path(policy.dyn.harq.__file__),Path(policy.dyn.harq.cross.__file__),
               Path(AIR.__file__),Path(AIR.common.__file__),Path(AIR.bearer.__file__),OUT/'PROTOCOL.md']
    record = dict(status='running',python=sys.version,torch=torch.__version__,numpy=np.__version__,
                  code={p.relative_to(ROOT).as_posix():checksum(p) for p in sources})
    save(manifest,record)
    try:
        record['preflight'] = tests()
        record['frozen_weights'] = train(start)
        record['frozen_seconds'] = round(time.monotonic()-start,3)
        save(manifest,record)
        evaluate(start,record['frozen_weights'])
        record.update(status='complete',archive_sha256=checksum(OUT/'episodes.jsonl.gz'),
                      training_sha256=checksum(OUT/'training.json'))
    except Exception as exc:
        record.update(status='failed',error=repr(exc))
        raise
    finally:
        record['seconds'] = round(time.monotonic()-start,3)
        save(manifest,record)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('check','run'))
    cmd = parser.parse_args().command
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if cmd=='check':
        print(tests())
    else:
        run()
