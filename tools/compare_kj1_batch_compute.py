"""Closed-loop and identical-prefix timing of frozen K-J1 grant schedulers."""
import copy
import csv
import ctypes
import gzip
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from r20_6g_tsn.research import kj1_industrial_autonomous_ppo_v1 as p
from r20_6g_tsn.research.kj1_industrial_rules_v1 import Rule

OUT = ROOT / 'r20_6g_tsn/artifacts/kj1_batch_compute_v1'
ARCH = OUT.parent / 'kj1_industrial_autonomous_ppo_v1_20261114'
SEEDS = range(4000, 4012)
ARMS = ['last_service', 'one', 'two'] + [
    f'{kind}_{rep}' for rep in (73, 137) for kind in ('bc', 'no_vq', 'vq')]


def match(state, slots):
    # One lane per slot. Common integer denominator preserves Fraction ordering.
    menu = {(g.ue, g.slot % 2): g for g in state.legal_actions()}
    ues = sorted({ue for ue, _ in menu})
    if not ues:
        return []
    pending = state.pending
    rank = sorted(ues, key=lambda u: (pending[u].low_us, pending[u].high_us,
                                      pending[u].first_us, state.last_rx.get(u, -1), u))
    weights = {u: 5 ** (len(rank)-1-i) for i, u in enumerate(rank)}
    denom = math.lcm(*(pending[u].high_us - pending[u].low_us + 1 for u in ues))
    air = p.air
    cycle = state.tick // air.CYCLE
    births = [(air.wire_finish((cycle + j//2 + 1)*air.CYCLE + j%2*air.SLOT, False)
               + air.US-1)//air.US - 20000 for j in range(slots)]
    # Encode the four lexicographic components in a single exact integer.
    tie_base = 5 ** len(rank)
    now_base = 3*tie_base
    total_base = (2*denom+1)*now_base
    dp = {0: (0, ())}
    for u in ues:
        req = pending[u]
        scale = denom // (req.high_us - req.low_us + 1)
        gains = []
        for j, birth in enumerate(births):
            prob = max(0, req.high_us-max(req.low_us, birth)+1)*scale
            gains.append(prob*total_base + (prob*now_base + tie_base if j < 2 else 0)
                         + (4-j)*weights[u])
        new = dp.copy()
        for mask, (score, choices) in dp.items():
            for j, inc in enumerate(gains):
                bit = 1 << j
                key = mask | bit
                if not mask & bit and (key not in new or score+inc > new[key][0]):
                    new[key] = score+inc, choices + ((j, u),)
        dp = new
    _, choices = max(dp.values())
    return [menu[u, j] for j, u in sorted(choices) if j < 2]


class FrozenActor:
    def __init__(self, name):
        net = p.GrantNet()
        net.load_state_dict(torch.load(ARCH / (name+'.pt'), weights_only=True))
        self.net = net.eval()
        self.vq = name.startswith('vq_')

    def choose(self, state):
        menu = {p.action_id(g): g for g in state.legal_actions()}
        if not menu:
            return None
        raw, queues, mask = p.observation(state, menu)
        h = self.net.raw(torch.from_numpy(raw)[None])
        if self.vq:
            h = h + self.net.queues(torch.from_numpy(queues)[None])
        h = torch.tanh(h)
        stations = h[:, :-1, :]
        pooled = torch.cat((stations.mean(1), stations.amax(1)), dim=-1)
        rows = torch.cat((h, pooled[:, None].expand(-1, h.size(1), -1)), dim=-1)
        scores = self.net.actor(rows)[0, :, 0].masked_fill(~torch.from_numpy(mask), -1e9)
        return menu.get(int(scores.argmax()))


def batch(name, state, policies):
    if name in ('one', 'two'):
        grants = match(state, 2 if name == 'one' else 4)
        for grant in grants:
            state.commit(grant)
        return grants
    grants = []
    for _ in range(2):
        action = policies[name].choose(state)
        if action is None:
            break
        state.commit(action)
        grants.append(action)
    return grants


def read_archive():
    refs = {}
    with gzip.open(ARCH/'heldout_traces.jsonl.gz', 'rt', encoding='utf8') as f:
        for line in f:
            item = json.loads(line)
            arm = item['arm']
            if arm == 'masked':
                continue
            name = 'two' if arm == 'rule' else f"{arm}_{item['replica']}"
            acts = [tuple(a for a, _, _ in steps if a != p.STOP) for _, steps in item['batches']]
            endpoints = {(v[0], v[1]): (v[6], bool(v[8])) for v in item['messages']}
            refs[item['seed'], name] = acts, endpoints, item['metrics']['resource']
    return refs


def copy_public(state):
    clone = copy.copy(state)
    for key, value in vars(state).items():
        if isinstance(value, (dict, list, set)):
            setattr(clone, key, value.copy())
    return clone


def episode(seed, arm, policies, refs, shared, samples):
    ep = p.Episode(p.PROFILE, p.source(seed), None, p.CLOCK)
    ref = refs.get((seed, 'two' if shared else arm))
    for i, tick in enumerate(ep.points):
        ep.runtime.advance(tick)
        state = copy_public(ep.public) if shared else ep.public
        start = time.perf_counter_ns()
        records = ep.port.drain()
        state.observe(tick, records)
        grants = batch(arm, state, policies)
        ns = time.perf_counter_ns()-start
        samples.append((i, len(state.pending_at_start), len(grants), ns))
        acts = tuple(map(p.action_id, grants))
        if shared:
            ep.public.observe(tick, records)
            menu = {p.action_id(g): g for g in ep.public.legal_actions()}
            grants = [menu[a] for a in ref[0][i]]
            for g in grants:
                ep.public.commit(g)
        elif ref and ref[0][i] != acts:
            raise ValueError(('archive action mismatch', seed, arm, i, ref[0][i], acts))
        for g in grants:
            ep.port.submit(g)
        ep.settle()
    ep.index = len(ep.points)
    ep.step()
    journal = ep.result()
    endpoints = {(m.ue,m.seq): (end, bool(ok)) for m,(end,ok) in journal.items()}
    if ref:
        assert endpoints == ref[1]
        assert all(ep.runtime.resource[k] == v for k,v in ref[2].items())
    flow = []
    for ue in range(24):
        values = [ok for (u,_),(_,ok) in sorted(endpoints.items()) if u == ue]
        longest = streak = 0
        for ok in values:
            streak = 0 if ok else streak+1
            longest = max(longest,streak)
        flow.append((ue,len(values),sum(values),longest))
    res = dict(ep.runtime.resource)
    assert res['dci_cce'] == 4*sum(s[2] for s in samples) or shared
    return flow, res, {k for k,(_,ok) in endpoints.items() if ok and k[0]>=12}


def machine():
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
        cpu = winreg.QueryValueEx(key,'ProcessorNameString')[0]
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                                              ctypes.POINTER(ctypes.c_size_t)]
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    proc_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.byref(proc_mask),
                                         ctypes.byref(system_mask)):
        raise ctypes.WinError()
    mask = proc_mask.value & -proc_mask.value
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.c_size_t(mask)):
        raise ctypes.WinError()
    return dict(cpu=cpu, affinity_mask=mask, python=sys.version, os=platform.platform(),
                torch=torch.__version__, numpy=np.__version__, timer=str(time.get_clock_info('perf_counter')))


def main():
    hardware = machine()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert p.PROFILE.lanes == 1
    policies = {name: FrozenActor(name) for name in ARMS if name.endswith(('73','137'))}
    policies['last_service'] = Rule('last_service')
    refs = read_archive()
    meta = dict(hardware=hardware, weights={k:hashlib.sha256((ARCH/(k+'.pt')).read_bytes()).hexdigest()
                for k in policies if k != 'last_service'})
    (OUT/'machine.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    outcomes = {}
    with torch.inference_mode(), gzip.open(OUT/'timing.csv.gz','wt',newline='') as f:
        w = csv.writer(f)
        w.writerow(['repeat','seed','mode','arm','batch','requests','grants','ns'])
        for arm in ARMS:
            episode(3999,arm,policies,{},False,[])
        for repeat in range(3):
            for seed in SEEDS:
                first = (seed-4000 + 3*repeat) % len(ARMS)
                for arm in ARMS[first:]+ARMS[:first]:
                    for shared in ((False,True) if (repeat+seed)%2 else (True,False)):
                        samples = []
                        flow,res,good = episode(seed,arm,policies,refs,shared,samples)
                        w.writerows((repeat,seed,'common' if shared else 'own',arm,*s) for s in samples)
                        if not shared:
                            entry = dict(flow=flow,resource=res,timely=sorted(good))
                            previous = outcomes.setdefault(str(seed),{}).setdefault(arm,entry)
                            assert previous == entry
            print(f'completed rotation {repeat+1}/3', flush=True)
    (OUT/'outcomes.json').write_text(json.dumps(outcomes,separators=(',',':')),encoding='utf8')


if __name__ == '__main__':
    main()
