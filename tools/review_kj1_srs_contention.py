"""Costed, non-learning event-link sounding on the industrial H10 calendar."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path

import numpy as np

from tools import replay_kj1_window_last_grant as old
from tools.audit_kj1_window_last_grant import projected_service
from tools.check_kj1_window_budget import WindowPolicy
from r20_6g_tsn.research import jf_r20_channel_aware_channel_srs_kernel_v1 as channel
from r20_6g_tsn.research import jf_r20_channel_aware_profile_compatibility_v1 as tbs
from r20_6g_tsn.research import jf_r20_channel_aware_profile_separability_v1 as eesm

run, policy = old.run, old.policy
OUT = run.OUT.parent / 'industrial_srs_contention_20261117'
STEPS = policy.air.HORIZON // policy.air.CYCLE
UE = tuple(policy.air.EVENT_UES)
NEXT_OK = 1 - float(run.RETRY_RATE)
NAMES = ('deadline', 'look', 'history')
SEEDS = range(769800, 769812)
NS = 'kj1-srs-contention-4g-20261117'
C_SRC = run.ROOT / 'tmp/cttc_lena_nr_v5_1/model/nr-eesm-t1.cc'


@lru_cache
def curve():
    bits = run.PROFILE.event_tbs * 8
    graph = tbs.base_graph(bits, 526)
    cbs, blocks, _ = tbs.code_block_segmentation(bits, graph)
    table = eesm.parse_eesm_curves(C_SRC.read_text('utf8'))[graph][7]
    key, _ = eesm.cbs_bracket(sorted(table), cbs)
    assert blocks == 1
    return table[key], (bits, graph, cbs, key)


def db(value):
    return 10 * np.log10(np.maximum(value, 1e-15))


def probability(value_db):
    return 1 - eesm.step_bler(curve()[0], value_db)


class Soundings:
    """Controller view. Only finalized U0 estimates can be requested."""
    def __init__(self, samples):
        self.samples = samples

    def at(self, cutoff_us):
        previous = (cutoff_us - 4500 - 1) // 5000
        if previous < 0:
            return {}, {u: 1 - float(run.EVENT_RATE) for u in UE}
        assert previous * 5000 + 4500 < cutoff_us <= (previous + 1) * 5000 + 4500
        values = {u: float(self.samples[u-12, previous]) for u in UE}
        return values, {u: probability(x) for u, x in values.items()}


class World:
    """Simulated measurements and potential outcomes use the same channel."""
    def __init__(self, seed):
        self.seed = seed
        kern = channel.KeyedChannelSrsKernel(channel.load(channel.DEFAULT_PROTOCOL),
            channel.load(channel.DEFAULT_LINK), NS, seed)
        half_rho = math.sqrt(kern.rho)
        width = STEPS * 10 + 1
        self.actual = np.empty((12, STEPS, 2))
        self.outcomes = np.empty((12, STEPS, 2), dtype=bool)
        samples = np.empty((12, STEPS))
        for u in UE:
            i = u - 12
            static = kern.ue_static(str(u))
            sl = 33 + 25.5*math.log10(static.distance_2d_m) + 20*math.log10(kern.carrier_ghz)
            avg = static.average_srs_sinr_linear * 10**(-max(0, sl-static.median_path_loss_db)/10)
            # Innovations and measurement error share no stream with the decoder.
            rng = np.random.default_rng(np.random.SeedSequence([20261117, seed, u, 1]))
            z = (rng.standard_normal(width) + 1j*rng.standard_normal(width))/math.sqrt(2)
            h = z.copy()
            for t in range(1, width):
                h[t] = half_rho*h[t-1] + math.sqrt(1-half_rho**2)*z[t]
            e = (rng.standard_normal(STEPS)+1j*rng.standard_normal(STEPS))/math.sqrt(2)
            var = 1/(avg*kern.delta_linear)
            samples[i] = db(avg*abs(h[9:-1:10] + math.sqrt(var)*e)**2/(1+var))
            self.actual[i] = db(avg*abs(h[np.arange(STEPS)[:,None]*10 + np.array([8,9])])**2)
            draws = np.random.default_rng(np.random.SeedSequence([20261117,seed,u,2])).random((STEPS, 2))
            self.outcomes[i] = draws < np.vectorize(probability)(self.actual[i])
        self.soundings = Soundings(samples)
        self.retry = policy.dyn.harq.Radio(seed+100000,run.EVENT_RATE,run.RETRY_RATE)

    def fails(self, ue, slot, attempt):
        if attempt == 2:
            return self.retry.fails(ue, slot, attempt)
        assert attempt == 1
        return not self.outcomes[ue-12, slot//2, slot%2]

    def diagnostics(self):
        # Exclude only the cold-start batch; use every potential first grant,
        # even for a UE not currently reporting. No policy selection bias.
        rows = []
        for u in UE:
            src = self.soundings.samples[u-12, :-1]
            p = np.asarray([probability(x) for x in src])
            hist = np.cumsum(p)/np.arange(1,len(p)+1)
            for off in (0, 1):
                actual = self.actual[u-12,1:,off]
                ok = self.outcomes[u-12,1:,off]
                rows.append(dict(ue=u,slot=off,n=len(p),fails=int((~ok).sum()),
                    corr=float(np.corrcoef(src,actual)[0,1]),
                    rmse_db=float(np.sqrt(np.mean((src-actual)**2))),
                    brier=float(np.mean((p-ok)**2)),mean_brier=float(np.mean((hist-ok)**2)),
                    flat_brier=float(np.mean((1-float(run.EVENT_RATE)-ok)**2))))
        return rows


def rank(cutoff, state, hist, menu, pos, soundings):
    b = hist.batch
    ends = policy.previous.window_ends(b)
    samples, prob = soundings.at(cutoff)
    fractions = {}
    for repeat, bank in ((False, state.pending), (True, state.retry_requests)):
        for u, req in bank.items():
            fractions[u,repeat] = np.array(old.fraction(old.bounds(req), ends))
    choices = {}
    for repeat in (False, True):
        legal = [g for g in menu.values() if g and g.ue>=12 and g.slot%2==pos and g.retry==repeat]
        if not legal:
            return None
        def priority(g):
            f = fractions[g.ue,repeat]
            return f[pos]-f[2], f[pos], -g.ue
        choices[repeat] = max(legal,key=priority)

    def forecast_failure(u, slot, bound):
        start = slot//2*5000 + 4000 + 500*(slot%2)
        if start + 500 + state.clock.notify_us >= (b+1)*5000:
            return np.zeros(2)
        head = policy.dyn.harq.possible_head(bound,start,20000)
        if head is None:
            return np.zeros(2)
        return (1-prob[u])*NEXT_OK*np.array(old.fraction(old.bounds(head),ends)[2:])

    waiting = {}
    for (u,repeat), f in fractions.items():
        if u not in state.committed:
            value = (NEXT_OK if repeat else prob[u])*f[2:]
            waiting[u] = np.maximum(waiting.get(u, np.zeros(2)), value)
    inflight = [forecast_failure(u,g.slot,r) for u,(g,r) in state.committed.items() if not g.retry]
    protected = old.upcoming_required(state,hist)
    scores = {}
    for repeat,g in choices.items():
        f = fractions[g.ue, repeat]
        p = NEXT_OK if repeat else prob[g.ue]
        direct = p * f[pos]
        rest = [v for u,v in waiting.items() if u != g.ue]
        future = list(inflight)
        if not repeat:
            future.append(forecast_failure(g.ue,g.slot,state.pending[g.ue]))
        scores[repeat] = (p*(f[pos]-f[2]), direct,
            direct+projected_service(rest,0), direct+projected_service(rest,protected),
            direct+projected_service(rest+future,protected))
    def winner(column, backup):
        gap = scores[True][column]-scores[False][column]
        return backup if abs(gap)<1e-10 else gap>0
    deadline = winner(0,winner(1,False))
    picks = [deadline,winner(2,deadline),winner(4,deadline)]
    f, r = choices[False], choices[True]
    return choices, dict(batch=b,micro=len(state.issued),slot=pos,f=f.ue,r=r.ue,
        choices=list(map(int,picks)),debt_only=int(winner(3,deadline)),
        snr=[samples.get(f.ue),samples.get(r.ue)],success=[prob[f.ue],prob[r.ue]],
        close=(bool(samples) and abs(samples[f.ue]-samples[r.ue])<=3),
        distinct=f.ue!=r.ue,scores=[scores[False],scores[True]],next_required=protected,
        debts=hist.debt,inflight=[[u,g.slot,int(g.retry)] for u,(g,_) in state.committed.items()],
        bounds=[old.bounds(state.pending[f.ue]),old.bounds(state.retry_requests[r.ue])],
        hash=state.history_digest.hex())


class Controller:
    def __init__(self, soundings, arm, force=None):
        self.srs,self.arm,self.force = soundings,arm,force
        self.window = WindowPolicy(10,False)
        self.hist = None
        self.records = []
        self.forced = False

    def choose(self,state):
        g = self.window.choose(state)
        if not g or g.ue < 12 or any(u>=12 for u,_,_ in self.window.queue):
            return g
        b = state.tick//policy.air.CYCLE
        if self.hist is None or self.hist.batch != b:
            self.hist = policy.BatchHistory(state)
        menu,_ = self.hist.menu(state)
        assert policy.action_id(g) in menu
        if not state.retry_requests or not state.pending:
            return g
        cutoff = state.tick//policy.air.US-state.clock.freeze_us
        assert cutoff == b*5000
        pair = rank(cutoff,state,self.hist,menu,g.slot%2,self.srs)
        if pair is None:
            return g
        candidates, rec = pair
        pick = rec['choices'][NAMES.index(self.arm)]
        if self.force and (b,len(state.issued)) == (self.force['batch'],self.force['micro']):
            assert rec == self.force and not self.forced
            pick = 1-pick
            self.forced = True
        self.records.append(rec)
        return candidates[bool(pick)]


def play(world, seed, lag, arm, force=None):
    msgs, clock, _ = run.inputs(seed,lag)
    ctrl = Controller(world.soundings,arm,force)
    ep = policy.dyn.Episode(run.PROFILE,msgs,ctrl,clock,world)
    while not ep.complete:
        ep.step()
    result = ep.result()
    assert ctrl.forced == bool(force)
    rows = [[m.ue,m.seq,m.born,m.due,end,int(ok),ep.runtime.egress.always_open.get(m)]
            for m,(end,ok) in sorted(result.items())]
    flows = run.verify_contract(rows)
    counts = dict(ep.runtime.resource)
    srs = 96*STEPS
    return dict(seed=seed,lag=lag,arm=arm,force=force,rows=rows,flows=flows,records=ctrl.records,
                attempts=ep.runtime.attempts,cost=counts,srs=srs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    folder = args.out
    folder.mkdir(exist_ok=True,parents=True)
    for seed in SEEDS:
        world = World(seed)
        with gzip.open(folder/f'{seed}.jsonl.gz','xt',encoding='utf8') as file:
            old.write_line(file,world.diagnostics())
            for lag in run.CLOCKS:
                baseline = play(world,seed,lag,'deadline')
                old.write_line(file,baseline)
                for arm in NAMES[1:]:
                    old.write_line(file,play(world,seed,lag,arm))
                first = next((r for r in baseline['records'] if r['close']),None)
                if first is not None:
                    old.write_line(file,play(world,seed,lag,'deadline',first))
        print(seed,flush=True)


if __name__ == '__main__':
    main()
