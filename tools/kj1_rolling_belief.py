"""Online factorized particle approximation of the K-J1 public-history posterior (µs)."""
import numpy as np

from tools import run_kj1_window_contract_ppo as base

EMPTY = -2_000_000
N_UE = 12
N_PART = 512
WORLDS = 12
DEPTH = 24
SUCCESS = np.array([1 - float(base.EVENT_RATE), 1 - float(base.RETRY_RATE)])


def births(rng, previous, start):
    """One possible arrival in [start,start+5000); the renewal has minimum gap 20 ms."""
    low = np.where(previous == EMPTY, 0, previous + 20000)
    high = np.where(previous == EMPTY, 34999, previous + 50000)
    if start >= 1_000_000:
        return np.full_like(previous, EMPTY)
    low = np.maximum(start, low)
    if np.any(high < low):
        raise ValueError('incompatible surviving renewal')
    proposed = rng.integers(low, high + 1)
    return np.where(proposed < start + 5000, proposed, EMPTY)


def transition(rng, particles, start, slots, retries, crc, sr):
    last, sent, buffered = particles
    new = births(rng, last, start)
    slots = slots[:, None]
    retries = retries[:, None]
    tx = start + 4000 + 500 * slots
    at_tx = np.where((new != EMPTY) & (new <= tx), new, last)
    fresh = (at_tx != sent) & (at_tx > tx - 20000)
    reused = retries & (buffered != EMPTY)
    data = (slots >= 0) & (reused | fresh)
    probability = np.where(data, SUCCESS[reused.astype(int)], 0.)
    known = crc[:, None]
    weight = np.where(known < 0, 1., np.where(known > 0, probability, 1. - probability))
    ok = np.where(known < 0, rng.random(last.shape) < probability, known > 0)
    sent = np.where(data & ~reused, at_tx, sent)
    buffered = np.where(slots < 0, buffered, np.where(data & ~ok & ~retries, at_tx, EMPTY))
    at_sr = np.where((new != EMPTY) & (new <= start + 4500), new, last)
    pos = (slots < 0) & (at_sr != sent) & (at_sr > start + 4500 - 20000)
    weight *= (sr[:, None] < 0) | (pos == sr[:, None])
    return (np.maximum(last, new), sent, buffered), pos, ok, weight


def resample(rng, weight, count):
    # Row-wise randomized stratification. Output particle positions need not correspond across UEs.
    total = weight.cumsum(axis=1)
    positions = ((np.arange(count) + rng.random((len(weight),count))) / count) * total[:, -1:]
    if np.any(total[:, -1] <= 0):
        raise ArithmeticError('particle filter exhausted')
    indices = np.array([np.searchsorted(row, p, side='right') for row,p in zip(total,positions)])
    for row in indices:
        rng.shuffle(row)
    return indices


class Filter:
    def __init__(self):
        self.rng = np.random.default_rng(2026111701)
        self.parts = tuple(np.full((N_UE,N_PART), EMPTY, dtype=np.int64) for _ in range(3))
        self.observations = {}
        self.grants = {}
        self.log = []
        self.rescues = 0

    def records(self, records):
        for _, (kind, item) in records:
            if kind == 'sr':
                t, active, suppressed = item
                self.observations[t//5_000_000, 'sr'] = [(-1 if u in suppressed else int(u in active))
                                                        for u in range(12,24)]
            elif kind == 'radio' and 12 <= item[0] < 24:
                u, start, ok = item
                self.observations[start//5_000_000, u] = int(ok)

    def evidence(self, b, complete):
        grants = self.grants[b]
        slots = np.array([grants[u][0] if u in grants else -1 for u in range(12,24)])
        retries = np.array([bool(grants[u][1]) if u in grants else False for u in range(12,24)])
        crc = np.array([self.observations.get((b,u),-1) for u in range(12,24)])
        sr = np.array(self.observations.get((b,'sr'), [-1]*12))
        if complete:
            assert (b,'sr') in self.observations and np.all((slots >= 0) == (crc >= 0))
        else:
            assert (b,'sr') not in self.observations
        return slots,retries,crc,sr

    def condition(self, b, obs, count):
        p, sr, ok, weight = transition(self.rng, self.parts, b*5000, *obs)
        result = [np.empty((12,count),dtype=np.int64) for _ in range(5)]
        for u in range(12):
            arrays = [v[u:u+1] for v in (*p,sr,ok)]
            weights = weight[u:u+1]
            if not weights.any():
                # Refilter the affected UE from the original empty prior at higher resolution.
                self.rescues += 1
                for size in (8192,65536):
                    try:
                        prior = tuple(np.full((1,size),EMPTY,dtype=np.int64) for _ in range(3))
                        for k, history in enumerate([*self.log[:b],obs]):
                            args = [x[u:u+1] for x in history]
                            pp, ss, oo, ww = transition(self.rng,prior,k*5000,*args)
                            idx = resample(self.rng,ww,size if k<b else count)
                            sampled = [np.take_along_axis(v,idx,axis=1) for v in (*pp,ss,oo)]
                            prior = sampled[:3]
                        for output,x in zip(result,sampled):
                            output[u] = x[0]
                        break
                    except ArithmeticError:
                        if size == 65536:
                            raise
                continue
            ix = resample(self.rng,weights,count)[0]
            for output,x in zip(result,arrays):
                output[u] = x[0,ix]
        return result

    def observe(self, b, records):
        self.records(records)
        if b >= 2:
            evidence = self.evidence(b-2,True)
            self.parts = tuple(self.condition(b-2,evidence,N_PART)[:3])
            self.log.append(evidence)

    def worlds(self, b):
        if b:
            initial = self.condition(b-1,self.evidence(b-1,False),WORLDS)
        else:
            shape = (12,WORLDS)
            initial = [np.full(shape,EMPTY)]*3 + [np.zeros(shape,int)]*2
        state = np.ascontiguousarray(np.stack(initial).transpose(2,1,0), dtype=np.int32)
        last = state[:,:,0].copy()
        arrivals = []
        for d in range(DEPTH):
            new = births(self.rng,last,(b+d)*5000)
            arrivals.append(new)
            last = np.maximum(last,new)
        arrivals = np.ascontiguousarray(np.stack(arrivals,axis=1),dtype=np.int32)
        success = np.ascontiguousarray(self.rng.random((WORLDS,DEPTH,12,2,2)) < SUCCESS,dtype=np.uint8)
        return state,arrivals,success
