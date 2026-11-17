"""Replay the frozen 408 two-AGV forks through an event-timed physical control loop."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from tools import agv_processing_control_kernel as kernel
from tools import check_agv_processing_retry as radio

DEST = radio.DEST.parent / 'agv_processing_control_pairs_v1_20261115'
N = 11_996
NS = 1_000_000_000
TIME = np.arange(600) / 10
EPS_MM = 0.00001
MODES = ('main', 'future', 'pid', 'drop', 'steady', 'cloud_deadline')
RADIO_GROUP = {'dl': '*Downlink*', 'ul': '*Uplink*', 'fifo': '*_fifo.csv', 'deadline': '*_deadline.csv'}


@dataclass(frozen=True)
class CarTrace:
    car: str
    start: int
    base: tuple
    changes: tuple


@dataclass
class Case:
    phase: int
    offset: int
    gen: int
    cutoff: int
    features: tuple
    plans: tuple
    nominal: tuple
    network: tuple

    @property
    def label(self):
        return f'{self.phase}/{self.offset}/{self.gen}'


@lru_cache(maxsize=None)
def histogram(name):
    path, = (DEST / 'sources').glob(RADIO_GROUP[name])
    if name in ('ul', 'dl'):
        data = np.loadtxt(path)
        lo, hi, w = data[:-1, 0]*1e6, data[1:, 0]*1e6, data[:-1, 1]
        assert data[-1, 1] == 0
    else:
        data = np.loadtxt(path, delimiter=',', skiprows=1)
        lo, hi, w = data[:, 2]*1e3, data[:, 3]*1e3, data[:, 0]
    used = w > 0
    lo, hi, w = lo[used], hi[used], w[used]
    # The original SCHED_DEADLINE histogram puts its last eight samples
    # at a single bound. Preserve that point mass in the inverse CDF.
    assert np.all(hi >= lo) and np.all(np.diff(lo) >= 0)
    cum = np.cumsum(w/w.sum())
    cum[-1] = 1
    return lo, hi, np.r_[0., cum]


@lru_cache(maxsize=128)
def draws(name, seed, car, count):
    role = {'fifo': 0, 'deadline': 0, 'dl': 1, 'ul': 2}[name]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 'AB'.index(car), role])))
    q = rng.random(count)
    lo, hi, cum = histogram(name)
    j = np.searchsorted(cum[1:], q, side='right')
    return np.rint(lo[j] + (hi[j]-lo[j]) * (q-cum[j]) / (cum[j+1]-cum[j])).astype(np.int64)


def network_cases():
    with gzip.open(radio.DEST/'post_forks.jsonl.gz', 'rt', encoding='utf-8') as f:
        records = [row for row in map(json.loads, f) if row['base']['direction'] == -1
                   and max(row['base']['timing_a']['fast_delay_span_ns']) <= 1_000_000
                   < max(row['base']['timing_b']['fast_delay_span_ns'])]
    cases = []
    for row in records:
        phase, offset, g = (row[name] for name in ('phase', 'offset', 'gen'))
        blocks = radio.blocks_for(phase, offset, 0)
        nominal_log, _ = radio.simulate(blocks)
        nominal = radio.evaluate(blocks, nominal_log)
        assert nominal.counts == (6, 6, 20, 20)
        normal = {}
        for u in 'AB':
            fs = [blocks[u, i].frames[0] for i in range(6)]
            lags = tuple(nominal.ends[f]-f.born for f in fs)
            assert lags[:2] == lags[4:6]
            normal[u] = CarTrace(u, fs[0].born, lags[:4], ())
        # The 20ms clock shift preserves all release, grant and gate phases. Verify
        # the finite end of a failed cycle drains before the next generation's admissions.
        nominations, costs, features = [], [], []
        focal = ('A', g)
        common_prefix = None
        for name in ('A', 'B'):
            log, (_, peer, slot) = radio.simulate(blocks, {focal}, focal, name == 'A')
            assert peer == ('B', g)
            prefix = radio.public_view(log, slot)
            if common_prefix is None:
                common_prefix = prefix
            assert prefix == common_prefix
            out = radio.evaluate(blocks, log)
            assert list(out.vector()) == row['base'][name.lower()]
            assert out.grants == 13 and out.counts[2:] == (20, 20)
            for i in range(6):
                group = [r for r in log if r[1][1] == i]
                last_end = max(out.ends[f] for u in 'AB' for f in blocks[u, i].frames) + radio.cal.OLD['GAP']
                if i < 5:
                    next_start = min(radio.publish(s) for s, k, _, _ in log if k[1] == i+1)
                else:
                    next_start = min(radio.publish(s) for s, k, _, _ in nominal_log if k[1] == 2) + 4*radio.PERIOD
                assert last_end < next_start
                assert max(radio.publish(r[0]) for r in group) < next_start
            order = (focal, peer) if name == 'A' else (peer, focal)
            projected = [(s, k, n, ok is not False) for s, k, n, ok in prefix]
            projected.extend((slot+j, k, 0, True) for j, k in enumerate(order))
            future_ends = radio.all_ends(blocks, projected)
            cars = []
            for u in 'AB':
                trace = normal[u]
                fast = [blocks[u, i].frames[0] for i in range(6)]
                changes = tuple((i, out.ends[f]-f.born) for i, f in enumerate(fast)
                                if out.ends[f]-f.born != trace.base[i % 4])
                assert all(i >= g for i, _ in changes)
                cars.append(CarTrace(u, trace.start, trace.base, changes))
                frame = fast[g]
                assert future_ends[frame] == out.ends[frame]
                features.append(future_ends[frame]-frame.born)
            nominations.append(tuple(cars))
            costs.append(dict(fast=2*N-12+sum(out.counts[:2]), ordinary=(N//4-2)*20+sum(out.counts[2:]),
                              grants=2*N-12+out.grants, timely_only_in_A=row['base']['saved'],
                              timely_only_in_B=row['base']['lost'],
                              ordinary_retimed=row['base']['ordinary_earlier']+row['base']['ordinary_later']))
        assert costs[1]['fast']-costs[0]['fast'] == 1
        ages = tuple(slot*radio.D0-blocks[u, g].frames[0].born for u in 'AB')
        cases.append(Case(phase, offset, g, slot*radio.D0, ages+tuple(features),
                          tuple(nominations), tuple(normal.values()), tuple(costs)))
    assert len(cases) == 408 and len(set(c.label for c in cases)) == 408
    assert set(Counter((c.phase, c.offset) for c in cases).values()) == {6}
    return cases


def clocks(trace, mode, gen):
    born = trace.start + np.arange(N, dtype=np.int64)*radio.PERIOD
    uplink = born + np.resize(trace.base, N)
    shift = 4000 if mode in ('steady','source_index_steady') else 0
    for i, latency in trace.changes:
        uplink[i+shift] = born[i+shift] + latency
    cpu = 'deadline' if mode == 'cloud_deadline' else 'fifo'
    ready = uplink + draws(cpu, 2601, trace.car, N)
    dl = draws('dl', 2601, trace.car, N)
    if mode == 'future':
        ready[gen] = uplink[gen] + draws(cpu, 2602, trace.car, N)[gen]
        dl = dl.copy()
        dl[gen] = draws('dl', 2602, trace.car, N)[gen]
    apply = ready + dl
    assert np.max(apply) < 60*NS
    if mode in ('source_index_start','source_index_steady'):
        # With contiguous 0-based packets the public C++ prepends a dummy
        # zero to its vector, then accesses that vector by RECEIVED sequence.
        # The first return re-applies zero; the last sampled force never acts.
        assert born[0] > 0 and np.all(np.diff(uplink) > 0)
        assert np.all(np.diff(ready) > 0) and np.all(np.diff(apply) > 0)
        assert np.all(ready[:-1] <= apply[1:])
        apply = np.r_[apply[1:], np.int64(-1)]
    return born, uplink, ready, apply


def car_results(keys, mode, step):
    bank = {}
    for first in range(0, len(keys), 48):
        batch = keys[first:first+48]
        arrays = [clocks(t, mode, g) for t, g in batch]
        result = kernel.simulate(*(np.stack(x) for x in zip(*arrays)),
                                 side=[-1 if t.car == 'A' else 1 for t, _ in batch],
                                 controller=('pid' if mode == 'pid' else 'lqr'),
                                 sem=('deadline' if mode == 'drop' else 'latest'), omega=.1,
                                 max_step_ns=step)
        for i, key in enumerate(batch):
            bank[key] = (result['position'][i, :600].copy(), int(result['first_tip_ns'][i]),
                         float(result['max_abs_angle'][i]),
                         {name: int(x[i]) for name, x in result['counts'].items()})
    return bank


def evaluate_pair(a, b):
    err = b[0] - a[0] - 1.
    ok = a[1] == b[1] == -1
    summary = dict(tip_ns=[a[1], b[1]], max_angle_rad=[a[2], b[2]], counts=[a[3], b[3]])
    if ok:
        assert np.isfinite(err).all()
        mse = float(np.mean(err*err))
        summary.update(mse_m2=mse, rmse_mm=1000*np.sqrt(mse),
                       tracking_rmse_mm=[1000*np.sqrt(np.mean((c[0]-(10*np.sin(.1*TIME)+off))**2))
                                         for c, off in ((a,-.5), (b,.5))])
    return summary, err


def mode_rows(cases, mode, step=1_000_000, witness=None):
    def key(c, trace):
        return (trace, c.gen if mode == 'future' else -1)
    keys = list(dict.fromkeys(key(c, t) for c in cases for order in (*c.plans, c.nominal) for t in order))
    bank = car_results(keys, mode, step)
    rows = {}
    for c in cases:
        arms, errors = [], []
        for order in (*c.plans, c.nominal):
            a, b = (bank[key(c,t)] for t in order)
            stats, err = evaluate_pair(a,b)
            arms.append(stats)
            errors.append(err)
        valid = ['rmse_mm' in arm for arm in arms]
        if valid[0] and valid[1]:
            delta = arms[1]['rmse_mm']-arms[0]['rmse_mm']
            winner = 'A' if delta > EPS_MM else 'B' if delta < -EPS_MM else 'tie'
            max_move = float(np.max(np.abs(errors[0]-errors[1]))*1000)
        else:
            delta = max_move = None
            winner = 'only_A_upright' if valid[0] else 'only_B_upright' if valid[1] else 'both_tip'
        if witness is not None and c.label in witness:
            witness[c.label][mode] = [[float(x) if np.isfinite(x) else None for x in e] for e in errors[:2]]
        rows[c.label] = dict(arms=arms, delta_rmse_mm=delta, winner=winner, max_move_mm=max_move)
    return rows, len(keys)


def describe(x):
    a = [float(t) for t in x if t is not None]
    if not a:
        return None
    return dict(min=min(a), median=float(np.median(a)), mean=float(np.mean(a)), max=max(a))


def summarize(cases, rows):
    allrows = list(rows.values())
    valid = [r for r in allrows if r['delta_rmse_mm'] is not None]
    summary = dict(winners=dict(Counter(r['winner'] for r in allrows)),
                   nominal_both_upright=sum('rmse_mm' in r['arms'][2] for r in allrows),
                   nominal_rmse_mm=describe(r['arms'][2].get('rmse_mm') for r in allrows),
                   rmse_A_mm=describe(r['arms'][0].get('rmse_mm') for r in allrows),
                   rmse_B_mm=describe(r['arms'][1].get('rmse_mm') for r in allrows),
                   delta_rmse_mm=describe(r['delta_rmse_mm'] for r in valid),
                   abs_delta_mm=describe(abs(r['delta_rmse_mm']) for r in valid),
                   max_move_mm=describe(r['max_move_mm'] for r in valid),
                   oracle_advantage_vs_best_constant_mm=None,
                   gen_winners={str(g):dict(Counter(rows[c.label]['winner'] for c in cases if c.gen == g))
                                for g in range(6)})
    if valid:
        d = np.array([r['delta_rmse_mm'] for r in valid])
        summary['oracle_advantage_vs_best_constant_mm'] = float(min(np.mean(np.maximum(d,0)),np.mean(np.maximum(-d,0))))
    return summary


def choose(cases, modes):
    predictions = {}
    for c in cases:
        neighbors = [other for other in cases if (other.phase, other.offset) != (c.phase, c.offset)]
        def distance(other):
            return (sum(abs(x-y) for x,y in zip(c.features,other.features)), other.phase, other.offset)
        nearest = sorted((other for other in neighbors if other.gen == c.gen),key=distance)[:5]
        def vote(group):
            return 'A' if np.mean([modes['main'][other.label]['delta_rmse_mm'] for other in group]) > 0 else 'B'
        predictions[c.label] = dict(lookup=vote(nearest), fixed=vote(neighbors),
                                    neighbors=[other.label for other in nearest])
    scores = {}
    for mode, rows in modes.items():
        scores[mode] = {}
        for rule in ('lookup','fixed'):
            ds, right, wrong = [], 0, 0
            for label, row in rows.items():
                d = row['delta_rmse_mm']
                if d is None:
                    continue
                choice = predictions[label][rule]
                ds.append(max(0.,-d if choice == 'A' else d))
                if row['winner'] in ('A','B'):
                    right += choice == row['winner']
                    wrong += choice != row['winner']
            scores[mode][rule] = dict(right=right, wrong=wrong, regret_mm=describe(ds))
    return predictions, scores


def calibration():
    # Linearization of the checked nonlinear mass matrix, input held between samples.
    mass, cart, length, gravity, inertia = .2,.5,.3,9.8067,.006
    j = inertia + mass*length**2
    inv = np.linalg.inv([[cart+mass, -mass*length],[-mass*length,j]])
    a = np.zeros((4,4))
    a[0,1] = a[2,3] = 1
    a[[1,3],2] = inv[:,1]*mass*gravity*length
    b = np.zeros((4,1))
    b[[1,3],0] = inv[:,0]
    lift = np.zeros((5,5))
    lift[:4,:4], lift[:4,4:] = a,b
    gain = np.array([[-3.162277660168483,-6.105688949485788,49.16351188321586,7.204143097154165]])
    out = {}
    for period in (1_000_000,5_000_000):
        count = 59_980_000_000//period
        e = expm(lift*period/NS)
        clock = np.tile(np.arange(count,dtype=np.int64)*period,(2,1))
        ul = clock + np.stack([draws('ul',2601,u,count) for u in 'AB'])
        ready = ul + np.stack([draws('fifo',2601,u,count) for u in 'AB'])
        dl = ready + np.stack([draws('dl',2601,u,count) for u in 'AB'])
        item = {'linear_zoh_spectral_radius':float(max(abs(np.linalg.eigvals(e[:4,:4]-e[:4,4:]@gain)))),
                'samples_per_car':count}
        for ctrl in ('lqr','pid'):
            result = kernel.simulate(clock,ul,ready,dl,side=[-1,1],controller=ctrl,omega=.1)
            cars = [(result['position'][i,:600],int(result['first_tip_ns'][i]),float(result['max_abs_angle'][i]),
                     {s:int(n[i]) for s,n in result['counts'].items()}) for i in (0,1)]
            item[ctrl], _ = evaluate_pair(*cars)
        out[str(period)] = item
    return out


def verify_continuous_radio(case, arm, shift):
    # Independently enumerate every D0 slot without using the short-window
    # expansion. This checks its continuation, ordinary carry-over and tail.
    last_end = 0
    fresh = sorted((t.start+i*radio.PERIOD,t.car,i) for t in case.nominal for i in range(N))
    ix, fault_slot, retried = 0, None, False
    waiting = {u:[] for u in 'AB'}
    failed = None
    totals = Counter()
    expected = {t.car:clocks(t,'steady' if shift else 'main',-1)[1] for t in case.plans[arm]}
    fgen = case.gen+shift
    def dispatch(u,i,frames,slot):
        nonlocal last_end
        ready = radio.publish(slot)
        for frame in frames:
            end = radio.cal.finish(ready,last_end,frame.payload,True)
            last_end = end + radio.cal.OLD['GAP']
            if not frame.flow:
                assert expected[u][i] == end
                totals['fast'] += end <= frame.deadline
            else:
                totals['ordinary'] += end <= frame.deadline
    for slot in range(60*NS//radio.D0):
        now = slot*radio.D0
        new = fresh[ix] if ix < len(fresh) and fresh[ix][0] <= now else None
        can_retry = fault_slot is not None and not retried and radio.publish(fault_slot) < now
        if can_retry and (arm == 0 or new is None or slot > case.cutoff//radio.D0+shift*8):
            dispatch('A',fgen,failed,slot)
            retried = True
        elif new is not None:
            born,u,i = new
            if i % 4 == 0:
                waiting[u].extend(radio.cal.Frame(u,f,born,radio.cal.ORD_BYTES) for f in range(1,11))
            frames = radio.cal.pack(u,born,radio.cal.ORD_BYTES,waiting[u])
            if u == 'A' and i == fgen:
                failed, fault_slot = frames,slot
            else:
                dispatch(u,i,frames,slot)
            ix += 1
        else:
            continue
        totals['grants'] += 1
    assert ix == 2*N and retried and all(not w for w in waiting.values())
    assert last_end < 60*NS and all(v == case.network[arm][k] for k,v in totals.items())
    return dict(totals)


def draw_witness(witness):
    """Show the first registered pair on equal time axes with explicit length units."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    has_cjk = any(f.name == 'Microsoft YaHei' for f in font_manager.fontManager.ttflist)
    if has_cjk:
        plt.rcParams['font.family'] = 'Microsoft YaHei'
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), layout='constrained')
    first = next(iter(witness.values()))
    panels = [('main',0,1e6,'启动时','At startup','µm'), ('steady',20,1e9,'运行 20 s 后','After 20 s','nm')]
    for ax, (mode, start, scale, zh, en, unit) in zip(axes, panels):
        aa, bb = np.asarray(first[mode])
        use = (TIME >= start) & (TIME <= start+8)
        ax.plot(TIME[use]-start,(bb-aa)[use]*scale, color='#206a76', linewidth=2)
        ax.axhline(0,color='#555555',linewidth=.6)
        ax.set(xlim=(0,8),title=(zh if has_cjk else en),
               xlabel=('相对该 5 ms 周期起点的时间 (s)' if has_cjk else 'Time from start of focal period (s)'),
               ylabel=(('两种排法的车距差' if has_cjk else 'Difference in separation')+f' ({unit})'))
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.18)
    fig.savefig(DEST/'witness_distance.png',dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save', action='store_true', help='write the fixed result bundle to the artifact directory')
    parser.add_argument('--source-index', action='store_true', help='check the literal C++ command vector indexing')
    args = parser.parse_args()
    cases = network_cases()
    print(f'original forks verified: {len(cases)}',flush=True)
    if args.source_index:
        run = {}
        for mode in ('source_index_start','source_index_steady'):
            rows,_ = mode_rows(cases,mode)
            run[mode] = dict(summary=summarize(cases,rows),pairs=rows)
            print(mode,run[mode]['summary']['winners'],flush=True)
        if args.save:
            with gzip.open(DEST/'source_index.json.gz','wt',encoding='utf-8') as f:
                json.dump(run,f,allow_nan=False,separators=(',',':'))
        return
    subset = [cases[i] for i in (0,len(cases)//2,len(cases)-1)]
    witness = {c.label:{} for c in subset}
    modes, summary = {}, {}
    for mode in MODES:
        modes[mode], size = mode_rows(cases,mode,witness=witness)
        summary[mode] = summarize(cases,modes[mode])
        print(f'{mode}: {size} unique car traces, {summary[mode]["winners"]}',flush=True)
    predictions, scores = choose(cases,modes)
    flips = [c.label for c in cases if {modes['main'][c.label]['winner'],modes['future'][c.label]['winner']} == {'A','B'}]
    fine, _ = mode_rows(subset,'main',100_000)
    finer, _ = mode_rows(subset,'main',50_000)
    steps = {c.label:dict(main=modes['main'][c.label]['delta_rmse_mm'],fine=fine[c.label]['delta_rmse_mm'],
                          finer=finer[c.label]['delta_rmse_mm']) for c in subset}
    assert all(abs(v['main']-v['finer']) < EPS_MM/100 for v in steps.values())
    network = {key:sorted({c.network[arm][key] for c in cases}) for key,arm in
               [('fast',0),('ordinary',0),('grants',0)]}
    network['B_fast'] = sorted({c.network[1]['fast'] for c in cases})
    network['ord_retimed_cases'] = sum(c.network[0]['ordinary_retimed'] > 0 for c in cases)
    assert all(c.network[0]['grants']==c.network[1]['grants'] and c.network[0]['ordinary']==c.network[1]['ordinary']
               for c in cases)
    network.update(cce_per_arm=network['grants'][0]*4,pusch_prb_symbols_per_arm=network['grants'][0]*720,
                   srs_prb_symbols_per_arm=60*NS//radio.D0*120)
    continuous = {c.label:{str(shift):[verify_continuous_radio(c,arm,shift) for arm in range(2)]
                           for shift in (0,4000)} for c in subset}
    # Only the two samples with unapplied new commands may differ in the
    # matched-future test. Their uplink ingress is strictly after commitment.
    for c in cases:
        for t in c.plans[0]:
            if t.changes:
                assert all(i >= c.gen for i,_ in t.changes)
        assert all(delay > age for delay,age in zip(c.features[2:],c.features[:2]*2))
    result = dict(cases=len(cases), duration_s=60, samples=N, summary=summary, public=scores,
                  flipped_future=flips, network=network, continuous=continuous, calibration=calibration(), numerical=steps,
                  sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (DEST/'sources').iterdir()})
    if args.save:
        (DEST/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        with gzip.open(DEST/'pairs.jsonl.gz','wt',encoding='utf-8') as f:
            for c in cases:
                item = dict(case=c.label, phase_ns=c.phase,offset_ns=c.offset,gen=c.gen,cutoff_ns=c.cutoff,
                            public_features_ns=c.features, decisions=predictions[c.label], network=c.network,
                            plans=[[[t.car,t.start,t.base,t.changes] for t in order] for order in c.plans],
                            physical={mode:rows[c.label] for mode,rows in modes.items()})
                f.write(json.dumps(item,allow_nan=False,separators=(',',':'))+'\n')
        with gzip.open(DEST/'witness_series.json.gz','wt',encoding='utf-8') as f:
            json.dump(dict(time_s=TIME.tolist(),distance_error_m=witness),f,allow_nan=False)
        draw_witness(witness)
    print('future sign reversals:',len(flips),'public:',scores['main'],flush=True)


if __name__ == '__main__':
    main()
