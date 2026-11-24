"""Paired H10 shared-resource check, without fitting or changing frozen policies."""
import csv
import gzip
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from tools import compare_kj1_batch_compute as bench
from tools import review_kj1_contention_rank as rank

trial, base, policy = rank.trial, rank.base, rank.policy
OUT = trial.OUT.parent / 'kj1_shared_stale_request_v1'
ARMS = ('deadline','risk','no_73','vq_73','no_137','vq_137')


class RiskDeadline(trial.quota.Controller):
    def __init__(self):
        super().__init__(trial.CAP, 'deadline', 0)
        self.risks = []

    def choose(self, state):
        b, m = state.tick//policy.air.CYCLE, len(state.issued)
        if self.book.batch != b:
            self.book.advance(b)
            self.history = policy.BatchHistory(state)
            assert not self.plan
            self.plan, _ = trial.quota.constrained_layout(state,self.history,self.book)
        original, physical = self.history.menu(state)
        menu = self.book.menu(original)
        grant = None
        if self.plan:
            target = self.plan.pop(0)
            grant = next(g for g in menu.values() if g and (g.ue,g.slot%2,g.retry)==target)
            if grant.ue >= 12 and not grant.retry:
                req = state.pending[grant.ue]
                start = grant.interval[0]//policy.air.US
                if req.low_us + 20000 <= start:
                    alternatives = [g for g in menu.values() if g and g.ue in self.history.due
                                    and not self.history.debt[g.ue] and g.slot==grant.slot
                                    and not rank.fits_together(state,self.history,self.book,g,grant,menu)]
                    replacement = min(alternatives,key=lambda g:g.ue) if alternatives else None
                    self.risks.append([b,m,grant.ue,grant.slot,req.low_us,req.high_us,
                                       replacement.ue if replacement else None])
                    if replacement:
                        assert all(x[0]!=replacement.ue for x in self.plan)
                        grant = replacement
        chosen = policy.action_id(grant)
        assert chosen in menu
        self.book.apply(grant)
        self.picks.append([b,m,chosen,physical,len(menu),None])
        return grant


def run(seed, lag, name, models):
    if name=='deadline':
        ctrl = trial.quota.Controller(trial.CAP,'deadline',0)
    elif name=='risk':
        ctrl = RiskDeadline()
    else:
        ctrl = trial.Actor(models[name],vq=name.startswith('vq'))
    messages,clock,radio = base.inputs(seed,lag)
    ep = policy.dyn.Episode(base.PROFILE,messages,ctrl,clock,radio)
    durations = []
    for tick in ep.points:
        ep.runtime.advance(tick)
        start = time.perf_counter_ns()
        ep.public.observe(tick,ep.port.drain())
        grants = []
        for _ in range(ep.max_grants_per_control):
            grant = ctrl.choose(ep.public)
            if grant is None:
                break
            ep.public.commit(grant)
            grants.append(grant)
        durations.append(time.perf_counter_ns()-start)
        for g in grants:
            ep.port.submit(g)
            ep.grant_log.append((tick,g.ue,g.width,g.interval,g.pid,g.ndi))
        ep.settle()
    ep.index=len(ep.points)
    ep.step()
    block=base.capture(ep,ep.result(),ctrl)
    flow=base.verify_contract(block['messages'])
    cost=block['cost']
    assert 4*len(block['grants'])==cost['dci_cce']
    assert ctrl.book.left_data==trial.CAP[1]-cost['dg_reserved_prb_symbols']
    assert sum(not a[5] for a in block['attempts'])==cost.get('empty_dg',0)
    assert len(durations)==205
    return dict(seed=seed,lag=lag,name=name,flow=flow,cost=cost,grants=block['grants'],
                messages=block['messages'],attempts=block['attempts'],
                risks=getattr(ctrl,'risks',[]),ns=durations)


def archives():
    p=OUT.parent/'industrial_skip_option_20261117'
    cases=[]
    for row in json.loads((p/'development.json').read_text('utf8')):
        path=p/f"dev_{row['seed']}.jsonl.gz"
        assert base.checksum(path)==row['archive']
        ue,pos,_=row['grants']['E']
        slot=2*row['pos'][0]+pos
        with gzip.open(path,'rt',encoding='utf8') as f:
            sides={key[-1]:block for key,block in map(json.loads,f)}
        event,= [a for a in sides['E']['attempts'] if a[:2]==[slot,ue]]
        assert not event[2]
        same_msg=next((r for r in sides['E']['messages'] if r[:2]==[ue,event[6]]), None)
        cases.append(dict(seed=row['seed'],lag=row['lag'],slot=slot,ue=ue,
                          empty=event[5]==0,decoded=bool(event[7]),
                          focal_event_timely=None if same_msg is None else bool(same_msg[5]),
                          saved_by_state=row['saved'],displaced_by_state=row['lost'],
                          empty_delta=row['sides']['S']['metrics']['empty']-row['sides']['E']['metrics']['empty']))
    assert len(cases)==64
    early={}
    with gzip.open(bench.ARCH/'heldout_traces.jsonl.gz','rt',encoding='utf8') as f:
        for r in map(json.loads,f):
            if r['arm'] in ('vq','rule'):
                v=early.setdefault(f"{r['arm']}_{r['replica']}",[0,0,0])
                for m in r['messages']:
                    if m[0]>=12:
                        v[0]+=1
                        v[1]+=int(m[6] is not None and m[6]<=(m[2]+15000)*1000)
                        v[2]+=int(m[8])
    return dict(cases=cases,early=early)


def main():
    start=time.monotonic()
    hardware=bench.machine()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    old=archives()
    models={name:trial.weights(int(name.split('_')[1]),name.split('_')[0]) for name in ARMS[2:]}
    summary=[]
    with torch.inference_mode(), gzip.open(OUT/'episodes.jsonl.gz','wt',encoding='utf8') as f:
        for name in ARMS:
            run(769849,0,name,models)
        for seed in range(769850,769858):
            for lag in base.CLOCKS:
                paired={}
                offset=(seed-769850+int(lag!=0))%len(ARMS)
                for name in ARMS[offset:]+ARMS[:offset]:
                    assert time.monotonic()-start < 600
                    row=run(seed,lag,name,models)
                    f.write(json.dumps(row,separators=(',',':'))+'\n')
                    paired[name]=row
                ref=paired['deadline']
                for name,row in paired.items():
                    assert [m[:4] for m in ref['messages']]==[m[:4] for m in row['messages']]
                    events=[(a[5],b[5]) for a,b in zip(ref['messages'],row['messages']) if a[0]>=12]
                    switches=[r for r in row['risks'] if r[-1] is not None]
                    if name=='risk' and not switches:
                        assert all(row[k]==ref[k] for k in ('messages','grants','attempts','cost'))
                    c=row['cost']
                    summary.append(dict(seed=seed,lag=lag,arm=name,generated=len(events),
                        timely=sum(b for a,b in events),saved=sum(b>a for a,b in events),
                        displaced=sum(a>b for a,b in events),grants=len(row['grants']),
                        empty=c.get('empty_dg',0),locked=c['dg_reserved_prb_symbols'],
                        actual=c['dg_actual_prb_symbols'],cce=c['dci_cce'],flex=sum(row['flow'][u] for u in policy.FLEX),
                        risk=len(row['risks']),switches=len(switches)))
            print('completed',seed,flush=True)
    with (OUT/'pairs.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    old['machine']=hardware
    old['elapsed_s']=time.monotonic()-start
    old['protocol_hash']=base.checksum(OUT/'PROTOCOL.md')
    old['weights']={k:base.checksum(trial.OUT/(k+'.pt')) for k in models}
    (OUT/'review.json').write_text(json.dumps(old,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
