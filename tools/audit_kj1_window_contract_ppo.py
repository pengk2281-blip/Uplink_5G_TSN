"""Reconcile the held-out H10 experiment from per-message and physical receipts."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from tools import run_kj1_window_contract_ppo as run


def recompute_egress(rows, decoded):
    messages = {(r[0],r[1]): r for r in rows}
    assert len(messages)==len(rows)
    seen = set()
    tails = {True:0,False:0}
    fifo = 0
    occupied = []
    last_rx = -1
    for ue,seq,rx_ns in decoded:
        key = ue,seq
        assert rx_ns>=last_rx and key not in seen
        seen.add(key)
        last_rx = rx_ns
        periodic = ue<12
        duration = (170 if periodic else 270)*8
        ready = rx_ns+500000
        start = max(ready,tails[periodic])
        opening = start//5000000*5000000 + 500000
        if periodic:
            start = max(start,opening)
            if start+duration>opening+10000:
                start = opening+5000000
        else:
            if start>=opening+10000:
                opening += 5000000
            if start<opening+10000 and start+duration>opening:
                start = opening+10000
        end = tails[periodic] = start+duration
        fifo = max(fifo,ready)+duration
        occupied.append((start,end))
        _,_,_,due,actual,ok,always = messages[key]
        assert actual==end and always==fifo and bool(ok)==(end<=due*1000)
    occupied.sort()
    assert all(x[1]<=y[0] for x,y in zip(occupied,occupied[1:]))
    assert all(r[4] is None and not r[5] and r[6] is None for k,r in messages.items() if k not in seen)


def physical(block,radio):
    slots, batches = Counter(), defaultdict(set)
    ndi = {}
    event_grants, actions = {}, []
    cost = Counter(block['cost'])
    for u,slot,rb,width,flag,pid,retry in block['grants']:
        batch, pos = divmod(slot,2)
        assert u not in batches[batch] and len(batches[batch])<4 and pid==0
        assert rb==18+slots[slot] and rb+width<=51
        assert width==(9 if u<12 else 15)
        assert flag==(ndi[u] if retry else 1-ndi.get(u,1))
        ndi[u]=flag
        batches[batch].add(u)
        slots[slot]+=width
        if u<12:
            assert u in run.policy.dyn.flex_ues(batch) and not retry
            action = 2*run.policy.FLEX.index(u)+pos
        else:
            assert (u,slot) not in event_grants
            event_grants[u,slot]=retry,flag
            action=8+4*(u-12)+2*int(retry)+pos
        actions.append((batch,action))
    assert actions==[(b,act) for b,_,act,_,_,_ in block['decisions'] if act!=run.policy.STOP]
    assert sum(slots.values())*12==cost['dg_reserved_prb_symbols']
    assert 4*len(actions)==cost['dci_cce']
    assert cost['cg_reserved_prb_symbols']==205*4*9*12
    assert cost['cg_actual_prb_symbols']==800*9*12 and cost['sr_reserved_prb_symbols']==205*24
    attempts=block['attempts']
    assert {(r[1],r[0]) for r in attempts}==set(event_grants) and len(attempts)==len(event_grants)
    decoded_event = {}
    for slot,u,retry,pid,flag,attempt,seq,ok in attempts:
        assert (retry,flag)==event_grants[u,slot] and bool(seq is None)==(attempt==0)
        assert bool(ok)==(bool(attempt) and not radio.fails(u,slot,attempt))
        if ok:
            assert (u,seq) not in decoded_event
            decoded_event[u,seq] = slot//2*5000000+4500000+(slot%2)*500000
    assert decoded_event=={(u,s):t for u,s,t in block['decoded'] if u>=12}
    assert sum(row[5]==2 for row in attempts)==cost['tb_retry']
    assert sum(row[5]==0 for row in attempts)==cost['empty_dg']
    assert cost['dg_actual_prb_symbols']==cost['dg_reserved_prb_symbols']-180*cost['empty_dg']
    return cost


def metrics(block, source, radio):
    rows=block['messages']
    assert [r[:4] for r in rows]==source
    run.verify_contract(rows)
    recompute_egress(rows,block['decoded'])
    cost=physical(block,radio)
    per_flow = [sum(row[5] for row in rows[u*100:(u+1)*100]) for u in range(12)]
    events = rows[1200:]
    attempted = {(r[1],r[6]) for r in block['attempts'] if r[6] is not None}
    never_sent = sum((r[0],r[1]) not in attempted for r in events)
    no_decode = sum(r[4] is None and (r[0],r[1]) in attempted for r in events)
    late = sum(r[4] is not None and not r[5] for r in events)
    assert never_sent+no_decode+late==sum(not r[5] for r in events)
    m = dict(events=len(events),on=sum(r[5] for r in events),flex=sum(per_flow[u] for u in run.policy.FLEX),
             fixed=sum(per_flow[u] for u in range(12) if u not in run.policy.FLEX),
             on_open=sum(r[6] is not None and r[6]<=r[3]*1000 for r in events),
             gate_lost=sum(not r[5] and r[6] is not None and r[6]<=r[3]*1000 for r in events),
             gate_saved=sum(bool(r[5]) and r[6]>r[3]*1000 for r in events),
             state_gate_flips=sum(bool(r[5])!=(r[6] is not None and r[6]<=r[3]*1000) for r in rows[:1200]),
             grants=cost['dci_cce']//4,cce=cost['dci_cce'],locked=cost['dg_reserved_prb_symbols'],
             actual=cost['dg_actual_prb_symbols'],empty=cost['empty_dg'],regrant=cost['regrant'],
             tb_retry=cost['tb_retry'],cg_locked=cost['cg_reserved_prb_symbols'],sr_locked=cost['sr_reserved_prb_symbols'],
             missed_unsent=never_sent,missed_no_decode=no_decode,missed_late=late)
    m.update(block['policy_counts'])
    def kind(action):
        if action==run.policy.STOP:
            return 'end'
        if action<8:
            return 'state'
        return 'retry' if (action-8)%4>=2 else 'new'
    movements=Counter(f'{kind(off)}_to_{kind(act)}' for _,_,act,_,_,off in block['decisions']
                      if off is not None and off!=act)
    assert sum(movements.values())==m.get('same_state_vq_change',0)
    m.update({'vq_switch_'+k:v for k,v in movements.items()})
    return m,per_flow,bytes(r[5] for r in rows)


def pair(left,right):
    a,_,x=left
    b,_,y=right
    assert len(x)==len(y)
    saved,lost=Counter(),Counter()
    for i,(old,new) in enumerate(zip(x,y)):
        if old!=new:
            (saved if new else lost)['event' if i>=1200 else 'state']+=1
    assert saved['event']-lost['event']==b['on']-a['on']
    fields=('on','flex','locked','actual','cce','grants','empty','tb_retry')
    return dict(saved_event=saved['event'],lost_event=lost['event'],saved_state=saved['state'],
                lost_state=lost['state'],**{k:b[k]-a[k] for k in fields})


def main():
    out=run.OUT
    receipt=json.loads((out/'run.json').read_text('utf8'))
    assert receipt['status']=='complete' and receipt['archive_sha256']==run.checksum(out/'episodes.jsonl.gz')
    assert receipt['training_sha256']==run.checksum(out/'training.json')
    assert all(run.checksum(run.ROOT/p)==v for p,v in receipt['code'].items())
    assert all(run.checksum(out/p)==v for p,v in receipt['frozen_weights'].items())
    training=json.loads((out/'training.json').read_text('utf8'))
    assert [r[0] for r in training['demonstrations']]==list(run.DEMO)
    max_error=0
    for rep in run.REPLICAS:
        log=training['replicas'][str(rep)]
        assert log['initial_probability_error']==0
        for mode in ('no_vq','vq'):
            assert [r[0] for update in log[mode] for r in update['episodes']]==list(run.TRAIN)
            assert len(log[mode])==16 and sum(x['optimizer_steps'] for x in log[mode])==512
            max_error=max(max_error,max(x['logp_replay_max_error'] for x in log[mode]))
    totals=defaultdict(Counter)
    paired=defaultdict(Counter)
    by_source=defaultdict(dict)
    details=[]
    seen=set()
    for_seed={}
    with gzip.open(out/'episodes.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            (seed,lag,rep,arm),block=json.loads(line)
            key=seed,lag,rep,arm
            assert seed in run.HELD and lag in run.CLOCKS and key not in seen
            seen.add(key)
            if seed not in for_seed:
                ms,_,radio=run.inputs(seed,0)
                for_seed[seed] = [[m.ue,m.seq,m.born,m.due] for m in ms],radio
            value=metrics(block,*for_seed[seed])
            by_source[seed,lag][rep,arm]=value
            totals[lag,rep,arm].update(value[0])
            details.append([*key,value[0],value[1],block['max_sr']])
    expected={(0,'window')}|{(r,a) for r in run.REPLICAS for a in ('bc','no_vq','vq','masked')}
    assert all(set(by_source[s,l])==expected for s in run.HELD for l in run.CLOCKS)
    differences=[]
    sources=defaultdict(list)
    for seed in run.HELD:
        deltas=defaultdict(list)
        for lag in run.CLOCKS:
            arms=by_source[seed,lag]
            for rep in run.REPLICAS:
                for left,right in (('window','vq'),('no_vq','vq'),('bc','vq'),('masked','vq'),
                                   ('window','no_vq'),('window','bc')):
                    vals=pair(arms[0 if left=='window' else rep,left],arms[rep,right])
                    paired[lag,rep,left,right].update(vals)
                    deltas[left,right].append(vals['on'])
                    differences.append([seed,lag,rep,left,right,vals])
        for tag,values in deltas.items():
            sources[tag].append(sum(values)/len(values))
    rng=np.random.default_rng(20261116)
    ix=rng.integers(0,len(run.HELD),size=(20000,len(run.HELD)))
    summary={}
    for (left,right),values in sources.items():
        v=np.array(values)
        summary[f'{right}-{left}']=dict(mean=v.mean(),ci95=np.quantile(v[ix].mean(1),[.025,.975]).tolist(),
                                         wins=int((v>0).sum()),ties=int((v==0).sum()),losses=int((v<0).sum()),
                                         by_source=values)
    output=dict(episodes=len(seen),sources=len(for_seed),max_logp_error=max_error,
                sha256=receipt['archive_sha256'],audit_code_sha256=run.checksum(Path(__file__)),
                totals=[[*k,dict(v)] for k,v in sorted(totals.items())],
                pairs=[[*k,dict(v)] for k,v in sorted(paired.items())],source_intervals=summary)
    run.save(out/'paired_sources.json',dict(episodes=details,pairs=differences))
    run.save(out/'audit.json',output)
    print('verified',len(seen),'episodes;',len(for_seed),'independent sources')
    for tag,item in summary.items():
        print(tag,round(item['mean'],3),item['ci95'],(item['wins'],item['ties'],item['losses']))


if __name__=='__main__':
    main()
