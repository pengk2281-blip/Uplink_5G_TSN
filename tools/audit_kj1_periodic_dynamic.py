"""Reconcile the three archived continuous policies from grants to original-deadline endpoints."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path

from r20_6g_tsn.research.kj1_industrial_event_harq_v1 import Radio
from r20_6g_tsn.research.kj1_industrial_flow_profile_v1 import make_traffic


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'r20_6g_tsn/artifacts/kj1_periodic_dynamic_v1_20261115'
FLEX = {2, 5, 8, 11}
ARMS = ('fixed', 'repack', 'history')
PAIRS = (('fixed', 'repack'), ('fixed', 'history'), ('repack', 'history'))


def rows(name):
    with gzip.open(OUT / name, 'rt', encoding='utf8') as f:
        yield from map(json.loads, f)


def check_episode(key, stats, attempts, journal, decisions):
    lag, seed, arm = key
    radio = Radio(seed + 100000, Fraction(7382, 82608), Fraction(1, 7380))
    source = make_traffic('control', seed)
    ends = {(u,n):(b,d,end,ok,op) for u,n,b,d,end,ok,op in journal}
    assert {(m.ue,m.seq,m.born,m.due) for stream in source for m in stream} == {
        (u,n,b,d) for u,n,b,d,_,_,_ in journal}
    assert len(journal) == len(ends)
    tx = {}
    successful = defaultdict(list)
    for slot,ue,retry,pid,ndi,round_no,seq,ok in attempts:
        assert (slot,ue) not in tx
        tx[slot,ue] = retry,pid,ndi
        assert ok == (bool(round_no) and not radio.fails(ue,slot,round_no))
        if ok:
            successful[slot].append((ue,seq))
    extra = Counter()
    assert [row['batch'] for row in decisions] == list(range(205))
    for b,row in enumerate(decisions):
        p = b%2*6
        gs = row['grants']
        expected = {} if not 2 <= b < 202 else {
            str(u):ends[u,b//2-1][3] for u in range(p,p+6)}
        assert row['last'] == expected
        assert len(gs)<=4 and len({g[0] for g in gs}) == len(gs)
        assert row['actual'] == [[u,s%2,r] for u,s,_,_,_,_,r in gs]
        for pos in (0,1):
            occupied = set(range(27 if arm == 'fixed' else 18))
            for u in range(p+pos*3,p+pos*3+3):
                if b<200 and (arm=='fixed' or u not in FLEX):
                    successful[2*b+pos].append((u,b//2))
            for u,s,rb,w,ndi,pid,retry in gs:
                assert s//2 == b and w == (9 if u<12 else 15)
                if s%2!=pos:
                    continue
                blocks=set(range(rb,rb+w))
                assert 0<=rb<rb+w<=51 and not occupied & blocks
                occupied.update(blocks)
                if u<12:
                    assert arm!='fixed' and b<200 and u in FLEX and u//6==b%2 and not retry
                    successful[s].append((u,b//2))
                else:
                    assert tx.pop((s,u)) == (retry,pid,ndi)
        if arm!='history' or row['actual']==row['blind']:
            continue
        at_risk = {int(u) for u,v in expected.items() if not v}
        old = {u for u,_,_ in row['blind']}
        new = {u for u,_,_ in row['actual']}
        assert at_risk <= new and at_risk-old
        extra['direct_batches'] += 1
        extra['immediate_double_misses_avoided_on_own_prefix'] += len(at_risk-old)
        # Hold the blind plan's event UEs and time slots fixed. All other
        # optional statuses may yield. Required statuses can take either slot.
        ev = [pos for u,pos,_ in row['blind'] if u>=12]
        cce = len(ev)+len(at_risk) > 4
        bandwidth = sum((33-15*ev.count(pos))//9 for pos in (0,1)) < len(at_risk)
        extra['retaining_blind_events_' + ('both' if cce and bandwidth else
              'cce_only' if cce else 'prb_only' if bandwidth else 'fits')] += 1
        extra['same_event_plan'] += int([a for a in row['actual'] if a[0]>=12] ==
                                       [a for a in row['blind'] if a[0]>=12])
    assert not tx
    # Different gates have disjoint service. Reconstruct serialized ends
    # from the known slot completions with the archive's UE-order FIFO.
    expected_gate, expected_open = {}, {}
    for slot, packets in sorted(successful.items()):
        b,pos=divmod(slot,2)
        state_rank = sum(u<12 for u,_ in successful[2*b]) if pos else 0
        event_rank = 0
        open_free = ((b+1)*5000+pos*500)*1000
        for u,n in sorted(packets):
            if u<12:
                state_rank += 1
                gated=((b+1)*5000+500)*1000+1360*state_rank
            else:
                event_rank += 1
                gated=((b+1)*5000+pos*510)*1000+2160*event_rank
            open_free += 1360 if u<12 else 2160
            assert (u,n) not in expected_gate
            expected_gate[u,n],expected_open[u,n]=gated,open_free
    for k,(_,d,e,t,op) in ends.items():
        assert e==expected_gate.get(k) and op==expected_open.get(k) and t==(e is not None and e<=d*1000)
    costs=stats['cost']
    grants=[g for b in decisions for g in b['grants']]
    assert costs['dci_cce']==len(grants)*4 and costs['pdcch_reserved_cce']==205*16
    assert costs['cg_reserved_prb_symbols']==205*(6 if arm=='fixed' else 4)*9*12
    assert costs['dg_reserved_prb_symbols']==sum(g[3]*12 for g in grants)
    assert costs['cg_actual_prb_symbols']==200*(6 if arm=='fixed' else 4)*9*12
    assert costs['dg_actual_prb_symbols']==sum(g[0]<12 for g in grants)*108 + sum(bool(a[5]) for a in attempts)*180
    assert costs['event_crc_notifications']==len(attempts) and costs['periodic_crc_notifications']==sum(u<12 for u,n in expected_gate)
    assert costs['crc_notification_wait_ns']==lag*1000*(costs['periodic_crc_notifications']+len(attempts))
    assert costs['sr_reserved_prb_symbols']==205*24
    evidence=[]
    for u in range(12):
        data=[ends[u,n] for n in range(100)]
        flags=[d[3] for d in data]
        run=longest=0
        for flag in flags:
            run=0 if flag else run+1
            longest=max(longest,run)
        pairs=sum(not a and not b for a,b in zip(flags,flags[1:]))
        assert stats['flow'][u]==[u,100,sum(flags),pairs,longest]
        times=[v[2] for v in data if v[3]]
        evidence.append([lag,seed,arm,u,sum(flags),pairs,longest,max(y-x for x,y in zip(times,times[1:]))])
    assert stats['timely']==sum(v[3] for (u,_),v in ends.items() if u>=12)
    return ends,extra,evidence


def main():
    tables, details, evidence = {},{},[]
    expected_diffs=set()
    wanted={(l,s,a) for l in (0,500) for s in range(104000,104024) for a in ARMS}
    for (key,stats,att,j),(other,ds) in zip(rows('episodes.jsonl.gz'),rows('decisions.jsonl.gz'),strict=True):
        assert key==other
        wanted.remove(tuple(key))
        lag,seed,arm=key
        ends,extra,flow=check_episode(key,stats,att,j,ds)
        evidence.extend(flow)
        tables[arm]=ends
        group=details.setdefault(f'{lag}/{arm}',Counter())
        group.update(extra)
        group['sources_with_direct']+=bool(extra['direct_batches'])
        group['sources_with_double']+=any(r[5] for r in flow)
        group['gate_flips_events']+=stats['gate_flips']
        if arm=='history':
            for left,right in PAIRS:
                for (u,n),v in tables[left].items():
                    w=tables[right][u,n]
                    if v[3]!=w[3]:
                        expected_diffs.add((lag,seed,left,right,u,n,'saved' if w[3] else 'lost',v[2],w[2]))
            tables.clear()
    assert not wanted
    with (OUT/'differences.csv').open(encoding='utf8') as f:
        for r in csv.reader(f):
            if r[0]=='lag_us':
                continue
            lag,seed,l,z,_,u,n,_,_,effect,e,w=r[:12]
            expected_diffs.remove((int(lag),int(seed),l,z,int(u),int(n),effect,int(e) if e else None,int(w) if w else None))
    assert not expected_diffs
    with (OUT/'per_flow.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('lag_us seed arm ue timely_per_100 adjacent_double_misses longest_miss_run max_received_gap_ns'.split())
        writer.writerows(evidence)
    manifest=json.loads((OUT/'run.json').read_text())
    for name,digest in {**manifest['outputs'],'PROTOCOL.md':manifest['protocol_sha256']}.items():
        assert digest==hashlib.sha256((OUT/name).read_bytes()).hexdigest()
    (OUT/'audit.json').write_text(json.dumps(details,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
