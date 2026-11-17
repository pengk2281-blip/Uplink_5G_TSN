"""Read frozen development ledgers only. All times in simulator ticks."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

from r20_6g_tsn.research import kj1_scenario_common_e1_v1 as model
from r20_6g_tsn.artifacts.kj1_strong_rule_headroom_efficiency_v1_20261103.fast import QueryView

R, CYCLE = model.R, model.S.CYCLE
HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1]/'r20_6g_tsn/artifacts/kj1_window_residual_frozen_dev_v1_20261107'
POINTS = model.control_points(1005*R.MS)
EPOCHS = (0, 1920)


def read(folder, name):
    return json.loads(gzip.decompress((folder/(name+'.json.gz')).read_bytes()))


def finish(rx, phase):
    return phase+((rx+R.FORWARD-phase)//CYCLE+2)*CYCLE


def geometry():
    law, end = model.binding()
    public = model.PublicState(law,end,1005*R.MS)
    v = QueryView.from_public(public)
    menu = {}
    for tick in POINTS:
        v.tick=tick
        grants=[v.grant(4,row) for row in v.rows() if row[4]==12]
        menu[tick]=[g for g in grants if v.legal(g)]
    return public._cells,menu


def request(ue,born,cells):
    # Arrivals are used by the evaluator only to reconstruct the first SR on
    # this deterministic, dedicated calendar. The public bounds use SR alone.
    epoch=born//R.MS
    epoch+=(ue-epoch)%2
    slot,symbol=cells[(ue//2)//12]
    sent,end=R.span(epoch,slot,symbol,1)
    return end+R.DECODE,(max(1,(sent-2*R.MS)//R.MS+1)+2)*R.MS,(min(998,sent//R.MS)+2)*R.MS


def conflict(g,h):
    return (max(g.interval[0],h.interval[0])<min(g.interval[1],h.interval[1])
            and max(g.rb,h.rb)<min(g.rb+g.width,h.rb+h.width))


def event_map(rows):
    return {int(r['token'].split(':')[-1]):r for r in rows if r['class_id']=='E2'}


def scan(sample, phase, cells, menu):
    stem=f'D{sample}_P{phase}_'
    folder=ARCHIVE/(stem+'WINDOW')
    rows=read(folder,'endpoint')
    base=event_map(rows)
    models=[event_map(read(ARCHIVE/(stem+f'new_VQ_{i}'),'endpoint')) for i in (0,1)]
    seed_services=[]
    for seed in (0,1):
        ledger=read(ARCHIVE/(stem+f'new_VQ_{seed}'),'grants')
        services=defaultdict(list)
        for raw in ledger:
            grant=R.Grant(**raw)
            services[grant.ue,grant.interval[1]+R.DECODE].append(grant)
        seed_services.append(services)
    assert all(len(a)==10000 and all((r['token'],r['generation_tick'],r['deadline_tick'])==
        (base[u]['token'],base[u]['generation_tick'],base[u]['deadline_tick']) for u,r in a.items()) for a in models)
    grants=[R.Grant(**g) for g in read(folder,'grants')]
    traces=read(folder,'trace')
    offered=defaultdict(list)
    grant_index=0
    for row in traces:
        actual=row['menu'][row['pick']]
        if actual is not None:
            assert R.Grant(**actual)==grants[grant_index]
            grant_index+=1
        for item in row['menu']:
            if item and item['width']==12:
                g=R.Grant(**item)
                offered[g.ue].append((row['tick'],g))
    assert grant_index==len(grants)
    by_ue=defaultdict(list)
    by_control=defaultdict(list)
    for g in grants:
        by_ue[g.ue].append(g)
        by_control[g.control[0]//R.MS].append(g)
    for ue,r in base.items():
        if ue>=4:
            ready,*_=request(ue,r['generation_tick'],cells)
            assert all(g.control[0]>ready for g in by_ue[ue])
    received=sorted((r['radio_tick'],r['endpoint_tick']) for r in rows if r['radio_tick'] is not None)
    rx_times=[a for a,b in received]
    completions=[]
    for rx,actual in received:
        f=finish(rx,phase)
        if len(completions)>=3:
            f=max(f,completions[-3]+CYCLE)
        completions.append(f)
        assert f==actual
    periodic={(r['class_id'],r['generation_tick']//R.MS):r['radio_tick'] for r in rows if r['class_id']!='E2'}
    actual_receptions={(int(r['token'].split(':')[-1]) if r['class_id']=='E2' else
                        model.C.PERIODIC[r['class_id']][0],r['radio_tick']) for r in rows if r['radio_tick'] is not None}
    output=[]
    for u,e in base.items():
        group=('gain_no_rx' if e['radio_tick'] is None and all(a[u]['timely'] for a in models)
               else 'loss' if e['timely'] and all(not a[u]['timely'] for a in models) else None)
        if group is None:
            continue
        record=dict(sample=sample,phase=phase,ue=u,group=group,
            both_other_no_rx=all(a[u]['radio_tick'] is None for a in models),
            birth=e['generation_tick'],deadline=e['deadline_tick'],window_rx=e['radio_tick'],
            seed0_rx=models[0][u]['radio_tick'],seed1_rx=models[1][u]['radio_tick'])
        if u<4:
            output.append(record)
            continue
        for seed,receipts in enumerate(models):
            rx=receipts[u]['radio_tick']
            if rx is not None:
                matches=seed_services[seed][u,rx]
                assert len(matches)==1
                record[f'seed{seed}_receiving_grant_width']=matches[0].width
                record[f'seed{seed}_receiving_grant_tick']=matches[0].control[0]
        ready,lo,hi=request(u,e['generation_tick'],cells)
        assert lo<=e['deadline_tick']<=hi
        i=bisect_right(POINTS,ready)
        tick=POINTS[i]
        ep=tick//R.MS
        prior=[g for n in (ep-1,ep) for g in by_control[n] if g.control[0]<tick and g.interval[1]+R.DECODE>=tick]
        assert all(g.ue!=u for g in prior)
        inflight=[g.interval[1]+R.DECODE for g in prior if g.width==12]
        same_cycle=[g.interval[1]+R.DECODE for g in prior if g.width==12 and
                    (g.control[0]-phase)//CYCLE==(tick-phase)//CYCLE]
        carried=[g for g in prior if g.width==12 and (g.control[0]-phase)//CYCLE<(tick-phase)//CYCLE]
        count=bisect_left(rx_times,tick)
        tail=completions[max(0,count-3):count]
        scheduled=[]
        for n in range(max(0,ep-1),min(1000,hi//R.MS+2)):
            rx=R.span(n,1,2)[1]+R.DECODE
            if rx<tick:continue
            for owner,cls,_ in R.periodic_owner(n):
                known_rx=periodic[cls,n]
                if known_rx is None or known_rx>=tick:
                    scheduled.append(rx)
        choices=[set() for _ in range(8)]
        forecast={}
        for point in POINTS[i:bisect_right(POINTS,hi)]:
            for g in menu[point]:
                tile=(g.epoch,g.slot,g.symbol,g.rb)
                rx=g.interval[1]+R.DECODE
                if finish(rx,phase)>hi:continue
                if rx not in forecast:
                    values=[]
                    for future in (scheduled,scheduled+same_cycle,scheduled+inflight):
                        # Existing frames win equal-time ties, as in the public forecaster.
                        prev=list(tail)
                        for a in sorted(x for x in future if x<=rx)+[rx]:
                            f=finish(a,phase)
                            prev.append(max(f,prev[-3]+CYCLE) if len(prev)>=3 else f)
                        values.append(prev[-1])
                    forecast[rx]=values
                pre,current,post=forecast[rx]
                for j,due in enumerate((lo,hi)):
                    if pre<=due:choices[j].add(tile)
                    if any(conflict(g,h) for h in prior):continue
                    if pre<=due:choices[2+j].add(tile)
                    if post<=due:choices[4+j].add(tile)
                    if current<=due:choices[6+j].add(tile)
        ns=[len(o) for o in choices]
        assert ns[0]>=ns[2]>=ns[6]>=ns[4] and ns[1]>=ns[3]>=ns[7]>=ns[5]
        actual_due=e['deadline_tick']
        def fits(g):
            return g.width==12 and finish(g.interval[1]+R.DECODE,phase)<=actual_due
        timely_grants=[g for g in by_ue[u] if fits(g)]
        seen=[(t,g) for t,g in offered[u] if fits(g)]
        record.update(ready=ready,anchor=tick,early_due=lo,late_due=hi,
            early_geometry=ns[0],late_geometry=ns[1],early_free=ns[2],late_free=ns[3],
            early_projected=ns[4],late_projected=ns[5],pending_full=len(inflight),
            early_same_cycle_only=ns[6],late_same_cycle_only=ns[7],
            previous_exit_pending=len(carried),
            later_matched_complete=sum((g.ue,g.interval[1]+R.DECODE) in actual_receptions for g in carried),
            first_grant=by_ue[u][0].control[0] if by_ue[u] else None,
            had_possible_full=bool(timely_grants),appeared_as_possible_full=bool(seen),
            menu_early_possible=any(finish(g.interval[1]+R.DECODE,phase)<=lo for _,g in seen),
            menu_public_late_possible=any(finish(g.interval[1]+R.DECODE,phase)<=hi for _,g in offered[u]),
            narrow_before_true_due=sum(g.width==2 and g.control[0]<actual_due for g in by_ue[u]))
        output.append(record)
    return output


if __name__=='__main__':
    cells,menu=geometry()
    all_rows=[]
    for s in range(6):
        for phase in EPOCHS:
            all_rows.extend(scan(s,phase,cells,menu))
    assert Counter((r['phase'],r['group']) for r in all_rows)=={
        (0,'gain_no_rx'):461,(1920,'gain_no_rx'):64,(0,'loss'):416,(1920,'loss'):61}
    with (HERE/'六份开发业务_首次请求与在途授权_20261112.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in all_rows for k in r)))
        writer.writeheader()
        writer.writerows(all_rows)
