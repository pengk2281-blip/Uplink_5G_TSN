"""Offline accounting for the pre-registered twelve episodes."""
import csv
import gzip
import json
from bisect import bisect_right
from collections import Counter
from pathlib import Path

from r20_6g_tsn.research.kj1_mixed_1500_twogrant_v1 import (
    COUNTS, HORIZON, ID, M, OUT, POINTS, Q, R, S, digest, save, source, source_receipt)


def read(key):
    return json.loads(gzip.decompress((OUT/f'{key}.json.gz').read_bytes()))


def write_csv(name, heads, rows):
    with (OUT/name).open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(heads)
        w.writerows(rows)


def ms(t):
    return '' if t is None else round(t/R.MS,7)


def empty_calendar(phase):
    """Earliest exit with a single full grant to an ordinary UE, empty exit."""
    law,end=M.binding(phase)
    state=M.PublicState(law,end,HORIZON)
    view=Q.QueryView.from_public(state)
    earliest=[]
    for point in POINTS:
        view.tick=point
        feasible=[]
        for row in view.rows():
            if row[4]!=12:
                continue
            grant=view.grant(4,row)
            if view.legal(grant):
                arrival=grant.interval[1]+R.DECODE+R.FORWARD
                feasible.append(phase+((arrival-phase)//S.CYCLE+2)*S.CYCLE)
        earliest.append(min(feasible,default=HORIZON+1))
    return earliest


def grant_text(grants, born):
    selected=(g for g in grants if g.control[0]>=born)
    return ' / '.join(f'{ms(g.control[0]):.7f}→{ms(g.interval[0]):.7f}({g.width}PRB,rb{g.rb})' for g in selected)


def main():
    state=json.loads((OUT/'execution.json').read_bytes())
    reg=json.loads((OUT/'registration.json').read_bytes())
    assert state['status']=='complete' and len(set(state['complete']))==12 and state['seconds']<=reg['limit_seconds']
    allrows=[]
    differences=[]
    pairs=[]
    phases_by_sample=[]
    calendars={ph:empty_calendar(ph) for ph in reg['phases']}
    for s in (0,1):
        roster,rows=source(s)
        receipt=source_receipt(rows,roster)
        assert receipt==reg['sources'][str(s)]
        registered={x.token:(x.ue,x.class_id,x.generation_tick,x.deadline_tick) for x in rows}
        phase_zero=None
        for phase in reg['phases']:
            ledgers={}
            result={}
            grantlogs={}
            for name in reg['methods']:
                data=read(f'{s}_{phase}_{name}')
                r=data['result']
                e=data['endpoints']
                budget=r['runtime_costs']
                gs=[R.Grant(**g) for g in data['grants']]
                ledger={row[0]:row for row in e}
                assert len(ledger)==len(e)==3000 and {t:tuple(rr[1:5]) for t,rr in ledger.items()}==registered
                assert r['summary']['tick']==HORIZON and r['summary']['complete'] and r['training_updates']==0
                assert r['source_receipt']==receipt and r['summary']['source_scope']==ID
                assert all(row[8]==(row[7] is not None and row[7]<=row[4]) for row in e)
                assert all(row[7] is None or row[5] is not None and row[5]<row[7]<=HORIZON for row in e)
                assert Counter(row[2] for row in e)==COUNTS
                timely=Counter(row[2] for row in e if row[8])
                assert all(timely[c]==r['summary']['classes'][c]['timely'] for c in COUNTS)
                assert budget['DCI']==len(gs)==r['grants'] and sum(g.width*2 for g in gs)==budget['DG_reserved_PRB_symbols']
                widths=Counter(g.width for g in gs)
                allrows.append([s,ms(phase),name,timely['E2'],*(timely[c] for c in ('A0','A1','B0','B1')),
                    len(gs),widths[2],widths[12],budget['DG_reserved_PRB_symbols'],budget['CG_reserved_PRB_symbols'],
                    budget['actual_positive_SR'],budget['CCE'],*[round(x/1000,3) for key in ('all','grants') for x in r['timing_ns'][key]],r['switches']])
                ledgers[name]=ledger
                result[name]=r
                by_ue={}
                for g in gs:
                    by_ue.setdefault(g.ue,[]).append(g)
                grantlogs[name]=by_ue
            w,t=ledgers['WINDOW'],ledgers['TWO']
            exact_grants=grantlogs['WINDOW']==grantlogs['TWO']
            exact_endpoints=w==t
            assert exact_grants==(result['WINDOW']['grant_sha256']==result['TWO']['grant_sha256'])
            if phase==0:
                phase_zero=w
            else:
                missed=[k for k,a in phase_zero.items() if a[2]=='E2' and a[8] and not w[k][8]]
                gained=[k for k,a in phase_zero.items() if a[2]=='E2' and not a[8] and w[k][8]]
                phases_by_sample.append(dict(sample=s,lost= len(missed),gained=len(gained),
                    lost_same_radio_tick=sum(w[k][5]==phase_zero[k][5] for k in missed),
                    gained_same_radio_tick=sum(w[k][5]==phase_zero[k][5] for k in gained)))
            won,lost=[],[]
            opportunities=Counter()
            for token,a in w.items():
                b=t[token]
                if a[2]=='E2' and a[1]>=4:
                    if a[9] is None:
                        n=0
                    else:
                        lo=bisect_right(POINTS,a[9])
                        hi=bisect_right(POINTS,a[4])
                        n=sum(x<=a[4] for x in calendars[phase][lo:hi])
                    opportunities[n]+=1
                    if n==0:
                        assert not a[8],(token,a,n)
                if a[8]==b[8]:
                    continue
                target=won if b[8] else lost
                target.append(a[1])
                differences.append([s,ms(phase),token,a[1],a[2],'救回' if b[8] else '失去按期',ms(a[3]),ms(a[4]),
                    ms(a[9]),ms(b[9]),grant_text(grantlogs['WINDOW'].get(a[1],[]),a[3]),
                    grant_text(grantlogs['TWO'].get(a[1],[]),a[3]),ms(a[5]),ms(b[5]),ms(a[7]),ms(b[7])])
            f=ledgers['FIFO']
            gains_fifo=sum(w[k][8] and not f[k][8] for k in f if f[k][2]=='E2')
            losses_fifo=sum(f[k][8] and not w[k][8] for k in f if f[k][2]=='E2')
            same_req=sum(w[k][9]!=t[k][9] for k in w if w[k][2]=='E2' and w[k][1]>=4)
            pairs.append(dict(sample=s,phase=phase,won=won,lost=lost,net=len(won)-len(lost),
                window_over_fifo=[gains_fifo,losses_fifo],ordinary_ue_opportunities_WINDOW=opportunities,
                ordinary_timely_WINDOW=sum(a[2]=='E2' and a[1]>=4 and a[8] for a in w.values()),
                first_request_diff= same_req,plan_flags=result['TWO']['flags'],
                identical_grant_series=exact_grants,identical_message_records=exact_endpoints))
    write_csv('episodes.csv',['业务','出口相位ms','策略','事件按期','A0按期','A1按期','B0按期','B1按期','授权数','窄授权','宽授权','动态PRB符号','周期预留PRB符号','正SR','CCE','每次决策中位μs','每次决策P95μs','有授权中位μs','有授权P95μs','前瞻实际偏离WINDOW次数'],allrows)
    write_csv('message_changes.csv',['业务','出口相位ms','消息','设备','类别','前瞻结果','生成ms','期限ms','原请求ms','新请求ms','WINDOW授权→发送ms及宽度/起始RB','前瞻授权→发送ms及宽度/起始RB','原无线完整ms','新无线完整ms','原出口ms','新出口ms'],differences)
    save(OUT/'verification.json',dict(complete_pairs=4,complete_episodes=12,pairs=pairs,phase_comparison=phases_by_sample,
         ticks_per_ms=R.MS,endpoint_columns=['token','ue','class','generation','deadline','radio','grant_id','exit','timely','first_sr'],
         checked='source roster, token identity, deadline, horizon, class outcomes, grant resources, message-by-message differences',
         outputs={p.name:digest(p) for p in sorted(OUT.glob('*.json.gz'))},seconds=state['seconds']))
    print(json.dumps(pairs))


if __name__=='__main__':
    main()

