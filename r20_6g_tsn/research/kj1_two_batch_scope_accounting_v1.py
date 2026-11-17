"""Reconcile frozen two-control receipts. Reads outcomes, never invokes a policy."""
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path

OUT=Path(__file__).resolve().parents[1]/'artifacts/kj1_two_batch_scope_v1_20261113'
MS=30720


def load(f):
    b=f.read_bytes()
    return json.loads(gzip.decompress(b) if f.suffix=='.gz' else b)


def writecsv(n,keys,rows):
    with (OUT/n).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def ids(xs):
    return ';'.join(str(x) for x in xs)


def act(g):
    return f"{g['ue']}@{g['epoch']}.{g['slot']}.{g['symbol']}/rb{g['rb']}w{g['width']}"


def physical(grants):
    return [(g['ue'],g['epoch'],g['slot'],g['symbol'],g['rb'],g['width'],g['pid'],g['ndi']) for g in grants]


def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()


def audit():
    run=load(OUT/'execution.json');reg=load(OUT/'registration.json')
    assert run['status']=='complete' and sorted(run['groups'])==['0_0','0_1920','1_0','1_1920']
    assert reg['runner']==digest(Path(__file__).with_name('kj1_two_batch_scope_v1.py'))
    assert reg['protocol']==digest(OUT/'PROTOCOL.md')
    expect={}; pairrows=[];messages=[]; costs=[]; summary=[]; refchecks={}
    refpath=OUT.parent/'kj1_dispersed_inflight_rules_v1_20261112'
    for s in (0,1):
        assert reg['inputs'][f'source_{s}']==digest(refpath/f'source_{s}.json.gz')
        for phase in reg['phases']:
            assert reg['inputs'][f'{s}_{phase}']==digest(refpath/f'{s}_{phase}_INFLIGHT.json.gz')
            ref=load(OUT/f'reference_{s}_{phase}.json')
            assert ref['status']=='exact' and ref['messages']==11500
            orig=load(refpath/f'{s}_{phase}_INFLIGHT.json.gz')
            lbls={z[0]:[z[7],z[5],z[6]] for z in orig['endpoints']}
            refchecks[s,phase]=(ref['grant_sha256'],hashlib.sha256(json.dumps(lbls,sort_keys=True,separators=(',',':')).encode()).hexdigest())
            del orig,lbls
            for k in ('main','historical'):
                for e in reg['samples'][str(s)][k]:
                    f=OUT/f'pair_{s}_{phase}_{e}.json.gz'
                    expect[f.name]=(f,k,s,phase,e)
    assert set(expect)=={f.name for f in OUT.glob('pair_*.json.gz')}
    for f,k,s,p,e in expect.values():
        d=load(f);phase=p*1000/MS
        base=dict(cohort=k,sample=f'D{s+2}',phase_us=phase,epoch_ms=e)
        assert d['sample']==base['sample'] and (d['phase'],d['epoch'],d['cohort'])==(p,e,k)
        a,b=d.get('quota',[[],[]]);r=dict(base,status=d['status'],A_wide=a.count(12),A_narrow=a.count(2),
            B_wide=b.count(12),B_narrow=b.count(2),root_sha=d.get('root_sha256',''),pre_B_sha=d.get('pre_B_sha256',''),
            eligible_previous=int(d.get('exposed',False)),changed_forecast=int(d.get('forecast_diff_on_shared_prefix',False)))
        if d['status']=='complete':
            arms=[d['arms'][x] for x in ('current','carry')]
            c,n=arms
            assert c['training_updates']==n['training_updates']==0
            c0,c1=(x['window_costs'] for x in arms)
            reserved=('wide','narrow','DG','DCI','CCE','CG_reserved')
            assert all(x['wide']==sum(w==12 for w in q) and x['narrow']==sum(w==2 for w in q) and
                       y['DG']==24*x['wide']+4*x['narrow'] and all(x[g]==y[g] for g in reserved)
                       for x,y,q in zip(c0,c1,(a,b)))
            eq=c0==c1
            assert eq==d['actual_cost_equal']
            fullkeys=('DG_reserved_PRB_symbols','DCI','CCE','CG_reserved_PRB_symbols','actual_positive_SR','actual_PUSCH_transmissions')
            totals=[dict({kk:x['runtime_costs'][kk] for kk in fullkeys},air_DG=x['air_DG_total']) for x in arms]
            same=physical(d['B_current'])==physical(d['B_carry'])
            assert same==d['same_actions']
            if same:assert c['grant_sha256']==n['grant_sha256'] and c['labels_sha256']==n['labels_sha256']
            inc=d['gained'];dec=d['lost'];both=set(inc)|set(dec);assert len(both)==len(inc)+len(dec)
            assert {row[0] for row in d['changes']}==both
            byclass=Counter(); assert c['source_receipt']==n['source_receipt']==reg['sources'][str(s)]
            for token,u,cls,gt,dt,f0,rx0,gid0,f1,rx1,gid1 in d['changes']:
                ok0=f0 is not None and f0<=dt;ok1=f1 is not None and f1<=dt
                assert ok0!=ok1 and ((token in inc)==ok1)
                byclass[cls]+=int(ok1)-int(ok0)
                messages.append(dict(base,token=token,UE=u,kind=cls,change='gained' if ok1 else 'lost',
                    deadline_ms=dt/MS,generated_ms=gt/MS,current_rx_ms=None if rx0 is None else rx0/MS,
                    current_grant=gid0,current_exit_ms=None if f0 is None else f0/MS,
                    carry_rx_ms=None if rx1 is None else rx1/MS,carry_grant=gid1,carry_exit_ms=None if f1 is None else f1/MS,
                    B_current_UE=int(any(g['ue']==u for g in d['B_current'])),B_carry_UE=int(any(g['ue']==u for g in d['B_carry']))))
            h0=c['summary']['classes'];h1=n['summary']['classes']
            for cls in h0:
                assert h0[cls]['generated']==h1[cls]['generated'] and h1[cls]['timely']-h0[cls]['timely']==byclass[cls]
                assert not any(y[cls]['pending'] or y[cls]['future'] for y in (h0,h1))
            r.update(exposed_with_wide=int(r['eligible_previous'] and 12 in a and 12 in b),B_different=int(not same),
                current_matches_reference_grants=int(c['grant_sha256']==refchecks[s,p][0]),
                carry_matches_reference_grants=int(n['grant_sha256']==refchecks[s,p][0]),
                current_matches_reference_labels=int(c['labels_sha256']==refchecks[s,p][1]),
                carry_matches_reference_labels=int(n['labels_sha256']==refchecks[s,p][1]),
                B_current=ids(map(act,d['B_current'])),B_carry=ids(map(act,d['B_carry'])),
                pair_actual_equal=int(eq),whole_cost_equal=int(totals[0]==totals[1]),
                gained=len(inc),lost=len(dec),net=len(inc)-len(dec),gained_ids=ids(inc),lost_ids=ids(dec),
                no_loss_gain=int(bool(inc) and not dec),gain_and_loss=int(bool(inc) and bool(dec)),
                pure_loss=int(bool(dec) and not inc),no_message_change=int(not both),
                event_current=h0['E2']['timely'],event_carry=h1['E2']['timely'],
                periodic_current=sum(y['timely'] for i,y in h0.items() if i!='E2'),
                periodic_carry=sum(y['timely'] for i,y in h1.items() if i!='E2'))
            for name,x,tw in zip(('current','carry'),arms,totals):
                for i,y in enumerate(x['window_costs']):
                    costs.append(dict(base,scope='AB'[i],method=name,**y))
                costs.append(dict(base,scope='episode',method=name,**tw))
        pairrows.append(r)
    flag=('eligible_previous','changed_forecast','exposed_with_wide','B_different','pair_actual_equal','whole_cost_equal',
          'gained','lost','no_loss_gain','gain_and_loss','pure_loss','no_message_change')
    for k in ('main','historical'):
        for sample in ('D2','D3'):
            for p in (0,62.5):
                rows=[r for r in pairrows if (r['cohort'],r['sample'],r['phase_us'])==(k,sample,p)]
                comp=[r for r in rows if r['status']=='complete']
                summary.append(dict(cohort=k,sample=sample,phase_us=p,planned=len(rows),complete=len(comp),
                    status=dict(Counter(r['status'] for r in rows)),**{g:sum(r[g] for r in comp) for g in flag},
                    complete_equal_cost_lossless=sum(r['pair_actual_equal']*r['no_loss_gain'] for r in comp),
                    exposure_equal_cost_lossless=sum(r['exposed_with_wide']*r['pair_actual_equal']*r['no_loss_gain'] for r in comp),
                    periodic_range=sorted({r[g] for r in comp for g in ('periodic_current','periodic_carry')})))
    def keys(acc):return list(dict.fromkeys(k for row in acc for k in row))
    mkeys=list(base)+['token','UE','kind','change','deadline_ms','generated_ms','current_rx_ms','current_grant','current_exit_ms',
          'carry_rx_ms','carry_grant','carry_exit_ms','B_current_UE','B_carry_UE']
    writecsv('pairs.csv',keys(pairrows),pairrows);writecsv('message_changes.csv',mkeys,messages)
    writecsv('wireless_costs.csv',keys(costs),costs)
    out=dict(summary=summary,pairs=len(pairrows),source_digest=reg['inputs'],file_sha256={name:digest(OUT/name)
        for name in ('pairs.csv','message_changes.csv','wireless_costs.csv','registration.json','PROTOCOL.md','execution.json')})
    (OUT/'summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return summary


if __name__=='__main__':
    for row in audit():print(row)
