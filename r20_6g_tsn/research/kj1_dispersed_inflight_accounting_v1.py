"""Paired evaluator; reads completed artifacts and never calls a policy or environment."""
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

from r20_6g_tsn.research import kj1_dispersed_inflight_rules_v1 as X
from r20_6g_tsn.research.kj1_dispersed_batch_review import project

OUT,R,S=X.OUT,X.R,X.S
METHODS=X.METHODS


def read(name):
    return json.loads(gzip.decompress((OUT/name).read_bytes()))


def write(name,rows,headers):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=headers)
        writer.writeheader();writer.writerows(rows)


def state(r):
    if r[8]: return 'on_time'
    if r[5] is None: return 'not_radio_complete'
    if r[7] is None: return 'no_exit_finish'
    return 'late_at_exit'


def position(g):
    return tuple(g[k] for k in ('dci_epoch','occasion','epoch','slot','symbol','rb','width'))


def same_exit(sd,left,right,all_right,phase,gains,losses):
    """Fixed radio, single-frame removal. Only consider the originally used exit."""
    received=sorted((r[5],(r[1],r[10],r[11]),r[0],r[7]) for r in all_right if r[5] is not None)
    frames=[(at,key) for at,key,_,_ in received]
    full=project(frames,[],phase)
    assert all(full[key]==value for _,key,_,value in received)
    ranks={token:i for i,(_,_,token,_) in enumerate(received)}
    finishes=[value for _,_,_,value in received]
    by_exit=defaultdict(list);out=[]
    for t in gains: by_exit[right[t][7]].append(t)
    for lost in sorted(losses):
        old,new=left[lost],right[lost]
        if new[5] is None or old[5]!=new[5] or new[7] is None:continue
        j=ranks[lost]
        for gained in sorted(by_exit[old[7]]):
            i=ranks[gained]
            if i>=j:continue
            fixed=project(frames[i+1:j+1],finishes[max(0,i-3):i],phase)[frames[j][1]]
            if fixed<=new[4]:
                out.append(dict(**sd,originally_on_time=lost,newly_on_time=gained,
                    gained_rx_tick=right[gained][5],gained_old_state=state(left[gained]),gained_due_tick=right[gained][4],
                    gained_exit_tick=right[gained][7],unchanged_lost_rx_tick=new[5],lost_due_tick=new[4],
                    lost_old_exit_tick=old[7],lost_new_exit_tick=new[7],lost_exit_if_one_arrival_removed=fixed,
                    same_radio_instant=(right[gained][5]==new[5])))
    return out


def audit():
    reg=json.loads((OUT/'registration.json').read_bytes())
    done=json.loads((OUT/'execution.json').read_bytes())
    assert done['status']=='finished' and len(done['cells'])==12
    episodes=[];pairs=[];changes=[];swaps=[];first=[];uncertainty=[];three=[];exit_pairs=[];history=[]
    for sample in (0,1):
        label=f'D{sample+2}'
        source=read(f'source_{sample}.json.gz');receipt=reg['sources'][str(sample)]
        assert S.fingerprint(source)==receipt['source_sha256']
        for phase in X.D.PHASES:
            ph=phase/30.72
            sources={};end={};cal={};good={};complete={}
            for n in METHODS:
                v=read(f'{sample}_{phase}_{n}.json.gz');sources[n]=v
                assert done['cells'][f'{sample}_{phase}_{n}']==v['status']
                if v['status']!='complete': continue
                result=v['result']; es=v['endpoints'];gs=v['grants']; costs=result['runtime_costs']
                assert result['identity']==X.ID and result['source_receipt']==receipt
                assert result['training_updates']==0 and result['summary']['tick']==X.B.HORIZON
                assert [r[:5] for r in es]==source
                assert all(r[8]==(r[7] is not None and r[7]<=r[4]) for r in es)
                assert all(r[7] is None or r[5] is not None and r[7]>=r[5] for r in es)
                narrow=sum(g['width']==2 for g in gs);wide=sum(g['width']==12 for g in gs)
                assert narrow+wide==len(gs)==costs['DCI'] and costs['CCE']==2*len(gs)
                assert costs['DG_reserved_PRB_symbols']==4*narrow+24*wide
                cls=result['summary']['classes']
                assert all(cls[c]['generated']==z and not cls[c]['pending'] and not cls[c]['future']
                           for c,z in S.EXPECTED_COUNTS.items())
                assert all(sum(r[8] for r in es if r[2]==c)==cls[c]['timely'] for c in cls)
                end[n]={r[0]:r for r in es if r[2]=='E2'};good[n]={t for t,r in end[n].items() if r[8]}
                cal[n]={g['grant_id']:g for g in gs}
                complete[n]={r[6]:r[0] for r in es if r[5] is not None and r[2]=='E2'}
                episodes.append(dict(sample=label,phase_us=ph,method=n,**{c:cls[c]['timely'] for c in ('A0','A1','B0','B1','E2')},
                    event_late=cls['E2']['late'],event_undelivered=cls['E2']['expired_undelivered'],narrow=narrow,wide=wide,
                    DCI=costs['DCI'],CCE=costs['CCE'],DG=costs['DG_reserved_PRB_symbols'],
                    CG=costs['CG_reserved_PRB_symbols'],positive_SR=costs['actual_positive_SR'],
                    actual_PUSCH=costs['actual_PUSCH_transmissions'],seconds=round(result['seconds'],2)))
            for n,m in [('EDF','WINDOW'),('WINDOW','INFLIGHT'),('EDF','INFLIGHT')]:
                if n not in end or m not in end: continue
                plus=good[m]-good[n];minus=good[n]-good[m]
                assert len(plus)-len(minus)==len(good[m])-len(good[n])
                sd=dict(sample=label,phase_us=ph,baseline=n,target=m)
                a,b=Counter(state(end[n][t]) for t in plus),Counter(state(end[m][t]) for t in minus)
                pairs.append(dict(**sd,gained=len(plus),lost=len(minus),net=len(plus)-len(minus),
                    gain_from_no_radio=a['not_radio_complete'],gain_from_no_exit=a['no_exit_finish'],gain_from_late=a['late_at_exit'],
                    loss_to_no_radio=b['not_radio_complete'],loss_to_no_exit=b['no_exit_finish'],loss_to_late=b['late_at_exit']))
                if (n,m)==('WINDOW','INFLIGHT'):
                    exit_pairs.extend(same_exit(sd,end[n],end[m],sources[m]['endpoints'],phase,plus,minus))
                for token in sorted(plus|minus,key=lambda t:end[n][t][1]):
                    a,b=end[n][token],end[m][token]
                    changes.append(dict(**sd,change=('gained' if token in plus else 'lost'),token=token,ue=a[1],
                        gen_tick=a[3],due_tick=a[4],old_state=state(a),old_rx_tick=a[5],old_rx_grant=a[6],
                        old_exit_tick=a[7],new_state=state(b),new_rx_tick=b[5],new_rx_grant=b[6],new_exit_tick=b[7]))
                def spots(rule,tokens):
                    z={}
                    for t in tokens:
                        gid=end[rule][t][6]
                        if gid in cal[rule]:
                            pos=position(cal[rule][gid])
                            assert pos not in z
                            z[pos]=t
                    return z
                left,right=spots(n,minus),spots(m,plus)
                for pos in sorted(left.keys()&right.keys()):
                    lost,gained=left[pos],right[pos]
                    swaps.append(dict(**sd,batch_epoch=pos[0],occasion=pos[1],data_epoch=pos[2],slot=pos[3],
                        symbol=pos[4],rb=pos[5],width=pos[6],originally_on_time=lost,newly_on_time=gained,
                        lost_due=end[n][lost][4],lost_old_exit=end[n][lost][7],lost_new_exit=end[m][lost][7],
                        gained_due=end[n][gained][4],gained_old_exit=end[n][gained][7],gained_new_exit=end[m][gained][7]))
            if len(good)==3:
                E,W,I=(good[n] for n in METHODS)
                three.append(dict(sample=label,phase_us=ph,only_inflight=len(I-(E|W)),
                    both_baselines_only=len((E&W)-I),all_three=len(E&W&I)))
            if 'INFLIGHT' not in good: continue
            v=sources['INFLIGHT']
            seen={}
            grant_ticks={gid:R.Grant(**g).control[0] for gid,g in cal['INFLIGHT'].items()}
            first_at={}
            for gid,t in grant_ticks.items():first_at.setdefault(t,int(gid.split(':')[-1]))
            with_prior=set();only_current=set();at_first=set();all_affected=set()
            for tick,serial,choice,removed,amb in v['switches']:
                if choice is not None:
                    assert choice in grant_ticks and grant_ticks[choice]==tick
                    all_affected.add(tick)
                    if any(grant_ticks[g]<tick for g in removed):
                        with_prior.add(tick)
                        if serial==first_at[tick]:at_first.add(tick)
                    else:
                        assert all(grant_ticks[g]==tick for g in removed)
                        only_current.add(tick)
                for gid,kind in removed.items():
                    g=cal['INFLIGHT'][gid]
                    assert g['width']==12 and g['ue']>=4 and int(gid.split(':')[-1])<serial
                    when=X.R.Grant(**g).interval[1]+R.DECODE
                    assert when>=tick
                    seen.setdefault(kind,set()).add(gid)
            assert with_prior|only_current==all_affected
            history.append(dict(sample=label,phase_us=ph,grant_batches=len(first_at),
                    batches_with_omissions=len(all_affected),batches_with_any_prior=len(with_prior),
                    batches_only_current=len(all_affected-with_prior),prior_visible_at_first_grant=len(at_first)))
            for k,ids in sorted(seen.items()):
                yes=sum(i in complete['INFLIGHT'] for i in ids)
                uncertainty.append(dict(sample=label,phase_us=ph,kind=k,unique_grants=len(ids),actual_complete=yes,
                            no_complete=len(ids)-yes))
            if 'WINDOW' not in good: continue
            a,b=sources['WINDOW']['grants'],v['grants']
            common=0
            while common<min(len(a),len(b)) and a[common]==b[common]: common+=1
            ga=R.Grant(**a[common]) if common<len(a) else None
            gb=R.Grant(**b[common]) if common<len(b) else None
            if ga is None and gb is None:
                first.append(dict(sample=label,phase_us=ph,common_grants=common,identical=True));continue
            tick=min(g.control[0] for g in (ga,gb) if g is not None)
            witness=next(row for row in v['switches'] if row[:2]==[tick,common])
            first.append(dict(sample=label,phase_us=ph,common_grants=common,identical=False,tick=tick,
                         window=next((a[common] for g in [ga] if g is not None and g.control[0]==tick),None),
                         inflight=next((b[common] for g in [gb] if g is not None and g.control[0]==tick),None),
                         omitted={gid:dict(reason=reason,ue=cal['INFLIGHT'][gid]['ue'],
                                     control_tick=grant_ticks[gid],prior_control=grant_ticks[gid]<tick,
                                     ultimately_complete=gid in complete['INFLIGHT']) for gid,reason in witness[3].items()}))
    for name,rows,cols in [('episodes.csv',episodes,'sample phase_us method A0 A1 B0 B1 E2 event_late event_undelivered narrow wide DCI CCE DG CG positive_SR actual_PUSCH seconds'),
        ('pairs.csv',pairs,'sample phase_us baseline target gained lost net gain_from_no_radio gain_from_no_exit gain_from_late loss_to_no_radio loss_to_no_exit loss_to_late'),
        ('message_changes.csv',changes,'sample phase_us baseline target change token ue gen_tick due_tick old_state old_rx_tick old_rx_grant old_exit_tick new_state new_rx_tick new_rx_grant new_exit_tick'),
        ('same_position_exchanges.csv',swaps,'sample phase_us baseline target batch_epoch occasion data_epoch slot symbol rb width originally_on_time newly_on_time lost_due lost_old_exit lost_new_exit gained_due gained_old_exit gained_new_exit'),
        ('same_exit_witnesses.csv',exit_pairs,'sample phase_us baseline target originally_on_time newly_on_time gained_rx_tick gained_old_state gained_due_tick gained_exit_tick unchanged_lost_rx_tick lost_due_tick lost_old_exit_tick lost_new_exit_tick lost_exit_if_one_arrival_removed same_radio_instant'),
        ('estimate_check.csv',uncertainty,'sample phase_us kind unique_grants actual_complete no_complete'),
        ('history_scope.csv',history,'sample phase_us grant_batches batches_with_omissions batches_with_any_prior batches_only_current prior_visible_at_first_grant'),
        ('three_rules.csv',three,'sample phase_us only_inflight both_baselines_only all_three')]:
        write(name,rows,cols.split())
    X.B.save(OUT/'first_divergences.json',first)


if __name__=='__main__':
    audit()
