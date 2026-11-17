"""Post-run audit of frozen receipts. Never advances a simulation or selects a witness."""
from collections import Counter
import csv
from pathlib import Path
from r20_6g_tsn.research import kj1_variable_event_bsr_v1 as J

OUT=J.OUT
def write(name, fields, rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='raise');w.writeheader();w.writerows(rows)
def labels(e):return {r[0]:r for r in e['labels']}
def phase(t):return 62.5 if t else 0
def ms(t):return round(t/J.R.MS,6) if t is not None else None
def status(l):
    if l[9]:return 'timely'
    if l[8] is not None:return 'outlet_late'
    if l[6] is not None:return 'radio_complete_no_outlet'
    return 'radio_incomplete'
def endms(l):return ms(l[8])
def sts(a,b):
    if a['status']=='complete' and b['status']=='complete':return 'paired_complete'
    return a['status']+'/'+b['status']
costs=('DCI','CCE','actual_positive_SR','DG_reserved_PRB_symbols','DG_air_PRB_symbols','DG_air','DG_empty',
       'DG_application_octets','DG_BSRs','CG_reserved','CG_air','CG_reserved_PRB_symbols','CG_air_PRB_symbols',
       'CG_application_octets','CG_BSRs','CG_tail_reserved_PRB_symbols','CG_tail_actual_PRB_symbols','actual_PUSCH_transmissions')
h=('business','phase_us','method','status','tick_ms','seconds','scope_UE')
periodic=('A0','A1','B0','B1')
def run():
    reg=J.read(OUT/'registration.json')
    execstate=J.read(OUT/('execution_recovery.json' if (OUT/'execution_recovery.json').exists() else 'execution.json'))
    assert execstate['status']=='finished' and len(execstate['groups'])==4
    ep_rows=[];comp=[];msg=[];witness=[];wm=[];sitelist=[];scopes=[]
    for s in ('D2','D3'):
        src=J.read(OUT/f'{s}_source.json.gz')
        assert reg['sources'][s]==J.sha(J.canon(src))
        for ph in J.PHASES:
            key=f'{s}_{ph}'; keycol=dict(business=s,phase_us=phase(ph))
            episodes={m:J.read(OUT/f'{key}_{m}.json.gz') for m in J.K.METHODS}
            for m,e in episodes.items():
                assert e['source_sha']==reg['sources'][s] and e['status']==execstate['groups'][key][m]
                d=e.get('diagnostic') or {}
                r=keycol|dict(method=m,status=e['status'],tick_ms=ms(d.get('tick',e['tick'])),seconds=e['seconds'],scope_UE=d.get('ue',d.get('UE')))
                if e['status']=='complete':
                    cls=e['classes']; c=e['costs']; ll=labels(e)
                    assert c.get('CG_tail_reserved_PRB_symbols',0)==192 and c.get('CG_tail_actual_PRB_symbols',0)==0
                    assert len(ll)==len(src) and all(ll[x[0]][:6]==x for x in src)
                    f=Counter(status(l) for l in ll.values() if l[2]=='E2');assert sum(f.values())==1400
                    r.update(event_received=sum((x[6] is not None) for x in ll.values() if x[2]=='E2'),
                             event_timely=f['timely'],event_outlet_late=f['outlet_late'],
                             event_radio_complete_no_outlet=f['radio_complete_no_outlet'],event_radio_incomplete=f['radio_incomplete'],
                             periodic_timely=sum(cls[k]['timely'] for k in periodic))
                    r.update({k:cls[k]['timely'] for k in periodic});r.update({k:c.get(k,0) for k in costs})
                else:
                    scopes.append(dict(**r,scope_detail=d,observed_costs=e.get('prefix_costs'),kind='full_policy'))
                ep_rows.append(r)
            for base in ('UPPER','SERIAL'):
                old,new=episodes[base],episodes['BSR']
                st=sts(old,new);q=keycol|dict(baseline=base,status=st);comp.append(q)
                if st!='paired_complete':continue
                a,b=labels(old),labels(new)
                oa={tuple(g[:5]):g for g in old['grants']};nb={tuple(g[:5]):g for g in new['grants']}
                shared=oa.keys() & nb.keys()
                last={g[7]:tuple(g[:5]) for g in new['grants']}
                dif=[t for t in a if a[t][9]!=b[t][9]]; f=Counter()
                for t in dif:
                    x,y=a[t],b[t];gain=y[9]
                    f['event_gain' if gain else 'event_loss']+=int(x[2]=='E2')
                    f['periodic_gain' if gain else 'periodic_loss']+=int(x[2]!='E2')
                    site=last.get(y[7]);prior=oa.get(site)
                    msg.append(q.copy()|dict(change='gained' if gain else 'lost',token=t,UE=y[1],kind=y[2],size=y[5],
                        born_ms=ms(y[3]),deadline_ms=ms(y[4]),base_status=status(x),BSR_status=status(y),
                        base_rx_ms=ms(x[6]),BSR_rx_ms=ms(y[6]),base_exit_ms=endms(x),BSR_exit_ms=endms(y),
                        BSR_final_site=site,baseline_UE_at_this_site=prior[6] if prior else None,
                        baseline_sent_at_this_site=prior[8] if prior else None))
                c=new['costs']; d=old['costs']
                q.update({k:f[k] for k in ('event_gain','event_loss','periodic_gain','periodic_loss')})
                q['event_net']=f['event_gain']-f['event_loss']
                assert q['event_net']==new['classes']['E2']['timely']-old['classes']['E2']['timely']
                q.update({'delta_'+k:c.get(k,0)-d.get(k,0) for k in costs})
                sitelist.append(keycol|dict(baseline=base,same_UE_at_same_site=sum(oa[k][6]==nb[k][6] for k in shared),
                      different_UE_at_same_site=sum(oa[k][6]!=nb[k][6] for k in shared),only_base=len(oa.keys()-nb.keys()),
                      only_BSR=len(nb.keys()-oa.keys()),base_empty_to_BSR_data=sum(oa[k][8]==0 and nb[k][8]==1 for k in shared),
                      base_data_to_BSR_empty=sum(oa[k][8]==1 and nb[k][8]==0 for k in shared)))
            orig=episodes['UPPER'];alt=J.read(OUT/f'{key}_pair.json.gz')
            probes=J.read(OUT/f'{key}_opportunities.json.gz');f=Counter(x['kind'] for x in probes)
            assert len(probes)==len({(p['control'],tuple(p['location'])) for p in probes})
            wrow=keycol|dict(reference_status=orig['status'],alternative_status=alt['status'],
                observed_same_site=f['same_site'],no_B=f['no_B'],different_site=f['different_site'])
            witness.append(wrow)
            if 'witness' not in alt:
                assert not f['same_site'];continue
            w=alt['witness'];first=next(p for p in probes if p['kind']=='same_site')
            assert all(w[k]==v for k,v in first.items()) and w['A_state']['bsr_action']=='covered'
            assert 0<=w['A_state']['last_bsr'][0]<w['control'] and 0<=w['B_state']['first_sr']<w['control']
            wrow.update(control_ms=ms(w['control']),rank=w['batch_rank'],site=':'.join(map(str,w['location'])),
                        A=w['A'],B=w['B'],A_BSR_upper=w['A_state']['last_bsr'][2],A_confirmed=w['A_state']['confirmed'],
                        A_inflight=len(w['A_state']['inflight']),root_sha256=w['root_sha256'])
            if alt['status']!='complete':
                diag=alt.get('diagnostic') or {}
                scopes.append(keycol|dict(method='replacement',kind='same_state',status=alt['status'],tick_ms=ms(diag.get('tick',alt['tick'])),scope_detail=diag,observed_costs=alt.get('prefix_costs')))
            if sts(orig,alt)!='paired_complete':continue
            assert alt['source_sha']==orig['source_sha']
            ag,bg=orig['grants'],alt['grants'];i=next(i for i,row in enumerate(ag) if row[7]==w['A_gid'])
            assert ag[:i]==bg[:i] and ag[i][:6]==bg[i][:6] and ag[i][6]==w['A'] and bg[i][6]==w['B']
            a,b=labels(orig),labels(alt);byue={x[1]:t for t,x in a.items() if x[2]=='E2'}
            gains=[t for t in a if b[t][9] and not a[t][9]];loss=[t for t in a if a[t][9] and not b[t][9]]
            ids=lambda ts: ';'.join(str(a[t][1])+':'+a[t][2] for t in ts)
            wrow.update(original_A_bytes=ag[i][9],alternative_B_bytes=bg[i][9],
                        gained=len(gains),lost=len(loss),net=len(gains)-len(loss),gained_UEs=ids(gains),lost_UEs=ids(loss),
                        B_gain_no_loss=int(byue[w['B']] in gains and not loss))
            for u in ('A','B'):
                t=byue[w[u]];x,y=a[t],b[t]
                wrow.update({u+'_status_refs':status(x)+'/'+status(y),u+'_base_exit_ms':endms(x),u+'_alternate_exit_ms':endms(y)})
            for t in list(dict.fromkeys([byue[w['A']],byue[w['B']],*gains,*loss])):
                x,y=a[t],b[t]
                wm.append(keycol|dict(A=w['A'],B=w['B'],UE=x[1],token=t,kind=x[2],
                    role='A' if t==byue[w['A']] else 'B' if t==byue[w['B']] else 'third',
                    before=status(x),after=status(y),deadline_ms=ms(x[4]),reference_exit_ms=endms(x),alternate_exit_ms=endms(y)))
    def table(file,default,rows):
        fields=list(dict.fromkeys([*default,*(k for row in rows for k in row)]));write(file,fields,rows)
    table('episodes.csv',h+('event_timely','periodic_timely')+periodic+costs,ep_rows)
    table('comparisons.csv',('business','phase_us','baseline','status','event_gain','event_loss','event_net','periodic_gain','periodic_loss'),comp)
    table('message_changes.csv',('business','phase_us','baseline','status','change','token','UE','kind','size','born_ms','deadline_ms','base_status','BSR_status','base_rx_ms','BSR_rx_ms','base_exit_ms','BSR_exit_ms','BSR_final_site','baseline_UE_at_this_site','baseline_sent_at_this_site'),msg)
    table('paired_interventions.csv',('business','phase_us','reference_status','alternative_status','control_ms','A','B','gained','lost','B_gain_no_loss'),witness)
    table('paired_messages.csv',('business','phase_us','A','B','UE','token','kind','role','before','after','deadline_ms','reference_exit_ms','alternate_exit_ms'),wm)
    table('position_use.csv',('business','phase_us','baseline'),sitelist)
    J.save(OUT/'incomplete_scopes.json',scopes,replace=True)
    print('complete',sum(x['status']=='complete' for x in ep_rows),'pairs settled',sum('gained' in x for x in witness),
          'message differences',len(msg),'noncomplete scopes',len(scopes))
if __name__=='__main__':run()
