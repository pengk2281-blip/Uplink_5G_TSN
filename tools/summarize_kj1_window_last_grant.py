"""Summarize disjoint last-event positions, source-level uncertainty, and one-change bounds."""
import csv
from collections import Counter, defaultdict
import json
from itertools import combinations

from tools import audit_kj1_window_last_grant as audit
from tools import replay_kj1_window_last_grant as study

OUT = study.OUT


def can_serve_two(c, mandatory):
    codes=[]
    for name,offset in (('fresh',0),('retry',2)):
        for u,bounds in c[name].items():
            u=int(u)
            if u in c['issued'] or (name=='fresh' and u in {row[0] for row in c['committed']}):
                continue
            for slot,free in enumerate(c['remaining']):
                if free>=15 and (name=='fresh' or c['ends'][slot]<=bounds[1]+20000):
                    codes.append(8+4*(u-12)+offset+slot)
    for a,b in combinations(codes,2):
        if study.ue_of(a)==study.ue_of(b):
            continue
        left=c['remaining'].copy()
        left[a%2]-=15
        left[b%2]-=15
        if min(left)>=0 and study.policy.room_for_remaining(left,2-c['micro'],mandatory,9):
            return True
    return False


def cap_binding(c):
    if c['micro']==3:
        return 'fourth_control'
    if can_serve_two(c,0):
        debt={int(k):v for k,v in c['debt'].items()}
        required=sum(debt[u]>0 and u not in c['issued'] for u in study.policy.dyn.flex_ues(c['batch']))
        assert not can_serve_two(c,required) and required>0
        return 'periodic_contract'
    if len({study.ue_of(a) for a in c['options']})==1:
        return 'one_ue'
    return 'available_slots_and_prbs'


def poskey(r):
    return r['seed'],r['lag'],r['rep'],r['b'],r['m']


def locate_prior_misses(base,seed,positions,counts):
    repeated={(a[1],a[6]) for a in base['attempts'] if a[5]==2}
    due={(u,seq):d*1000 for u,seq,_,d,*_ in base['messages'] if u>=12}
    for slot,u,regrant,_,_,attempt,seq,ok in base['attempts']:
        if regrant or attempt!=1 or ok or (u,seq) in repeated:
            continue
        batch=slot//2+1+slot%2
        earliest=(batch+1)*study.CYCLE+2160
        if earliest>due[u,seq]:
            continue
        counts['eligible_never_retried']+=1
        c=positions.get((seed,batch))
        if c is None:
            counts['no_retained_position']+=1
            continue
        scope=c['scope']
        counts[scope]+=1
        eligible=[a for a in c['options'] if study.ue_of(a)==u and study.mode(a)=='retry']
        counts[scope+'_target_in_menu']+=bool(eligible)
        counts[scope+'_slot_still_timely']+=any(earliest+(510000 if a%2 else 0)<=due[u,seq] for a in eligible)


def main():
    combined=OUT/'combined.json'
    if combined.exists():
        raise FileExistsError(combined)
    bykey={}; best={}; why=defaultdict(Counter); prior_positions={}; prior_misses=Counter()
    directions=defaultdict(Counter); ablation=defaultdict(Counter); windows=defaultdict(Counter)
    all_nominated=defaultdict(Counter); all_enum=defaultdict(Counter)
    for folder in (OUT,OUT/'event_capacity'):
        receipt=json.loads((folder/'analysis.json').read_text('utf8'))
        assert all(study.run.checksum(folder/n)==v for n,v in receipt['outputs'].items())
        for (split,scope),val in receipt['allpairs']:
            all_enum[split].update(val)
        for r in study.items(folder/'positions.jsonl.gz'):
            key=poskey(r)
            assert key not in bykey
            bykey[key]=r
            best[key]=r['base']['on']
            t=all_nominated[r['split']]
            t['positions']+=1;t['fresh_only']+=r['saved_event'];t['retry_only']+=r['lost_event']
            if r['orig_mode'] in ('fresh','retry'):
                orig_f=r['orig_mode']=='fresh'
                x=directions[r['split'],r['orig_mode']]
                x['n']+=1
                x['switch_rescues']+=r['lost_event'] if orig_f else r['saved_event']
                x['switch_displaces']+=r['saved_event'] if orig_f else r['lost_event']
                d=-r['net'] if orig_f else r['net']
                x['positive']+=d>0;x['tie']+=d==0;x['negative']+=d<0
            t['same_slot']+=r['same_slot']
            t['true_regrant']+=r['actual_retry_round']==2
            t['head_on_regrant']+=r['actual_retry_round']==1
            t['empty_regrant']+=r['actual_retry_round']==0
        for key,cases in study.items(folder/'public_cases.jsonl.gz'):
            for c in cases:
                k=(*key,c['batch'],c['micro'])
                r=bykey[k]
                if key[0] in study.run.HELD and key[1:]==[0,137]:
                    prior_positions[key[0],c['batch']]=c
                why[r['split']][cap_binding(c)]+=1
                f,j=c['nominations']
                nxt=c['ends'][2]
                fresh=c['fresh'][str(study.ue_of(f))]
                old=c['retry'][str(study.ue_of(j))]
                def next_window(bound):
                    if bound[1]+20000<nxt:
                        return 'late'
                    return 'timely' if bound[0]+20000>=nxt else 'possible'
                window=windows[r['split'],next_window(fresh),next_window(old)]
                window['positions']+=1
                window['fresh_wins']+=r['net']>0
                window['ties']+=r['net']==0
                window['retry_wins']+=r['net']<0
                window['net_fresh_minus_retry']+=r['net']
                # Mark already-issued new grants unavailable for projected
                # failure demand. Keep their UE, timing and the current focal candidate unchanged.
                without=dict(c,committed=[[u,s,1,lo,hi] for u,s,_,lo,hi in c['committed']])
                pred=audit.visible_scores(without)
                nom=audit.choose(pred[f][6]-pred[j][6],r['orig_mode'])
                with_inflight=r['predictions']['matched']
                a=ablation[r['split'],r['scope']]
                a['positions']+=1
                a['changed']+=nom!=with_inflight
                a['net_with_minus_without']+=audit.arm(r,with_inflight)['on']-audit.arm(r,nom)['on']
                a['had_inflight']+=bool(c['committed'])
                a['had_prior_batch_inflight']+=any(s//2<c['batch'] for _,s,*_ in c['committed'])
        with (folder/'pairs.csv').open(encoding='utf8') as f:
            arms=defaultdict(dict); pairs=[]
            for row in csv.DictReader(f):
                k=tuple(int(row[n]) for n in ('seed','lag_us','rep','batch','micro'))
                rc=bykey[k]; a,j,n=(int(row[x]) for x in ('fresh','retry','net'))
                if j==rc['retry']:
                    arms[k][a]=rc['r']['on']+n
                if a==rc['fresh']:
                    arms[k][j]=rc['f']['on']-n
                pairs.append((k,a,j,n))
            for k,a,j,n in pairs:
                assert arms[k][a]-arms[k][j]==n
                best[k]=max(best[k],arms[k][a],arms[k][j])
    assert len(bykey)==len({k[:4] for k in bykey})
    strongest=defaultdict(int); frequency=Counter()
    rows=list(bykey.values())
    for key,num in best.items():
        r=bykey[key]; id3=key[:3]; frequency[id3]+=1
        strongest[id3]=max(strongest[id3],num-r['base']['on'])
    window={}
    for (s,lag,rep,arm),v in study.items(study.run.OUT/'episodes.jsonl.gz'):
        if arm=='window':
            window[s,lag]=sum(row[5] for row in v['messages'] if row[0]>=12)
    bycell=defaultdict(Counter); per_mother=[]
    for (s,lag,rep),base in study.items(OUT/'mothers.jsonl.gz'):
        sp='development' if s in study.run.HELD else 'validation'
        n=frequency[s,lag,rep]; gain=strongest[s,lag,rep]
        on=sum(r[5] for r in base['messages'] if r[0]>=12)
        c=bycell[sp,lag,rep]
        c['mothers']+=1;c['without_contest']+=n==0;c['oracle_one_gain']+=gain;c['baseline_events']+=on
        c['total_events']+=sum(r[0]>=12 for r in base['messages'])
        if sp=='development' and (lag,rep)==(0,137):
            locate_prior_misses(base,s,prior_positions,prior_misses)
        if (s,lag) in window:
            c['window_events']+=window[s,lag]
        per_mother.append([s,lag,rep,n,on,gain,window.get((s,lag))])
    stats={}
    for split in ('development','validation'):
        selected=[r for r in rows if r['split']==split]
        groups={'all':selected,'original_event':[r for r in selected if r['orig_mode'] in ('fresh','retry')]}
        for lag in study.run.CLOCKS:
            for rep in study.run.REPLICAS:
                groups[f'{lag}_{rep}']=[r for r in selected if r['lag']==lag and r['rep']==rep]
        stats[split]={k:audit.evaluate(v) for k,v in groups.items()}
    assert prior_misses['eligible_never_retried']==141
    study.run.save(combined,dict(positions=len(bykey),all_enum=all_enum,nominated=all_nominated,
         prior_misses=prior_misses,public_next_windows=[[list(k),v] for k,v in windows.items()],
         by_origin=[[list(k),v] for k,v in directions.items()],binding=why,
         inflight_ablation=[[list(k),v] for k,v in ablation.items()],single_change_bound=per_mother,
         cells=[[list(k),v] for k,v in bycell.items()],stats=stats,
         inputs=[study.run.checksum(d/'analysis.json') for d in (OUT,OUT/'event_capacity')]))
    print('combined unique positions',len(bykey),'mothers',len(per_mother))


if __name__=='__main__':
    main()

