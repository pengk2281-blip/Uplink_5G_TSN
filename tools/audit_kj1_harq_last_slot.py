"""Reconcile last-slot interventions and compare public rankings without fitting."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.review_kj1_harq_deferrals import records, SOURCE

DEFAULT = SOURCE.parent/'kj1_harq_last_slot_v1_20261114'
COSTS = ('dg_reserved_prb_symbols','dg_actual_prb_symbols','dci_cce','empty_dg','positive_sr',
         'regrant','tb_retry','regrant_empty_buffer')


def sign(value):
    return 1 if value > 1e-12 else -1 if value < -1e-12 else 0


def ue(a):
    return a//4 + 12


def labels(actions):
    return ' '.join(('R' if a%4>=2 else 'N')+str(ue(a)) for a in actions)


def event_ids(events):
    return ' '.join(f'{u}/{n}' for u,n in sorted(events))


def endpoint(st, m, rows, journal, source_events, status_frames):
    identity = [(u,n,bo,du) for u,n,bo,du,_,_,_ in journal]
    assert identity == source_events.setdefault(st[2],identity)
    protected = [(u,n,g) for u,n,bo,du,g,ok,_ in journal if u<12 and ok]
    assert len(protected)==1200 and protected==status_frames.setdefault(st[2],protected)
    assert all(ok==(g is not None and g<=du*1000) for u,n,bo,du,g,ok,_ in journal)
    good = {(u,n) for u,n,bo,du,g,ok,_ in journal if u>=12 and ok}
    checks = dict(dci_cce=len(rows)*4, dg_reserved_prb_symbols=len(rows)*180,
                  dg_actual_prb_symbols=sum(bool(r[5]) for r in rows)*180,
                  empty_dg=sum(not r[5] for r in rows), tb_retry=sum(r[5]==2 for r in rows))
    assert len(good)==m['timely'] and len(rows)==m['grants']
    assert all(m['costs'].get(k,0)==v for k,v in checks.items())
    assert m['events']==sum(u>=12 for u,n,bo,du in identity)
    return good, m, {r[0]:r for r in rows}


def visible_comparison(c, a, r):
    """Read registered scores only; strict ranking and no private endpoints."""
    pick = c['actions']
    delta = {}
    for name in ('individual','matched'):
        delta[name] = sign(pick[str(a)][name]-pick[str(r)][name])
    delta['actor'] = sign(c['actor_scores'][str(a)]-c['actor_scores'][str(r)])
    return delta


def audit(folder):
    receipt=json.loads((folder/'run.json').read_text('utf-8'))
    assert receipt['status']=='complete'
    assert all(hashlib.sha256((SOURCE/k).read_bytes()).hexdigest()==v for k,v in receipt['sources'].items())
    assert hashlib.sha256((DEFAULT/'PROTOCOL.md').read_bytes()).hexdigest()==receipt['protocol']
    runner=ROOT/'tools/replay_kj1_harq_last_slot.py'
    assert hashlib.sha256(runner.read_bytes()).hexdigest()==receipt['script']
    cases=list(records(folder/'cases.jsonl.gz'))
    source_events, period = {}, {}
    archive, forced, changed = {}, {}, defaultdict(set)
    needed={(tuple(st), 'vq' if a==s['full'] else f"one_{s['batch']}_1_{a}")
            for st,s in cases for a in s['menu'] if s['branch_mode'][str(a)]!='forced'}
    for st,name,m,rows,j in records(SOURCE/'episodes.jsonl.gz'):
        key=tuple(st),name
        if key in needed:
            archive[key]=endpoint(st,m,rows,j,source_events,period)
    for key,name,m,rows,j in records(folder/'branches.jsonl.gz'):
        k=tuple(key),int(name)
        assert k not in forced
        forced[k]=endpoint(key,m,rows,j,source_events,period)
    assert archive.keys()==needed and len(forced)==receipt['counts']['forced']
    with (folder/'events.csv').open(encoding='utf-8',newline='') as stream:
        for row in csv.DictReader(stream):
            tag=row['condition']
            key=tag,*(int(row[k]) for k in ('lag_us','seed','rep','batch','fresh','retry'))
            element=int(row['ue']), int(row['seq']), row['effect']
            assert element not in changed[key]
            changed[key].add(element)
    cells=defaultdict(Counter)
    pair_table=[]
    prior=json.loads((SOURCE/'UNDECODED_DEFERRAL_CASES.json').read_text('utf-8'))['cases']
    prior_last={(*c['case'],c['source'],c['initialization'],c['batch']):c for c in prior if c['micro']==1}
    matched_prior=set()
    pairs=defaultdict(Counter)
    nominations=defaultdict(list)
    realized=defaultdict(Counter)
    identities=[]
    covered=set()
    occupied=Counter()
    regrant_groups=defaultdict(Counter)
    reversals=Counter()
    reversal_states=set()
    incremental_rows=[]
    max_cluster=Counter()
    def lists(tag, lag, rep, state):
        yield 'all'
        yield f'{tag}/{lag}'
        yield f'rep/{rep}'
        yield 'unpaid_stable' if state['full']==state['debt_off'] else 'unpaid_flip'
        if state['full']==state['masked']==state['debt_off']:
            yield 'both_stable'
    for stamps, c in cases:
        st=tuple(stamps)
        tag,lag,seed,rep=st
        b=c['batch']
        groups=list(lists(tag,lag,rep,c))
        ref=archive[st,'vq']
        freq={}
        for a in c['menu']:
            mode=c['branch_mode'][str(a)]
            if mode=='forced':
                arm=forced[(*st,b),a]
            else:
                arm=ref if mode=='original' else archive[st,f'one_{b}_1_{a}']
            good,m,air=arm
            assert (m['timely'],m['costs'])==(c['metrics'][str(a)]['timely'],c['metrics'][str(a)]['costs'])
            assert [r for s,r in sorted(air.items()) if s//2<b or s==2*b+c['first']%2]==[
                r for s,r in sorted(ref[2].items()) if s//2<b or s==2*b+c['first']%2]
            r=air[2*b+a%2]
            assert c['attempts_here'][str(a)]==r
            assert 4*(r[1]-12)+2*int(r[2])+r[0]%2==a
            freq[a]=arm
            if a%4>=2:
                occupied['legal_regrant_actions']+=1
                occupied['old_true' if r[5]==2 else 'new_head' if r[5]==1 else 'dtx']+=1
                mass=c['windows'][str(a)][a%2]
                occupied['positive_old_mass']+=mass>0
                occupied['legal_support_only']+=mass==0 and c['legal_windows'][str(a)][a%2]>0
        menus=c['menu']
        physical_slots={a%2 for a in menus}
        assert len(physical_slots)==1 and physical_slots!={c['first']%2}
        assert len(c['pairs'])==sum(a%4<2 for a in menus)*sum(a%4>=2 for a in menus)
        for g in groups:
            cc=cells[g]
            cc.update(positions=1, pairs=len(c['pairs']), unpaid_flips=int(c['full']!=c['debt_off']),
                      all_flips=int(c['full']!=c['masked']), overlapping=int(
                          len({ue(a) for a in menus})<len(menus)))
            cc['has_last']+=any(c['actions'][str(a)]['last'] for a in menus)
            cc['crowded_next']+=any(c['actions'][str(a)]['next_unavoidable_count']>0 for a in menus)
            cc['change_known_shortfall']+=len({c['actions'][str(a)]['next_unavoidable_count'] for a in menus})>1
            cc['individual_vs_match_picks']+=c['matched']!=c['individual']
            cc['match_vs_actor_picks']+=c['matched']!=c['full']
        for a in menus:
            for target in c['actions'][str(a)]['last']:
                ranges=c['posthoc_head_sequences'][str(target)]
                for n in ranges:
                    assert (ue(target),n) not in freq[a][0], 'physical outcome violates public last-position bound'
        for fpair in c['pairs']:
            f,r=fpair['fresh'],fpair['retry']
            fg,fm,_=freq[f]
            rg,rm,_=freq[r]
            fresh_only, retry_only=fg-rg,rg-fg
            diff=fpair['net']
            dkey=(*st,b,f,r)
            covered.add(dkey)
            expected={(u,n,'saved') for u,n in fresh_only}|{(u,n,'lost') for u,n in retry_only}
            assert changed.get(dkey,set())==expected
            assert (len(fresh_only),len(retry_only),len(fresh_only)-len(retry_only))==(
                fpair['saved'],fpair['lost'],diff)
            assert all(v==fm['costs'].get(k,0)-rm['costs'].get(k,0) for k,v in fpair['cost_delta'].items())
            directions=visible_comparison(c,f,r)
            individual,matched=directions['individual'],directions['matched']
            fa, ra = c['actions'][str(f)], c['actions'][str(r)]
            pair_table.append(dict(condition=tag,lag_us=lag,source=seed,initialization=rep,batch=b,
                  time_ms=5*b, new_ue=ue(f),retry_ue=ue(r),full_action=labels([c['full']]),
                  unchanged_without_undecoded=c['full']==c['debt_off'],
                  last_options_lost_if_new=labels(fa['last']),last_options_lost_if_retry=labels(ra['last']),
                  same_ue_options_removed_if_new=labels(fa['same_ue_options_removed']),
                  same_ue_options_removed_if_retry=labels(ra['same_ue_options_removed']),
                  next_min_unserved_if_new=fa['next_unavoidable_count'],
                  next_min_unserved_if_retry=ra['next_unavoidable_count'],
                  next_possibly_unserved_if_new=' '.join(map(str,fa['next_sometimes_unserved'])),
                  next_possibly_unserved_if_retry=' '.join(map(str,ra['next_sometimes_unserved'])),
                  individual_new_minus_retry=round(fa['individual']-ra['individual'],12),
                  matched_new_minus_retry=round(fa['matched']-ra['matched'],12),
                  original_actor_new_minus_retry=c['actor_scores'][str(f)]-c['actor_scores'][str(r)],
                  saved_if_new=event_ids(fresh_only),lost_if_new=event_ids(retry_only),
                  net=diff,**{key:fpair['cost_delta'].get(key,0) for key in COSTS}))
            prior_key=(*st,b)
            old=prior_last.get(prior_key)
            if old is not None and {f,r}=={c['full'],c['debt_off']}:
                assert diff==old['new_minus_retry']
                assert fresh_only=={tuple(e['event']) for e in old['changed'] if e['timely_side']=='new'}
                assert retry_only=={tuple(e['event']) for e in old['changed'] if e['timely_side']=='retry'}
                matched_prior.add(prior_key)
            actual=c['attempts_here'][str(r)][5]
            rc=regrant_groups[['empty','new_head','same_block'][actual]]
            rc['pairs']+=1
            rc['fresh_better' if diff>0 else 'retry_better' if diff<0 else 'equal']+=1
            if individual!=matched:
                reversal_states.add((*st,b))
                xd,rd=c['actions'][str(f)],c['actions'][str(r)]
                contrast=(round(xd['individual']-rd['individual'],6),
                          round(xd['matched']-rd['matched'],6))
                reversals[str(contrast)]+=1
                reversals['true_old']+=actual==2
                reversals['different_next_shortfall']+=xd['next_unavoidable_count']!=rd['next_unavoidable_count']
            for g in groups:
                pc=pairs[g]
                pc['pair_count']+=1
                pc['new_better' if diff>0 else 'retry_better' if diff<0 else 'equal']+=1
                pc['saved']+=len(fresh_only)
                pc['lost']+=len(retry_only)
                pc['same_ue']+=ue(f)==ue(r)
                pc['sign_changed']+=individual!=matched
                pc['known_tie_broken']+=individual==0 and matched!=0
                pc['same_individual_tie_opportunity']+=individual==0 and diff!=0
                pc['visible_matched_tie_on_all']+=matched==0
                pc['new_rank_same_ue']+=int(ue(f)==ue(r) and matched!=individual)
                for name,rank in directions.items():
                    if diff:
                        pc[name+('/agrees' if rank==sign(diff) else '/tie' if rank==0 else '/opposes')]+=1
                if matched!=individual:
                    pc['change_nonzero' if diff else 'change_equal']+=1
                    if diff:
                        pc['changed_match_correct' if matched==sign(diff) else
                           'changed_match_tie' if matched==0 else 'changed_match_wrong']+=1
                        pc['changed_ind_correct' if individual==sign(diff) else
                           'changed_ind_tie' if individual==0 else 'changed_ind_wrong']+=1
            # Fallible original-head identities are strictly offline. A same-UE
            # switch can serve the same packet; do not classify it as a lost other UE.
            for role,target,comp,token_a,token_b in (('new',f,r,fg,rg),('old',r,f,rg,fg)):
                if target not in c['actions'][str(comp)]['last']:
                    continue
                targetseqs=c['posthoc_head_sequences'][str(target)]
                category='unresolved_source' if len(targetseqs)!=1 else ''
                if len(targetseqs)==1:
                    event=(ue(target),targetseqs[0])
                    category=('both' if event in token_a and event in token_b else
                              'only_if_granted' if event in token_a else
                              'only_if_deferred' if event in token_b else 'neither')
                realized[role][category]+=1
                identities.append([*st,b,f,r,role,target,targetseqs,category])
        for proposal,control in [('matched','individual'),('matched','full'),('individual','full')]:
            a,d=c[proposal],c[control]
            ag,am,_=freq[a]
            dg,dm,_=freq[d]
            row=dict(seed=seed,rep=rep,case=[tag,lag],batch=b,chosen=a,against=d,net=len(ag)-len(dg),
                     saved=len(ag-dg),lost=len(dg-ag),
                     costs={k:am['costs'].get(k,0)-dm['costs'].get(k,0) for k in COSTS})
            for g in groups:
                nominations[f'{g}/{proposal}_vs_{control}'].append(row)
            if (proposal,control)==('matched','full') and c['matched']!=c['individual']:
                incremental_rows.append(row)
        max_cluster[(tag,lag,seed,rep)]+=1
    assert changed.keys()<=covered and len(covered)==725 and len(cases)==302
    assert matched_prior==prior_last.keys() and len(matched_prior)==6
    with (folder/'pairs.csv').open('w',encoding='utf-8',newline='') as stream:
        out=csv.DictWriter(stream, fieldnames=list(pair_table[0]))
        out.writeheader()
        out.writerows(pair_table)
    selections={}
    for k,rows in nominations.items():
        selected=[r for r in rows if r['chosen']!=r['against']]
        per_source=defaultdict(list)
        for r in rows:
            per_source[r['seed']].append(r['net'])
        source_means={s:mean(v) for s,v in per_source.items()}
        selections[k]=dict(n=len(rows),changes=len(selected),positive=sum(r['net']>0 for r in rows),
                           negative=sum(r['net']<0 for r in rows),tied=sum(r['net']==0 for r in rows),
                           saved=sum(r['saved'] for r in rows),lost=sum(r['lost'] for r in rows),
                           net=sum(r['net'] for r in rows),per_position=mean(r['net'] for r in rows),
                           equal_source_mean=mean(source_means.values()),by_source=source_means,
                           source_n={s:len(v) for s,v in per_source.items()},
                           costs={key:sum(r['costs'][key] for r in rows) for key in COSTS},
                           changed_rows=selected)
    summary=dict(cells=cells,pairs=pairs,nominations=selections,hard_last_source_outcomes=realized,
                 focal_regrant_physical=occupied,hard_last_identities=identities,
                 regrant_pair_groups=regrant_groups,ranking_reversals=reversals,
                 incremental_vs_actor=incremental_rows,
                 reversal_states=len(reversal_states),
                 reversal_source_batches=len({(x[2],x[4]) for x in reversal_states}),
                 reversal_sources=len({x[2] for x in reversal_states}),
                 changed_event_rows=sum(map(len,changed.values())),original_sources=len(source_events),
                 periodic_uniq=sum(map(len,period.values())),unique_source_batches=len(
                     {(s[2],c['batch']) for s,c in cases}),
                 cells_with_competition=len(max_cluster),
                 maximum_positions_per_trajectory=max(max_cluster.values()))
    (folder/'audit.json').write_text(json.dumps(summary,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf-8')
    print('Reconciled',len(covered),'paired interventions and',summary['changed_event_rows'],'event changes.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=DEFAULT)
    audit(ap.parse_args().out)
