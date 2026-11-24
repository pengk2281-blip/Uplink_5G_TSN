"""Match fast-feedback identities and summarize paired grant and resource differences."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip
import json

import numpy as np

from tools import check_kj1_fast_empty_grants as run
from tools.summarize_kj1_terminal_recourse import attributes,delivered

OUT,w=run.OUT,run.w


def summarize():
    source_file=OUT/'episodes.jsonl.gz'
    def read(path):
        with gzip.open(path,'rt',encoding='utf8') as src:
            return list(map(json.loads,src))
    rows=read(source_file)
    old={(r['seed'],r['rep']):r for r in read(run.fast.OUT/'episodes.jsonl.gz')}
    assert [(r['seed'],r['rep']) for r in rows]==[(s,i) for s in w.HELD for i in w.base.REPLICAS]
    gross=defaultdict(Counter)
    classification=Counter()
    context=defaultdict(Counter)
    changes=defaultdict(Counter)
    forks=defaultdict(Counter)
    comparisons=defaultdict(list)
    successes=defaultdict(Counter)
    actual_counts=defaultdict(Counter)
    examples={}
    for row in rows:
        seed,rep=row['seed'],row['rep']
        archive=old[seed,rep]
        ref=run.fast.expected(seed)[0]
        short={tuple(m[:2]) for m in ref['events'] if m[-1]}
        birth={tuple(m[:2]):m[2] for m in ref['events']}
        d=row['diagnosis']
        classification.update(d['classification'])
        empties={tuple(k) for k in d['early_only']+d['common']}
        other={tuple(k) for k in d['short_only']+d['common']}
        assert not set(map(tuple,d['early_only'])) & other
        assert len(empties)==archive['arms']['full']['cost'].get('empty_dg',0)
        assert len(other)==ref['cost'].get('empty_dg',0)
        for label in ('early_only','short_only','common'):
            for key in d[label]:
                gross[str(rep)][label+('/retry' if key[2] else '/fresh')]+=1
        labelled={tuple((l['slot'],l['ue'],l['retry'])):l for l in d['labels']}
        assert empties=={k for k,l in labelled.items() if not l['round']}
        for k in d['early_only']:
            lab=labelled[tuple(k)]
            f=lab['signal']
            typ='retry' if lab['retry'] else 'fresh'
            c=context[typ]
            c['n']+=1
            for key,n in dict(flagged=run.flagged(f,'main'),late=f['late'],ambiguous=f['ambiguous'],recent=f['recent'],
                              other_inflight=f['old_inflight']>0,current_inflight=f['current_inflight']>0,
                              stop_legal=lab['stop'] is not None,swap_legal=lab['swap'] is not None).items():
                c[key]+=n
            if f['parent']:
                parent=(f['parent']['slot'],lab['ue'],False)
                c['prior_empty']+=parent in empties
                c['prior_public_flag']+=parent in labelled and run.flagged(labelled[parent]['signal'],'main')
            tag=typ+('/flagged' if run.flagged(f,'main') else '/unflagged')
            examples.setdefault(tag,dict(seed=seed,rep=rep,label=lab))
        for l in d['labels']:
            if run.flagged(l['signal'],'main') and l['round'] and l['on']:
                c=context['flagged_delivered']
                c['born_after_original_upper']+=birth[l['ue'],l['seq']]>l['signal']['origin'][2]
                if l['retry']:
                    c['retry']+=1
                    c['retry_payload_first']+=l['round']==1
                else:
                    c['fresh']+=1
        eligible={(tuple(k),dial) for k in d['early_only'] for dial in ('swap','stop')
                  if labelled[tuple(k)][dial] is not None}
        assert eligible=={(tuple(v['key']),v['kind']) for v in row['forks']}
        for v in row['forks']:
            delta=attributes(v['delta'])
            typ='retry' if v['key'][2] else 'fresh'
            for kind in (v['kind'],v['kind']+'/'+typ):
                c=forks[kind]
                c.update(delta)
                c['n']+=1
                c['positive' if delta['net']>0 else 'negative' if delta['net']<0 else 'tie']+=1
                c['reserved_less']+=delta['reserved']<0
                c['reserved_less_no_loss']+=delta['reserved']<0 and delta['net']>=0
                c['other_event']+=v['alt'] in range(8,56)
                c['periodic']+=v['alt']<8
                c['other_ue_has_new_timely_event']+=any(u==w.KEYS[v['alt']][1] for u,_ in v['delta']['gained'])
        ids={'short':short}
        rel={'short':dict.fromkeys(attributes(archive['arms']['full']['vs_short']),0)}
        for name in ('full','no_regrant'):
            prev=archive['arms'][name]
            ids[name]=delivered(short,prev['vs_short'])
            rel[name]=attributes(prev['vs_short'])
        for name,v in row['arms'].items():
            ids[name]=delivered(short,v['vs_short'])
            assert ids[name]==delivered(ids['full'],v['vs_full'])
            rel[name]=attributes(v['vs_short'])
            assert len(v['empty'])==v['cost'].get('empty_dg',0)
            for k in ('dg_actual_prb_symbols','dg_reserved_prb_symbols','empty_dg'):
                assert v['vs_short'][k]==v['cost'].get(k,0)-ref['cost'].get(k,0)
            assert v['vs_short']['dg_reserved_prb_symbols']-v['vs_short']['dg_actual_prb_symbols']==180*v['vs_short']['empty_dg']
            assert all(n==100 for i,n in enumerate(v['flows']) if i not in w.policy.FLEX)
            for ch in v['changes']:
                k=name+'/'+str(rep)
                changes[k]['n']+=1
                changes[k][ch['reason']]+=1
                g=w.KEYS[ch['new']][0]
                changes[k][['state','fresh','retry','stop'][g]]+=1
            actual_counts[name+'/'+str(rep)].update(v['census'][0])
            for _,_,retry in v['empty']:
                actual_counts[name+'/'+str(rep)]['empty_grants_'+('retry' if retry else 'fresh')]+=1
        for n,s in ids.items():
            successes[rep][n]+=len(s)
        for a,b in [('main','short'),('main','full'),('main','matched'),('main','expiry'),
                    ('expiry','short'),('expiry','full'),('matched','no_regrant')]:
            diff={k:rel[a][k]-rel[b][k] for k in rel[a]}
            diff.update(gained=len(ids[a]-ids[b]),lost=len(ids[b]-ids[a]))
            assert diff['net']==diff['gained']-diff['lost']
            comparisons[a+'-'+b].append(diff)
    boot=np.random.default_rng(4096).integers(0,len(w.HELD),(10000,len(w.HELD)))
    stats={}
    for metric,records in comparisons.items():
        stats[metric]={}
        for k in records[0]:
            values=np.array([v[k] for v in records]).reshape(24,2)
            a=values.mean(1)
            stats[metric][k]=dict(reps=values.sum(0).tolist(),mean=float(a.mean()),
                                  ci=np.quantile(a[boot].mean(1),[.025,.975]).tolist())
    files=[source_file,OUT/'PROTOCOL.md',Path(__file__),Path(run.__file__),run.fast.OUT/'audit.json',
           Path(run.fast.__file__),run.fast.OUT/'episodes.jsonl.gz',w.OUT/'completion.json']
    w.base.save(OUT/'audit.json',dict(pairs=len(rows),unique=24,gross=gross,classification=classification,
        context=context,forks=forks,changes=changes,early_recovery=actual_counts,delivered=successes,
        contrasts=stats,examples=examples,sha256={str(p.resolve().relative_to(w.base.ROOT)):w.base.checksum(p) for p in files}))
    print('Verified',len(rows),'paired episodes and',forks['swap']['n']+forks['stop']['n'],'frozen branches')


if __name__=='__main__':
    summarize()
