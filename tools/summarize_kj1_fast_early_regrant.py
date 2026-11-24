"""Verify frozen fast-feedback receipts and source-paired comparisons."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip
import json

import numpy as np

from tools import check_kj1_fast_early_regrant as run
from tools.summarize_kj1_terminal_recourse import attributes,delivered

w, OUT = run.w,run.OUT


def main():
    path=OUT/'episodes.jsonl.gz'
    with gzip.open(path,'rt',encoding='utf8') as stream:
        rows=list(map(json.loads,stream))
    assert [(r['seed'],r['rep']) for r in rows]==[(s,i) for s in w.HELD for i in w.base.REPLICAS]
    opportunity=Counter()
    census=defaultdict(lambda:[Counter(),Counter()])
    totals={r:Counter() for r in w.base.REPLICAS}
    paired=defaultdict(list)
    fork=Counter()
    examples={}
    other_first=defaultdict(Counter)
    def add_census(label,data,cost):
        # A same-NDI regrant can carry a new head after an empty first authorization.
        fresh_sent=sum(c['sent'] for c in data['count'])
        fresh_failed=sum(c.get('crc_fail',0) for c in data['count'])
        other_first[label]['sent']+=cost.get('round_1_ok',0)+cost.get('round_1_fail',0)-fresh_sent
        other_first[label]['failed']+=cost.get('round_1_fail',0)-fresh_failed
        for i,values in enumerate(data['count']):
            b=Counter(values)
            assert b['sent']+b.get('empty',0)==b['fresh_grants']
            assert b.get('same_next_on',0)<=b.get('can_meet_original',0)<=b.get('legal',0)<=b['crc_fail']
            fs=[f for f in data['failures'] if f['slot']%2==i]
            assert len(fs)==b['crc_fail'] and sum(bool(f['timely']) for f in fs)==b.get('can_meet_original',0)
            if i:
                assert not any(f['legal'] for f in fs)
            census[label][i].update(b)
        for f in data['failures']:
            if f['slot']%2==0 and f['timely']:
                key='recovered' if f['retry'] and f['retry'][6]==f['seq'] and f['final_on'] else 'opportunity'
                if key not in examples:
                    examples[key]=dict(label=label,seed=row['seed'],rep=row['rep'],**f)
    for row in rows:
        seed,rep=row['seed'],row['rep']
        saved=run.expected(seed)
        ref={k:{tuple(m[:2]) for m in saved[k]['events'] if m[-1]} for k in (rep,0)}
        assert all(len(ref[k]) for k in ref)
        totals[rep]['generated']+=len(saved[rep]['events'])
        totals[rep]['short']+=len(ref[0])
        if 'short_census' in row:
            add_census('short',row['short_census'],saved[0]['cost'])
        metrics={'short':dict.fromkeys(attributes(row['arms']['full']['vs_short']),0)}
        ids={'short':ref[0]}
        for arm,values in row['arms'].items():
            own=delivered(ref[rep],values['vs_original'])
            assert own==delivered(ref[0],values['vs_short'])
            ids[arm]=own
            metrics[arm]=attributes(values['vs_short'])
            totals[rep][arm]+=len(own)
            for k in ('dg_actual_prb_symbols','dg_reserved_prb_symbols','empty_dg','regrant'):
                assert values['vs_short'][k]==values['cost'].get(k,0)-saved[0]['cost'].get(k,0)
            assert all(n==100 for i,n in enumerate(values['flows']) if i not in w.policy.FLEX)
            if 'census' in values:
                add_census(arm+str(rep),values['census'],values['cost'])
        for label in ('short','original','deadline','no_regrant','no_debt'):
            delta={k:v-metrics[label][k] for k,v in metrics['full'].items()}
            delta['gained']=len(ids['full']-ids[label])
            delta['lost']=len(ids[label]-ids['full'])
            assert delta['gained']-delta['lost']==delta['net']
            paired[label].append(delta)
        opportunity.update(row['arms']['original']['counts'])
        f=row['fork']
        if f:
            d=attributes(f['delta'])
            fork.update(d)
            fork['pairs']+=1
            fork['positive' if d['net']>0 else 'negative' if d['net']<0 else 'zero']+=1
            for label,a in f['attempts'].items():
                fork[label+'_failed_nonempty']+=bool(a[5] and not a[-1])
    ci={}
    bootstrap=np.random.default_rng(4096).integers(0,len(w.HELD),(10000,len(w.HELD)))
    for label,data in paired.items():
        ci[label]={}
        for key in data[0]:
            vals=np.array([d[key] for d in data]).reshape(len(w.HELD),2)
            av=vals.mean(1)
            ci[label][key]=dict(rep_totals=vals.sum(0).tolist(),mean=float(av.mean()),
                                ci=np.quantile(av[bootstrap].mean(1),[.025,.975]).tolist())
    files=[path,OUT/'PROTOCOL.md',Path(__file__),Path(run.__file__),w.OUT/'completion.json',
           Path(run.previous.__file__),Path(run.trace.__file__)]
    w.base.save(OUT/'audit.json',dict(pairs=len(rows),opportunity=opportunity,census=census,
        totals=totals,full_minus=ci,forks=fork,examples=examples,other_first=other_first,
        sha256={str(p.resolve().relative_to(w.base.ROOT)):w.base.checksum(p) for p in files}))
    print('verified',len(rows),'pairs and',fork['pairs'],'identified forks')


if __name__=='__main__':
    main()
