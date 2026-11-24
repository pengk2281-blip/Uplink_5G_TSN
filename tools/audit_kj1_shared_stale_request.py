"""Check the original executor, count actual conflicts and summarize paired ends."""
import csv
import gzip
import json
from collections import Counter, defaultdict

import numpy as np
from tools import check_kj1_shared_stale_request as run


class Census(run.trial.quota.Controller):
    def __init__(self):
        super().__init__(run.trial.CAP,'deadline',0)
        charge=self.book.apply
        self.conflicts=[]

        def inspect(grant):
            if grant and grant.ue>=12 and not grant.retry:
                st=self.state
                menu=self.book.menu(self.history.menu(st)[0])
                if any(g and g.ue in self.history.due and not self.history.debt[g.ue]
                       and g.slot==grant.slot and not run.rank.fits_together(st,self.history,self.book,g,grant,menu)
                       for g in menu.values()):
                    req=st.pending[grant.ue]
                    self.conflicts.append((grant.slot,grant.ue,req.low_us+20000<=grant.interval[0]//run.policy.air.US))
            charge(grant)
        self.book.apply=inspect

    def choose(self,state):
        self.state=state
        return super().choose(state)


def main():
    counts=defaultdict(Counter)
    timing=defaultdict(list)
    rows=list(csv.DictReader((run.OUT/'pairs.csv').open()))
    assert len(rows)==96
    for r in rows:
        c=counts[r['lag'],r['arm']]
        for k in r.keys()-{'lag','arm','seed'}:
            c[k]+=int(r[k])
    with gzip.open(run.OUT/'episodes.jsonl.gz','rt') as f:
        for r in map(json.loads,f):
            key=str(r['lag']),r['name']
            timing[key].extend(r['ns'])
            if r['name']=='deadline':
                ctrl=Census()
                src=run.base.inputs(r['seed'],r['lag'])
                ep,j=run.base.rollout(src,ctrl)
                audit=run.base.capture(ep,j,ctrl)
                for k in ('grants','messages','cost'):
                    assert audit[k]==r[k]
                attempts={(a[0],a[1]):a for a in audit['attempts']}
                c=counts[key]
                for slot,ue,risky in ctrl.conflicts:
                    c['competing_new']+=1
                    c['competing_risk']+=int(risky)
                    c['competing_empty']+=int(attempts[slot,ue][5]==0)
                c['competing_batches']+=len({slot//2 for slot,_,_ in ctrl.conflicts})
    records=[]
    for (lag,arm),c in counts.items():
        assert len(timing[lag,arm])==8*205
        records.append(dict(lag=int(lag),arm=arm,**c,p99_us=round(np.percentile(timing[lag,arm],99)/1000,2)))
    (run.OUT/'summary.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    for r in records:
        print(*(r.get(k,0) for k in ('lag','arm','generated','timely','empty','grants','actual','locked',
                                      'flex','p99_us','risk','switches','competing_new','competing_risk','competing_empty','competing_batches')))


if __name__=='__main__':
    main()
