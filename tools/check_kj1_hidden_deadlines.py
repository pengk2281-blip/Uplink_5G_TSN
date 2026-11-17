"""Hold observed records and later generations fixed, perturb only two latent births."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from tools.audit_kj1_observable_swaps import ART,Controller,Message,old,p,physical,run_pair


def assess(item):
    seed,rows=item
    msgs=p.source(seed)
    original=Controller(record=True)
    ep,_,_,_=physical(msgs,original)
    for r in rows:
        b=r['batch']
        orig,alt,x,q=original.examples[b]
        cutoff=b*5000
        edits=[]
        for a in [next(i for i in orig if i not in alt),next(i for i in alt if i not in orig)]:
            ue=12+a//2
            m=ep.runtime.sr_heads[b-2][ue]
            flow=[z for z in msgs if z.ue==ue]
            assert flow[m.seq]==m
            lo=cutoff-round(float(x[ue-12,8])*40000)
            hi=cutoff-round(float(x[ue-12,9])*40000)
            lo=max(lo,0 if m.seq==0 else flow[m.seq-1].born+20000)
            hi=min(hi,34999 if m.seq==0 else flow[m.seq-1].born+50000)
            if m.seq+1<len(flow):
                lo=max(lo,flow[m.seq+1].born-50000)
                hi=min(hi,flow[m.seq+1].born-20000)
            else:
                lo=max(lo,1000000-50000)
            assert lo<=m.born<=hi<=cutoff
            edits.append((m,lo,hi))
        r['trials']=[]
        tick=b*p.air.CYCLE+p.air.CONTROL
        for corners in ((1,2),(2,1),(1,1),(2,2)):
            replace={e[0]:Message(e[0].ue,e[0].seq,e[i]) for e,i in zip(edits,corners)}
            changed=tuple(replace.get(m,m) for m in msgs)
            ctrl=Controller(record=True)
            base=physical(changed,ctrl)
            alt_ep=base[0]
            # Keep only actual observational equivalences, including every past SR and CRC.
            past=lambda obj:[r for r in obj.runtime._public if r[0]<cutoff*p.air.US]
            grants=lambda obj:[g for g in obj.grant_log if g[0]<tick]
            if past(alt_ep)!=past(ep) or grants(alt_ep)!=grants(ep) or b not in ctrl.examples:
                continue
            o,a,xx,qq=ctrl.examples[b]
            assert (orig,alt)==(o,a) and np.array_equal(xx,x) and np.array_equal(qq,q)
            saved,lost=run_pair(changed,b,base,alt)
            r['trials'].append(dict(corners=corners,births=[v.born for v in replace.values()],saved=saved,lost=lost))
    return rows


if __name__=='__main__':
    source=json.loads((ART/'observable_swaps.json').read_text())['rows']
    by_seed={}
    for r in source:
        if r['net']>0:
            by_seed.setdefault(r['seed'],[]).append(dict(seed=r['seed'],batch=r['batch'],net=r['net']))
    with ProcessPoolExecutor(max_workers=3) as pool:
        output=[r for group in pool.map(assess,by_seed.items()) for r in group]
    assert len(output)==11
    old.write_json(ART/'hidden_deadline_witnesses.json',output)
    print([(r['seed'],r['batch'],[z['saved']-z['lost'] for z in r['trials']]) for r in output])
