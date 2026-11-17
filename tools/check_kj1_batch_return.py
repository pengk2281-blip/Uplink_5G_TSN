"""Reconcile batch-return labels and continuous outcomes independently of fitting."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from tools.run_kj1_batch_return import ART,EVAL,TRAIN,old,p


def check(out):
    run=json.loads((out/'run.json').read_text())
    assert run['status']=='complete' and not set(TRAIN)&set(EVAL)
    assert old.sha(ART/'PROTOCOL.md')==run['protocol']
    for f,digest in run['weights'].items():
        assert old.sha(out/f)==digest
    result=json.loads((out/'results.json').read_text())
    predictions=np.load(out/'pair_predictions.npz')
    audit={}
    for split,seeds in [('training',TRAIN),('evaluation',EVAL)]:
        sources={s:{(m.ue,m.seq):m for m in p.source(s) if not m.periodic} for s in seeds}
        seen=set()
        counts=Counter()
        with gzip.open(out/f'{split}_pairs.jsonl.gz','rt') as file:
            for i,line in enumerate(file):
                row=json.loads(line)
                seed,b=row['seed'],row['batch']
                assert (seed,b) not in seen
                seen.add((seed,b))
                baseline,alt=row['original'],row['alternative']
                assert [a%2 for a in baseline]==[a%2 for a in alt]
                assert len(set(baseline)^set(alt))==2 and len({a//2 for a in alt})==len(alt)
                net=len(row['saved'])-len(row['lost'])
                counts.update(pairs=1,saved=len(row['saved']),lost=len(row['lost']),
                              positive=net>0,negative=net<0,zero=net==0)
                target=np.zeros((12,3,2))
                for sign,k in enumerate(('saved','lost')):
                    for ue,seq,born,due,t,at in row[k]:
                        m=sources[seed][ue,seq]
                        assert (m.born,m.due)==(born,due)
                        assert (t is not None and t<=due*1000)==bool(sign)
                        assert (at is not None and at<=due*1000)==(not sign)
                        first=min(v.seq for v in sources[seed].values() if v.ue==ue and v.due>b*5000)
                        target[ue-12,min(seq-first,2),sign]+=1
                if split=='evaluation':
                    assert (seed,b)==(predictions['seed'][i],predictions['batch'][i])
                    assert np.array_equal(target,predictions['target'][i])
        assert {s for s,_ in seen}==set(seeds)
        audit[split]=counts
    agg={}
    identity={}
    for name in run['weights']:
        key=Path(name).stem
        scores=predictions[key]
        target=predictions['target']
        identity[key]={}
        for i,kind in enumerate(('saved','lost')):
            # Top-scoring UE on pairs where some message changed in this direction.
            actual=target[:,:,:,i].sum(2)
            pred=scores[:,:,:,i].sum(2).argmax(1)
            applicable=np.nonzero(actual.sum(1)>0)[0]
            identity[key][kind]=[int((actual[applicable,pred[applicable]]>0).sum()),len(applicable)]
        net=target[:,:,:,0].sum((1,2))-target[:,:,:,1].sum((1,2))
        accepted=scores[:,:,:,0].sum((1,2))>scores[:,:,:,1].sum((1,2))
        s=result['single'][key]
        assert int(accepted.sum())==s['yes'] and int(net[accepted].sum())==s['net']
    for rec in result['records'].values():
        for k,r in rec.items():
            c=agg.setdefault(k,Counter())
            assert r['status']==[100]*12
            c.update(r['resource'])
            c.update(timely=r['timely'],events=r['events'],grants=r['grants'],status=sum(r['status']))
            if k!='rule':
                n=len(r['saved'])-len(r['lost'])
                assert n==r['timely']-rec['rule']['timely']
                c.update(saved=len(r['saved']),lost=len(r['lost']),swaps=len(r['selected']),
                         wins=n>0,losses=n<0,ties=n==0)
    audit.update(continuous=agg,top_ue=identity)
    old.write_json(out/'audit.json',audit)
    print(json.dumps(audit))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ART)
    check(parser.parse_args().out)
