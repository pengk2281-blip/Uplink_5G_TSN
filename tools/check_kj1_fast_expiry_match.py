"""Complete the paired recovery ablation under the pre-existing expiry-only screen."""
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from tools import check_kj1_fast_empty_grants as run
from tools.summarize_kj1_terminal_recourse import attributes,delivered

w,OUT=run.w,run.OUT


def main():
    w.scaled.setup()
    rows=[]
    models={}
    for rep in w.base.REPLICAS:
        ck=w.checkpoint(rep,'split_vq',64)
        meta=json.loads((w.OUT/f'train_{rep}_split_vq.json').read_text('utf8'))
        assert w.base.checksum(ck)==meta['weights'][ck.name]
        model=w.Actor(rep,True)
        model.load_state_dict(torch.load(ck,weights_only=True))
        models[rep]=model.eval()
    with gzip.open(OUT/'episodes.jsonl.gz','rt') as raw:
        for original in map(json.loads,raw):
            seed,rep=original['seed'],original['rep']
            expected=run.fast.expected(seed)[0]
            short=run.fast.previous.baseline(expected)
            v=original['arms']['expiry']
            full=dict(on=delivered(short['on'],v['vs_short']),cost=v['cost'],flows=v['flows'],
                      grants=short['grants']+v['vs_short']['grants'])
            base=run.trace.play(w.base.inputs(seed,0),run.Observer(models[rep],'no_regrant','late'))
            assert [r[:4] for r in base['events']]==[r[:4] for r in short['events']]
            d=run.trace.delta(base,full)
            rows.append(dict(seed=seed,rep=rep,delta=d))
    assert [(r['seed'],r['rep']) for r in rows]==[(s,i) for s in w.HELD for i in w.base.REPLICAS]
    boot=np.random.default_rng(4096).integers(0,24,(10000,24))
    metrics={}
    for k in attributes(rows[0]['delta']):
        values=np.array([attributes(row['delta'])[k] for row in rows]).reshape(24,2)
        av=values.mean(1)
        metrics[k]=dict(reps=values.sum(0).tolist(),mean=float(av.mean()),
                        ci=np.quantile(av[boot].mean(1),[.025,.975]).tolist())
    w.base.save(OUT/'expiry_match.json',dict(rows=rows,metrics=metrics,
        inputs=w.base.checksum(OUT/'episodes.jsonl.gz'),code=w.base.checksum(Path(__file__)),
        design=w.base.checksum(OUT/'EXPIRY_MATCH.md')))
    print('verified expiry-only matched control',metrics['net'])


if __name__=='__main__':
    main()
