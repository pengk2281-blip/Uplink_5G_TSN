"""Frozen PPO classes/slots with the original lookahead's public within-type nomination."""
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from tools import trace_kj1_category_losses as t

w=t.w


class SameCategory:
    def __init__(self,model,break_ties):
        self.policy=w.Controller(model,True)
        self.break_ties=break_ties
        self.count=Counter()

    def choose(self,state):
        g=self.policy.choose(state)
        if g is None or g.ue<12:
            return g
        hist=self.policy.context
        opt,_=hist.menu(state)
        candidates=[h for h in opt.values() if h is not None and h.ue>=12
                    and h.retry==g.retry and h.slot==g.slot]
        if len(candidates)==1:
            return g
        ends=w.policy.previous.window_ends(hist.batch)
        bank=state.retry_requests if g.retry else state.pending
        def score(h):
            f=w.look.old.fraction(w.look.old.bounds(bank[h.ue]),ends)
            return f[g.slot%2]-f[2],f[g.slot%2]
        h=max(candidates,key=lambda k:(*score(k),-k.ue))
        tie=score(h)==score(g)
        self.count['multiple']+=1
        if h!=g and (not tie or self.break_ties):
            self.count['swap_tie' if tie else 'swap_strict']+=1
            return h
        return g


def main():
    w.scaled.setup()
    models={}
    for rep in w.base.REPLICAS:
        model=w.Actor(rep,True)
        ck=w.checkpoint(rep,'split_vq',64)
        assert w.base.checksum(ck)==json.loads((w.OUT/f'train_{rep}_split_vq.json').read_text('utf8'))['weights'][ck.name]
        model.load_state_dict(torch.load(ck,weights_only=True))
        models[rep]=model.eval()
    out=t.OUT/'terminal_rank.jsonl.gz'
    data=[]
    with gzip.open(out.with_suffix('.part'),'wt',encoding='utf8') as fp:
        for seed in w.HELD:
            src=w.base.inputs(seed,500)
            original=t.read_expected(seed)
            for rep,model in models.items():
                for ties in (False,True):
                    ctrl=SameCategory(model,ties)
                    new=t.play(src,ctrl)
                    assert [r[:4] for r in new['events']]==[r[:4] for r in original[rep]['events']]
                    row=dict(seed=seed,rep=rep,ties=ties,changes=ctrl.count)
                    for name,key in [('ppo',rep),('look',0)]:
                        base=original[key]
                        base['on']={tuple(r[:2]) for r in base['events'] if r[-1]}
                        row[name]=t.delta(base,new)
                    fp.write(json.dumps(row,separators=(',',':'))+'\n')
                    data.append(row)
    out.with_suffix('.part').replace(out)
    assert len(data)==96
    rng=np.random.default_rng(4096)
    boot=rng.integers(0,24,(10000,24))
    summary={}
    for ties in (False,True):
        group=[r for r in data if r['ties']==ties]
        s={}
        for arm in ('ppo','look'):
            rows=[r[arm] for r in group]
            stats={}
            vals={'net':[len(r['gained'])-len(r['lost']) for r in rows],
                  **{k:[r[k] for r in rows] for k in ('empty_dg','dg_actual_prb_symbols','dg_reserved_prb_symbols','flex')}}
            for k,v in vals.items():
                by_rep=np.array(v).reshape(24,2)
                av=by_rep.mean(axis=1)
                stats[k]=dict(rep_total=by_rep.sum(0).tolist(),mean=float(av.mean()),
                              ci=np.quantile(av[boot].mean(1),[.025,.975]).tolist())
            s[arm]=stats
        s['changes']=sum((Counter(r['changes']) for r in group),Counter())
        summary[str(ties)]=s
    w.base.save(t.OUT/'terminal_rank.json',dict(summary=summary,receipt=w.base.checksum(out),
        protocol=w.base.checksum(t.OUT/'TERMINAL_CHECK.md'),code=w.base.checksum(Path(__file__))))
    print('Verified 96 frozen diagnostic rollouts.')


if __name__=='__main__':
    main()
