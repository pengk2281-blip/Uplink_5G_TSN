"""Sensitivity to a successor head within a previous grant's public HARQ bounds."""
from collections import Counter
from copy import copy
import gzip
import json

import torch

from tools import check_kj1_terminal_recourse as study
from tools import summarize_kj1_terminal_recourse as audit

w = study.w
OUT = study.OUT


class Successor:
    def __init__(self,model):
        self.actor = w.Controller(model,True)
        self.count = Counter()

    def choose(self,state):
        g = self.actor.choose(state)
        if not g or g.ue<12:
            return g
        hist = self.actor.context
        menu,candidates = study.choices(state,hist,g)
        if len(candidates)<2:
            return g
        self.count['multiple']+=1
        views = dict(state.committed)
        ends = study.policy.previous.window_ends(hist.batch)
        relaxed = 0
        for u,(old,req) in state.committed.items():
            if old.retry or not study.crc_before_next(old,state,hist.batch):
                continue
            head = study.policy.dyn.harq.possible_head(req,old.interval[0]//study.policy.air.US,
                                                      state.profile.min_gap_us)
            if head and head.high_us>req.high_us and head.high_us+20000>=ends[2]:
                views[u]=(old,head)
                relaxed+=1
        picks,_,_,_ = study.nominate(state,hist,g,menu,candidates)
        choice = picks['full']
        if relaxed:
            self.count['possible_successor']+=1
            state_view = copy(state)
            state_view.committed = views
            expanded,_,_,_ = study.nominate(state_view,hist,g,menu,candidates)
            self.count['changed']+=expanded['full']!=choice
            choice = expanded['full']
        return next(h for h in candidates if h.ue==choice)


def main():
    w.scaled.setup()
    models = {}
    for r in w.base.REPLICAS:
        ck = w.checkpoint(r,'split_vq',64)
        meta=json.loads((w.OUT/f'train_{r}_split_vq.json').read_text('utf8'))
        assert w.base.checksum(ck)==meta['weights'][ck.name]
        m=w.Actor(r,True)
        m.load_state_dict(torch.load(ck,weights_only=True))
        models[r]=m.eval()
    main_rows={(r['seed'],r['rep']):r for r in audit.load_rows(OUT/'episodes.jsonl.gz')}
    count=Counter()
    relative={r:Counter() for r in models}
    path=OUT/'successor.jsonl.gz'
    with gzip.open(path.with_suffix('.part'),'wt',encoding='utf8') as f:
        for seed in w.HELD:
            src=w.base.inputs(seed,500)
            expected=study.trace.read_expected(seed)
            for rep,model in models.items():
                ctrl=Successor(model)
                res=study.trace.play(src,ctrl)
                assert [r[:4] for r in res['events']]==[r[:4] for r in expected[rep]['events']]
                primary=main_rows[seed,rep]['arms']['full']
                ref=dict(on=audit.delivered(study.baseline(expected[rep])['on'],primary['vs_ppo']),
                         cost=primary['costs'],grants=expected[rep]['grants']+primary['vs_ppo']['grants'],
                         flows=primary['flows'])
                d=study.trace.delta(ref,res)
                count.update(ctrl.count)
                relative[rep].update(audit.attributes(d))
                f.write(json.dumps(dict(seed=seed,rep=rep,count=ctrl.count,delta=d))+'\n')
    path.with_suffix('.part').replace(path)
    from pathlib import Path
    files=[path,OUT/'HEAD_BOUND.md',Path(__file__),OUT/'episodes.jsonl.gz']
    w.base.save(OUT/'successor.json',dict(count=count,relative=relative,
        sha256={str(f.resolve().relative_to(w.base.ROOT)):w.base.checksum(f) for f in files}))
    print(count,relative)


if __name__=='__main__':
    main()
