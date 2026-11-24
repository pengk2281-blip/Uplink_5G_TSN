"""Check where both nominees actually transmit in each preselected fast-feedback fork."""
from collections import Counter
import gzip
import json
from pathlib import Path

import torch
from tools import check_kj1_fast_early_regrant as task

w=task.w
OUT=task.OUT


class ChooseOnce:
    def __init__(self,model,focal,label):
        self.policy=w.Controller(model,True)
        self.focal=focal
        self.label=label
        self.changed=False

    def choose(self,state):
        g=self.policy.choose(state)
        f=self.focal
        if (self.policy.context.batch,len(state.issued))==(f['batch'],f['micro']):
            assert state.history_digest.hex()==f['digest'] and not self.changed
            self.changed=True
            menu,_=self.policy.context.menu(state)
            return menu[w.INDEX[1,f['chosen'][self.label],0]]
        return g


def main():
    w.scaled.setup()
    models={}
    for r in w.base.REPLICAS:
        ck=w.checkpoint(r,'split_vq',64)
        assert w.base.checksum(ck)==json.loads((w.OUT/f'train_{r}_split_vq.json').read_text('utf8'))['weights'][ck.name]
        m=w.Actor(r,True)
        m.load_state_dict(torch.load(ck,weights_only=True))
        models[r]=m.eval()
    counts={l:Counter() for l in ('full','no_regrant')}
    details=[]
    with gzip.open(OUT/'episodes.jsonl.gz','rt',encoding='utf8') as file:
        for r in map(json.loads,file):
            f=r['fork']
            if f is None:
                continue
            src=w.base.inputs(r['seed'],0)
            outcomes={}
            detail=dict(seed=r['seed'],rep=r['rep'],batch=f['batch'])
            for label,other in (('full','no_regrant'),('no_regrant','full')):
                controller=ChooseOnce(models[r['rep']],f,label)
                res=outcomes[label]=task.trace.play(src,controller)
                assert controller.changed
                early=2*f['batch']
                attempts=[a for a in res['attempts'] if a[0] in range(early,early+4)
                          and a[1] in f['chosen'].values()]
                alt=next((a for a in attempts if a[0]//2==f['batch'] and a[1]==f['chosen'][other]),None)
                tag='also_early' if alt and alt[0]%2==0 else 'other_late' if alt else 'other_absent'
                counts[label][tag]+=1
                first=next(a for a in attempts if a[0]==early and a[1]==f['chosen'][label])
                retry=next((a for a in attempts if a[0]//2==f['batch']+1 and a[1]==first[1]
                            and a[2] and a[5]==2 and a[6]==first[6]),None)
                on=first[5]>0 and (first[1],first[6]) in res['on']
                if first[5] and not first[-1]:
                    counts[label]['first_failed']+=1
                    counts[label]['failed_retried_next']+=retry is not None
                    counts[label]['failed_recovered_next']+=bool(retry and retry[-1] and on)
                detail[label]=dict(other=tag,attempts=attempts,selected_timely=on)
            observed=task.trace.delta(outcomes['no_regrant'],outcomes['full'])
            assert json.loads(json.dumps(observed))==f['delta']
            details.append(detail)
    w.base.save(OUT/'paired_slots.json',dict(counts=counts,details=details,
        input_sha256=w.base.checksum(OUT/'episodes.jsonl.gz'),code_sha256=w.base.checksum(Path(__file__))))
    print('verified both complete continuations for',len(details),'pairs')


if __name__=='__main__':
    main()
