"""Find the last feasible event grant even when a later DCI must protect a state."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from shutil import copyfileobj
import time

from tools import replay_kj1_window_last_grant as study

run, policy = study.run, study.policy
SOURCE = study.OUT
OUT = SOURCE/'event_capacity'


def fits_two(state, history, options):
    # Individually contract-feasible actions can share a batch exactly when both
    # UEs, their two grants, and all still required equal-width states fit.
    controls = 4-len(state.issued)-2
    required = len(history.required-state.issued)
    if controls < required:
        return False
    for i,g in enumerate(options):
        for h in options[i+1:]:
            if g.ue==h.ue:
                continue
            free = [51-x for x in state.prbs_used]
            free[g.slot%2] -= g.width
            free[h.slot%2] -= h.width
            if min(free)>=0 and policy.room_for_remaining(free,controls,required,state.profile.state_width):
                return True
    return False


class Census(policy.Controller):
    def __init__(self,model):
        super().__init__(model,vq=True)
        self.last, self.mixed = {}, defaultdict(list)

    def choose(self, state):
        grant=super().choose(state)
        if not state.pending or not state.retry_requests:
            return grant
        menu,_=self.context.menu(state)
        opt=[g for g in menu.values() if g is not None and g.ue>=12]
        if not ({g.retry for g in opt}=={False,True}):
            return grant
        b=self.context.batch
        self.mixed[b].append(len(state.issued))
        if not fits_two(state,self.context,opt):
            a=policy.action_id(grant)
            self.last[b]=study.public_view(state,self.context,menu,a,self.model)
        return grant


def nominate(c):
    f=[a for a in c['options'] if study.mode(a)=='fresh']
    r=[a for a in c['options'] if study.mode(a)=='retry']
    def best(choices,ref=None):
        same=[a for a in choices if ref is not None and a%2==ref%2]
        return max(same or choices,key=lambda a:(c['scores'][a],-a))
    a=c['orig']
    if a in r:
        return best(f,a),a
    fc=a if a in f else best(f)
    return fc,best(r,fc)


def census():
    reg=OUT/'census.json'
    start=time.monotonic()
    models=study.model_registry()
    old=json.loads((SOURCE/'census.json').read_text('utf8'))
    primary_run=json.loads((SOURCE/'run.json').read_text('utf8'))
    # Keep a byte-identical input for the common replay entry point.
    with (SOURCE/'mothers.jsonl.gz').open('rb') as src, (OUT/'mothers.jsonl.gz').open('xb') as dst:
        copyfileobj(src,dst)
    assert run.checksum(OUT/'mothers.jsonl.gz')==old['mothers']
    counts, strata=Counter(),Counter()
    mother_stream=study.items(SOURCE/'mothers.jsonl.gz')
    with gzip.open(OUT/'public_cases.jsonl.gz','xt',encoding='utf8',compresslevel=1) as dst:
        for (key,primary),(mk,base) in zip(study.items(SOURCE/'public_cases.jsonl.gz'),mother_stream,strict=True):
            assert key==mk
            seed,lag,rep=key
            ctrl=Census(models[rep])
            ep,journal=run.rollout(run.inputs(seed,lag),ctrl)
            assert [list(r)[:5] for r in ctrl.picks]==[r[:5] for r in base['decisions']]
            assert study.normalize(run.capture(ep,journal,ctrl)['grants'])==base['grants']
            prev={(c['batch'],c['micro']):c for c in primary}
            extra=[]
            for b,c in sorted(ctrl.last.items()):
                marker=b,c['micro']
                if marker in prev:
                    assert c['history']==prev[marker]['history'] and c['options']==prev[marker]['options']
                    counts['overlap_'+prev[marker]['scope']]+=1
                    continue
                c['nominations']=nominate(c)
                c['scope']='event_capacity'
                extra.append(c)
                f=sum(study.mode(i)=='fresh' for i in c['options'])
                counts['branches']+=len(c['options'])-int(c['orig'] in c['options'])
                counts['pairs']+=f*(len(c['options'])-f)
                strata[lag,rep,study.mode(c['orig']),c['micro']]+=1
            study.write_line(dst,[key,extra])
            counts['mothers']+=1
            counts['batches']+=len({r[0] for r in base['decisions']})
            counts['event_capacity']+=len(extra)
            counts['any_mixed_batch']+=len(ctrl.mixed)
            counts['had_last_event_opportunity']+=len(ctrl.last)
            counts['mixed_but_never_last_event']+=len(ctrl.mixed.keys()-ctrl.last.keys())
            fourth={b for b,ms in ctrl.mixed.items() if 3 in ms}
            assert fourth=={c['batch'] for c in primary if c['scope']=='fourth'}
    assert counts['mothers']==old['counts']['mothers'] and counts['batches']==old['counts']['batches']
    runtime=round(time.monotonic()-start,2)
    run.save(reg,dict(counts=counts,strata=[[list(k),n] for k,n in sorted(strata.items())],
             own_seconds=runtime,seconds=runtime+old['seconds']+primary_run['seconds'],
             protocol=run.checksum(OUT/'PROTOCOL.md'),script=run.checksum(Path(__file__)),
             replay=run.checksum(Path(study.__file__)),public=run.checksum(OUT/'public_cases.jsonl.gz'),
             mothers=run.checksum(OUT/'mothers.jsonl.gz'),primary_census=run.checksum(SOURCE/'census.json')))
    print(dict(counts),'census seconds',runtime,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('census','replay','audit'))
    args=parser.parse_args()
    study.torch.set_num_threads(1)
    study.torch.set_num_interop_threads(1)
    study.torch.use_deterministic_algorithms(True)
    if args.command=='census':
        census()
    elif args.command=='replay':
        study.OUT=OUT
        study.replay()
    else:
        from tools import audit_kj1_window_last_grant as analyze
        pretrained=json.loads((SOURCE/'analysis.json').read_text('utf8'))['forecast']
        analyze.analyze(out=OUT,scopes=('event_capacity',),pretrained=pretrained)

