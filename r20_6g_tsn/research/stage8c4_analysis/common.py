from pathlib import Path
from fractions import Fraction as F
from dataclasses import fields
from r20_6g_tsn.research.stage8c4.common import read as _read, encode, sha, canonical, ROOT, REPO

OUT=ROOT/'artifacts/stage8c4_analysis'
OLD=ROOT/'artifacts/stage8c4'
DEV=ROOT/'artifacts/stage8c3c/development_traces.json'

def read(path):
    # Hash checks may read protected raw bytes; semantic JSON access to the
    # certification dataset is blocked in this successor diagnostic reader.
    p=Path(path).resolve()
    if 'certification' in p.name.lower():raise PermissionError('held-out semantic access forbidden')
    return _read(p)

def write(name,data):
    import json
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(encode(data),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def freeze_entry():
    if (OUT/'entry.json').exists(): raise FileExistsError('diagnostic entry already sealed')
    old=read(OLD/'entry.json'); seal=read(OLD/'evidence_manifest.json')
    hashes=dict(old['hashes'])
    for k in ('files','source_bindings','post_run_source_bindings'): hashes.update(seal[k])
    for p in OLD.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts: hashes[p.relative_to(REPO).as_posix()]=sha(p)
    bad=[p for p,h in hashes.items() if sha(REPO/p)!=h]
    if bad: raise ValueError(bad)
    write('entry.json',dict(hashes=hashes,training_steps_added=0,certification_semantically_opened=False))
    print('Verified/protected',len(hashes),'historical files')

def check_entry():
    d=read(OUT/'entry.json')
    return [p for p,h in d['hashes'].items() if sha(REPO/p)!=h]

def restore(row):
    from r20_6g_tsn.structured_rl.contracts import FlowContract
    from r20_6g_tsn.structured_rl.observer import Observation,FlowView,PublicPacket
    from r20_6g_tsn.structured_rl.opportunity import OpportunityView
    from r20_6g_tsn.baselines.base_scheduler import Context, Candidate, FeedbackObservation
    flows=[]
    for v in row['observation']['flows']:
        c=dict(v['contract']);c['epsilon']=F(c['epsilon']);c['eta']=F(c['eta']) if c['eta'] is not None else None
        v=dict(v);v['contract']=FlowContract(**c)
        for k in ('Z','Y','ewma'):v[k]=F(v[k]) if v[k] is not None else None
        flows.append(FlowView(**v))
    ob=dict(row['observation']);ob['flows']=tuple(flows);ob['packets']=tuple(PublicPacket(**p) for p in ob['packets']);ob['candidate_ids']=tuple(ob['candidate_ids'])
    op=dict(row['O'])
    for k in ('X','U','delta_X','delta_U'):op[k]=tuple(tuple(F(x) for x in v) for v in op[k])
    for k in ('action_ids','legal_mask','flow_ids','time_masks','pending_packet_ids'):op[k]=tuple(op[k])
    op['H']=tuple(tuple(v) for v in op['H'])
    ct=dict(row['context']);ct['candidates']=tuple(Candidate(**c) for c in ct['candidates']);ct['feedback_history']=tuple(FeedbackObservation(**f) for f in ct['feedback_history'])
    ct['rb_indices']=tuple(ct['rb_indices']);ct['service_history']=tuple(tuple(v) for v in ct['service_history'])
    return Observation(**ob),Context(**ct),OpportunityView(**op)

def stats(xs):
    from statistics import mean,pvariance
    x=sorted(float(v) for v in xs)
    if not x:return dict(n=0)
    def q(p):
        a=(len(x)-1)*p;i=int(a);return x[i]+(x[min(i+1,len(x)-1)]-x[i])*(a-i)
    return dict(n=len(x),mean=mean(x),variance=pvariance(x),min=x[0],max=x[-1],median=q(.5),P90=q(.9),P99=q(.99))

if __name__=='__main__':freeze_entry()
