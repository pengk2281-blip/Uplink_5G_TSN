import gzip
import json
import math
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from ..mainline_sample_guidance_v1.common import REPO,ROOT,read,sha,bound_inputs,pack

OUT=ROOT/'artifacts/mainline_static_guidance_trial_v1'
DESIGN=ROOT/'artifacts/mainline_static_guidance_design_v1'
BOUNDARY=ROOT/'artifacts/mainline_boundary_attribution_v1'
CONFIG=ROOT/'configs/mainline_static_guidance_trial_v1.json'
PROTOCOL=ROOT/'docs/MAINLINE_STATIC_GUIDANCE_TRIAL_V1_PROTOCOL.md'
SIZES=(1728,32,512,16,16,1)


def write(name,value):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n')


def save(name,**a):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:np.savez_compressed(f,**a)


def rows_write(name,values):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as stream:
        for row in values:stream.write(json.dumps(row,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')+b'\n')


def rows_read(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return [json.loads(line) for line in f]


def bindings():
    e=read(OUT/'entry.json')
    bad=[p for p,h in e['bindings'].items() if sha(REPO/p)!=h]
    bad += [p for p,h in e['external'].items() if sha(Path(p))!=h]
    assert not bad,bad


def bundle(cell):
    # Arrays are witnesses, not checkpoint state; never mutate them.
    with np.load(BOUNDARY/f'bundles/{cell}.npz',allow_pickle=False) as z:
        result={k:z[k] for k in z.files}
    for a in result.values():a.setflags(write=False)
    return result


def normalized(inp):
    rho=np.zeros((7680,9))
    for i,m in enumerate(inp):
        g=[F(v) for v in m['guidance']];t=m['target'];legal=[j for j,ok in enumerate(m['mask']) if ok]
        assert t in legal and g[t]==max(g[j] for j in legal)
        width=max(g[t]-g[j] for j in legal)
        if width:
            for j in legal:rho[i,j]=float((g[t]-g[j])/width)
    assert np.all(np.isfinite(rho)) and np.all((0<=rho)&(rho<=1))
    return rho


def choose(scores,m):
    legal=[i for i,ok in enumerate(m['mask']) if ok]
    assert len(scores)==9 and all(np.isfinite(scores[i]) if i in legal else np.isneginf(scores[i]) for i in range(9))
    maximum=max(scores[i] for i in legal)
    return min((i for i in legal if scores[i]==maximum),key=lambda i:(m['deadlines'].get(m['actions'][i],10**30),m['actions'][i]))


def state_groups(records):
    answer={}
    for r in records:
        keys=['all','config:'+r['config'],'critical:'+str(r['critical']),
              'region:'+r['region'],'legal:'+('single' if r['legal_candidates']==1 else 'multiple'),
              'config:'+r['config']+'|legal:'+('single' if r['legal_candidates']==1 else 'multiple')]
        for k in keys:
            q=answer.setdefault(k,dict(states=0,counts={},original_error_G_sum='0',candidate_error_G_sum='0'))
            q['states']+=1
            for name,value in r['flags'].items():q['counts'][name]=q['counts'].get(name,0)+int(value)
            if r['flags']['original_error']:
                q['original_error_G_sum']=str(F(q['original_error_G_sum'])+F(r['regret_before']))
                q['candidate_error_G_sum']=str(F(q['candidate_error_G_sum'])+F(r['regret_candidate']))
    return answer


def pair_groups(records):
    answer={}
    for r in records:
        for k in ('all','config:'+r['config'],'critical:'+str(r['critical']),'region:'+r['region']):
            q=answer.setdefault(k,dict(pairs=0,margin_violations=0,min_margin_change=None))
            q['pairs']+=1;q['margin_violations']+=int(r['margin_violation'])
            q['min_margin_change']=r['margin_change'] if q['min_margin_change'] is None else min(q['min_margin_change'],r['margin_change'])
    answer['legal:single']=dict(pairs=0,margin_violations=None,min_margin_change=None,note='N/A: protected pairs have two distinct legal actions')
    return answer


def gates(sg,pg,objectives,norm,oldnorm):
    a=sg['all'];counts=a['counts'];errors=counts['original_error']
    return dict(all_protected_margins=pg['all']['margin_violations']==0,
        every_state_original_G_regret_nonincrease=counts['regret_increased']==0,
        corrects_at_least_one_original_error=counts['corrected_to_zero']>=1 if errors else True,
        original_error_G_sum_strictly_decreases=F(a['candidate_error_G_sum'])<F(a['original_error_G_sum']) if errors else True,
        original_same_batch_total_nonincrease=objectives['original_after']['total']<=objectives['original_before']['total'],
        proposed_same_batch_total_nonincrease=objectives['proposed_after']['total']<=objectives['proposed_before']['total'],
        displacement_not_degenerate=norm>0. and norm>=.05*oldnorm,
        legal_H_last_retry=all(counts[k]==0 for k in ('mask_error','H_error','last_error','retry_error')))
