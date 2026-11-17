import json
import hashlib
from pathlib import Path
from fractions import Fraction as F
import numpy as np

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO/'r20_6g_tsn'
OUT = ROOT/'artifacts/mainline_boundary_attribution_v1'
CONFIG = ROOT/'configs/mainline_boundary_attribution_v1.json'
PROTOCOL = ROOT/'docs/MAINLINE_BOUNDARY_ATTRIBUTION_PROTOCOL.md'
OLD = ROOT/'artifacts/stage8c4n'


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def encode(x):
    if isinstance(x,F):return str(x)
    if isinstance(x,dict):return {str(k):encode(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [encode(v) for v in x]
    return x


def write(name,x):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:
        json.dump(encode(x),f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n')


def save(name,arrays):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:np.savez_compressed(f,**arrays)


def integrity():
    e=read(OUT/'entry.json')
    return [n for n,h in e['bindings'].items() if sha(REPO/n)!=h]+[n for n,h in e['external'].items() if sha(Path(n))!=h]


def flatten_grads(loss,params,torch):
    gs=torch.autograd.grad(loss,params,retain_graph=True)
    return torch.cat([g.detach().reshape(-1) for g in gs])


def parameter_hash(z,torch):
    from ..innovation_gradient.common import memory_hash
    # Exclude only the local RNG consumed by reconstruction/sampling.
    a,b=z.rng.get_state(),z.action_rng.get_state()
    z.rng.set_state(torch.Generator().manual_seed(0).get_state())
    z.action_rng.set_state(torch.Generator().manual_seed(0).get_state())
    try:return memory_hash(z,torch)
    finally:z.rng.set_state(a);z.action_rng.set_state(b)


def select(z,m):
    actions=m['actions'];n=len(actions);maximum=max(z[:n])
    return min((j for j in range(n) if z[j]==maximum),
               key=lambda j:(m['deadlines'].get(actions[j],10**30),actions[j]))


def behavior(before,after,meta):
    result={}
    for i,m in enumerate(meta):
        b,a=select(before[i],m),select(after[i],m)
        g=[F(v) for v in m['guidance']];rb=g[m['target']]-g[b];ra=g[m['target']]-g[a]
        for group in ('all',m['config'],'single' if sum(m['mask'])==1 else 'multiple'):
            q=result.setdefault(group,dict(states=0,changed=0,regret_increased=0,regret_decreased=0,
                point_before=0,point_after=0,optimal_before=0,optimal_after=0,high_enter=0,high_exit=0,mask_errors=0))
            q['states']+=1;q['changed']+=int(a!=b);q['regret_increased']+=int(ra>rb);q['regret_decreased']+=int(ra<rb)
            q['point_before']+=int(b==m['target']);q['point_after']+=int(a==m['target'])
            q['optimal_before']+=int(rb==0);q['optimal_after']+=int(ra==0)
            q['high_enter']+=int(rb<=F(1,20)<ra);q['high_exit']+=int(ra<=F(1,20)<rb)
            q['mask_errors']+=int(not m['mask'][a])
    return result
