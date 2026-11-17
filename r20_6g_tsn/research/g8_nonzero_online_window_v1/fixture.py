from copy import deepcopy
from fractions import Fraction as F
import numpy as np
import torch
from ..mainline_warm_transfer_v1.common import BASE,read
from ..g8_nonzero_initial_source_v1.interface import learner,Origin
from ..g8_table_min_constraint_v1.data import pool
from ..g8_relation_table_v1_2.run import sources,restore
from ..g8_relation_table_v1.encoder import encode
from ..g8_relation_table_v1_2.field_review import fields
from ..stage8c4n.structure import safety
from ...model.config import load_model_config
from ..mainline_behavior_repair_trial_v1.transaction import digest

SOURCE=BASE/'artifacts/g8_nonzero_initial_source_v1'

def load():
    l=learner();meta=read(SOURCE/'metadata.json');anchor=read(SOURCE/'source_anchor.json')
    with np.load(SOURCE/'batch.npz',allow_pickle=False) as h:
        b={k:torch.tensor(h[k]) for k in h.files if not k.startswith(('own_','guard_'))}
        b['own']={k[4:]:torch.tensor(h[k]) for k in h.files if k.startswith('own_')}
        b['guard']={k[6:]:torch.tensor(h[k]) for k in h.files if k.startswith('guard_')}
    b.update(lam=1.,rollout_generation=0,rollout_policy_hash=anchor['policy_hash'],rollout_value_hash=anchor['value_hash'])
    archive=read(SOURCE/'rollout.json')
    for r in archive['records']:
        chosen=int(torch.multinomial(torch.tensor(r['weights'],dtype=torch.float64),1,generator=l.action_rng));assert chosen==r['action_index']
    ids=torch.randint(len(meta),(16,),generator=l.rng);assert torch.equal(ids,b['ids'])
    origin=Origin(l,b,meta);assert origin.source==anchor['source_hash'] and origin.packet_hash==anchor['packet_hash']
    with np.load(SOURCE/'proposal.npz',allow_pickle=False) as h:
        assert all(np.array_equal(v.numpy(),h[k]) for k,v in origin.packet.items() if isinstance(v,torch.Tensor))
    # New process-local snapshot binds its actual global RNG; semantic packet and source are identical.
    return l,b,meta,origin

def certificate_metadata(meta,data):
    raw=sources();n=read(BASE/'artifacts/g8_table_primary_target_v1/new_public_state.json')
    raw.append(dict(obs=n['observation'],ctx=n['context']))
    raw.extend(dict(obs=r['observation'],ctx=r['context']) for r in read(SOURCE/'rollout.json')['records'])
    assert len(raw)==len(meta)==7053;model=load_model_config(require_verified_gates=False);answer=[]
    for i,(m,r) in enumerate(zip(meta,raw)):
        obs,ctx=restore(r['obs'],r['ctx']);view=safety(model,obs,ctx);table=encode(model,obs,ctx,view);fields(model,obs,ctx,view,table)
        assert all(np.array_equal(table[k],data[k][i].numpy()) for k in table)
        out=deepcopy(m);out.update(h_mask=list(view.h_mask),H=[list(v) for v in view.H],last=any(n>0 and sk==0 for n,sk in view.H[:-1]),
            retry=not any(n>0 and sk==0 for n,sk in view.H[:-1]) and any(n==2 and sk<2 for n,sk in view.H[:-1]),config=m['family'],record_index=m['source_index'],
            region='critical' if m['critical'] else 'high-confidence' if m['weight']==1. else 'free',input_hash=digest(table))
        assert out['mask']==list(view.mask) and out['critical']==view.critical;answer.append(out)
    return answer
