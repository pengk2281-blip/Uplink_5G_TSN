import numpy as np
import torch
from ..mainline_warm_transfer_v1.common import BASE,read
from ..g8_relation_table_v1_2.run import sources,restore
from ..g8_relation_table_v1.encoder import encode
from ..g8_relation_table_v1_1.model import pack
from ..stage8c4n.structure import safety
from ...model.config import load_model_config

def pool():
    rows=sources();new=read(BASE/'artifacts/g8_table_primary_target_v1/new_public_state.json');labels=read(BASE/'artifacts/g8_table_primary_target_v1/new_primary.json')
    rows.append(dict(family='primary',index=0,obs=new['observation'],ctx=new['context'],guidance=labels['guidance'],mask=labels['mask'],H=labels['H']))
    model=load_model_config(require_verified_gates=False);tables=[];meta=[]
    for r in rows:
        obs,ctx=restore(r['obs'],r['ctx']);view=safety(model,obs,ctx);assert list(view.mask)==r['mask']
        tables.append(encode(model,obs,ctx,view));meta.append(dict(mask=list(view.mask),guidance=r['guidance'],actions=list(view.actions),critical=view.critical,
            deadlines={p.packet_id:p.deadline_tick for p in ctx.candidates},family=r['family'],source_index=r['index']))
    assert len(tables)==7021;return pack(tables),meta

def positions(policy,value):
    from ..g8_table_derivative_v1.run import PARAMS
    answer={}
    with np.load(PARAMS,allow_pickle=False) as h:
        for p in ('initial','witness'):answer[p]={k:torch.tensor(h[p+'_policy_'+k]) for k in policy.state_dict()}
    with np.load(BASE/'artifacts/g8_table_derivative_v1/diagnostic_parameters.npz',allow_pickle=False) as h:
        answer['diagnostic']={k:torch.tensor(h['policy_'+k]) for k in policy.state_dict()}
    return answer
