"""Decode exactly the one original tuple, without changing archived bytes."""
from copy import deepcopy
from pathlib import Path
from .common import BASE,RUN,read
from ..mainline_behavior_repair_trial_v1.transaction import digest

def decode(plan,parent):
    if plan.get('exp_reuse')!=parent or parent.get('precision')!=[80,160]:
        raise ValueError('complete sealed exp plan differs')
    result=deepcopy(plan);result['exp_reuse']['precision']=(80,160)
    return result

def typed_read(path):
    value=read(path)
    if Path(path).parent.resolve()==(RUN/'representation').resolve():
        parent=read(BASE/'artifacts/mainline_exp_reuse_adapter_v1/implementation_checks.json')['cases'][0]['exp_reuse']
        value=decode(value,parent)
        screen=RUN/'screen'/Path(path).name
        if screen.exists() and digest(value)!=read(screen)['row_map_hash']:
            raise ValueError('original typed full plan hash mismatch')
    return value
