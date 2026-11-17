"""Select at the original snapshot once; do not select after failed steps."""
import torch
from copy import deepcopy
from .common import *
from ..mainline_safe_witness_trial_v1.constructor import RestorationConstructor
from ..mainline_behavior_repair_trial_v1.transaction import digest

def select_original(origin,*,observer,cell,end,synthetic_only=False):
    origin.verify();p=origin.packet
    if origin.generation!=0 or origin.session.generation!=0:
        raise ValueError('target selection requires original generation zero')
    if origin.counts['target_selection_derivative_passes']:
        raise ValueError('original target selection already performed')
    obj=RestorationConstructor(origin.l,origin.b,origin.meta,torch.tensor(p['theta_before']),torch.tensor(p['Adam_delta']),
        p['logits_before'],p['policy_loss_before'],settings(),origin.counts,end,observer=observer,cell=cell,
        proxy_source_hash=sha(BASE/'research/mainline_behavior_repair_trial_v1/constructor.py'),synthetic_only=synthetic_only)
    origin.verify();assert origin.counts['target_selection_derivative_passes']==1
    result=dict(target=deepcopy(obj.selected_target),original_terminal_positive_margin=obj.target_margin,
        search_calls=1,entry_errors=len(obj.entry_errors),selection_summary=deepcopy(obj.target_record['selection']),
        origin_token=origin.token,before_snapshot_hash=origin.before_hash)
    evidence=dict(plan=deepcopy(obj.target_record),table=deepcopy(obj.selection_table),
        target_binding=obj.target_binding,table_hash=digest(obj.selection_table),counts=dict(origin.counts))
    plan=deepcopy(obj.plan)
    if result['target'] is None:
        # This registered experiment requires an original error at every cell.
        # Never claim a correction, nor fabricate a target for a preservation case.
        raise ValueError('no original error: outside registered correction scope')
    return result,evidence,plan
