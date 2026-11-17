from copy import deepcopy
from unittest.mock import patch
import torch
from .common import settings,sha,BASE
from ..mainline_safe_witness_trial_v1.constructor import RestorationConstructor
from ..mainline_behavior_repair_trial_v1.transaction import digest
from ..mainline_explicit_correction_target_audit_v1.spec import state

class SelectionCounts(dict):
    """Keep legacy per-selection assignments local, publish additive totals."""
    FIELDS=('target_selection_derivative_passes','target_selection_analytic_actions')
    def __init__(self,shared):
        super().__init__(shared);self.shared=shared;self.offsets={k:shared[k] for k in self.FIELDS}
        for k in self.FIELDS:dict.__setitem__(self,k,0)
    def __setitem__(self,key,value):
        old=dict.__getitem__(self,key)
        if value<old:raise ValueError('selection-local counter decreased')
        self.shared[key]=self.offsets[key]+value if key in self.FIELDS else value
        dict.__setitem__(self,key,value)

def select(origin,*,observer,cell,end,synthetic_only=False):
    origin.verify();session=origin.session
    if session.selected:raise ValueError('batch target already selected')
    p=origin.packet
    errors=[i for i,m in enumerate(origin.meta) if state(p['logits_before'][i],m)['regret']!='0']
    if not errors:return None,None,None
    passes=origin.counts['target_selection_derivative_passes'];actions=origin.counts['target_selection_analytic_actions']
    scoped=SelectionCounts(origin.counts)
    attach=observer.attach
    with patch.object(observer,'attach',lambda unused:attach(origin.counts)):
        obj=RestorationConstructor(origin.l,origin.b,origin.meta,torch.tensor(p['theta_before']),torch.tensor(p['Adam_delta']),
            p['logits_before'],p['policy_loss_before'],settings(),scoped,end,observer=observer,cell=cell,
            proxy_source_hash=sha(BASE/'research/mainline_behavior_repair_trial_v1/constructor.py'),synthetic_only=synthetic_only)
    origin.verify();assert origin.counts['target_selection_derivative_passes']==passes+1
    assert observer.counts is origin.counts
    session.selected=True
    goal=dict(target=deepcopy(obj.selected_target),original_terminal_positive_margin=obj.target_margin,search_calls=1,
              entry_errors=len(errors),origin_token=origin.token,before_snapshot_hash=origin.before_hash,
              batch_epoch=origin.window_epoch,batch_token=origin.window_token,parameter_generation=origin.generation)
    assert goal['target'] is not None
    local=dict(origin.counts);local['target_selection_derivative_passes']=1
    local['target_selection_analytic_actions']-=actions
    evidence=dict(plan=deepcopy(obj.target_record),table=deepcopy(obj.selection_table),target_binding=obj.target_binding,
                  table_hash=digest(obj.selection_table),counts=local,counts_scope='this batch selection only')
    return goal,evidence,deepcopy(obj.plan)
