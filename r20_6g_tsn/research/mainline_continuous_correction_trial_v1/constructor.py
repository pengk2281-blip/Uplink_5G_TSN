"""Current-state joint safety, fixed target, prospective intermediate threshold."""
from contextlib import contextmanager
from copy import deepcopy
from fractions import Fraction as F
from math import nextafter,inf
from unittest.mock import patch
import numpy as np,torch
from .common import sha
from ..mainline_safe_witness_trial_v1.constructor import RestorationConstructor
from ..mainline_joint_correction_adapter_v1 import selection
from ..mainline_behavior_repair_trial_v1.transaction import digest

def common_gap(logits,target):
    i=target['global_index'];q=target['q']
    return min(F(float(logits[i,q]))-F(float(logits[i,j])) for j in target['bad'])

@contextmanager
def fixed_selection(target):
    frozen=deepcopy(target);h=digest(frozen)
    def select(con,meta,old,margin,maximum):
        assert digest(frozen)==h
        t=deepcopy(frozen);ids=np.flatnonzero(con.active==t['global_index'])
        if len(ids)!=1:raise ValueError('fixed target missing from current active states')
        t['active_index']=int(ids[0]);table=[deepcopy(t)]
        return t,table,dict(derivative_passes=0,analytic_actions=0,candidate_errors=1,table_hash=digest(table),
            joint_feasibility='UNKNOWN',fixed_archived_target=True,no_new_target_search=True)
    with patch.object(selection,'select',select):yield

class ProgressConstructor(RestorationConstructor):
    def __init__(self,origin,config,counts,end,*,observer,cell,proxy_source_hash,synthetic_only=False):
        self.origin=origin;self.progress_ready=False
        origin.verify();p=origin.packet
        super().__init__(origin.l,origin.b,origin.meta,torch.tensor(p['theta_before']),torch.tensor(p['Adam_delta']),
            p['logits_before'],p['policy_loss_before'],config,counts,end,observer=observer,cell=cell,
            proxy_source_hash=proxy_source_hash,synthetic_only=synthetic_only)
        self.terminal_margin=self.target_margin;self.current_gap=common_gap(p['logits_before'],self.selected_target)
        threshold=float(self.current_gap)
        if F(threshold)<self.current_gap:threshold=nextafter(threshold,inf)
        # The inherited target rows and derivatives remain intact. Only their
        # prospective intermediate right-hand side changes; terminal stays >0.
        self.target_margin=threshold
        self.target_record.update(algorithm='fixed-target-common-gap-progress-v1',positive_margin=threshold,
            intermediate_common_gap_threshold=str(self.current_gap),original_terminal_positive_margin=self.terminal_margin,
            positive_margin_field_is_intermediate_threshold=True,original_single_step_target_gate_not_reclassified=True)
        self.target_binding=digest(self.target_record);self.plan['joint_correction']=deepcopy(self.target_record)
        self.progress_record=dict(origin_token=origin.token,before_snapshot_hash=origin.before_hash,generation=origin.generation,
            parent_step_hash=p['parent_step_hash'],shared_200_iterations=True,current_Adam_radius=True,
            current_batch_and_loss_and_risk=True,threshold=threshold,terminal_margin=self.terminal_margin,
            original_per_step_safety_and_exact_norm_unchanged=True)
        self.progress_hash=digest(self.progress_record);self.plan['continuous_progress']=deepcopy(self.progress_record)
        self.plan_hash=digest(self.plan);self.progress_ready=True;self.bound()

    def bound(self,post_solver=False):
        self.origin.verify()
        super().bound(post_solver=post_solver)
        if self.progress_ready:
            if digest(self.progress_record)!=self.progress_hash or self.plan['continuous_progress']!=self.progress_record:
                raise ValueError('continuous origin/threshold changed')
            if self.target_margin!=self.progress_record['threshold']:raise ValueError('intermediate threshold changed')
