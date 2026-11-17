"""Cooperative insertion before layout, workspace and all binding layers."""
import math
from copy import copy,deepcopy
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch
import numpy as np
from .common import PLAN,read,sha,settings
from . import selection
from ..mainline_behavior_repair_trial_v1.constructor import Constructor,workspace_bytes
from ..mainline_behavior_repair_trial_v1.transaction import digest
from ..mainline_full_coverage_trial_v1.constructor import TrialConstructor as Parent
from ..mainline_constraint_representation_adapter_v1 import constructor as representation
from ..mainline_constraint_representation_adapter_v1.layout import rows_for as original_rows
from ..mainline_interior_guard_v1.constructor import allowance
from ..mainline_explicit_correction_target_audit_v1.spec import state,margins


def joint_rows(con,meta,old):
    view=copy(con);view.witness=con.witness[:con.original_witness_count];view.m=con.original_row_count
    base=original_rows(view,meta,old);n=con.target_row_count;w=con.original_witness_count
    move=lambda j:j if j<w else j+n
    out=deepcopy(base);out['original_rows']=con.m
    out['retained_row_ids']=sorted([move(j) for j in base['retained_row_ids']]+list(range(w,w+n)))
    out['represented_rows']=len(out['retained_row_ids'])
    for r in out['relations']:
        r['expected_row']=move(r['expected_row']);r['retained_high_row']=move(r['retained_high_row'])
    out['joint_correction']=deepcopy(con.target_record)
    out['original_proxy_rows']=con.original_row_count
    out['original_proxy_row_ids']=[move(j) for j in range(con.original_row_count)]
    out['all_original_safety_rows_retained_or_original_implication']=True
    out['all_explicit_target_rows_retained']=all(j in out['retained_row_ids'] for j in range(w,w+n))
    if len(out['retained_row_ids'])!=base['represented_rows']+n:raise ValueError('joint mapping row loss')
    return out


class TargetBase(Constructor):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.original_witness_count=len(self.witness);self.original_row_count=self.m
        self.target_margin=allowance(self.cfg['ftol'])
        cfg=read(PLAN)
        target,table,summary=selection.select(self,args[2],args[5],self.target_margin,cfg['selection_max_analytic_actions'])
        self.selection_table=table;self.selected_target=target
        pairs=[] if target is None else [(target['active_index'],target['q'],j) for j in target['bad']]
        self.witness.extend(pairs);self.target_row_count=len(pairs)
        self.m+=len(pairs);self.memory=workspace_bytes(len(self.theta),self.m)
        self.target_record=dict(algorithm='minimum-max-single-pair-linear-bound-v1',target=target,selection=summary,
                               positive_margin=self.target_margin,target_rows=list(range(self.original_witness_count,len(self.witness))),
                               additional_original_interior_guard=True,original_witness_count=self.original_witness_count,
                               original_proxy_rows=self.original_row_count,all_original_safety_rows_preserved=True,
                               fixed_witness_conservative=True,nonlinear_joint_feasibility='UNKNOWN')
        self.target_binding=digest(self.target_record);self.target_certificate=None

    def values(self,u):
        result=super().values(u)
        if result.get('joint_target_adjusted'):return result
        out=dict(result);v=result['constraints'].copy()
        for row in self.target_record['target_rows']:
            k,q,j=self.witness[row];z=result['logits']
            exact=F(float(z[k,q]))-F(float(z[k,j]))-F(self.target_margin)
            v[row]=math.nextafter(float(exact),-math.inf)
        out.update(constraints=v,minimum_constraint=float(v.min()),joint_target_adjusted=True)
        self.cache={self.key(u):out};return out


class JointConstructor(Parent,TargetBase):
    def __init__(self,*a,**k):
        self.joint_functions=(joint_rows,selection.select,selection.pair_bound,TargetBase.__init__,TargetBase.values,
                              JointConstructor.check_stored_target)
        self.joint_sources={str(p.resolve()):sha(p) for p in [Path(__file__),Path(selection.__file__),PLAN]}
        # Parent's settings comparison remains exact; its original protocol is untouched.
        with patch.object(representation,'rows_for',joint_rows):super().__init__(*a,**k)
        self.bound()

    def bound(self,post_solver=False):
        actual=(joint_rows,selection.select,selection.pair_bound,TargetBase.__init__,TargetBase.values,JointConstructor.check_stored_target)
        if actual!=self.joint_functions:raise ValueError('joint target function identity changed')
        if hasattr(self,'target_record'):
            if digest(self.target_record)!=self.target_binding:raise ValueError('joint target record changed')
            if digest(self.selection_table)!=self.target_record['selection']['table_hash']:raise ValueError('target selection table changed')
            if self.target_margin!=self.target_record['positive_margin'] or self.selected_target!=self.target_record['target']:
                raise ValueError('target margin/choice changed')
            if hasattr(self,'plan') and self.plan.get('joint_correction')!=self.target_record:raise ValueError('target plan changed')
        return super().bound(post_solver=post_solver)

    def check_stored_target(self,logits,meta):
        self.bound(post_solver=True)
        target=self.selected_target
        if target is None:
            if self.entry_errors:raise ValueError('entry errors without explicit target')
            self.target_certificate=dict(status='PRESERVATION_ONLY_NA');return self.target_certificate
        i=target['global_index'];s=state(logits[i],meta[i]);proof=margins(logits[i],target,self.target_margin)
        passed=F(s['regret'])==0 and proof['satisfied']
        self.target_certificate=dict(status='STORED_TARGET_PASS' if passed else 'REJECT_STORED_TARGET',
                                     global_index=i,actual_action=s['action'],actual_regret=s['regret'],**proof)
        return deepcopy(self.target_certificate)

    def solve(self):
        for p,h in self.joint_sources.items():
            if sha(Path(p))!=h:raise ValueError('joint target source changed')
        try:return super().solve()
        finally:
            for p,h in self.joint_sources.items():
                if sha(Path(p))!=h:raise ValueError('joint target source changed')

    def describe(self):
        return dict(super().describe(),joint_correction=deepcopy(self.target_record),
                    original_constraints=self.original_row_count,target_constraints=self.target_row_count,
                    selection_derivative_actions=self.counts['target_selection_analytic_actions'])
