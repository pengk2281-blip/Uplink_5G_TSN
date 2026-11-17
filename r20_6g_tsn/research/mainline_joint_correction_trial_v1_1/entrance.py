"""Validate the extended independent reviewer against sealed synthetic arrays."""
from unittest.mock import patch
import numpy as np
import torch
from .common import *
from .oracle import joint_map,joint_layout,joint_proxy
from ..mainline_constraint_representation_adapter_v1.fixtures import make
from ..mainline_behavior_repair_trial_v1.transaction import digest
from ..mainline_baseline_cache_trial_v1.oracle import signed_vector


def denied(*a,**k):raise AssertionError('no research data, solver or training in entrance controls')


def main(e):
    c=configuration();names=[];p=read(PREP/'implementation_checks.json')
    with patch('torch.load',side_effect=denied),patch('torch.save',side_effect=denied),patch.object(torch.optim.Adam,'step',side_effect=denied):
        for case in p['cases']:
            l,b,m,t,d,z,loss=make(case['variant'],case['head'],read(BASE/'configs/stage8c4n.json'),9)
            plan=case['plan'];cell=case['variant']+'_seed42_cp0'
            n,ids,relations=joint_map(cell,m,z,plan)
            assert n==plan['original_rows'] and ids==plan['retained_row_ids'] and relations==plan['relations']
            lay=joint_layout(cell,m,z,plan)
            names.append(case['variant']+case['head']+'_independent_mapping')
            for point in case['points']:
                with np.load(PREP/point['file'],allow_pickle=False) as f:a={k:f[k] for k in f.files}
                assert {k:digest(v) for k,v in a.items()}==point['hashes']
                actual=joint_proxy(cell,l,b,m,t.numpy(),d.numpy(),z,loss,a['u'],plan)
                assert actual.tobytes()==a['joint_values'].tobytes()
                # Rebuild the finite full-state prediction for the independent signed oracle.
                from ..mainline_baseline_cache_trial_v1.oracle import deployed
                _,new,_=deployed(l,b,t.numpy(),d.numpy(),a['u'])
                expected,_=signed_vector(actual,lay,m,z,new)
                assert expected.tobytes()==a['joint_signed'].tobytes()
                names.extend(point['file']+'_'+s for s in ('independent_target_full_proxy_bitwise','independent_all_signed_rows_bitwise'))
    assert len(names)==30
    write_at(RUN,'entrance_checks.json',dict(passed=True,checks=len(names),names=names,research_executed=False,
                                           independent_real_review_oracle_validated_before_solver=True))
