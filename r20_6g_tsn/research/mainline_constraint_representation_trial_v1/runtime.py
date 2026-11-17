import sys
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
from .common import *
from .proxy_review import full_proxy,own_map,verify_screen
from ..mainline_constraint_representation_adapter_v1 import bridge
from ..mainline_behavior_repair_append_trial_v1.audit import audit_cell


def entry():
    value=read(RUN/'entry.json');verify(value['bindings'],value['external'])
    if not isinstance(value.get('direct_user_authorization'),str) or not value['direct_user_authorization'].strip():
        raise PermissionError('direct user instruction missing')
    assert value['scientific_settings']==settings() and value['frozen_preflight_hash']==sha(ADAPTER/'delivery_manifest.json')
    assert value['entrance_preflight_hash']==sha(PREP/'delivery_manifest.json')
    return value


def cell_main(cell):
    if cell not in cells():raise ValueError('unregistered cell')
    value=entry()
    from ..mainline_behavior_repair_trial_v1 import worker as original_worker
    with bridge.worker_context(RUN,cell,value):original_worker.main(cell)
    verify(value['bindings'],value['external'])


def representation_review(meta,end):
    from ..mainline_behavior_repair_trial_v1 import review as original
    from ..mainline_behavior_repair_trial_v1.transaction import digest
    execution=read(RUN/'execution.json');records=[];completed=set(execution['completed'])
    for path in sorted((RUN/'representation').glob('*.json')):
        deadline(end);cell=path.stem;assert cell in cells();plan=read(path)
        with np.load(original.BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as source:
            baseline=source['logits_before']
        m,ids,relations=own_map(meta,baseline)
        assert m==plan['original_rows'] and ids==plan['retained_row_ids'] and relations==plan['relations']
        assert plan['full_states']==7680 and plan['parameters']==2305 and len(ids)==plan['represented_rows']
        assert plan['binding']['cell']==cell
        if (RUN/'setup'/f'{cell}.json').exists():
            setup=read(RUN/'setup'/f'{cell}.json');assert setup['constraints']==m and setup['represented_constraints']==len(ids)
        record=dict(cell=cell,original_rows=m,represented_rows=len(ids),omitted_expected=len(relations),full_mapping_verified=True,
                    completed=cell in completed,proxy_recomputed=False)
        if cell in completed:
            result=read(RUN/'cells'/f'{cell}.json');screen=read(RUN/'screen'/f'{cell}.json')
            assert result['representation_screen']==screen
            assert screen['row_map_hash']==digest(plan) and screen['basis_binding']==plan['binding']['source_basis']
            assert result['solver']['success_role']=='proposal_branch_gate' and result['solver']['raw_solver']==screen['raw_solver']
            if screen['raw_solver']['success']:
                v,seed,cp=cell.split('_');l=original.Learner.load(original.OLD/v/seed/f'checkpoint{int(cp[2:])}.pt')
                with np.load(original.BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as source:arrays={k:source[k] for k in source.files}
                b={k:torch.from_numpy(a.copy()) for k,a in arrays.items() if k in ('dx','dp','dm','dt','dw','x','p','mask','t','w','idx','ids','second','adv','targetv','action','oldlogp')}
                b['lam']=l.config['guide_schedule']['start']+(l.config['guide_schedule']['end']-l.config['guide_schedule']['start'])*int(cp[2:])/(l.config['episodes']-1)
                with np.load(RUN/'screen'/f'{cell}.npz',allow_pickle=False) as source:archive={k:source[k] for k in source.files}
                assert digest(archive['raw_final_x'])==screen['raw_x_hash']
                from ..mainline_boundary_attribution.run import calculate
                with torch.no_grad():old_loss=float(calculate(l,b,v,l.config)['total'])
                recomputed=full_proxy(l,b,meta,arrays['theta_before'],arrays['delta_predicted'],baseline,old_loss,archive['raw_final_x'])
                status=verify_screen(screen,plan,archive,recomputed)
                assert result['solver']['success']==(status=='FULL_PROXY_PASS')
                if status=='REJECT_FULL_PROXY':assert result['status']=='REJECT_FULL_PROXY' and result['finite'] is None
                else:assert result['finite'] is not None and result['finite']['states']==7680
                record.update(proxy_recomputed=True,full_proxy_status=status,all_full_values_bitwise=True,independent_forward_oracle_calls=1)
            else:
                assert screen['full_proxy_status']=='NOT_RUN_NORMAL_NONCONVERGENCE' and not result['solver']['success'] and result['finite'] is None
                assert not (RUN/'screen'/f'{cell}.npz').exists()
        records.append(record)
    return records


def review_main():
    begin=monotonic();end=begin+settings()['review_seconds'];value=entry();torch.set_num_threads(1)
    from ..mainline_behavior_repair_trial_v1 import review as original
    with patch.object(original,'OUT',RUN),patch.object(original,'write',lambda n,v:write_at(RUN,n,v)),\
         patch.object(original,'check_bindings',lambda bindings:verify(bindings,value['external'])):
        original.main()
    meta,pairs=original.load_metadata();rows=representation_review(meta,end)
    execution=read(RUN/'execution.json');completed=set(execution['completed']);telemetry=[]
    for path in sorted((RUN/'telemetry').glob('*.jsonl')):
        deadline(end);cell=path.stem;assert cell in cells()
        if cell in completed:
            s=read(RUN/'supervision'/f'{cell}.json');assert s['exit_code']==0 and s['stop_reason'] is None
        telemetry.append(audit_cell(RUN,cell,cell in completed))
    assert completed=={r['cell'] for r in telemetry if r['normal_return']}
    verify(value['bindings'],value['external']);deadline(end)
    write_at(RUN,'representation_review.json',dict(passed=True,cells=rows,complete_proxy_oracle_calls=sum(r['proxy_recomputed'] for r in rows),
              full_mapping_independent=True,full_proxy_independent_bitwise=True,new_solver_calls=0,seconds=monotonic()-begin))
    write_at(RUN,'telemetry_review.json',dict(passed=True,cells=telemetry,new_solver_calls=0,counts_incomplete_are_lower_bounds=True,
                                           backend_internal_subprogram_observed=False))


if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='review':review_main()
    else:cell_main(sys.argv[1])
