from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
from ..mainline_behavior_repair_trial_v1 import constructor as original
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from .constructor import StreamedConstructor
from .fixtures import fixture,counts,points
from .common import ROOT,OUT,read,write,enter,verify,deadline


def forbidden(*args,**kwargs):raise AssertionError('Solver, checkpoint read, or training forbidden in implementation checks')


def main():
    start=monotonic();cfg,entry=enter();end=start+cfg['implementation_seconds']
    torch.set_num_threads(1)
    oldcfg=read(ROOT/cfg['original_trial_config']);learncfg=read(ROOT/cfg['original_learning_config'])
    checks=[];records=[];max_error=0.;initial_rng=torch.random.get_rng_state().clone()
    # Fresh seed42 network constructors preserve the parent RNG using original fork_rng.
    with patch.object(original,'minimize',side_effect=forbidden) as solver,patch('torch.load',side_effect=forbidden) as load:
        for variant in cfg['variants']:
            for head in cfg['head_fixture_modes']:
                deadline(end)
                l,b,meta,theta,delta,old,loss=fixture(variant,head,learncfg,cfg['implementation_fixture_states'])
                l.update=l.opt.step=l.vopt.step=forbidden
                before=snapshot(l).fingerprint()
                oldcounts,newcounts=counts(),counts()
                dense=original.Constructor(l,b,meta,theta,delta,old,loss,oldcfg,oldcounts,end)
                stream=StreamedConstructor(l,b,meta,theta,delta,old,loss,oldcfg,newcounts,end)
                assert dense.describe()==stream.describe()
                assert dense.witness==stream.witness and dense.expected==stream.expected and dense.high==stream.high
                assert np.array_equal(dense.active,stream.active)
                assert StreamedConstructor.values is original.Constructor.values
                assert StreamedConstructor.solve is original.Constructor.solve
                checks.append(variant+'_'+head+'_inherited_complete_interface')
                traces={'dense':[],'stream':[]};fn=original.legal_action_jacobian
                def capture(name):
                    def derivative(t,inputs):
                        traces[name].append((inputs.shape,inputs.detach().numpy().tobytes(),t.detach().numpy().tobytes()))
                        return fn(t,inputs)
                    return derivative
                case=dict(variant=variant,head=head,active=len(stream.active),
                          legal_actions=len(stream.legal),constraints=stream.m,points=[])
                for point in points(dense):
                    value_d=dense.values(point)['constraints'];value_s=stream.values(point)['constraints']
                    assert np.array_equal(value_d,value_s)
                    checks.append(variant+'_'+head+'_value_bitwise_equal')
                    with patch.object(original,'legal_action_jacobian',side_effect=capture('dense')):
                        jd=dense.jacobian(point)
                    with patch('r20_6g_tsn.research.mainline_behavior_repair_stream_v1.constructor.legal_action_jacobian',side_effect=capture('stream')):
                        js=stream.jacobian(point)
                    assert np.array_equal(jd,js)
                    error=float(np.max(np.abs(jd-js)));max_error=max(max_error,error)
                    checks.append(variant+'_'+head+'_full_Jacobian_bitwise_equal')
                    assert traces['dense']==traces['stream'];checks.append(variant+'_'+head+'_identical_derivative_batches')
                    assert oldcounts==newcounts;checks.append(variant+'_'+head+'_matching_counters')
                    saved=dict(newcounts);same=stream.jacobian(point)
                    assert same is js and saved==newcounts
                    assert dense.jacobian(point) is jd and oldcounts==newcounts
                    checks.append(variant+'_'+head+'_cache_no_recomputation')
                    observation=dict(stream.stream_observation)
                    assert observation['completed_active_states']==len(stream.active)
                    assert max(observation['block_sizes'])==128
                    assert len(observation['block_sizes'])>1 and observation['block_sizes'][-1]<128
                    assert observation['state_boundary_crossings']>0
                    assert observation['derivative_row_storage_upper_bound_bytes']<len(stream.active)*9*len(theta)*8
                    checks.append(variant+'_'+head+'_cross_block_storage_bound')
                    case['points'].append(dict(max_absolute_error=error,bitwise_equal=True,observation=observation))
                assert snapshot(l).fingerprint()==before;checks.append(variant+'_'+head+'_Learner_snapshot_unchanged')
                # Gate faults do not touch the Learner; probes are data-free constructors only.
                fresh=points(dense)[0].copy();fresh[2]=.02
                stream.counts['jacobian_evaluations']=oldcfg['max_jacobian_evaluations']
                try:stream.jacobian(fresh)
                except TimeoutError:pass
                else:raise AssertionError('Jacobian budget not enforced')
                checks.append(variant+'_'+head+'_derivative_count_cap')
                stream.end=monotonic()-1
                try:stream.jacobian(fresh)
                except TimeoutError:pass
                else:raise AssertionError('Expired deadline not enforced')
                assert snapshot(l).fingerprint()==before
                checks.append(variant+'_'+head+'_deadline_and_no_mutation')
                records.append(case)
        assert solver.call_count==load.call_count==0
    assert torch.equal(initial_rng,torch.random.get_rng_state());checks.append('global_torch_RNG_unchanged')
    verify(entry['bindings'],entry['external']);deadline(end)
    result=dict(passed=True,checks=len(checks),check_names=checks,cases=records,
                max_dense_streamed_absolute_error=max_error,
                original_parameters=2305,synthetic_only=True,original_constructor_modified=False,
                saved_checkpoint_reads=0,solver_calls=0,research_parameter_points=0,optimizer_step_calls=0,
                Learner_update_calls=0,teacher_queries=0,environment_replays=0,
                prior_bindings_unchanged=True,seconds=monotonic()-start)
    write('implementation_checks.json',result)
    print(dict(passed=True,checks=len(checks),max_error=max_error,seconds=result['seconds']))


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        write('implementation_failure.json',dict(passed=False,type=type(exc).__name__,message=str(exc),scientific_trial_started=False))
        raise
