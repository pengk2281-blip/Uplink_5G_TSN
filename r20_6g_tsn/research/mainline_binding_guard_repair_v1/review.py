import ast
import inspect
import textwrap
from time import monotonic
from unittest.mock import patch
import torch
from .common import *
from .constructor import BindingConstructor,full_fields,tree_digest,Parent
from ..mainline_constraint_representation_adapter_v1 import review as prior
from ..mainline_behavior_repair_stream_v1.review import independent_fixture
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
from ..mainline_behavior_repair_trial_v1 import worker


def main():
    cfg=read(PLAN);primary=read(PREP/'repair_primary_manifest.json');verify(primary['bindings'],primary['external'])
    begin=monotonic();end=begin+cfg['independent_review_seconds'];torch.set_num_threads(1)
    with patch.object(prior,'PLAN',PLAN),patch.object(prior,'OUT',PREP),patch.object(prior,'RUN',RUN),\
         patch.object(prior,'RepresentationConstructor',BindingConstructor):
        prior.main()
    names=[];entry=read(PREP/'entry.json')
    l,b,m,t,d,z,loss=independent_fixture('B4','nonzero',read(BASE/'configs/stage8c4n.json'));prior.annotate_own(b,m)
    obj=BindingConstructor(l,b,m,t,d,z,loss,settings(),worker.initial_counts(),end,observer=Recorder(MemorySink()),
         cell=cells()[0],proxy_source_hash=entry['bindings'][prior.bridge.PROXY_PATH],synthetic_only=True)
    original_ast=ast.parse(textwrap.dedent(inspect.getsource(Parent.basis_hash)))
    keys={k.arg for node in ast.walk(original_ast) if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='dict' for k in node.keywords}
    fields=full_fields(obj);assert keys==set(fields)-{'derived'}
    names.append('all_old_basis_field_names_independently_extracted_and_covered')
    for name in ('theta','delta','old_logits','active','reg','bad','normalized_start'):
        value=fields[name];assert isinstance(value,tuple) and isinstance(value[-1],bytes)
        names.append(name+'_dtype_shape_and_complete_numeric_bytes_bound')
    assert set(fields['derived'])=={'x','present','mask','inputs','e0','p0','legal','entry_errors'}
    names.append('derived_static_buffers_independent_coverage')
    initial=obj.source_binding
    # Different fixture and independent mutations, including content-only changes.
    old=m[-1]['guidance'][-1];m[-1]['guidance'][-1]='1/999'
    try:obj.bound()
    except ValueError:pass
    else:raise AssertionError('last metadata scalar edit accepted')
    m[-1]['guidance'][-1]=old;obj.bound();assert obj.basis_hash()==initial
    names.append('last_metadata_scalar_change_rejected')
    with torch.no_grad():saved=obj.inputs[0,0,0].clone();obj.inputs[0,0,0]=saved+1
    try:obj.bound()
    except ValueError:pass
    else:raise AssertionError('derived action input edit accepted')
    with torch.no_grad():obj.inputs[0,0,0]=saved
    obj.bound();names.append('derived_action_inputs_change_rejected')
    assert tree_digest([1])!=tree_digest([1.]) and tree_digest([True])!=tree_digest([1])
    assert tree_digest({'1':'x'})!=tree_digest({1:'x'}) and tree_digest([1])!=tree_digest((1,))
    names.extend(['numeric_bool_and_float_types_distinguished','string_integer_keys_and_container_types_distinguished'])
    for mode in ('nonconvergence','pass','reject'):
        r=read(PREP/'synthetic_context'/mode/'binding/B4_seed42_cp0.json')
        assert r['normal_return'] and r['checks']['binary']>0 and r['checks']['legacy']>=3
        if mode=='pass':assert r['checks']['legacy']>=5
        names.append(mode+'_legacy_lifecycle_checks_recorded')
    for case in read(PREP/'implementation_checks.json')['cases']:
        assert case['plan']['binding']['binding_algorithm'].endswith('/marshal2')
        assert case['plan']['binding']['derived_static_buffers_bound'] and len(case['plan']['binding']['legacy_source_basis'])==64
    names.append('all_six_primary_layouts_legacy_and_new_algorithm_binding')
    controls=read(PREP/'binding_controls.json');assert controls['passed']
    deadline(end);verify(primary['bindings'],primary['external'])
    write_at(PREP,'independent_binding_review.json',dict(passed=True,checks=len(names),names=names,
        independent_old_field_coverage=True,legacy_lifecycle_checks_verified=True,research_solver_calls=0,
        limitation='No actual finite candidate; old graph independently verifies synthetic numerical callbacks'))
    print(dict(independent_binding_review_passed=True,checks=len(names)))


if __name__=='__main__':
    try:main()
    except BaseException as e:
        write_at(PREP,'repair_review_failure.json',dict(type=type(e).__name__,error=str(e)));raise
