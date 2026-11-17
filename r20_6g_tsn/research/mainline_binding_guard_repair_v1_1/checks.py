import json
import marshal
from copy import deepcopy
from statistics import median
from time import monotonic,perf_counter
from unittest.mock import patch
import numpy as np
import torch
from .common import *
from .constructor import BindingConstructor,tree_digest,full_fields,Parent,token
from . import bridge
from ..mainline_constraint_representation_adapter_v1 import checks as prior
from ..mainline_constraint_representation_adapter_v1.fixtures import make
from ..mainline_behavior_repair_trial_v1.transaction import digest,snapshot
from ..mainline_behavior_contract_review_20261008.common import load_metadata
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink


def diagnosis(cfg,end):
    metadata,pairs=load_metadata();assert len(metadata)==7680 and sum(map(len,pairs))==2996
    old=[];fast=[];oh=[];fh=[]
    for _ in range(cfg['diagnostic_repetitions']):
        deadline(end);at=perf_counter();oh.append(digest(metadata));old.append(perf_counter()-at)
        deadline(end);at=perf_counter();fh.append(tree_digest(metadata));fast.append(perf_counter()-at)
    assert len(set(oh))==len(set(fh))==1
    r=dict(states=7680,protected_pairs=2996,repetitions=3,old_metadata_seconds=old,binary_metadata_seconds=fast,
        old_median_seconds=median(old),binary_median_seconds=median(fast),legacy_metadata_digest=oh[0],binary_metadata_digest=fh[0],
        research_forward_calls=0,checkpoint_reads=0,solver_calls=0,updates=0,
        limitation='Only metadata serialization cost; excludes full basis and does not prove solver speedup')
    write_at(PREP,'diagnosis.json',r)


def binding_controls(entry,end):
    names=[];l,b,meta,t,d,z,loss=make('B4','nonzero',read(BASE/'configs/stage8c4n.json'),65)
    cnt=prior.old.initial_counts();observer=Recorder(MemorySink())
    obj=BindingConstructor(l,b,meta,t,d,z,loss,settings(),cnt,end,observer=observer,cell=cells()[0],
        proxy_source_hash=entry['bindings'][prior.bridge.PROXY_PATH],synthetic_only=True)
    baseline=obj.basis_hash();legacy=Parent.basis_hash(obj);payload=snapshot(l).fingerprint()
    assert legacy==obj.legacy_source_binding
    names.append('construction_original_legacy_binding_retained')
    def expect(label,change,restore):
        change()
        try:obj.bound()
        except (ValueError,TypeError):pass
        else:raise AssertionError('mutation accepted: '+label)
        finally:restore()
        obj.bound();assert obj.basis_hash()==baseline and Parent.basis_hash(obj)==legacy
        names.append(label+'_rejected_and_restored')
    for field in ('cell','proxy_source_hash','old_loss','radius','m','total_states'):
        old=getattr(obj,field);new=old+'!' if isinstance(old,str) else old+1
        expect(field,lambda f=field,v=new:setattr(obj,f,v),lambda f=field,v=old:setattr(obj,f,v))
    for field in ('theta','original_delta','reg','bad','x','inputs','e0','p0'):
        a=getattr(obj,field);ix=(0,)*a.ndim;old=float(a[ix])
        def put(v,a=a,ix=ix):
            with torch.no_grad():a[ix]=v
        expect(field,lambda old=old,put=put:put(old+.125),lambda old=old,put=put:put(old))
    for field in ('present','mask','legal'):
        a=getattr(obj,field);ix=(0,)*a.ndim;old=a[ix].item();new=not old if a.dtype==torch.bool else old+1
        expect(field,lambda a=a,ix=ix,v=new:a.__setitem__(ix,v),lambda a=a,ix=ix,v=old:a.__setitem__(ix,v))
    for field in ('old','active','start'):
        a=getattr(obj,field);ix=tuple(np.argwhere(np.isfinite(a))[0]);old=a[ix].copy()
        expect(field,lambda a=a,ix=ix:a.__setitem__(ix,old+.125 if a.dtype.kind=='f' else old+1),
               lambda a=a,ix=ix,v=old:a.__setitem__(ix,v))
    for field in ('witness','expected','high','entry_errors'):
        a=getattr(obj,field);expect(field,lambda a=a:a.append(('changed',)),lambda a=a:a.pop())
    for field in ('cfg',):
        a=getattr(obj,field);expect(field,lambda a=a:a.__setitem__('unexpected',True),lambda a=a:a.pop('unexpected'))
    a=l.config;expect('learning_settings',lambda:a.__setitem__('unexpected',True),lambda:a.pop('unexpected'))
    old=l.variant;expect('variant',lambda:setattr(l,'variant','OTHER'),lambda:setattr(l,'variant',old))
    for key in sorted(b):
        v=b[key]
        if isinstance(v,torch.Tensor) and v.numel():
            ix=tuple(np.argwhere(np.isfinite(v.numpy()))[0]);old=v[ix].item();new=not old if v.dtype==torch.bool else old+1
            expect('batch_'+key,lambda v=v,ix=ix,new=new:v.__setitem__(ix,new),lambda v=v,ix=ix,old=old:v.__setitem__(ix,old))
        else:
            expect('batch_'+key,lambda key=key:b.__setitem__(key,999),lambda key=key,v=v:b.__setitem__(key,v))
    # Include the last record, type-preserving numeric edits and type-only changes.
    for i,key in [(0,'guidance'),(64,'features'),(64,'input_hash'),(64,'mask'),(64,'h_mask'),(64,'critical'),(64,'deadlines')]:
        old=deepcopy(meta[i][key])
        expect('metadata_'+str(i)+'_'+key,lambda i=i,key=key:meta[i].__setitem__(key,('CHANGED',)),
               lambda i=i,key=key,v=old:meta[i].__setitem__(key,v))
    old=meta[0]['guidance'];expect('list_to_tuple_same_content',lambda:meta[0].__setitem__('guidance',tuple(old)),lambda:meta[0].__setitem__('guidance',old))
    old=meta[0]['record_index'];expect('int_to_float_same_value',lambda:meta[0].__setitem__('record_index',float(old)),lambda:meta[0].__setitem__('record_index',old))
    old=meta[0]['critical'];expect('bool_to_int_same_value',lambda:meta[0].__setitem__('critical',int(old)),lambda:meta[0].__setitem__('critical',old))
    expect('unsupported_object',lambda:meta[0].__setitem__('unexpected',object()),lambda:meta[0].pop('unexpected'))
    original_theta=obj.theta
    expect('numeric_token_spoofed_as_plain_tuple',lambda:setattr(obj,'theta',token(original_theta)),lambda:setattr(obj,'theta',original_theta))
    assert tree_digest([['same'],['same']])==tree_digest([*([['same']]*2)])
    assert tree_digest({'a':[1.,False]})==tree_digest(deepcopy({'a':[1.,False]}))
    assert tree_digest([0.])!=tree_digest([-0.])
    assert tree_digest([float('inf')])!=tree_digest([float('-inf')])
    names.extend(['shared_and_unshared_equal_content_same_v2_encoding','fresh_equal_tree_same_digest','signed_zero_distinguished','masked_infinity_sign_distinguished'])
    saved=obj.legacy_source_binding;obj.legacy_source_binding='0'*64
    try:obj.bound(post_solver=True)
    except ValueError:pass
    else:raise AssertionError('legacy mismatch ignored')
    obj.legacy_source_binding=saved;obj.bound(post_solver=True)
    names.append('post_solver_original_legacy_binding_mandatory')
    assert snapshot(l).fingerprint()==payload and cnt['solver_calls']==0
    names.append('all_mutation_controls_no_live_state_or_numeric_counter_update')
    write_at(PREP,'binding_controls.json',dict(passed=True,checks=len(names),names=names,
        binding_checks=obj.binding_checks,full_basis_fields=sorted(full_fields(obj)),legacy_and_binary_restored=True))


def main():
    cfg,entry=freeze();begin=monotonic();end=begin+cfg['preflight_seconds'];torch.set_num_threads(1)
    diagnosis(cfg,end)
    with patch.object(prior,'enter',lambda:(cfg,entry)),patch.object(prior,'OUT',PREP),patch.object(prior,'RUN',RUN),\
         patch.object(prior,'RepresentationConstructor',BindingConstructor),patch.object(prior.bridge,'worker_context',bridge.worker_context):
        prior.main()
    binding_controls(entry,end);verify(entry['bindings'],entry['external']);deadline(end)
    files=sorted(p for p in PREP.rglob('*') if p.is_file())
    write_at(PREP,'repair_primary_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=entry['external']))
    print(dict(primary_passed=True,checks=read(PREP/'implementation_checks.json')['checks']+read(PREP/'binding_controls.json')['checks'],
        seconds=monotonic()-begin,research_solver_calls=0))


if __name__=='__main__':
    try:main()
    except BaseException as e:
        write_at(PREP,'repair_failure.json',dict(stage='primary',type=type(e).__name__,error=str(e)));raise
