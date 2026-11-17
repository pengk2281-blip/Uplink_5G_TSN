import marshal
import subprocess
import sys
from time import monotonic,perf_counter
from statistics import median
import numpy as np
import torch
from .common import *
from .numeric import cache_hash,root
from .fixtures import workload
from ..mainline_signed_risk_adapter_v1.constructor import cache_hash as original
from ..mainline_binding_guard_repair_v1_1.constructor import tree_digest
from ..mainline_marshal_abi_guard_preflight_v1_1.loader import load
from ..mainline_marshal_abi_guard_preflight_v1_1.abi import validate

def main():
    cfg,e=freeze();begin=monotonic();end=begin+cfg['seconds'];module=load();names=[];timing=[]
    ABI=validate(module);assert len(ABI)==17
    names.append('sealed_native_ABI_17_fields')
    built_in=marshal.dumps;old_token=__import__('r20_6g_tsn.research.mainline_binding_guard_repair_v1_1.constructor',fromlist=['token']).token
    small=[dict(key=b'k',J=np.arange(18,dtype=np.float64).reshape(2,9)),
           dict(key=b'k',J=np.arange(36,dtype=np.float64).reshape(4,9)[::2,::-1]),
           dict(theta=torch.arange(6,dtype=torch.float64).reshape(2,3).T,detail={'x':(2**300,-0.,complex(1,2),{1,3},frozenset((2,4)))}),
           dict(key=b'',J=np.empty((0,2305),dtype=np.float64)),dict(x=b'payload',hash='untrusted_ignored')]
    for i,v in enumerate(small):
        limits(end);assert module.candidate(root(v))==marshal.dumps(root(v),2)
        assert cache_hash(v,module.candidate)==original(v)
        names.extend(str(i)+'_'+s for s in ('complete_marshal2_bytes_equal','full_cache_digest_equal'))
    # Every complete-cache field is read again. No hash or object identity shortcut.
    layout,v,j=workload(17,states=11)
    for payload in (v,j):
        expected=payload['hash'];assert cache_hash(payload,module.candidate)==expected
        for key in tuple(payload):
            if key=='hash':continue
            saved=payload[key];payload[key]=('MUTATED',key)
            try:assert cache_hash(payload,module.candidate)!=expected and original(payload)!=expected
            finally:payload[key]=saved
            names.append('field_mutation_'+key+'_detected')
        saved=payload['hash'];payload['hash']='changed_only_self_hash'
        assert cache_hash(payload,module.candidate)==original(payload)==saved
        payload['hash']=saved;names.append('only_self_hash_excluded')
    j['J'][16,2304]+=2.**-22
    assert cache_hash(j,module.candidate)==original(j)!=j['hash'];names.append('last_row_last_column_inplace_mutation_detected')
    v['detail']['10']['high']['precision']=80
    assert cache_hash(v,module.candidate)==original(v)!=v['hash'];names.append('last_nested_metadata_mutation_detected')
    for invalid in (dict(x=object()),dict(x=lambda:None)):
        errors=[]
        for fn in (original,lambda v:cache_hash(v,module.candidate)):
            try:fn(invalid)
            except BaseException as ex:errors.append(type(ex).__name__)
            else:raise AssertionError('unsupported type admitted')
        assert errors[0]==errors[1];names.append('unsupported_'+errors[0]+'_preserved')
    hook=subprocess.run([sys.executable,'-m','r20_6g_tsn.research.mainline_signed_cache_marshal_preflight_v1.hook_probe'],
        cwd=ROOT,capture_output=True,text=True,timeout=30,check=True)
    assert hook.stdout.strip()=='AUDIT_NORMAL_MUTATION_REFUSAL_EQUIVALENT'
    names.extend(('isolated_audit_event_equivalent','audit_mutation_snapshot_equivalent','audit_refusal_exception_equivalent'))
    del layout,v,j
    for rows in cfg['rows']:
        limits(end);layout,v,j=workload(rows,states=cfg['states'],columns=cfg['columns'])
        for payload in (v,j):
            assert module.candidate(root(payload))==marshal.dumps(root(payload),2)
            assert cache_hash(payload,module.candidate)==original(payload)==payload['hash']
        names.extend(str(rows)+'_'+s for s in ('real_shape_full_value_cache_bytes','all2305_full_J_cache_bytes'))
        def evaluate(candidate):
            a=tree_digest(layout)
            b=cache_hash(v,module.candidate) if candidate else original(v)
            c=cache_hash(j,module.candidate) if candidate else original(j)
            return (a,b,c)
        expected=evaluate(False);assert evaluate(True)==expected
        batches=[]
        for rotation in range(cfg['rounds']):
            data={}
            for candidate in ((False,True) if rotation%2==0 else (True,False)):
                limits(end);start=perf_counter();actual=evaluate(candidate);seconds=perf_counter()-start
                assert actual==expected
                data['candidate' if candidate else 'reference']=seconds
            batches.append(data)
        ref=median(b['reference'] for b in batches);cand=median(b['candidate'] for b in batches)
        timing.append(dict(rows=rows,columns=cfg['columns'],states=cfg['states'],J_bytes=j['J'].nbytes,
            batches=batches,reference_median_seconds=ref,candidate_median_seconds=cand,ratio=cand/ref))
        print(dict(rows=rows,reference=ref,candidate=cand,ratio=cand/ref),flush=True)
        del layout,v,j
    assert marshal.dumps is built_in
    assert __import__('r20_6g_tsn.research.mainline_binding_guard_repair_v1_1.constructor',fromlist=['token']).token is old_token
    names.append('global_marshal_and_token_unchanged')
    verify(e['bindings'],e['external']);limits(end)
    write_at(OUT,'primary.json',dict(passed=True,checks=len(names),names=names,ABI=ABI,timing=timing,
        seconds=monotonic()-begin,research_checkpoint_reads=0,forward_calls=0,J_calls=0,solver_calls=0,compiler_calls=0))
    manifest(OUT,e,'primary_manifest.json')

if __name__=='__main__':
    try:main()
    except BaseException as ex:
        if OUT.exists():write_at(OUT,'failure.json',dict(error=repr(ex),no_retry=True))
        raise
