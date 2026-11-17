import gc
import hashlib
import marshal
import sys
from statistics import median
from time import monotonic,perf_counter
from pathlib import Path
import numpy as np
import torch
from .digest import tree_digest,PREFIX
from .fixtures import full_basis
from .common import ROOT,OUT,PARENT,PLAN,PROTO,read,sha,write,verify,check,seal
from ..mainline_binding_guard_repair_v1_1.constructor import tree_digest as original,token,full_fields


def controls(end):
    cases=[('none',None),('bool',True),('integer',2**155),('negative_integer',-2**125),
        ('types',[False,0,0.,'0',b'0',(),[]]),('unicode',{'研究':'完整校验'}),
        ('zero_positive',[0.]),('zero_negative',[-0.]),('infinity',[float('inf'),float('-inf')]),
        ('nan',[float('nan')]),('complex',complex(3.,-0.)),
        ('dict_order_ab',{'a':1,'b':2}),('dict_order_ba',{'b':2,'a':1}),
        ('shared_tree',[*([['same']]*3)]),('independent_tree',[['same'],['same'],['same']]),
        ('bytes_large',b'full-byte-scan'*1000)]
    a=np.arange(60,dtype=np.float64).reshape(3,4,5)
    cases.extend([('numpy_contiguous',token(a)),('numpy_noncontiguous',token(a[:,::2,::-1])),
        ('torch_contiguous',token(torch.from_numpy(a))),
        ('torch_noncontiguous',token(torch.from_numpy(a).transpose(0,2))),
        ('spoof_plain_tuple',token(token(torch.from_numpy(a))))])
    records=[]
    for name,value in cases:
        check(end);old=original(value);new=tree_digest(value);assert old==new
        records.append(dict(name=name,original=old,candidate=new))
    assert records[6]['original']!=records[7]['original']
    assert original(cases[13][1])==original(cases[14][1])
    invalid=[('unsupported_object',object())];cycle=[];cycle.append(cycle);invalid.append(('cyclic_tree',cycle))
    for name,value in invalid:
        errors=[]
        for fn in (original,tree_digest):
            try:fn(value)
            except (ValueError,TypeError) as exc:errors.append(type(exc).__name__)
            else:raise AssertionError('unsupported value accepted')
        assert errors[0]==errors[1];records.append(dict(name=name,exception_class=errors[0]))
    c=full_basis(7680,1636,2305);fields=full_fields(c);old=original(fields);assert tree_digest(fields)==old
    changes=[]
    for key in fields:
        check(end);changed=dict(fields);changed[key]=('MUTATION',fields[key])
        ref=original(changed);new=tree_digest(changed);assert new==ref and new!=old
        changes.append(dict(field=key,original_changed=ref,candidate_changed=new))
    before=tree_digest(full_fields(c));c.b['dx'][-1,-1,-1]=.125
    after=tree_digest(full_fields(c));assert before!=after and after==original(full_fields(c))
    c.b['dx'][-1,-1,-1]=0.;assert tree_digest(full_fields(c))==before
    c.meta[-1]['guidance']=['2']*9
    final=tree_digest(full_fields(c));assert final!=before and final==original(full_fields(c))
    result=dict(cases=records,full_basis_fields=sorted(fields),field_mutations=changes,
        all_full_fields_preserved=True,last_tensor_byte_mutation_rejected=True,last_metadata_record_mutation_rejected=True,
        original_digest=old,synthetic_only=True)
    del fields,c;gc.collect();return result


def costs(cfg,end):
    rows=[]
    for active in cfg['active_states']:
        c=full_basis(cfg['states'],active,cfg['parameters']);original_times=[];candidate_times=[];hashes=[]
        for i in range(cfg['paired_repetitions']):
            order=('original','candidate') if i%2==0 else ('candidate','original');pair={}
            for name in order:
                check(end);fn=original if name=='original' else tree_digest
                t=perf_counter();value=fn(full_fields(c));duration=perf_counter()-t
                pair[name]=dict(seconds=duration,digest=value)
            assert pair['original']['digest']==pair['candidate']['digest']
            original_times.append(pair['original']['seconds']);candidate_times.append(pair['candidate']['seconds'])
            hashes.append(dict(pair=i,order=list(order),**pair))
        check(end);t=perf_counter();fields=full_fields(c);field_seconds=perf_counter()-t
        t=perf_counter();blob=marshal.dumps(fields,2);marshal_seconds=perf_counter()-t
        t=perf_counter();old=hashlib.sha256(PREFIX+blob).hexdigest();original_hash_seconds=perf_counter()-t
        t=perf_counter();h=hashlib.sha256(PREFIX);h.update(blob);new=h.hexdigest();candidate_hash_seconds=perf_counter()-t
        assert old==new==hashes[0]['original']['digest']
        om=median(original_times);cm=median(candidate_times);ratio=cm/om
        rows.append(dict(active_states=active,states=cfg['states'],parameters=cfg['parameters'],pairs=hashes,
            original_median_seconds=om,candidate_median_seconds=cm,ratio=ratio,
            cost_gate_passed=ratio<=cfg['candidate_to_original_median_max'],
            single_component_diagnosis=dict(full_fields_token_seconds=field_seconds,marshal_seconds=marshal_seconds,
                original_prefix_hash_seconds=original_hash_seconds,candidate_chunk_hash_seconds=candidate_hash_seconds,
                serialized_bytes=len(blob),not_a_new_real_subcomponent_measurement=True)))
        del fields,blob,c;gc.collect()
    return rows


def main():
    if OUT.exists():raise FileExistsError('once; no overwrite/resume')
    begin=monotonic();cfg=read(PLAN);end=begin+cfg['primary_seconds'];parent=read(PARENT/'delivery_manifest.json');verify(parent,end)
    assert read(PARENT/'decision.json')['status']=='READ_ONLY_COST_AUDIT_PASSED'
    files=[PLAN,PROTO,PARENT/'delivery_manifest.json',*sorted(Path(__file__).parent.glob('*.py'))]
    entry=dict(bindings={**parent['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=parent['external'],
        stage='SYNTHETIC_PREFLIGHT_ONLY',authorization='2026-10-11用户：继续推进工作',original_digest_not_patched=True)
    write('entry.json',entry)
    try:
        torch.set_num_threads(1)
        tests=controls(end);timing=costs(cfg,end);verify(entry,end);check(end)
        write('primary.json',dict(numerical_digest_equivalence_passed=True,controls=tests,costs=timing,
            cost_benefit=all(r['cost_gate_passed'] for r in timing),seconds=monotonic()-begin,
            python=sys.version,numpy=np.__version__,torch=torch.__version__,
            research_forward_calls=0,research_parameter_points=0,research_solver_calls=0,training_updates=0,
            original_digest_patched=False,synthetic_only=True))
        seal(entry,'primary_manifest.json')
        print(dict(primary_completed=True,cost_benefit=all(r['cost_gate_passed'] for r in timing),ratios=[r['ratio'] for r in timing]),flush=True)
    except BaseException as error:
        write('failure.json',dict(phase='primary',error=repr(error),no_retry=True));raise


if __name__=='__main__':main()
