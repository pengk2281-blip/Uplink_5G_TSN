import gc
import hashlib
import marshal
import struct
import subprocess
import sys
import tracemalloc
from pathlib import Path
from statistics import median
from time import monotonic,perf_counter
import numpy as np
import torch
from .common import ROOT,OUT,PARENT,PLAN,PROTO,PYROOT,read,sha,write,verify,check,seal
from .build import build
from .loader import load
from ..mainline_binding_copy_preflight_v1.fixtures import full_basis
from ..mainline_binding_guard_repair_v1_1.constructor import full_fields,token

PREFIX=b'full-binary-tree-sha256-v1\0'


def inputs():
    values=[('none',None),('bool',True),('small_integers',[0,-1,2**31-1,-2**31]),
        ('long_integers',[2**31,-2**31-1,2**155,-2**180]),('signed_zero',[0.,-0.]),
        ('nonfinite',[float('inf'),float('-inf'),float('nan')]),('complex',complex(-0.,3.5)),
        ('unicode','研究\x00\ud800'),('bytes',bytes(range(256))),('tuple',(1,False,2.5)),
        ('ordered_dict',{'b':2,'a':1}),('same_shared',[['x']]*2),('same_unshared',[['x'],['x']]),
        ('set',{1,2,3}),('frozenset',frozenset(('a','b'))),('code',compile('x=1\ny=x+2','synthetic-only','exec')),
        ('bytearray',bytearray(b'full-buffer')),('memoryview',memoryview(b'full-buffer')),
        ('nan_payload',struct.unpack('<d',bytes.fromhex('010000000000f87f'))[0]),
        ('unsupported',object())]
    a=np.arange(60,dtype=np.float64).reshape(3,4,5)
    values.extend([('numpy_token',token(a[:,::2,::-1])),('torch_token',token(torch.from_numpy(a).transpose(0,2))),
        ('plain_token_spoof',token(token(torch.from_numpy(a))))])
    cycle=[];cycle.append(cycle);values.append(('cycle',cycle))
    for depth in (998,999,1000):
        value=0
        for _ in range(depth):value=[value]
        values.append(('depth_'+str(depth),{'v':value}))
    return values


def evaluate(fn,value):
    try:
        body=fn(value);return dict(status='PASS',length=len(body),sha256=hashlib.sha256(body).hexdigest()),body
    except (ValueError,TypeError,BufferError) as error:
        return dict(status='REJECT',error_class=type(error).__name__,error_message=str(error)),None


def controls(native,cfg,end):
    functions={'builtin':lambda v:marshal.dumps(v,2),'reference':native.reference,'candidate':native.candidate};rows=[]
    for name,value in inputs():
        check(end);result={};bodies=[]
        for kind,fn in functions.items():
            record,body=evaluate(fn,value);result[kind]=record;bodies.append(body)
        assert result['builtin']==result['reference']==result['candidate'],name
        assert bodies[0]==bodies[1]==bodies[2],name
        rows.append(dict(name=name,results=result))
    c=full_basis(cfg['states'],1636,cfg['parameters']);fields=full_fields(c);base=hashlib.sha256(PREFIX+marshal.dumps(fields,2)).hexdigest();changes=[]
    for key in fields:
        check(end);changed=dict(fields);changed[key]=('MUTATION',fields[key]);out=[]
        for fn in functions.values():out.append(hashlib.sha256(PREFIX+fn(changed)).hexdigest())
        assert out[0]==out[1]==out[2]!=base;changes.append(dict(field=key,digests=out))
    c.b['dx'][-1,-1,-1]=.125
    changed=full_fields(c);a=marshal.dumps(changed,2)
    assert native.reference(changed)==native.candidate(changed)==a and hashlib.sha256(PREFIX+a).hexdigest()!=base
    c.b['dx'][-1,-1,-1]=0.;c.meta[-1]['guidance']=['9']*9
    changed=full_fields(c);a=marshal.dumps(changed,2)
    assert native.reference(changed)==native.candidate(changed)==a and hashlib.sha256(PREFIX+a).hexdigest()!=base
    children=[]
    for behavior in ('mutate','raise'):
        group=[]
        for mode in functions:
            check(end);result=subprocess.run([sys.executable,'-m','r20_6g_tsn.research.mainline_marshal_capacity_preflight_v1.hook_probe',mode,behavior],
                cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=cfg['hook_child_seconds'],check=True,
                creationflags=subprocess.CREATE_NO_WINDOW)
            group.append(__import__('json').loads(result.stdout))
        assert group[0]['events']==group[1]['events']==group[2]['events']==[dict(root_identity=True,root_type='dict',version=2)]
        assert group[0]['result']==group[1]['result']==group[2]['result']
        assert group[0]['data_after']==group[1]['data_after']==group[2]['data_after'];children.extend(group)
    del a,changed,fields,c;gc.collect()
    return dict(cases=rows,full_field_mutations=changes,last_tensor_and_metadata_change_preserved=True,
        isolated_hooks=children,three_paths_byte_equality=True)


def costs(native,cfg,end):
    functions={'builtin':lambda v:marshal.dumps(v,2),'reference':native.reference,'candidate':native.candidate};rows=[]
    labels=list(functions)
    for active in cfg['active_states']:
        c=full_basis(cfg['states'],active,cfg['parameters']);rounds=[]
        for i in range(cfg['repetitions']):
            order=labels[i%3:]+labels[:i%3];records={}
            for kind in order:
                check(end);t=perf_counter();result=hashlib.sha256(PREFIX+functions[kind](full_fields(c))).hexdigest();seconds=perf_counter()-t
                records[kind]=dict(seconds=seconds,digest=result)
            assert len({v['digest'] for v in records.values()})==1
            rounds.append(dict(round=i,order=order,records=records))
        fields=full_fields(c);memory=[]
        for kind,fn in functions.items():
            check(end);tracemalloc.start();body=fn(fields);current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
            memory.append(dict(mode=kind,output_bytes=len(body),traced_current_bytes=current,traced_peak_bytes=peak,
                output_sha256=hashlib.sha256(body).hexdigest(),not_RSS_or_all_native_allocations=True));del body
        medians={kind:median(r['records'][kind]['seconds'] for r in rounds) for kind in functions}
        ratios={kind:medians['candidate']/medians[kind] for kind in ('builtin','reference')}
        passed=all(v<=cfg['candidate_to_baseline_median_max'] for v in ratios.values())
        rows.append(dict(active_states=active,rounds=rounds,medians=medians,ratios=ratios,cost_gate_passed=passed,memory=memory))
        del fields,c;gc.collect()
    return rows


def main():
    if OUT.exists():raise FileExistsError('once; no overwrite/resume')
    begin=monotonic();cfg=read(PLAN);end=begin+cfg['primary_seconds'];parent=read(PARENT/'delivery_manifest.json');verify(parent,end)
    assert read(PARENT/'decision.json')['capacity_candidate_eligible']
    files=[PLAN,PROTO,PARENT/'delivery_manifest.json',*sorted(Path(__file__).parent.glob('*.py'))]
    dependencies=[*sorted((PYROOT/'include').rglob('*.h')),PYROOT/'libs/python310.lib',PYROOT/'python310.dll',Path(sys.executable)]
    entry=dict(bindings={**parent['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        external={**parent['external'],**{str(p):sha(p) for p in dependencies}},
        stage='SYNTHETIC_NATIVE_CAPACITY_PREFLIGHT',authorization='2026-10-11用户：继续',original_digest_not_patched=True)
    write('entry.json',entry)
    try:
        build(cfg,entry,end);native=load();torch.set_num_threads(1)
        tests=controls(native,cfg,end);timing=costs(native,cfg,end);verify(read(OUT/'build_manifest.json'),end);check(end)
        write('primary.json',dict(controls=tests,costs=timing,cost_benefit=all(r['cost_gate_passed'] for r in timing),
            seconds=monotonic()-begin,original_digest_unchanged=True,Python=sys.version,
            research_forward_calls=0,research_parameter_points=0,research_solver_calls=0,training_updates=0))
        seal(read(OUT/'build_manifest.json'),'primary_manifest.json')
        print(dict(primary_completed=True,cost_benefit=all(r['cost_gate_passed'] for r in timing),ratios=[r['ratios'] for r in timing]),flush=True)
    except BaseException as error:
        if tracemalloc.is_tracing():tracemalloc.stop()
        write('failure.json',dict(phase='primary',error=repr(error),no_retry=True));raise


if __name__=='__main__':main()
