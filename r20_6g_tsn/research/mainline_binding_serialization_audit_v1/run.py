import gc
import hashlib
import io
import marshal
import subprocess
import sys
import tracemalloc
from pathlib import Path
from statistics import median
from time import monotonic,perf_counter
import torch
from .common import ROOT,BASE,OUT,PARENT,PLAN,PROTO,read,sha,write,verify,check,seal
from ..mainline_binding_copy_preflight_v1.fixtures import full_basis
from ..mainline_binding_guard_repair_v1_1.constructor import full_fields,tree_digest


def split(fields):
    parts=[b'{'];rows=[]
    for key,value in fields.items():
        t=perf_counter();blob=marshal.dumps((key,value),2);duration=perf_counter()-t
        assert blob[:5]==b'(\x02\x00\x00\x00'
        body=memoryview(blob)[5:];parts.append(body)
        rows.append(dict(field=key,seconds=duration,bytes=len(body),sha256=hashlib.sha256(body).hexdigest()))
    parts.append(b'0');return b''.join(parts),rows


def depth_controls():
    accepted=None
    for depth in (995,996,997,998,999,1000,1001):
        value=0
        for _ in range(depth):value=[value]
        outcomes=[]
        for obj in ({'v':value},value,('v',value)):
            try:marshal.dumps(obj,2);outcomes.append('PASS')
            except ValueError:outcomes.append('ValueError')
        if outcomes[0]=='ValueError' and outcomes[1]=='PASS':accepted=dict(depth=depth,outcomes=outcomes)
        assert outcomes[0]==outcomes[2]
    assert accepted is not None
    cases=[{'a':[0.,-0.,float('inf')],'b':(2**100,'研究')},{'b':2,'a':1},
        {'x':[['same']]*2}, {'x':[['same'],['same']]}]
    records=[]
    for value in cases:
        whole=marshal.dumps(value,2);body,_=split(value);assert body==whole
        records.append(dict(sha256=hashlib.sha256(whole).hexdigest(),bytes=len(whole)))
    class Sink:
        def __init__(self):self.writes=[]
        def write(self,value):self.writes.append(value);return len(value)
    target=Sink();value={'x':b'full-write'*1000};marshal.dump(value,target,2)
    assert len(target.writes)==1 and target.writes[0]==marshal.dumps(value,2)
    return dict(depth_counterexample=accepted,tuple_wrapper_root_depth_preserved=True,
        byte_reconstruction_cases=records,dump_actual_writes=len(target.writes),dump_bytes_match=True)


def main():
    if OUT.exists():raise FileExistsError('once; no overwrite/resume')
    begin=monotonic();cfg=read(PLAN);end=begin+cfg['primary_seconds'];parent=read(PARENT/'delivery_manifest.json');verify(parent,end)
    assert read(PARENT/'decision.json')['status']=='EXACT_DIGEST_EQUIVALENT_COST_NO_GO'
    files=[PLAN,PROTO,PARENT/'delivery_manifest.json',*sorted(Path(__file__).parent.glob('*.py'))]
    entry=dict(bindings={**parent['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=parent['external'],
        stage='SYNTHETIC_SERIALIZATION_DIAGNOSIS',authorization='2026-10-11用户：继续',original_function_not_patched=True)
    write('entry.json',entry)
    try:
        torch.set_num_threads(1);controls=depth_controls();children=[]
        for kind in ('original','chunked'):
            check(end);result=subprocess.run([sys.executable,'-m','r20_6g_tsn.research.mainline_binding_serialization_audit_v1.hook_probe',kind],
                cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=cfg['hook_child_seconds'],check=True)
            children.append(__import__('json').loads(result.stdout))
        assert len(children[0]['audit_events'])==1 and len(children[1]['audit_events'])==2
        assert children[0]['digest']!=children[1]['digest']
        controls['isolated_audit_probes']=children
        rows=[]
        for active in cfg['active_states']:
            c=full_basis(cfg['states'],active,cfg['parameters']);fields=full_fields(c);rounds=[]
            original_hash=tree_digest(fields)
            for i in range(cfg['repetitions']):
                check(end);order=('whole','split') if i%2==0 else ('split','whole');pair={}
                for kind in order:
                    if kind=='whole':
                        t=perf_counter();whole=marshal.dumps(fields,2);seconds=perf_counter()-t
                        pair['whole_seconds']=seconds
                    else:
                        part,segments=split(fields);pair['fields']=segments
                assert part==whole
                assert hashlib.sha256(b'full-binary-tree-sha256-v1\0'+whole).hexdigest()==original_hash
                pair.update(round=i,order=list(order),whole_bytes=len(whole),whole_sha256=hashlib.sha256(whole).hexdigest(),
                    split_encoding_seconds=sum(r['seconds'] for r in segments),byte_equality=True)
                rounds.append(pair);del whole,part
            check(end);tracemalloc.start();blob=marshal.dumps(fields,2);current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
            assert hashlib.sha256(b'full-binary-tree-sha256-v1\0'+blob).hexdigest()==original_hash
            memory=dict(output_bytes=len(blob),traced_current_bytes=current,traced_peak_bytes=peak,
                traced_excess_over_output_bytes=peak-len(blob),inputs_built_before_trace=True,performance_not_measured_under_trace=True,
                not_process_RSS_or_all_native_allocations=True)
            rows.append(dict(active_states=active,rounds=rounds,memory=memory,original_digest=original_hash,
                whole_median_seconds=median(r['whole_seconds'] for r in rounds),
                field_median_seconds={k:median(next(v['seconds'] for v in r['fields'] if v['field']==k) for r in rounds) for k in fields},
                field_bytes={v['field']:v['bytes'] for v in rounds[-1]['fields']}))
            del blob,fields,c;gc.collect()
        verify(entry,end);check(end)
        write('primary.json',dict(controls=controls,costs=rows,seconds=monotonic()-begin,
            source=dict(url='https://github.com/python/cpython/blob/v3.10.20/Python/marshal.c',
                corresponding_upstream_not_installed_binary_identity=True,
                locations=['w_reserve lines 97-129','PyMarshal_WriteObjectToString lines 1492-1528','marshal_dump_impl lines 1547-1560']),
            Python=sys.version,python_chunked_replacement_rejected=True,new_research_solver_calls=0,new_research_forward_calls=0,
            original_function_not_patched=True))
        seal(entry,'primary_manifest.json')
        print(dict(primary_completed=True,chunked_snapshot_counterexample=True,whole_medians=[r['whole_median_seconds'] for r in rows]),flush=True)
    except BaseException as error:
        if tracemalloc.is_tracing():tracemalloc.stop()
        write('failure.json',dict(phase='primary',error=repr(error),no_retry=True));raise


if __name__=='__main__':main()
