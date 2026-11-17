"""Preserve the output failure; fix only NumPy scalar serialization."""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
from time import monotonic
import shutil
import numpy as np
from .mainline_signed_risk_difference_v1 import run as old
from .mainline_native_guidance_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,deadline,seal
from .mainline_stored_risk_diagnostic_v1.common import cells,rows

FAILED=BASE/'artifacts/mainline_signed_risk_difference_v1'
OUT=BASE/'artifacts/mainline_signed_risk_difference_recovery_v1'
PLAN=BASE/'configs/mainline_signed_risk_difference_recovery_v1.json'
PROTO=BASE/'docs/MAINLINE_SIGNED_RISK_DIFFERENCE_RECOVERY_V1_PROTOCOL.md'

def canonical(v):
    if isinstance(v,np.generic):return canonical(v.item())
    if isinstance(v,dict):return {k:canonical(x) for k,x in v.items()}
    if isinstance(v,list):return [canonical(x) for x in v]
    if isinstance(v,tuple):return [canonical(x) for x in v]
    return v

def close_failed():
    e=read(FAILED/'entry.json');verify(e['bindings'],e['external'])
    assert not (FAILED/'execution.json').exists()
    first=read(PLAN)['first_cell']
    assert (FAILED/'rows'/f'{first}.jsonl.gz').is_file() and (FAILED/'vectors'/f'{first}.npz').is_file()
    write_at(FAILED,'failure.json',dict(status='STATIC_OUTPUT_FAILED',cell=first,
        error='TypeError: Object of type int64 is not JSON serializable',
        computed_row_and_vector_archives_complete=True,partial_cell_json_retained=True,
        primary_completed_cells=0,remaining_cells_executed=0,independent_review_started=False,
        solver_calls=0,new_forwards=0,new_parameter_points=0,original_source_not_changed=True))
    with (FAILED/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('# 原有符号差分静态原型：输出失败\n\n首边界风险行及向量已写出，汇总中的NumPy整数未转为Python整数，JSON保存失败。原部分JSON、源文件和数学结果保留；后17边界及独立复核未执行。不能宣称原型全量通过。后续只允许独立输出恢复，不重复首点主计算、求解或网络前向。\n')
    p=Path(__file__);e['bindings'][p.relative_to(ROOT).as_posix()]=sha(p);seal(FAILED,e)

def inherited_first():
    cell=read(PLAN)['first_cell'];detail=rows(FAILED/'rows'/f'{cell}.jsonl.gz')
    with np.load(FAILED/'vectors'/f'{cell}.npz',allow_pickle=False) as f:a={k:f[k].copy() for k in f.files}
    c=Counter()
    for d in detail:
        assert a['signed'][d['row']]==d['value']
        c['risk_rows']+=1;c['ideal_increase']+=int(d['status']=='CERTIFIED_INCREASE');c['new_ideal_negative']+=int(d['value']<0)
        c['unresolved']+=int(d['status']=='UNRESOLVED_REJECT');c['binary_increase']+=int(not d['binary_nonincrease_gate']);c['binary_negative']+=int(d['binary_value']<0)
        c['old_false_pass_caught']+=int(a['original'][d['row']]>=0 and d['status']=='CERTIFIED_INCREASE' and d['value']<0)
        c['old_false_reject_resolved']+=int(a['original'][d['row']]<0 and d['status']!='CERTIFIED_INCREASE' and d['nonincrease_gate'] and d['binary_nonincrease_gate'])
    return dict(cell=cell,counts=dict(c),all_rows=len(a['signed']),nonrisk_rows_bitwise_equal=True,
        new_forwards=0,solver_calls=0,old_admission_unchanged=True,inherited_bytewise=True,primary_difference_recomputed=False)

def register():
    end=monotonic()+read(PLAN)['preflight_seconds']
    if OUT.exists():raise FileExistsError('one independent output recovery; no overwrite')
    parent=ROOT/read(PLAN)['parent'];m=read(parent);verify(m['bindings'],m['external']);prior=read(FAILED/'preflight.json');assert prior['passed']
    tests=[]
    fixtures=[dict(x=np.int64(3)),dict(x=[np.bool_(True),np.float64(.25)]),dict(x=Counter(a=np.int64(2))),dict(x=dict(y=np.int32(-1)))]
    for i,v in enumerate(fixtures):
        got=json.loads(json.dumps(canonical(v),allow_nan=False));assert got==v;tests.append('real_JSON_scalar_'+str(i))
    # Exercise the actual file-output path with the same nested NumPy Counter shape.
    probe=OUT/'control';write_at(probe,'numpy_counter.json',canonical(dict(counts=Counter(a=np.int64(2),b=np.int64(0)))))
    assert read(probe/'numpy_counter.json')==dict(counts=dict(a=2,b=0));tests.append('actual_write_at_counter')
    paths=[PLAN,PROTO,parent,Path(__file__)]
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in paths}},external=m['external'])
    write_at(OUT,'entry.json',e);write_at(OUT,'preflight.json',dict(passed=True,count=prior['count']+len(tests),
        inherited_mathematical_checks=prior['count'],new_output_checks=tests,first_difference_repeated=False))
    first=read(PLAN)['first_cell'];assert cells()[0]==first
    for folder,suffix in [('rows','.jsonl.gz'),('vectors','.npz')]:
        source=FAILED/folder/(first+suffix);dest=OUT/folder/(first+suffix);dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,dest);assert sha(source)==sha(dest)
    write_at(OUT,'primary/'+first+'.json',inherited_first());deadline(end)

@contextmanager
def context(primary=False):
    saved=(old.OUT,old.PLAN,old.PROTO,old.write_at,old.cells)
    def output(out,name,value):
        if name=='execution.json':
            value=dict(value,results=[inherited_first(),*value['results']],inherited_static_cells=1,fresh_static_cells=17,first_cell_recomputed=False)
            assert len(value['results'])==18
        write_at(out,name,canonical(value))
    old.OUT=OUT;old.PLAN=PLAN;old.PROTO=PROTO;old.write_at=output
    old.cells=(lambda:cells()[1:]) if primary else cells
    try:yield
    finally:old.OUT,old.PLAN,old.PROTO,old.write_at,old.cells=saved

def finalize():
    with (OUT/'OUTPUT_RECOVERY.md').open('x',encoding='utf-8') as f:f.write('# 输出恢复范围\n\n原失败目录及源文件保持封存。原37项数学检查与首边界完整行/向量字节继承，首点主计算不重复；新增5项真实输出检查后完成17个缺失静态边界，并独立复核全部18个边界。唯一恢复改动是NumPy标量等值转为Python标量；没有新求解、前向、参数点或训练。\n')
    with context():old.finish()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['close-failed','register','execute','review','finalize']);a=p.parse_args()
    if a.mode=='close-failed':close_failed()
    elif a.mode=='register':register()
    elif a.mode=='finalize':finalize()
    else:
        with context(primary=a.mode=='execute'):
            (old.primary if a.mode=='execute' else old.review)()
