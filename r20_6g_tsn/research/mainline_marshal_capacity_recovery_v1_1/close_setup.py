import json
from pathlib import Path
from time import monotonic
from .common import ROOT,OLD,CLOSED,PLAN,PROTO,read,sha,settings,io


def main():
    settings();end=monotonic()+300
    if CLOSED.exists():raise FileExistsError('one closure only')
    entry=read(OLD/'entry.json');io.verify(entry,end)
    assert set(p.name for p in OLD.iterdir())=={'entry.json','failure.json','marshal.original.c','CPYTHON_LICENSE.txt'}
    assert read(OLD/'failure.json')==dict(phase='primary',error="ValueError('substring not found')",no_retry=True)
    files=[*OLD.iterdir(),PLAN,PROTO,*Path(__file__).parent.glob('*.py')]
    bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}}
    CLOSED.mkdir()
    def write(name,value):
        with (CLOSED/name).open('x',encoding='utf-8') as f:
            json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    write('decision.json',dict(status='STOPPED_GENERATOR_ANCHOR_CLOSED',capacity_candidate_eligible=True,
        scientific_cost_verdict='NOT_EVALUATED',compiler_attempts=0,numerical_calls=0,old_files_preserved=True,
        failure_cause='w_reserve source anchor omits Py_ssize_t needed',training_permission=False))
    with (CLOSED/'RESULTS.md').open('x',encoding='utf-8') as f:
        f.write('# 源码生成失败范围收尾\n\n实际源签名有第二个参数，生成器定位字符串漏写。只产生两份输入源、entry和failure，编译/数值/性能均0；不能判定容量候选成本No-Go。旧代码及失败原地保持。下一独立登记只修正定位字符串，容量、预算、覆盖和成本门槛不改。\n')
    bindings.update({p.relative_to(ROOT).as_posix():sha(p) for p in CLOSED.iterdir()})
    write('delivery_manifest.json',dict(bindings=bindings,external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))
    print(dict(generator_failure_closed=True,compiler_attempts=0,cost_verdict='NOT_EVALUATED'),flush=True)


if __name__=='__main__':main()
