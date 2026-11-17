import json
from pathlib import Path
from time import monotonic
from .common import ROOT,OLD,CLOSED,PLAN,PROTO,read,sha,settings
from ..mainline_marshal_capacity_preflight_v1 import common as io


def main():
    settings();end=monotonic()+300
    if CLOSED.exists():raise FileExistsError('one closure only')
    manifest=read(OLD/'build_input_manifest.json');io.verify(manifest,end)
    assert not (OLD/'_binding_marshal2.pyd').exists() and not (OLD/'primary.json').exists()
    build=read(OLD/'build.json');error=(OLD/'compiler.err').read_bytes()
    assert not build['passed'] and build['returncode']==1 and build['compiler_attempts']==1
    assert b'cannot open output file' in error and b'No such file or directory' in error
    assert read(OLD/'failure.json')==dict(phase='primary',error="RuntimeError('one recovered native build failed; no retry')",no_retry=True)
    assert (OLD/'binding_marshal2.c').is_file()
    files=[*OLD.iterdir(),PLAN,PROTO,*Path(__file__).parent.glob('*.py')]
    bindings={**manifest['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}}
    CLOSED.mkdir()
    def write(name,value):
        with (CLOSED/name).open('x',encoding='utf-8') as f:
            json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    write('decision.json',dict(status='STOPPED_UNICODE_LINK_PATH_CLOSED',capacity_candidate_eligible=True,
        compiler_attempts=1,numerical_calls=0,scientific_cost_verdict='NOT_EVALUATED',old_files_preserved=True))
    with (CLOSED/'RESULTS.md').open('x',encoding='utf-8') as f:
        f.write('# 链接路径失败范围收尾\n\n源码生成和原增长函数校验已完成，一次编译在ld打开含中文绝对输出路径时失败。无pyd或主结果，loader/数值/计时均0；容量收益未评价。旧源码、错误及凭证原地保留。下一独立登记只把C输入和pyd输出参数改为项目内ASCII相对路径，选项、算法、容量、预算和门槛不变。\n')
    bindings.update({p.relative_to(ROOT).as_posix():sha(p) for p in CLOSED.iterdir()})
    write('delivery_manifest.json',dict(bindings=bindings,external=manifest['external'],navigation_excluded='CURRENT_DELIVERY.md'))
    print(dict(link_failure_closed=True,numerical_calls=0,cost_verdict='NOT_EVALUATED'),flush=True)


if __name__=='__main__':main()
