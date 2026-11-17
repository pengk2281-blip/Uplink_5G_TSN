import json
from pathlib import Path
from time import monotonic
from .common import ROOT,OLD,CLOSED,PLAN,PROTO,LINK_PLAN,read,sha,settings
from ..mainline_marshal_capacity_preflight_v1 import common as io


def main():
    settings();end=monotonic()+300
    if CLOSED.exists():raise FileExistsError('one closure only')
    manifest=read(OLD/'build_input_manifest.json');io.verify(manifest,end)
    assert not (OLD/'_binding_marshal2.pyd').exists() and not (OLD/'primary.json').exists()
    build=read(OLD/'build.json');error=(OLD/'compiler.err').read_bytes()
    assert not build['passed'] and build['returncode']==1 and build['compiler_attempts']==1
    assert b'cannot find' in error and b'dllcrt2.o' in error and b'crtbegin.o' in error
    assert read(OLD/'failure.json')==dict(phase='primary',error="RuntimeError('one recovered native build failed; no retry')",no_retry=True)
    files=[*OLD.iterdir(),PLAN,PROTO,LINK_PLAN,*Path(__file__).parent.glob('*.py')]
    bindings={**manifest['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}}
    CLOSED.mkdir()
    def write(name,value):
        with (CLOSED/name).open('x',encoding='utf-8') as f:
            json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    write('decision.json',dict(status='STOPPED_UNICODE_TOOLCHAIN_SEARCH_CLOSED',capacity_candidate_eligible=True,
        compiler_attempts=1,numerical_calls=0,scientific_cost_verdict='NOT_EVALUATED',old_files_preserved=True))
    with (CLOSED/'RESULTS.md').open('x',encoding='utf-8') as f:
        f.write('# 工具链库搜索失败范围收尾\n\nC输入/输出相对路径已正确传递，但链接器仍按错误编码的gcc绝对目录搜索启动对象及mingw库。一次编译失败，无pyd，loader/数值/计时0；容量收益未评价。旧失败保留。下一独立登记沿用项目已封存的三个相对-B路径，同工具链与同库目录，不改变计算或成本门槛。\n')
    bindings.update({p.relative_to(ROOT).as_posix():sha(p) for p in CLOSED.iterdir()})
    write('delivery_manifest.json',dict(bindings=bindings,external=manifest['external'],navigation_excluded='CURRENT_DELIVERY.md'))
    print(dict(toolchain_path_failure_closed=True,numerical_calls=0,cost_verdict='NOT_EVALUATED'),flush=True)


if __name__=='__main__':main()
