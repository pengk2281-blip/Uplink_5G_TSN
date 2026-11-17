from .common import ROOT,OLD,OUT,read,sha
from ..mainline_marshal_capacity_preflight_v1 import common as io


def build(cfg,entry,end):
    record=read(OLD/'build.json');assert record['passed'] and sha(OLD/'_binding_marshal2.pyd')==record['library_sha256']
    names=['marshal.original.c','CPYTHON_LICENSE.txt','binding_marshal2.c','source_contract.json','source_acquisition.json',
        'compile_plan.json','compiler.out','compiler.err','_binding_marshal2.pyd']
    copied=[]
    for name in names:
        io.check(end)
        with (OUT/name).open('xb') as target:target.write((OLD/name).read_bytes())
        assert sha(OUT/name)==sha(OLD/name);copied.append(dict(name=name,sha256=sha(OUT/name)))
    io.write('build_reuse.json',dict(passed=True,source_build=(OLD/'build.json').relative_to(ROOT).as_posix(),
        files=copied,new_compiler_attempts=0,inherited_compiler_attempts=1,binary_identical=True))
    io.write('build.json',dict(record,inherited_build=True,source_build=(OLD/'build.json').relative_to(ROOT).as_posix(),new_compiler_attempts=0))
    io.seal(entry,'build_input_manifest.json');io.seal(read(OUT/'build_input_manifest.json'),'build_manifest.json')
