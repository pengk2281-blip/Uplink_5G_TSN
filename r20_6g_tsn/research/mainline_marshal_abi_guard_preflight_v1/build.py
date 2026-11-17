import subprocess
from time import monotonic
from .common import ROOT,OUT,SOURCES,PYROOT,TOOLS,read,sha
from .generator import generate
from ..mainline_marshal_capacity_preflight_v1 import common as io


def build(cfg,entry,end):
    cache=read(SOURCES/'manifest.json')
    for path,digest in cache['bindings'].items():
        if sha(ROOT/path)!=digest:raise ValueError('official source cache changed')
    records=read(SOURCES/'acquisition.json')['records']
    assert [r['url'] for r in records]==[cfg['source_url'],cfg['license_url']]
    for name in ('marshal.original.c','CPYTHON_LICENSE.txt'):
        with (OUT/name).open('xb') as target:target.write((SOURCES/name).read_bytes())
        assert sha(OUT/name)==sha(SOURCES/name)
    generated,proof=generate((OUT/'marshal.original.c').read_text(encoding='utf-8'),cfg)
    with (OUT/'binding_marshal2.c').open('x',encoding='utf-8',newline='\n') as target:target.write(generated)
    io.write('source_contract.json',proof)
    io.write('source_acquisition.json',dict(records=records,local_cache_copy=True,new_downloads=0))
    source=(OUT/'binding_marshal2.c').relative_to(ROOT).as_posix()
    output=(OUT/'_binding_marshal2.pyd').relative_to(ROOT).as_posix()
    assert source.isascii() and output.isascii()
    command=[str(TOOLS/'bin/gcc.exe'),*[a for prefix in cfg['relative_link_prefixes'] for a in ('-B',prefix)],
        '-shared','-O2','-DNDEBUG','-DMS_WIN64','-fno-fast-math','-ffp-contract=off',
        '-I'+str(PYROOT/'include'),source,'-L'+str(PYROOT/'libs'),'-lpython310','-Wl,--no-insert-timestamp','-o',output]
    io.write('compile_plan.json',dict(arguments=command,added_compiler_defines=['MS_WIN64'],same_compiler_and_libraries=True))
    io.seal(entry,'build_input_manifest.json');io.check(end)
    begin=monotonic();result=subprocess.run(command,cwd=ROOT,capture_output=True,
        timeout=min(cfg['compile_seconds'],max(.1,end-begin)),creationflags=subprocess.CREATE_NO_WINDOW)
    for name,body in [('compiler.out',result.stdout),('compiler.err',result.stderr)]:
        with (OUT/name).open('xb') as target:target.write(body)
    io.write('build.json',dict(passed=result.returncode==0,arguments=command,returncode=result.returncode,
        seconds=monotonic()-begin,library_sha256=sha(OUT/'_binding_marshal2.pyd') if result.returncode==0 else None,
        compiler_attempts=1,global_installation=False))
    if result.returncode:raise RuntimeError('one ABI-guard build failed; no retry')
    io.seal(io.read(OUT/'build_input_manifest.json'),'build_manifest.json')
