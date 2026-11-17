"""Local source copy; original generator, compiler and capacity are unchanged."""
import subprocess
from time import monotonic
from .common import ROOT,OUT,SOURCES,PYROOT,TOOLS,read,sha
from ..mainline_marshal_capacity_preflight_v1 import common as io
from ..mainline_marshal_capacity_preflight_v1.build import generate


def build(cfg,entry,end):
    cache=read(SOURCES/'manifest.json')
    for path,digest in cache['bindings'].items():
        if sha(ROOT/path)!=digest:raise ValueError('official source cache changed')
    records=read(SOURCES/'acquisition.json')['records']
    assert [r['url'] for r in records]==[cfg['source_url'],cfg['license_url']]
    for name in ('marshal.original.c','CPYTHON_LICENSE.txt'):
        with (OUT/name).open('xb') as target:target.write((SOURCES/name).read_bytes())
        assert sha(OUT/name)==sha(SOURCES/name)
    raw=(OUT/'marshal.original.c').read_text(encoding='utf-8');generated,proof=generate(raw,cfg)
    with (OUT/'binding_marshal2.c').open('x',encoding='utf-8',newline='\n') as f:f.write(generated)
    io.write('source_contract.json',proof)
    io.write('source_acquisition.json',dict(records=records,local_cache_copy=True,new_downloads=0,old_failure_preserved=True))
    io.seal(entry,'build_input_manifest.json');io.check(end)
    command=[str(TOOLS/'bin/gcc.exe'),'-shared','-O2','-DNDEBUG','-fno-fast-math','-ffp-contract=off',
        '-I'+str(PYROOT/'include'),str(OUT/'binding_marshal2.c'),'-L'+str(PYROOT/'libs'),'-lpython310',
        '-Wl,--no-insert-timestamp','-o',str(OUT/'_binding_marshal2.pyd')]
    begin=monotonic();result=subprocess.run(command,cwd=ROOT,capture_output=True,
        timeout=min(cfg['compile_seconds'],max(.1,end-begin)),creationflags=subprocess.CREATE_NO_WINDOW)
    with (OUT/'compiler.out').open('xb') as f:f.write(result.stdout)
    with (OUT/'compiler.err').open('xb') as f:f.write(result.stderr)
    io.write('build.json',dict(passed=result.returncode==0,arguments=command,returncode=result.returncode,
        seconds=monotonic()-begin,library_sha256=sha(OUT/'_binding_marshal2.pyd') if result.returncode==0 else None,
        compiler_attempts=1,global_installation=False))
    if result.returncode:raise RuntimeError('one recovered native build failed; no retry')
    io.seal(io.read(OUT/'build_input_manifest.json'),'build_manifest.json')
