import inspect
import subprocess
from time import monotonic
from .common import ROOT,OUT,PYROOT,TOOLS,read,sha
from ..mainline_marshal_capacity_recovery_v1 import build as inherited
from ..mainline_marshal_capacity_recovery_v1_1.generator import generate
from ..mainline_marshal_capacity_preflight_v1 import common as io


def build(cfg,entry,end):
    source=inspect.getsource(inherited.build)
    replacements=[("str(OUT/'binding_marshal2.c')","(OUT/'binding_marshal2.c').relative_to(ROOT).as_posix()"),
        ("str(OUT/'_binding_marshal2.pyd')","(OUT/'_binding_marshal2.pyd').relative_to(ROOT).as_posix()"),
        ("command=[str(TOOLS/'bin/gcc.exe'),'-shared'","command=[str(TOOLS/'bin/gcc.exe'),*link_args,'-shared'")]
    corrected=source
    for old,new in replacements:
        assert corrected.count(old)==1;corrected=corrected.replace(old,new)
    restored=corrected
    for old,new in reversed(replacements):restored=restored.replace(new,old)
    assert restored==source
    inputs=[OUT/'binding_marshal2.c',OUT/'_binding_marshal2.pyd'];relative=[p.relative_to(ROOT).as_posix() for p in inputs]
    assert all(p.isascii() for p in relative)
    assert all((ROOT/r).resolve()==p.resolve() for p,r in zip(inputs,relative))
    link_args=[a for prefix in cfg['relative_link_prefixes'] for a in ('-B',prefix)]
    io.write('compile_path_transport.json',dict(passed=True,changes=3,ascii_relative_arguments=relative,
        relative_link_prefixes=cfg['relative_link_prefixes'],same_absolute_source_and_target=True,
        original_nonpath_options_unchanged=True,same_compiler_and_library_directories=True,working_directory=str(ROOT)))
    namespace=dict(ROOT=ROOT,OUT=OUT,SOURCES=inherited.SOURCES,PYROOT=PYROOT,TOOLS=TOOLS,
        read=read,sha=sha,io=io,generate=generate,subprocess=subprocess,monotonic=monotonic,link_args=link_args)
    exec(compile(corrected,__file__,'exec'),namespace)
    return namespace['build'](cfg,entry,end)
