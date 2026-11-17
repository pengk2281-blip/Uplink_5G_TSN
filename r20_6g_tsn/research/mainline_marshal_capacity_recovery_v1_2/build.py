import inspect
import subprocess
from time import monotonic
from .common import ROOT,OUT,PYROOT,TOOLS,read,sha
from ..mainline_marshal_capacity_recovery_v1 import build as inherited
from ..mainline_marshal_capacity_recovery_v1_1.generator import generate
from ..mainline_marshal_capacity_preflight_v1 import common as io


def build(cfg,entry,end):
    source=inspect.getsource(inherited.build)
    old_c="str(OUT/'binding_marshal2.c')";old_pyd="str(OUT/'_binding_marshal2.pyd')"
    new_c="(OUT/'binding_marshal2.c').relative_to(ROOT).as_posix()"
    new_pyd="(OUT/'_binding_marshal2.pyd').relative_to(ROOT).as_posix()"
    assert source.count(old_c)==source.count(old_pyd)==1
    corrected=source.replace(old_c,new_c).replace(old_pyd,new_pyd)
    assert corrected.replace(new_c,old_c).replace(new_pyd,old_pyd)==source
    inputs=[OUT/'binding_marshal2.c',OUT/'_binding_marshal2.pyd']
    relative=[p.relative_to(ROOT).as_posix() for p in inputs]
    assert all(p.isascii() for p in relative)
    assert all((ROOT/r).resolve()==p.resolve() for p,r in zip(inputs,relative))
    io.write('compile_path_transport.json',dict(passed=True,changes=2,ascii_relative_arguments=relative,
        same_absolute_source_and_target=True,options_unchanged=True,working_directory=str(ROOT)))
    namespace=dict(ROOT=ROOT,OUT=OUT,SOURCES=inherited.SOURCES,PYROOT=PYROOT,TOOLS=TOOLS,
        read=read,sha=sha,io=io,generate=generate,subprocess=subprocess,monotonic=monotonic)
    exec(compile(corrected,__file__,'exec'),namespace)
    return namespace['build'](cfg,entry,end)
