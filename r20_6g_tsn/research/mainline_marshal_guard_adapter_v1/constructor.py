"""Replace only full marshal2 serialization, retaining the original SHA prefix."""
from copy import deepcopy
import hashlib
from pathlib import Path
import types
from .common import MARSHAL,sha,read
from ..mainline_marshal_abi_guard_preflight_v1_1.loader import load
from ..mainline_marshal_abi_guard_preflight_v1_1.abi import validate
from ..mainline_zero_guard_adapter_v1.constructor import GuardedConstructor as Parent
from ..mainline_binding_guard_repair_v1_1.constructor import full_fields,ALGORITHM
from ..mainline_behavior_repair_trial_v1.transaction import digest

PREFIX=b'full-binary-tree-sha256-v1\0'


class MarshalConstructor(Parent):
    def __init__(self,*a,**k):
        self.marshal_ready=False;self.marshal_serializations=0
        self.marshal_module=load()
        self.marshal_methods=tuple(getattr(self.marshal_module,n) for n in ('abi','reference','candidate'))
        self.marshal_writer=self.marshal_methods[2]
        path=(MARSHAL/'_binding_marshal2.pyd').resolve();build=read(MARSHAL/'build.json')
        self.marshal_record=dict(library_path=str(path),library_sha256=build['library_sha256'],
            ABI=validate(self.marshal_module),capacity_bytes=134217728,binding_algorithm=ALGORITHM,
            prefix_hex=PREFIX.hex(),complete_root=True,version=2,new_compiler_attempts=0,
            global_marshal_changed=False,source_path=str(Path(__file__).resolve()),source_sha256=sha(Path(__file__)))
        self.marshal_check(full_files=True)
        super().__init__(*a,**k)
        self.plan['marshal_binding']=deepcopy(self.marshal_record);self.plan_hash=digest(self.plan)
        self.marshal_ready=True;self.bound()

    def marshal_check(self,full_files=False):
        module=self.marshal_module;r=self.marshal_record
        for name,method in zip(('abi','reference','candidate'),self.marshal_methods):
            if getattr(module,name,None) is not method or type(method) is not types.BuiltinFunctionType:
                raise ValueError('marshal native function identity changed: '+name)
            if method.__self__ is not module or method.__name__!=name:
                raise ValueError('marshal native method owner/name changed: '+name)
        if self.marshal_writer is not self.marshal_methods[2]:raise ValueError('marshal writer changed')
        if str(Path(module.__file__).resolve())!=r['library_path'] or str(Path(module.__spec__.origin).resolve())!=r['library_path']:
            raise ValueError('marshal runtime origin changed')
        if validate(module)!=r['ABI']:raise ValueError('marshal ABI record changed')
        if r['capacity_bytes']!=134217728 or r['binding_algorithm']!=ALGORITHM or r['prefix_hex']!=PREFIX.hex() or r['version']!=2:
            raise ValueError('marshal fixed contract changed')
        if self.marshal_ready and self.plan['marshal_binding']!=r:raise ValueError('marshal plan/record changed')
        if full_files:
            if sha(Path(r['library_path']))!=r['library_sha256'] or sha(Path(r['source_path']))!=r['source_sha256']:
                raise ValueError('marshal binary/source bytes changed')

    def basis_hash(self):
        self.marshal_check();self.binding_checks['binary']+=1
        def full_binding():
            payload=self.marshal_writer(full_fields(self));self.marshal_serializations+=1
            return hashlib.sha256(PREFIX+payload).hexdigest()
        return self.observer.call('binary_binding',full_binding)

    def bound(self,post_solver=False):
        self.marshal_check();super().bound(post_solver=post_solver)

    def solve(self):
        self.marshal_check(full_files=True)
        try:return super().solve()
        finally:self.marshal_check(full_files=True)

    def describe(self):
        return dict(super().describe(),marshal_binding=deepcopy(self.marshal_record),
            marshal_serializations=self.marshal_serializations)
