from contextlib import contextmanager
from unittest.mock import patch
from .common import *
from .constructor import NativeConstructor
from ..mainline_constraint_representation_adapter_v1 import bridge as source
source_context=source.worker_context

def admission(out,cell,entry,synthetic_only):
    if cell not in cells():raise ValueError('outside original registered cells')
    if synthetic_only:
        Path(out).resolve().relative_to(PREP.resolve())
        if entry.get('stage')!='SYNTHETIC_PREFLIGHT_ONLY':raise PermissionError('synthetic stage required')
        return
    if Path(out).resolve()!=RUN.resolve() or read(RUN/'entry.json')!=entry:raise PermissionError('separate registration required')
    if not entry.get('direct_user_authorization','').strip():raise PermissionError('direct authorization required')
    if entry['scientific_settings']!=settings():raise ValueError('scientific settings changed')
    if entry['native_preflight_hash']!=sha(PREP/'delivery_manifest.json'):raise ValueError('preflight binding changed')
    if read(PREP/'decision.json')['status']!='NATIVE_GUIDANCE_ADAPTER_PREFLIGHT_PASSED':raise PermissionError('preflight not passed')
    verify(entry['bindings'],entry['external'])

@contextmanager
def worker_context(out,cell,entry,synthetic_only=False):
    with patch.object(source,'admission',admission),patch.object(source,'RepresentationConstructor',NativeConstructor):
        with source_context(out,cell,entry,synthetic_only=synthetic_only) as holder:
            yield holder
            if holder:
                obj=holder['constructor']
                write_at(out,'binding/'+cell+'.json',dict(checks=obj.binding_checks,
                    algorithm=obj.plan['binding']['binding_algorithm'],legacy_source_basis=obj.legacy_source_binding,
                    source_basis=obj.source_binding,normal_return=True,no_fingerprint_result_cache=True))
                write_at(out,'native/'+cell+'.json',dict(**obj.native_record,
                    compiled_calls=obj.native.calls-obj.native_calls_before,normal_return=True))
