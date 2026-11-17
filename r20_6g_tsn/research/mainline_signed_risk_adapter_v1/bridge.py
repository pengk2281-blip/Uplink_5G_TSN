from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from .common import *
from .constructor import SignedConstructor
from ..mainline_constraint_representation_adapter_v1 import bridge as original

def admission(out,cell,entry,synthetic_only):
    if cell not in cells():raise ValueError('outside frozen18 cells')
    if synthetic_only:
        Path(out).resolve().relative_to(OUT.resolve())
        if entry.get('stage')!='SYNTHETIC_PREFLIGHT_ONLY':raise PermissionError('synthetic entry required')
        return
    if Path(out).resolve()!=RUN.resolve() or not (RUN/'entry.json').is_file():raise PermissionError('independent finite trial registration required')
    if read(RUN/'entry.json')!=entry or entry['scientific_settings']!=settings():raise ValueError('entry/settings changed')
    if not entry.get('direct_user_authorization','').strip():raise PermissionError('direct authorization required')
    if entry['signed_preflight_hash']!=sha(OUT/'delivery_manifest.json'):raise ValueError('preflight changed')
    if read(OUT/'decision.json')['status']!='SIGNED_RISK_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED':raise PermissionError('preflight not passed')
    verify(entry['bindings'],entry['external'])

@contextmanager
def worker_context(out,cell,entry,synthetic_only=False):
    holder={}
    def write(out,name,value):
        if name=='cells/'+cell+'.json' and holder:
            obj=holder['constructor'];value=dict(value)
            value['signed_risk_screen']=obj.signed_gate;value['signed_interface_counts']=dict(obj.signed_counts)
            if obj.signed_gate and obj.signed_gate['status']=='REJECT_SIGNED_FULL':
                if value['finite'] is not None or value['counts']['final_parameter_proposals']!=0:raise AssertionError('rejected signed gate created proposal')
                value['status']='REJECT_SIGNED_RISK';value['eligibility_before_independent_review']='REJECT_SIGNED_RISK'
        write_at(out,name,value)
    with patch.object(original,'admission',admission),patch.object(original,'RepresentationConstructor',SignedConstructor),patch.object(original,'write_at',write):
        with original.worker_context(out,cell,entry,synthetic_only=synthetic_only) as h:
            holder=h;yield holder
            if holder:
                obj=holder['constructor'];obj.bound(post_solver=True)
                write_at(out,'signed/'+cell+'.json',dict(screen=obj.signed_gate,counts=obj.signed_counts,
                    native_calls=obj.native.calls-obj.native_calls_before,normal_return=True,
                    original_source_basis=obj.source_binding,legacy_basis=obj.legacy_source_binding))
                if obj.signed_cache is not None:
                    d=obj.signed_cache
                    save_at(out,'signed/'+cell+'.npz',dict(full_signed=d['vector'],stored_parameters=d['theta'].numpy(),
                        logits=d['logits'],weights=d['weights'],coefficients=d['coefficients']))
