from contextlib import contextmanager
from unittest.mock import patch
from .common import *
from ..mainline_signed_risk_adapter_v1 import bridge as inherited
from ..mainline_baseline_risk_cache_v1.constructor import CachedInteriorConstructor as InteriorConstructor

def admission(out,cell,e,synthetic_only):
    if cell not in cells():raise ValueError('outside frozen18')
    if synthetic_only:
        Path(out).resolve().relative_to(PREP.resolve())
        if e.get('stage')!='SYNTHETIC_PREFLIGHT_ONLY':raise PermissionError('synthetic stage required')
        return
    if Path(out).resolve()!=RUN.resolve() or not (RUN/'entry.json').is_file():raise PermissionError('separate registration required')
    if read(RUN/'entry.json')!=e or e['scientific_settings']!=settings():raise ValueError('entry/settings changed')
    if not e.get('direct_user_authorization','').strip():raise PermissionError('direct authorization required')
    if e['baseline_preflight_hash']!=sha(ADAPTER/'delivery_manifest.json'):raise ValueError('interior preflight changed')
    if read(ADAPTER/'decision.json')['status']!='BASELINE_RISK_CACHE_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED':raise PermissionError('preflight not passed')
    verify(e['bindings'],e['external'])

@contextmanager
def worker_context(out,cell,e,synthetic_only=False):
    with patch.object(inherited,'admission',admission),patch.object(inherited,'SignedConstructor',InteriorConstructor):
        with inherited.worker_context(out,cell,e,synthetic_only=synthetic_only) as holder:yield holder
