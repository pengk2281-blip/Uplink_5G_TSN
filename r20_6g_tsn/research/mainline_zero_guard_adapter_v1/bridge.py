"""Synthetic-only worker entrance; no real trial is registered by this stage."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from .common import OUT,cells,settings,read
from .constructor import GuardedConstructor
from ..mainline_signed_risk_adapter_v1 import bridge as inherited

def admission(out,cell,entry,synthetic_only):
    if cell not in cells():raise ValueError('outside original18 cell labels')
    if not synthetic_only:raise PermissionError('guarded research trial not registered; all real execution denied')
    Path(out).resolve().relative_to(OUT.resolve())
    if entry.get('stage')!='SYNTHETIC_PREFLIGHT_ONLY' or entry.get('scientific_settings')!=settings():
        raise PermissionError('fixed synthetic stage/settings required')
    if read(OUT/'entry.json')!=entry:raise ValueError('registered synthetic entry changed')

@contextmanager
def worker_context(out,cell,entry,synthetic_only=False):
    with patch.object(inherited,'admission',admission),patch.object(inherited,'SignedConstructor',GuardedConstructor):
        with inherited.worker_context(out,cell,entry,synthetic_only=synthetic_only) as holder:
            yield holder
