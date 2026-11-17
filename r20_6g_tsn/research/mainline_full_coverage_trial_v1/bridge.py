from contextlib import contextmanager
from unittest.mock import patch
from .common import *
from .observations import ObservationRecorder as GuardRecorder
from .constructor import TrialConstructor as GuardedConstructor
from ..mainline_signed_risk_adapter_v1 import bridge as inherited
from ..mainline_behavior_repair_trial_v1 import worker

def admission(out,cell,e,synthetic_only):
    if cell not in cells():raise ValueError('outside frozen18')
    if synthetic_only:
        Path(out).resolve().relative_to(PREP.resolve())
        if e.get('stage')!='SYNTHETIC_PREFLIGHT_ONLY' or e.get('scientific_settings')!=settings():
            raise PermissionError('fixed synthetic entry required')
        if read(PREP/'entry.json')!=e:raise ValueError('registered synthetic entry changed')
        return
    if Path(out).resolve()!=RUN.resolve() or not (RUN/'entry.json').is_file():raise PermissionError('new separate registration required')
    if read(RUN/'entry.json')!=e or e['scientific_settings']!=settings():raise ValueError('entry/settings changed')
    if not e.get('direct_user_authorization','').strip():raise PermissionError('direct authorization required')
    if e['marshal_preflight_hash']!=sha(ADAPTER/'delivery_manifest.json'):raise ValueError('guarded preflight changed')
    if read(ADAPTER/'decision.json')['status']!=PARENT_STATUS:raise PermissionError('guarded preflight not passed')
    if e['entrance_preflight_hash']!=sha(PREP/'delivery_manifest.json') or read(PREP/'decision.json')['status']!=ENTRANCE:
        raise PermissionError('entrance preflight not passed')
    verify(e['bindings'],e['external'])

@contextmanager
def worker_context(out,cell,e,synthetic_only=False):
    created=[]
    def recorder(sink):
        obj=GuardRecorder(sink);created.append(obj);return obj
    try:
        with patch.object(inherited,'admission',admission),patch.object(inherited,'SignedConstructor',GuardedConstructor),\
         patch.object(inherited.original,'Recorder',recorder),patch.object(worker,'CONFIG',SCIENTIFIC):
            with inherited.worker_context(out,cell,e,synthetic_only=synthetic_only) as holder:yield holder
    finally:
        for obj in created:obj.diagnostic_archive.close()
