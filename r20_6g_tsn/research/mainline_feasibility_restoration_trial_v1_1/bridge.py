"""Frozen bridge plus an additional actual-stored correction guard."""
import inspect
from functools import wraps
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from .common import OUT,ROOT,BASE,read,verify,sha,settings,SCIENTIFIC,REPRESENTATIVES
from .constructor import RestorationConstructor as JointConstructor
from ..mainline_signed_risk_adapter_v1 import bridge as inherited
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_full_coverage_trial_v1.observations import ObservationRecorder
from ..mainline_full_coverage_trial_v1.common import cells

RUN=BASE/'artifacts/mainline_feasibility_restoration_trial_v1_1'


def admission(out,cell,e,synthetic_only):
    if cell not in cells():raise ValueError('outside original18 scope')
    if not synthetic_only and cell not in REPRESENTATIVES:raise ValueError('outside two prospectively selected representatives')
    if synthetic_only:
        Path(out).resolve().relative_to((RUN/'synthetic_factory').resolve())
        if e.get('stage')!='FEASIBILITY_RESTORATION_REPRESENTATIVE_TRIAL' or read(RUN/'entry.json')!=e:
            raise PermissionError('registered joint synthetic entry required')
        return
    if Path(out).resolve()!=RUN.resolve() or not (RUN/'entry.json').exists():
        raise PermissionError('separate joint research registration required')
    if read(RUN/'entry.json')!=e or e['scientific_settings']!=settings():raise ValueError('joint entry/settings changed')
    if not e.get('direct_user_authorization','').strip():raise PermissionError('direct authorization required')
    if e['joint_preflight_hash']!=sha(OUT/'delivery_manifest.json'):raise ValueError('joint preflight changed')
    if read(OUT/'decision.json')['status']!='JOINT_CORRECTION_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_EXECUTED':
        raise PermissionError('joint preflight not passed')
    verify(e['bindings'],e['external'])


def protect_stored(obj,source,*a,**k):
    arguments=inspect.signature(source).bind(*a,**k).arguments
    proof=obj.check_stored_target(arguments['new'],arguments['meta'])
    if proof['status']=='REJECT_STORED_TARGET':raise AssertionError('actual stored candidate fails explicit target')
    return source(*a,**k)


@contextmanager
def worker_context(out,cell,e,synthetic_only=False):
    created=[];holder={};source=worker.certificate
    def recorder(sink):
        obj=ObservationRecorder(sink);created.append(obj);return obj
    @wraps(source)
    def certified(*a,**k):return protect_stored(holder['constructor'],source,*a,**k)
    try:
        with patch.object(inherited,'admission',admission),patch.object(inherited,'SignedConstructor',JointConstructor),\
             patch.object(inherited.original,'Recorder',recorder),patch.object(worker,'certificate',certified),\
             patch.object(worker,'CONFIG',SCIENTIFIC):
            with inherited.worker_context(out,cell,e,synthetic_only=synthetic_only) as h:
                holder=h;yield h
    finally:
        for obj in created:obj.diagnostic_archive.close()
