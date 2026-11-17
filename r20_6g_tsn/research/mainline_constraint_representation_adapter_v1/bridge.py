"""Separate context bridge; caller must register a future trial before real use."""
from contextlib import contextmanager
import inspect
from unittest.mock import patch
import torch
from .common import *
from .constructor import RepresentationConstructor
from ..mainline_behavior_repair_trial_v1 import worker as old
from ..mainline_behavior_repair_append_log_v1.transport import AppendOnlySink
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder
from ..mainline_constraint_representation_design_v1.spec import review_eligibility

PROXY_PATH = 'r20_6g_tsn/research/mainline_behavior_repair_trial_v1/constructor.py'


def admission(out, cell, entry, synthetic_only):
    if cell not in cells(): raise ValueError('unregistered cell')
    if synthetic_only:
        out.resolve().relative_to(OUT.resolve())
        if entry.get('stage') != 'SYNTHETIC_PREFLIGHT_ONLY': raise PermissionError('synthetic stage missing')
        return
    if out.resolve() != RUN.resolve() or not (out/'entry.json').is_file():
        raise PermissionError('independent real trial registration required')
    if not entry.get('direct_user_authorization', '').strip(): raise PermissionError('direct instruction missing')
    if read(out/'entry.json') != entry or entry['scientific_settings'] != settings(): raise ValueError('trial entry mismatch')
    if entry['frozen_preflight_hash'] != sha(OUT/'delivery_manifest.json'): raise ValueError('preflight binding mismatch')
    if read(OUT/'decision.json')['status'] != 'REPRESENTATION_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_EXECUTED':
        raise PermissionError('preflight not passed')
    verify(entry['bindings'], entry['external'])


@contextmanager
def worker_context(out, cell, entry, synthetic_only=False):
    out = Path(out); admission(out, cell, entry, synthetic_only)
    sink = AppendOnlySink(cell, out, 65536); recorder = Recorder(sink); holder = {}
    source_certificate, source_publish = old.certificate, old.publish
    def blocked(*a, **k): raise AssertionError('live training/checkpoint saving forbidden')
    def factory(*a, **k):
        if holder: raise AssertionError('one constructor per cell')
        obj = RepresentationConstructor(*a, observer=recorder, cell=cell, synthetic_only=synthetic_only,
                                        proxy_source_hash=entry['bindings'][PROXY_PATH], **k)
        holder['constructor'] = obj
        write_at(out, 'representation/'+cell+'.json', obj.plan)
        return obj
    def phase(c, name, counts):
        if c != cell: raise ValueError('phase cell mismatch')
        recorder.external_phase(name, counts)
    def certified(*a, **k):
        obj = holder['constructor']; params = inspect.signature(source_certificate).bind(*a, **k).arguments
        obj.certificate_guard(params['cell'], params['theta_before'], params['theta_after'])
        return source_certificate(*a, **k)
    def rejected_publish(*a, **k):
        if k.get('certified') is not False: blocked()
        return source_publish(*a, **k)
    def write(name, value):
        if name == 'cells/'+cell+'.json':
            obj = holder['constructor']; obj.bound(post_solver=True)
            if obj.screen is None: raise AssertionError('normal cell missing screen')
            value = dict(value)
            value['solver'] = dict(value['solver'], success_role='proposal_branch_gate', raw_solver=obj.screen['raw_solver'])
            if obj.screen['full_proxy_status'] == 'REJECT_FULL_PROXY':
                if value['finite'] is not None or value['counts']['final_parameter_proposals'] != 0:
                    raise AssertionError('rejected full proxy generated proposal')
                value['status'] = 'REJECT_FULL_PROXY'
            value['representation_screen'] = obj.screen
            value['eligibility_before_independent_review'] = review_eligibility(
                bool(value['solver']['success']), obj.screen['full_proxy_status'], value['finite'], False)
            write_at(out, 'screen/'+cell+'.json', obj.screen)
            if obj.final_x is not None:
                save_at(out, 'screen/'+cell+'.npz', dict(raw_final_x=obj.final_x, full_proxy=obj.final_full))
        write_at(out, name, value)
    try:
        with patch.object(old, 'OUT', out), patch.object(old, 'write', write),\
             patch.object(old, 'save', lambda n, a: save_at(out, n, a)), patch.object(old, 'phase', phase),\
             patch.object(old, 'Constructor', factory), patch.object(old, 'certificate', certified),\
             patch.object(old, 'publish', rejected_publish), patch.object(old.Learner, 'update', blocked),\
             patch.object(torch.optim.Adam, 'step', blocked), patch.object(torch, 'save', blocked):
            yield holder
        write_at(out, 'timing/'+cell+'.json', recorder.summary())
    finally: sink.close()
