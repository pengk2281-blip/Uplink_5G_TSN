"""Opt-in R19 provenance adapter. Physical model and historic entry stay frozen."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from .config import load_model_config
from ..parameters import validate_study
from ..check_migration import load_stage_status, verified_gate

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'r20_6g_tsn'
PROFILE = BASE/'configs/study_profile_r19_20261008.json'
REGISTRY = BASE/'configs/source_registry_r19_20261008.json'
MIXED = BASE/'configs/mixed_model_basis_r19_20261008.json'
REVIEW = BASE/'artifacts/model_r19_adaptation_20261008/model_review.json'

def _read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def _check_equivalence(profile, mixed):
    old = _read(BASE/'configs/study_profile.json')
    if set(profile['parameters']) != set(old['parameters']):
        raise ValueError('adaptation must preserve all historical parameter names')
    for name, record in old['parameters'].items():
        if profile['parameters'][name]['value'] != record['value']:
            raise ValueError('physical change requires separate review: '+name)
    if mixed['settings'] != _read(BASE/'configs/stage8c3c.json'):
        raise ValueError('mixed contracts/reporting/method settings changed')
    conditions = profile['r19_applicability']
    for name in ('sbfd_enabled','multi_panel_sTx_2Panel','dmrs_TypeEnh','ntn_enabled',
                 'inter_slot_cover_code_enabled','other_mcs_table_selectors_enabled'):
        if conditions.get(name) is not False:
            raise ValueError('unsupported R19 optional component: '+name)
    if conditions.get('transport_blocks_per_pusch') != 1 or conditions.get('mcs_table') != '5.1.3.1-1':
        raise ValueError('R19 component selection differs from validated subset')
    if conditions.get('pusch_repetition_type') != 'A_single_transmission':
        raise ValueError('mapping B must not imply repetition type B')

def load_r19_model_config(*, require_review=True):
    """Audit-only require_review=False does not authorize experiments or training."""
    profile, mixed = _read(PROFILE), _read(MIXED)
    result = validate_study(profile, _read(REGISTRY))
    if not result['valid'] or not result['parameter_fields_complete']:
        raise ValueError('R19 provenance is incomplete/changed: '+repr(result['errors']))
    _check_equivalence(profile, mixed)
    if require_review:
        review = _read(REVIEW)
        if review.get('model_accepted_under_generic_requirements') is not True:
            raise ValueError('generic model review not accepted')
        for relative, expected in review['input_bindings'].items():
            path = (ROOT/relative).resolve()
            if ROOT.resolve() not in path.parents or not path.is_file() or _sha(path) != expected:
                raise ValueError('R19 model review binding changed: '+relative)
        if not all(review['requirements'].values()):
            raise ValueError('generic model requirement failed')
    # The early migration-preparation guard scans every later research module
    # and rejects torch/numpy imports. Verify the actual bound model receipts
    # instead; this does not turn that old aggregate guard into a passing one.
    stages = load_stage_status()
    if not all(verified_gate(i, stages) for i in (1, 2, 3)):
        raise ValueError('historical bound G1/G2/G3 model receipts invalid')
    old = load_model_config(require_verified_gates=False)
    return replace(old, profile_sha256=_sha(PROFILE))

def load_r19_settings():
    load_r19_model_config()
    return _read(MIXED)['settings']
