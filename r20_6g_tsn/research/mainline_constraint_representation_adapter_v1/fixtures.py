"""Augment already frozen synthetic arrays with explicit provenance only."""
import hashlib
import json
from ..mainline_behavior_repair_stream_v1.fixtures import fixture


def annotate(b, meta):
    for i, m in enumerate(meta):
        payload = dict(features=b['dx'][i].tolist(), mask=m['mask'], target=int(b['dt'][i]), weight=float(b['dw'][i]))
        m.update(global_index=i, config='synthetic-only', record_index=i, synthetic_only=True,
                 input_hash=hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
                 h_mask=list(m['mask']), last=False, retry=False, region='synthetic', features=payload['features'])
    return meta


def make(variant, head, config, states):
    result = fixture(variant, head, config, states)
    annotate(result[1], result[2]); return result
