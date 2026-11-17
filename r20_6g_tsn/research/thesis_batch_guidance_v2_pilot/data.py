"""Versioned independent public-arrival/outcome and paired action streams."""
from functools import lru_cache
import hashlib
import json
import math

from ..thesis_batch_guidance_v2.runtime import ROOT, flows
from ...model.traffic import PacketSpec

CONFIG = ROOT/'configs/thesis_batch_guidance_v2_pilot.json'
VERSION = 'THESIS_BATCH_GUIDANCE_V2_PILOT'


@lru_cache(maxsize=1)
def spec():
    return json.loads(CONFIG.read_text(encoding='utf-8'))


def ids(namespace, seed=None):
    d = spec()['datasets']
    if namespace == 'train':
        a, b = d['train_ranges_by_seed'][str(seed)]
        return list(range(a, b+1))
    key = 'reference_calibration_ids' if namespace == 'calibration' else namespace+'_ids'
    return d[key]


def digest(*keys):
    return hashlib.sha256('|'.join(map(str, (VERSION,)+keys)).encode('utf-8')).digest()


def uniform(*keys):
    return ((int.from_bytes(digest(*keys), 'big') >> 203)+.5)/(2**53)


def policy_uniform(namespace, session, replicate, decision):
    # No arm/checkpoint/seed in this key: matched evaluations share quantiles.
    return uniform('policy', namespace, session, replicate, decision)


class Scenarios:
    def __init__(self):
        self.confirmation_allowed = False
        self.cache = {}

    def get(self, namespace, session):
        if namespace == 'confirmation' and not self.confirmation_allowed:
            raise ValueError('confirmation data remain sealed')
        allowed = (sum((ids('train', s) for s in spec()['seeds']), [])
                   if namespace == 'train' else ids(namespace))
        if session not in allowed:
            raise ValueError('session outside frozen namespace')
        key = (namespace, session)
        if key not in self.cache:
            result = []
            for f in flows():
                if f['kind_id'] == 'E1':
                    t, times, i = 0, [], 0
                    while True:
                        u = uniform(namespace, session, 'arrival', f['cohort'], i)
                        t += 307200+math.ceil(-307200*math.log1p(-u))
                        if t >= 1966080:
                            break
                        times.append(t)
                        i += 1
                else:
                    times = range(f['phase'], 1966080, f['period'])
                for i, tick in enumerate(times):
                    result.append(PacketSpec(f'{f["id"]}:{i:04d}', tick, f['deadline'],
                                             f['payload'], f['id'], f['ue']))
            packets = tuple(sorted(result, key=lambda p: (p.generation_tick, p.packet_id)))
            outcomes = {p.packet_id: tuple(int.from_bytes(digest(namespace, session, 'decode', p.packet_id, a), 'big')*10 >= 2**256
                                           for a in (1,2)) for p in packets}
            if not 192 <= len(packets) <= 204 or len({p.ue_id for p in packets}) != 8:
                raise ValueError('generation bounds or physical identity changed')
            for g in range(2):
                event_times = [p.generation_tick for p in packets if p.flow_id == f'g{g}/E1']
                if event_times and (event_times[0] <= 307200 or any(b-a <= 307200 for a,b in zip(event_times,event_times[1:]))):
                    raise ValueError('event envelope violated')
            self.cache[key] = packets, outcomes
        return self.cache[key]
