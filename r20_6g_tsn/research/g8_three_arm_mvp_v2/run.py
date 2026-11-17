from pathlib import Path
import hashlib
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from ..g8_three_arm_mvp_v1 import run as engine
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha
from ...model.config import load_model_config
from ...structured_rl.contracts import make_contract

OUT = BASE / 'artifacts/g8_three_arm_mvp_v2'
PRE = BASE / 'artifacts/g8_three_arm_mvp_preflight_v2'
CAP = BASE / 'artifacts/g8_three_arm_mvp_capacity_v2'
CONFIG = BASE / 'configs/g8_three_arm_mvp_v2.json'
PROTO = BASE / 'docs/G8_THREE_ARM_MVP_V2_PROTOCOL.md'


def scenario(config, phase, episode):
    model = load_model_config(require_verified_gates=False)
    horizon = config['calendar_cycles'] * model.calendar_period_ticks
    contracts = [dict(flow_id=f, contract=k) for f, k in
                 (('A0', 'A'), ('A1', 'A'), ('B0', 'B'), ('B1', 'B'))]
    offsets = dict(A0=0, A1=model.calendar_period_ticks, B0=0, B1=2 * model.calendar_period_ticks)
    packets, noise = [], {}
    for entry in contracts:
        fid, kind = entry['flow_id'], entry['contract']
        contract = make_contract(fid, kind)
        for index, base in enumerate(range(offsets[fid], horizon, contract.period)):
            releases = [(base, 'main')]
            if fid == 'A1' and index % 4 == 0:
                releases.append((base + 7688, 'peer'))
            for generation, role in releases:
                pid = f'G8-MVP-v2/{fid}/{index}/{role}'
                packets.append(dict(packet_id=pid, generation_tick=generation,
                    deadline_duration_ticks=contract.deadline, payload_bytes=contract.payload,
                    flow_id=fid, ue_id=fid))
                noise[pid] = [int.from_bytes(hashlib.sha256(
                    f"G8-MVP-v2|{config['environment_seed']}|{phase}|{episode}|{pid}|{a}".encode()
                ).digest()[:8], 'big') >= 2**64 // 10 for a in (0, 1)]
    return dict(id=f'development/capacity_admitted_mixed/{phase}/{episode}', contracts=contracts,
        packets=packets, private_TB_outcomes=noise, horizon_ticks=horizon,
        classification='development only; physical load repair, not performance selection')


def capacity():
    assert not CAP.exists()
    c = read(CONFIG)
    s = scenario(c, 'capacity_only', 0)
    m = load_model_config(require_verified_gates=False)
    ops = list(m.opportunities(s['horizon_ticks'] - 1))
    matrix = np.zeros((len(s['packets']), len(ops)), dtype=np.int8)
    for i, p in enumerate(s['packets']):
        for j, op in enumerate(ops):
            matrix[i, j] = (p['generation_tick'] + m.preparation_ticks <= op.start_tick
                and m.pdu_bits(p['payload_bytes']) <= op.budget_bits
                and m.optimistic_delivery(op.end_tick) <= p['generation_tick'] + p['deadline_duration_ticks'])
    match = maximum_bipartite_matching(csr_matrix(matrix), perm_type='column')
    count = int(np.sum(match >= 0))
    required = sum((1 - float(make_contract(e['flow_id'], e['contract']).epsilon)) *
        sum(p['flow_id'] == e['flow_id'] for p in s['packets']) for e in s['contracts'])
    assert count == len(s['packets']) == 104 and count > required
    write(CAP / 'analysis.json', dict(generated=len(matrix), calendar_opportunities=len(ops),
        usable_opportunities=int(matrix.any(axis=0).sum()), matching_count=count,
        required_successes_for_average_SLA=required, all_packets_have_distinct_optimistic_radio_slots=True,
        not_a_wireless_or_CQF_sufficiency_proof=True, trained_models_evaluated=0,
        source=sha(Path(__file__)), config=sha(CONFIG), structural_choice_only=True))
    write(CAP / 'decision.json', dict(passed=True, maximum_matching=count, registered_loads=1,
                                     training_or_performance_search=False))
    np.savez_compressed(CAP / 'matching.npz', eligibility=matrix, match=match)
    print(read(CAP / 'analysis.json'), flush=True)


def dispatch():
    if sys.argv[1:] == ['--capacity']:
        capacity()
        return
    assert read(CAP / 'decision.json')['passed']
    assert read(CAP / 'analysis.json')['source'] == sha(Path(__file__))
    assert read(CAP / 'analysis.json')['config'] == sha(CONFIG)
    engine.OUT, engine.PRE, engine.CONFIG, engine.PROTO = OUT, PRE, CONFIG, PROTO
    engine.scenario = scenario
    base_bindings = engine.bindings
    def bindings():
        result = base_bindings()
        for p in (*sorted(Path(__file__).parent.glob('*.py')), *sorted(CAP.glob('*')),
                  BASE / 'artifacts/g8_three_arm_mvp_review_v1/delivery_manifest.json'):
            result[p.relative_to(ROOT).as_posix()] = sha(p)
        return result
    engine.bindings = bindings
    engine.torch.set_num_threads(1)
    if sys.argv[1:] == ['--preflight']:
        engine.preflight()
    elif sys.argv[1:] == ['--train']:
        engine.training()
    else:
        raise ValueError('choose --capacity, --preflight or --train')


if __name__ == '__main__':
    dispatch()
