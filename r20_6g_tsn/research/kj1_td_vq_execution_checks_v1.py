"""Narrow admission for the registered paired TD/VQ development execution.

No data generation, simulator, optimizer, subprocess or writes on import.
Tape validation reuses the original deterministic law with its recorded role
namespace. Old rule receipts remain immutable; reuse is explicitly scoped to
the unchanged common model/menu/maintenance/endpoint, never realtime evidence.
"""
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import types

ROOT = Path(__file__).resolve().parents[2]
ART = 'r20_6g_tsn/artifacts/'
EXPECTED_COUNTS = {'A0': 500, 'A1': 500, 'B0': 250, 'B1': 250, 'E2': 10000}
DATA_BINDINGS = {
    'TRAIN/0': dict(folder=ART+'standard_nr_kj1_train0_collection_v1_20261030/data/TRAIN_0',
        namespace='KJ1_FINE_RL_ONLY_E1_20261030/TRAIN/0',
        sha256='ff0222f9578c88b6e2a5079f377a8bd7d13a8b3c553060bc689acc1812ae8a02',
        manifest_sha256='efc0354c7b91dce984ed31cbaf051f1f879a932c3b3dd31a3a6d1e84a2d767bd'),
    'TRAIN/1': dict(folder=ART+'standard_nr_kj1_phase_boundary_e1_v1_20261031/data/TRAIN_1',
        namespace='KJ1_FINE_RL_ONLY_E1_20261030/TRAIN/1',
        sha256='4576f5b3f294b307ef5571553c8c89d245480d3dc8b79c34c8745b14cf1342ca',
        manifest_sha256='9a5ff023fde5714e4c3443434f2cf9203b5a21c434756b88667d1c9c851545b9'),
    'EVAL/0': dict(folder=ART+'standard_nr_kj1_phase_boundary_e1_v1_20261031/data/EVAL_0',
        namespace='KJ1_FINE_RL_ONLY_E1_20261030/EVAL/0',
        sha256='cf997e570077b3627f9817a1018e9d2605adc3927548dab21410cc5481a2e860',
        manifest_sha256='b60f1409f95f9207f7e2d6e5042c99f493844a5901c0767f9dd522bbd102a5ad'),
}
RULE_RECEIPT = ART+'kj1_stochastic_evaluation_v1_20261031/EVAL_RULE.projected.receipt.json'
RULE_RECEIPT_SHA256 = '7be05831a17e193a8e914a5a113b8639c3068439f945b06dd0e2586dc450a5c1'


def require(condition, message):
    if not condition: raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): value.update(block)
    return value.hexdigest()


def require_role(role, *, for_training=False):
    require(role in DATA_BINDINGS, 'unregistered data role')
    if for_training:
        require(role in ('TRAIN/0', 'TRAIN/1'), 'EVAL must never supply training labels')
    return copy.deepcopy(DATA_BINDINGS[role])


def source_files():
    """Exact existing files to add to the prospective input hash manifest."""
    return tuple(ROOT/b['folder']/name for b in DATA_BINDINGS.values()
                 for name in ('manifest.json', 'private_tape.jsonl')) + (ROOT/RULE_RECEIPT,)


def validate_manifest(manifest, role):
    binding = require_role(role)
    require(manifest.get('namespace') == binding['namespace'], 'namespace changed')
    require(manifest.get('sha256') == binding['sha256'], 'manifest tape identity changed')
    # The original TRAIN0 manifest predates a separate role key. Its exact
    # namespace/hash is bound above; do not silently add/modify that old file.
    require(manifest.get('role', role) == role, 'manifest role changed')
    counts = manifest.get('class_counts')
    if counts is None: counts = manifest.get('validation', {}).get('class_counts')
    require(counts == EXPECTED_COUNTS, 'manifest five-class denominator changed')
    return binding


def load_registered_tape(role, *, guard=lambda: None, for_training=False):
    """Return private rows plus qualification; caller keeps rows out of actor."""
    binding = require_role(role, for_training=for_training)
    folder = ROOT/binding['folder']; guard()
    require(sha(folder/'manifest.json') == binding['manifest_sha256'], 'frozen manifest changed')
    validate_manifest(read(folder/'manifest.json'), role)
    raw = (folder/'private_tape.jsonl').read_bytes(); guard()
    require(hashlib.sha256(raw).hexdigest() == binding['sha256'], 'frozen private tape changed')
    rows = tuple(json.loads(line) for line in raw.splitlines())
    from r20_6g_tsn.research import standard_nr_kj1_development_tape_v1 as D
    def mapping(ue):
        word = int.from_bytes(hashlib.sha256((binding['namespace']+'/'+str(ue)).encode()).digest()[:8], 'big')
        uniform = word/2**64
        rounded = uniform == 1.0
        if rounded: uniform = math.nextafter(1., 0.)
        epoch, tail = D._inverse_uniform(uniform, *D._law())
        return epoch, rounded, tail
    validator = types.FunctionType(D.validate_rows.__code__,
        dict(D.validate_rows.__globals__, _event_mapping=mapping))
    qualification = validator(rows, guard=guard)
    require(qualification['qualified'] and qualification['total_generated'] == 11500,
            'incomplete private source qualification')
    require(Counter(row['class_id'] for row in rows) == Counter(EXPECTED_COUNTS), 'full class counts')
    return rows, dict(role=role, **binding, validation=qualification,
        generated=11500, existing_bytes_reused=True, old_replay_reused=False,
        private_data_not_actor_input=True, independent_confirmation=False)


def validate_rule_contract(contract, eval_binding):
    """Keep common scientific identity; a new actor is separately bound."""
    require(eval_binding['namespace'] == DATA_BINDINGS['EVAL/0']['namespace'] and
            eval_binding['sha256'] == DATA_BINDINGS['EVAL/0']['sha256'], 'unregistered EVAL binding')
    require(contract['tape_sha256'] == eval_binding['sha256'] and
            contract['namespace'] == eval_binding['namespace'], 'rule and actors must use same EVAL bytes')
    fixed = contract['fixed']
    for key, value in dict(UE=10000, bytes=20, source_ms=1000, charged_ms=1005,
                           all_generated=11500, resources_deadlines_CQF='unchanged',
                           NOMA=False, P2=False).items():
        require(fixed.get(key) == value, 'common fixed model changed: '+key)
    require(contract['common_policy'] == 'same oldest uncovered public SR maintenance UE and all legal NEW shapes; otherwise same full physical canonical menu support',
            'common paid maintenance or menu permission changed')
    require(contract['rule']['source'] == 'GroupedActiveAdapter.rule_select inherited by FactorizedAdapter',
            'different strong rule')
    require(contract['evaluation']['contract_thresholds'] == dict(rho=None, delta=None, epsilon=None),
            'unknown service thresholds were filled')
    # Historical fixed.VQ=False belongs to the old rule source identity and is
    # deliberately retained. New actor VQ state cannot alter the shared plant.
    return True


def admit_rule_reuse(eval_binding=None, *, guard=lambda: None):
    from r20_6g_tsn.research import kj1_stage_reuse_v1 as S
    eval_binding = require_role('EVAL/0') if eval_binding is None else eval_binding
    guard(); path=ROOT/RULE_RECEIPT
    require(sha(path) == RULE_RECEIPT_SHA256, 'registered rule receipt changed')
    receipt=read(path)
    payload=S.verify_receipt(receipt)
    require(payload['stage'] == 'EVAL_RULE', 'not a strong-rule result')
    contract=payload['comparison_contract'];validate_rule_contract(contract,eval_binding)
    # Verify every frozen common scientific/source module and model config,
    # not the hundreds of old attempt output files embedded for provenance.
    checked={}
    for name, expected in contract['original_common_input_identity'].items():
        relevant=(name.startswith('r20_6g_tsn/research/') and name.endswith('.py')) or name.startswith('r20_6g_tsn/configs/')
        if relevant or name == 'goals.md':
            guard();actual_name='THESIS_GOALS.md' if name=='goals.md' else name
            require(sha(ROOT/actual_name) == expected, 'rule common input changed: '+name)
            checked[actual_name]=expected
    evaluation=payload['outcome']['evaluation']
    require(evaluation['timely'] == 4517, 'unexpected frozen rule result')
    return dict(receipt_path=RULE_RECEIPT, receipt_sha256=RULE_RECEIPT_SHA256,
        source_attempt=payload['source_attempt'], contract_sha256=payload['contract_sha256'],
        comparison_contract=contract, evaluation=evaluation, verified_common_sources=checked,
        reuse_no_new_business_run=True, old_source_cost_not_charged_twice=True,
        scope='ideal computation/reception structural quality; realtime deployment not established',
        new_actor_method_not_old_actor_replay=True)


def budget_ledger(prior, *, new_cap_seconds, spent_lower_seconds, spent_upper_seconds):
    """All engineering and business time shares ONE new cap; no old balance."""
    require(type(new_cap_seconds) in (int,float) and new_cap_seconds == 24000,
            'only the user-directed 24000-second overall package is registered')
    require(all(type(x) in (int,float) and math.isfinite(x) and x>=0
        for x in (spent_lower_seconds,spent_upper_seconds)), 'invalid new measured cost')
    require(spent_upper_seconds>=spent_lower_seconds, 'upper occupancy below recorded lower')
    return dict(new_cap_seconds=new_cap_seconds, old_balance_added_seconds=0,
        new_recorded_lower_seconds=spent_lower_seconds,
        new_conservative_occupancy_seconds=spent_upper_seconds,
        new_remaining_seconds=max(0.,new_cap_seconds-spent_upper_seconds),
        cap_reached=spent_upper_seconds>=new_cap_seconds,
        cumulative_charge_lower_seconds=prior['cumulative_charge_lower_seconds']+spent_lower_seconds,
        cumulative_conservative_occupancy_seconds=prior['cumulative_conservative_occupancy_seconds']+spent_upper_seconds,
        old_E1_spent_upper_seconds=prior['old_E1_spent_upper_seconds'],
        old_E1_authorized_cap_seconds=prior['old_E1_authorized_cap_seconds'],
        old_stops_preserved=True, old_unknown_tails_preserved=True)


def paired_summary(no_vq_outcome, vq_outcome, rule_admission):
    """Only complete same-tape results produce a paired descriptive signal."""
    from r20_6g_tsn.research.kj1_stage_reuse_v1 import validate_outcome
    contract=rule_admission['comparison_contract']
    protocol_ids=[]
    for expected_arm,outcome in (('no_vq',no_vq_outcome),('vq',vq_outcome)):
        require(outcome.get('arm')==expected_arm and outcome.get('kind')=='EVAL',
                'paired result must identify two distinct registered EVAL arms')
        checkpoint=outcome.get('checkpoint',{})
        require(checkpoint.get('tick')==30873600 and
                checkpoint.get('completed_commit_boundary') is True and
                checkpoint.get('loop',{}).get('complete') is True,
                'paired result needs a complete 1005ms checkpoint')
        binding=checkpoint.get('binding',{})
        require(binding.get('arm')==expected_arm and binding.get('stage')=='EVAL' and
                binding.get('role')=='EVAL/0' and binding.get('tape_sha256')==contract['tape_sha256'],
                'complete checkpoint belongs to another arm, role or tape')
        require(isinstance(binding.get('protocol_sha256'),str) and len(binding['protocol_sha256'])==64,
                'paired execution protocol identity is missing')
        protocol_ids.append(binding['protocol_sha256'])
    require(protocol_ids[0]==protocol_ids[1], 'paired arms have different execution protocols')
    a=validate_outcome(no_vq_outcome,contract)
    b=validate_outcome(vq_outcome,contract)
    rule=rule_admission['evaluation']
    delta={c:b['classes'][c]['timely']-a['classes'][c]['timely'] for c in EXPECTED_COUNTS}
    against_rule={c:b['classes'][c]['timely']-rule['classes'][c]['timely'] for c in EXPECTED_COUNTS}
    no_vq_against_rule={c:a['classes'][c]['timely']-rule['classes'][c]['timely'] for c in EXPECTED_COUNTS}
    return dict(complete=True,no_vq=a,vq=b,rule=rule,
        VQ_minus_noVQ_total=b['timely']-a['timely'],VQ_minus_noVQ_classes=delta,
        VQ_minus_rule_total=b['timely']-rule['timely'],VQ_minus_rule_classes=against_rule,
        noVQ_minus_rule_total=a['timely']-rule['timely'],noVQ_minus_rule_classes=no_vq_against_rule,
        noVQ_four_periodic_classes_protected=all(a['classes'][c]['timely']==EXPECTED_COUNTS[c] for c in ('A0','A1','B0','B1')),
        four_periodic_classes_protected=all(b['classes'][c]['timely']==EXPECTED_COUNTS[c] for c in ('A0','A1','B0','B1')),
        descriptive_protected_VQ_signal=b['timely']>a['timely'] and min(delta.values())>=0,
        formal_contract_PASS=None, unknown_thresholds=dict(rho=None,delta=None,epsilon=None),
        independent_confirmation=False, automatic_E2_upgrade=False,
        VQ_non_RL_attribution_comparator_not_run=True)
