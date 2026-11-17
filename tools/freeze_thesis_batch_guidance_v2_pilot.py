"""Read-only schedule/hash validation and write-once protocol receipt; no models."""
from pathlib import Path
import hashlib
import json

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE/'r20_6g_tsn'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    out = ROOT/'artifacts/thesis_batch_guidance_v2_pilot_preparation'
    cfg_path = ROOT/'configs/thesis_batch_guidance_v2_pilot.json'
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    integration = ROOT/'artifacts/thesis_batch_guidance_v2_integration'
    receipt = json.loads((integration/'freeze.json').read_text(encoding='utf-8'))
    result = json.loads((integration/'result.json').read_text(encoding='utf-8'))
    code = ROOT/'research/thesis_batch_guidance_v2'
    assert result['passed'] and all(c['passed'] for c in result['checks'].values())
    assert {p.name:sha(p) for p in code.glob('*.py')} == receipt['source_sha256']
    assert sha(ROOT/'configs/thesis_batch_guidance_v2.json') == receipt['spec_sha256']
    assert sha(ROOT/'docs/THESIS_BATCH_GUIDANCE_V2_INTEGRATION_PROTOCOL.md') == receipt['protocol_sha256']
    assert all(sha(BASE/p) == value for p,value in receipt['old_files_sha256'].items())
    groups = [set(range(a,b+1)) for a,b in cfg['datasets']['train_ranges_by_seed'].values()]
    groups += [set(cfg['datasets'][key]) for key in ('reference_calibration_ids','development_ids','confirmation_ids')]
    assert all(not a.intersection(b) for i,a in enumerate(groups) for b in groups[i+1:])
    assert all(len(g) == 32 for g in groups[:3])
    counts = cfg['planned_execution_upper_bounds']
    expected = {'calibration_rules':8*6, 'development_rules':6*6,
                'initial_guided_development':3*6*2, 'training':3*3*32,
                'checkpoint_development':3*9*6*2,
                'selected_and_final_train_replay':2*9*2*2,
                'selected_and_final_confirmation_models':2*9*12*2,
                'initial_guided_confirmation':3*12*2, 'confirmation_rules':12*6}
    assert all(counts[k] == value for k,value in expected.items())
    assert sum(expected.values()) == counts['future_total'] == 1380
    assert result['budget']['started'] == counts['prior_integration_starts'] == 54
    assert counts['future_total']+54 == counts['cumulative_planned_max'] == 1434
    assert 1434 <= cfg['budget']['cumulative_start_cap_including_failures'] == 1500
    assert cfg['budget']['future_wall_cap_seconds']+40 == 7200
    assert result['budget']['elapsed_seconds'] < 40
    assert not cfg['training_authorized_this_turn']
    assert cfg['ppo']['temperature'] == .25 and cfg['ppo']['guidance_eta'] == 1.
    assert len(cfg['arms']) == len(cfg['seeds']) == 3
    assert len(result['records']) == result['budget']['completed'] == 53
    assert result['budget']['training_updates'] == result['budget']['optimizer_constructions'] == 0
    paths = [cfg_path, ROOT/'configs/thesis_batch_guidance_v2.json',
             ROOT/'docs/THESIS_BATCH_GUIDANCE_V2_PILOT_PROTOCOL.md',
             integration/'freeze.json', integration/'result.json',
             ROOT/'docs/THESIS_BATCH_GUIDANCE_V2_INTEGRATION_FINDINGS_20261017.md',
             Path(__file__)]
    paths += list(code.glob('*.py'))
    out.mkdir(parents=True, exist_ok=False)
    value = {'passed': True, 'status':'PROTOCOL_FROZEN_NOT_EXECUTED',
             'hashes':{str(p.relative_to(BASE)):sha(p) for p in paths},
             'old_files_unchanged':True, 'datasets_disjoint':True,
             'execution_counts':counts, 'budget':cfg['budget'],
             'technical_admission':True, 'training_authorized':False,
             'new_scenario_materializations':0,'new_environment_starts':0,'new_training_updates':0,
             'update_path_checked':False,'neural_all_history_realizability':'unknown',
             'meaning':'Read-only protocol checks, not performance or learning validation'}
    with (out/'freeze.json').open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in value.items() if k != 'hashes'},ensure_ascii=False))


if __name__ == '__main__':
    run()
