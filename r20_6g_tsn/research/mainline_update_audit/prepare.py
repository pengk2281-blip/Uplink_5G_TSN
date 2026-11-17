"""Prepare a design package from existing logs; never replay training.

Run once to create provenance. Use --verify for later read-only checks.
"""
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from .test_design import check

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / 'r20_6g_tsn'
OUT = ROOT / 'artifacts/mainline_update_observation_v1'
CONFIG = ROOT / 'configs/mainline_update_observation_v1.json'
ORIGINAL_CONFIG = ROOT / 'configs/stage8c4n.json'
DOCS = ('MAINLINE_UPDATE_OBSERVATION_PROTOCOL.md', 'MAINLINE_EXISTING_METHOD_EVIDENCE.md')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


def scope(c):
    original = read(ORIGINAL_CONFIG)
    assert c['variants'] == ['B4', 'B5', 'B6']
    assert c['seeds'] == original['seeds'] == [42, 7, 19]
    assert c['episodes'] == original['episodes'] == 6
    assert c['epochs'] == original['epochs'] == 2
    assert c['policy_parameters'] == 2305
    assert c['optimizer']['learning_rate'] == original['learning_rate']
    assert c['optimizer']['max_grad_norm'] == original['max_grad_norm']
    assert c['optimizer']['eps'] == original['adam_eps']
    for key in ('start', 'end'):
        assert c['guide_schedule'][key] == original['guide_schedule'][key]
    assert not c['future_replay_authorized'] and not c['training_permission']
    assert not c['algorithm_changes']
    assert not c['original_G8'] and c['G8_claims_closure']
    assert not c['V3'] and not c['Stage8C5'] and not c['held_out_development']
    return original


def evidence(c):
    original = scope(c)
    previous = read(ROOT / 'artifacts/g8_claims_adjudication/evidence_manifest.json')
    prior_bindings = {**previous['files'], **previous['source_and_input_bindings']}
    cells, source_files = [], []
    total_updates = 0
    for variant in c['variants']:
        for seed in c['seeds']:
            base = ROOT / 'artifacts/stage8c4n' / variant / f'seed{seed}'
            path = base / 'training.json'
            complete_path = base / 'complete.json'
            for p in (path, complete_path):
                name = p.relative_to(REPO).as_posix()
                assert name in prior_bindings and sha(p) == prior_bindings[name], name
            rows, complete = read(path), read(complete_path)
            assert len(rows) == 6 and complete['optimizer_steps'] == 240
            episodes = []
            for j, row in enumerate(rows):
                u = row['update']
                lam = 1. + (.2 - 1.) * j / 5
                assert row['variant'] == variant and row['seed'] == seed
                assert row['episode'] == j + 1
                assert row['config'] == original['train'][j % 3]
                assert u['lambda_guide'] == lam
                assert u['optimizer_steps'] == (j + 1) * 40
                assert u['reward_used'] == (variant == 'B4')
                assert u['teacher_loss_used']
                assert j == 0 or rows[j-1]['update']['policy_hash_after'] == u['policy_hash_before']
                norm = u['max_unclipped_gradient_norm']
                episodes.append(dict(episode=j+1, config=row['config'], guide_lambda=lam,
                                     policy_hash_before=u['policy_hash_before'], policy_hash_after=u['policy_hash_after'],
                                     max_actual_policy_gradient_norm=norm,
                                     clip_inactive=norm + c['optimizer']['clip_norm_epsilon'] < c['optimizer']['max_grad_norm'],
                                     static_CE_coefficient=lam/2 if variant=='B4' else .5,
                                     static_second_CE_coefficient=.5 if variant=='B5' else 0.,
                                     own_CE_coefficient=lam/2 if variant=='B4' else .5 if variant=='B6' else 0.))
            assert rows[-1]['update']['policy_hash_after'] == complete['policy_hash']
            total_updates += complete['optimizer_steps']
            cells.append(dict(variant=variant, seed=seed, source=path.relative_to(REPO).as_posix(),
                              max_actual_policy_gradient_norm=max(e['max_actual_policy_gradient_norm'] for e in episodes),
                              all_policy_clips_inactive=all(e['clip_inactive'] for e in episodes), episodes=episodes))
            source_files.extend((path, complete_path))
    assert total_updates == 2160
    return dict(cells=cells, historical_updates_covered=total_updates,
                historical_episode_logs=54, max_actual_policy_gradient_norm=max(q['max_actual_policy_gradient_norm'] for q in cells),
                policy_gradient_clip_inactive_all_runs=all(q['all_policy_clips_inactive'] for q in cells),
                value_gradient_clip_not_assessed=True,
                historical_update_direction_recovered=False,
                frozen_CE_coefficients_not_equal=True,
                failure_cause_proved=False,
                new_environment_steps=0, new_policy_forwards=0, new_optimizer_steps=0,
                training_permission=False, original_G8=False), source_files


def verify():
    manifest = read(OUT / 'evidence_manifest.json')
    bindings = {**manifest['files'], **manifest['source_bindings']}
    bad = [p for p, h in bindings.items() if not (REPO/p).is_file() or sha(REPO/p) != h]
    assert not bad, bad
    c = read(CONFIG); scope(c)
    current, _ = evidence(c)
    assert current == read(OUT / 'evidence_map.json')
    design = check(c)
    assert design == read(OUT / 'design_checks.json')
    links = []
    for name in DOCS:
        path = ROOT / 'docs' / name
        for target in re.findall(r'\]\(([^)]+)\)', path.read_text(encoding='utf-8')):
            if not target.startswith(('http://', 'https://')):
                links.append((path.parent / target).resolve())
    assert all(p.is_file() for p in links)
    completion = read(OUT / 'completion.json')
    assert not completion['observer_integrated_in_frozen_Learner']
    assert not completion['replay_executed'] and not completion['learning_gain_certified']
    assert completion['original_G8'] is False
    print(json.dumps(dict(read_only=True, provenance_verified=True, bound_files=len(bindings),
                         synthetic_design_cases=len(design['cases']), historical_updates_checked=2160,
                         policy_clip_inactive=True, replay_executed=False, new_optimizer_steps=0,
                         original_G8=False, mismatches=[])))


def main():
    if '--verify' in sys.argv:
        verify(); return
    if OUT.exists():
        raise FileExistsError('Design package exists; use --verify')
    c = read(CONFIG); data, logs = evidence(c)
    sources = logs + [CONFIG, ORIGINAL_CONFIG, REPO/'rl_training/stage8c4n_learning.py',
                      ROOT/'research/stage8c4n/run.py', ROOT/'research/stage8c4n/runtime.py',
                      ROOT/'research/stage8c4n/structure.py', ROOT/'structured_rl/observer.py',
                      ROOT/'artifacts/g8_claims_adjudication/evidence_manifest.json',
                      ROOT/'artifacts/innovation_optimizer_audit/recoverability.json',
                      ROOT/'artifacts/innovation_behavior_risk/diagnostic_conclusion.json',
                      ROOT/'docs/RESEARCH_MAINLINE_ALIGNMENT_20261007.md',
                      ROOT/'docs/STAGE8C4N_RESULTS.md',ROOT/'docs/EXPERIMENT_E4_DIAGNOSIS_CLOSURE.md']
    source_bindings = {p.relative_to(REPO).as_posix():sha(p) for p in sources}
    write('entry.json', dict(id=c['id'], utc=datetime.now(timezone.utc).isoformat(),
                             original_G8=False, training_permission=False,
                             operation='existing_log_review_and_observation_design',
                             source_bindings=source_bindings))
    write('evidence_map.json', data)
    write('design_checks.json', check(c))
    write('completion.json', dict(design_complete=True, observer_consistency_interface_implemented=True,
                                  observer_integrated_in_frozen_Learner=False, replay_executed=False,
                                  new_environment_steps=0, real_policy_forwards=0, new_optimizer_steps=0,
                                  learning_gain_certified=False, independent_originality_certified=False,
                                  original_G8=False, G8_claims_closure=True,
                                  historical_4N_binding_exception_repaired=False))
    paths = list(OUT.glob('*.json')) + list(Path(__file__).parent.glob('*.py'))
    paths += [ROOT/'docs'/name for name in DOCS]
    write('evidence_manifest.json', dict(id=c['id'],
          files={p.relative_to(REPO).as_posix():sha(p) for p in paths},
          source_bindings=source_bindings,
          scope='read_only_log_exclusion_and_synthetic_interface_checks_only'))
    verify()


if __name__ == '__main__':
    main()
