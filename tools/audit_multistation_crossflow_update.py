"""Independent full-source identities, flow protection and cost accounting for v6."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import numpy as np

from tools import run_multistation_crossflow_update as study

ROOT, BOX = study.ROOT, study.BOX
audit, save, load = study.endpoint, study.save, study.load
audit.ROOT, audit.BOX = ROOT, BOX


def full():
    study.verify(True)
    existing = {}
    for folder in (study.old.ROOT, study.prev.PREV, study.prev.ROOT, study.PREV):
        for x in load(folder / 'full_jobs.json'):
            if x.get('model_sha256'):
                existing[(x['model_sha256'], x['seed'])] = x
    roles = [(f'{s}_{a}', ROOT / f'{s}_{a}/u04.bin') for s in study.SEEDS for a in study.ARMS]
    roles += [(f'{s}_bc', ROOT / f'init_{s}/bc.bin') for s in study.SEEDS]
    unique = {}
    for role, model in roles:
        for radio in study.RADIOS:
            key = (study.HASH(model), radio)
            if key not in unique:
                unique[key] = dict(label=f'full_{role}_{radio}', radio=radio, model=str(model), roles=[])
            unique[key]['roles'].append(role)
    save(ROOT / 'full_plan.json', dict(jobs=list(unique.values()), selected_update=4,
         fixed_final_no_validation_selection=True, registered_before_full=True))
    def invoke(job):
        study.verify()
        key = (study.HASH(Path(job['model'])), job['radio'])
        if key in existing:
            return dict(existing[key], label=job['label'], roles=job['roles'], reused_from=existing[key]['label'])
        out, m = study.run(job['label'], job['radio'], study.FULL_END, Path(job['model']))
        return dict(m, roles=job['roles'], reused_from=None)
    jobs = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for m in pool.map(invoke, unique.values()):
            jobs.append(m); save(ROOT / 'full_jobs.json', jobs)
            print('full completed', m['label'], 'reused', m['reused_from'] is not None, flush=True)
    report, flows, pairs, changes, paths = {}, [], [], [], {}
    for m in jobs:
        radio, out = m['seed'], Path(m['out'])
        original, common = study.prev.references(radio)
        s, f, p, c = audit.compare(m['label'], radio, common, out, details=True)
        union = study.old.union_protection(audit, original, common, out)
        assert s['normal']['generated'] == 3786330
        for role in m['roles']:
            paths[(role, radio)] = out
        report[m['label']] = dict(primary=s, union_protection=union, roles=m['roles'], reused_from=m['reused_from'])
        flows += f; pairs += p; changes += c
    learning, behavior = {}, {}
    for seed in study.SEEDS:
        for radio in study.RADIOS:
            for ref, new, name in [('adaptive_ppo', 'crossflow', 'method'), ('bc', 'adaptive_ppo', 'original_learning'),
                                   ('bc', 'crossflow', 'new_learning')]:
                key = f'{seed}_{name}_{radio}'
                s, _, _, c = audit.compare(key, radio, paths[(f'{seed}_{ref}', radio)], paths[(f'{seed}_{new}', radio)], details=True)
                learning[key] = s; changes += c
            base = audit.binary(paths[(f'{seed}_bc', radio)], 'widths.bin', audit.WIRE)
            columns = ['batch', 'order', 'gateway', 'pos', 'width']
            for arm in study.ARMS:
                current = audit.binary(paths[(f'{seed}_{arm}', radio)], 'widths.bin', audit.WIRE)
                same = len(base) == len(current) and np.array_equal(base[columns], current[columns])
                behavior[f'{seed}_{arm}_{radio}'] = dict(grants_differ_from_bc=not same,
                         bc_grants=len(base), current_grants=len(current))
    save(ROOT / 'full_summary.json', report); save(ROOT / 'learning_pairs.json', learning)
    save(ROOT / 'behavior_change.json', behavior)
    audit.csvsave('full_flows.csv', flows); audit.csvsave('full_pairs.csv', pairs)
    audit.csvsave('changed_messages.csv', changes)
    save(ROOT / 'full_completion.json', dict(complete=True, expected=len(unique), completed=len(jobs),
         new_runs=sum(m['reused_from'] is None for m in jobs), all_messages_settled=True))


def training():
    costs, mechanisms, labels = {}, {}, []
    probability = []
    for seed in study.SEEDS:
        for arm in study.ARMS:
            key = f'{seed}_{arm}'
            logs = load(ROOT / key / 'training.json')
            assert len(logs) == study.UPDATES
            current = load(ROOT / 'initial_scans.json')[str(seed)]
            historical = {x['id']: dict(x, priority=1) for s in current.values() for x in s['failures']}
            bank, usage = list(historical.values()), {}
            update_rows = []
            physical, scans = {}, {}
            for log in logs:
                u = log['update']
                windows, reasons = study.choose_windows(u, bank, usage)
                assert windows == log['windows']
                for m in log['runs']:
                    physical[m['out']] = m
                    a = audit.ends(Path(m['out']))
                    normal = (a['born'] >= max(.5, m['window_start']) * 1e9) & (a['born'] < m['window_end'] * 1e9)
                    protected = normal & study.prev.protected_for(a, m['seed'])
                    bad = protected & ~audit.timely(a)
                    c = np.bincount(a['flow'][protected], minlength=50)
                    f = np.bincount(a['flow'][bad], minlength=50)
                    np.testing.assert_array_equal(c, m['flow_generated'])
                    np.testing.assert_array_equal(f, m['flow_misses'])
                    assert {int(x) for x in a['id'][bad]} == {x['id'] for x in m['failed_ids']}
                    labels.append(dict(group=key, update=u, radio=m['seed'], start=m['window_start'],
                                       decisions=m['logged_decisions'], protected_misses=int(f.sum())))
                    probability.append(m['probability_max_error'])
                candidate = {}
                for m in log['scan_runs']:
                    scans[m['out']] = m
                    candidate[str(m['seed'])] = study.scan_summary(m)
                assert candidate == log['candidate_scan']
                judgment = study.acceptance(current, candidate)
                assert judgment == log['guard']
                should_accept = log['candidate_parameter_changed'] and (arm == 'adaptive_ppo' or judgment['accept'])
                assert log['accepted'] == should_accept
                current_ids = {x['id'] for s in current.values() for x in s['failures']}
                candidate_ids = {x['id'] for s in candidate.values() for x in s['failures']}
                new_ids = candidate_ids - current_ids
                assert sorted(new_ids) == log['newly_observed_ids']
                for s in candidate.values():
                    for x in s['failures']:
                        historical[x['id']] = dict(x, priority=0 if x['id'] in new_ids else 1)
                if log['accepted']:
                    current = candidate
                assert current == log['accepted_scan']
                current_ids = {x['id'] for s in current.values() for x in s['failures']}
                bank = [dict(x, priority=0 if identity in new_ids else 1 if identity in current_ids else 2)
                        for identity, x in historical.items()]
                projection = log['learning']['projection']
                if projection:
                    assert projection['gradient_records'] <= 4 * log['decisions']
                update_rows.append(dict(update=u, accepted=log['accepted'],
                     candidate_losses=[len(candidate[str(r)]['failures']) for r in study.RADIOS],
                     accepted_losses=[len(current[str(r)]['failures']) for r in study.RADIOS],
                     new_risks=len(new_ids), repaired=sum(len(x['repaired']) for x in judgment['details']),
                     new_harmed=sum(len(x['newly_harmed']) for x in judgment['details']), projection=projection))
            costs[key] = dict(decisions=sum(x['decisions'] for x in logs),
                critic_records=sum(x['learning']['critic']['records_seen'] for x in logs),
                actor_records=sum(x['learning']['actor']['records_seen'] for x in logs),
                constraint_gradient_records=sum((x['learning']['projection'] or {}).get('gradient_records', 0) for x in logs),
                surrogate_screen_records=sum((x['learning']['projection'] or {}).get('screening_records', 0) for x in logs),
                training_runs=len(physical), scan_runs=len(scans),
                training_simulator_seconds=sum(x['seconds'] for x in physical.values()),
                scan_simulator_seconds=sum(x['seconds'] for x in scans.values()),
                training_prefix_decisions=sum(x['counts']['decisions'] for x in physical.values()) - sum(x['decisions'] for x in logs),
                scan_decisions=sum(x['counts']['decisions'] for x in scans.values()),
                update_wall_seconds=sum(x['seconds'] for x in logs))
            mechanisms[key] = dict(updates=update_rows, accepted_updates=sum(x['accepted'] for x in logs),
                 historical_risk_ids=sorted(historical), completed=load(ROOT / key / 'completed.json'))
    study.verify(True)
    save(ROOT / 'costs.json', costs); save(ROOT / 'mechanism.json', mechanisms)
    audit.csvsave('training_label_audit.csv', labels)
    save(ROOT / 'audit.json', dict(complete=True, training_labels_checked=len(labels),
         max_probability_error=max(probability), identity_acceptance_recomputed=True,
         adaptive_windows_recomputed=True, frozen_verified=True, full_resource_conservation=True,
         logging_transparency=load(ROOT / 'logging_transparency.json')['passed']))


def closeout():
    report = load(ROOT / 'full_summary.json'); behavior = load(ROOT / 'behavior_change.json')
    roles = {}
    for row in report.values():
        for role in row['roles']:
            roles.setdefault(role, []).append(row)
    judgments = {}
    for arm in study.ARMS:
        rows = [x for seed in study.SEEDS for x in roles[f'{seed}_{arm}']]
        protection = all(x['union_protection']['displaced'] == 0 and x['union_protection']['pair_displaced'] == 0
                         and x['primary']['normal']['unsent'] == 0 for x in rows)
        saved = [-x['primary']['resource_delta']['PUSCH_PRB_symbols_granted'] for x in rows]
        rate = float(np.mean(saved) / (study.FULL_END / 60) / 1272)
        nonzero = all(load(ROOT / f'{s}_{arm}/completed.json')['accepted_count'] > 0 and
                      load(ROOT / f'{s}_{arm}/completed.json')['differs_from_bc'] for s in study.SEEDS)
        changed = all(behavior[f'{s}_{arm}_{r}']['grants_differ_from_bc'] for s in study.SEEDS for r in study.RADIOS)
        judgments[arm] = dict(protection_passed=protection, all_area_saved=all(x > 0 for x in saved),
             mean_full_grants_saved_per_minute=rate, nonzero_learning=nonzero, actual_grants_changed=changed,
             expansion_passed=protection and all(x > 0 for x in saved) and rate >= 1 and nonzero and changed)
    elapsed = time.time() - load(ROOT / 'registration.json')['registered_epoch']
    save(ROOT / 'closeout.json', dict(complete=True, elapsed_seconds=elapsed, within_budget=elapsed <= 14400,
         arms=judgments, stop='No automatic expansion, fallback is not learning success.'))
    print('closeout', judgments, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['full', 'training', 'closeout'])
    args = p.parse_args(); globals()[args.stage]()
