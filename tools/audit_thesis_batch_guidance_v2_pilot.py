"""Audit sealed trial records, weights, budgets and stage gates. No execution."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import hashlib
import json
import math
import time

import torch

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE/'r20_6g_tsn'
OUT = ROOT/'artifacts/thesis_batch_guidance_v2_pilot'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    stamp = time.monotonic()
    result = read(OUT/'result.json')
    entry = read(OUT/'entry.json')
    cfg = read(ROOT/'configs/thesis_batch_guidance_v2_pilot.json')
    ledger = [json.loads(line) for line in (OUT/'executions.jsonl').read_text(encoding='utf-8').splitlines()]
    begins = [r for r in ledger if r['event'] == 'begin']
    complete = [r for r in ledger if r['event'] == 'physical_complete']
    ends = [r for r in ledger if r['event'] == 'job_end']
    index = read(OUT/'record_index.json')
    checks = {}
    def check(name,ok):
        checks[name] = bool(ok)
        if not ok:
            raise AssertionError(name)
    budget = result['budget']
    check('budget_prior54_and40',budget['started'] == 54+len(begins) and budget['physical_completed'] == 53+len(complete)
          and budget['elapsed_seconds_including_prior40'] >= 40)
    check('hard_caps',budget['started'] <= 1500 and budget['elapsed_seconds_including_prior40'] < 7200)
    check('no_failed_new_jobs',budget['new_job_errors'] == 0)
    check('unique_jobs_and_complete',len(begins) == len(complete) == len(ends) == len(index)
          and len({r['active'] for r in begins}) == len(begins))
    check('frozen_spec',sha(ROOT/'configs/thesis_batch_guidance_v2_pilot.json') == entry['config_sha256'])
    check('frozen_protocol',sha(ROOT/'docs/THESIS_BATCH_GUIDANCE_V2_PILOT_PROTOCOL.md') == entry['protocol_sha256'])
    check('execution_registration',sha(ROOT/'docs/THESIS_BATCH_GUIDANCE_V2_PILOT_EXECUTION_20261017.md') == entry['execution_registration_sha256'])
    check('frozen_executor',entry['executor_source_sha256'] == {p.name:sha(p) for p in (ROOT/'research/thesis_batch_guidance_v2_pilot').glob('*.py')})
    preparation = read(ROOT/'artifacts/thesis_batch_guidance_v2_pilot_preparation/freeze.json')
    check('all_prepared_hashes',all(sha(BASE/path) == value for path,value in preparation['hashes'].items()))
    categories = Counter()
    scenario_payloads = {}
    for name,summary in index.items():
        record = read(OUT/'records'/(name+'.json'))
        check('summary_'+name,record['summary'] == summary)
        reports,packets,decisions = record['reports'],record['packets'],record['decisions']
        scenario_key = (summary['namespace'],summary['session'])
        if scenario_key not in scenario_payloads:
            scenario_payloads[scenario_key] = read(OUT/'scenarios'/summary['namespace']/f'{summary["session"]}.json')
        scenario = scenario_payloads[scenario_key]
        check('same_trace_'+name,{p['packet_id'] for p in scenario['packets']} == {p['packet_id'] for p in reports})
        n = len(reports)
        d = sum(r['on_time'] for r in reports)
        check('terminal_'+name,n == len(packets) == summary['generated'] and d == summary['on_time']
              and Fraction(summary['raw_fraction']) == Fraction(d,n) and abs(summary['P_s']-d/n) < 1e-14)
        check('physical_'+name,d == sum(p['on_time'] for p in packets))
        for f,(fd,fn) in summary['flow_D_N'].items():
            rows = [r for r in reports if r['flow_id'] == f]
            check('flow_'+name+'/'+f,fn == len(rows) and fd == sum(r['on_time'] for r in rows)
                  and (summary['flow'][f] is None if not fn else abs(summary['flow'][f]-fd/fn) < 1e-14))
        attempted = sum(len(p['attempts']) for p in packets)
        check('resources_'+name,summary['attempts'] == attempted and summary['RB_symbols'] == 24*attempted
              and summary['report_bytes'] == 24*n)
        check('actions_'+name,all(tuple(step['chosen']) == tuple(step['actions'][step['choice']])
              and len({x for x in step['chosen'] if x is not None}) == sum(x is not None for x in step['chosen']) for step in decisions))
        for i,step in enumerate(decisions):
            raw = hashlib.sha256(f'THESIS_BATCH_GUIDANCE_V2_PILOT|policy|{summary["namespace"]}|{summary["session"]}|{summary["replicate"]}|{i}'.encode()).digest()
            expected_u = ((int.from_bytes(raw,'big') >> 203)+.5)/(2**53)
            if expected_u != step['quantile']:
                raise AssertionError('actual policy key changed: '+name)
        categories[f'{summary["namespace"]}/{summary["arm"]}/e{summary["episode"]:02d}'] += 1
    actual_updates = 0
    trained_episodes = {}
    reference = read(OUT/'reference.json')['raw_flow_reference']
    for seed in cfg['seeds']:
        for arm in cfg['arms']:
            logs = sorted((OUT/'updates'/str(seed)/arm).glob('*.json'))
            trained_episodes[f'{seed}/{arm}'] = len(logs)
            previous_sha = read(OUT/'checkpoints'/str(seed)/arm/'e00.json')['parameter_sha256']
            previous_dual = {f:0. for f in reference}
            for i,path in enumerate(logs,1):
                log = read(path)
                check('updates_'+str(path.relative_to(OUT)),log['episode'] == i and len(log['epochs']) == 4
                      and log['update_count'] == i*4 and log['before_sha256'] != log['after_sha256'])
                session = cfg['datasets']['train_ranges_by_seed'][str(seed)][0]+i-1
                training = index[f'train/{seed}/{arm}/e{i:02d}/{session}/r0']
                check('weight_chain_'+str(path.relative_to(OUT)),previous_sha == log['before_sha256'] == training['parameter_sha256']
                      and previous_dual == log['multipliers_before'])
                expected_components,expected_dual = {},{}
                for f,ratio in training['flow'].items():
                    q = -math.expm1(-(1966080-307200-1)/307200) if f.endswith('/E1') else 1.
                    expected_components[f] = 0. if ratio is None else (ratio-reference[f]+.01)/q
                    expected_dual[f] = previous_dual[f] if ratio is None else max(0.,previous_dual[f]+.05*(reference[f]-.01-ratio))
                lagrangian = training['P_s']+sum(previous_dual[f]*v for f,v in expected_components.items())
                check('public_constraint_reconstruction_'+str(path.relative_to(OUT)),
                      all(abs(expected_components[f]-log['constraint_components'][f]) < 1e-12 and
                          abs(expected_dual[f]-log['multipliers_after'][f]) < 1e-12 for f in reference)
                      and all(abs(v['terminal_lagrangian']-lagrangian) < 1e-12 for v in log['epochs']))
                previous_sha,previous_dual = log['after_sha256'],log['multipliers_after']
                actual_updates += 4
    check('actual_updates',actual_updates == budget['optimizer_updates'] == sum(result['update_counts'].values()))
    checkpoint_count = 0
    for path in (OUT/'checkpoints').rglob('*.pt'):
        with path.open('rb') as stream:
            state = torch.load(stream,weights_only=True)
        receipt = read(path.with_suffix('.json'))
        digest = hashlib.sha256()
        for name,value in state['model'].items():
            digest.update(name.encode())
            digest.update(value.cpu().numpy().tobytes())
        check('checkpoint_'+str(path.relative_to(OUT)),sha(path) == receipt['file_sha256'] and
              digest.hexdigest() == receipt['parameter_sha256'] == state['parameter_sha256'] and state['updates'] == state['episode']*4)
        checkpoint_count += 1
    if result['status'] == 'STOPPED_STAGE16_GATE':
        gate = read(OUT/'development_e16.json')
        check('stage16_stop',not gate['stage16_pass'] and all(e == 16 for e in trained_episodes.values())
              and result['final_episode'] == 16 and not result['confirmation_accessed']
              and result['scenario_counts']['confirmation'] == 0 and not (OUT/'scenarios/confirmation').exists())
    elif result['status'] == 'STOPPED_FINAL_DEVELOPMENT_GATE':
        check('final_development_stop',not read(OUT/'confirmation_gate.json')['passed'] and not result['confirmation_accessed'])
    else:
        check('confirmation_permitted',read(OUT/'confirmation_gate.json')['passed'] and result['confirmation_accessed'])
    check('preflight_and_first_real_update',read(OUT/'preflight.json')['passed'] and read(OUT/'actual_update_gate.json')['passed'])
    value = {'passed':True,'checks':len(checks),'budget':budget,'new_complete_records':len(index),
             'actual_updates':actual_updates,'checkpoint_count':checkpoint_count,'trained_episodes':trained_episodes,
             'categories':dict(categories),'source_result_sha256':sha(OUT/'result.json'),
             'audit_elapsed_seconds':time.monotonic()-stamp,'new_simulations':0,'new_updates':0}
    path = OUT/'review/audit.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(value,ensure_ascii=False))


if __name__ == '__main__':
    run()
