"""Shared-trace control replay; executable reimplementation != faithful G5.

python -m r20_6g_tsn.experiments.run_core_baseline
"""
import hashlib
import json
from pathlib import Path
from ..baselines.fifo import FIFO
from ..baselines.edf import EDF
from ..baselines.fdrs_policy import PaperFDRS
from ..baselines.fdrs_contract import CONFIG_PATH
from ..adapters.gateway_offset_adapter import GatewayScheduledSimulator
from ..model.config import load_model_config
from ..scenarios.scenario_trace import load_scenarios

WORKSPACE=Path(__file__).resolve().parents[1]
BASE=WORKSPACE/'artifacts/stage5/core_fidelity'


def trained_policy(interpretation):
    directory=BASE/'training'/interpretation
    manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    checkpoint=directory/'last.pt'
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if sha(checkpoint)!=manifest['last_sha256'] or sha(CONFIG_PATH)!=manifest['contract_sha256']:
        raise ValueError('checkpoint or contract integrity failure')
    return PaperFDRS(interpretation,seed=42,checkpoint=checkpoint)


def replay_all():
    config=load_model_config();scenarios,trace_hash=load_scenarios(config)
    factories={'FIFO':FIFO,'EDF':EDF,
        'FDRS_A':lambda:trained_policy('interpretation_A'),
        'FDRS_B':lambda:trained_policy('interpretation_B')}
    reports={};checks=[]
    for scenario in scenarios:
        reports[scenario.name]={}
        for name,factory in factories.items():
            policy=factory();sim=GatewayScheduledSimulator(config,policy,scenario.outcome_mapping())
            if scenario.gateway_entries:
                sim.add_gateway_trace(scenario.packets,dict(scenario.gateway_entries))
            else:
                sim.add_trace(scenario.packets)
            sim.run();report=sim.report()
            report.update(scenario=scenario.name,scope=scenario.scope,scenario_trace_sha256=trace_hash,
                          checkpoint_origin='local conditional paper reimplementation' if name.startswith('FDRS') else None)
            if hasattr(policy,'samples'):
                report['policy_samples']=policy.samples
            reports[scenario.name][name]=report
            m=report['metrics']
            checks.append(dict(scenario=scenario.name,policy=name,
                full_denominator=m['generated']==len(scenario.packets) and m['on_time_fraction']==[m['on_time'],m['generated']],
                all_finalized=m['pending']==0,integer_ticks=all(type(e['tick']) is int for e in sim.log),
                no_illegal_gateway_action=m['invalid_gateway_actions']==0,
                resource_exclusive=all(len(d['decision']['packet_ids'])<=1 for d in sim.decisions),
                gateway_causality=all(d['context']['tick']>=d['context']['generation_tick'] for d in sim.gateway_decisions)))
    valid=all(all(v for k,v in check.items() if k not in ('scenario','policy')) for check in checks)
    return dict(passed=valid,scenario_count=len(scenarios),replay_count=len(checks),checks=checks,
        reports=reports,profile_sha256=config.profile_sha256,scenario_trace_sha256=trace_hash,
        fidelity_certified=False,policy_scope='FDRS chooses gateway offset; all use common FIFO radio except EDF sanity',
        frozen_trace_modified=False,performance_conclusions=False)


def main():
    result=replay_all();output=BASE/'replays';output.mkdir(parents=True,exist_ok=True)
    for case,policies in result['reports'].items():
        for name,report in policies.items():
            (output/f'{case}_{name}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    summary={k:v for k,v in result.items() if k!='reports'}
    summary['metrics']={case:{name:r['metrics'] for name,r in policies.items()} for case,policies in result['reports'].items()}
    (output/'comparison.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('checks','metrics')},ensure_ascii=False,indent=2))
    return 0 if result['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
