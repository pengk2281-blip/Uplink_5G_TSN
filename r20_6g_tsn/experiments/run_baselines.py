"""python -m r20_6g_tsn.experiments.run_baselines [--output DIR]."""
import argparse
import json
from pathlib import Path
from ..adapters.scheduler_adapter import ScheduledSimulator
from ..baselines.fifo import FIFO
from ..baselines.edf import EDF
from ..model.config import load_model_config
from ..scenarios.scenario_trace import load_scenarios

POLICIES = {'FIFO': FIFO, 'EDF': EDF}
WORKSPACE = Path(__file__).resolve().parents[1]


def replay(config, scenario, scheduler):
    simulator = ScheduledSimulator(config, scheduler, scenario.outcome_mapping())
    if scenario.gateway_entries:
        simulator.add_gateway_trace(scenario.packets, dict(scenario.gateway_entries))
    else:
        simulator.add_trace(scenario.packets)
    simulator.run()
    return simulator


def run_all(config=None, trace_path=None):
    config = load_model_config() if config is None else config
    scenarios, trace_hash = load_scenarios(config) if trace_path is None else load_scenarios(config, trace_path)
    reports = {}
    for scenario in scenarios:
        reports[scenario.name] = {}
        for name, factory in POLICIES.items():
            report = replay(config, scenario, factory()).report()
            report.update(scenario=scenario.name, scope=scenario.scope, scenario_trace_sha256=trace_hash,
                          seed=0, seed_scope='identity metadata only; no random sampling')
            reports[scenario.name][name] = report
    return {'profile_sha256': config.profile_sha256, 'scenario_trace_sha256': trace_hash,
            'policy_names': list(POLICIES), 'scenario_count': len(scenarios), 'reports': reports,
            'core_literature_baseline_migrated': False,
            'warning': 'FIFO/EDF sanity only; FDRS/AoS reference components are not full literature baselines'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=WORKSPACE/'artifacts/stage5/replays')
    parser.add_argument('--trace', type=Path)
    args = parser.parse_args(argv)
    results = run_all(trace_path=args.trace)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, policies in results['reports'].items():
        for policy, report in policies.items():
            (args.output/f'{name}_{policy}.json').write_text(
                json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    summary = {k: v for k, v in results.items() if k != 'reports'}
    summary['metrics'] = {name: {policy: result['metrics'] for policy, result in policies.items()}
                          for name, policies in results['reports'].items()}
    (args.output/'comparison.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'metrics'}, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
