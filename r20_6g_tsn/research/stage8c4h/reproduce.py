from .common import *
from .runtime import LeanReportedSimulator,metrics
from .run_rules import sha_bytes
from ..stage8c4.common import public_scenario
from ...model.config import load_model_config

def main():
    s=next(s for s in read(OUT/'development_V2_traces.json') if s['source_family']=='dev-joint')
    cc,pp=public_scenario(s);sim=LeanReportedSimulator(load_model_config(require_verified_gates=False),cc,
        s['private_TB_outcomes'],'B4',horizon=s['horizon_ticks']);sim.add_trace(pp);sim.run()
    original=next(r for r in read(OUT/'rule_summary.json') if r['rule']=='B4' and r['scenario']==s['id'])
    checks=dict(metrics_equal=canonical(metrics(sim))==canonical(original['metrics']),
        action_trace_equal=sha_bytes(canonical([(a['tick'],a['action']) for a in sim.scheduler.audit]))==original['action_hash'],
        physical_event_trace_equal=sha_bytes(canonical(sim.log))==original['event_hash'])
    write('deterministic_replay.json',dict(scenario=s['id'],checks=checks,passed=all(checks.values()),
        same_config_seed_trace=True,policy_checkpoint='none: rule',CPU_excluded_from_results=True))
    assert all(checks.values()),checks
    print('V2 repeat',checks,flush=True)

if __name__=='__main__':main()
