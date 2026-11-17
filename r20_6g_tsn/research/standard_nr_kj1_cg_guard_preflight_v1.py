"""Targeted CG-protection supplement to the same bounded K-J1 preflight.

Preserves the first fixture source/result. No full fixture rerun, traffic,
controller, or business comparison. Fixes a concrete missing ledger guard.
"""
import hashlib
import json
from pathlib import Path
import time
import tracemalloc

from r20_6g_tsn.research.standard_nr_kj1_minimal_preflight_v1 import (
    ROOT, PARENT, FixtureCapability, Grant, NotQualified, TechnicalLedger,
    expect_reject, require, sha,
)


class CgProtectedTechnicalLedger(TechnicalLedger):
    def admit(self, grant):
        # DG cannot overlay an active preinstalled periodic CG. The unused B
        # position in odd epochs is publicly reusable, not private reclamation.
        active = grant.slot == 1 and grant.symbol == 2 and grant.width == 12 and (
            grant.rb == 0 or (grant.rb == 12 and grant.epoch % 2 == 0))
        require(not active, 'active_periodic_CG_reserved')
        return super().admit(grant)


def main():
    folder = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_minimal_preflight_v1_20261028'
    output = folder/'cg_guard_supplement.json'
    require(not output.exists(), 'CG_supplement_already_executed')
    first_path = folder/'results.json'
    first = json.loads(first_path.read_text(encoding='utf-8'))
    for p, h in first['input_sha256'].items():
        require(sha(ROOT/p) == h, 'original_preflight_input_changed')
    parent = json.loads(PARENT.read_text(encoding='utf-8'))
    capability = FixtureCapability(True, 1)  # Explicit technical input only.
    started = time.perf_counter(); tracemalloc.start()
    rows = []
    def grant(name, epoch, rb, symbol=2):
        return Grant(name, 4001, epoch, 1, symbol, rb, 12, 0, 0, epoch, 'first', 1)
    # Executable counterexample in the earlier, incompletely protected helper.
    TechnicalLedger(parent, capability).admit(grant('counterexample', 2, 0))
    for name, epoch, rb in [('even_A',2,0), ('even_B',2,12), ('odd_A',1,0)]:
        expect_reject(lambda name=name, epoch=epoch, rb=rb:
                      CgProtectedTechnicalLedger(parent, capability).admit(grant(name,epoch,rb)),
                      'active_periodic_CG_reserved')
        rows.append({'case':name,'DG_rejected':True})
    CgProtectedTechnicalLedger(parent, capability).admit(grant('odd_B_reuse',1,12))
    rows.append({'case':'odd_B_publicly_unused','DG_accepted':True})
    CgProtectedTechnicalLedger(parent, capability).admit(grant('other_data_unchanged',2,0,4))
    rows.append({'case':'non_CG_late_data','DG_accepted':True})
    elapsed = time.perf_counter()-started
    peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    require(first['elapsed_seconds']+elapsed <= 60, 'aggregate_engineering_wall_exhausted')
    require(max(first['python_traced_extra_peak_bytes'],peak) <= 128*1024*1024, 'aggregate_memory_exhausted')
    for p, h in first['input_sha256'].items():
        require(sha(ROOT/p) == h, 'original_preflight_input_changed_after_supplement')
    record = {
        'id':'STANDARD_NR_KJ1_CG_GUARD_TARGETED_SUPPLEMENT_V1_20261028',
        'decision':'PASS_TARGETED_CG_GUARD__FULL_RUNTIME_AND_E1_STILL_UNQUALIFIED',
        'reason':'Review found active periodic CG not pre-reserved in first helper; preserve that evidence and verify only the added guard.',
        'first_result_sha256':sha(first_path),
        'supplement_source_sha256':sha(Path(__file__)),
        'original_helper_counterexample_reproduced':True,
        'targeted_checks':rows,'all_targeted_checks_passed':True,
        'elapsed_seconds':elapsed,'python_traced_extra_peak_bytes':peak,
        'same_bounded_preflight_aggregate_compute_seconds':first['elapsed_seconds']+elapsed,
        'full_fixture_reruns':0,'new_business_or_channel_draws':0,'formal_comparisons':0,
        'original_inputs_unchanged':True,'adopted_capability_profile':None,
        'complete_runtime_qualified':False,'E1_execution_ready':False,
        'future_integration_requirement':'Use the CG-protected guard or equivalent checked logic; first helper alone does not establish periodic protection.'
    }
    output.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'decision':record['decision'],'targeted_checks':len(rows),
                      'aggregate_compute_seconds':record['same_bounded_preflight_aggregate_compute_seconds']}))


if __name__ == '__main__':
    main()
