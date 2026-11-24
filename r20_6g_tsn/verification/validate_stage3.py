"""Produce G3 evidence from an independent worksheet and separate comparisons.

Run from the repository root: python -m r20_6g_tsn.verification.validate_stage3
Use --write-evidence to record the failed/passed gate; nonzero never grants G4.
"""
import argparse
import ast
from dataclasses import asdict
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from .stage3_independent import compute, encode, read_profile

WORKSPACE = Path(__file__).resolve().parents[1]
ROOT = WORKSPACE.parent
ARTIFACTS = WORKSPACE / 'artifacts/stage3'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(encode(value), ensure_ascii=False, indent=2) + '\n',
                    encoding='utf-8', newline='\n')


def implementation_comparison(independent, profile_path):
    # This second phase cannot feed expectations back into compute().
    from ..g2_models import (radio_capacity, cqf_capacity, cqf_earliest_completion,
                            failure_probability, retry_opportunity)
    p = {key: item["value"] for key, item in read_profile(profile_path)["parameters"].items()}
    def d(value):
        value = Fraction(value)
        return Decimal(value.numerator) / value.denominator
    radio = radio_capacity(rbs=p["available_rb_budget"], symbols=p["transmission_symbols"],
        subcarriers_per_rb=p["subcarriers_per_rb"], modulation_order=p["modulation_order"],
        target_code_rate=d(p["target_code_rate"]), overhead_re_per_rb=p["overhead_re_per_rb"],
        tb_crc_bits=p["tb_crc_bits"], l2_overhead_bytes=p["l2_overhead_bytes"],
        packet_size_bytes=p["packet_size_bytes"])
    differences = {key: value - independent["radio"][key] for key, value in asdict(radio).items()}
    capacity = cqf_capacity(link_rate_mbps=d(p["tsn_link_rate_mbps"]), cycle_ms=d(p["cqf_cycle_ms"]),
        packet_size_bytes=p["packet_size_bytes"], l2_overhead_bytes=p["tsn_wire_overhead_bytes"],
        buffer_packets=p["cqf_buffer_capacity_packets"], gate_limit_packets=p["cqf_batch_capacity_packets"])
    differences["CQF_configured_packets_per_cycle"] = capacity - independent["CQF_capacity"]["configured_packets_per_cycle"]
    probability = failure_probability(tb_per=d(p["tb_error_probability"]))
    differences["TB_failure_probability"] = Fraction(probability) - independent["traffic_and_failure"]["failure_probability"]
    recorded = json.loads((WORKSPACE / "docs/execution_20260930/G2_review.json").read_text(encoding="utf-8"))
    bound_to_current = recorded.get("input_hashes", {}).get("configs/study_profile.json") == sha(profile_path)
    paths = recorded.get("paths", [])
    path_count_matches = len(paths) == p["max_attempts"]
    resolution = p["timebase_ticks_per_ms"]
    for index, name in enumerate(["first_success", "one_retry"][:p["max_attempts"]]):
        if index >= len(paths):
            continue
        item = independent[name]
        for ik, rk in [("total_ms", "total_ticks"), ("gateway_entry_ms", "gateway_entry_ticks"),
                       ("cqf_boundary_ms", "cqf_service_start_ticks"), ("completion_ms", "completion_ticks"),
                       ("deadline_margin_ms", "deadline_slack_ticks"), ("cqf_entry_margin_ms", "cqf_entry_margin_ticks")]:
            differences[name + "_" + rk] = paths[index][rk] - item[ik] * resolution
        for attempt, recorded_attempt in zip(item["attempts"], paths[index]["attempts"]):
            for ik, rk in [("tx_start_ms", "tx_start_ticks"), ("tx_end_ms", "tx_end_ticks"),
                           ("decode_ready_ms", "decode_ready_ticks"), ("feedback_ready_ms", "feedback_ready_ticks")]:
                differences[name + "_attempt" + str(attempt["attempt"]) + "_" + rk] = recorded_attempt[rk] - attempt[ik] * resolution
    cqf_path = dict(cycle_ms=d(p["cqf_cycle_ms"]), phase_ms=d(p["cqf_phase_ms"]),
                    hops=p["cqf_hops"], interhop_delay_ms=d(p["hop_forwarding_delay_ms"]))
    for case in independent["CQF_boundary_cases"]:
        output = cqf_earliest_completion(entry_ms=d(case["entry_ms"]), **cqf_path)
        differences["CQF_boundary_" + case["case"] + "_ms"] = Fraction(output) - case["completion_ms"]
    windows = [(d(w["start_ms"]), d(w["end_ms"])) for w in p["ul_resource_calendar"]]
    first = independent["first_success"]["attempts"][0]
    retry = retry_opportunity(tx_end_ms=d(first["tx_end_ms"]), decode_delay_ms=d(p["decode_delay_ms"]),
        feedback_delay_ms=d(p["ack_delay_ms"]), ue_preparation_ms=d(p["ue_preparation_ms"]),
        opportunities=windows, attempt_number=1, max_attempts=p["max_attempts"],
        deadline_ms=d(p["traffic_phases_ms"][0] + p["baseline_deadline_ms"]),
        post_radio_min_ms=d(p["forwarding_delay_ms"]), cqf_path=cqf_path)
    retry_matches = (retry is None if p["max_attempts"] == 1 else retry is not None)
    if retry is not None:
        differences["retry_start_serialization_ms"] = Fraction(retry[0]) - independent["one_retry"]["attempts"][1]["tx_start_ms"]
    return dict(passed=bound_to_current and path_count_matches and retry_matches
                and all(abs(value) <= Fraction(1, 10 ** 25) for value in differences.values()),
                differences=differences, G2_receipt_bound_to_current_profile=bound_to_current,
                path_count_matches=path_count_matches, retry_permission_matches=retry_matches,
                scope="Current profile; independent derivation completed before helpers/current G2 receipt are read")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-evidence', action='store_true')
    args = parser.parse_args(argv)
    frozen = WORKSPACE / 'configs/study_profile.json'
    independent = compute(frozen)
    # Persist independent findings BEFORE invoking any implementation helpers.
    write(ARTIFACTS / 'independent_calculations.json', independent)
    comparison = implementation_comparison(independent, frozen)
    snapshot = json.loads((ARTIFACTS / 'G3_entry_snapshot.json').read_text(encoding='utf-8'))
    legacy = {name: sha(ROOT / name) == expected for name, expected in snapshot['legacy_source_hashes'].items()}
    test = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', str(WORKSPACE / 'tests'), '-v'],
                          cwd=ROOT, text=True, capture_output=True)
    log_name = 'G3_tests.txt' if args.write_evidence else 'G3_last_tests.log'
    (ARTIFACTS / log_name).write_text(test.stdout + test.stderr, encoding='utf-8', newline='\n')
    worksheet_path = WORKSPACE / 'verification/stage3_independent.py'
    tree = ast.parse(worksheet_path.read_text(encoding='utf-8'))
    imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    imports += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
    isolation = set(imports) <= {'decimal', 'fractions', 'json', 'math', 'pathlib'}
    from ..check_migration import load_stage_status, verified_gate
    from ..validate_g2_readiness import assess_g2_inputs
    stages = load_stage_status()
    current = assess_g2_inputs()
    result = dict(gate='G3', date='2026-10-01', passed=False,
                  groups=independent['groups'], independent_script_stdlib_only=isolation,
                  independent_assertions_passed=independent['independent_calculations_passed'],
                  independent_assertion_count=len(independent['checks']),
                  implementation_comparison=comparison, legacy_source_integrity=legacy,
                  existing_tests=dict(passed=test.returncode == 0, returncode=test.returncode, log='artifacts/stage3/' + log_name),
                  current_G2_inputs_ready=current['profile_ready'], current_G2_errors=current['errors'],
                  current_NR_source_conditions_valid=independent['standard_applicability']['valid_standard_derivation'],
                  G1_verified=verified_gate(1, stages), G2_verified=verified_gate(2, stages),
                  need_G2_rollback=independent['need_G2_rollback'],
                  blockers=[c['name'] for c in independent['checks'] if not c['passed']] + current['errors'])
    result['passed'] = (isolation and independent['G3_mathematical_acceptance']
                        and independent['independent_calculations_passed'] and comparison['passed']
                        and all(legacy.values()) and test.returncode == 0
                        and result['G1_verified'] and result['G2_verified'] and current['profile_ready'])
    for label, ok in [('independent isolation', isolation), ('G1 evidence', result['G1_verified']),
                      ('G2 evidence', result['G2_verified']), ('implementation comparison', comparison['passed']),
                      ('original source integrity', all(legacy.values())), ('all tests', test.returncode == 0)]:
        if not ok:
            result['blockers'].append(label + ' is not valid/current')
    if args.write_evidence:
        paths = {'configs/study_profile.json', 'configs/source_registry.json',
                 'docs/MODEL_BOUNDARY.md', 'docs/EVENT_CONTRACT.md',
                 'docs/STAGE3_MANUAL_VERIFICATION.md', 'docs/execution_20260930/G2_review.json',
                 'docs/R16到Rel20_分阶段执行计划_20260930.md',
                 'verification/stage3_independent.py', 'verification/validate_stage3.py',
                 'artifacts/stage3/G3_entry_snapshot.json', 'artifacts/stage3/independent_calculations.json',
                 'artifacts/stage3/frozen_G2/configs/study_profile.json',
                 'artifacts/stage3/frozen_G2/docs/execution_20260930/G2_review.json',
                 'artifacts/stage3/G3_tests.txt', 'parameters.py', 'validate_g2_readiness.py', 'g2_models.py', 'check_migration.py',
                 'docs/G2_RECLOSURE_ASSUMPTIONS_V2.md', 'artifacts/reclosure_v2/entry/manifest.json'}
        paths.update({'verification/evaluate_g2_candidates.py', 'artifacts/reclosure_v2/candidate_comparison.json'})
        paths.update('tests/' + path.name for path in (WORKSPACE / 'tests').glob('*.py'))
        result['input_hashes'] = {name: sha(WORKSPACE / name) for name in sorted(paths)}
        write(ARTIFACTS / 'G3_review.json', result)
        stages['gates']['G3'] = dict(status='passed' if result['passed'] else 'blocked',
                                    evidence_path='artifacts/stage3/G3_review.json', evidence_sha256=sha(ARTIFACTS / 'G3_review.json'))
        write(WORKSPACE / 'docs/execution_20260930/stage_status.json', stages)
    print(json.dumps(encode(result), ensure_ascii=False, indent=2))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    sys.exit(main())
