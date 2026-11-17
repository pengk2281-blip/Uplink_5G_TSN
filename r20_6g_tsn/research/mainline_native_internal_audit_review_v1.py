"""Registered schema correction; the frozen, uninvoked review is preserved."""
from collections import Counter, defaultdict
from math import fsum, isfinite
from pathlib import Path
from time import monotonic
import json
from .mainline_native_internal_audit_v1 import common as c
from .mainline_native_internal_audit_v1 import review as frozen

PROTO = c.BASE / 'docs/MAINLINE_NATIVE_INTERNAL_AUDIT_REVIEW_V1_PROTOCOL.md'
REG = c.OUT / 'review_registration.json'


def mode_analysis():
    rows = []
    for cell in ('B4_seed42_cp0', 'B4_seed7_cp0', 'B4_seed19_cp0'):
        raw = (c.PARENT / 'telemetry' / (cell + '.jsonl')).read_bytes()
        assert raw.endswith(b'\n')
        events = [json.loads(v) for v in raw.splitlines()]
        starts = {v['id']: v for v in events if v['kind'] == 'enter'}
        completed = {v['id'] for v in events if v['kind'] == 'exit'}
        sums = defaultdict(float); counts = Counter(); majors = defaultdict(Counter)
        for event in events:
            if event['kind'] == 'exit' and event['stage'] == 'slsqp_backend':
                key = starts[event['id']]['details']['mode_before']
                sums[key] += event['seconds']; counts[key] += 1
                majors[str(event['after']['major_iteration_after'])][str(event['after']['mode_after'])] += 1
        # A separate ordered-stack algorithm checks pairing, nesting, and the
        # partition of RECORDED durations. It cannot reconstruct absent end times.
        stack = []; durations = defaultdict(list); other_counts = Counter()
        for sequence, event in enumerate(events, 1):
            assert event['sequence'] == sequence
            if event['kind'] == 'enter':
                assert event['depth'] == len(stack)
                assert event['parent'] == (stack[-1]['event']['id'] if stack else None)
                assert isfinite(event['since'])
                stack.append(dict(event=event, children=[]))
            elif event['kind'] == 'exit':
                frame = stack.pop(); before = frame['event']
                assert all(before[k] == event[k] for k in ('id', 'parent', 'depth', 'stage'))
                assert 'since' not in event
                seconds = event['seconds']; exclusive = event['exclusive_seconds']
                assert isfinite(seconds) and isfinite(exclusive) and seconds >= 0 and exclusive >= 0
                assert abs(exclusive - max(0., seconds - fsum(frame['children']))) <= 1e-8
                if stack: stack[-1]['children'].append(seconds)
                if before['stage'] == 'slsqp_backend':
                    key = before['details']['mode_before']
                    durations[key].append(seconds); other_counts[key] += 1
        assert counts == other_counts
        assert all(abs(sums[k] - fsum(durations[k])) <= 1e-8 for k in sums)
        pending = [v for v in events if v['kind'] == 'enter' and v['stage'] == 'slsqp_backend' and v['id'] not in completed]
        assert [v['id'] for v in pending] == [v['event']['id'] for v in stack if v['event']['stage'] == 'slsqp_backend']
        if cell != 'B4_seed19_cp0': assert not stack
        rows.append(dict(cell=cell, returned_seconds_by_entry_mode=dict(sums), returned_calls_by_entry_mode=dict(counts),
            request_modes_by_major={k: dict(v) for k, v in majors.items()}, pending=pending,
            no_saved_last_iterate_or_J=(cell == 'B4_seed19_cp0')))
    source = (c.NATIVE / 'slsqp_batched.f').read_text(encoding='utf-8')
    assert 'IF (mode) 260, 100, 220' in source and 'GO TO 130' in source and 'CALL lsq (m, meq, n , n3' in source
    result = dict(cells=rows, entry_mode0_or_minus1_enters_curvature_and_search_direction_chain=True,
        derivative_mode_does_not_identify_exact_hot_subroutine=True, mode1_follows_merit_linesearch_path=True,
        original_linear_feasibility_contract_not_current_full_interior_contract=True, current_global_feasibility='UNKNOWN',
        old_cp0_local_linear_witnesses_do_not_certify_current_joint_risk_norm_objective=True,
        new_solver_calls=0, new_policy_forwards=0, new_parameter_points=0, independent_sequence_pairing=True,
        duration_independent_aggregation=True, duration_measurements_independently_recovered=False,
        exit_timestamp_not_recorded=True, pending_interval_not_imputed=True)
    c.write_at(c.OUT, 'mode_audit.json', result)
    return result


def main():
    begin = monotonic(); budget = c.read(c.PLAN)['review_seconds']
    if REG.exists() or (c.OUT / 'review.json').exists() or (c.OUT / 'review_failure.json').exists():
        raise FileExistsError('one corrected review invocation; no retry')
    entry = c.read(c.OUT / 'entry.json')
    extra_files = [Path(__file__), PROTO, c.OUT / 'entry.json', c.OUT / 'build.json']
    extra = {p.relative_to(c.ROOT).as_posix(): c.sha(p) for p in extra_files}
    registration = dict(id='MAINLINE-NATIVE-INTERNAL-AUDIT-REVIEW-v1', bindings=extra,
        original_review_source_preserved=True, original_review_invocations=0,
        schema_mismatch_discovered_before_review=True, review_seconds=budget,
        correction='use recorded exit.seconds; independently check sequence and nesting, not absent exit.since',
        outcome_gates_changed=False, calls_or_inputs_changed=False, additional_native_calls=0)
    c.write_at(c.OUT, REG.name, registration)
    c.verify(extra, {})
    original_seal = frozen.seal

    def registered_seal(out, old_entry):
        assert out == c.OUT
        c.verify(extra, {})
        assert monotonic() - begin < budget
        review = c.read(out / 'review.json')
        review['schema_correction_registration'] = REG.relative_to(c.ROOT).as_posix()
        review['duration_measurements_independently_recovered'] = False
        review['seconds_including_registered_entry'] = monotonic() - begin
        # These new outputs are not sealed yet. Old sources and the original
        # entry remain untouched, and the supplement itself enters the manifest.
        (out / 'review.json').write_text(json.dumps(review, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        with (out / 'RESULTS.md').open('a', encoding='utf-8') as stream:
            stream.write('\n复核入口更正：原日志exit仅保存seconds和exclusive_seconds，不保存结束时间。已在调用复核前发现原入口误用exit.since；原源码及入口保持，原错误入口未运行。独立性限于序列配对、嵌套分解和记录值重汇总，不表示重建了一套独立时钟。未增加调用、改动输入或成功门槛。\n')
        augmented = dict(old_entry, bindings={**old_entry['bindings'], **extra})
        original_seal(out, augmented)

    frozen.mode_analysis = mode_analysis
    frozen.seal = registered_seal
    try:
        frozen.main()
    except BaseException as exc:
        c.write_at(c.OUT, 'review_failure.json', dict(error=repr(exc), no_retry=True, registration=REG.name))
        raise


if __name__ == '__main__': main()
