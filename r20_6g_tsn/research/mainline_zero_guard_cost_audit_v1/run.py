"""Primary tree subtraction over already sealed event records."""
import ast
from collections import Counter, defaultdict
from time import monotonic
from .common import ROOT, BASE, OUT, RUN, PLAN, PROTO, read, sha, check, verify, write, events


def analyze(cell, ev, sup):
    enters = {}; exits = {}; stack = []; last_counts = {}
    forbidden = ('research_live_commits', 'optimizer_step_calls', 'Learner_update_calls',
                 'checkpoint_saves', 'environment_replays', 'new_teacher_O_queries', 'held_out_semantic_reads')
    for sequence, event in enumerate(ev, 1):
        assert event['sequence'] == sequence
        for key, count in event['counts'].items():
            assert isinstance(count, int) and count >= last_counts.get(key, 0)
        assert all(event['counts'][key] == 0 for key in forbidden)
        last_counts = event['counts']
        if event['kind'] == 'enter':
            assert event['id'] not in enters
            assert event['parent'] == (stack[-1] if stack else None)
            assert event['depth'] == len(stack)
            enters[event['id']] = event; stack.append(event['id'])
        elif event['kind'] == 'exit':
            assert stack and stack.pop() == event['id']
            start = enters[event['id']]
            assert start['stage'] == event['stage'] and start['parent'] == event['parent']
            assert event['error'] is None and event['seconds'] >= 0
            exits[event['id']] = event
        else:
            assert event['kind'] == 'phase' and not stack
    assert [dict(id=k, stage=enters[k]['stage'], since=enters[k]['since']) for k in stack] == sup['last_phase']['stack']
    assert last_counts == sup['last_phase']['counts']
    assert len(ev) == sup['last_phase']['last_sequence']
    roots = [v for v in enters.values() if v['stage'] == 'solver']; assert len(roots) == 1
    root = roots[0]; completed = root['id'] in exits
    assert completed == (sup['stop_reason'] is None)
    begin = sup['last_phase']['solver_since']
    end = root['since'] + exits[root['id']]['seconds'] if completed else sup['stop_observed_at']
    assert begin <= root['since'] < end
    children = defaultdict(float)
    for key, event in exits.items():
        start = enters[key]
        if start['parent'] is not None:
            children[start['parent']] += event['seconds']
        assert abs(event['seconds'] - children[key] - event['exclusive_seconds']) < 1e-7
    stages = defaultdict(lambda: dict(calls=0, inclusive_seconds=0., exclusive_seconds=0.))
    majors = defaultdict(lambda: dict(calls=0, modes=Counter(), inclusive_seconds=0.))
    for key, event in exits.items():
        start = enters[key]
        if start['stage'] == 'solver' or start['since'] < begin or start['since'] + event['seconds'] > end + 1e-7:
            continue
        row = stages[start['stage']]; row['calls'] += 1
        row['inclusive_seconds'] += event['seconds']; row['exclusive_seconds'] += event['exclusive_seconds']
        if start['stage'] == 'slsqp_backend':
            major = majors[str(event['after']['major_iteration_after'])]
            major['calls'] += 1; major['modes'][str(event['after']['mode_after'])] += 1
            major['inclusive_seconds'] += event['seconds']
    assigned = sum(v['exclusive_seconds'] for v in stages.values())
    assert assigned <= end - begin + 1e-7
    pending = [dict(id=k, stage=enters[k]['stage'], since=enters[k]['since'],
                    observed_inclusive_seconds=end - enters[k]['since'],
                    completed_direct_child_seconds=children[k], not_additive_with_completed_children=True) for k in stack]
    return dict(cell=cell, completed=completed, window_start=begin, window_end=end, window_seconds=end-begin,
                returned_stages=dict(stages), returned_major_requests=dict(majors), pending=pending,
                returned_exclusive_seconds=assigned, unassigned_observation_seconds=end-begin-assigned,
                pending_native_calls=sum(v['stage']=='slsqp_backend' for v in pending),
                final_counts=last_counts, counts_are_lower_bounds=not completed,
                clock_scope='original recorded observations; instrumentation included; no new time measurement')


def source_findings():
    targets = {
        'binding': ('mainline_binding_guard_repair_v1_1/constructor.py', ('token', 'tree_digest', 'full_fields')),
        'risk': ('mainline_baseline_risk_cache_v1/constructor.py', ('signed_values',)),
        'signed': ('mainline_signed_risk_adapter_v1/constructor.py', ('bound', 'signed_J')),
        'projection': ('mainline_constraint_representation_adapter_v1/constructor.py', ('projection',)),
        'native_guard': ('mainline_zero_guard_adapter_v1/backend.py', ('check',))
    }
    rows = []
    for label, (relative, names) in targets.items():
        path = BASE/'research'/relative; code = path.read_text(encoding='utf-8'); tree = ast.parse(code)
        locations = {n.name: dict(start=n.lineno, end=n.end_lineno) for n in ast.walk(tree)
                     if isinstance(n, ast.FunctionDef) and n.name in names}
        assert set(locations) == set(names)
        rows.append(dict(label=label, path=path.relative_to(ROOT).as_posix(), sha256=sha(path), locations=locations))
    code = (BASE/'research'/targets['binding'][0]).read_text(encoding='utf-8')
    assert "marshal.dumps(value,2)" in code and "+marshal.dumps" in code
    return dict(sources=rows, observations=[
        'binary_binding includes full_fields token construction, marshal2 serialization, prefix concatenation and SHA256; subcomponent timings unavailable',
        'all complete basis and derived buffers are freshly read every callback; removing checks or caching a fingerprint is prohibited',
        'signed risk interval work and gradient coefficients share one observed stage; their separate costs are not recorded',
        'signed bound also rehashes complete caches and baseline data outside binary_binding; binding_guard exclusive time is not pure hashing',
        'constraint/Jacobian pack exclusive time includes projection, other uninstrumented callbacks and recording; it is not an isolated array-copy benchmark'
    ], selected_single_candidate='Preserve the exact marshal2 byte stream and digest while feeding prefix and serialized bytes separately to SHA256; eliminate only the full prefix-concatenation copy.',
       candidate_acceptance_requires_separate_frozen_synthetic_preflight=True,
       candidate_whole_binding_speedup_and_real_timeout_resolution='UNKNOWN')


def main():
    if OUT.exists(): raise FileExistsError('closed once; no overwrite/resume')
    begin=monotonic(); cfg=read(PLAN); end=begin+cfg['primary_seconds']
    parent=read(RUN/'delivery_manifest.json'); verify(parent,end)
    sources=[PLAN,PROTO,RUN/'delivery_manifest.json',*sorted(__import__('pathlib').Path(__file__).parent.glob('*.py'))]
    entry=dict(bindings={**parent['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in sources}},
               external=parent['external'], stage='READ_ONLY_SEALED_LOG_AUDIT', authorization='2026-10-11用户：继续推进工作',
               no_old_trial_resume=True)
    write('entry.json',entry)
    try:
        assert read(RUN/'decision.json')['status']=='FINITE_TRIAL_INCOMPLETE_STOPPED'
        rows=[analyze(cell,events(cell),read(RUN/'supervision'/(cell+'.json'))) for cell in cfg['cells']]
        source=source_findings(); verify(entry,end); check(end)
        write('analysis.json',dict(cells=rows,source_review=source,primary_seconds=monotonic()-begin,
             new_forward_calls=0,new_parameter_points=0,new_solver_calls=0,training_updates=0,
             research_checkpoint_semantic_reads=0,held_out_semantic_reads=0))
        files=sorted(p for p in OUT.rglob('*') if p.is_file())
        write('primary_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=entry['external']))
        print(dict(primary_completed=True,cells=len(rows),seed19_window_seconds=rows[-1]['window_seconds']),flush=True)
    except BaseException as error:
        write('failure.json',dict(phase='primary',error=repr(error),no_retry=True)); raise


if __name__=='__main__': main()
