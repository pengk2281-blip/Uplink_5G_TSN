"""Independent full-journal arithmetic and real-clock stop review; no main decoder."""
import ast
import json
import math
from time import monotonic
from .common import *


def decode(path,partial_allowed=False):
    data=path.read_bytes();pieces=data.split(b'\n');tail=pieces.pop()
    if tail and not partial_allowed:raise AssertionError('complete file has partial final record')
    result=[];previous=None
    for at,line in enumerate(pieces,1):
        packet=json.loads(line);assert packet['state_sequence']==at
        s=packet['state'];assert isinstance(s['phase'],str) and type(s['solver_active']) is bool
        assert type(s['last_sequence']) is int and s['last_sequence']>=0
        assert all(type(v) is int and v>=0 for v in s['counts'].values())
        if previous:
            assert previous['last_sequence']<=s['last_sequence']<=previous['last_sequence']+1
            assert set(s['counts'])==set(previous['counts']) and all(s['counts'][k]>=v for k,v in previous['counts'].items())
        if s['solver_active']:assert math.isfinite(s['solver_since'])
        result.append(s);previous=s
    return result,tail


def event_arithmetic(path):
    entries=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    stack=[];totals={}
    for sequence,e in enumerate(entries,1):
        assert e['sequence']==sequence
        if e['kind']=='enter':
            assert e['parent']==(stack[-1]['entry']['id'] if stack else None) and e['depth']==len(stack)
            stack.append(dict(entry=e,children=0.))
        elif e['kind']=='exit':
            f=stack.pop();assert e['id']==f['entry']['id'] and e['stage']==f['entry']['stage']
            assert e['seconds']>=0 and e['exclusive_seconds']==e['seconds']-f['children']
            if stack:stack[-1]['children']+=e['seconds']
            totals[e['stage']]=dict(inclusive=e['seconds'],exclusive=e['exclusive_seconds'])
        else:assert e['kind']=='phase'
    return entries,stack,totals


def main():
    start=monotonic();cfg=read(CONFIG);end=start+cfg['review_seconds'];entry=read(OUT/'entry.json')
    verify(entry['bindings'],entry['external']);p=read(OUT/'implementation_checks.json');assert p['passed']
    checks=[];states,tail=decode(OUT/'concurrent'/'phases'/'synthetic.jsonl')
    assert len(states)==208 and not tail and not states[-1]['solver_active'] and not states[-1]['stack']
    checks.extend(['full_208_statuses_independently_decoded','complete_normal_final_status'])
    assert states[2]==states[3] and states[2]['last_sequence']==3;checks.append('duplicate_linked_event_has_distinct_status_ids')
    for generation in range(1,201):
        s=states[generation+4];row=p['concurrent_records'][generation-1]
        assert row==dict(generation=generation,state_sequence=generation+5,event_sequence=generation+4,count=generation)
        assert s['last_sequence']==generation+4 and s['counts']==dict(solver_calls=1,synthetic_calls=generation)
        assert s['solver_active'] and s['solver_since']==100. and s['stack'][-1]['stage']=='slsqp_backend'
    checks.append('all_200_generation_counter_event_and_clock_bindings_recomputed')
    events,stack,totals=event_arithmetic(OUT/'concurrent'/'telemetry'/'synthetic.jsonl')
    assert len(events)==207 and not stack
    assert totals['solver']['inclusive']==sum(v['exclusive'] for v in totals.values())
    checks.extend(['full_207_events_parent_and_exclusive_times_independently_recomputed','inclusive_times_not_duplicated'])
    # All full state links agree with the corresponding original event counter snapshot.
    for state in states:assert state['counts']==events[state['last_sequence']-1]['counts']
    checks.append('every_status_link_agrees_with_full_event_counter_snapshot')
    stop=read(OUT/'child_blocked.json');original=scientific()
    child=OUT/'child_controls'/'blocked'
    pending,tail=decode(child/'phases'/'synthetic.jsonl',True)
    observed,stack,_=event_arithmetic(child/'telemetry'/'synthetic.jsonl')
    assert len(pending)==5 and len(observed)==4 and tail and not tail.endswith(b'\n')
    assert b'"solver_active":false' in tail
    assert len(stack)==2 and stack[-1]['entry']['stage']=='slsqp_backend'
    assert all(s['solver_since']==pending[1]['solver_since'] for s in pending[1:])
    origin=pending[1]['solver_since']
    assert stop['exit_code']!=0 and stop['stop_reason']=='HARD_SOLVER_TIME_LIMIT'
    assert stop['solver_seconds']==original['solver_seconds']==120
    assert stop['journal']['last_state']==pending[-1] and stop['journal']['partial_tail_bytes']==len(tail)
    assert stop['previous_solver_check_at']<origin+120<=stop['stop_observed_at']
    assert stop['sampled_peak_working_set_bytes']<=original['worker_memory_bytes']
    checks.extend(['real_clock_120_limit_inherited','stop_at_first_expired_observation',
        'partial_inactive_cannot_cancel_committed_origin','blocked_synthetic_backend_has_no_return',
        'owned_child_stop_and_sampling_limit_reviewed'])
    elapsed=stop['stop_observed_at']-origin
    assert elapsed==p['watchdog_solver_elapsed']
    checks.append('primary_watchdog_elapsed_independently_recomputed')
    normal=read(OUT/'child_normal.json');s,tail=decode(OUT/'child_controls'/'normal'/'phases'/'synthetic.jsonl')
    assert normal['exit_code']==0 and not normal['stop_reason'] and not tail and not s[-1]['stack'] and not s[-1]['solver_active']
    checks.append('actual_normal_child_closed_without_stale_status')
    error=read(OUT/'child_error.json');assert error['exit_code']!=0 and not error['stop_reason']
    corrupt=read(OUT/'child_corrupt.json');assert corrupt['stop_reason']=='STATUS_INTEGRITY_ERROR' and corrupt['exit_code']!=0
    checks.extend(['actual_worker_error_not_success','complete_bad_record_is_terminal'])
    # Independent handwritten parser expectations, without invoking StatusReader.
    fixture=OUT/'reader_controls'/'partial_inactive.jsonl';complete,tail=decode(fixture)
    assert len(complete)==3 and not tail and complete[0]['solver_active'] and not complete[1]['solver_active'] and complete[-1]['phase']=='complete'
    assert complete[0]['solver_since']==complete[1]['solver_since']==100.
    checks.append('partial_tail_control_eventually_completed_without_reset')
    bad=OUT/'reader_controls'/'bad_json.jsonl'
    try:decode(bad)
    except ValueError:pass
    else:raise AssertionError('independent bad JSON control accepted')
    checks.append('independent_bad_JSON_control')
    gap,_=decode(OUT/'reader_controls'/'origin_changed.jsonl')
    assert gap[0]['solver_since']!=gap[1]['solver_since'];checks.append('independent_origin_change_is_explicit')
    source=Path(__file__).with_name('transport.py').read_text(encoding='utf-8');tree=ast.parse(source)
    sink=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='AppendOnlySink')
    forbidden_methods={'replace','rename','unlink','truncate','seek'}
    assert not any(isinstance(n,ast.Attribute) and n.attr in forbidden_methods for n in ast.walk(sink))
    open_calls=[n for n in ast.walk(sink) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='open']
    assert len(open_calls)==2 and all(n.args[0].value=='xb' for n in open_calls)
    checks.extend(['append_sink_cannot_replace_or_truncate','exclusive_creation_prohibits_old_log_reuse'])
    tree=ast.parse(Path(__file__).with_name('supervision.py').read_text(encoding='utf-8'))
    assert not any(isinstance(n,ast.Constant) and n.value in ['SLSQP','ftol','maxiter','reward','critic'] for n in ast.walk(tree))
    assert original==read(ROOT/cfg['original_trial_config']);checks.append('scientific_options_and_limits_not_overridden')
    verify(entry['bindings'],entry['external']);deadline(end)
    result=dict(passed=True,checks=len(checks),check_names=checks,primary_checks=p['checks'],
        independent_status_parser=True,independent_event_arithmetic=True,real_clock_watchdog_elapsed=elapsed,
        watchdog_scheduling_overshoot=elapsed-120,all_200_records_recomputed=True,
        research_solver_calls=0,research_checkpoint_reads=0,research_network_calls=0,research_updates=0,
        old_sources_unchanged=True,seconds=monotonic()-start)
    write('review.json',result)
    print(dict(passed=True,checks=len(checks),watchdog_elapsed=elapsed,research_solver_calls=0,seconds=result['seconds']),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        write('review_failure.json',dict(passed=False,type=type(error).__name__,message=str(error),research_solver_calls=0))
        raise
