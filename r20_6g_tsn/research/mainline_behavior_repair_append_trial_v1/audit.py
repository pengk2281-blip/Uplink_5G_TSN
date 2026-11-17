"""Full-file independent state/event linkage; never calls the incremental decoder."""
import json
import math
from ..mainline_behavior_repair_timed_trial_v1.event_review import parse_events


def audit_cell(out,cell,normal):
    event_path=out/'telemetry'/f'{cell}.jsonl'
    state_path=out/'phases'/f'{cell}.jsonl'
    timing_path=out/'timing'/f'{cell}.json'
    summary=json.loads(timing_path.read_text(encoding='utf-8')) if timing_path.exists() else None
    event_raw=event_path.read_bytes();event_parts=event_raw.split(b'\n');event_tail=event_parts.pop()
    if normal:assert not event_tail,'normal worker has incomplete event tail'
    event_text=b''.join(line+b'\n' for line in event_parts).decode('utf-8')
    event_review=parse_events(event_text,normal,summary)
    lines=event_text.splitlines()
    if event_review['truncated_final_line']:lines=lines[:-1]
    events=[json.loads(line) for line in lines]
    # Reconstruct the expected state after every complete original event.
    stack=[];phase='preparation';active=False;expected={};closed=False;started=False
    for e in events:
        if e['kind']=='phase':
            phase=e['phase']
            if phase=='solver':
                assert not closed and not started,'solver restart'
                started=True
                active=True  # Clock origin is stored in the linked state, not in the phase event.
            elif phase in ('certificate','complete'):active=False
        elif e['kind']=='enter':
            stack.append(dict(id=e['id'],stage=e['stage'],since=e['since']))
        else:
            stack.pop()
            if e['stage']=='solver':active=False;closed=True
        expected[e['sequence']]=dict(phase=phase,stack=list(stack),solver_active=active,counts=e['counts'])
    raw=state_path.read_bytes();pieces=raw.split(b'\n');tail=pieces.pop()
    if normal:assert not tail,'normal worker has incomplete state tail'
    previous=None;origin=None;observed=[]
    for index,line in enumerate(pieces,1):
        assert 0<len(line)+1<=65536
        envelope=json.loads(line)
        assert set(envelope)=={'state_sequence','state'} and type(envelope['state_sequence']) is int
        assert envelope['state_sequence']==index
        s=envelope['state']
        assert set(s)=={'phase','stack','solver_active','solver_since','counts','counts_complete','last_sequence'}
        assert type(s['solver_active']) is bool and s['counts_complete'] is False
        assert type(s['last_sequence']) is int and s['last_sequence'] in expected
        exp=expected[s['last_sequence']]
        assert all(s[k]==exp[k] for k in ('phase','stack','solver_active','counts'))
        assert all(type(v) is int and v>=0 for v in s['counts'].values())
        if previous:
            assert previous['last_sequence']<=s['last_sequence']<=previous['last_sequence']+1
            assert set(previous['counts'])==set(s['counts'])
            assert all(s['counts'][k]>=v for k,v in previous['counts'].items())
        if s['solver_since'] is not None:
            assert type(s['solver_since']) in (float,int) and math.isfinite(s['solver_since'])
            if origin is None:origin=s['solver_since']
            assert origin==s['solver_since']
        else:assert origin is None
        if s['solver_active']:assert origin is not None
        previous=s;observed.append(s)
    assert len(tail)<65536
    if normal:
        assert observed and summary is not None and previous['phase']=='complete'
        assert previous['last_sequence']==len(events) and not previous['stack'] and not previous['solver_active']
        assert previous['counts']==summary['counts']
        cell_result=json.loads((out/'cells'/f'{cell}.json').read_text(encoding='utf-8'))
        assert previous['counts']==cell_result['counts']
    return dict(cell=cell,normal_return=normal,state_records=len(observed),event_records=len(events),
                partial_state_tail_bytes=len(tail),partial_event_tail_bytes=len(event_tail),last_state=previous,solver_since=origin,
                counts_are_lower_bounds=not normal,event_review=event_review)
