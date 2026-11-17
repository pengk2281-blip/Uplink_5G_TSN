"""Independent event arithmetic. Does not call Recorder or any numerical constructor."""
import json
import math


def parse_events(text,normal=False,summary=None):
    lines=text.splitlines();events=[];truncated=False
    for at,line in enumerate(lines):
        try:events.append(json.loads(line))
        except ValueError:
            if at!=len(lines)-1 or text.endswith('\n') or normal:
                raise AssertionError('corrupt complete/interior telemetry line')
            truncated=True
    stack=[];totals={};previous={};last_sequence=0;seen=set()
    for e in events:
        assert e['sequence']==last_sequence+1;last_sequence=e['sequence']
        for name,value in e['counts'].items():
            assert isinstance(value,int) and value>=previous.get(name,0)
        previous=dict(e['counts'])
        if e['kind']=='enter':
            assert e['id'] not in seen;seen.add(e['id'])
            assert e['parent']==(stack[-1]['event']['id'] if stack else None)
            assert e['depth']==len(stack)
            assert math.isfinite(e['since'])
            if stack:assert e['since']>=stack[-1]['event']['since']
            stack.append(dict(event=e,children=0.))
        elif e['kind']=='exit':
            assert stack and stack[-1]['event']['id']==e['id']
            f=stack.pop();assert e['parent']==f['event']['parent'] and e['stage']==f['event']['stage']
            assert e['depth']==f['event']['depth']
            duration=e['seconds'];exclusive=duration-f['children']
            assert math.isfinite(duration) and duration>=0 and exclusive>=-1e-9
            assert math.isclose(e['exclusive_seconds'],max(0.,exclusive),rel_tol=1e-12,abs_tol=1e-9)
            if stack:stack[-1]['children']+=duration
            total=totals.setdefault(e['stage'],dict(calls=0,failed=0,inclusive_seconds=0.,exclusive_seconds=0.))
            total['calls']+=1;total['failed']+=e['error'] is not None
            total['inclusive_seconds']+=duration;total['exclusive_seconds']+=max(0.,exclusive)
        else:assert e['kind']=='phase'
    if normal:assert not stack and not truncated and summary is not None
    if summary is not None:
        assert summary['events']==last_sequence and summary['counts']==previous
        assert summary['completed']==totals
        assert summary['counts_complete']==(not stack)
        assert summary['nested_inclusive_times_must_not_be_added'] is True
        assert [(p['id'],p['stage']) for p in summary['pending']]==[(f['event']['id'],f['event']['stage']) for f in stack]
    return dict(events=last_sequence,completed=totals,
                pending=[dict(stage=f['event']['stage'],since=f['event']['since']) for f in stack],
                last_counts=previous,truncated_final_line=truncated,
                counts_are_lower_bounds=bool(stack) or truncated)
