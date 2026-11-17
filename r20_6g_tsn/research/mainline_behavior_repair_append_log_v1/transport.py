"""Single-writer append-only journals and incremental, fail-closed status decoding."""
import json
import math
from pathlib import Path


class AppendOnlySink:
    def __init__(self,cell,out,record_limit=65536):
        self.log=Path(out)/'telemetry'/f'{cell}.jsonl'
        self.status=Path(out)/'phases'/f'{cell}.jsonl'
        self.log.parent.mkdir(parents=True,exist_ok=True);self.status.parent.mkdir(parents=True,exist_ok=True)
        self.events=self.log.open('xb',buffering=0)
        try:self.states=self.status.open('xb',buffering=0)
        except BaseException:self.events.close();raise
        self.state_sequence=0;self.record_limit=record_limit;self.failed=False

    def append(self,stream,value):
        if self.failed:raise OSError('append journal previously failed; continuation prohibited')
        try:
            raw=(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode('utf-8')
            if len(raw)>self.record_limit:raise ValueError('journal record exceeds frozen transport bound')
            if stream.write(raw)!=len(raw):raise OSError('short journal write; no retry')
            stream.flush()
        except BaseException:self.failed=True;raise

    def event(self,value):self.append(self.events,value)
    def state(self,value):
        sequence=self.state_sequence+1
        self.append(self.states,dict(state_sequence=sequence,state=value));self.state_sequence=sequence
    def close(self):
        try:self.events.close()
        finally:self.states.close()


class StatusReader:
    def __init__(self,path,record_limit=65536):
        self.path=Path(path);self.record_limit=record_limit;self.offset=0;self.tail=b''
        self.state_sequence=0;self.last=None;self.solver_start=None;self.active=False;self.closed_solver=False
        self.failed=False

    def accept(self,envelope):
        if set(envelope)!= {'state_sequence','state'} or type(envelope['state_sequence']) is not int:
            raise ValueError('invalid status envelope')
        if envelope['state_sequence']!=self.state_sequence+1:raise ValueError('status sequence gap or repeat')
        s=envelope['state']
        required={'phase','stack','solver_active','solver_since','counts','counts_complete','last_sequence'}
        if not isinstance(s,dict) or set(s)!=required:raise ValueError('invalid status fields')
        if not isinstance(s['phase'],str) or type(s['solver_active']) is not bool or type(s['counts_complete']) is not bool:
            raise ValueError('invalid phase/active fields')
        if type(s['last_sequence']) is not int or s['last_sequence']<0:raise ValueError('invalid linked event sequence')
        if not isinstance(s['stack'],list) or not isinstance(s['counts'],dict):raise ValueError('invalid stack/counters')
        for f in s['stack']:
            if set(f)!= {'id','stage','since'} or type(f['id']) is not int or not isinstance(f['stage'],str) or not math.isfinite(f['since']):
                raise ValueError('invalid pending frame')
        if not s['solver_active'] and any(f['stage'] in ['solver','slsqp_backend'] for f in s['stack']):
            raise ValueError('pending solver cannot cancel the watchdog')
        for value in s['counts'].values():
            if type(value) is not int or value<0:raise ValueError('invalid nonnegative counter')
        if self.last:
            if not self.last['last_sequence']<=s['last_sequence']<=self.last['last_sequence']+1:
                raise ValueError('linked event sequence changed illegally')
            old_stack=self.last['stack'];new_stack=s['stack']
            if s['last_sequence']==self.last['last_sequence']:
                if new_stack!=old_stack:raise ValueError('pending frames changed without an event')
            elif abs(len(new_stack)-len(old_stack))>1 or new_stack[:min(len(new_stack),len(old_stack))]!=old_stack[:min(len(new_stack),len(old_stack))]:
                raise ValueError('pending frame transition changed illegally')
            if set(s['counts'])!=set(self.last['counts']) or any(v<self.last['counts'][k] for k,v in s['counts'].items()):
                raise ValueError('counter changed illegally')
        since=s['solver_since']
        if since is not None and (type(since) not in [float,int] or not math.isfinite(since)):
            raise ValueError('invalid solver origin')
        if self.solver_start is not None and since!=self.solver_start:raise ValueError('solver clock reset rejected')
        if s['solver_active']:
            if since is None or self.closed_solver:raise ValueError('invalid activation or solver restart')
            if self.solver_start is None:self.solver_start=since
        elif self.active:self.closed_solver=True
        self.active=s['solver_active'];self.last=s;self.state_sequence=envelope['state_sequence']

    def poll(self):
        if self.failed:raise ValueError('status reader previously failed; continuation prohibited')
        try:return self.consume()
        except BaseException:self.failed=True;raise

    def consume(self):
        if not self.path.exists():
            if self.offset:raise OSError('status journal disappeared')
            return self.last
        with self.path.open('rb') as stream:
            stream.seek(0,2)
            if stream.tell()<self.offset:raise ValueError('status journal truncated')
            stream.seek(self.offset);fresh=stream.read()
        self.offset+=len(fresh);data=self.tail+fresh;pieces=data.split(b'\n');self.tail=pieces.pop()
        for line in pieces:
            if not line or len(line)+1>self.record_limit:raise ValueError('invalid complete status record size')
            self.accept(json.loads(line))
        if len(self.tail)>=self.record_limit:raise ValueError('status tail exceeds frozen bound')
        return self.last

    def expired(self,now,seconds):
        return self.active and self.solver_start is not None and now-self.solver_start>=seconds

    def finish(self,normal):
        self.poll()
        if normal and (self.tail or self.last is None or self.active or self.last['stack'] or self.last['phase']!='complete'):
            raise ValueError('normal return lacks complete closed status')
        return dict(records=self.state_sequence,bytes=self.offset,partial_tail_bytes=len(self.tail),
                    last_state=self.last,solver_since=self.solver_start,solver_active=self.active,
                    normal_return=normal,counts_are_lower_bounds=not normal)
