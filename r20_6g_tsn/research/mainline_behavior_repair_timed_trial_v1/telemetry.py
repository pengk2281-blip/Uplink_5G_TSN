"""Ordered nested timing, including unmatched backend entries after hard termination."""
import json
from time import monotonic
from .common import RUN


class DiskSink:
    def __init__(self,cell,out=RUN):
        self.log=out/'telemetry'/f'{cell}.jsonl';self.status=out/'phases'/f'{cell}.json'
        self.log.parent.mkdir(parents=True,exist_ok=True);self.status.parent.mkdir(parents=True,exist_ok=True)
        self.stream=self.log.open('x',encoding='utf-8')

    def event(self,value):
        self.stream.write(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n');self.stream.flush()

    def state(self,value):
        temp=self.status.with_suffix('.tmp')
        temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False),encoding='utf-8');temp.replace(self.status)

    def close(self):self.stream.close()


class MemorySink:
    def __init__(self):self.events=[];self.states=[]
    def event(self,value):self.events.append(json.loads(json.dumps(value)))
    def state(self,value):self.states.append(json.loads(json.dumps(value)))
    def close(self):pass


class Recorder:
    def __init__(self,sink,clock=monotonic):
        self.sink=sink;self.clock=clock;self.stack=[];self.sequence=0;self.frames=0
        self.solver_since=None;self.solver_active=False;self.phase='preparation';self.counts={};self.totals={}

    def attach(self,counts):self.counts=counts

    def state(self):
        self.sink.state(dict(phase=self.phase,stack=[dict(id=f['id'],stage=f['stage'],since=f['since']) for f in self.stack],
                             solver_active=self.solver_active,solver_since=self.solver_since,
                             counts=dict(self.counts),counts_complete=False,last_sequence=self.sequence))

    def event(self,kind,**fields):
        self.sequence+=1
        self.sink.event(dict(sequence=self.sequence,kind=kind,counts=dict(self.counts),**fields))
        self.state()

    def external_phase(self,name,counts):
        self.attach(counts);self.phase=name
        if name=='solver':self.solver_since=self.clock();self.solver_active=True
        elif name in ('certificate','complete'):self.solver_active=False
        self.event('phase',phase=name)

    def begin(self,stage,details=None):
        self.frames+=1;frame=dict(id=self.frames,stage=stage,since=self.clock(),children=0.,details=details or {})
        frame['parent']=self.stack[-1]['id'] if self.stack else None
        frame['depth']=len(self.stack)
        self.stack.append(frame)
        self.event('enter',id=frame['id'],parent=frame['parent'],depth=frame['depth'],stage=stage,since=frame['since'],details=frame['details'])
        return frame

    def end(self,frame,error=None,after=None):
        if not self.stack or self.stack[-1] is not frame:raise AssertionError('timing stack mismatched')
        elapsed=self.clock()-frame['since'];exclusive=elapsed-frame['children']
        if elapsed<0 or exclusive < -1e-9:raise AssertionError('non-monotone timing clock')
        self.stack.pop()
        if self.stack:self.stack[-1]['children']+=elapsed
        total=self.totals.setdefault(frame['stage'],dict(calls=0,failed=0,inclusive_seconds=0.,exclusive_seconds=0.))
        total['calls']+=1;total['failed']+=error is not None
        total['inclusive_seconds']+=elapsed;total['exclusive_seconds']+=max(0.,exclusive)
        if frame['stage']=='solver':self.solver_active=False
        self.event('exit',id=frame['id'],parent=frame['parent'],depth=frame['depth'],stage=frame['stage'],seconds=elapsed,
                   exclusive_seconds=max(0.,exclusive),error=error,after=after or {})

    def call(self,stage,fn,*args,details=None,after=None,**kwargs):
        frame=self.begin(stage,details)
        try:result=fn(*args,**kwargs)
        except BaseException as error:
            self.end(frame,type(error).__name__);raise
        self.end(frame,after=after() if after else None);return result

    def summary(self):
        return dict(events=self.sequence,completed=self.totals,
                    pending=[dict(id=f['id'],stage=f['stage'],since=f['since']) for f in self.stack],
                    solver_active=self.solver_active,solver_since=self.solver_since,
                    counts=dict(self.counts),counts_complete=not self.stack,
                    nested_inclusive_times_must_not_be_added=True)
