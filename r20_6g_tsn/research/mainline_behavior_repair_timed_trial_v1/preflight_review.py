"""Independent data-free design review, including failures and redirection lifetimes."""
import ast
import copy
import json
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
import scipy.optimize._slsqp_py as py
from ..mainline_behavior_repair_trial_v1 import constructor as original,worker,review as source_review
from .common import *
from .telemetry import Recorder,MemorySink
from .event_review import parse_events
from .constructor import TimedConstructor


def reject(fn):
    try:fn()
    except (AssertionError,ValueError):return
    raise AssertionError('invalid evidence accepted')


def main():
    start=monotonic();plan=read(PLAN);end=start+plan['preflight_review_seconds']
    entry=read(DESIGN/'entry.json');verify(entry['bindings'],entry['external'])
    primary=read(DESIGN/'implementation_checks.json');assert primary['passed'] and primary['real_solver_calls']==0
    checks=[]
    # Handwritten records: independent of Recorder and the primary test fixtures.
    counts=dict(solver_calls=1,parameter_evaluations=1)
    events=[dict(sequence=1,kind='enter',id=1,parent=None,depth=0,stage='solver',since=100.,details={},counts=counts),
            dict(sequence=2,kind='enter',id=2,parent=1,depth=1,stage='slsqp_backend',since=102.,details={},counts=counts),
            dict(sequence=3,kind='exit',id=2,parent=1,depth=1,stage='slsqp_backend',seconds=7.,exclusive_seconds=7.,error=None,counts=counts),
            dict(sequence=4,kind='exit',id=1,parent=None,depth=0,stage='solver',seconds=12.,exclusive_seconds=5.,error=None,counts=counts)]
    encode=lambda ee:'\n'.join(json.dumps(e) for e in ee)+'\n'
    good=parse_events(encode(events));assert good['completed']['solver']['exclusive_seconds']==5
    assert sum(t['exclusive_seconds'] for t in good['completed'].values())==12
    checks.extend(['independent_handwritten_parent_arithmetic','inclusive_times_not_total'])
    for field,value in [('id',99),('parent',None),('depth',0),('seconds',1.),('exclusive_seconds',0.)]:
        bad=copy.deepcopy(events);bad[2][field]=value
        reject(lambda:parse_events(encode(bad)));checks.append('reject_corrupt_exit_'+field)
    bad=copy.deepcopy(events);bad[1]['sequence']=4;reject(lambda:parse_events(encode(bad)));checks.append('reject_nonsequential_events')
    bad=copy.deepcopy(events);bad[-1]['counts']={**bad[-1]['counts'],'parameter_evaluations':0}
    reject(lambda:parse_events(encode(bad)));checks.append('reject_decreasing_counts')
    partial=encode(events[:2])+'{"sequence":'
    p=parse_events(partial);assert p['truncated_final_line'] and p['pending'][-1]['stage']=='slsqp_backend' and p['counts_are_lower_bounds']
    checks.append('unreturned_backend_and_final_partial_line_are_incomplete')
    reject(lambda:parse_events(partial,normal=True));checks.append('partial_log_not_normal_completion')
    reject(lambda:parse_events(encode(events[:1])+'invalid\n'+encode(events[1:])));checks.append('interior_corruption_not_truncation')
    reject(lambda:parse_events(encode(events[:1])+'invalid\n'));checks.append('complete_malformed_line_rejected')
    # Exercise backend wrapping independently without a network or numerical constructor.
    obj=object.__new__(TimedConstructor);obj.observer=Recorder(MemorySink());obj.start=np.zeros(2305);obj.cfg=settings()
    sentinel=object();passed=[]
    def engine(*args,**kw):
        assert not kw and args[2] is obj.start
        passed.append(tuple(id(a) for a in args));args[11][...]=8;args[10][...]=3
        return sentinel
    def fake_min(*args,**kw):raise AssertionError('not needed by independent synthetic solve')
    def inherited(self):
        argv=[4,0,self.start,None,None,None,None,None,np.zeros((4,2306)),None,np.array(0),np.array(0)]
        argv.extend(np.array(0.) for _ in range(20))
        ids=tuple(id(a) for a in argv);answer=py.slsqp(*argv)
        assert passed[-1]==ids and int(argv[11])==8 and int(argv[10])==3
        return answer
    source=(original.minimize,py.slsqp,py._eval_constraint,py._eval_con_normals)
    # Patching only the synthetic inherited entry prevents all real solver calls.
    with patch.object(original.Constructor,'solve',inherited),patch.object(original,'minimize',fake_min),patch.object(py,'slsqp',engine):
        assert obj.solve() is sentinel
    assert source==(original.minimize,py.slsqp,py._eval_constraint,py._eval_con_normals)
    exit_event=[e for e in obj.observer.sink.events if e['kind']=='exit' and e['stage']=='slsqp_backend'][0]
    assert exit_event['after']==dict(mode_after=8,major_iteration_after=3)
    checks.extend(['backend_exact_object_references','inplace_mode_and_iteration_preserved','return_object_identity','bindings_restored_after_return'])
    def fail_engine(*a,**k):raise RuntimeError('independent injected backend failure')
    bad=object.__new__(TimedConstructor);bad.observer=Recorder(MemorySink());bad.start=obj.start;bad.cfg=obj.cfg
    with patch.object(original.Constructor,'solve',inherited),patch.object(original,'minimize',fake_min),patch.object(py,'slsqp',fail_engine):
        try:bad.solve()
        except RuntimeError:pass
        else:raise AssertionError('backend failure swallowed')
    assert source==(original.minimize,py.slsqp,py._eval_constraint,py._eval_con_normals)
    assert not bad.observer.stack and bad.observer.summary()['completed']['solver']['failed']==1
    checks.extend(['bindings_restored_after_backend_exception','failed_solver_not_silent_success'])
    # Unmodified worker and reviewer bodies are redirected only for their lifetime.
    from . import runtime,run
    output=[];phases=[];cell=cells()[0]
    dummy=dict(bindings={},external={})
    def writes(out,name,value):assert out==RUN;output.append(name)
    def original_publish(*a,**k):assert k['certified'] is False;return False
    def synthetic_worker(c):
        assert c==cell and worker.OUT==RUN
        worker.write('synthetic_worker.json',dict(passed=True));worker.save('synthetic_arrays.npz',dict(x=np.zeros(1)))
        worker.phase(cell,'preparation',dict(solver_calls=0))
        worker.phase(cell,'complete',dict(solver_calls=0))
        for fn in [lambda:worker.Learner.update(None),lambda:torch.optim.Adam.step(None),lambda:torch.save({},'forbidden.pt'),
                   lambda:worker.publish(None,None,certified=True)]:
            reject(fn)
        assert worker.publish(None,None,certified=False) is False
        phases.append(c)
    before=(worker.OUT,worker.write,worker.save,worker.phase,worker.Constructor,worker.Learner.update,torch.optim.Adam.step,torch.save)
    with patch.object(runtime,'runtime_entry',lambda:dummy),patch.object(runtime,'DiskSink',lambda c:MemorySink()),\
         patch.object(runtime,'write_at',writes),patch.object(runtime,'save_at',writes),\
         patch.object(worker,'main',synthetic_worker),patch.object(worker,'publish',original_publish):runtime.cell_main(cell)
    assert before==(worker.OUT,worker.write,worker.save,worker.phase,worker.Constructor,worker.Learner.update,torch.optim.Adam.step,torch.save)
    assert phases==[cell] and output==['synthetic_worker.json','synthetic_arrays.npz','timing/'+cell+'.json']
    checks.extend(['worker_IO_redirected_without_original_files','live_training_and_checkpoint_publication_blocked','worker_all_context_bindings_restored'])
    def synthetic_review():
        assert source_review.OUT==RUN;source_review.check_bindings({});source_review.write('synthetic_review.json',dict(passed=True))
    before=(source_review.OUT,source_review.write,source_review.check_bindings)
    with patch.object(runtime,'runtime_entry',lambda:dummy),patch.object(runtime,'write_at',writes),patch.object(source_review,'main',synthetic_review):runtime.review_main()
    assert before==(source_review.OUT,source_review.write,source_review.check_bindings)
    checks.append('independent_reviewer_positional_binding_check_and_IO_lifetime')
    # Resource supervisor uses its own child handle. All child operations are mocked.
    class Process:
        pid=999999
        def __init__(self,*a,**k):self.killed=False
        def poll(self):return -9 if self.killed else None
        def kill(self):self.killed=True
        def wait(self,timeout):assert self.killed;return -9
    for label,resource,phase,seconds,expected in [
        ('memory',settings()['worker_memory_bytes']+1,None,300,'WORKING_SET_LIMIT'),
        ('solver',0,dict(solver_active=True,solver_since=0),300,'HARD_SOLVER_TIME_LIMIT'),
        ('expired',0,None,0,'HARD_PHASE_TIME_LIMIT')]:
        directory=DESIGN/'synthetic_supervisor'/label
        if phase:write_at(directory,'phases/'+cell+'.json',phase)
        with patch.object(run,'RUN',directory),patch.object(run.subprocess,'Popen',Process),\
             patch.object(run,'working_set',lambda pid:resource),patch.object(run,'monotonic',lambda:1000.),\
             patch.object(run,'sleep',lambda seconds:(_ for _ in ()).throw(AssertionError('cap must stop immediately'))):
            outcome=run.bounded(['synthetic-owned-child'],seconds,label,cell)
        assert outcome['stop_reason']==expected and outcome['exit_code']==-9
        checks.append('owned_mock_child_'+label+'_stops')
    # No scientific settings or old scientific code modified by this adapter.
    tree=ast.parse(Path(__file__).with_name('constructor.py').read_text(encoding='utf-8'))
    keys={n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,str)}
    assert not {'ftol','maxiter','options','method','SLSQP'} & keys
    assert settings()==read(ROOT/read(PLAN)['frozen_trial_config']);checks.append('independent_original_options_and_limits_exactly_inherited')
    assert not RUN.exists();checks.append('no_real_attempt_directory_created')
    verify(entry['bindings'],entry['external']);deadline(end)
    result=dict(passed=True,checks=len(checks),check_names=checks,primary_checks=primary['checks'],
                independent_event_arithmetic=True,independent_synthetic_backend_and_adapters=True,
                numerical_constructor_or_research_network_called=False,real_solver_calls=0,
                real_worker_or_scientific_reviewer_called=False,simulated_backend_calls=2,simulated_child_processes=3,
                research_checkpoint_reads=0,research_updates=0,original_bindings_unchanged=True,seconds=monotonic()-start)
    write_at(DESIGN,'review.json',result)
    print(dict(passed=True,checks=len(checks),real_solver_calls=0,seconds=result['seconds']),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        write_at(DESIGN,'review_failure.json',dict(passed=False,type=type(error).__name__,message=str(error),real_solver_calls=0))
        raise
