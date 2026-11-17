"""Resume only the two groups missing fault receipts; no policy, model or source change."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from types import SimpleNamespace
from r20_6g_tsn.research import kj1_variable_event_bsr_v1 as J

def run():
    reg=J.read(J.OUT/'registration.json'); first=J.read(J.OUT/'execution.json')
    assert first['status']=='technical_error' and 'SrScopeExit' in first['error']
    selfpath=Path(J.__file__).resolve()
    for f,h in reg['dependencies'].items():
        p=(J.ROOT/f).resolve();raw=p.read_bytes()
        if p==selfpath:
            # Reconstruct the ORIGINAL frozen bytes with only the exception name reverted.
            nl=b'\r\n' if b'\r\n' in raw else b'\n'
            original=raw.replace(b'from r20_6g_tsn.research.standard_nr_kj1_sr_successor_v1 import SrScopeExit'+nl,b'')
            original=original.replace(b'except (SrScopeExit,TimeoutError)',b'except (S.SrScopeExit,TimeoutError)').replace(b'isinstance(error,SrScopeExit)',b'isinstance(error,S.SrScopeExit)')
            assert original!=raw and J.sha(original)==h, f
        else:assert J.sha(raw)==h,f
    class FaultFixture:
        prepared=False
        r=SimpleNamespace(tick=123,costs={})
        def prepare(self):raise J.SrScopeExit({'ue':19,'tick':125})
    fixture=J.run_arm(FaultFixture(),[],'UPPER')[0]
    assert fixture['status']=='SR_SCOPE_EXIT' and fixture['diagnostic']=={'ue':19,'tick':125}
    kept={};groups={}
    for ph in J.PHASES:
        k='D3_'+str(ph);files=list(J.OUT.glob(k+'_*.json.gz'))
        assert len(files)==5 and not list(J.OUT.glob('D2_'+str(ph)+'_*.json.gz'))
        kept.update({f.name:J.sha(f.read_bytes()) for f in files})
        groups[k]={m:J.read(J.OUT/f'{k}_{m}.json.gz')['status'] for m in J.K.METHODS}
    state=dict(status='running',groups=groups,original_execution=first,
               runner_original_sha=reg['dependencies'][str(selfpath.relative_to(J.ROOT)).replace(chr(92),'/')],
               runner_fixed_sha=J.sha(selfpath.read_bytes()),unchanged_D3_receipts=kept,
               repair='exception capture and missing receipt recovery only; complete D3 groups reused without recreation')
    p=J.OUT/'execution_recovery.json';J.save(p,state)
    try:
        with ProcessPoolExecutor(max_workers=2) as pool:
            for f in as_completed([pool.submit(J.group,('D2',ph)) for ph in J.PHASES]):
                k,st=f.result();state['groups'][k]=st;J.save(p,state,replace=True)
        for f,h in kept.items():assert J.sha((J.OUT/f).read_bytes())==h
        state['status']='finished';J.save(p,state,replace=True)
    except Exception as e:
        state.update(status='technical_error',error=repr(e));J.save(p,state,replace=True);raise
if __name__=='__main__':run()
