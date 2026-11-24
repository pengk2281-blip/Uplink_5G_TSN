"""Separately registered, frozen-BC sampling/argmax mechanism comparison."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from tools import run_multistation_flow_risk as s
from tools import audit_multistation_flow_risk as a
from tools import audit_multistation_resource_rl as audit


def main():
    root=s.ROOT;regfile=root/'deployment_diagnostic_registration.json'
    frozen={str(p):s.HASH(p) for p in (root/'DEPLOYMENT_DIAGNOSTIC.md',Path(__file__),root/'init_73/bc.bin',s.BOX/'ResourceRL.exe')}
    if not regfile.exists():s.save(regfile,dict(registered_epoch=time.time(),frozen=frozen,radio=1811,rng=[11173,22273],main_deadline=s.load(root/'registration.json')['registered_epoch']+7200))
    reg=s.load(regfile)
    for p,h in reg['frozen'].items():assert s.HASH(Path(p))==h
    if reg['main_deadline']-time.time()<900:
        s.save(root/'deployment_diagnostic.json',dict(complete=False,reason='less than 900 seconds in inherited total budget'));return
    h=s.HASH(root/'init_73/bc.bin')
    original=next(x for x in s.load(s.PREV/'full_jobs.json') if x.get('model_sha256')==h and x['seed']==1811)
    def run(rng):
        out,m=s.b.run(f'deployment_bc73_sample_{rng}',1811,0,21600,model=root/'init_73/bc.bin',extra=True,sample=True,log=False,rng=rng,
            limit=max(1,reg['main_deadline']-time.time()))
        result,f,p=a.validation_compare(f'bc73_sample_{rng}',1811,out)
        return dict(rng=rng,run={**m,'out':str(out)},result=result),f,p
    rows=[];flows=[];pairs=[]
    base,f,p=a.validation_compare('bc73_argmax',1811,Path(original['out']))
    flows+=f;pairs+=p
    with ThreadPoolExecutor(max_workers=2) as pool:
        for row,f,p in pool.map(run,reg['rng']):rows.append(row);flows+=f;pairs+=p
    audit.csvsave('deployment_diagnostic_flows.csv',flows);audit.csvsave('deployment_diagnostic_pairs.csv',pairs)
    s.save(root/'deployment_diagnostic.json',dict(complete=True,deterministic=base,sampled=rows,finished_epoch=time.time(),
        interpretation='two frozen random realizations; not a safety probability estimate or primary v4 gain'))


if __name__=='__main__':main()
