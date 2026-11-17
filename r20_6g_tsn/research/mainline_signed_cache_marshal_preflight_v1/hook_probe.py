"""Audit hook semantics in an isolated process; production globals stay intact."""
import sys
import marshal
from .numeric import cache_hash
from ..mainline_signed_risk_adapter_v1.constructor import cache_hash as original
from ..mainline_marshal_abi_guard_preflight_v1_1.loader import load

def main():
    module=load();events=[];denied=[False];mutate=[False];value={'key':b'key','J':b'before'}
    class AuditDenied(RuntimeError):pass
    def hook(name,args):
        if name!='marshal.dumps':return
        events.append((args[1],sorted(args[0]),args[0]['J']))
        if mutate[0]:value['J']=b'after'
        if denied[0]:raise AuditDenied('prospective audit refusal')
    sys.addaudithook(hook)
    for mode in ('normal','mutation','refusal'):
        results=[];records=[]
        for fn in (original,lambda v:cache_hash(v,module.candidate)):
            value['J']=b'before';mutate[0]=mode=='mutation';denied[0]=mode=='refusal';events.clear()
            try:answer=('ok',fn(value))
            except AuditDenied:answer=('error','AuditDenied')
            results.append(answer);records.append(list(events))
        assert results[0]==results[1] and records[0]==records[1] and len(records[0])==1
        assert records[0][0][0]==2 and records[0][0][2]==('PlainValue',b'before')
    print('AUDIT_NORMAL_MUTATION_REFUSAL_EQUIVALENT',flush=True)

if __name__=='__main__':main()
