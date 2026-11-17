"""Post-fit closed-form corner audit; does not replace O or refit a model."""
from .common import *

def main():
    d=read(OUT/'dataset.json');result={}
    for corpus in ('development','teacher','supplement'):
        cases=[]
        for r in d[corpus]:
            s=r['features']
            # Sum H_skip=0 over all known radio packets, not merely root actions.
            if sum(f[9] for f in s['flows'])!=0:continue
            base=[f[1] for f in s['flows']];errors=[]
            for a,j in enumerate(s['action_flow']):
                expected=base[:]
                if j>=0:expected[j]+=1-s['global_features'][8]
                errors.extend(abs(x-v[0]) for x,v in zip(expected,r['target'][a]))
            cases.append(dict(id=r['id'],nontrivial=r['strata']['nontrivial'],max_error=max(errors,default=0),
                all_future_known_service_H_skip_zero=True))
        result[corpus]=dict(states=len(cases),nontrivial_states=sum(c['nontrivial'] for c in cases),
            max_X_error=max((c['max_error'] for c in cases),default=0),rows=cases)
    write('analytic_corner_audit.json',dict(results=result,
        identity='If all currently known nonpending radio packets have H_skip=0, no packet can be served after skipping the root. X_ai=X_initial_i+(1-p)*1{root action belongs to i}; idle uses initial X. A root packet has no later retry in this case.',
        conditions='Frozen public calendar, all known packet H computed over same teacher domain, root legal packet, max two attempts, no exogenous downstream traffic.',
        availability_not_replaced=True,O_contract_unchanged=True,model_refits=0,
        interpretation='A causal analytic corner could anchor a future approximator; this audit does not count as a post-hoc improved model or rescue the preregistered C-O gate.'))
    print('Analytic X corner audit:',[(k,v['states'],v['nontrivial_states'],v['max_X_error']) for k,v in result.items()],flush=True)

if __name__=='__main__':main()
