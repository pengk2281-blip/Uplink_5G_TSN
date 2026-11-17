"""Time the strictly label-free inference interface after its engineering audit."""
from time import perf_counter_ns
from statistics import median
from r20_6g_tsn.structured_rl.opportunity import JointOpportunity
from rl_training.stage8c4f_approximator import public_state,samples,Fitted,MODEL
from .experiment import rows_pred
from .common import *

def main():
    d=read(OUT/'dataset.json');fit=Fitted.load_diagnostic(OUT/'supervised_O1_diagnostic.pt',samples(d['development']+d['teacher']+d['supplement'],'O1'))
    comp=read(OUT/'comparison.json');selected=next(r for r in comp['results'] if r['target']=='O1' and r['model']==comp['selected_architecture'])
    event={r['id']:r for r in selected['corpora']['development']['events']};rows=[];index=0
    for t in read(DEV):
        for raw in read(OLD/f'forward/42/{t["id"]}.json')['rule']:
            ref=d['development'][index];index+=1;ob,ct,op=restore(raw);ex=[];cheap=[]
            for _ in range(3):
                begin=perf_counter_ns();JointOpportunity(MODEL).calculate(ob,ct);ex.append(perf_counter_ns()-begin)
                begin=perf_counter_ns();s=public_state(ob,ct)
                if len(ref['legal'])>1:
                    # Deliberately no target, G, DP Q, event result or trace field.
                    rows_pred(fit,[dict(id=ref['id'],group='inference-only',tick=ct.tick,features=s)],'O1')
                cheap.append(perf_counter_ns()-begin)
            exact=median(ex);approx=median(cheap);fb=event[ref['id']]['fallback']
            rows.append(dict(id=ref['id'],exact_ns=exact,causal_approx_ns=approx,hybrid_ns=approx+(exact if fb else 0),fallback=fb))
    write('label_free_timing.json',dict(rows=rows,three_repeats_median_per_state=True,
        exact_ns=stats(r['exact_ns'] for r in rows),causal_approx_ns=stats(r['causal_approx_ns'] for r in rows),
        hybrid_ns=stats(r['hybrid_ns'] for r in rows),
        mean_hybrid_reduction=1-sum(r['hybrid_ns'] for r in rows)/sum(r['exact_ns'] for r in rows),
        approximate_forward_requires_no_teacher_labels=True,supervised_refits=0,
        limitation='Same-host diagnostic wall-clock medians. Hybrid sums CV fallback calls; no formal G4 control or RAN deployment claim.'))
    print('Label-free mean hybrid reduction:',1-sum(r['hybrid_ns'] for r in rows)/sum(r['exact_ns'] for r in rows),flush=True)

if __name__=='__main__':main()
