from fractions import Fraction as F
from statistics import mean
from rl_training.stage8c4g_residual import Fit
from rl_training.stage8c4f_approximator import MODEL
from .common import *
from .data import source_states
from .profile import decide

def main():
    d=read(OUT/'dataset.json');result=[]
    for name in ('full','residual'):
        fit=Fit.load(OUT/(name+'_supervised_diagnostic.pt'),d['core'][:1]);rec=read(OUT/f'models/{name}.json')
        ex=max(f['calibration']['eX'] for f in rec['fits']);eu=max(f['calibration']['eU'] for f in rec['fits']);events=[]
        for corpus,rid,group,ob,ct,op,override in source_states():
            if corpus not in ('core','intervention'):continue
            a,level=decide(ob,ct,fit,ex,eu,override);scores=[sum(v.Z*x-(v.Y or 0)*u/v.contract.period**2 for x,u,v in zip(xx,uu,ob.flows)) for xx,uu in zip(op.X,op.U)]
            legal=[i for i,k in enumerate(op.legal_mask) if k];reg=max(scores[i] for i in legal)-scores[a]
            events.append(dict(id=rid,action=op.action_ids[a],level=level,exact_guidance_regret=reg,H_legal=op.legal_mask[a]))
        # Fold-specific trigger, held-family predictions. Uses training cal +
        # predictions only. Exact scores are consulted AFTER fallback decision.
        cv=[]
        for corpus in ('development','teacher'):
            preds=read(OUT/f'predictions/{name}_{corpus}.json');rows=d[corpus]
            for r in rows:
                s=r['features'];legal=r['legal'];fold=r['group'] if corpus=='development' else int(__import__('hashlib').sha256(r['group'].encode()).hexdigest()[:8],16)%5
                cal=next(f['calibration'] for f in rec['fits'] if f['corpus']==corpus and f['fold']==fold)
                p=preds[r['id']];gg=[sum(z*x-(y)*u for (x,u),z,y in zip(rr,s['Z'],s['Y_T'])) for rr in p]
                order=sorted(legal,key=lambda a:-gg[a]);env=cal['eX']*sum(s['Z'])+cal['eU']*sum(s['Y_T'])
                level='sole_H' if len(legal)==1 else 'exact_analytic' if r['analytic_exact'] else 'optimized_exact_fallback' if gg[order[0]]-gg[order[1]]<=2*env else 'empirical_model'
                # No mathematical interval certification occurs in timed roots;
                # CV audit here is the conservative no-certificate trigger.
                fb=level=='optimized_exact_fallback';rawreg=max(r['G'][a] for a in legal)-r['G'][order[0]]
                reg=0 if fb or level in ('exact_analytic','sole_H') else rawreg
                cv.append(dict(corpus=corpus,id=r['id'],level=level,raw_regret=rawreg,hybrid_regret=reg,high_raw_error=rawreg>.1+1e-8,fallback=fb))
        result.append(dict(target=name,core_interventions=events,H_legal_100=all(e['H_legal'] for e in events),
            core_100=all(e['exact_guidance_regret']==0 for e in events if e['id'].startswith('core/')),
            cv_events=cv,cv={c:dict(fallback_rate=mean(e['fallback'] for e in cv if e['corpus']==c),
                hybrid_top1=mean(e['hybrid_regret']<=1e-8 for e in cv if e['corpus']==c),
                high_errors=sum(e['high_raw_error'] for e in cv if e['corpus']==c),
                high_errors_caught=sum(e['high_raw_error'] and e['fallback'] for e in cv if e['corpus']==c)) for c in ('development','teacher')}))
    write('hybrid_audit.json',dict(results=result,teacher_only_evaluates_after_trigger=True,
        mathematical_guarantees_only_sole_H_and_analytic_or_valid_interval=True,learned_layer_calibration_is_empirical=True))
    print('4G hybrid core:',[(r['target'],r['core_100'],r['cv']) for r in result],flush=True)

if __name__=='__main__':main()
