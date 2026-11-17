"""Prospective finite repair diagnostic; one probe tape is not confirmation."""
import hashlib
import json
import os
import time
from pathlib import Path
from r20_6g_tsn.research import jf_r20_channel_aware_profile_runtime_repaired_v2 as R
from r20_6g_tsn.research import jf_r20_channel_aware_profile_formal_stage1_v1 as OLD
from r20_6g_tsn.research import jf_r20_constrained_e2e_action_value_bound_v1 as B

OUT=R.ROOT/'r20_6g_tsn/artifacts/profile_prediction_repair_probe_v2'
CLASSES=('A0','A1','B0','B1','E2')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'registration.json').exists():
        raise RuntimeError('Single execution only; inspect existing record before resume')
    started=time.perf_counter()
    inputs=[R.DEFAULT_FORMAL,R.DEFAULT_PROTOCOL,R.DEFAULT_AMENDMENT,R.DEFAULT_SRS_POPULATION,R.DEFAULT_LINK,R.DEFAULT_RECURRENT,R.DEFAULT_SEPARABILITY,Path(R.__file__),Path(OLD.__file__),Path(__file__),R.ROOT/'r20_6g_tsn/research/jf_r20_channel_aware_profile_comparator_repaired_v2.py']
    reg={'pid':os.getpid(),'classes':CLASSES,'development':['PRED_REPAIR_V2_DEV',2941100],'probe':['PRED_REPAIR_V2_PROBE',2951100],'replays':12,'prior_cost_charge_seconds':120,'new_work_budget_seconds':1080,'atomic_reserve_seconds':180,'primary':'corrected MPC versus frozen total-delivery-best fixed action; old MPC paired repair comparator','report':'all class rates, total count and differences; no significance or RL claims from one probe','no_harm_tolerance':0.001,'selection':'development total count then minimum class rate then sum rates then lower index','training':0,'hashes':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}}
    R.atomic_write(OUT/'registration.json',reg)
    print(json.dumps({'pid':os.getpid(),'registered':True}),flush=True)
    f,p,a,s,l,c,z=[R.load(x) for x in inputs[:7]]
    m=R.profile_metadata(z,p); curves=R.load_floor_curves(m)
    prior,probs=R.fixed_population_prior(a,p,l,m,curves)
    def run(label,namespace,tape,module,method):
        if time.perf_counter()-started+180>1080:
            raise TimeoutError('Cumulative budget: stop before next replay')
        result,d=module.simulate_replay(namespace,tape,method,'BETA10000',f,p,a,s,l,c,m,curves,prior,probs)
        cont=R.ENDPOINT.generation_epoch_contributions(result,30720,1000)
        row={'contributions':cont,'diagnostics':d}
        row['summary']=B.combined_summary([row],CLASSES)
        R.atomic_write(OUT/(label+'.json'),row)
        print(json.dumps({'completed':label,'elapsed':time.perf_counter()-started}),flush=True)
        return row
    try:
        dev={i:[run('dev_'+str(i),'PRED_REPAIR_V2_DEV',2941100,R,R.method_spec('fixed',i))] for i in range(9)}
        anchor,summary=B.choose_anchor(dev,CLASSES)
        R.atomic_write(OUT/'anchor.json',{'action':anchor,'summary':summary})
        rows={}
        for label,module,method in [('fixed',R,R.method_spec('fixed',anchor)),('old_mpc',OLD,OLD.method_spec('mpc')),('repaired_mpc',R,R.method_spec('mpc'))]:
            rows[label]=run(label,'PRED_REPAIR_V2_PROBE',2951100,module,method)
        out={'decision':'REPAIR_DIAGNOSTIC_COMPLETE_NOT_CONFIRMATION','anchor':anchor,'summaries':{k:v['summary'] for k,v in rows.items()},'elapsed':time.perf_counter()-started,'training':0}
        out['repaired_minus_fixed']={k:rows['repaired_mpc']['summary'][k]-rows['fixed']['summary'][k] for k in (*CLASSES,'TOTAL')}
        out['repaired_minus_old']={k:rows['repaired_mpc']['summary'][k]-rows['old_mpc']['summary'][k] for k in (*CLASSES,'TOTAL')}
        R.atomic_write(OUT/'results.json',out)
    except Exception as e:
        R.atomic_write(OUT/'failure.json',{'error':repr(e),'elapsed':time.perf_counter()-started,'scientific_conclusion':False})
        raise

if __name__=='__main__':
    main()
