"""Replay released probe only; no policy changes or new business tapes."""
import json, math, time
from collections import Counter
from dataclasses import asdict
from r20_6g_tsn.research import jf_r20_channel_aware_profile_runtime_repaired_v2 as R
from r20_6g_tsn.research import jf_r20_channel_aware_profile_comparator_repaired_v2 as C
from r20_6g_tsn.research import jf_r20_constrained_e2e_action_value_bound_v1 as B

def main():
    start=time.perf_counter()
    out=R.ROOT/'r20_6g_tsn/artifacts/profile_repair_mechanism_diagnostic'
    out.mkdir(exist_ok=True)
    p,a,s,l,c,z=[R.load(x) for x in [R.DEFAULT_PROTOCOL,R.DEFAULT_AMENDMENT,R.DEFAULT_SRS_POPULATION,R.DEFAULT_LINK,R.DEFAULT_RECURRENT,R.DEFAULT_SEPARABILITY]]
    f=R.load(R.DEFAULT_FORMAL); m=R.profile_metadata(z,p); curves=R.load_floor_curves(m)
    prior,probs=R.fixed_population_prior(a,p,l,m,curves)
    scores=[]; original=R.select_short_belief_mpc
    def observe(*args,**kwargs):
        result=original(*args,**kwargs)
        candidates,epoch,protocol=args[:3]
        vals=[asdict(C.score_action(candidates,act,epoch+1,protocol)) for act in C.action_vectors(protocol)]
        scores.append({'epoch':epoch,'selected':result[0],'first_scores':vals,'candidate_counts':dict(Counter(x.pool for x in candidates))})
        return result
    R.select_short_belief_mpc=observe
    records={}
    for label,method in [('fixed',R.method_spec('fixed',0)),('repaired_mpc',R.method_spec('mpc'))]:
        result,d=R.simulate_replay('PRED_REPAIR_V2_PROBE',2951100,method,'BETA10000',f,p,a,s,l,c,m,curves,prior,probs)
        cont=R.ENDPOINT.generation_epoch_contributions(result,30720,1000)
        saved=R.load(R.ROOT/f'r20_6g_tsn/artifacts/profile_prediction_repair_probe_v2/{label}.json')
        assert json.loads(json.dumps(cont))==saved['contributions']
        a1=[x for x in result.messages.values() if x.spec.class_id=='A1']
        records[label]={'a1_messages':len(a1),'a1_gateway':sum(x.gateway_entry_tick is not None for x in a1),'a1_delivered':sum(x.delivery_tick is not None for x in a1),'a1_attempts':dict(Counter(x.fragments[0].attempts for x in a1)),'a1_failed':sum(x.fragments[0].failed for x in a1),'a1_data':dict(Counter((x['profile_id']+':'+str(x['success'])) for x in result.data_log if result.messages[x['message_id']].spec.class_id=='A1')),'same_as_saved':True}
    kernel=R.KeyedChannelSrsKernel(p,l,'PRED_REPAIR_V2_PROBE',2951100)
    ue='periodic-flow-A1'; sinrs=[10*math.log10(kernel.ue_static(ue).average_srs_sinr_linear*abs(kernel.true_channel(ue,t))**2) for t in range(1005)]
    records['a1_channel']={'static':asdict(kernel.ue_static(ue)),'sinr_min':min(sinrs),'sinr_max':max(sinrs),'profile_success_range':{pid:[min(R.tb_success(curves[pid],x,int(m[pid]['code_blocks'])) for x in sinrs),max(R.tb_success(curves[pid],x,int(m[pid]['code_blocks'])) for x in sinrs)] for pid in m}}
    records['scores']=scores; records['prior_probabilities']=probs; records['elapsed']=time.perf_counter()-start
    R.atomic_write(out/'results.json',records)
    print(json.dumps({k:v for k,v in records.items() if k!='scores'},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
