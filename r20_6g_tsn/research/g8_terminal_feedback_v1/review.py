from time import monotonic
from fractions import Fraction as F
import numpy as np
import torch

from .common import *
from .runtime import trial
from .run import cached
from ..g8_actual_continuation_v1.run import load,dump,same,TAPES
from ..g8_actual_continuation_v1.review import independent
from ..g8_relation_table_v1_2.run import restore
from ..stage8c4n.structure import safety
from ..g8_three_arm_mvp_v1.run import verify,seal
from ...model.config import load_model_config


def main():
    assert not REVIEW.exists() and read(EVAL/'decision.json')['execution_passed']
    frozen=dict(read(EVAL/'delivery_manifest.json')['bindings']);verify(frozen)
    write(REVIEW/'entry.json',dict(bindings=frozen,old_development=True,G8_original=False))
    start=monotonic();torch.set_num_threads(1)
    train_records=read(OUT/'training_records.json')
    assert len(train_records)==18
    for fold in (0,1):
        train_ids=set(read(train_file(fold))['training_indices'])
        test_ids=set(read(eval_file(fold))['evaluation_indices'])
        assert train_ids.isdisjoint(test_ids) and train_ids|test_ids==set(range(40))
        for seed in SEEDS:
            rr=[r for r in train_records if r['seed']==seed and r['fold']==fold]
            assert len(rr)==3 and len({r['initial_hash'] for r in rr})==1
            for r in rr:
                assert set(r['accessed_coordinate_ids'])<=train_ids
                assert r['queries']==(0 if r['arm']=='F' else 3600)
                ck=torch.load(checkpoint_path(r['arm'],seed,fold),map_location='cpu',weights_only=False)
                assert ck['training']==r and ck['updates']==(0 if r['arm']=='F' else 200)
                b=bundle(checkpoint_path(r['arm'],seed,fold))
                assert parameter_hash(b['policy'])==r['final_hash']
                if r['arm']=='F':assert r['initial_hash']==r['final_hash']
    model=load_model_config(require_verified_gates=False)
    tapes=read(TAPES)
    rows=read(EVAL/'evaluation.json')
    assert len(rows)==360 and len({(r['arm'],r['seed'],r['index']) for r in rows})==360
    checks=[];decodes=decisions=0
    for no,row in enumerate(rows):
        i=row['index'];fold=row['fold']
        payload=read(eval_file(fold))
        record=next(r for r in payload['records'] if r['index']==i)
        b=bundle(ROOT/row['weight_path'])
        assert sha(ROOT/row['weight_path'])==row['weight_sha256']
        units=[probability_units(b['policy'],x,b['mean'],b['std']) for x in record['features']]
        assert units==row['units']
        # Independent rational product of continuation/switch probabilities.
        mass=F(1);ww=[]
        for u in units:
            ww.append(mass*F(u,1<<20));mass*=F((1<<20)-u,1<<20)
        ww.append(mass)
        assert sum(ww)==1 and [str(w) for w in ww]==row['exact_branch_weights']
        for key in KEYS:
            assert sum(w*F(v[key]) for w,v in zip(ww,record['values']))==F(row['expected'][key])
        option=next((j for j,u in enumerate(units) if coins(row['seed'],i,j)<u),3)
        assert option==row['selected_option']
        tr=load(ROOT/row['trace_path']);assert sha(ROOT/row['trace_path'])==row['trace_sha256']
        same(tr,cached(record['references'][option]))
        value,u=independent(tr,tr['metrics']['accounting_tick'])
        assert value=={k:F(row['sampled_values'][k]) for k in KEYS}
        for fid,n in u.items():assert n==next(v['U_ticks'] for v in tr['metrics']['flows'] if v['flow']==fid)
        attempts={(a['packet_id'],a['number']):a for a in tr['radio_attempts']}
        assert len(attempts)==len(tr['actual_decodes'])==tr['metrics']['attempts']
        for event in tr['actual_decodes']:
            assert event['success']==tapes[i]['private_TB_outcomes'][event['packet_id']][event['attempt']-1]
        for rr in tr['actions']:
            obs,ctx=restore(rr['observation'],rr['context'])
            view=safety(model,obs,ctx,use_dominance=False)
            assert list(view.h_mask)==rr['legal'] and list(view.actions)==rr['actions']
            assert rr['action'] in {a for a,ok in zip(rr['actions'],rr['legal']) if ok}
            assert all(q['generation']<=ctx.tick for q in rr['history'])
            for f in ctx.feedback_history:
                assert f.tick<=ctx.tick and f.tick==attempts[f.packet_id,f.attempt]['feedback_tick']
        decodes+=len(attempts);decisions+=len(tr['actions'])
        checks.append(dict(arm=row['arm'],seed=row['seed'],index=i,passed=True))
        if (no+1)%90==0:print(dict(checked=no+1,total=360,seconds=round(monotonic()-start,3)),flush=True)
    selected=[next(r for r in rows if r['arm']==arm and r['seed']==seed and r['index']==i)
              for arm,seed,i in (('SV',42,0),('RL',42,39),('SV',44,39),('RL',44,0))]
    for r in selected:
        replay=trial(tapes[r['index']],bundle(ROOT/r['weight_path']),r['index'])
        same(replay,load(ROOT/r['trace_path']))
        dump(REVIEW/'replays'/f'{r["arm"]}_{r["seed"]}_tape{r["index"]}.json.gz',replay)
    write(REVIEW/'checks.json',checks)
    write(REVIEW/'decision.json',dict(review_passed=True,training_models=18,learning_updates=2400,
        logical_terminal_queries=43200,full_engine_traces=360,actual_decodes_checked=decodes,
        causal_decisions_checked=decisions,exact_policy_integrals=360,fixed_full_replays=4,
        seconds=monotonic()-start,new_confirmation=False,G8_original=False))
    seal(REVIEW,frozen)
    print(read(REVIEW/'decision.json'),flush=True)


if __name__=='__main__':main()
