from fractions import Fraction as F
from pathlib import Path
from time import monotonic
from .factorial import OUT as SOURCE,trial
from . import run as primary
from .run import evaluate,past_metadata,exact_values,summarize,engine
from .review import forecast_error
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha, plain
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..g8_relation_table_v1_2.run import restore
from ..stage8c4n.structure import safety
from ...model.config import load_model_config

OUT=BASE/'artifacts/g8_public_arrival_factorial_review_v1'


def main():
    assert not OUT.exists() and read(SOURCE/'decision.json')['execution_passed']
    frozen=dict(read(SOURCE/'delivery_manifest.json')['bindings']);verify(frozen)
    for path in (SOURCE/'delivery_manifest.json',Path(__file__)):
        frozen[path.relative_to(ROOT).as_posix()]=sha(path)
    write(OUT/'entry.json',dict(bindings=frozen,new_training=False,replay_indices=[0,39],public_query_indices=[0,32,64,96],G8_original=False))
    start=monotonic();replays=0
    try:
        model=load_model_config(require_verified_gates=False);answer=read(SOURCE/'analysis.json')
        bundles=read(engine.DRIFT/'private_tapes.json');all_rows={p:{} for p in ('1/10','1/5')}
        count=query_checks=histories=0;errors=[]
        for mode in ('A4','C8','A8','C4'):
            for p in all_rows:
                rows=[]
                for i in range(40):
                    if mode=='C4':path=engine.OUT/'runs'/p.replace('/','_')/'EC'/f'tape{i}.json'
                    elif mode=='A8':path=primary.OUT/'runs'/p.replace('/','_')/f'tape{i}.json'
                    else:path=SOURCE/'runs'/mode/p.replace('/','_')/f'tape{i}.json'
                    tr=read(path);rows.append(exact_values(tr))
                    if mode not in ('A4','C8'):continue
                    count+=1;assert tr['method']==mode and tr['nominal_probability']=='1/10'
                    assert tr['full_FLUSH'] and tr['decisions']==128 and tr['online_reference_calls']==0
                    for j,row in enumerate(tr['actions']):
                        obs,ctx=restore(row['observation'],row['context']);v=safety(model,obs,ctx,use_dominance=False)
                        assert list(v.actions)==row['actions'] and list(v.h_mask)==row['legal']
                        assert row['legal'][row['actions'].index(row['action'])] and all(f.tick<=ctx.tick for f in ctx.feedback_history)
                        if row['expected_vectors'] is None:
                            assert sum(row['legal'])==1;continue
                        histories+=1
                        if mode=='A4':assert row['forecast_history']==past_metadata(tr,obs,model)
                        else:assert not row['forecast_history'] and not row['forecasts'] and not row['forecast_sources']
                        vv=[tuple(map(F,z)) for z in row['expected_vectors']];cp={q.packet_id:q for q in ctx.candidates}
                        selected=min((k for k,ok in enumerate(row['legal']) if ok),key=lambda k:(vv[k][0]+vv[k][1],
                            cp[row['actions'][k]].deadline_tick if row['actions'][k]!='idle' else 10**30,row['actions'][k]))
                        assert row['action']==row['actions'][selected]
                        if j in (0,32,64,96):
                            problem,values,action,_=evaluate(model,obs,ctx,row['forecast_history'],mode)
                            assert engine.rational(values)==row['expected_vectors'] and action==row['action'];query_checks+=1
                    if i in (0,39):
                        new=trial(bundles[i]['worlds'][p],p,mode)
                        for key in ('metrics','packet_outcomes','decisions','full_FLUSH'):assert plain(new[key])==tr[key]
                        for a,b in zip(new['actions'],tr['actions']):
                            a=plain(a)
                            assert {k:v for k,v in a.items() if k not in ('online_ns','observation_ns')}=={k:v for k,v in b.items() if k not in ('online_ns','observation_ns')}
                        write(OUT/'replays'/mode/p.replace('/','_')/f'tape{i}.json',new);replays+=1
                all_rows[p][mode]=rows
        for p,mm in all_rows.items():
            for mode,rows in mm.items():
                before=mm['C4']
                for part,a,b in (('all',before,rows),('first_half',before[:20],rows[:20]),('second_half',before[20:],rows[20:])):
                    assert summarize(a,b)==answer['vs_C4'][p][mode][part]
            for a,b in (('A4','C4'),('A8','C8'),('C8','C4'),('A8','A4')):
                assert summarize(mm[b],mm[a])==answer['factor_pairs'][p][f'{a}_minus_{b}']
        assert count==160 and replays==8
        write(OUT/'decision.json',dict(review_passed=True,complete_new_traces=count,reused_previous_traces=160,
            full_business_integrals=True,all_factor_pairs_and_halves=True,causal_multi_action_histories=histories,
            public_query_recomputations=query_checks,registered_new_full_replays=replays,
            original_primary_A8_not_replaced=True,new_training=False,seconds=monotonic()-start,G8_original=False))
        print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:write(OUT/'failure.json',dict(error=repr(exc),registered_new_full_replays=replays));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()
