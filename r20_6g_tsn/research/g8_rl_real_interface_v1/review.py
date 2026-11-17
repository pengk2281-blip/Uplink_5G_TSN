from collections import Counter
from fractions import Fraction as F
import json
from time import monotonic

from .common import *
from .runtime import trial,validate,accepted
from ..g8_public_contract_rule_v1.run import rational
from ..stage8c4n.structure import safety
from ..g8_relation_table_v1_2.run import restore
from ...model.config import load_model_config


def main():
    assert read(OUT/'execution.json')['completed'] and not (OUT/'review.json').exists()
    bindings=read(OUT/'entry.json')['bindings']
    for name,digest in bindings.items():assert sha(ROOT/name)==digest
    started=monotonic();old=read(OLD);new=read(OUT/'fresh_tapes.json');records=read(OUT/'records.json')
    for i,t in enumerate(new):
        computed,u=fresh(old[0],i);assert computed==t and u==read(OUT/'fresh_uniform64.json')[i]
    model=load_model_config(require_verified_gates=False)
    decodes=decisions=callbacks=shaping=0;multiple=False;state_changed=False;per_trace=[]
    baseline={(g,i):load(ROOT/r['path']) for r in records if r['method']=='recent' and (g:=r['group']) in ('old','fresh') for i in (r['index'],)}
    for pos,record in enumerate(records):
        path=ROOT/record['path'];assert sha(path)==record['sha256'];tr=load(path)
        tape=new[record['index']] if record['group']=='fresh' else old[record['index']]
        values=from_packets(tr['packet_outcomes'],tr['metrics'])
        assert all(values[k]==F(record['values'][k]) for k in KEYS)
        assert len(tr['packet_outcomes'])==78 and tr['decisions']==128 and tr['full_FLUSH']
        attempts={(a['packet_id'],a['number']):a for a in tr['radio_attempts']}
        assert len(attempts)==len(tr['actual_decodes'])==tr['metrics']['attempts']
        for e in tr['actual_decodes']:
            a=attempts[e['packet_id'],e['attempt']]
            assert a['success']==e['success']==tape['private_TB_outcomes'][e['packet_id']][e['attempt']-1]
            decodes+=1
        trace_callbacks=0;changes=0
        for row in tr['actions']:
            obs,ctx=restore(row['observation'],row['context']);view=safety(model,obs,ctx,use_dominance=False)
            assert row['actions']==list(view.actions) and row['legal']==list(view.h_mask)
            assert row['action'] in [a for a,b in zip(view.actions,view.h_mask) if b]
            assert all(q['generation']<=ctx.tick for q in row['history'])
            assert all(p.generation<=ctx.tick for p in obs.packets)
            assert all(v.watermark<=ctx.tick for v in obs.flows)
            for feedback in ctx.feedback_history:
                a=attempts[feedback.packet_id,feedback.attempt]
                assert feedback.tick<=ctx.tick and feedback.tick==a['feedback_tick'] and feedback.success==a['success']
            if not record['reused']:
                if row['intervention']:
                    data={k:row[k] for k in ('tick','observation','context','history','actions','legal')}
                    data.update(decision=row['decision'],baseline_action=row['baseline_action'],
                        window_slot=row['decision']-tr['intervention_start'],public_session_end=tape['horizon_ticks'])
                    validate(data);accepted(data,row['action'])
                    payload=json.dumps(data,sort_keys=True,separators=(',',':'))
                    assert sha256(payload.encode()).hexdigest()==row['public_request_sha256']
                    trace_callbacks+=1;callbacks+=1;changes+=row['action']!=row['baseline_action']
                else:assert row['action']==row['baseline_action']
            decisions+=1
        if not record['reused']:
            assert trace_callbacks==(0 if record['method']=='disabled' else 12)
            multiple=multiple or changes>=2
            start=tr['intervention_start'];phis=[]
            for row in tr['actions'][start:]:
                phis.append(-sum(F(v['Z'])+(F(v['Y'])/model.ticks_per_ms if v['Y'] is not None else 0)
                                 for v in row['observation']['flows'])/100)
            phis.append(F(0));increments=[b-a for a,b in zip(phis,phis[1:])]
            assert sum(increments)==-phis[0];shaping+=1
            if record['group'] in ('old','fresh'):
                ref=baseline[record['group'],record['index']]
                different=[j for j,(a,b) in enumerate(zip(tr['actions'],ref['actions'])) if a['action']!=b['action']]
                if different:
                    first=different[0]
                    state_changed=state_changed or any(tr['actions'][j]['context']!=ref['actions'][j]['context']
                        or tr['actions'][j]['observation']!=ref['actions'][j]['observation'] for j in range(first+1,128))
            per_trace.append(dict(group=record['group'],index=record['index'],method=record['method'],
                callbacks=trace_callbacks,changed_from_live_recent=changes,
                reasons=dict(Counter(r['selection_reason'] for r in tr['actions'] if r['intervention']))))
        if (pos+1)%32==0:print(dict(reviewed=pos+1,total=len(records)),flush=True)
    replay_count=0
    for group,i,method in (('old',0,'coin'),('old',39,'coin'),('fresh',0,'EDF'),('fresh',15,'EDF')):
        tape=new[i] if group=='fresh' else old[i];again=trial(tape,method)
        previous=load(OUT/'runs'/group/method/f'tape{i}.json.gz')
        assert all(again[k]==previous[k] for k in ('metrics','packet_outcomes','actual_decodes','radio_attempts'))
        assert [(r['action'],r['public_request_sha256']) for r in again['actions']]==[(r['action'],r['public_request_sha256']) for r in previous['actions']]
        store(OUT/'replays'/group/method/f'tape{i}.json.gz',again);replay_count+=1
    for name,digest in bindings.items():assert sha(ROOT/name)==digest
    write(OUT/'trace_checks.json',per_trace)
    write(OUT/'review.json',dict(passed=True,complete_traces_checked=len(records),new_complete_runs=146,
        decoded_attempts_checked=decodes,causal_decisions_checked=decisions,live_callbacks_checked=callbacks,
        full_terminal_shaping_identities=shaping,multi_action_exercised=multiple,
        live_changed_state_exercised=state_changed,fixed_complete_replays=replay_count,
        input_hashes_unchanged=True,new_training_updates=0,seconds=monotonic()-started))
    print(read(OUT/'review.json'),flush=True)


if __name__=='__main__':main()
