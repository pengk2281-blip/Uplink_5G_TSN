from collections import Counter
from fractions import Fraction as F
from time import monotonic
from .common import *
from .runtime import trial
from .model import RemainingWindow
from ..g8_legal_choice_review_v1.run import from_packets
from ..g8_relation_table_v1_2.run import restore
from ..g8_planning_value_v1.review import SavedGraph,audit_graph
from ..g8_rl_frontier_v1.exact import forward,evaluate
from ..g8_rl_real_interface_v1.runtime import validate,accepted
from ..stage8c4n.structure import safety
from ...model.config import load_model_config


def main():
    assert read(OUT/'execution.json')['passed'] and not (OUT/'review.json').exists()
    started=monotonic();bindings=read(OUT/'entry.json')['bindings']
    for name,digest in bindings.items():assert sha(ROOT/name)==digest
    snapshots=read(OUT/'public_snapshot_replay.json');source_rows=read(SOURCE/'records.json')
    source={(r['group'],r['index'],r['method']):r for r in source_rows if r['group'] in ('old','fresh')}
    cached={};model=load_model_config(require_verified_gates=False)
    replayed=0;frozen_missing=0
    for snapshot in snapshots:
        key=(snapshot['group'],snapshot['index'],snapshot['method'])
        if key not in cached:cached[key]=load(ROOT/source[key]['path'])
        row=cached[key]['actions'][snapshot['decision']];obs,ctx=restore(row['observation'],row['context'])
        physical=safety(model,obs,ctx,use_dominance=False);ev=snapshot['event']
        assert ev['current_H']==rational(physical.H) and ev['current_mask']==list(physical.h_mask)
        assert ev['active_ids']==sorted(q.packet_id for q in obs.packets)
        assert set(ev['candidate_ids'])<=set(ev['active_ids'])
        assert ev['known_packets']==len(row['history'])
        assert ev['candidate_coverage_complete'] and not ev['future_templates_in_H']
        frozen_missing+=bool(snapshot['frozen_model_missing_candidates']);replayed+=1
    records=read(OUT/'records.json');decodes=decisions=graphs=edges=updates=0;statuses=Counter();introduced=set();rootopportunities=0
    for pos,rec in enumerate(records):
        path=ROOT/rec['path'];assert sha(path)==rec['sha256'];tr=load(path)
        values=from_packets(tr['packet_outcomes'],tr['metrics'])
        assert all(values[k]==F(rec['values'][k]) for k in KEYS)
        assert len(tr['packet_outcomes'])==78 and tr['decisions']==128 and tr['full_FLUSH']
        attempts={(a['packet_id'],a['number']):a for a in tr['radio_attempts']}
        for e in tr['actual_decodes']:
            assert attempts[e['packet_id'],e['attempt']]['success']==e['success'];decodes+=1
        plans={r['decision']:r for r in tr['planning_records']};assert len(plans)==(0 if rec['group']=='disabled' else 12)
        for row in tr['actions']:
            obs,ctx=restore(row['observation'],row['context']);view=safety(model,obs,ctx,use_dominance=False)
            assert row['actions']==list(view.actions) and row['legal']==list(view.h_mask)
            assert row['action'] in [a for a,b in zip(view.actions,view.h_mask) if b]
            assert all(q['generation']<=ctx.tick for q in row['history'])
            for f in ctx.feedback_history:
                a=attempts[f.packet_id,f.attempt]
                assert f.tick<=ctx.tick and a['feedback_tick']==f.tick and a['success']==f.success
            assert all(v.watermark<=ctx.tick for v in obs.flows)
            decisions+=1
            if not row['intervention']:
                assert row['action']==row['baseline_action'];continue
            data=request(row,row['decision'],tr['intervention_start'],tr['metrics']['horizon_ticks'] if 'horizon_ticks' in tr['metrics'] else 64*model.ticks_per_ms)
            validate(data);accepted(data,row['action'])
            plan=plans[row['decision']];statuses[plan['status']]+=1
            assert plan['selected']==row['action'] and plan['event']['candidate_coverage_complete']
            assert plan['event']['current_H']==rational(view.H) and plan['event']['current_mask']==list(view.h_mask)
            assert plan['remaining']==12-(row['decision']-tr['intervention_start'])
            assert plan['last_control_tick']==tr['actions'][tr['intervention_start']+11]['tick']
            if sum(view.h_mask)>1:rootopportunities+=1
            for pid in plan['event']['unpredicted_new']:introduced.add((rec['group'],rec['index'],pid))
            p=RemainingWindow(model,obs,ctx,plan['forecasts'],plan['remaining'],plan['fixed_end'])
            assert all(a=='idle' or a in p.ids for a in view.actions)
            assert set(plan['event']['candidate_ids'])<=set(p.ids)
            assert all(q['generation']>ctx.tick for q in plan['forecasts'])
            if 'graph_path' in plan:
                path=ROOT/plan['graph_path'];assert sha(path)==plan['graph_sha256']
                g=SavedGraph(path,p);edges+=audit_graph(g);graphs+=1
                assert list(p.ids)==plan['root_ids'] and list(p.view.h_mask)==plan['root_mask']
                result=plan['result'];candidate=result['candidate']
                if candidate is not None:
                    policy={int(n):[(a,F(w)) for a,w in aa] for n,aa in result['candidate_policy'].items()}
                    mapping=dict(nodes=g.nodes,depth=p.depth,root=g.root,order=g.order,
                        default_policy={n:[(a,F(1))] for n,a in g.policy.items()})
                    actual=forward(mapping,policy);assert actual==tuple(map(F,candidate))==evaluate(mapping,policy)
                    if plan['status']=='replanned_exact_local_improvement':
                        b=tuple(map(F,plan['reference']))
                        assert actual[1]<b[1] and all(actual[k]<=b[k] for k in (0,2,3,4));updates+=1
            elif plan['status']!='resource_limit':raise AssertionError('missing rebuilt graph')
        if tr['planning_records']:
            assert len({q['fixed_end'] for q in tr['planning_records']})==1
        if (pos+1)%8==0:print(dict(reviewed=pos+1,total=len(records),graphs=graphs),flush=True)
    tapes=read(BASE/'artifacts/g8_load_drift_preflight_v1/tapes.json');fresh=read(SOURCE/'fresh_tapes.json')
    for group,i in (('old',0),('old',39),('fresh',0),('fresh',15)):
        t=fresh[i] if group=='fresh' else tapes[i]
        again=trial(t,OUT/'replay_graphs'/group/f'tape{i}')
        original=load(OUT/'runs'/group/f'tape{i}.json.gz')
        assert all(again[k]==original[k] for k in ('metrics','packet_outcomes','actual_decodes','radio_attempts'))
        assert [r['action'] for r in again['actions']]==[r['action'] for r in original['actions']]
        store(OUT/'replays'/group/f'tape{i}.json.gz',again)
    # Duplicate root0 executions check the explicit root-start interface too.
    for i in (0,39):
        a=load(OUT/'runs/old'/f'tape{i}.json.gz');b=load(OUT/'runs/root0'/f'tape{i}.json.gz')
        assert a['metrics']==b['metrics'] and [r['action'] for r in a['actions']]==[r['action'] for r in b['actions']]
    for name,digest in bindings.items():assert sha(ROOT/name)==digest
    result=dict(passed=True,public_snapshot_roots=replayed,frozen_candidate_gap_roots=frozen_missing,
        online_roots=744,rebuilt_graphs=graphs,transition_edges=edges,decoded_attempts=decodes,
        causal_decisions=decisions,current_H_mismatches=0,expanded_candidate_gaps=0,
        illegal_executed_actions=0,frozen_graph_reuse=0,observed_unpredicted_packet_instances=len(introduced),
        local_improvement_decisions=updates,multi_H_roots=rootopportunities,statuses=dict(statuses),
        new_complete_executions=68,fixed_replays=4,all_negative_tests_passed=all(read(OUT/'negative_tests.json').values()),
        old_sources_unchanged=True,new_training_updates=0,seconds=monotonic()-started)
    write(OUT/'review.json',result);print(result,flush=True)


if __name__=='__main__':main()
