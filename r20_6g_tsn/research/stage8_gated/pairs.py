import copy,gzip,pickle
from concurrent.futures import ProcessPoolExecutor,as_completed
from .common import *
from .gating import candidate_set,simple_choices,frozen_choices,public_features
from ..stage8c4j.grid import outcomes
from ..stage8c4j.runtime import metrics
from ..stage8c4h.replay import extract
from ..stage8c4k.sensitivity import feature_rows
from ..stage8c4h.runtime import guidance
from ...baselines.base_scheduler import choose

def labels(path):
    target=OUT/'pairs'/path.name.replace('.pkl.gz','.json')
    if target.exists():return read(target)
    with gzip.open(path,'rb') as stream:root,event,ctx,rejected,last,original=pickle.load(stream)
    ob,O,_=last;gate,view=candidate_set(root.config,ob,O,ctx)
    allowed=[a for a,ok in zip(gate.actions,gate.mask) if ok];assert len(allowed)>1
    a0=original.packet_ids[0] if original.packet_ids else 'idle';menu=allowed+([a0] if a0 not in allowed else [])
    choices=simple_choices(ob,O,ctx,gate);choices.update(frozen_choices(root.config,ob,O,ctx,gate,view))
    spec=dict(id=root.scenario_id,packets=[dict(packet_id=p.packet_id) for p in root._specs.values()])
    branches=[]
    for t in (0,1,2):
        tape=outcomes(spec,t)
        for pid,values in tape.items():
            begun=root.packets[pid].attempt_count if pid in root.packets else 0
            tape[pid]=root.outcomes._outcomes[pid][:begun]+values[begun:]
        assert all(tape[pid][:n]==root.outcomes._outcomes[pid][:n] for pid,n in root.outcomes.consumed.items())
        for a in menu:
            sim=copy.deepcopy(root);sim.capture_targets=set();sim.root_targets=[];sim.outcomes._outcomes=tape.copy()
            d=choose(ctx,next((p for p in ctx.candidates if p.packet_id==a),None),'Gated offline single-root intervention')
            sim.apply_UL(event,ctx,rejected,d);sim.run();m=metrics(sim)
            if t==0 and a==a0:
                expected=read(OLD/'rules'/f'{root.scenario_id}_B4_r0.json')['metrics']
                assert all(encode(m[k])==expected[k] for k in m if k!='decisions')
            # Packetwise outcomes identify differences outside the frozen O cohort/horizon.
            packet_outcomes={p.packet_id:dict(on_time=p.on_time,delivery=p.delivery_tick,deadline=p.deadline_tick,generation=p.generation_tick,flow=p.flow_id)
                for p in sim.packets.values()}
            branches.append(dict(tape=t,action=a,metrics=m,packet_outcomes=packet_outcomes))
    r=dict(scenario=root.scenario_id,tick=ctx.tick,root=path.name,original=a0,allowed=allowed,
        features=public_features(ob,O,ctx),choices=choices,branches=branches,
        O_end=view.end,known_ids=[p.packet_id for p in ob.packets],prefix_preserved=True,
        original_CRN0_restored=True,all_free_actions=True,continuation='frozen B4',actor_future_access=False,
        policy_updates=0,held_out_semantic_access=False)
    write(target.relative_to(OUT).as_posix(),r);return r

def archive(path):
    # Existing labels are secondary, explicitly retrospective under the new definition.
    with gzip.open(path,'rb') as stream:root,event,ctx,rejected,last,original=pickle.load(stream)
    ob,O,_=last;gate,view=candidate_set(root.config,ob,O,ctx)
    choices=simple_choices(ob,O,ctx,gate);choices.update(frozen_choices(root.config,ob,O,ctx,gate,view))
    return dict(root=path.name,scenario=root.scenario_id,tick=ctx.tick,
        allowed=[a for a,ok in zip(gate.actions,gate.mask) if ok],choices=choices,
        H_count=sum(gate.hard),ND_count=sum(gate.mask),interval_certificate=gate.interval_certificate,
        features=public_features(ob,O,ctx))

def main():
    assert not integrity();rows=[];paths=sorted((OUT/'private_roots').glob('*.pkl.gz'))
    assert len(paths)==read(OUT/'root_selection.json')['roots']
    with ProcessPoolExecutor(max_workers=8) as pool:
        for n,f in enumerate(as_completed([pool.submit(labels,p) for p in paths]),1):
            r=f.result();rows.append({k:v for k,v in r.items() if k!='branches'})
            print('prospective root',n,'/',len(paths),r['scenario'],len(r['allowed']),flush=True)
    write('paired_index.json',dict(rows=sorted(rows,key=lambda r:(r['scenario'],r['tick'])),roots=len(paths),
        suffix_runs=sum(len(read(OUT/'pairs'/p.name.replace('.pkl.gz','.json'))['branches']) for p in paths),
        scope='prospective branch sample; never pooled with archived labels',policy_updates=0))
    oldpaths=sorted((ARCHIVE/'private_roots').glob('*.pkl.gz'));reclassified=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for n,f in enumerate(as_completed([pool.submit(archive,p) for p in oldpaths]),1):
            reclassified.append(f.result())
    write('archived_reclassification.json',dict(rows=sorted(reclassified,key=lambda r:(r['scenario'],r['tick'])),
        roots=len(reclassified),new_suffix_runs=0,retrospective=True,policy_updates=0))
    print('Retrospective sets reclassified',len(reclassified),flush=True)
