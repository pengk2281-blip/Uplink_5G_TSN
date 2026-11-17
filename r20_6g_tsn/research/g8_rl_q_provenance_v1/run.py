from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from hashlib import sha256
from time import monotonic
import json
import os
import threading
import traceback

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'r20_6g_tsn'
SOURCE=BASE/'artifacts/g8_rl_greedy_repair_v1'
OUT=BASE/'artifacts/g8_rl_q_provenance_v1'
SCOPE=BASE/'docs/G8_RL_Q_PROVENANCE_AUDIT_V1_SCOPE.md'


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return sha256(p.read_bytes()).hexdigest()
def plain(x):
    if isinstance(x,F):return str(x)
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [plain(v) for v in x]
    return x
def write(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(plain(value),f,ensure_ascii=False,indent=2)
def digest(x):return sha256(json.dumps(plain(x),sort_keys=True,separators=(',',':')).encode()).hexdigest()


class Audit:
    def __init__(self):self.started=monotonic();self.backups=0;self.paths=0
    def elapsed(self):return monotonic()-self.started
    def check(self):
        if self.elapsed()>=590:raise TimeoutError('audit time reserve')


def analyze(k,seed,audit):
    initial=read(SOURCE/'tables'/f'graph{k}_seed{seed}_initial.json')
    final=read(SOURCE/'tables'/f'graph{k}_seed{seed}_step128.json')
    ref={int(n):aa[0][0] for n,aa in read(BASE/'artifacts/g8_rl_certified_diagnostic_v1'/f'graph{k}_gate.json')['reference_policy'].items()}
    q={r['node']:{a:tuple(map(F,v)) for a,v,n in r['actions']} for r in initial['rows']}
    counts={r['node']:{a:n for a,v,n in r['actions']} for r in initial['rows']}
    assert all(v==(F(0),)*5 for row in q.values() for v in row.values())
    layout={n:tuple(row) for n,row in q.items()}
    full=read(SOURCE/'full'/f'graph{k}_lexicographic.json')
    qstar={r['node']:{a:tuple(map(F,v)) for a,v in r['actions']} for r in full['Q_rows']}
    paths=[read(p) for p in sorted((SOURCE/'paths').glob(f'graph{k}_seed{seed}_episode*.json'))]
    assert len(paths)==128
    times={p['episode']:F(p['terminal_vector'][0]) for p in paths}
    frequencies=Counter(times.values());common=min(frequencies,key=lambda t:(-frequencies[t],t))
    rare={e for e,t in times.items() if t!=common}
    lineage={};depths={};trace=[];root_history=[];events=Counter()
    def tie(n,a):return a!=ref[n],a is None,a if a is not None else 10**30
    def greedy(n):return min(layout[n],key=lambda a:(q[n][a],tie(n,a)))
    def rows():return [dict(node=n,actions=[[a,q[n][a],counts[n][a]] for a in aa]) for n,aa in sorted(layout.items())]
    def origin(n,a):return lineage.get((n,a),{('init',n,a):F(1)})
    def beta(weights):return sum((w for key,w in weights.items() if key[0]=='init'),F(0))
    for p in paths:
        audit.check();e=p['episode'];steps=p['steps'];terminal=tuple(map(F,p['terminal_vector']))
        assert len(steps)==12 and p['Q_hash_before']==digest(rows())
        for j,s in enumerate(steps):
            n=s['node'];a=s['action'];assert a in q[n] and s['greedy']==greedy(n)
            assert n not in depths or depths[n]==j;depths[n]=j
            if j<11:assert s['child']==steps[j+1]['node']
        for j in reversed(range(12)):
            s=steps[j];n=s['node'];a=s['action'];old=q[n][a];old_weights=origin(n,a)
            row=dict(plan=k,seed=seed,episode=e,depth=j,node=n,action=a,old_time=old[0])
            if j==11:
                target=terminal;weights={('terminal',e,None):F(1)}
                row.update(terminal_target=True,selected_unvisited=False,selected_initial_mass=F(0))
            else:
                child=s['child'];selected=greedy(child);actual=steps[j+1]['action']
                target=q[child][selected];weights=origin(child,selected)
                actual_weights=origin(child,actual)
                assert counts[child][actual]>=1
                difference=q[child][actual][0]-target[0];assert difference>=0
                row.update(terminal_target=False,child=child,selected_action=selected,logged_next_action=actual,
                    selected_count=counts[child][selected],selected_unvisited=counts[child][selected]==0,
                    selected_initial_mass=beta(weights),logged_next_time=q[child][actual][0],
                    min_time_reduction_vs_logged=difference,
                    selected_exact_optimal_continuation_time=qstar[child][selected][0],
                    logged_exact_optimal_continuation_time=qstar[child][actual][0],
                    selected_event_weight=weights.get(('terminal',e,None),F(0)),
                    logged_next_event_weight=actual_weights.get(('terminal',e,None),F(0)))
                events['bootstrap_targets']+=1
                events['selected_unvisited_action']+=counts[child][selected]==0
                events['visited_selected_with_initial_mass']+=counts[child][selected]>0 and beta(weights)>0
                events['selected_unvisited_and_strict_time_reduction']+=counts[child][selected]==0 and difference>0
                events['strict_time_reduction_any_selection']+=difference>0
                events['zero_selected_Q_below_exact_optimal_time']+=target[0]==0 and qstar[child][selected][0]>0
            counts[n][a]+=1;m=counts[n][a]
            new=tuple((x*(m-1)+y)/m for x,y in zip(old,target));q[n][a]=new
            combined={}
            for key in old_weights.keys()|weights.keys():
                w=(old_weights.get(key,F(0))*(m-1)+weights.get(key,F(0)))/m
                if w:combined[key]=w
            assert sum(combined.values(),F(0))==1
            implied=sum((w*times[key[1]] for key,w in combined.items() if key[0]=='terminal'),F(0))
            assert implied==new[0]
            lineage[n,a]=combined
            row.update(target_time=target[0],new_time=new[0],count=m,initial_mass_after=beta(combined),
                current_event_weight_after=combined.get(('terminal',e,None),F(0)))
            trace.append(row);audit.backups+=1;assert audit.backups<=9216
            if j==0:root_history.append(row)
        assert digest(rows())==p['Q_hash_after'];audit.paths+=1
    assert digest(rows())==final['Q_hash'] and plain(rows())==final['rows']
    frozen_policy=read(SOURCE/'evaluations'/f'graph{k}_seed{seed}_step128.json')['policy']
    assert all(greedy(n)==a for n,a in ((int(n),a) for n,a in frozen_policy.items()))
    root=paths[0]['steps'][0]['node'];root_rows=[]
    for a in layout[root]:
        weights=origin(root,a);b=beta(weights);initial_leaves=[];terminals=[]
        for key,w in weights.items():
            if key[0]=='init':
                _,n,act=key;initial_leaves.append(dict(node=n,action=act,depth=depths[n],weight=w,
                    final_count=counts[n][act],still_unvisited_at_end=counts[n][act]==0))
            else:
                _,episode,_=key;terminals.append(dict(episode=episode,weight=w,time=times[episode],rare=episode in rare))
        same_first=[times[p['episode']] for p in paths if p['steps'][0]['action']==a]
        mean=sum(same_first,F(0))/len(same_first)
        entry=dict(action=a,count=counts[root][a],Q_time=q[root][a][0],common_terminal_time=common,
            root_action_terminal_mean=mean,initial_mass=b,terminal_mass=1-b,
            initial_mass_still_unvisited=sum((r['weight'] for r in initial_leaves if r['still_unvisited_at_end']),F(0)),
            initial_mass_later_visited=sum((r['weight'] for r in initial_leaves if not r['still_unvisited_at_end']),F(0)),
            rare_terminal_weight=sum((r['weight'] for r in terminals if r['rare']),F(0)),
            initial_leaves=initial_leaves,terminal_sources=terminals,exact_Q_optimal_time=qstar[root][a][0])
        if len(frequencies)==1:
            assert common-q[root][a][0]==common*b
            entry['constant_return_gap_exactly_common_times_initial_mass']=True
            entry['gap_below_common_return']=common-q[root][a][0]
        root_rows.append(entry)
    rare_traces=[]
    for episode in sorted(rare):
        zz=[r for r in trace if r['episode']==episode]
        losses=[r for r in zz if not r['terminal_target'] and r['logged_next_event_weight']>0 and r['selected_event_weight']==0]
        rare_traces.append(dict(episode=episode,time=times[episode],trace=zz,
            first_reverse_loss=losses[0] if losses else None))
    best=full['policy'][str(root)];selected=greedy(root)
    cost_names=['time','average','worst','missed','unsatisfied']
    decisive=next((cost_names[j] for j in range(5) if q[root][selected][j]!=q[root][best][j]),'all_costs_tied_reference') if selected!=best else 'same_as_full_control'
    mismatches=[]
    for n in sorted(depths):
        a=greedy(n);minimum=min(v[0] for v in qstar[n].values());regret=qstar[n][a][0]-minimum
        if regret>0:
            mismatches.append(dict(node=n,depth=depths[n],selected=a,conditional_optimal_continuation_time_gap=regret,
                visited_counts=counts[n],estimated_time={str(act):q[n][act][0] for act in layout[n]}))
    result=dict(plan=k,seed=seed,common_time=common,rare_episodes=sorted(rare),
        terminal_time_frequencies=[dict(value=t,count=n) for t,n in sorted(frequencies.items())],
        bootstrap_counts=dict(events),root_actions=root_rows,root_selected=selected,full_root_selected=best,
        root_decisive_estimated_component=decisive,
        root_conditional_time_regret=qstar[root][selected][0]-min(v[0] for v in qstar[root].values()),
        rare_trace=rare_traces,visited_states_with_final_time_mischoice=mismatches,
        final_hash_matched=True,all_lineage_identities_exact=True,
        fixed_selector_trace_only_not_initialization_counterfactual=True)
    write(OUT/f'graph{k}_seed{seed}_attribution.json',result)
    write(OUT/'traces'/f'graph{k}_seed{seed}.json',dict(backups=trace,root_history=root_history))
    print(dict(plan=k,seed=seed,rare=sorted(rare),root_initial_mass=[str(r['initial_mass']) for r in root_rows],
        stale_initial_mass=[str(r['initial_mass_later_visited']) for r in root_rows],events=dict(events),seconds=audit.elapsed()),flush=True)
    return result


def main():
    assert not OUT.exists();audit=Audit()
    parent=SOURCE/'delivery_closure_manifest.json';bindings=dict(read(parent)['bindings'])
    for n,h in bindings.items():assert sha(ROOT/n)==h,n
    for p in (parent,SCOPE,*Path(__file__).parent.glob('*.py')):bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'entry.json',dict(bindings=bindings,max_audit_backups=9216,new_paths=0,new_learning_updates=0,
        new_graph_passes=0,wall_seconds=600,old_real_task_count=578))
    write(OUT/'clock.json',dict(started_monotonic=audit.started))
    def timeout():
        write(OUT/'watchdog_stop.json',dict(hard_stop=True,seconds=audit.elapsed(),audit_backups=audit.backups));os._exit(124)
    timer=threading.Timer(max(.001,600-audit.elapsed()),timeout);timer.daemon=True;timer.start()
    try:
        results=[analyze(k,s,audit) for k in (1,2) for s in (42,43,44)]
        assert audit.paths==768 and audit.backups==9216
        for n,h in bindings.items():assert sha(ROOT/n)==h,n
        write(OUT/'results.json',results)
        write(OUT/'audit_receipt.json',dict(passed=True,reconstructed_frozen_paths=audit.paths,
            audited_original_backups=audit.backups,new_paths=0,new_learning_updates=0,new_graph_passes=0,
            seconds=audit.elapsed(),old_stops_preserved=True,old_real_task_count=578))
        for p in OUT.rglob('*'):
            if p.is_file():bindings[p.relative_to(ROOT).as_posix()]=sha(p)
        write(OUT/'audit_manifest.json',dict(bindings=bindings,passed=True,charged_seconds=audit.elapsed(),
            report_and_next_protocol_pending=True,new_learning_updates=0,new_model_operations=0))
        print(dict(passed=True,paths=audit.paths,audit_backups=audit.backups,seconds=audit.elapsed()),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),automatic_retry=False,
            paths=audit.paths,audit_backups=audit.backups,seconds=audit.elapsed()));raise
    finally:timer.cancel()


if __name__=='__main__':main()
