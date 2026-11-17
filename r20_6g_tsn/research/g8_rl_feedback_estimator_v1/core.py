from collections import Counter,defaultdict
from pathlib import Path
from time import monotonic
from ..g8_rl_greedy_repair_v1.core import BASE,ROOT,Graph,F,read,write,sha,rational,digest
from ..g8_rl_frozen_replay_factor_v1.common import Data
from ..g8_rl_primary_event_audit_v1.run import table_load,evaluate

PLAN=BASE/'artifacts/g8_rl_feedback_estimator_plan_v1'
FACTOR=BASE/'artifacts/g8_rl_frozen_replay_factor_v1'
SOURCE=BASE/'artifacts/g8_rl_greedy_repair_v1'
OUT=BASE/'artifacts/g8_rl_feedback_estimator_v1'
PROTO=BASE/'docs/G8_RL_FEEDBACK_ESTIMATOR_V1_PROTOCOL.md'
REPORT=BASE/'docs/G8_RL_FEEDBACK_ESTIMATOR_FINDINGS_20261016.md'
PRIOR=(F(1),F(0),F(0),F(0),F(0))
ZERO=(F(0),)*5
SEEDS=(42,43,44)


def save(path,value):write(path,rational(value))


class Budget:
    def __init__(self,started):
        self.started=started;self.backups=0;self.audit_backups=0;self.passes=0
        self.replays=0;self.batch_tables=0;self.side_rows=0;self.audit_side_rows=0
    def elapsed(self):return monotonic()-self.started
    def check(self):
        if self.elapsed()>=590:raise TimeoutError('590-second reserve; no automatic retry')
    def graph(self,label):
        self.check();assert self.passes<96;self.passes+=1
        save(OUT/'graph_counter'/f'{self.passes:02d}.json',dict(label=label,seconds=self.elapsed()))
    def backup(self,audit=False):
        self.check();key='audit_backups' if audit else 'backups'
        assert getattr(self,key)<11830;setattr(self,key,getattr(self,key)+1)
    def side(self,audit=False):
        self.check();key='audit_side_rows' if audit else 'side_rows'
        assert getattr(self,key)<18;setattr(self,key,getattr(self,key)+1)
    def begin(self,kind,label):
        self.check()
        if kind=='O_M':
            assert self.replays<6;self.replays+=1
            save(OUT/'replay_counter'/f'{self.replays}.json',dict(label=label,seconds=self.elapsed()))
        else:assert self.batch_tables<13;self.batch_tables+=1
    def receipt(self):
        return dict(backups=self.backups,audit_backups=self.audit_backups,graph_passes=self.passes,
            expected_target_replays=self.replays,batch_tables=self.batch_tables,side_rows=self.side_rows,
            audit_side_rows=self.audit_side_rows,seconds=self.elapsed(),new_paths=0,new_real_tasks=0,
            new_real_training=0,new_full_optimal_or_LP_solves=0,old_real_task_starts=578)


class Sample:
    def __init__(self,k,seed,g):
        self.d=Data(k,seed,g.reference);self.k=k;self.seed=seed;self.g=g
        self.layout=self.d.layout;self.counts=self.d.counts
        assert self.layout==g.actions
        self.depth={n:g.nodes[n]['k'] for n in self.layout}
        self.seen=[(n,a) for n,aa in self.layout.items() for a in aa if self.counts[n][a]]
        self.order=sorted(self.seen,key=lambda key:(-self.depth[key[0]],key[0],self.d.tie(*key)))
        self.emp=defaultdict(Counter);self.observations=defaultdict(list);self.terminal={}
        for p in self.d.paths:
            cost=tuple(map(F,p['terminal_vector']));z=p['terminal_node']
            assert cost==g.vector(g.nodes[z]['cost'])
            if z in self.terminal:assert self.terminal[z]==cost
            self.terminal[z]=cost
            for s in p['steps']:
                key=s['node'],s['action'];self.emp[key][s['child']]+=1
                self.observations[key].append((s['child'],p['episode'],cost))
                assert any(z2==s['child'] for p2,z2 in dict(g.nodes[s['node']]['actions'])[s['action']])
        assert all(sum(self.emp[key].values())==self.counts[key[0]][key[1]] for key in self.seen)
        self.original,self.old_rows,self.old_policy=table_load(k,seed)
        self.oldq={n:{a:r[0] for a,r in row.items()} for n,row in self.old_rows.items()}
        assert all(self.old_rows[n][a][1]==c for n,row in self.counts.items() for a,c in row.items())
    def empty(self):return {n:{a:PRIOR for a in aa} for n,aa in self.layout.items()}
    def choose(self,q,counts,n,seen):
        aa=[a for a in self.layout[n] if not seen or counts[n][a]>0]
        return min(aa,key=lambda a:(q[n][a],self.d.tie(n,a))) if aa else None
    def child_value(self,q,counts,z,seen=True):
        if seen and not any(counts[z].values()):return PRIOR,True
        a=self.choose(q,counts,z,seen);return q[z][a],False
    def terminal_labels(self,censor):
        result=dict(self.terminal)
        if censor:
            assert (self.k,self.seed)==(2,43)
            p=self.d.paths[96];assert p['episode']==97
            z=p['terminal_node'];assert sum(p2['terminal_node']==z for p2 in self.d.paths)==1
            assert result[z][0]>0;result[z]=(F(0),)+result[z][1:]
        return result
    def target(self,q,counts,n,a,feedback,labels=None,deploy=False):
        if feedback=='D':edges=[(F(c,self.counts[n][a]),z) for z,c in self.emp[n,a].items()]
        else:edges=dict(self.g.nodes[n]['actions'])[a]
        result=[F(0)]*5;unknown=F(0)
        for p,z in edges:
            if self.g.nodes[z]['k']==self.g.depth:
                v=labels[z] if feedback=='D' else self.g.vector(self.g.nodes[z]['cost']);boundary=False
            else:v,boundary=self.child_value(q,counts,z,not deploy)
            unknown+=p*boundary
            for j in range(5):result[j]+=p*v[j]
        return tuple(result),unknown


def rows_of(s,q,counts):
    return [dict(node=n,actions=[[a,q[n][a],counts[n][a]] for a in aa]) for n,aa in sorted(s.layout.items())]


def save_table(s,q,counts,label,kind,extra=None):
    assert counts==s.counts
    for n,row in counts.items():
        for a,c in row.items():
            if not c:assert q[n][a]==PRIOR
    policy={n:s.choose(q,counts,n,False) for n in s.layout};s.g.validate(policy)
    table=dict(label=label,kind=kind,plan=s.k,seed=s.seed,rows=rows_of(s,q,counts),policy=policy,
               policy_hash=digest(policy),rows_hash=digest(rows_of(s,q,counts)),source_paths_hash=digest(s.d.paths),
               physical_H_unchanged=True,all_counts_unchanged=True,**(extra or {}))
    save(OUT/'tables'/f'{label}.json',table)
    return table


def policy_of(table):return {int(n):a for n,a in table['policy'].items()}


def assess(s,table,bound,budget):
    policy=policy_of(table);assert digest(policy)==table['policy_hash']
    e,flow,_=evaluate(s.g,policy,bound,budget,'eval/'+table['label'])
    unknown=[dict(node=n,action=a,occupancy=flow[n]) for n,a in policy.items() if flow[n]>0 and s.counts[n][a]==0]
    e['expected_unvisited_action_decisions_per_path']=sum((x['occupancy'] for x in unknown),F(0))
    e['visited_support_violating_states']=unknown
    roots=next(r for r in table['rows'] if r['node']==s.g.root)['actions']
    record=dict(label=table['label'],kind=table['kind'],plan=s.k,seed=s.seed,
                primary=table['kind']=='B_D',root_action=policy[s.g.root],roots=roots,evaluation=e)
    save(OUT/'evaluations'/f'{table["label"]}.json',record)
    return record


def baseline(s):
    old=read(FACTOR/'evaluations'/f'g{s.k}_s{s.seed}_I1_M_seen.json')
    return dict(label=f'g{s.k}_s{s.seed}_O_D',kind='O_D',plan=s.k,seed=s.seed,primary=False,reused=True,
        root_action=s.old_policy[s.g.root],roots=[[a,r[0],r[1]] for a,r in s.old_rows[s.g.root].items()],
        evaluation=dict(delta_pp=tuple(map(F,old['delta_pp'])),strictly_feasible=old['strictly_feasible'],
            time_gain_pp=F(old['time_gain_pp']),certified_gap_pp=None if old['certified_gap_pp'] is None else F(old['certified_gap_pp']),
            headroom_pp=F(old['headroom_pp']),raw_time_minus_lower_pp=F(old['raw_time_minus_lower_pp']),success=old['success']))
