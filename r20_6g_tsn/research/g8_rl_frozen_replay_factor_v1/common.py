from pathlib import Path
from fractions import Fraction as F
from time import monotonic
from collections import Counter
from ..g8_rl_greedy_repair_v1.core import BASE,ROOT,read,write,sha,rational,digest,Graph

SOURCE=BASE/'artifacts/g8_rl_greedy_repair_v1'
PARENT=BASE/'artifacts/g8_rl_q_provenance_v1'
OUT=BASE/'artifacts/g8_rl_frozen_replay_factor_v1'
PROTO=BASE/'docs/G8_RL_FROZEN_REPLAY_FACTOR_V1_PROTOCOL.md'
REPORT=BASE/'docs/G8_RL_FROZEN_REPLAY_FACTOR_FINDINGS_20261016.md'
SEEDS=(42,43,44)


class Budget:
    def __init__(self):self.started=monotonic();self.replays=0;self.backups=0;self.audit_backups=0;self.passes=0
    def elapsed(self):return monotonic()-self.started
    def check(self):
        if self.elapsed()>=590:raise TimeoutError('600-second reserve')
    def graph(self,label):
        self.check();assert self.passes<96;self.passes+=1
        write(OUT/'graph_counter'/f'{self.passes:03d}.json',dict(label=label,seconds=self.elapsed()))
    def begin_case(self,label):
        self.check();assert self.replays<38;self.replays+=1
        write(OUT/'replay_counter'/f'{self.replays:02d}.json',dict(label=label,seconds=self.elapsed()))
    def backup(self):assert self.backups<58368;self.backups+=1
    def audit_backup(self):assert self.audit_backups<58368;self.audit_backups+=1


class Data:
    def __init__(self,k,seed,reference):
        self.plan=k;self.seed=seed;self.reference=dict(reference)
        self.initial=read(SOURCE/'tables'/f'graph{k}_seed{seed}_initial.json')
        self.layout={r['node']:tuple(a for a,q,n in r['actions']) for r in self.initial['rows']}
        self.paths=[read(p) for p in sorted((SOURCE/'paths').glob(f'graph{k}_seed{seed}_episode*.json'))]
        assert len(self.paths)==128
        self.root=self.paths[0]['steps'][0]['node'];self.counts={n:{a:0 for a in aa} for n,aa in self.layout.items()}
        frequencies=Counter(F(p['terminal_vector'][0]) for p in self.paths)
        self.common=min(frequencies,key=lambda x:(-frequencies[x],x))
        rare=[p for p in self.paths if F(p['terminal_vector'][0])!=self.common]
        assert (len(rare)==1 and rare[0]['episode']==97) if (k,seed)==(2,43) else not rare
        self.rare_time=F(rare[0]['terminal_vector'][0]) if rare else self.common
        for e,p in enumerate(self.paths,1):
            assert p['episode']==e and len(p['steps'])==12 and p['plan']==k and p['seed']==seed
            for j,s in enumerate(p['steps']):
                assert s['action'] in self.layout[s['node']]
                if j<11:assert s['child']==p['steps'][j+1]['node']
                self.counts[s['node']][s['action']]+=1
        assert sum(sum(row.values()) for row in self.counts.values())==1536
    def tie(self,n,a):return a!=self.reference[n],a is None,a if a is not None else 10**30


def evaluate(g,policy,bound,budget,label):
    g.validate(policy);r=g.evaluate(g.exact_policy(policy),budget,label)
    gap=100*(r['raw_costs'][1]-F(bound));h=100*(g.ref[1]-F(bound))
    if r['strictly_feasible']:assert gap>=0
    success=r['strictly_feasible'] and gap<=min(F(1,1000),h/10) if h else r['strictly_feasible'] and r['raw_costs'][1]<=g.ref[1]
    return dict(**r,certified_gap_pp=gap if r['strictly_feasible'] else None,
        raw_time_minus_lower_pp=gap,headroom_pp=h,success=success,
        model_accepts_four_side_constraints=r['strictly_feasible'],
        model_fallback_cost_delta_pp=r['delta_pp'] if r['strictly_feasible'] else (F(0),)*5)
