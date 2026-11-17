"""Learner receives action layout and observed paths, never model edges/certificates."""
from fractions import Fraction as F
from math import lcm
import random
from .core import ZERO,SEEDS,OUT,write,rational,digest


class Learner:
    def __init__(self,plan,seed,actions,reference):
        self.plan=plan;self.seed=seed;self.actions=dict(actions);self.reference=dict(reference)
        self.Q={n:{a:ZERO for a in aa} for n,aa in actions.items()}
        self.N={n:{a:0 for a in aa} for n,aa in actions.items()}
        self.episodes=0;self.backups=0
        self.behavior=random.Random(20261015+10007*plan+seed)
        self.transition=random.Random(20261015+10007*plan+seed+999983)
    def greedy(self,n):
        return min(self.actions[n],key=lambda a:(self.Q[n][a],a!=self.reference[n],a is None,a if a is not None else 10**30))
    def policy(self):return {n:self.greedy(n) for n in self.actions}
    def rows(self):
        return [dict(node=n,actions=[[a,self.Q[n][a],self.N[n][a]] for a in aa]) for n,aa in sorted(self.actions.items())]
    def hash(self):return digest(self.rows())
    def save(self,label):
        p=OUT/'tables'/f'graph{self.plan}_seed{self.seed}_{label}.json'
        write(p,rational(dict(plan=self.plan,seed=self.seed,episodes=self.episodes,backups=self.backups,
            rows=self.rows(),Q_hash=self.hash(),behavior_state=self.behavior.getstate(),transition_state=self.transition.getstate())))
        return p
    def observe(self,steps,terminal,budget):
        for j in reversed(range(len(steps))):
            s=steps[j];n=s['node'];a=s['action']
            target=terminal if j==len(steps)-1 else self.Q[s['child']][self.greedy(s['child'])]
            self.N[n][a]+=1;count=self.N[n][a];old=self.Q[n][a]
            self.Q[n][a]=tuple(x+(y-x)/count for x,y in zip(old,target))
            budget.backup();self.backups+=1
        self.episodes+=1


def execute_path(g,l,budget):
    episode=l.episodes+1;label=f'graph{g.plan}_seed{l.seed}_episode{episode:03d}'
    budget.path(label);before=l.hash();node=g.root;steps=[]
    for k in range(g.depth):
        aa=l.actions[node];greedy=l.greedy(node)
        coin=l.behavior.randrange(2);random_index=l.behavior.randrange(len(aa))
        a=greedy if coin==0 else aa[random_index]
        assert a in g.actions[node] and g.nodes[node]['k']==k
        edges=dict(g.nodes[node]['actions'])[a]
        den=lcm(*(p.denominator for p,z in edges));u=l.transition.randrange(den);cumulative=0;child=None
        for p,z in edges:
            cumulative+=int(p*den)
            if u<cumulative:child=z;break
        assert child is not None and g.nodes[child]['k']==k+1
        steps.append(dict(node=node,action=a,greedy=greedy,child=child,coin=coin,random_index=random_index,
            transition_integer=u,transition_denominator=den))
        node=child
    assert g.nodes[node]['k']==g.depth
    terminal=g.vector(g.nodes[node]['cost'])
    l.observe(steps,terminal,budget)
    item=dict(plan=g.plan,seed=l.seed,episode=episode,steps=steps,terminal_node=node,terminal_vector=terminal,
        Q_hash_before=before,Q_hash_after=l.hash(),backups=l.backups)
    write(OUT/'paths'/f'{label}.json',rational(item));return item
