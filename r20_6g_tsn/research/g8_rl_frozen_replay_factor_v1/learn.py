from .common import *


class Case:
    def __init__(self,data,init,method,censor=False):
        self.data=data;self.init=init;self.method=method;self.censor=censor
        self.label=f'g{data.plan}_s{data.seed}_I{init}_{method}'+('_C97T0' if censor else '')
        assert method in ('M_all','M_seen','A_log','MC') and init in (0,1)
        if censor:assert (data.plan,data.seed,init,method) in ((2,43,0,'M_all'),(2,43,0,'A_log'))
        self.Q={n:{a:(F(init),F(0),F(0),F(0),F(0)) for a in aa} for n,aa in data.layout.items()}
        self.N={n:{a:0 for a in aa} for n,aa in data.layout.items()}
        self.B={n:{a:F(1) for a in aa} for n,aa in data.layout.items()}
        self.W={n:{a:F(0) for a in aa} for n,aa in data.layout.items()}
        self.stats=Counter();self.trace=[]
    def choose(self,n,seen=False):
        aa=[a for a in self.data.layout[n] if not seen or self.N[n][a]>0];assert aa
        return min(aa,key=lambda a:(self.Q[n][a],self.data.tie(n,a)))
    def rows(self):
        return [dict(node=n,actions=[[a,self.Q[n][a],self.N[n][a],self.B[n][a],self.W[n][a]] for a in aa]) for n,aa in sorted(self.data.layout.items())]
    def base_rows(self):
        return [dict(node=n,actions=[[a,self.Q[n][a],self.N[n][a]] for a in aa]) for n,aa in sorted(self.data.layout.items())]
    def policy(self):return {n:self.choose(n) for n in self.data.layout}
    def run(self,budget):
        budget.begin_case(self.label);rare_time=F(0) if self.censor else self.data.rare_time
        for p in self.data.paths:
            budget.check();episode=p['episode'];steps=p['steps'];terminal=tuple(map(F,p['terminal_vector']))
            event=F(1) if (self.data.plan,self.data.seed,episode)==(2,43,97) else F(0)
            if self.censor and episode==97:terminal=(F(0),)+terminal[1:]
            for j in reversed(range(12)):
                s=steps[j];n=s['node'];a=s['action'];chosen=None;child_count=None;target_b=F(0);target_w=event
                reduction=F(0)
                if j==11 or self.method=='MC':target=terminal
                else:
                    child=s['child'];actual=steps[j+1]['action'];assert self.N[child][actual]>0
                    chosen=actual if self.method=='A_log' else self.choose(child,self.method=='M_seen')
                    target=self.Q[child][chosen];target_b=self.B[child][chosen];target_w=self.W[child][chosen];child_count=self.N[child][chosen]
                    reduction=self.Q[child][actual][0]-target[0]
                    if self.method in ('M_all','M_seen'):assert reduction>=0
                    if self.method in ('M_seen','A_log'):assert child_count>0
                    self.stats['bootstrap_targets']+=1;self.stats['unvisited_targets']+=child_count==0
                    self.stats['strict_time_reductions']+=reduction>0
                m=self.N[n][a]+1;self.N[n][a]=m
                self.Q[n][a]=tuple((x*(m-1)+y)/m for x,y in zip(self.Q[n][a],target))
                self.B[n][a]=(self.B[n][a]*(m-1)+target_b)/m
                self.W[n][a]=(self.W[n][a]*(m-1)+target_w)/m
                assert 0<=self.B[n][a]<=1 and 0<=self.W[n][a]<=1
                predicted=self.B[n][a]*self.init+(1-self.B[n][a])*self.data.common+self.W[n][a]*(rare_time-self.data.common)
                assert predicted==self.Q[n][a][0]
                budget.backup()
                self.trace.append(dict(episode=episode,depth=j,node=n,action=a,target_time=target[0],
                    selected_next=chosen,selected_count=child_count,min_reduction_vs_log=reduction,
                    resulting_time=self.Q[n][a][0],initial_mass=self.B[n][a],event_weight=self.W[n][a]))
        assert self.N==self.data.counts
        if self.method=='MC':assert all(self.B[n][a]==0 for n,row in self.N.items() for a,count in row.items() if count)
        return self
    def save(self):
        table=OUT/'tables'/f'{self.label}.json';policy=self.policy()
        write(table,rational(dict(label=self.label,plan=self.data.plan,seed=self.data.seed,init=self.init,method=self.method,
            censor=self.censor,rows=self.rows(),Q_count_hash=digest(self.base_rows()),source_trace_hash=digest(self.rows()),
            policy=policy,policy_hash=digest(policy),stats=dict(self.stats))))
        write(OUT/'traces'/f'{self.label}.json',rational(self.trace));return table
