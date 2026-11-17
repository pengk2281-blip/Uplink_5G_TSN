from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
import gzip,json
from .run import OUT as SOURCE,PRE,make,common,bindings
from .solver import Graph,expected
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_three_arm_mvp_v1.run import seal
from ..g8_public_contract_rule_v1.run import rational
from ..g8_load_drift_v1.review import integrate
from ...structured_rl.receiver import ReceiverMonitor

OUT=BASE/'artifacts/g8_planning_value_review_v1'


class SavedGraph(Graph):
    def __init__(self,path,p):
        with gzip.open(path,'rt',encoding='utf-8') as f:d=json.load(f)
        self.p=p;self.root=d['root'];self.nodes=d['nodes'];self.index={}
        self.order=sorted(range(len(self.nodes)),key=lambda n:self.nodes[n]['k'],reverse=True)
        self.policy={int(k):v for k,v in d['policy'].items()};self.first=d['first'];self.F=tuple(map(F,d['F']));self.D=tuple(map(F,d['D']))
        for n,node in enumerate(self.nodes):
            if node['k']==p.depth:
                node['cost']=tuple(map(F,node['cost']));node['representative']=tuple(tuple(v) for v in node['representative'])
            else:
                node['state']=tuple(tuple(v) for v in node['state'])
                node['actions']=[(a,tuple((F(w),z) for w,z in ee)) for a,ee in node['actions']]
                self.index[node['k'],node['state']]=n


def audit_graph(g):
    p=g.p;edges=0;edf={};best={}
    for n,node in enumerate(g.nodes):
        k=node['k']
        if k==p.depth:assert p.metrics(node['representative'])==node['cost'];continue
        assert set(a for a,_ in node['actions'])==set(p.actions_at(k,node['state']))
        for a,ee in node['actions']:
            assert sum(w for w,_ in ee)==1 and all(w>0 for w,_ in ee)
            actual={z:w for w,z in ee};computed=defaultdict(F)
            for w,state in p.children(k,node['state'],a):
                canon=p.canonical(k+1,state)
                if k+1==p.depth:
                    cost=p.metrics(canon)
                    zz=[z for _,z in ee if g.nodes[z]['cost']==cost];assert len(zz)==1;z=zz[0]
                else:z=g.index[k+1,canon]
                computed[z]+=w
            assert dict(computed)==actual
            assert all(g.nodes[z]['k']==k+1 for _,z in ee);edges+=len(ee)
    for n in g.order:
        node=g.nodes[n]
        if node['k']==p.depth:edf[n]=best[n]=node['cost'];continue
        aa=dict(node['actions']);a=p.edf_action(node['k'],node['state']);edf[n]=expected(aa[a],edf)
        values=[(a,expected(ee,best)) for a,ee in node['actions']]
        a,v=min(values,key=lambda av:(av[1][0]+av[1][1],p.tie(av[0])))
        assert g.policy[n]==a;best[n]=v
    rootvalues=[(a,expected(ee,edf)) for a,ee in g.nodes[g.root]['actions']]
    a,v=min(rootvalues,key=lambda av:(av[1][0]+av[1][1],p.tie(av[0])))
    assert (a,v)==(g.first,g.F) and best[g.root]==g.D
    return edges


def audit_joint(g,b,answer):
    if 'certificate' not in answer:return False
    cert=answer['certificate'];weights=tuple(map(F,cert['weights']))
    minimum=g.weighted_min(weights);assert minimum==F(cert['minimum'])
    lower=minimum-sum(weights[i]*b[i] for i in (0,2,3,4))
    assert b[1]-lower==F(cert['time_gain_upper_bound'])>=0
    policy={int(n):[(a,F(w)) for a,w in aa] for n,aa in answer['candidate_policy'].items()}
    value={}
    for n in g.order:
        node=g.nodes[n]
        if node['k']==g.p.depth:value[n]=node['cost'];continue
        aa=policy.get(n,[(g.policy[n],F(1))]);assert sum(w for _,w in aa)==1
        vv=[F(0)]*5
        for a,w in aa:
            v=expected(dict(node['actions'])[a],value)
            for k in range(5):vv[k]+=w*v[k]
        value[n]=tuple(vv)
    assert value[g.root]==tuple(map(F,answer['candidate']))
    feasible=all(value[g.root][i]<=b[i] for i in (0,2,3,4))
    assert feasible==answer['candidate_exact_feasible']
    assert (feasible and value[g.root][1]<b[1])==answer['candidate_exact_joint']
    return True


def receiver_value(g,mode):
    # Independent physical branch update, H reconstruction and receiver event
    # sweep. Does not call p.children(), p.outcome() or p.metrics().
    p=g.p;pp=p.pp;m=p.model;obs=p.obs;ctx=p.ctx;ops=p.ops
    def allowed(k,state):
        ids=[];tiers=[]
        for j,q in enumerate(pp):
            attempt,ready,ok,_=state[j]
            av=[t for t,o in enumerate(ops) if o.start_tick>=ready and m.pdu_bits(q.payload)<=o.budget_bits and m.optimistic_delivery(o.end_tick)<=q.deadline]
            if ok or attempt>=m.max_attempts or k not in av:continue
            def best(start):
                result=[]
                for t in av:
                    if t<start:continue
                    nextready=ops[t].end_tick+m.decode_ticks+m.feedback_ticks+m.preparation_ticks
                    result.append(2 if attempt+1<m.max_attempts and any(z>t and ops[z].start_tick>=nextready for z in av) else 1)
                return max(result,default=0)
            a,b=best(k),best(k+1);ids.append(j);tiers.append(0 if a and not b else 1 if a==2 and b<2 else 2)
        tier=min(tiers,default=2)
        return [j for j,t in zip(ids,tiers) if t==tier] if tier<2 else [*ids,None]
    def terminal(state):
        rec=ReceiverMonitor([v.contract for v in obs.flows]);events=[]
        for v in obs.flows:rec.state[v.contract.flow_id].update(cursor=ctx.tick,first=v.first_missed_deadline)
        for j,q in enumerate(pp):
            rec.register(q);_,_,ok,d=state[j]
            if ok:
                if d<ctx.tick:rec.deliveries[q.packet_id]=d
                elif d<=p.end:events.append((d,0,q.packet_id))
            if ctx.tick<=q.deadline<=p.end:events.append((q.deadline,1,q.packet_id))
        for t,kind,pid in sorted(events):(rec.delivered if kind==0 else rec.deadline)(pid,t)
        x=[];u=[]
        for i,v in enumerate(obs.flows):
            fid=v.contract.flow_id;rec.advance(fid,p.end);settled=rec.state[fid]['outcomes'];assert len(settled)==p.q[i]
            x.append(sum(1-o.miss for o in settled));u.append(rec.state[fid]['total_U'] if p.view.time_masks[i] else 0)
        return tuple(x),tuple(u)
    stack=[(0,p.initial,F(1))];merged=defaultdict(F);leaves=0
    while stack:
        k,state,weight=stack.pop()
        if k==p.depth:
            x,u=terminal(state);merged[x,u]+=weight;leaves+=1;continue
        canon=p.canonical(k,state);n=g.index[k,canon]
        a=(g.first if k==0 else min((j for j in allowed(k,state) if j is not None),key=p.tie,default=None)) if mode=='EDF' else g.policy[n]
        assert a in (p.root_actions if k==0 else allowed(k,state))
        if a is None:stack.append((k+1,state,weight));continue
        for ok,prob in ((False,F(1,10)),(True,F(9,10))):
            nxt=list(state);nxt[a]=(state[a][0]+1,ops[k].end_tick+m.decode_ticks+m.feedback_ticks+m.preparation_ticks,
                ok,m.optimistic_delivery(ops[k].end_tick) if ok else -1)
            stack.append((k+1,tuple(nxt),weight*prob))
    law=tuple((w,x,u) for (x,u),w in merged.items());assert sum(w for w,_,_ in law)==1
    return integrate(p,law),leaves


def main():
    assert not OUT.exists() and read(SOURCE/'decision.json')['batch_completed'];frozen=bindings(SOURCE)
    write(OUT/'entry.json',dict(bindings=frozen,independent_policy_replay_indices=[0,39],new_rollouts=0,training=False,G8_original=False))
    start=monotonic();graphs_checked=edges=certificates=policies=leaves=0;validated=[]
    try:
        inputs=read(PRE/'pure_inputs.json');results=read(SOURCE/'all_results.json')
        for r,case in zip(inputs,results):
            gg={}
            for depth in (8,12):
                c=case['depths'][str(depth)]
                if c['status']!='complete':continue
                path=ROOT/c['graph_path'];assert sha(path)==c['graph_sha256']
                g=SavedGraph(path,make(r,depth));gg[depth]=g;edges+=audit_graph(g);graphs_checked+=1
                assert rational(g.F)==c['F'] and rational(g.D)==c['D']
                certificates+=audit_joint(g,g.F,c['joint'])
                if r['index'] in (0,39):
                    for mode,target in (('EDF',g.F),('DP',g.D)):
                        actual,n=receiver_value(g,mode);assert actual==target;policies+=1;leaves+=n
                validated.append(dict(index=r['index'],depth=depth,states=len(g.nodes),joint_status=c['joint']['status']))
            if case['common12']['status']=='complete':
                vv=common(gg[8],gg[12]);assert rational(vv)==case['common12']['vectors']
                certificates+=audit_joint(gg[12],vv['F8'],case['common12']['joint_vs_F8'])
            if (r['index']+1)%10==0:print('reviewed',r['index']+1,'/40',flush=True)
        write(OUT/'validated_cases.json',validated)
        write(OUT/'decision.json',dict(review_passed=True,graphs_checked=graphs_checked,transition_edges_checked=edges,
            joint_candidates_and_bounds_checked=certificates,independent_receiver_policies=policies,
            independent_receiver_terminal_branches=leaves,seconds=monotonic()-start,new_rollouts=0,training=False,G8_original=False))
        print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:write(OUT/'failure.json',dict(error=repr(exc),graphs_checked=graphs_checked));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()
