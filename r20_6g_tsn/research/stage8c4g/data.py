from dataclasses import replace
from fractions import Fraction as F
from copy import deepcopy
from r20_6g_tsn.structured_rl.opportunity import JointOpportunity
from r20_6g_tsn.research.stage8c3c.test_structured import fixture
from r20_6g_tsn.research.stage8c4f.profile import CASES
from r20_6g_tsn.research.stage8c4f.experiment import build_row
from rl_training.stage8c4f_approximator import MODEL
from .common import *
from .exact import ExactOpportunity,identical
from .structure import graph,isolated,analytical,coordinate_bounds

def source_states():
    states=[]
    for t in read(DEV):
        for k,r in enumerate(read(OLD/f'forward/42/{t["id"]}.json')['rule']):
            ob,ct,op=restore(r);states.append(('development','dev/'+t['id']+'/'+str(k),t['id'],ob,ct,op,None))
    for k,r in enumerate(read(ROOT/'artifacts/stage8c_guidance/opportunity_evidence.json')['enumeration']):
        ob,ct,op=fixture(deadlines=tuple(r['deadlines']),z=tuple(F(v) for v in r['weights']),attempts=tuple(r['initial_attempts']),L=r['opportunities'])
        override=tuple(q for q in MODEL.opportunities(max(r['deadlines'])) if q.start_tick>=ct.tick)[:r['opportunities']]
        states.append(('teacher','teacher/'+str(k),'',ob,ct,op,override))
    for nf in (2,4,6,8):
        for pattern in range(8):
            for hist in (0,1):
                origin=122880;dd=(30720,56400,61440,80640);classes=tuple('A' if j%2==0 else 'B' for j in range(nf))
                ob,ct,op=fixture(deadlines=tuple(origin+dd[(j+pattern)%4] for j in range(nf)),
                    z=tuple(1+j%3 for j in range(nf)),y=tuple(61440*hist if c=='A' else 0 for c in classes),
                    classes=classes,origin=origin,attempts=tuple((j+pattern//4)%2 for j in range(nf)),
                    first=tuple(origin-61440 if hist and c=='A' else None for c in classes))
                states.append(('supplement',f'supp/{nf}/{pattern}/{hist}','',ob,ct,op,None))
    for name,kw in CASES.items():
        ob,ct,op=fixture(**kw);override=tuple(q for q in MODEL.opportunities(max(kw['deadlines'])) if q.start_tick>=ct.tick)[:kw['L']] if kw.get('L') else None
        states.append(('core','core/'+name,'core/'+name,ob,ct,op,override))
    # Four interventions per physical family; all generation times already known.
    for family,ds in enumerate(((61440,56400,56400),(61440,61440,80640))):
        ob,ct,op=fixture(deadlines=ds,z=(F(11,10),1,1))
        states.append(('intervention',f'ext/{family}/base',f'ext/{family}',ob,ct,op,None))
        for kind in ('ready30000','ready50000','retry1','deadline30720'):
            third=ob.packets[2]
            third=replace(third,ready=int(kind[5:])) if kind.startswith('ready') else replace(third,attempts=1) if kind=='retry1' else replace(third,deadline=30720)
            ps=(*ob.packets[:2],third)
            cs=tuple(replace(c,ready_tick=third.ready,attempt_count=third.attempts,deadline_tick=third.deadline) if c.packet_id==third.packet_id else c for c in ct.candidates)
            cs=tuple(c for c in cs if c.ready_tick<=ct.tick and MODEL.optimistic_delivery(ct.end_tick)<=c.deadline_tick)
            oo=replace(ob,packets=ps,candidate_ids=tuple(c.packet_id for c in cs));cc=replace(ct,candidates=cs)
            op2=JointOpportunity(MODEL).calculate(oo,cc)
            states.append(('intervention',f'ext/{family}/{kind}',f'ext/{family}',oo,cc,op2,None))
    return states

def main():
    result={k:[] for k in ('development','teacher','supplement','core','intervention')};truth=[];falsepos=0;falseneg=0;positive=0;negative=0;bounds_n=0
    for corpus,rid,group,ob,ct,ref,override in source_states():
        opt=ExactOpportunity(MODEL).calculate(ob,ct,window_override=override)
        if not identical(opt,ref):raise ValueError('exact mismatch '+rid)
        row=build_row(rid,group,ob,ct,ref,override)
        if not group:row['group']=('geom/' if corpus=='teacher' else 'supp/')+row['geometry']
        s=row['features'];gr=graph(MODEL,ob,ct,ref.depth,override);s['graph']=gr['closure'];s['graph_direct']=gr['direct']
        local=isolated(MODEL,ob,ct,s,override);ana=analytical(MODEL,ob,ct,s,override)
        if ana is not None and not identical(ana,ref):raise ValueError('analytic mismatch '+rid)
        row['local']=[[[float(x),float(u)] for x,u in rr] for rr in local]
        row['analytic_exact']=ana is not None
        row['analytic_output']=[[[float(x),float(u/v.contract.period)] for x,u,v in zip(xx,uu,ob.flows)] for xx,uu in zip(ana.X,ana.U)] if ana is not None else None
        # Boundary corrections are separate from the isolated-flow baseline.
        row['boundary']=[[[r-l if ana else 0 for r,l in zip(tt,ll)] for tt,ll in zip(tr,lr)] for tr,lr in zip(row['target'],row['local'])]
        row['interaction']=[[[t-l-b for t,l,b in zip(tt,ll,bb)] for tt,ll,bb in zip(tr,lr,br)] for tr,lr,br in zip(row['target'],row['local'],row['boundary'])]
        bounds=coordinate_bounds(MODEL,ob,ct,s)
        for a,rr in enumerate(bounds):
            for i,((lx,ux),(lu,uu)) in enumerate(rr):
                if not lx<=ref.X[a][i]<=ux or not lu<=ref.U[a][i]/ob.flows[i].contract.period<=uu:raise ValueError('bound violation '+rid)
                bounds_n+=2
        for a,fid in enumerate(s['action_flow']):
            if fid<0:continue
            for j in range(len(ob.flows)):
                if j==fid:continue
                active=ref.delta_X[a][j]!=0 or (ref.time_masks[j] and ref.delta_U[a][j]!=0)
                linked=bool(gr['closure'][fid][j]);positive+=active;negative+=not active;falsepos+=linked and not active;falseneg+=active and not linked
                truth.append(dict(id=rid,action=s['action_ids'][a],source=fid,target=j,externality=active,edge=linked))
        result[corpus].append(row)
    write('dataset.json',result)
    write('structure_audit.json',dict(states=sum(map(len,result.values())),Fraction_coordinate_identity=True,
        graph_false_positive=falsepos,graph_false_negative=falseneg,graph_positive=positive,graph_negative=negative,graph_rows=truth,
        mathematical_bound_coordinates=bounds_n,bounds_violations=0,
        analytic_states={k:sum(r['analytic_exact'] for r in rr) for k,rr in result.items()},
        policy_updates=0,certification_access=False))
    print('4G exact identity',sum(map(len,result.values())),'graph FP/FN',falsepos,falseneg,flush=True)

if __name__=='__main__':main()
