from collections import defaultdict,Counter
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
import hashlib,json,struct
import numpy as np
from ...research.mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal
from ...research.mainline_behavior_contract_review_20261008.common import load_metadata
OUT=BASE/'artifacts/g8_original_entry_v1'
PARENT=BASE/'artifacts/mainline_warm_transfer_close_v1'
PROTO=BASE/'docs/G8_ORIGINAL_REENTRY_V1_PROTOCOL.md'

def tie_order(m):
    legal=[j for j,v in enumerate(m['mask']) if v]
    return sorted(legal,key=lambda j:(m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))

def key(m):
    x=np.zeros((9,27),dtype='<f8');n=len(m['features']);x[:n]=np.asarray(m['features'],dtype=np.float64)
    present=bytes([1]*n+[0]*(9-n));mask=bytes([int(v) for v in m['mask']]+[0]*(9-len(m['mask'])))
    return x.tobytes()+present+mask+bytes(tie_order(m))

def reference_key(m):
    vals=[float(v) for row in m['features'] for v in row];vals.extend([0.]*(9*27-len(vals)))
    n=len(m['features']);order=sorted((j for j,ok in enumerate(m['mask']) if ok),key=lambda j:(m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))
    return b''.join(struct.pack('<d',v) for v in vals)+bytes([1]*n+[0]*(9-n))+bytes([int(v) for v in m['mask']]+[0]*(9-len(m['mask'])))+bytes(order)

def ideal_key(m):
    # Exact stored feature values interpreted as real numbers. This is not
    # the rounded torch.sum interface and is explicitly secondary.
    x=[[F(float(v)) for v in row] for row in m['features']];n=len(x)
    mean=[sum((row[j] for row in x),F())/n for j in range(27)]
    legal=[j for j,v in enumerate(m['mask']) if v];order=tie_order(m);rank={j:k for k,j in enumerate(order)}
    return tuple((tuple(x[j]+mean),rank[j]) for j in legal)

def stats(indices,meta):
    legal=[j for j,v in enumerate(meta[indices[0]]['mask']) if v]
    sets=[];costs={j:F() for j in legal};hits=Counter()
    for i in indices:
        m=meta[i];g=list(map(F,m['guidance']));best=max(g[j] for j in legal)
        opt={j for j in legal if g[j]==best};sets.append(opt);hits.update(opt)
        for j in legal:costs[j]+=best-g[j]
    shared=set.intersection(*sets);minimum=min(costs.values())
    return dict(rows=len(indices),common_optimal=sorted(shared),conflict=not shared,minimum_total_regret=str(minimum),
                minimum_deterministic_errors=len(indices)-max(hits.values()),per_action_total_regret={str(j):str(v) for j,v in costs.items()})

def independent_stats(indices,meta):
    legal=[i for i,v in enumerate(meta[indices[0]]['mask']) if v]
    intersection=set(legal);loss=[];mistakes=[]
    for a in legal:
        total=F();bad=0
        for i in indices:
            g=[F(s) for s in meta[i]['guidance']];maximum=max(g[j] for j in legal)
            total+=maximum-g[a];bad+=int(g[a]!=maximum)
        loss.append(total);mistakes.append(bad)
    for i in indices:
        g=[F(v) for v in meta[i]['guidance']];maximum=max(g[j] for j in legal)
        intersection={a for a in intersection if g[a]==maximum}
    return dict(common_optimal=sorted(intersection),minimum_total_regret=str(min(loss)),minimum_deterministic_errors=min(mistakes))

def controls():
    features=[[0.]*27,[0.]*27];base=dict(features=features,mask=[True,True],actions=['a','b'],deadlines={'a':1,'b':2},guidance=['1','1'])
    second=dict(base,guidance=['1','1'],target=1);assert not stats([0,1],[base,second])['conflict']
    c=dict(base,guidance=['1','0']);d=dict(base,guidance=['0','1']);assert key(c)==key(d)==reference_key(c)
    s=stats([0,1],[c,d]);assert s['conflict'] and s['minimum_total_regret']=='1' and s['minimum_deterministic_errors']==1
    for numerator in range(11):
        p=F(numerator,10);assert p*F(s['per_action_total_regret']['0'])+(1-p)*F(s['per_action_total_regret']['1'])>=F(s['minimum_total_regret'])
    different=dict(base,deadlines={'a':3,'b':2});assert key(base)!=key(different)
    illegal=dict(base,mask=[True,False]);changed=dict(illegal,features=[features[0],[1.]*27]);assert key(illegal)!=key(changed)
    return dict(passed=True,checks=5,names=['same_G_different_point_label_not_conflict','disjoint_optimal_sets_detected',
        'random_mixture_cannot_beat_alias_average_regret_lower_bound','tie_order_in_signature','illegal_present_row_retained'])

def main():
    if OUT.exists():raise FileExistsError('one additive observation audit')
    begin=monotonic();m=read(PARENT/'delivery_manifest.json');e=dict(bindings=dict(m['bindings']),external=m['external'])
    for p in [PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))]:e['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    verify(e['bindings'],e['external']);write_at(OUT,'entry.json',dict(e,authorization='用户明确要求以通过原G8为目标推进工作',new_training=False,held_out_access=False))
    try:
        write_at(OUT,'controls.json',controls());meta,_=load_metadata();groups=defaultdict(list);ideal=defaultdict(list);inside=[]
        for i,r in enumerate(meta):
            assert key(r)==reference_key(r);groups[key(r)].append(i)
            # Keep actual index identities in the ideal key to avoid claiming
            # differently masked/permuted states equivalent without mapping.
            ideal[(tuple(r['mask']),ideal_key(r))].append(i)
            legal=[j for j,v in enumerate(r['mask']) if v]
            for at,a in enumerate(legal):
                for b in legal[at+1:]:
                    if r['features'][a]==r['features'][b] and F(r['guidance'][a])!=F(r['guidance'][b]):inside.append(dict(index=i,actions=[a,b],ideal_equal_scores=True,guidance=[r['guidance'][a],r['guidance'][b]]))
        details=[];ideal_conflicts=[];lower=F();errors=0
        for k,ids in groups.items():
            s=stats(ids,meta);ref=independent_stats(ids,meta)
            assert all(s[f]==ref[f] for f in ref);lower+=F(s['minimum_total_regret']);errors+=s['minimum_deterministic_errors']
            if len(ids)>1:details.append(dict(signature_sha256=hashlib.sha256(k).hexdigest(),indices=ids,**s))
        for k,ids in ideal.items():
            # All masks equal by construction: original action index preserved.
            s=stats(ids,meta)
            if s['conflict']:ideal_conflicts.append(dict(indices=ids,**s))
        conflicts=[r for r in details if r['conflict']]
        out=dict(states=len(meta),exact_input_groups=len(groups),repeated_groups=len(details),repeated_rows=sum(r['rows'] for r in details),
            conflicting_groups=len(conflicts),conflicting_rows=sum(r['rows'] for r in conflicts),minimum_total_structural_regret=str(lower),
            minimum_deterministic_errors=errors,minimum_deterministic_error_fraction=errors/len(meta),
            independent_key_and_all_group_lower_bound_review_passed=True,ideal_legal_input_conflicts=ideal_conflicts,ideal_within_state_equal_features=inside,
            actual_full_input_conflicts=conflicts,no_conflict_does_not_prove_sufficiency=True,
            G8_original=False,G8_claims_closure=True,seconds=monotonic()-begin,new_network_forwards=0,new_parameter_positions=0,new_teacher_queries=0)
        write_at(OUT,'groups.json',details);write_at(OUT,'analysis.json',out)
        write_at(OUT,'decision.json',dict(passed=True,status='DEVELOPMENT_OBSERVATION_IDENTIFIABILITY_AUDIT_CLOSED',
            actual_observation_conflict_found=bool(conflicts),G8_original=False,new_training_permission=False))
        verify(e['bindings'],e['external'])
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,e)
    print({k:out[k] for k in ['states','exact_input_groups','repeated_groups','conflicting_groups','conflicting_rows','minimum_total_structural_regret','minimum_deterministic_errors','seconds']},flush=True)

if __name__=='__main__':main()
