from fractions import Fraction as F
from pathlib import Path
from itertools import product
from time import monotonic
from .public_dp import PublicDP
from .run_v1_1 import OUT as SOURCE, existing
from ..g8_time_control_audit_v1.run import OUT as ROOTS
from ..g8_public_contract_rule_v1 import run as engine
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_relation_table_v1_2.run import restore
from ..g8_legal_choice_review_v1.run import from_packets
from ..stage8c4n.structure import safety
from ...model.config import load_model_config

OUT=BASE/'artifacts/g8_continuation_attribution_review_v1'


def all_policy_vectors(problem,k,state,counter):
    # No caching, no dominance pruning; explicitly combine contingent policies.
    counter[0]+=1;assert counter[0]<100000
    if k==4:return {problem.metrics(state)}
    vectors=set();aa=problem.root_actions if k==0 else problem.allowed(k,state)
    for a in aa:
        children=problem.children(k,state,a)
        sets=[all_policy_vectors(problem,k+1,nxt,counter) for _,nxt in children]
        for vv in product(*sets):
            vectors.add(tuple(sum((p*v[j] for (p,_),v in zip(children,vv)),F(0)) for j in range(5)))
    return vectors


def exact_support(points,baseline):
    # A positive weight on average cost and unit weight on time supplies a
    # rational separating certificate for all randomized policy mixtures.
    candidates={F(1)}
    for v in points:
        if v[0]!=baseline[0]:candidates.add((baseline[1]-v[1])/(v[0]-baseline[0]))
    for weight in sorted(w for w in candidates if w>0):
        bound=baseline[1]+weight*baseline[0]
        gaps=[v[1]+weight*v[0]-bound for v in points]
        if min(gaps)>=0:
            return dict(average_weight=str(weight),time_weight='1',bound=str(bound),
                gaps=list(map(str,gaps)),all_points_affine_collinear=all(g==0 for g in gaps),
                arbitrary_randomization_cannot_strictly_reduce_time_without_increasing_average=True)
    return None


def main():
    assert not OUT.exists();frozen=dict(read(SOURCE/'delivery_manifest.json')['bindings']);verify(frozen)
    for path in (SOURCE/'delivery_manifest.json',Path(__file__)):
        frozen[path.relative_to(ROOT).as_posix()]=sha(path)
    write(OUT/'entry.json',dict(bindings=frozen,new_executions=0,new_training=False,G8_original=False))
    start=monotonic()
    try:
        roots=read(ROOTS/'public_roots.json');checks=read(SOURCE/'continuation_checks.json')
        pairs=read(SOURCE/'paired_results.json');dp=read(SOURCE/'local_DP.json');model=load_model_config(require_verified_gates=False)
        count=0;replays=0;certificates=[]
        for row in checks:
            p,i,first=row['world'],row['tape'],row['first'];old=existing(p,i,first)
            r=old['actions'][row['index']];obs,ctx=restore(r['observation'],r['context'])
            v=safety(model,obs,ctx,use_dominance=False)
            assert list(v.actions)==r['actions'] and list(v.h_mask)==r['legal']
            candidates={c.packet_id:c for c in ctx.candidates}
            ids=[a for a,ok in zip(v.actions,v.h_mask) if ok and a!='idle']
            expected=min(ids,key=lambda a:(candidates[a].deadline_tick,a)) if ids else 'idle'
            assert expected==row['EDF']==row['EC']==r['action'] and row['equal'];count+=1
        assert count==144
        for pair in pairs:
            p,i,first=pair['world'],pair['tape'],pair['first'];old=existing(p,i,first)
            vv=from_packets(old['packet_outcomes'],old['metrics'])
            assert all(vv[k]==F(pair['baseline'][k]) for k in engine.KEYS)
            assert not pair['tail_differences'] and all(F(v)==0 for v in pair['EDF_minus_EC'].values())
            assert pair['exact_action_identity_reuse']
            if pair['full_replay']:
                new=read(SOURCE/'replays'/p.replace('/','_')/first/f'tape{i}.json')
                ww=from_packets(new['packet_outcomes'],new['metrics'])
                for k in ('actions','metrics','packet_outcomes','distribution_queries','online_reference_calls'):
                    assert new[k]==old[k]
                assert all(ww[k]==vv[k] for k in engine.KEYS);replays+=1
        assert replays==8
        for row in dp:
            assert row['completed'];p,i=row['world'],row['tape'];root=roots[p][i]
            obs,ctx=restore(root['observation'],root['context']);problem=PublicDP(model,obs,ctx)
            counter=[0];vectors=all_policy_vectors(problem,0,problem.initial,counter)
            frontier={v for v in vectors if not any(w!=v and all(x<=y for x,y in zip(w,v)) for w in vectors)}
            reported={tuple(map(F,v)) for v in row['pareto']};assert frontier==reported
            baseline=tuple(map(F,row['baseline']));assert baseline in vectors
            assert min(v[0]+v[1] for v in vectors)==F(row['min_J'])<F(row['EC_J'])
            assert not any(v[1]<baseline[1] and all(v[j]<=baseline[j] for j in (0,2,3,4)) for v in vectors)
            certificate=exact_support(vectors,baseline)
            assert certificate is not None,'no exact randomization certificate; numerical LP alone is insufficient'
            certificates.append(dict(world=p,tape=i,distinct_full_policy_vectors=len(vectors),
                Pareto_vectors=len(frontier),unpruned_recursion_nodes=counter[0],**certificate))
        write(OUT/'exact_certificates.json',certificates)
        write(OUT/'decision.json',dict(review_passed=True,public_H_EDF_windows=count,
            full_paired_branches=len(pairs),full_replays_independently_integrated=replays,
            local_frontiers_independently_exhausted=len(certificates),
            exact_rational_randomization_exclusions=len(certificates),
            all_frontier_points_affine=sum(c['all_points_affine_collinear'] for c in certificates),
            no_full_system_infeasibility_proof=True,new_executions=0,new_training=False,
            seconds=monotonic()-start,G8_original=False))
        print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()
