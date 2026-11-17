from fractions import Fraction as F
from itertools import product
from pathlib import Path
from collections import Counter
from .run import OUT as SOURCE, BASE, ROOT, read, write, sha, audit_rows
from ..g8_three_arm_mvp_v1.run import verify, seal

OUT=BASE/'artifacts/g8_o_zh_mechanism_delivery_v1'
FINDINGS=BASE/'docs/G8_O_ZH_MECHANISM_FINDINGS_20261015.md'
INFO=BASE/'docs/G8_DRIFT_INFORMATION_AUDIT_20261014.md'
HISTORY=BASE/'docs/G8_RELATION_PRIMARY_PROGRESS_20261014.md'


def business_case(p, action):
    q=1-p;leaves=[]
    for first,second in product((False,True),repeat=2):
        weight=(q if first else p)*(q if second else p)
        if action=='a':
            # H-protected EDF: after a succeeds choose b; after a fails retry a.
            sx=int(first)+int(second and not first)
            sy=int(second and first)
            follow='b' if first else 'a'
        else:
            # After c, earliest-ID a precedes b and c's retry in the common last opportunity.
            sx=int(first)+int(second);sy=0;follow='a'
        rx=F(4-sx,4);ry=F(2-sy,2)
        J=(max(F(0),rx-F(1,5))+max(F(0),ry-F(1,5)))/2
        leaves.append(dict(first_success=first,second_success=second,second_action=follow,
            weight=str(weight),current_X_success=sx,current_Y_success=sy,
            average_excess=str(J),worst_flow_miss=str(max(rx,ry))))
    assert sum(F(r['weight']) for r in leaves)==1
    expectation={key:str(sum(F(r['weight'])*F(r[key]) for r in leaves))
                 for key in ('current_X_success','current_Y_success','average_excess','worst_flow_miss')}
    return dict(leaves=leaves,expectation=expectation)


def main():
    assert not OUT.exists() and read(SOURCE/'decision.json')['passed']
    frozen=dict(read(SOURCE/'delivery_manifest.json')['bindings']);verify(frozen)
    for p in (SOURCE/'delivery_manifest.json',FINDINGS,INFO,HISTORY,Path(__file__)):
        frozen[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'entry.json',dict(bindings=frozen,new_training=False,new_environment_executions=0,
        explanatory_business_branch_check=True,G8_original=False))
    try:
        rows=[];residual=[];classes=Counter();counts=Counter()
        for world in ('1/10','1/5'):
            for path in sorted((SOURCE/'components'/world.replace('/','_')).glob('tape*.json')):
                all_rows=read(path);audit_rows(all_rows)
                for r in all_rows:
                    if r['probability']!=world:continue
                    rows.append(r)
                    counts['states']+=1;counts['forced']+=r['forced'];counts['sufficient']+=r['sufficient']
                    counts['off_owner_effect']+=r['off_owner_service_effect']
                    counts['multiple_H']+=sum(r['legal'])>1
                    for pair in r['pairs']:
                        counts['pairs']+=1
                        counts['affine_pairs']+=pair['service_vector_affine']
                        i=r['flow_ids'].index(r['owners'][pair['a']]);j=r['flow_ids'].index(r['owners'][pair['b']])
                        c=F(pair['coefficient']) if pair['coefficient'] is not None else None
                        strict=(pair['service_vector_affine'] and (i==j or c>0 or (c==0 and F(r['Z'][i])==F(r['Z'][j]))))
                        assert strict==pair['strict_Z_order']
                    if not r['sufficient']:
                        assert len(r['pairs'])==1
                        pair=r['pairs'][0];a=r['actions'].index(pair['a']);b=r['actions'].index(pair['b'])
                        dz=F(r['gz'][a])-F(r['gz'][b]);dy=F(r['gy'][a])-F(r['gy'][b])
                        assert dy!=0 and r['B4']==r['Z_H'] and dz*dy>=0
                        label='reinforces_Z' if dz*dy>0 else 'resolves_Z_tie_same_as_EDF'
                        classes[label]+=1
                        residual.append(dict(world=world,tape=r['tape'],decision=r['decision'],
                            Z_score_difference=str(dz),time_score_difference=str(dy),classification=label,
                            B4=r['B4'],Z_H=r['Z_H']))
        assert counts['states']==10240 and len(residual)==10
        write(OUT/'residual_time_states.json',residual)
        counters=read(SOURCE/'counterexamples.json');branch_results={}
        for p in (F(1,10),F(1,5)):
            rr=next(r for r in counters if r['index']==3 and F(r['probability'])==p)
            aa=business_case(p,'a');cc=business_case(p,'c')
            for action,record in (('a',aa),('c',cc)):
                j=rr['actions'].index(action)
                assert F(record['expectation']['current_X_success'])==F(rr['X'][j][0])
                assert F(record['expectation']['current_Y_success'])==F(rr['X'][j][1])
                absolute=F(8,5)*F(record['expectation']['current_X_success'])+F(4,5)*F(record['expectation']['current_Y_success'])
                baseline=F(8,5)*F(rr['X'][-1][0])+F(4,5)*F(rr['X'][-1][1])
                assert absolute-baseline==F(rr['G'][j])
            assert F(cc['expectation']['average_excess'])>F(aa['expectation']['average_excess'])
            branch_results[str(p)]=dict(a=aa,c=cc,proxy_G_a=rr['G'][0],proxy_G_c=rr['G'][2],
                interpretation='higher debt-weighted G worsens expected contract excess and worst-flow miss in this retained B-class case')
        # Exact two-slot expectations under the explicitly stated common H-EDF continuation.
        for p in (F(1,10),F(1,5)):
            q=1-p
            assert (q+p*q)-q==p*q and q*q-q==-p*q
        write(OUT/'retained_counter_business_branches.json',branch_results)
        write(OUT/'decision.json',dict(passed=True,counts=dict(counts),time_residual_classes=dict(classes),
            finite_trajectory_ranking_fully_explained=True,retained_counterexamples_distinguish_O=True,
            retained_B_case_proxy_business_mismatch_verified=True,new_training=False,new_rollouts=0,
            broad_RL_impossible_claim=False,real_deployment_O_available=False,
            next_priority='audit a deployable business-aligned rule on realistic competitive states before attributing gains to RL',
            G8_original=False))
        print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()
