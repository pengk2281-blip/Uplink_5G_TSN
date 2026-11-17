from fractions import Fraction as F
from pathlib import Path
from time import monotonic
from .public_dp import PublicDP, Limit
from .review import OUT as PARENT, all_policy_vectors, exact_support
from .run_v1_1 import OUT as SOURCE, existing
from ..g8_time_control_audit_v1.run import OUT as ROOTS
from ..g8_public_contract_rule_v1 import run as engine
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_relation_table_v1_2.run import restore
from ..g8_legal_choice_review_v1.run import from_packets
from ...model.config import load_model_config

OUT=BASE/'artifacts/g8_continuation_physical_DP_v1'
PROTO=BASE/'docs/G8_CONTINUATION_PHYSICAL_DP_V1_PROTOCOL.md'


class PhysicalDP(PublicDP):
    def __init__(self,model,obs,ctx):
        super().__init__(model,obs,ctx)
        self.root_actions=tuple(self.ids.index(p.packet_id) for p in ctx.candidates)+(None,)
    def allowed(self,k,state):
        return tuple(j for j,(attempt,ready,ok,_) in enumerate(state) if not ok and attempt<self.model.max_attempts
            and ready<=self.ops[k].start_tick and k in self.eligible[j])+(None,)


def main():
    assert not OUT.exists();frozen=dict(read(PARENT/'delivery_manifest.json')['bindings']);verify(frozen)
    for path in (PARENT/'delivery_manifest.json',PROTO,Path(__file__)):
        frozen[path.relative_to(ROOT).as_posix()]=sha(path)
    write(OUT/'entry.json',dict(bindings=frozen,roots=24,new_executions=0,new_training=False,
        all_physical_actions_and_idle=True,nominal_probability='1/10',G8_original=False))
    start=monotonic()
    try:
        roots=read(ROOTS/'public_roots.json');oldDP=read(SOURCE/'local_DP.json');model=load_model_config(require_verified_gates=False)
        local=[];witnesses=[];maxcost=0
        for row in oldDP:
            p,i=row['world'],row['tape'];root=roots[p][i];obs,ctx=restore(root['observation'],root['context'])
            assert monotonic()-start<600
            a=existing(p,i,'original');b=existing(p,i,'warning')
            av=from_packets(a['packet_outcomes'],a['metrics']);bv=from_packets(b['packet_outcomes'],b['metrics'])
            delta={k:bv[k]-av[k] for k in engine.KEYS}
            joint=delta['time_excess']<0 and all(delta[k]<=0 for k in ('business_J','average_excess','worst_flow_miss')) \
                and all(delta[k]>=0 for k in ('on_time_ratio','satisfied_ratio'))
            witnesses.append(dict(world=p,tape=i,joint_sample_path_witness=joint,
                nonworse_all_metrics=all(delta[k]<=0 for k in ('business_J','average_excess','worst_flow_miss','time_excess'))
                    and all(delta[k]>=0 for k in ('on_time_ratio','satisfied_ratio')),
                deltas={k:str(v) for k,v in delta.items()},
                original_actions_sha256=sha(engine.OUT/'runs'/p.replace('/','_')/'EC'/f'tape{i}.json'),
                public_root_selected_before_intervention=True,policy_used_no_future_outcomes=True))
            try:
                problem=PhysicalDP(model,obs,ctx);assert set(problem.root_actions)==set(problem.allowed(0,problem.initial))
                points=problem.frontier(0,problem.initial);counter=[0]
                vectors=all_policy_vectors(problem,0,problem.initial,counter)
                independent={v for v in vectors if not any(w!=v and all(x<=y for x,y in zip(w,v)) for w in vectors)}
                assert independent==set(points)
                baseline=tuple(map(F,row['baseline']));assert baseline in vectors
                best=min(v[0]+v[1] for v in vectors);assert best==problem.best_J(0,problem.initial)
                assert best<=F(row['min_J'])
                certificate=exact_support(vectors,baseline)
                jointDP=[v for v in vectors if v[1]<baseline[1] and all(v[j]<=baseline[j] for j in (0,2,3,4))]
                local.append(dict(world=p,tape=i,completed=True,states=problem.nodes,
                    unpruned_nodes=counter[0],distinct_policy_vectors=len(vectors),pareto=list(map(lambda v:list(map(str,v)),points)),
                    same_pareto_as_H=set(points)=={tuple(map(F,v)) for v in row['pareto']},
                    best_J=str(best),joint_deterministic=bool(jointDP),
                    exact_randomization_exclusion=certificate))
            except Limit as exc:local.append(dict(world=p,tape=i,completed=False,unknown_reason=str(exc)))
        write(OUT/'local_physical_DP.json',local);write(OUT/'full_trajectory_witnesses.json',witnesses)
        completed=[r for r in local if r['completed']]
        write(OUT/'decision.json',dict(passed=True,physical_DP_completed=len(completed),unknown=24-len(completed),
            all_physical_action_roots=24,same_pareto_as_H=sum(r['same_pareto_as_H'] for r in completed),
            local_deterministic_joint_improvements=sum(r['joint_deterministic'] for r in completed),
            local_exact_randomization_exclusions=sum(r['exact_randomization_exclusion'] is not None for r in completed),
            full_trajectory_sample_path_joint_witnesses=sum(r['joint_sample_path_witness'] for r in witnesses),
            sample_path_witnesses_are_not_expected_policy_gain=True,full_system_upper_bound_computed=False,
            hard_overload_proved=False,online_rule_impossibility_proved=False,
            new_executions=0,new_training=False,seconds=monotonic()-start,G8_original=False))
        print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()
