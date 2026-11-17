from pathlib import Path
from .physical import OUT as PARENT
from .run_v1_1 import OUT as SOURCE
from .review import OUT as REVIEW
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha
from ..g8_three_arm_mvp_v1.run import verify, seal

OUT=BASE/'artifacts/g8_continuation_attribution_delivery_v1'
FINDINGS=BASE/'docs/G8_END_TO_END_LEARNING_ADMISSION_FINDINGS_20261015.md'


def main():
    assert not OUT.exists()
    frozen=dict(read(PARENT/'delivery_manifest.json')['bindings']);verify(frozen)
    for path in (PARENT/'delivery_manifest.json',FINDINGS,Path(__file__)):
        frozen[path.relative_to(ROOT).as_posix()]=sha(path)
    write(OUT/'entry.json',dict(bindings=frozen,new_executions=0,new_training=False,G8_original=False))
    try:
        a=read(SOURCE/'analysis.json');r=read(REVIEW/'decision.json');p=read(PARENT/'decision.json')
        assert a['realized_EC_EDF_action_differences']==a['end_to_end_metric_changed']==0
        assert r['review_passed'] and r['exact_rational_randomization_exclusions']==24
        assert p['physical_DP_completed']==p['same_pareto_as_H']==p['local_exact_randomization_exclusions']==24
        assert p['full_trajectory_sample_path_joint_witnesses']==2
        write(OUT/'decision.json',dict(passed=True,independent_review_passed=True,
            realized_four_opportunity_mismatch_supported=False,
            local_all_physical_DP_randomization_excluded_roots=24,
            full_sample_path_joint_witnesses=2,full_system_bound='not_computed',
            hard_overload_proved=False,explicit_rule_online_impossibility_proved=False,
            RL_new_training_admitted=False,RL_independent_gain_verified=False,
            prior_continuous_safety_failures_preserved=True,G8_original=False))
        print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()
