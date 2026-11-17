from dataclasses import asdict
from pathlib import Path
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..g8_bc_continuation_v1.run import replay

OUT=BASE/'artifacts/g8_stop_choice_audit_v1'
SOURCE=BASE/'artifacts/g8_stop_calibration_v1'
PARENT=BASE/'artifacts/g8_stop_time_audit_v1'


def main():
    assert not OUT.exists()
    parent=read(PARENT/'delivery_manifest.json');verify(parent['bindings'])
    frozen=dict(parent['bindings'])
    for p in (PARENT/'delivery_manifest.json',*sorted(Path(__file__).parent.glob('*.py'))):
        frozen[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'entry.json',dict(bindings=frozen,tape=69,policies=['common0','RL50'],
        diagnostic_action_replays=2,new_training=False,new_teacher_queries=0,
        diagnostic_scope='recover actual public state; not a single-action counterfactual'))
    try:
        tape=read(SOURCE/'calibration_tapes.json')[69]
        cases={}
        for name in ('common0','RL50'):
            old=read(SOURCE/name/'tape69.json')
            _,records,trace=replay(tape,old)
            write(OUT/f'{name}_replay.json',trace)
            selected=[]
            for r in records:
                if r['ctx'].tick not in (1789448,1802616):continue
                idx=r['action_index']
                selected.append(dict(tick=r['ctx'].tick,selected_action=r['view'].actions[idx],
                    selected_H_legal=bool(r['view'].h_mask[idx]),H=r['view'].H,
                    actions=r['view'].actions,H_mask=r['view'].h_mask,public_state=asdict(r['obs']),
                    physical_candidates=[dict(packet_id=p.packet_id,flow=p.flow_id,
                        deadline=p.deadline_tick,attempts=p.attempt_count) for p in r['ctx'].candidates]))
            assert len(selected)==2
            cases[name]=selected
        write(OUT/'public_choices.json',cases)
        write(OUT/'decision.json',dict(replay_passed=True,diagnostic_action_replays=2,
            new_training=False,new_teacher_queries=0,G8_original=False,
            RL_selected_H_legal=[r['selected_H_legal'] for r in cases['RL50']]))
        print({name:[{k:r[k] for k in ('tick','selected_action','selected_H_legal','actions','H','H_mask')}
            for r in rows] for name,rows in cases.items()},flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()
