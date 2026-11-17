from pathlib import Path
from types import SimpleNamespace as NS
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..stage8c4h.replay import unavailable_segments,between
from ...structured_rl.contracts import make_contract

OUT=BASE/'artifacts/g8_stop_time_audit_v1'
SOURCE=BASE/'artifacts/g8_stop_calibration_v1'
PARENT=BASE/'artifacts/g8_stop_calibration_review_v1'


def reconstruct(trace):
    contracts={f:make_contract(f,f[0]) for f in ('A0','A1','B0','B1')}
    packets={p['packet_id']:NS(flow_id=p['flow'],on_time=p['on_time'],
        delivery_tick=p['delivery'],deadline_tick=p['deadline']) for p in trace['packet_outcomes']}
    obj=NS(observer=NS(contracts=contracts),packets=packets)
    horizon=trace['metrics']['accounting_tick']
    streams={}
    for r in trace['metrics']['flows']:
        if r['traffic_class']!='A':continue
        segments=unavailable_segments(obj,r['flow'],horizon)
        assert between(segments,0,horizon)==r['U_ticks']
        streams[r['flow']]=dict(segments=segments,U_ticks=r['U_ticks'],
            survival_ticks=contracts[r['flow']].survival_ticks)
    return streams


def main():
    assert not OUT.exists()
    parent=read(PARENT/'delivery_manifest.json')
    verify(parent['bindings'])
    frozen=dict(parent['bindings'])
    for p in (PARENT/'delivery_manifest.json',*sorted(Path(__file__).parent.glob('*.py'))):
        frozen[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'entry.json',dict(bindings=frozen,new_training=False,new_environment_executions=0,
        new_teacher_queries=0,reference='inherited packet-timeline unavailable_segments, separate from receiver ledger'))
    try:
        models=read(SOURCE/'entry.json')['model_sources']
        checked=0;case={}
        for name in models:
            for i in range(100):
                trace=read(SOURCE/name/f'tape{i}.json')
                streams=reconstruct(trace)
                checked+=len(streams)
                if name in ('common0','RL50') and i==69:
                    case[name]=dict(streams=streams,packet_timeline_A0=[p for p in trace['packet_outcomes'] if p['flow']=='A0'],
                        actions=trace['actions'])
        assert checked==1800
        before=case['common0']['streams']['A0']['U_ticks']
        after=case['RL50']['streams']['A0']['U_ticks']
        assert after-before==61439
        changes=[dict(tick=a['tick'],BC_action=a['action'],RL_action=b['action'])
            for a,b in zip(case['common0']['actions'],case['RL50']['actions']) if a['action']!=b['action']]
        write(OUT/'time_case69.json',dict(case=case,action_differences=changes,
            additional_A0_U_ticks=after-before,additional_A0_U_ms=(after-before)/30720,
            diagnostic_only=True,not_a_single_action_counterfactual=True))
        write(OUT/'decision.json',dict(packet_integral_review_passed=True,availability_streams_checked=checked,
            new_environment_executions=0,new_training=False,additional_A0_U_ticks=after-before,
            G8_original=False))
        print(dict(availability_streams_checked=checked,
            case69_streams={n:v['streams'] for n,v in case.items()},action_differences=changes),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()
