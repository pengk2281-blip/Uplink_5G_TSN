from collections import Counter
from pathlib import Path
from time import monotonic
import sys
from .runtime import trial,METHODS
from ..g8_load_drift_v1.run import PRE as LOAD_PRE,OUT as LOAD,trace as baseline_trace
from ..g8_planning_value_v1.finalize import OUT as PARENT
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..g8_public_arrival_lookahead_v1.run import summarize
from ..g8_legal_choice_review_v1.run import from_packets
from ..g8_within_run_drift_v1.run import window_values
from ..g8_public_contract_rule_v1.run import rational

PRE=BASE/'artifacts/g8_causal_planning_preflight_v1'
OUT=BASE/'artifacts/g8_causal_planning_v1'
PROTO=BASE/'docs/G8_CAUSAL_PLANNING_V1_PROTOCOL.md'


def bindings(parent):
    frozen=dict(read(parent/'delivery_manifest.json')['bindings']);verify(frozen)
    for p in (parent/'delivery_manifest.json',PROTO,LOAD_PRE/'tapes.json',*sorted(Path(__file__).parent.glob('*.py'))):
        frozen[p.relative_to(ROOT).as_posix()]=sha(p)
    expected=read(LOAD/'delivery_manifest.json')['bindings']
    for i in range(40):
        p=LOAD/'runs/recent'/f'tape{i}.json';name=p.relative_to(ROOT).as_posix()
        assert sha(p)==expected[name];frozen[name]=expected[name]
    return frozen


def trace(method,i):return read(OUT/'runs'/method/f'tape{i}.json')


def preflight():
    assert not PRE.exists();frozen=bindings(PARENT);write(PRE/'entry.json',dict(bindings=frozen,training=False,G8_original=False));start=monotonic()
    try:
        tapes=read(LOAD_PRE/'tapes.json')
        for i in (0,39):
            tr=trial(tapes[i],'disabled',i,PRE/'disabled');old=baseline_trace('recent',i)
            assert tr['metrics']==old['metrics'] and tr['packet_outcomes']==old['packet_outcomes']
            assert [(r['tick'],r['action']) for r in tr['actions']]==[(r['tick'],r['action']) for r in old['actions']]
            assert not tr['planning_records'] and tr['intervention_start'] is None
            write(PRE/f'disabled_tape{i}.json',tr)
        write(PRE/'decision.json',dict(passed=True,disabled_wrapper_full_replays=2,baseline_unchanged=True,
            seconds=monotonic()-start,training=False,G8_original=False));print(read(PRE/'decision.json'),flush=True)
    except BaseException as exc:write(PRE/'failure.json',dict(error=repr(exc)));raise
    finally:seal(PRE,frozen)


def run():
    assert not OUT.exists() and read(PRE/'decision.json')['passed'];frozen=bindings(PRE)
    write(OUT/'entry.json',dict(bindings=frozen,methods=METHODS,coordinates=list(range(40)),refresh_offsets=[0,4,8],training=False,G8_original=False))
    start=monotonic();complete=0;failures=[]
    try:
        tapes=read(LOAD_PRE/'tapes.json')
        for method in METHODS:
            for i,tape in enumerate(tapes):
                try:
                    tr=trial(tape,method,i,OUT/method);write(OUT/'runs'/method/f'tape{i}.json',tr);complete+=1
                except Exception as exc:
                    item=dict(method=method,index=i,error=repr(exc));write(OUT/'failures'/method/f'tape{i}.json',item);failures.append(item)
                if (i+1)%10==0:print(dict(method=method,done=i+1,complete=complete,failures=len(failures),seconds=monotonic()-start),flush=True)
        write(OUT/'coverage.json',dict(planned=80,complete=complete,failures=failures));assert not failures,'fixed cases incomplete; not imputed'
        vals={'recent':[from_packets(baseline_trace('recent',i)['packet_outcomes'],baseline_trace('recent',i)['metrics']) for i in range(40)]}
        posts={'recent':[window_values(baseline_trace('recent',i),32*30720) for i in range(40)]};stats={}
        for method in METHODS:
            vals[method]=[];posts[method]=[];plans=Counter();selections=Counter();changes=0
            for i in range(40):
                tr=trace(method,i);vals[method].append(from_packets(tr['packet_outcomes'],tr['metrics']));posts[method].append(window_values(tr,32*30720))
                plans.update(r['status'] for r in tr['planning_records']);selections.update(r['selection_reason'] for r in tr['actions'] if r['intervention'])
                changes+=sum(r['action']!=r['baseline_action'] for r in tr['actions'])
            stats[method]=dict(plan_statuses=dict(plans),window_selections=dict(selections),within_state_action_changes=changes)
        analysis={}
        for anchor in ('recent','causal_EDF12'):
            analysis['vs_'+anchor]={method:{part:summarize(vals[anchor][lo:hi],vals[method][lo:hi])
                for part,lo,hi in (('all',0,40),('first_half',0,20),('second_half',20,40))} for method in METHODS}
            for method in METHODS:analysis['vs_'+anchor][method]['post32ms']=summarize(posts[anchor],posts[method])
        write(OUT/'analysis.json',analysis);write(OUT/'planning_and_fallbacks.json',stats)
        write(OUT/'paired_values.json',rational([dict(index=i,method=m,full=vals[m][i],post32ms=posts[m][i]) for m in vals for i in range(40)]))
        write(OUT/'decision.json',dict(execution_passed=True,new_complete_trajectories=complete,failures=0,
            joint_repeatable_vs_recent=all(analysis['vs_recent']['causal_joint12'][p]['joint_mean'] for p in ('all','first_half','second_half')),
            joint_repeatable_vs_EDF12=all(analysis['vs_causal_EDF12']['causal_joint12'][p]['joint_mean'] for p in ('all','first_half','second_half')),
            seconds=monotonic()-start,training=False,G8_original=False));print(read(OUT/'decision.json'),stats,flush=True)
    except BaseException as exc:write(OUT/'failure.json',dict(error=repr(exc),complete_trajectories=complete));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':{'preflight':preflight,'run':run}[sys.argv[1]]()
