from pathlib import Path
from fractions import Fraction as F
from time import monotonic
from unittest.mock import patch
import numpy as np
from . import run as engine
from .run import BASE,ROOT,read,write,sha,plain,values,paired
from .review import OUT as PARENT
from ..g8_three_arm_mvp_v1.run import verify,seal
from ...baselines.base_scheduler import choose

OUT=BASE/'artifacts/g8_public_contract_root_v1'
PROTO=BASE/'docs/G8_PUBLIC_CONTRACT_ROOT_V1_PROTOCOL.md'
SOURCE=engine.OUT
A='G8-MVP-v2/A0/1/main'
B='G8-MVP-v2/B1/0/main'


class Forced(engine.Scheduler):
    def __init__(self,observer,nominal,method,root_action):
        super().__init__(observer,nominal,method);self.root_action=root_action
    def select(self,ctx):
        decision=super().select(ctx)
        if len(self.rows)-1!=4:return decision
        row=self.rows[-1];assert ctx.tick==69128
        assert all(a in row['actions'] and row['legal'][row['actions'].index(a)] for a in (A,B))
        row['nominal_action']=row['action'];row['action']=self.root_action;row['single_root_intervention']=True
        return choose(ctx,next(p for p in ctx.candidates if p.packet_id==self.root_action),'fixed root intervention')


def main():
    assert not OUT.exists() and read(PARENT/'decision.json')['review_passed']
    frozen=dict(read(PARENT/'delivery_manifest.json')['bindings']);verify(frozen)
    for p in (PARENT/'delivery_manifest.json',PROTO,Path(__file__)):
        frozen[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'entry.json',dict(bindings=frozen,tapes=40,decision_index=4,tick=69128,
        methods=['A0_first','B1_first'],all40_before_result_selection=True,
        posthoc_development_diagnosis=True,new_training=False,G8_original=False))
    begin=monotonic();actual=reused=0
    try:
        bundles=read(engine.DRIFT/'private_tapes.json');rows={'A0_first':[],'B1_first':[]};regressions=[]
        for i,bundle in enumerate(bundles):
            assert monotonic()-begin<=300
            baseline=read(SOURCE/'runs/1_5/EC'/f'tape{i}.json')
            old=read(engine.DRIFT/'runs/1_5/stale'/f'tape{i}.json')
            original=baseline['actions'][4]['action'];assert original in (A,B)
            results={}
            for arm,action in (('A0_first',A),('B1_first',B)):
                if original==action:
                    trace=baseline;reused+=1
                    write(OUT/'runs'/arm/f'tape{i}.json',dict(reused_from=str((SOURCE/'runs/1_5/EC'/f'tape{i}.json').relative_to(ROOT)),
                        source_sha256=sha(SOURCE/'runs/1_5/EC'/f'tape{i}.json'),root_action=action))
                else:
                    with patch.object(engine,'Scheduler',lambda observer,nominal,method:Forced(observer,nominal,method,action)):
                        _,trace=engine.run_trial(bundle['worlds']['1/5'],'1/5','EC')
                    actual+=1;write(OUT/'runs'/arm/f'tape{i}.json',trace)
                    assert plain(trace['actions'][:4])==baseline['actions'][:4]
                r=trace['actions'][4];base=baseline['actions'][4]
                for key in ('observation','context','distribution','expected_cohort_costs','H','legal'):
                    assert plain(r[key])==base[key]
                assert r['action']==action
                for j,row in enumerate(trace['actions']):
                    if j==4 or row['distribution'] is None:continue
                    d=row['distribution'];vv=list(map(F,row['expected_cohort_costs']));cp={p['packet_id']:p for p in row['context']['candidates']}
                    k=min((k for k,ok in enumerate(d['legal']) if ok),key=lambda k:(vv[k],
                        cp[d['actions'][k]]['deadline_tick'] if d['actions'][k]!='idle' else 10**30,d['actions'][k]))
                    assert d['actions'][k]==row['action']
                rows[arm].append(values(trace));results[arm]=trace
            if baseline['metrics']['time_excess']>old['metrics']['time_excess']+1e-14:
                regressions.append(dict(tape=i,original_root=original,
                    EC_A0_U=next(f['U_ticks'] for f in baseline['metrics']['flows'] if f['flow']=='A0'),
                    old_A0_U=next(f['U_ticks'] for f in old['metrics']['flows'] if f['flow']=='A0'),
                    paired_A0_first_J=rows['A0_first'][-1]['business_J'],paired_B1_first_J=rows['B1_first'][-1]['business_J'],
                    paired_A0_first_time=rows['A0_first'][-1]['time_excess'],paired_B1_first_time=rows['B1_first'][-1]['time_excess']))
        assert actual==40 and reused==40 and len(regressions)==14
        write(OUT/'analysis.json',dict(means={arm:{k:float(np.mean([r[k] for r in rr])) for k in engine.KEYS} for arm,rr in rows.items()},
            A0_minus_B1=paired(rows['A0_first'],rows['B1_first']),EC_original_time_regressions=regressions,
            new_executions=actual,reused_executions=reused,logical_executions=80,
            new_training=False,seconds=monotonic()-begin,G8_original=False))
        write(OUT/'decision.json',dict(passed=True,all40_common_roots_checked=True,
            continuation_identical_rule=True,only_one_action_intervened=True,
            business_integrals_checked=True,development_conditional_sample_only=True,
            no_global_safety_or_RL_claim=True,G8_original=False))
        print(read(OUT/'analysis.json'),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc),actual=actual,reused=reused));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()
