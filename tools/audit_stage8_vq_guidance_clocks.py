"""Independent transition/cost clock and realized drift audit, evaluator only."""
from fractions import Fraction
from r20_6g_tsn.experiments.stage8_vq_guidance import OUT,read
from r20_6g_tsn.verification.stage7_integrity import write


def main():
    files=sorted((OUT/'evaluation/replays').glob('*.json'));failures=[];steps=batches=0
    for path in files:
        r=read(path)
        for a,b in zip(r['guidance_cost_steps'],r['rl_steps']):
            steps+=1
            if (a['decision_tick']!=b['tick'] or a['next_tick']!=b['next_tick'] or a['base_reward']!=b['reward']
                    or a['terminated']!=b['terminated'] or type(a['decision_tick']) is not int or type(a['next_tick']) is not int):
                failures.append(dict(file=path.name,reason='transition clock/reward identity'))
            for cost in r['guidance_cost_rows'][a['settlement_start']:a['settlement_end']]:
                if cost['reported_at_tick']!=a['next_tick'] or cost['deadline_tick']>a['next_tick']:
                    failures.append(dict(file=path.name,reason='settlement observation time'))
        for row in r['proxy_settlements']:
            batches+=1;z=Fraction(row['Z_before']);zp=Fraction(row['Z_after'])
            g=Fraction(row['M'])-Fraction(1,10)*row['N']
            if zp!=max(Fraction(0),z+g) or (zp*zp-z*z)/2>z*g+g*g/2:
                failures.append(dict(file=path.name,reason='realized drift inequality'))
    result=dict(passed=len(files)==1872 and not failures,replays=len(files),steps=steps,batches=batches,
        failures=failures,G8=False,online_future_labels=False,
        scope='offline audit only; same-action transition credit, no missing/drift theorem novelty claim')
    write(OUT/'clock_audit.json',result);print({k:v for k,v in result.items() if k!='failures'})
    return result['passed']


if __name__=='__main__':raise SystemExit(0 if main() else 1)
