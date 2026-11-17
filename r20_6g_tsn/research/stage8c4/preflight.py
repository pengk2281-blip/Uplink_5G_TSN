"""Gradient and zero-readout learning sanity on disposable diagnostic actors."""
from io import StringIO
import unittest
from dataclasses import replace
from fractions import Fraction as F
from rl_training.stage8c4_runtime import torch,DevelopmentActor,VectorCritic,gradients,parameter_hash
from r20_6g_tsn.research.stage8c3c.test_structured import fixture
from .common import write,read,ROOT,REPO,OUT,PRE,sha

def main():
    stream=StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromName('r20_6g_tsn.research.stage8c4.test_training'))
    write('preflight_tests.json',dict(tests=result.testsRun,passed=result.wasSuccessful(),log=stream.getvalue()))
    if not result.wasSuccessful():print(stream.getvalue());raise SystemExit(2)
    o,c,O=fixture(classes=('A','B'),z=(0,0),y=(0,0))
    a=DevelopmentActor();v=VectorCritic();out=a(o,O,c);values=v(o,O,c)
    actorloss=-torch.log(out['probabilities'][0]);actorloss.backward()
    criticloss=(values['reward']-1).square()+(values['average']-torch.tensor([.9,-.2])).square().mean()+(values['availability'][values['time_mask']]-.1).square().mean()
    criticloss.backward();ag=gradients(a);vg=gradients(v)
    # Independent same-G utility sanity, target has greater instantaneous value.
    sanity=DevelopmentActor();optimizer=torch.optim.Adam(sanity.parameters(),lr=.001)
    start=parameter_hash(sanity);first=float(sanity(o,O,c)['probabilities'][0]);losses=[]
    for _ in range(40):
        optimizer.zero_grad();loss=-torch.log(sanity(o,O,c)['probabilities'][0]);loss.backward();optimizer.step();losses.append(float(loss.detach()))
    final=sanity(o,O,c);last=float(final['probabilities'][0])
    checks=dict(tests=result.wasSuccessful(),utility_gradient=ag['utility_head.weight']['norm']>0,
        reward_critic_gradient=vg['reward_value.weight']['norm']>0,average_critic_gradient=vg['average_value.weight']['norm']>0,
        time_critic_gradient=vg['availability_value.weight']['norm']>0,guidance_detached=not out['guidance'].requires_grad,
        mask_detached=not out['action_mask'].requires_grad,utility_learning=last>first+.1,
        finite=all(d['finite'] for d in list(ag.values())+list(vg.values())),
        temporary_actor_only=start!=parameter_hash(sanity))
    scales=[]
    for level,z in [('low',0),('medium',1),('high',10)]:
        oo=replace(o,flows=(replace(o.flows[0],Z=F(z)),o.flows[1]));ss=sanity(oo,O,c)
        scales.append(dict(level=level,utility=ss['utility'].detach().tolist(),guidance=ss['guidance'].tolist(),probabilities=ss['probabilities'].detach().tolist()))
    write('gradient_utility_audit.json',dict(passed=all(checks.values()),checks=checks,actor_gradients=ag,critic_gradients=vg,
        utility_sanity=dict(steps=40,initial_probability=first,final_probability=last,losses=losses,
            interpretation='isolated equal-guidance labelled diagnostic, discarded; no development trace or checkpoint used'),
        zero_encoder_first_step='expected zero: frozen zero readout; encoder learns after readout changes',scale_probes=scales))
    if not all(checks.values()):raise SystemExit(2)
    paths=[REPO/'rl_training/stage8c4_runtime.py',ROOT/'configs/stage8c4_training.json',ROOT/'docs/STAGE8C4_TRAINING_CONTRACT.md']
    paths += list((ROOT/'research/stage8c4').glob('*.py'))
    bindings={p.relative_to(REPO).as_posix():sha(p) for p in paths}
    target=OUT/'training_freeze.json'
    if target.exists():raise FileExistsError(target)
    write('training_freeze.json',dict(id='8C4-TRAINING-FREEZE-v1',bindings=bindings,
        inherited_plan_sha256=sha(PRE/'training_plan.json'),development_sha256=sha(PRE/'development_traces.json'),
        certification_permission=False,preflight_passed=True))
    print('Preflight passed:',result.testsRun,'tests, utility',first,'->',last,'; training-side recipe frozen')
if __name__=='__main__':main()
