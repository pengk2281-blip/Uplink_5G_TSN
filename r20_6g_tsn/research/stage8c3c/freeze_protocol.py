"""Pre-run split, interfaces, metrics and ablations; never evaluates certification."""
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT/'artifacts/stage8c3c'
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path, data):
    if path.exists(): raise FileExistsError(path)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def scenario(name, phase, countA, countB, seed, recovery=False):
    rng = random.Random(seed); contracts = []; packets = []; outcomes = {}
    for cl, count, period in [('A',countA,61440), ('B',countB,122880)]:
        for j in range(count):
            fid = f'{cl}{j}'; contracts.append(dict(flow_id=fid, contract=cl))
            for n in range(8 if cl == 'A' else 4):
                # Extra cyclic sessions active only during transient overload;
                # each session retains its declared period and deadline.
                if recovery and j > 0 and n not in (1,2): continue
                g = phase + n*period; pid=f'{name}/{fid}/{n}'
                packets.append(dict(packet_id=pid, generation_tick=g, deadline_duration_ticks=30720,
                                    payload_bytes=20, flow_id=fid, ue_id=fid))
                outcomes[pid] = [rng.random() >= .1, rng.random() >= .1]
    return dict(id=name, phase_ticks=phase, contracts=contracts, packets=packets,
                private_TB_outcomes=outcomes, trace_seed=seed,
                classification='known fixed business contracts; independent cyclic sessions',
                load='transient overload/recovery' if recovery else 'single-cell offered contention',
                infeasibility_warning='multi-control-flow overload may make aggregate SLA infeasible; no guarantee')

def main():
    settings = json.loads((ROOT/'configs/stage8c3c.json').read_text(encoding='utf-8'))
    old = json.loads((ROOT/'configs/stage6_ppo.json').read_text(encoding='utf-8'))
    training = {k:old[k] for k in ('optimizer','adam_eps','learning_rate','gamma','gae_lambda',
        'clip_epsilon','entropy_coef','value_coef','max_grad_norm','minibatch_size','update_epochs')}
    training.update(seeds=[42,7], episodes_per_seed=6, architecture=settings['actor'],
        reward='new actual on-time deliveries; vector costs reported separately, no silent scalarization',
        constraint_critic='per-flow masked average and normalized time channels; implementation deferred to 8C-4',
        discount_clock='one actual UL opportunity; all terminal released costs flushed into final transition',
        episode_clock='one frozen finite traffic trace plus complete physical/report flush',
        checkpoint='last; all methods same budget; no seed selection',
        source='frozen Stage6 engineering settings; new structured architecture explicitly separate',
        optimizer_steps_this_turn=0)
    dev = [scenario('dev-normal',0,1,1,63001), scenario('dev-phase',512,1,1,63002),
           scenario('dev-joint',0,1,3,63003), scenario('dev-availability',1024,1,2,63004),
           scenario('dev-recovery',0,1,3,63005,True), scenario('dev-stress',2048,2,3,63006)]
    cert = [scenario(f'cert-{name}',phase,a,b,64001+j,recovery) for j,(name,phase,a,b,recovery) in enumerate([
        ('normal',256,1,1,False), ('phase-boundary',3624,1,1,False),
        ('availability',4096,1,2,False), ('joint',7680,1,3,False),
        ('recovery',1536,1,3,True), ('stress',5000,2,3,False)])]
    write(OUT/'development_traces.json',dev); write(OUT/'certification_traces.json',cert)
    ablations = [dict(id=i,definition=d) for i,d in [
        ('A0','PPO; no H/VQ/O'), ('A1','PPO + frozen H'), ('A2','A1 + basic average Z'),
        ('A3','A1 + heterogeneous Z/Y, without O'), ('A4','unstructured PPO + H + heterogeneous VQ + same O'),
        ('A5','structured physical encoder + heterogeneous VQ/O contraction + hard H'),
        ('E+O','same A5 architecture, replace average Z by EWMA excess; retain SAME class/timer/Y/O'),
        ('C+O','same A5 architecture, replace average Z by cumulative excess; retain SAME class/timer/Y/O')]]
    write(OUT/'ablation_protocol.json',dict(ablations=ablations,
        fairness='same generated trace, TB outcomes, calendar, CQF, denominator, seeds, budget; same H/class/timer/report/O for representation comparisons',
        historical='frozen old checkpoints remain native inputs; new matched-information baselines are explicit separate variants',
        interpretation='A4 vs A5 isolates structure; Z vs E/C replaces only average-debt representation; Y mechanism needs an additional masked diagnostic before any Y-specific claim',
        no_performance_claim_from_untrained_actor=True))
    write(OUT/'training_plan.json',training)
    bindings = {str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in [
        ROOT/'configs/stage8c3c.json', OUT/'development_traces.json',OUT/'certification_traces.json',
        OUT/'ablation_protocol.json',OUT/'training_plan.json',ROOT/'scenarios/stage7_evaluation.json']}
    write(OUT/'pre_registration.json',dict(id='3C-NO-TRAIN-PRE-REG-v1', bindings=bindings,
        independent_certification='six newly generated untouched families; future policy fitting restricted to development',
        legacy_83='previously seen frozen regression block; never described as unseen statistical held-out',
        certification_evaluations_this_turn=0, metrics=settings['performance_gate'],
        physical_constants='frozen G4 model; exact chance enumeration p=.1, iid; no actual trace outcome in O',
        split_seed_disjoint=True, algorithm_training_this_turn=False))
    print(json.dumps(dict(development=len(dev),new_certification=len(cert),legacy_regression=83,training=False)))

if __name__ == '__main__':main()
