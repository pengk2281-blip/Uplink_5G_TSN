"""Final no-training source/statistics freeze. No optimizer or evaluations."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];REPO=ROOT.parent;OUT=ROOT/'artifacts/stage8c3c'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,data):
    path=OUT/name
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    write('statistics_protocol.json',dict(id='3C-STATISTICS-PRE-REG-v1',
        development=dict(seeds=[42,7],episodes_per_seed=6,scenarios=6,
            test='bounded direction/safety review, not significance',
            Go='both seeds no >1 percentage point overall on-time loss vs matched H comparator; no systematic SLA worsening; legal repayable action influence; finite losses/checkpoint repeatability',
            checkpoint_selection='last; no seed or checkpoint selection by performance'),
        future_certification=dict(seeds=[42,7,2025,31415,2718],episodes_per_seed=6,
            permission='only after successful 8C-4 development and separate training artifact freeze',
            evaluation='six NEW fixed trace families; all seeds share same traces; old83 regression separate',
            comparisons=['structured Z vs H-only','structured Z vs same-architecture EWMA+O','structured Z vs same-architecture cumulative+O'],
            primary_longterm=['mean positive average SLA excess','worst-flow miss rate','mean positive time-unavailability excess'],
            effects='comparator minus Z for all three primary rates; positive means benefit',
            statistical_unit='training seed; each seed first averages paired differences equally over the six certification families',
            intervals='Student-t paired seed-mean intervals, df=4, two-sided familywise alpha=.05, Bonferroni across 3 metrics x 3 comparisons (9)',
            assumptions='small-n normality approximation disclosed; report all raw seed effects and unadjusted intervals; no significance claim from pooled packets',
            success='at least one predeclared long-term primary has adjusted lower CI>0 vs H-only AND same primary lower CI>0 vs E and C; every seed direction nonnegative on that primary; overall safety satisfied',
            safety='seed-balanced overall on-time paired95% CI lower bound >=-.01 vs H-only and no seed loss >.01',
            satisfaction_ratio='descriptive required primary, not selected for significance after looking at results',
            debt_stability='trajectory and recovery description only; no stability proof from finite run'),
        metrics=dict(overall='on_time/all_generated',worst_flow='max_i(M_i/N_i), active flows only',
            average_excess='mean_i max(0,M_i/N_i-epsilon_i), packet ratio',
            time_excess='mean_ClassA max(0,U_i/accounting_horizon-eta_i), duration ratio; None if no ClassA',
            satisfied='fraction active flows meeting all of their declared average/time targets',
            tail='p95/p99 delivered delay + full undelivered count, never discard misses from denominator',
            fairness='Jain of per-flow on-time fractions; denominator/N and activity disclosed'),
        prohibition='no certification run in 3C; no algorithm/seed/trace/criterion modification based on certification results; record failure unchanged',
        innovation='performance, novelty and mathematical stability remain separate claims',G8=False))
    files=list((ROOT/'structured_rl').glob('*.py'))+list((ROOT/'research/stage8c3c').glob('*.py'))+[
        REPO/'rl_training/stage8c3c_actor.py',ROOT/'configs/stage8c3c.json',
        ROOT/'docs/STAGE8C3C_IMPLEMENTATION.md',ROOT/'docs/STAGE8C3C_TIMING_CONTRACT.md',
        ROOT/'docs/STAGE8C_EXECUTION_INDEX.md']
    files+=[OUT/n for n in ('development_traces.json','certification_traces.json','training_plan.json',
        'ablation_protocol.json','pre_registration.json','statistics_protocol.json','initial_actor.pt')]
    write('implementation_freeze.json',dict(id='STRUCTURED-FORWARD-FREEZE-v1',
        bindings={p.relative_to(REPO).as_posix():sha(p) for p in sorted(files)},
        raw_VQ='Z+=[Z+M-epsilon*N]+; Y+=[Y+U-eta*dt]+',
        optimizer_steps=0,learner_status='8C-4 vector critics/updates not implemented or instantiated',
        no_certificate_evaluation=True,scope='forward implementation, protocols and initial parameters; no learning claims'))
    print(json.dumps(dict(frozen_files=len(files),trained=False,certified=False)))
if __name__=='__main__':main()
