from time import perf_counter_ns
from fractions import Fraction as F
from rl_training.stage8c4_diagnostic_probe import descriptive_scaling_fit
from r20_6g_tsn.model.config import load_model_config
from .common import *
from .exact import Window

def main():
    m=load_model_config(require_verified_gates=False);rows=[]
    for p in sorted((OUT/'forward/42').glob('*.json')):
        data=read(p)
        for r in data['rule']:
            ob,ct,op=restore(r);start=perf_counter_ns();w=Window(m,ob,ct,op);q=w.root_q('drift');elapsed=perf_counter_ns()-start
            rows.append(dict(trace=p.stem,tick=ct.tick,legal_choices=len(q),exact_DP_ns=elapsed,dp_nodes=w.nodes,O_ns=op.elapsed_ns))
    # frozen 464 teacher receipts only, no certification.
    t=read(OLD/'teacher_after_training.json')
    teachers={k:dict(states=len(t['rows']),positive_H_regret=sum(F(r['H_regret'][k])>0 for r in t['rows']),mean_H_regret=stats(F(r['H_regret'][k]) for r in t['rows'])) for k in ('A1_42','A1_7','A5_42','A5_7','rule')}
    profiles=read(OUT/'opportunity_scaling.json')
    write('runtime_and_teacher.json',dict(reference_rows=rows,reference_summary=stats(r['exact_DP_ns'] for r in rows),O_summary=stats(r['O_ns'] for r in rows),teacher_summary=teachers,complexity_fit=descriptive_scaling_fit(profiles['grid']),
        limitation='Different timed sessions, CPU only; exact single-objective DP is reference work, not an online input. No approximation/actor trained.'))

if __name__=='__main__':main()
