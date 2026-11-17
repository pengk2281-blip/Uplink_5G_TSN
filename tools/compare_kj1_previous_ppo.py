"""Post-hoc paired old versus auxiliary PPO on the already evaluated sources."""
import json
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from tools.run_kj1_industrial_aux_ppo import ART, EVAL, EvalController, trace
from tools import run_kj1_industrial_autonomous_ppo as old


def main():
    torch.set_num_threads(1)
    current=json.loads((ART/'results.json').read_text())
    run=json.loads((old.ART/'run.json').read_text())
    details={}
    for rep in old.REPLICAS:
        models=old.load_models(old.ART,rep)
        for name in ('no_vq','vq'):
            f=f'{name}_{rep}.pt'
            assert old.sha(old.ART/f)==run['frozen_before_evaluation'][f]
            rows={}
            totals=Counter()
            for seed in EVAL:
                ctrl=EvalController(models[name],queues=name=='vq')
                prior=trace(old.p.source(seed),ctrl)['metrics']
                new=current['by_source'][str(seed)][str(rep)][name]
                def counts(m):
                    return dict(timely=m['timely'], empty=m['resource']['empty_dg'],
                                wrong_empty=m['terminal_errors'].get('empty_with_alternative',0),
                                wrong=m['terminal_errors'].get('miss_with_alternative',0))
                before,after=counts(prior),counts(new)
                rows[seed]=dict(before=before,after=after)
                totals.update({k:after[k]-v for k,v in before.items()})
            details[f'{rep}/{name}']=dict(sources=rows,delta=dict(totals))
            print(rep,name,dict(totals),flush=True)
    old.write_json(ART/'previous_ppo_comparison.json',details)


if __name__=='__main__':
    main()
