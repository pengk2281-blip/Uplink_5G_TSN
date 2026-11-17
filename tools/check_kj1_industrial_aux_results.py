"""Check endpoint and classification accounting against the archived evaluation."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from tools.run_kj1_industrial_aux_ppo import ART,EVAL
from tools import run_kj1_industrial_autonomous_ppo as old
from tools.diagnose_kj1_industrial_clone import review


def check(out):
    result=json.loads((out/'results.json').read_text())
    frozen=json.loads((out/'run.json').read_text())
    assert frozen['status']=='complete'
    for f,h in frozen['weights'].items():
        assert old.sha(out/f)==h
    metrics=defaultdict(Counter)
    matrices=defaultdict(lambda:np.zeros((3,3),dtype=int))
    outcomes={}
    with gzip.open(out/'heldout_traces.jsonl.gz','rt') as f:
        for line in f:
            d=json.loads(line)
            seed,rep,name=(d[k] for k in ('seed','replica','arm'))
            arm=f'{rep}/{name}'
            assert (seed,rep,name) not in outcomes
            m=d['metrics']
            outcomes[seed,rep,name]={(u,n) for u,n,_,_,_,_,_,_,ok in d['messages'] if u>=12 and ok}
            public,_,empty,_=review(d,None)
            def old_head_too_late(row):
                ready=(row['batch']+1)*old.p.air.CYCLE + row['action']%2*old.p.air.SLOT
                return (row['bounds'][1]+20000)*1000 < old.p.air.wire_finish(ready,False)
            expected=sum(bool(row['left_out']) and old_head_too_late(row) for row in empty)
            assert expected==m['terminal_errors'].get('empty_with_alternative',0), (seed,rep,name,expected,m)
            assert len(outcomes[seed,rep,name])==m['timely']
            assert all(x==100 for x in m['status'])
            assert m['grants']*4==m['resource']['dci_cce']
            cnt=metrics[arm]
            cnt.update(m['terminal_errors'])
            cnt.update(m['resource'])
            cnt.update({k:m[k] for k in ('grants','timely','events','mask_flips','contested','gate_crossed')})
            cnt['status']+=sum(m['status'])
            cnt['same_state_ue_sets_differ']+=public['ue_set_disagree']
            if 'confusion' in m:
                mat=np.array(m['confusion'])
                counts=mat.sum(axis=1)
                assert counts.sum()==m['grants'] and counts[0]==m['resource']['empty_dg'] and counts[2]==m['timely']
                matrices[arm]+=mat
    assert len(outcomes)==len(EVAL)*11
    return metrics,matrices,outcomes


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ART)
    out=parser.parse_args().out
    metrics,matrices,outcomes=check(out)
    differences={}
    paired=defaultdict(Counter)
    for (seed,rep,arm),v in outcomes.items():
        if arm!='vq':
            continue
        for other in ('rule','bc','old_bc','no_vq','masked'):
            o=outcomes[seed,0 if other=='rule' else rep,other]
            for msg in v^o:
                differences[(seed,rep,other)+msg]=1 if msg in v else -1
            paired[f'{rep}/{other}'].update(saved=len(v-o),lost=len(o-v))
    with (out/'event_differences.csv').open() as f:
        for d in csv.DictReader(f):
            key=int(d['seed']),int(d['replica']),d['other'],int(d['ue']),int(d['seq'])
            assert differences.pop(key)==int(d['sign'])
    assert not differences
    changes=defaultdict(Counter)
    branch=defaultdict(Counter)
    with (out/'intervention_events.csv').open() as f:
        for row in csv.DictReader(f):
            key=tuple(int(row[x]) for x in ('seed','replica','intervention_batch','intervention_micro'))
            branch[key]['saved' if int(row['sign'])>0 else 'lost']+=1
    with (out/'same_state_changes.csv').open() as f:
        for row in csv.DictReader(f):
            rep=int(row['replica'])
            c=changes[rep]
            c['direct']+=1
            c['with_inflight']+=int(row['previous_event_inflight'])>0
            if int(row['tested']):
                key=tuple(int(row[x]) for x in ('seed','replica','batch','micro'))
                saved,lost=int(row['saved']),int(row['lost'])
                local=branch.pop(key,Counter())
                assert (saved,lost)==(local['saved'],local['lost'])
                c['tested']+=1
                c['up' if saved>lost else 'down' if saved<lost else 'equal']+=1
    assert not branch
    audit=dict(totals=metrics,confusion={k:v.tolist() for k,v in matrices.items()},pairs=paired,single=changes)
    old.write_json(out/'audit.json',audit)
    print('Verified',len(outcomes),'trajectories.')


if __name__=='__main__':
    main()
