"""Metadata for original preregistered roots, no long-result-dependent sampling."""
import gzip,pickle
from .common import *
from .horizons import diagnose

def main():
    rows=[]
    for path in sorted((PRE/'private_roots').glob('*.pkl.gz')):
        with gzip.open(path,'rb') as f:sim,event,ctx,rejected,last,decision=pickle.load(f)
        obs,O,_=last
        rows.append(dict(root=path.stem,scenario=sim.scenario_id,**diagnose(sim.config,obs,ctx,O)))
    write('root_horizons.json',rows)
    print('original root horizon metadata',len(rows),'4 vs 8 changes',
        sum(r['rows'][1]['natural_action']!=r['rows'][3]['natural_action'] for r in rows),flush=True)

if __name__=='__main__':main()
