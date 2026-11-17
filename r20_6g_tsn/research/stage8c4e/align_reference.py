"""Fix diagnostic endpoint alignment; no change to O, policy or executor labels."""
from fractions import Fraction as F
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.research.stage8c4_analysis.exact import Window
from .common import *

def main():
    model=load_model_config(require_verified_gates=False);roots=read(OUT/'roots.json');aligned=[];corrections=[]
    for r in roots:
        ob,ct,o=restore(r);w=Window(model,ob,ct,o);r['exact_O_original_end']=w.end;r['QO_reference_end']=r['cut']
        if r['cut']<w.end:
            before=encode(r['QO'])
            for j,v in enumerate(ob.flows):
                if not o.time_masks[j]:continue
                q=w.expected_target(lambda state:w.unavailable_interval(state,v.contract.flow_id,ct.tick,r['cut']))
                for a in w.allowed:r['QO'][a]['Y'][j]=q[a]-v.contract.eta_time*(r['cut']-ct.tick)/v.contract.period
            corrections.append(dict(trace=r['trace'],tick=ct.tick,original_end=w.end,matched_end=r['cut'],before=before,after=r['QO']))
        aligned.append(r)
    lookup={(r['trace'],r['tick']):r for r in aligned}
    for p in (OUT/'replays').glob('*.json'):
        data=read(p)
        for r in data:r['root']=lookup[(r['root']['trace'],r['root']['tick'])]
        write(p.relative_to(OUT),data)
    labels=read(OUT/'paired_labels.json')
    for r in labels:
        root=lookup[(r['trace'],r['tick'])];a,b=r['actions']
        for j,v in enumerate(r['QO_delta']['Y']):
            if v is None:continue
            delta=F(root['QO'][a]['Y'][j])-F(root['QO'][b]['Y'][j])
            r['QO_delta']['Y'][j]=delta;r['short_model_mismatch']['Y'][j]=F(r['cost_delta']['Y']['short'][j])-delta
    write('roots.json',aligned);write('paired_labels.json',labels)
    write('reference_cut_alignment.json',dict(corrected_roots=corrections,policy_changed=False,O_changed=False,
        reason='Time units and endpoints must match; last stress root O extends beyond the common traffic-lifetime diagnostic cutoff. Only offline reference integral is truncated.'))
    print('Diagnostic endpoint alignment:',len(corrections))

if __name__=='__main__':main()
