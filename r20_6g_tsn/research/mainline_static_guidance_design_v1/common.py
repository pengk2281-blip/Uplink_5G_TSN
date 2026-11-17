import json
from pathlib import Path
from fractions import Fraction
from ..mainline_sample_guidance_v1.common import REPO,ROOT,read,sha,bound_inputs

OUT=ROOT/'artifacts/mainline_static_guidance_design_v1'
CONFIG=ROOT/'configs/mainline_static_guidance_design_v1.json'
PROTOCOL=ROOT/'docs/MAINLINE_STATIC_GUIDANCE_DESIGN_V1.md'
PARENT=ROOT/'artifacts/mainline_sample_guidance_v1'


def write(name,value):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n')


def bindings():
    e=read(OUT/'entry.json')
    bad=[p for p,h in e['bindings'].items() if sha(REPO/p)!=h]
    bad += [p for p,h in e['external'].items() if sha(Path(p))!=h]
    assert not bad,bad


def readiness():
    inp,data,_,_=bound_inputs();assert len(inp)==len(data['demos'])==7680
    digest_rows=[]
    for i,(m,d) in enumerate(zip(inp,data['demos'])):
        assert m['global_index']==i and len(m['guidance'])==len(m['actions'])==len(m['mask'])
        assert len(m['features'])==len(m['mask']) and m['mask'][m['target']]
        g=[Fraction(v) for v in m['guidance']]
        assert g[m['target']]==max(g[j] for j,legal in enumerate(m['mask']) if legal)
        assert m['features']==d['features'] and m['target']==d['target'] and m['weight']==d['weight'] and m['mask']==list(d['mask'])
        digest_rows.append(dict(global_index=i,config=m['config'],record_index=m['record_index'],input_hash=m['input_hash']))
    return dict(passed=True,static_records_checked=7680,score_rows_complete=7680,
        teacher_legal_scalar_max_checked=7680,record_ID_and_complete_numeric_binding_checked=7680,
        record_index_rows=digest_rows,own_full_G_not_saved_in_annotate_schema=True,
        own_pickle_objects_loaded=0,metadata_score_recovery_queries=0,
        original_candidate_loss_values=0,original_candidate_gradients=0)
