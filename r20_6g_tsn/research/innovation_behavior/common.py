import json
import gzip
import time
from pathlib import Path
from datetime import datetime, timezone
from fractions import Fraction as F
from collections import Counter
from hashlib import sha256
from r20_6g_tsn.research.innovation_gradient.common import REPO, ROOT, read, sha, memory_hash
from r20_6g_tsn.research.innovation_symmetry.common import canonical, encode

OUT = ROOT/'artifacts/innovation_behavior_risk'
CONFIG = ROOT/'configs/innovation_behavior_risk.json'
PROTOCOL = ROOT/'docs/INNOVATION_BEHAVIOR_RISK_PROTOCOL.md'
A1 = ROOT/'artifacts/innovation_guard_admissibility'
E5 = ROOT/'artifacts/innovation_guard_feasibility'
S1 = ROOT/'artifacts/innovation_guard_solver_repair'
SOURCES = ['G8_ACCEPTANCE_DEFINITION_REVIEW.md', 'STAGE8_FINAL_RL_METHOD_FREEZE.md',
    'STAGE8_FINAL_RL_MECHANISM_BOUNDARIES.md', 'STAGE8C4L_RESULTS.md', 'STAGE8C4M_RESULTS.md',
    'STAGE8C4N_RESULTS.md', 'STAGE8_FINAL_RL_RESULTS.md', 'STAGE8_GATED_RESULTS.md',
    'MODEL_BOUNDARY.md', 'G2_MODEL_DECISIONS.md', 'STAGE8C4L_NEAREST_WORK_REVIEW.md',
    'EXPERIMENT_FIRST_INNOVATION_TASKS.md', 'EXPERIMENT_E3_MECHANISM_FINDINGS.md',
    'EXPERIMENT_E4_DIAGNOSIS_CLOSURE.md', 'EXPERIMENT_E5_A1_ADMISSIBILITY_REVIEW.md',
    'RL_PROBLEM_SUITABILITY.md','R16到Rel20_分阶段执行计划_20260930.md',
    'R16到Rel20_迁移可行性评估与执行方案_20260930.md']

def write(name, obj):
    p = OUT/name
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as f:
        json.dump(encode(obj), f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')

def text_file(name, value):
    p = OUT/name
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as f: f.write(value)

def rows_write(name, rows):
    p = OUT/name
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('xb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as f:
        for r in rows: f.write(canonical(r)+b'\n')

def rows_read(name):
    with gzip.open(OUT/name, 'rt', encoding='utf-8') as f:
        for line in f: yield json.loads(line)

def freeze():
    e = read(A1/'evidence_manifest.json')
    b = {**e['files'], **e['source_and_input_bindings']}
    ext = e['external_runtime_bindings']
    assert not mismatches(b, ext)
    historical=read(ROOT/'artifacts/stage8c4n/evidence_manifest.json')
    old={**historical['files'],**historical['source_bindings']}
    bad=[p for p,h in old.items() if sha(REPO/p)!=h]
    allowed='r20_6g_tsn/artifacts/stage8c4n/N2_tests.json'
    assert set(bad)=={allowed}, bad
    b.update({p:h for p,h in old.items() if p not in bad})
    exceptions=[dict(path=p,expected=old[p],actual=sha(REPO/p),
        repaired=False,excluded_as_sole_scientific_source=True) for p in bad]
    paths = list(Path(__file__).parent.glob('*.py'))+[CONFIG, PROTOCOL, A1/'evidence_manifest.json']
    paths += [ROOT/'docs'/s for s in SOURCES]
    paths += [ROOT/'artifacts/stage8_evidence_closure'/s for s in ('claims.json','review.json','statistics.json')]
    paths += [ROOT/'artifacts/stage8c4n/evidence_manifest.json']
    for folder in ('stage8_final_rl','stage8_gated'):
        p=ROOT/f'artifacts/{folder}/evidence_manifest.json'
        if p.exists():
            prior=read(p);pb={**prior['files'],**prior.get('source_bindings',{}),**prior.get('source_and_input_bindings',{})}
            assert not mismatches(pb,prior.get('external_runtime_bindings',{}))
            b.update(pb);paths.append(p)
    b.update({p.relative_to(REPO).as_posix(): sha(p) for p in paths})
    write('entry.json', dict(config=read(CONFIG), bindings=b, external_runtime_bindings=ext,
        frozen_before_results=True, utc=datetime.now(timezone.utc).isoformat(),
        monotonic_start=time.monotonic(), historical_exceptions=exceptions,G8=False, training_permission=False))

def mismatches(b, ext):
    return [p for p,h in b.items() if sha(REPO/p)!=h]+[p for p,h in ext.items() if sha(Path(p))!=h]

def integrity():
    e=read(OUT/'entry.json')
    return mismatches(e['bindings'],e['external_runtime_bindings'])

def selection(z, m):
    assert len(z)>=len(m['actions']) and any(m['mask'])
    vals=list(z[:len(m['actions'])]); best=max(vals)
    return min((j for j,v in enumerate(vals) if v==best),
        key=lambda j:(m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))

def measurement(m, before, after, margin_count, protected_count):
    g=[F(v) for v in m['guidance']]; rb=g[m['target']]-g[before]; ra=g[m['target']]-g[after]
    high=F(1,20)
    return dict(config=m['config'],record_index=m['record_index'],baseline_index=before,selected_index=after,
        baseline_action=m['actions'][before],action=m['actions'][after],teacher_agreement=after==m['target'],
        teacher_optimal_agreement=ra==0,baseline_regret=str(rb),regret=str(ra),
        regret_change='increase' if ra>rb else 'decrease' if ra<rb else 'unchanged',
        action_changed=after!=before,zero_to_positive=rb==0 and ra>0,positive_to_zero=rb>0 and ra==0,
        high_regret_enter=rb<=high<ra,high_regret_exit=ra<=high<rb,mask_valid=m['mask'][after],
        H_valid=m['h_mask'][after],last_error=m['last'] and not m['h_mask'][after],
        retry_error=m['retry'] and not m['h_mask'][after],critical=m['critical'],region=m['region'],
        multiplicity='single' if sum(m['mask'])==1 else 'multiple',
        margin_decreased_pairs=margin_count,protected_pairs=protected_count,
        margin_decreased=margin_count>0)

def aggregate(rows):
    result={}
    for r in rows:
        for group in ('all','config:'+r['config'],'multiplicity:'+r['multiplicity'],
            'critical:'+str(r['critical']),'region:'+r['region'],
            'config:'+r['config']+'|'+r['multiplicity']):
            if group not in result: result[group]=dict(n=0,counts=Counter(),cross=Counter(),regret=F(0),maximum=F(0))
            q=result[group];q['n']+=1;rr=F(r['regret']);q['regret']+=rr;q['maximum']=max(q['maximum'],rr)
            for key in ('action_changed','teacher_agreement','teacher_optimal_agreement','zero_to_positive',
                'positive_to_zero','high_regret_enter','high_regret_exit','last_error','retry_error','margin_decreased'):
                q['counts'][key]+=int(r[key])
            q['counts']['mask_errors']+=int(not r['mask_valid']);q['counts']['H_errors']+=int(not r['H_valid'])
            q['counts']['regret_'+r['regret_change']]+=1
            q['counts']['protected_states']+=int(r['protected_pairs']>0)
            key=f"margin={int(r['margin_decreased'])}|action={int(r['action_changed'])}|worse={int(r['regret_change']=='increase')}"
            q['cross'][key]+=1
    for g in ('critical:False','critical:True','region:critical','region:high-confidence','region:free','multiplicity:single','multiplicity:multiple'):
        result.setdefault(g,dict(n=0,counts=Counter(),cross=Counter(),regret=F(0),maximum=F(0)))
    return {k:dict(states=v['n'],counts=dict(v['counts']),cross=dict(v['cross']),
        mean_regret=str(v['regret']/v['n']) if v['n'] else None,max_regret=str(v['maximum']) if v['n'] else None,
        teacher_agreement_rate=v['counts']['teacher_agreement']/v['n'] if v['n'] else None,
        teacher_optimal_rate=v['counts']['teacher_optimal_agreement']/v['n'] if v['n'] else None) for k,v in result.items()}

def load_inputs():
    from rl_training.stage8c4n_learning import torch
    c=read(CONFIG);data=torch.load(ROOT/'artifacts/stage8c4n/teacher_data.pt',map_location='cpu',weights_only=False)
    assert list(data['perconfig'])==c['train_configs']
    meta=[]
    for sid in c['train_configs']: meta.extend(read(OUT/f"metadata/{sid.split('/')[-1]}.json")['rows'])
    assert len(meta)==len(data['demos'])==7680
    for m,r in zip(meta,data['demos']):
        assert m['input_hash']==sha256(canonical(r)).hexdigest()
    pairs=read(E5/'pairs.json');assert len(pairs)==2996
    return c,data,meta,pairs

def pair_indices(data,pairs):
    import numpy as np
    offsets={s:j*2560 for j,s in enumerate(data['perconfig'])}
    ix=np.array([offsets[p['representative']['config']]+p['representative']['record_index'] for p in pairs])
    return offsets,ix,np.array([p['target'] for p in pairs]),np.array([p['competitor'] for p in pairs])

def budgets(start, task_limit):
    return min(task_limit,max(0,read(CONFIG)['total_timeout_seconds']-(time.monotonic()-start)))
