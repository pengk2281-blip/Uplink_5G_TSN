"""Recover reporting only; the original arithmetic/source remain sealed."""
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import argparse,hashlib,json,math,shutil
import numpy as np
import torch
from .mainline_baseline_risk_cache_v1 import common as c,review as independent
from .mainline_baseline_risk_cache_v1.checks import math_cases
from .mainline_baseline_risk_cache_v1.numeric import Baseline,BaselineTable
from .mainline_signed_risk_difference_v1.core import difference,replace_risk_rows
from .mainline_signed_risk_trial_v1.oracle import layout
from .mainline_behavior_contract_review_20261008.common import load_metadata

OUT=c.BASE/'artifacts/mainline_baseline_risk_cache_recovery_v1'
PLAN=c.BASE/'configs/mainline_baseline_risk_cache_recovery_v1.json'
PROTO=c.BASE/'docs/MAINLINE_BASELINE_RISK_CACHE_RECOVERY_V1_PROTOCOL.md'

def resources(end):
    import os
    from .mainline_behavior_repair_trial_v1.resource_guard import working_set
    c.deadline(end);cfg=c.read(PLAN)
    if working_set(os.getpid())>cfg['worker_memory_bytes']:raise MemoryError('fixed recovery memory')
    if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>cfg['preflight_output_bytes']:raise MemoryError('fixed recovery output')

def safe(value):
    if isinstance(value,float) and not math.isfinite(value):return str(value)
    if isinstance(value,list):return [safe(v) for v in value]
    if isinstance(value,dict):return {k:safe(v) for k,v in value.items()}
    return value

def prepare():
    if OUT.exists():raise FileExistsError('one targeted recovery; no retry')
    e=c.read(c.OUT/'entry.json')
    if not (c.OUT/'failure.json').is_file():raise PermissionError('original failure required')
    c.verify(e['bindings'],e['external']);c.seal(c.OUT,e)
    m=c.read(c.OUT/'delivery_manifest.json');c.verify(m['bindings'],m['external'])
    files=[c.OUT/'delivery_manifest.json',PLAN,PROTO,Path(__file__)]
    entry=dict(bindings={**m['bindings'],**{p.relative_to(c.ROOT).as_posix():c.sha(p) for p in files}},external=m['external'],
        stage='TARGETED_SERIALIZATION_RECOVERY_ONLY',scientific_settings=c.settings(),authorization='2026-10-11用户：继续',
        original_failure_preserved=True,original_preflight_marked_passed=False)
    c.write_at(OUT,'entry.json',entry)

def checks():
    begin=monotonic();end=begin+c.read(PLAN)['preflight_seconds'];e=c.read(OUT/'entry.json');c.verify(e['bindings'],e['external'])
    names=[];fixtures=[];controls=[];results=[];rng=torch.random.get_rng_state().clone()
    try:
        for variant in ('B4','B5','B6'):
            for head in ('zero','nonzero'):
                for point in (0,1):
                    resources(end);name=f'{variant}_{head}_{point}.npz';src=c.OUT/name
                    with np.load(src,allow_pickle=False) as a:
                        assert a['full'].tobytes()==a['reference'].tobytes()
                        assert a['J'].shape[1]==2305 and a['J'].tobytes()==a['parentJ'].tobytes()
                    dest=OUT/name
                    with dest.open('xb') as f:f.write(src.read_bytes())
                    assert c.sha(src)==c.sha(dest)
                    fixtures.append(dict(variant=variant,head=head,point=point,file=name,parameters=2305,inherited_failed_preflight_archive=True))
                    names.append(name+'_inherited_full_and_J_bytes_verified')
        for case in math_cases():
            a=Baseline.prepare(case['old'],case['g'],case['mask']).difference(case['new'])
            assert a==difference(case['old'],case['new'],case['g'],case['mask'])
            controls.append(safe(dict(**case,result=a)));names.append(case['name']+'_details_and_JSON_finite')
        json.dumps(controls,allow_nan=False);names.append('strict_JSON_serialization_verified')
        meta,_=load_metadata()
        for folder,cell in c.points():
            resources(end)
            with np.load(c.BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as a:old=a['logits_before'].copy()
            with np.load(folder/'signed'/f'{cell}.npz',allow_pickle=False) as a:new=a['logits'].copy();full=a['full_signed'].copy()
            lay=layout(meta,old);t=monotonic();table=BaselineTable(lay,meta,old);prepare=monotonic()-t
            t=monotonic();actual,detail=table.replace(full,new);cached=monotonic()-t
            t=monotonic();ref,refdetail=replace_risk_rows(full,lay,meta,old,new);uncached=monotonic()-t
            assert actual.tobytes()==ref.tobytes()==full.tobytes() and detail==refdetail;table.verify()
            results.append(dict(point=folder.name+'/'+cell,risk_rows=len(detail),table_states=len(table.entries),table_hash=table.hash,
                full_hash=hashlib.sha256(actual.tobytes()).hexdigest(),prepare_seconds=prepare,cached_seconds=cached,uncached_seconds=uncached,
                details_hash=hashlib.sha256(json.dumps(detail,sort_keys=True,separators=(',',':')).encode()).hexdigest()))
            names.append(folder.name+'/'+cell+'_all_risk_details_and_vector_bytes')
            c.write_at(OUT,'points/'+folder.name+'_'+cell+'.json',results[-1])
        assert len(results)==20 and sum(v['risk_rows'] for v in results)==56460
        assert torch.equal(rng,torch.random.get_rng_state());names.append('RNG_unchanged')
        resources(end);c.verify(e['bindings'],e['external'])
        c.write_at(OUT,'checks.json',dict(passed=True,names=names,checks=len(names),controls=controls,fixtures=fixtures,sealed_points=results,
            risk_rows=56460,seconds=monotonic()-begin,new_research_forward_calls=0,new_research_parameter_points=0,new_solver_calls=0,training_updates=0,
            original_failed_preflight_passed=False,repeated_static_points_due_to_unrecorded_summary=20,repeated_primary_synthetic_forwards=0,
            inherited_synthetic_archives=12,inherited_J_not_independently_redifferentiated=True,timing_is_single_sequential_not_stable_speedup=True))
        print(dict(passed=True,checks=len(names),inherited_synthetic=12,static_points=20),flush=True)
    except BaseException as exc:
        c.write_at(OUT,'failure.json',dict(error=repr(exc),seconds=monotonic()-begin,no_retry=True));raise

def review():
    with patch.object(independent,'OUT',OUT),patch.object(independent,'PLAN',PLAN),patch.object(independent,'resources',resources):
        independent.main()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','checks','review']);a=p.parse_args()
    globals()[a.mode]()
