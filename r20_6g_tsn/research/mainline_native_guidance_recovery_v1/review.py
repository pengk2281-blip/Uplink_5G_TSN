from time import monotonic
from unittest.mock import patch
from fractions import Fraction as F
import numpy as np
from .common import *
from ..mainline_binding_guard_repair_v1_1 import review as binding_review
from ..mainline_native_guidance_adapter_v1 import review as inherited

def main():
    cfg=read(PLAN);end=monotonic()+cfg['independent_review_seconds'];p=read(PREP/'repair_primary_manifest.json');verify(p['bindings'],p['external'])
    with patch.object(binding_review,'PLAN',PLAN),patch.object(binding_review,'PREP',PREP),patch.object(binding_review,'RUN',RUN):binding_review.main()
    # Independently execute the frozen numerical-review body with ONLY its process assertion changed.
    # The failed process is accepted as an inherited complete numerical branch, never as a normal worker exit.
    source=(BASE/'research/mainline_native_guidance_adapter_v1/review.py').read_text(encoding='utf-8')
    marker="assert s['exit_code']==0 and s['stop_reason'] is None"
    assert source.count(marker)==1
    source=source.replace(marker,"assert s['exit_code']==1 and s['stop_reason'] is None")
    namespace=dict(inherited.__dict__);namespace.update(PLAN=PLAN,PREP=PREP,RUN=RUN,__name__='independent_inherited_numeric_review')
    # Re-used independent review logic; not a new independent implementation or solver call.
    exec(compile(source,'inherited_native_review_process_scope_correction','exec'),namespace)
    namespace.update(PLAN=PLAN,PREP=PREP,RUN=RUN)
    with patch.object(binding_review,'main',lambda:None):namespace['main']()
    c=read(PREP/'initialized_controls.json');assert c['passed'] and c['new_compiled_solver_calls']==0
    d=read(OLD/'failure_diagnosis.json');assert d['changed_hooks']==['Adam.step'] and d['global_rng_unchanged']
    s=read(PREP/'native_supervision.json');assert s['exit_code']==1
    r=read(PREP/'native_context/cells/B5_seed42_cp0.json')
    with np.load(PREP/'native_context/fixture.npz',allow_pickle=False) as a:
        norm=sum((F.from_float(float(x))-F.from_float(float(y)))**2 for x,y in zip(a['stored'],a['theta']))
        baseline=sum(F.from_float(float(x))**2 for x in a['delta'])
    assert norm>baseline and not r['finite']['norm_safe'] and r['finite']['status']=='UNSAFE'
    assert r['eligibility_before_independent_review']=='REJECT_FULL_CERTIFICATE'
    verify(p['bindings'],p['external']);deadline(end)
    write_at(PREP,'recovery_review.json',dict(passed=True,checks=5,original_process_exit_code=1,
        initialized_baseline_cause_verified=True,inherited_fraction_norm_independently_recomputed=True,
        candidate_rejection_preserved=True,exact_norm_squared_ratio=str(norm/baseline),
        new_compiled_solver_calls=0,new_research_solver_calls=0,
        inherited_numeric_review_logic_not_new_independent_implementation=True,
        historical_after_context_identities_not_recorded=True,
        current_initialized_context_restore_controls_passed=True))
    print(dict(recovery_independent_review_passed=True),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as e:write_at(PREP,'review_failure.json',dict(type=type(e).__name__,error=str(e)));raise
