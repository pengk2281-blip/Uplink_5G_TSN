"""Complete missing stage manifests, preserving all old failures and numeric results."""
import argparse
import shutil
from pathlib import Path
from time import monotonic
from unittest.mock import patch
from .mainline_native_guidance_recovery_v1.common import ROOT,BASE,read,sha,verify,write_at,seal,manifest,deadline,settings
from .mainline_constraint_representation_trial_v1.finalize import closed
from .mainline_native_guidance_recovery_v1 import review as review_source,finalize as final_source
from .mainline_native_guidance_adapter_v1 import run as run_source,runtime as runtime_source,bridge as bridge_source,finalize as trial_final

PLAN=BASE/'configs/mainline_native_guidance_review_completion_v1.json'
PROTO=BASE/'docs/MAINLINE_NATIVE_GUIDANCE_REVIEW_COMPLETION_V1_PROTOCOL.md'
FAILED=BASE/'artifacts/mainline_native_guidance_recovery_preflight_v1'
PREP=BASE/'artifacts/mainline_native_guidance_review_completion_v1'
RUN=BASE/'artifacts/mainline_native_guidance_compiled_trial_v1'
MODULE='r20_6g_tsn.research.mainline_native_guidance_review_completion_v1'

def prepare():
    end=monotonic()+read(PLAN)['preflight_seconds']
    if PREP.exists() or RUN.exists() or (FAILED/'delivery_manifest.json').exists():raise FileExistsError('one separate completion registration')
    entry=read(FAILED/'entry.json');verify(entry['bindings'],entry['external'])
    failure=read(FAILED/'review_failure.json')
    assert failure['type']=='FileNotFoundError' and 'primary_manifest.json' in failure['error']
    assert not (FAILED/'independent_review.json').exists()
    write_at(FAILED,'decision.json',dict(status='REVIEW_ENTRANCE_NOT_COMPLETED',missing='primary_manifest.json',
        independent_numeric_review_started=False,research_solver_calls=0,new_compiled_solver_calls=0,**closed()))
    with (FAILED/'RESULTS.md').open('x',encoding='utf-8') as f:
        f.write('# 接入基线修正：复核编排失败\n\n**初始化后6项控制通过；独立复核因缺失阶段清单在入口停止，未开始数值复核。**\n\n原失败与全部继承数值结果保留；新编译求解0、研究执行0。本版本未通过、不重试；单独补全入口完成尚未执行的复核。G8_original=false，训练、V3、8C-5关闭。\n')
    supplements=[PLAN,PROTO,Path(__file__)]
    bound=dict(entry,bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in supplements}})
    seal(FAILED,bound);parent=FAILED/'delivery_manifest.json';m=read(parent)
    value=dict(bindings={**m['bindings'],parent.relative_to(ROOT).as_posix():sha(parent)},external=m['external'],
        stage='SYNTHETIC_PREFLIGHT_ONLY',scientific_settings=settings())
    write_at(PREP,'entry.json',value);copies=[]
    for name in ('implementation_checks.json','binding_controls.json','native_supervision.json','initialized_controls.json','inherited_evidence.json'):
        src=FAILED/name;dst=PREP/name;shutil.copyfile(src,dst);assert sha(src)==sha(dst);copies.append(name)
    for tree in ('synthetic_context','native_context','initialized_context'):
        for src in sorted((FAILED/tree).rglob('*')):
            if src.is_file():
                rel=src.relative_to(FAILED);dst=PREP/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
                assert sha(src)==sha(dst);copies.append(rel.as_posix())
    write_at(PREP,'completion_origin.json',dict(copied_from=FAILED.relative_to(ROOT).as_posix(),exact_copies=copies,
        original_failure_preserved=True,all_copies_byte_equal=True,new_compiled_solver_calls=0))
    # Both immutable entrance manifests now exist before the first independent review.
    manifest(PREP,value,'primary_manifest.json');manifest(PREP,value,'repair_primary_manifest.json')
    verify(value['bindings'],value['external']);deadline(end)
    print(dict(prepared=True,independent_numeric_review_started=False,new_compiled_solver_calls=0),flush=True)

def review_preflight():
    with patch.object(review_source,'PLAN',PLAN),patch.object(review_source,'PREP',PREP),patch.object(review_source,'RUN',RUN):review_source.main()

def preflight():
    with patch.object(final_source,'PLAN',PLAN),patch.object(final_source,'PREP',PREP),patch.object(final_source,'RUN',RUN):final_source.preflight()

def execute(authorization):
    with patch.object(run_source,'PREP',PREP),patch.object(run_source,'RUN',RUN),patch.object(run_source,'MODULE',MODULE):run_source.execute(authorization)

def trial_review():
    with patch.object(run_source,'PREP',PREP),patch.object(run_source,'RUN',RUN),patch.object(run_source,'MODULE',MODULE):run_source.review()

def worker(mode):
    with patch.object(runtime_source,'PREP',PREP),patch.object(runtime_source,'RUN',RUN),\
         patch.object(bridge_source,'PREP',PREP),patch.object(bridge_source,'RUN',RUN):
        if mode=='review':runtime_source.review_main()
        else:runtime_source.cell_main(mode)

def finalize():
    with patch.object(trial_final,'RUN',RUN):trial_final.trial()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode');p.add_argument('--authorization');a=p.parse_args()
    if a.mode=='prepare':prepare()
    elif a.mode=='review-preflight':
        try:review_preflight()
        except BaseException as e:write_at(PREP,'review_failure.json',dict(type=type(e).__name__,error=str(e)));raise
    elif a.mode=='preflight':preflight()
    elif a.mode=='execute':execute(a.authorization)
    elif a.mode=='trial-review':trial_review()
    elif a.mode=='finalize':finalize()
    elif a.mode=='verify':
        out=RUN if (RUN/'delivery_manifest.json').exists() else PREP;m=read(out/'delivery_manifest.json');verify(m['bindings'],m['external']);print(dict(bindings=len(m['bindings']),mismatches=0))
    else:worker(a.mode)
