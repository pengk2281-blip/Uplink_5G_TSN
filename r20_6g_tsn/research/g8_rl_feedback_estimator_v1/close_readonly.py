"""Append interpretation and integrity receipt; no value/policy computations."""
import json
from pathlib import Path
from hashlib import sha256
from time import monotonic

BASE=Path(__file__).resolve().parents[2]
ROOT=BASE.parent
OUT=BASE/'artifacts/g8_rl_feedback_estimator_v1'
NOTE=BASE/'docs/G8_RL_FEEDBACK_ESTIMATOR_INTERPRETATION_20261016.md'


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return sha256(p.read_bytes()).hexdigest()
def save(p,value):
    with p.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2)


def main():
    started=read(OUT/'entry.json')['started_monotonic']
    def check():assert monotonic()-started<590,'original closure deadline'
    check()
    parent=OUT/'delivery_manifest.json';receipt=OUT/'final_receipt.json'
    r=read(receipt);assert r['passed'] and r['completed'] and r['manifest_sha256']==sha(parent)
    assert (r['backups'],r['audit_backups'],r['graph_passes'])==(11830,11830,96)
    bindings=dict(read(parent)['bindings'])
    for name,h in bindings.items():check();assert sha(ROOT/name)==h,name
    for p in (parent,receipt,NOTE,Path(__file__)):
        bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    closure=OUT/'closure_manifest.json'
    save(closure,dict(bindings=bindings,parent_manifest_sha256=sha(parent),
        original_execution_unchanged=True,append_only_interpretation=True))
    for name,h in bindings.items():check();assert sha(ROOT/name)==h,name
    elapsed=monotonic()-started;check()
    save(OUT/'readonly_closure_receipt.json',dict(passed=True,
        closure_manifest_sha256=sha(closure),verified_bindings=len(bindings),
        original_clock_seconds=elapsed,new_Q_updates=0,new_independent_backups=0,
        new_graph_passes=0,cumulative_backups=11830,cumulative_audit_backups=11830,
        cumulative_graph_passes=96,new_paths=0,new_real_tasks=0,new_real_training=0,
        old_real_task_starts=578,old_stops_preserved=True))
    print(dict(passed=True,original_clock_seconds=elapsed,verified_bindings=len(bindings),
        new_Q_updates=0,new_graph_passes=0),flush=True)


if __name__=='__main__':main()
