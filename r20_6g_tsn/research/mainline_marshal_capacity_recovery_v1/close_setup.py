"""Read-only closure of failed setup and binding of independent acquisition."""
import json
from pathlib import Path
from time import monotonic
from .common import ROOT,OLD,CLOSED,SOURCES,PLAN,PROTO,read,sha,assert_settings
from ..mainline_marshal_capacity_preflight_v1.common import verify


def main():
    if CLOSED.exists():raise FileExistsError('setup closure once; no overwrite')
    begin=monotonic();end=begin+300;assert_settings();old=read(OLD/'entry.json');verify(old,end)
    failure=read(OLD/'failure.json');assert 'getaddrinfo failed' in failure['error']
    assert {p.name for p in OLD.iterdir()}=={'entry.json','failure.json'}
    cache=read(SOURCES/'manifest.json');source=read(SOURCES/'acquisition.json')
    assert source['status']=='SOURCE_ACQUISITION_COMPLETED' and source['compiler_calls']==source['numerical_calls']==0
    for path,expected in cache['bindings'].items():assert sha(ROOT/path)==expected
    original_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in OLD.iterdir()}
    acquisition_entry=read(SOURCES/'entry.json')
    assert acquisition_entry['old_entry_sha256']==sha(OLD/'entry.json')
    assert acquisition_entry['old_failure_sha256']==sha(OLD/'failure.json')
    assert cache['source_script_sha256']==sha(Path(__file__).parent.parent/'mainline_marshal_capacity_preflight_v1/source_recovery.py')
    CLOSED.mkdir(parents=True,exist_ok=False)
    def write(name,value):
        with (CLOSED/name).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
    files=[PLAN,PROTO,*sorted(Path(__file__).parent.glob('*.py')),
        Path(__file__).parent.parent/'mainline_marshal_capacity_preflight_v1/source_recovery.py',SOURCES/'manifest.json']
    entry=dict(bindings={**old['bindings'],**original_hashes,**cache['bindings'],
        **{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=old['external'],
        stage='SOURCE_SETUP_FAILURE_CLOSURE_ONLY',old_failure_preserved=True)
    verify(entry,end)
    write('review.json',dict(passed=True,old_files_unchanged=True,old_failure='DNS_SOURCE_ACQUISITION',
        source_files_in_failed_run=0,compiler_calls_in_failed_run=0,numerical_calls_in_failed_run=0,
        source_recovery_files=2,source_checksums_verified=True,separate_acquisition_not_trial_resume=True,
        seconds=monotonic()-begin))
    write('decision.json',dict(status='STOPPED_SOURCE_DNS_CLOSED',scientific_cost_verdict='NOT_EVALUATED',
        capacity_candidate_eligible=True,local_sources_ready=True,old_preflight_resumed=False,
        training_permission=False,window_permission=False,G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
    with (CLOSED/'RESULTS.md').open('x',encoding='utf-8') as f:
        f.write('# 容量候选：原源码获取失败收尾\n\n**原DNS获取失败保留；编译、数值对照、计时均未发生。**\n\n原entry/failure及源码不改。独立只读依赖获取已完成两份官方文件，URL/大小/SHA256及原失败文件哈希核对一致；未恢复旧登记。本次仅关闭环境失败，科学成本结论仍未评估，不写为算法No-Go或预检通过。\n\n另行登记同容量/门槛/预算的本地源码合成预检，必须重新通过原输出、审计、失败与成本检查。原训练、8C-5/V3及G8保持关闭。\n')
    allfiles=sorted(p for p in CLOSED.iterdir() if p.is_file())
    write('delivery_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in allfiles}},
        external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))
    print(dict(setup_failure_closed=True,old_files_preserved=True,scientific_cost_verdict='NOT_EVALUATED'),flush=True)


if __name__=='__main__':main()
