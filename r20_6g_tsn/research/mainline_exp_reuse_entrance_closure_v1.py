"""Close a JSON tuple/list validation failure; never execute the failed trial."""
from pathlib import Path
from .mainline_zero_guard_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,seal

def main():
    out=BASE/'artifacts/mainline_exp_reuse_entrance_closure_v1';failed=BASE/'artifacts/mainline_exp_reuse_trial_entrance_v1'
    if out.exists():raise FileExistsError('one closure')
    e=read(failed/'entry.json');verify(e['bindings'],e['external']);f=read(failed/'failure.json')
    assert f['no_retry'] and f['error']=='AssertionError()' and not (BASE/'artifacts/mainline_exp_reuse_trial_v1').exists()
    assert not (failed/'decision.json').exists()
    a=read(failed/'exp_runtime/B4_seed42_cp0.json');r=read(BASE/'artifacts/mainline_exp_reuse_adapter_v1/implementation_checks.json')['cases'][0]['exp_reuse']
    assert a['plan']==r and a['plan']['precision']==[80,160] and a['new_archive_calculations']==0 and not a['memo_retained']
    src=(BASE/'research/mainline_exp_reuse_adapter_v1/constructor.py').read_text(encoding='utf-8');assert 'precision=(80,160)' in src
    assert tuple(a['plan']['precision'])==(80,160) and a['plan']['precision']!=(80,160)
    files=[Path(__file__),*sorted(p for p in failed.rglob('*') if p.is_file())]
    own=dict(bindings={**e['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=e['external'])
    write_at(out,'entry.json',own)
    write_at(out,'decision.json',dict(status='EXP_REUSE_ENTRANCE_FORMAT_FAILURE_CLOSED',source='tuple serialized as JSON list',
        complete_archived_plan_equals_sealed_adapter=True,research_checkpoint_reads=0,research_solver_calls=0,
        failed_registration_retried=False,new_registration_allowed=True,numeric_candidate_changed=False,training_permission=False))
    with (out/'RESULTS.md').open('x',encoding='utf-8') as w:w.write('# 入口记录格式失败封存\n\n首个合成入口在归档完整plan与内存plan比较处停止：内存precision=(80,160)，JSON归档为[80,160]。完整归档plan与已封存适配器plan一致；无新归档计算、无持久memo。真实研究目录不存在，研究checkpoint/求解0。旧入口不重试、不改文件。新登记仅将比较参考改为已封存JSON计划，所有数值、预算、门槛不变。\n')
    seal(out,own);m=read(out/'delivery_manifest.json');verify(m['bindings'],m['external'])

if __name__=='__main__':main()
