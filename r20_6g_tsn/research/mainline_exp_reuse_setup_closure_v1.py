"""Close the missing-import setup failure without retrying its registration."""
from pathlib import Path
from ..research.mainline_exp_reuse_preflight_v1.common import ROOT,BASE,read,sha,verify,write_at,seal

def main():
    failed=BASE/'artifacts/mainline_exp_reuse_preflight_v1';out=BASE/'artifacts/mainline_exp_reuse_setup_closure_v1'
    if out.exists():raise FileExistsError('once only closure')
    e=read(failed/'entry.json');verify(e['bindings'],e['external']);f=read(failed/'failure.json')
    assert f['no_retry'] and "name 'KINDS' is not defined" in f['error']
    assert not (failed/'primary.json').exists()
    source=(BASE/'research/mainline_exp_reuse_preflight_v1/difference.py').read_text(encoding='utf-8')
    assert 'zip(KINDS,self.constant)' in source and 'import KINDS' not in source
    files=[Path(__file__),*sorted(p for p in failed.rglob('*') if p.is_file())]
    own=dict(bindings={**e['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=e['external'])
    write_at(out,'entry.json',own)
    write_at(out,'decision.json',dict(status='EXP_REUSE_SETUP_FAILURE_CLOSED',failure=f['error'],
        candidate_exp_calls=0,cost_measurements=0,first_input_only=True,
        original_registration_retried=False,corrected_new_registration_allowed=True,
        algorithm_change=False,scientific_conclusion='UNKNOWN',training_permission=False))
    with (out/'RESULTS.md').open('x',encoding='utf-8') as w:w.write('# 指数复用预检：设置失败封存\n\n首个输入在`KINDS`缺失导入处停止；发生位置早于当前风险循环，因此候选exp调用和成本测量均0。原登记不续跑，原文件不修改。只允许补全固定常量导入后新登记。此失败尚不能否定或支持数值复用方案。\n')
    seal(out,own);m=read(out/'delivery_manifest.json');verify(m['bindings'],m['external'])

if __name__=='__main__':main()
