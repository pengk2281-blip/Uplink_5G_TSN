"""Close the missing-seal-import failure without repeating any derivative scan."""
from pathlib import Path
from .mainline_feasibility_restoration_trial_v1_1.common import ROOT,BASE,read,sha,verify,write_at,seal

PARENT=BASE/'artifacts/mainline_joint_conflict_diagnostic_v1'
OUT=BASE/'artifacts/mainline_joint_conflict_diagnostic_close_v1'


def main():
    if OUT.exists():raise FileExistsError('one read-only closure')
    e=read(PARENT/'entry.json');verify(e['bindings'],e['external'])
    assert read(PARENT/'decision.json')['cells']==6 and read(PARENT/'decision.json')['derivative_scans']==6
    assert not (PARENT/'delivery_manifest.json').exists()
    write_at(PARENT,'closure_failure.json',dict(status='DIAGNOSTIC_SEAL_IMPORT_FAILURE_CLOSED',
        error="NameError: name 'seal' is not defined",source='mainline_joint_conflict_diagnostic_v1.py:187',
        six_scans_and_outputs_complete=True,new_derivative_scans_in_closure=0,new_candidate_solver_calls=0))
    seal(PARENT,e);m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    entry=dict(bindings={**m['bindings'],PARENT.joinpath('delivery_manifest.json').relative_to(ROOT).as_posix():sha(PARENT/'delivery_manifest.json'),
        Path(__file__).relative_to(ROOT).as_posix():sha(Path(__file__))},external=m['external'],new_derivative_scans=0,new_solver_calls=0)
    write_at(OUT,'entry.json',entry)
    write_at(OUT,'decision.json',dict(status='READ_ONLY_DIAGNOSTIC_CLOSURE_REPAIRED',six_cell_outputs_bound=True,
        new_derivative_scans=0,new_solver_calls=0,old_source_unchanged=True))
    (OUT/'RESULTS.md').write_text('# 六点诊断封存出口修复\n\n六点扫描及全部数学输出已完成，但封存出口遗漏seal导入。失败原样记录，旧源码和结果保持；只读修复封存，没有重复导数、模型计算或求解。六点全部最优动作扫描均未改变目标；未发现所检查的输入互补风险冲突。\n\n首个恢复末点实际纠错708、贪心退化0，但固定见证12行失败并仍有14条风险增加行，不能认证。证据支持研究固定安全见证的保守性，不支持忽略风险或宣布全局可行。\n',encoding='utf-8')
    verify(entry['bindings'],entry['external']);seal(OUT,entry)
    f=read(OUT/'delivery_manifest.json');verify(f['bindings'],f['external']);print(read(OUT/'decision.json'),flush=True)


if __name__=='__main__':main()
