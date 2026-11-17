import argparse
from .common import *


def main(verify_only=False):
    if verify_only:
        m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external'])
        print(dict(read_only=True,bindings=len(m['bindings']),mismatches=0,status=read(OUT/'decision.json')['status']));return
    entry=read(OUT/'entry.json');verify(entry['bindings'],entry['external'])
    e=read(OUT/'execution.json');r=read(OUT/'review.json');assert e['passed'] and r['passed']
    assert not (OUT/'execution_failure.json').exists() and not (OUT/'review_failure.json').exists()
    d=dict(status='STATUS_IO_CONFLICT_REPRODUCED_READ_ONLY_DELETE_SHARE_INTERFACE_VERIFIED',
        primary_checks=e['checks'],independent_checks=r['checks'],synthetic_concurrent_generations=200,
        unique_proposed_change='status read handle includes FILE_SHARE_DELETE; GENERIC_READ unchanged',
        original_writer_modified=False,frozen_runner_modified=False,actual_incident_holder_identified=False,
        new_finite_trial_adapter_implemented=False,future_scientific_trial_authorized=False,
        scientific_solver_calls=0,research_updates=0,old_trial_resumed=False,
        reliable_correction_verified=False,shared_parameter_feasibility='UNKNOWN',
        training_permission=False,window_permission=False,G8_original=False,G8_claims_closure=True,
        Learning_Benefit=False,Amortization_Benefit=False,Closed_loop_Benefit=False,RL_independent_necessity=False,
        V3=False,Stage8C5_allowed=False)
    write('decision.json',d)
    lines=['# 分段计时状态文件故障：复现与单接口修复核对','',
        '**合成文件上复现了同类WinError 5冲突，候选只读读取接口检查通过；研究求解没有重试。**','',
        '首个真实边界在第一约束值计算完成后，计时状态文件原子替换失败。Python求解入口进入1次，编译后端进入0次，完整证书0/18，其余17未执行。旧120秒停止及本次记录接口故障分别封存；不能把二者合并为数学不可行或RL方法失败。','',
        '## 直接证据与机制检验','',
        '本次真实记录六条事件完整，首约束值0.047秒正常完成，traceback在.tmp→.json替换处出现WinError 5。最后状态文件仍为sequence=4，而事件日志到sequence=6；因此监督器快照较旧，不能替代末次事件计数。原布局与事件独立复核通过，没有有限候选证书。','',
        f"本轮数据无关主检查{e['checks']}项、独立复核{r['checks']}项通过，全部200代配对并发快照对应正确。保留原DiskSink写法，普通Python读句柄和明确share=3的原生读句柄保持打开时，替换均复现WinError 5；句柄关闭后恢复成功。",'',
        'share=7的只读原生句柄保持打开时，原writer替换成功，旧句柄返回旧完整快照，新路径返回新完整快照。独立复核直接调用Windows API复算share=3/7两种结果；尝试WriteFile均被拒绝，原字节未变，证明允许删除共享不等于向读取者授予写权限。','',
        '## 唯一建议修复与边界','',
        '下一版本只将监督器状态文件读取改为显式允许FILE_SHARE_DELETE的只读句柄。原原子替换writer、追加式事件日志、SLSQP、完整约束/证书、原起点与120秒上限保持；不通过重试、延长预算或静默丢弃错误来掩盖故障。单独可测的读取函数已经实现并封存，尚未接入冻结求解执行器。','',
        '当前日志未识别故障时实际占用句柄的进程。监督器及人工状态查看都是候选读取者，合成复现不能证明只有其中一个导致事故。修复仅消除受控监督器自身这一冲突；外部进程仍可能阻止替换。后续运行中从追加式事件日志查看进展，避免普通读句柄持续打开被替换的状态文件。','',
        '本轮没有研究checkpoint读取、网络前向/导数、solver、训练或闭环。接口核对不构成新的研究有限证书，也不授权新的试验；下一步只能为同一记录接口准备独立适配并检查，原源文件和已停止目录不修改或续跑。','',
        f"父{entry['parent_count']}项绑定及外部依赖保持一致，包含原模型、记录、设计及两次停止凭证。该一致性不覆盖已公开的历史4N绑定例外；异常退出后没有完整live内存快照，不能以文件哈希代替内存状态检查。",'',
        '**可靠纠错、共享参数可行性及编译后端耗时仍未知。** G8_original=false、G8_claims_closure=true；四项收益false，训练、40位置窗口、V3及正式8C-5关闭。','',
        '只读验证：`python -m r20_6g_tsn.research.mainline_behavior_repair_status_io_audit_v1.finalize --verify`。','']
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    write('delivery_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=read(CONFIG)['output_bytes']
    print(dict(status=d['status'],checks=e['checks']+r['checks'],bindings=len(read(OUT/'delivery_manifest.json')['bindings']),scientific_solver_calls=0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');main(p.parse_args().verify)
