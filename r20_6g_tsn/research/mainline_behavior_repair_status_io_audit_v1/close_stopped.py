"""Failure closure: execute only the two preregistered independent API controls once."""
import argparse
import ast
import ctypes
from ctypes import wintypes as W
import json
from time import monotonic
from .common import *


def main(verify_only=False):
    if verify_only:
        m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external'])
        print(dict(read_only=True,bindings=len(m['bindings']),mismatches=0,status=read(OUT/'decision.json')['status']));return
    start=monotonic();cfg=read(CONFIG);end=start+cfg['review_seconds'];entry=read(OUT/'entry.json')
    verify(entry['bindings'],entry['external']);failure=read(OUT/'execution_failure.json')
    assert failure['passed'] is False and failure['type']=='PermissionError' and 'WinError 5' in failure['message']
    assert not (OUT/'execution.json').exists() and not (OUT/'review.json').exists()
    assert not (OUT/'stopped_review_entry.json').exists()
    supplementary_source=Path(__file__).resolve()
    write('stopped_review_entry.json',dict(primary_failed=True,primary_repeated=False,
        scope='two preregistered independent native API controls once; no 200-generation primary retry',
        source_binding={supplementary_source.relative_to(ROOT).as_posix():sha(supplementary_source)},
        primary_entry_hash=sha(OUT/'entry.json'),review_seconds=cfg['review_seconds']))
    location=OUT/'synthetic_primary'/'phases'
    old=read(location/'synthetic.json');pending=read(location/'synthetic.tmp')
    assert old==dict(generation=1,counts=dict(synthetic_calls=1),synthetic_only=True)
    assert pending==dict(generation=2,counts=dict(synthetic_calls=2),synthetic_only=True)
    # Verify the requested read/share arguments in the frozen candidate source.
    tree=ast.parse(Path(__file__).with_name('status_reader.py').read_text(encoding='utf-8'))
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='CreateFileW']
    assert len(calls)==1 and calls[0].args[1].value==0x80000000
    directory=OUT/'synthetic_stopped_independent';directory.mkdir()
    dll=ctypes.WinDLL('kernel32',use_last_error=True)
    create=dll.CreateFileW;create.argtypes=[W.LPCWSTR,W.DWORD,W.DWORD,ctypes.c_void_p,W.DWORD,W.DWORD,W.HANDLE];create.restype=W.HANDLE
    move=dll.MoveFileExW;move.argtypes=[W.LPCWSTR,W.LPCWSTR,W.DWORD];move.restype=W.BOOL
    fetch=dll.ReadFile;fetch.argtypes=[W.HANDLE,ctypes.c_void_p,W.DWORD,ctypes.POINTER(W.DWORD),ctypes.c_void_p];fetch.restype=W.BOOL
    put=dll.WriteFile;put.argtypes=fetch.argtypes;put.restype=W.BOOL
    close=dll.CloseHandle;close.argtypes=[W.HANDLE];close.restype=W.BOOL
    controls=[]
    for share in [3,7]:
        deadline(end);target=directory/f'share{share}.json';source=directory/f'share{share}.tmp'
        before=dict(generation=0,language='虚拟队列',synthetic_only=True)
        after=dict(generation=1,language='虚拟队列',synthetic_only=True)
        target.write_text(json.dumps(before,ensure_ascii=False),encoding='utf-8')
        source.write_text(json.dumps(after,ensure_ascii=False),encoding='utf-8')
        original_hash=sha(target);handle=create(str(target),0x80000000,share,None,3,0x80,None)
        assert handle!=ctypes.c_void_p(-1).value
        try:
            count=W.DWORD();buf=ctypes.create_string_buffer(b'x')
            write_success=bool(put(handle,buf,1,ctypes.byref(count),None));write_error=ctypes.get_last_error() if not write_success else None
            assert not write_success and write_error==5 and sha(target)==original_hash
            success=bool(move(str(source),str(target),1));error=ctypes.get_last_error() if not success else None
            snapshot=read(target);assert snapshot==(after if success else before)
            if share==3:assert not success and error==5
            count=W.DWORD();buf=ctypes.create_string_buffer(4096)
            assert fetch(handle,buf,len(buf),ctypes.byref(count),None) and json.loads(buf.raw[:count.value])==before
            controls.append(dict(share=share,replacement_success=success,replacement_error=error,
                expected_success=share==7,matches_original_expectation=success==(share==7),
                old_snapshot_preserved=True,read_only_write_denied=True,write_error=write_error))
        finally:assert close(handle)
    verify(entry['bindings'],entry['external']);deadline(end)
    review=dict(failure_record_verified=True,primary_candidate_passed=False,primary_repeated=False,
        fixed_control_operations=len(controls),independent_native_API_controls=controls,
        concurrent_generations_completed=0,planned_concurrent_generations=200,
        primary_requested_share_delete=True,actual_incident_holder_identified=False,
        original_writer_and_runner_unchanged=True,scientific_solver_calls=0,research_updates=0,
        original_bindings_unchanged=True,seconds=monotonic()-start,
        interpretation='primary Path.replace candidate failed; independent API controls are separate observations, not substitute acceptance')
    write('stopped_review.json',review)
    d=dict(status='STATUS_READER_ONLY_REPAIR_NOT_PASSED_AUDIT_STOPPED',
        primary_candidate_passed=False,synthetic_concurrent_generations_completed=0,
        independent_native_controls=controls,scientific_trial_repeated=False,
        frozen_runner_modified=False,candidate_interface_admitted=False,
        scientific_solver_calls=0,research_updates=0,reliable_correction_verified=False,
        shared_parameter_feasibility='UNKNOWN',actual_incident_holder_identified=False,
        training_permission=False,window_permission=False,G8_original=False,G8_claims_closure=True,
        Learning_Benefit=False,Amortization_Benefit=False,Closed_loop_Benefit=False,RL_independent_necessity=False,
        V3=False,Stage8C5_allowed=False)
    write('decision.json',d)
    lines=['# 分段计时I/O故障：失败候选与独立复核','',
        '**仅修改状态读取共享标志的候选未通过，原审查已经停止；未重跑研究求解。**','',
        '首个真实边界在第一约束值计算完成后，状态文件替换失败。完整证书0/18，其余17个未执行。事件与traceback确认本次尚未进入编译求解后端，不能判数学不可行或RL纠错失败。真实试验及其独立停止复核已经单独封存。','',
        '## 合成检查的反例','',
        '普通Python读句柄和不允许删除共享的原生读句柄保持打开时，原DiskSink替换被拒绝；关闭普通句柄后能够替换。这些先行检查由封存控制流程与后续异常位置支持，没有完成的主汇总。','',
        '明确允许FILE_SHARE_DELETE的只读原生句柄保持打开时，原DiskSink的Path.replace仍出现WinError 5。留下generation=1的目标文件和generation=2的临时文件，与失败记录一致。因此原“只修改读取即可解决”的假设在本环境未通过。计划200代并发检查执行0代，其余错误传播/读取不修改字节检查也未完成；不填零当作通过，不自动重试。','',
        '## 独立停止复核','',
        '未调用依赖primary通过的原review入口；新增独立失败收尾入口完整绑定。它仅执行原协议预先列明的share=3/7两项Windows API对照各一次，保持主失败和成功门槛，不重跑200代或修改原代码。独立结果如下：','',
        '|共享标志|原生替换成功|错误码|符合原预期|','|---|---|---|---|']
    for v in controls:lines.append(f"|{v['share']}|{v['replacement_success']}|{v['replacement_error']}|{v['matches_original_expectation']}|")
    lines+=['',
        '两类只读句柄的WriteFile尝试均被拒绝，旧句柄快照保持；这些结果不替代主候选必须在原Path.replace路径下成功的要求。原生API与Python路径若观察不同，仍须公开，不能切换路径后宣称原候选通过。实际占用进程、权限/文件系统拦截因素仍未识别；本轮没有更改ACL、升权或使用重试。','',
        '微软文档说明FILE_SHARE_DELETE允许后续请求删除/重命名访问，但并不保证所有原子替换路径成功。文档不能替代本机反例：[CreateFileW共享语义](https://learn.microsoft.com/zh-cn/windows/win32/api/fileapi/nf-fileapi-createfilew)，[MoveFileExW替换条件](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-movefileexw)。','',
        '## 下一步与边界','',
        '冻结执行器不接入该失败候选，不重试已停止试验。后续只审查同一计时接口中避免反复替换同一文件的记录方式，例如追加式事件记录或独立发布的状态快照；其完整性、停止监督和预算必须先经数据无关核对。不能据此改RL架构、VQ、loss、约束或solver。','',
        '本轮结果是基础执行接口阻断。原求解的实际可行性、可靠纠错和后端耗时仍未知；原18边界和120秒上限不改。所有封存科学输入/源文件绑定保持，历史4N绑定例外继续披露。','',
        '**G8_original=false、G8_claims_closure=true。** 四项方法收益false，训练、40位置窗口、V3及正式8C-5关闭。','',
        '只读验证：`python -m r20_6g_tsn.research.mainline_behavior_repair_status_io_audit_v1.close_stopped --verify`。','']
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    write('delivery_manifest.json',dict(bindings={**entry['bindings'],supplementary_source.relative_to(ROOT).as_posix():sha(supplementary_source),
        **{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=cfg['output_bytes']
    print(dict(status=d['status'],controls=controls,bindings=len(read(OUT/'delivery_manifest.json')['bindings']),scientific_solver_calls=0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');a=p.parse_args()
    try:main(a.verify)
    except BaseException as error:
        if not a.verify:write('stopped_review_failure.json',dict(type=type(error).__name__,message=str(error),scientific_solver_calls=0))
        raise
