"""Independent Windows file API controls; never invokes the primary reader or writer."""
import ast
import ctypes
from ctypes import wintypes as W
import json
from time import monotonic
from .common import *


def main():
    start=monotonic();cfg=read(CONFIG);end=start+cfg['review_seconds'];entry=read(OUT/'entry.json')
    verify(entry['bindings'],entry['external']);primary=read(OUT/'execution.json');assert primary['passed']
    checks=[];records=primary['concurrent_records']
    assert len(records)==cfg['synthetic_concurrent_generations']==200
    for generation,row in enumerate(records,3):
        assert row==dict(generation=generation,old_generation=generation-1,new_generation=generation,
                        old_counter=generation-1,new_counter=generation)
    checks.append('all_200_generation_records_independently_recomputed')
    assert primary['controlled_conflicts']=={
        'ordinary_reader':dict(type='PermissionError',winerror=5),
        'explicit_no_delete_share':dict(type='PermissionError',winerror=5)}
    checks.append('primary_controlled_conflicts_match_original_WinError5')
    directory=OUT/'synthetic_independent';directory.mkdir()
    dll=ctypes.WinDLL('kernel32',use_last_error=True)
    create=dll.CreateFileW;create.argtypes=[W.LPCWSTR,W.DWORD,W.DWORD,ctypes.c_void_p,W.DWORD,W.DWORD,W.HANDLE];create.restype=W.HANDLE
    move=dll.MoveFileExW;move.argtypes=[W.LPCWSTR,W.LPCWSTR,W.DWORD];move.restype=W.BOOL
    fetch=dll.ReadFile;fetch.argtypes=[W.HANDLE,ctypes.c_void_p,W.DWORD,ctypes.POINTER(W.DWORD),ctypes.c_void_p];fetch.restype=W.BOOL
    put=dll.WriteFile;put.argtypes=fetch.argtypes;put.restype=W.BOOL
    close=dll.CloseHandle;close.argtypes=[W.HANDLE];close.restype=W.BOOL
    observations=[]
    for share in [3,7]:
        deadline(end);target=directory/f'share{share}.json';source=directory/f'share{share}.tmp'
        old=dict(generation=0,language='虚拟队列',synthetic_only=True)
        new=dict(generation=1,language='虚拟队列',synthetic_only=True)
        target.write_text(json.dumps(old,ensure_ascii=False),encoding='utf-8')
        source.write_text(json.dumps(new,ensure_ascii=False),encoding='utf-8')
        original_hash=sha(target)
        handle=create(str(target),0x80000000,share,None,3,0x80,None)
        assert handle!=ctypes.c_void_p(-1).value
        try:
            wrote=W.DWORD();buffer=ctypes.create_string_buffer(b'x')
            assert not put(handle,buffer,1,ctypes.byref(wrote),None)
            denied_write=ctypes.get_last_error();assert denied_write==5 and sha(target)==original_hash
            success=bool(move(str(source),str(target),1))
            error=ctypes.get_last_error() if not success else None
            assert success==(share==7)
            if share==3:assert error==5 and read(target)==old
            else:assert read(target)==new
            count=W.DWORD();buffer=ctypes.create_string_buffer(4096)
            assert fetch(handle,buffer,len(buffer),ctypes.byref(count),None)
            assert json.loads(buffer.raw[:count.value])==old
            observations.append(dict(share=share,replacement_success=success,replacement_error=error,
                                     read_handle_cannot_write=True,denied_write_error=denied_write,
                                     old_handle_snapshot_preserved=True))
        finally:assert close(handle)
        checks.extend([f'share{share}_independent_replace_result',f'share{share}_read_only_access_not_write_permission',f'share{share}_old_handle_complete_snapshot'])
    # Inspect the proposed access rights and ensure no retry/optimizer/scientific module exists in it.
    source=Path(__file__).with_name('status_reader.py').read_text(encoding='utf-8');tree=ast.parse(source)
    names={n.id for n in ast.walk(tree) if isinstance(n,ast.Name)}
    assert not {'torch','numpy','minimize','Learner','sleep'} & names
    create_calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='CreateFileW']
    assert len(create_calls)==1 and isinstance(create_calls[0].args[1],ast.Constant) and create_calls[0].args[1].value==0x80000000
    assert not any(isinstance(n,ast.Attribute) and n.attr in ['WriteFile','MoveFileExW','DeleteFileW'] for n in ast.walk(tree))
    checks.extend(['candidate_reader_only_GENERIC_READ','candidate_no_file_modification_or_retry','no_research_modules_in_candidate'])
    assert primary['candidate_reader_not_connected_to_frozen_runner'] and not primary['real_incident_holder_identified']
    checks.append('synthetic_mechanism_not_actual_holder_identification')
    for key in ['scientific_solver_calls','research_checkpoint_reads','research_network_calls','research_updates']:assert primary[key]==0
    checks.append('scientific_execution_not_repeated')
    verify(entry['bindings'],entry['external']);deadline(end)
    result=dict(passed=True,checks=len(checks),check_names=checks,independent_API_observations=observations,
        independent_of_primary_reader_and_DiskSink=True,all_concurrent_records_recomputed=True,
        real_incident_holder_identified=False,scientific_solver_calls=0,research_updates=0,
        original_bindings_unchanged=True,seconds=monotonic()-start)
    write('review.json',result)
    print(dict(passed=True,checks=len(checks),scientific_solver_calls=0,seconds=result['seconds']),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        write('review_failure.json',dict(passed=False,type=type(error).__name__,message=str(error),scientific_solver_calls=0))
        raise
