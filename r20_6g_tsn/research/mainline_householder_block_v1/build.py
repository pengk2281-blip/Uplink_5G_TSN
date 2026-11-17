import os,subprocess
from pathlib import Path
from time import monotonic
from .common import *

def source():
    raw=(NATIVE/'slsqp_batched.f').read_text(encoding='utf-8')
    old='      CALL h12(1,i,i+1,me,e(1,i),1,t,e(1,j),1,LE,n-i)'
    new='      CALL h12_block4(1,i,i+1,me,e(1,i),1,t,e(1,j),1,LE,n-i)'
    assert raw.count(old)==1 and max(map(len,new.splitlines()))<=72
    helper=(Path(__file__).parent/'householder.f').read_text(encoding='utf-8')
    assert max(map(len,helper.splitlines()))<=72
    generated=raw.replace(old,new)+'\n'+helper
    restored=generated[:-len('\n'+helper)].replace(new,old)
    assert restored==raw
    return generated,dict(exact_restoration=True,modified_original_call_sites=1,rank_thresholds_unchanged=True,
        per_column_reduction_order_preserved=True,nonoverlap_domain='LSI E distinct columns, ICE=IUE=1, LE>=ME')

def main():
    begin=monotonic();cfg=read(PLAN);e=freeze();s,proof=source()
    (OUT/'slsqp_block4.f').write_text(s,encoding='utf-8')
    write_at(OUT,'source_contract.json',proof)
    old=read(NATIVE/'build.json');args=list(old['build_commands'][-1]['arguments']) if 'build_commands' in old else list(old['commands'][-1]['arguments'])
    # Same compiler/options/bridge as the bound backend; replace two paths only.
    ix=args.index(str((NATIVE/'slsqp_batched.f').relative_to(ROOT)));args[ix]=str((OUT/'slsqp_block4.f').relative_to(ROOT))
    args[args.index('-o')+1]=str((OUT/'slsqp_block4.dll').relative_to(ROOT))
    proc=subprocess.run(args,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=cfg['build_command_seconds'],creationflags=subprocess.CREATE_NO_WINDOW)
    (OUT/'compiler.out').write_bytes(proc.stdout);(OUT/'compiler.err').write_bytes(proc.stderr)
    write_at(OUT,'build.json',dict(passed=proc.returncode==0,commands=[dict(arguments=args,returncode=proc.returncode)],
        seconds=monotonic()-begin,library_sha256=sha(OUT/'slsqp_block4.dll') if proc.returncode==0 else None,
        same_compiler_options=True,research_installed=False))
    if proc.returncode:raise RuntimeError('single block build failed')
    verify(e['bindings'],e['external'])
    if monotonic()-begin>=cfg['build_seconds']:raise TimeoutError('fixed build budget')
    print(dict(built=True,single_call_site=True),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:write_at(OUT,'build_failure.json',dict(error=repr(exc),no_retry=True));raise
