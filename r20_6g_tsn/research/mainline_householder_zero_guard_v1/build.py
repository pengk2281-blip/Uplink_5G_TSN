import subprocess
from pathlib import Path
from time import monotonic
from .common import *
from .fixtures import design_checks

def source():
    raw=(NATIVE/'slsqp_batched.f').read_text(encoding='utf-8')
    old=('      DO 10 i=1,n\n      j=MIN(i+1,n)\n'
         '      CALL h12(1,i,i+1,me,e(1,i),1,t,e(1,j),1,LE,n-i)\n'
         '   10 CALL h12(2,i,i+1,me,e(1,i),1,t,f     ,1,1 ,1  )')
    new='      CALL lsi_qr_guarded(e,LE,me,n,f)'
    assert raw.count(old)==1
    helper=(Path(__file__).parent/'qr.f').read_text(encoding='utf-8')
    assert max(map(len,helper.splitlines()))<=72
    generated=raw.replace(old,new)+'\n'+helper
    assert generated[:-len('\n'+helper)].replace(new,old)==raw
    return generated,dict(exact_source_restoration=True,modified_original_blocks=1,
        original_H12_construction_and_f_application=True,rank_thresholds_unchanged=True,
        upper_clean_invariant_required=True,default_environment_required=True,
        scalar_fallback_preserves_remaining_columns=True,no_reduction_reordering=True)

def main():
    begin=monotonic();cfg=read(PLAN);proof=design_checks();generated,contract=source();e=freeze()
    write_at(OUT,'design_checks.json',proof);write_at(OUT,'source_contract.json',contract)
    (OUT/'slsqp_zero_guard.f').write_text(generated,encoding='utf-8')
    old=read(NATIVE/'build.json');gcc=list(old['commands'][0]['arguments'])
    gcc[gcc.index('-c')+1]=str((Path(__file__).parent/'guard.c').relative_to(ROOT))
    gcc[gcc.index('-o')+1]=str((OUT/'guard.o').relative_to(ROOT))
    fort=list(old['commands'][-1]['arguments'])
    fort[fort.index(str((NATIVE/'slsqp_batched.f').relative_to(ROOT)))]=str((OUT/'slsqp_zero_guard.f').relative_to(ROOT))
    fort[fort.index('-o')+1]=str((OUT/'slsqp_zero_guard.dll').relative_to(ROOT))
    fort.insert(fort.index('-o'),str((OUT/'guard.o').relative_to(ROOT)))
    records=[]
    for index,args in enumerate((gcc,fort)):
        if monotonic()-begin>=cfg['build_seconds']:raise TimeoutError('fixed build budget')
        t=monotonic();p=subprocess.run(args,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
            timeout=min(cfg['build_command_seconds'],cfg['build_seconds']-(t-begin)),creationflags=subprocess.CREATE_NO_WINDOW)
        (OUT/f'compiler{index}.out').write_bytes(p.stdout);(OUT/f'compiler{index}.err').write_bytes(p.stderr)
        records.append(dict(arguments=args,returncode=p.returncode,seconds=monotonic()-t))
        if p.returncode:raise RuntimeError('single guarded block build failed')
    write_at(OUT,'build.json',dict(passed=True,commands=records,library_sha256=sha(OUT/'slsqp_zero_guard.dll'),
        seconds=monotonic()-begin,same_compiler_options=True,research_installed=False))
    verify(e['bindings'],e['external']);assert monotonic()-begin<cfg['build_seconds']
    print(dict(built=True,design_counterexamples_checked=True),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:write_at(OUT,'build_failure.json',dict(error=repr(exc),no_retry=True));raise
