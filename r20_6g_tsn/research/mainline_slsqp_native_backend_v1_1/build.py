import difflib
import os
import subprocess
from time import monotonic
from .common import *


OLD="""      mode=5
      DO 30 i=1,mg
          DO 20 j=1,n
              IF (.NOT.(ABS(e(j,j)).GE.epmach)) GOTO 50
   20         g(i,j)=(g(i,j)-ddot_sl(j-1,g(i,1),lg,e(1,j),1))/e(j,j)
   30     h(i)=h(i)-ddot_sl(n,g(i,1),lg,f,1)
"""
NEW="""      mode=5
      IF (mg.GT.0) THEN
          DO 20 j=1,n
              IF (.NOT.(ABS(e(j,j)).GE.epmach)) GOTO 50
   20     CONTINUE
          CALL native_trsm('R','U','N','N',mg,n,one,e,LE,g,lg)
      ENDIF
      DO 30 i=1,mg
   30     h(i)=h(i)-ddot_sl(n,g(i,1),lg,f,1)
"""


def main():
    start=monotonic();cfg=read(PLAN);end=start+cfg['setup_seconds']
    if (OUT/'build_entry.json').exists():raise FileExistsError('one native build registration only')
    assert read(OUT/'extraction.json')['status']=='COMPLETED'
    parent_path=OUT/'extraction_manifest.json';entry=read(parent_path);verify_until(entry,end)
    acquired=ROOT/cfg['verified_acquisition_dir'];raw=(acquired/'slsqp_optmz.original.f').read_text(encoding='utf-8')
    assert sha(acquired/'slsqp_optmz.original.f')==cfg['source_sha256'] and raw.count(OLD)==1
    original=OUT/'slsqp_original.f';batched=OUT/'slsqp_batched.f'
    original.write_bytes((acquired/'slsqp_optmz.original.f').read_bytes())
    patched=raw.replace(OLD,NEW);batched.write_text(patched,encoding='utf-8',newline='\n')
    (OUT/'SCIPY_LICENSE.txt').write_bytes((acquired/'SCIPY_LICENSE.txt').read_bytes())
    with (OUT/'kernel.patch').open('x',encoding='utf-8') as f:
        f.writelines(difflib.unified_diff(raw.splitlines(True),patched.splitlines(True),fromfile='slsqp_original.f',tofile='slsqp_batched.f'))
    source_dir=Path(__file__).parent
    files=[parent_path,PLAN,PROTO,original,batched,OUT/'SCIPY_LICENSE.txt',OUT/'kernel.patch',*sorted(source_dir.glob('*.*'))]
    entry['bindings'].update({p.relative_to(ROOT).as_posix():sha(p) for p in files if p.is_file()})
    import scipy.linalg._fblas as b
    dlls=list((Path(b.__file__).parents[2]/'scipy.libs').glob('*openblas*.dll'));assert len(dlls)==1
    dll=dlls[0];entry['external'][str(dll.resolve())]=sha(dll)
    write_at(OUT,'build_entry.json',entry)
    logs=OUT/'build_logs';logs.mkdir();commands=[];libs={};failure=None
    flags=[*cfg['compiler_flags'],*[a for prefix in cfg['relative_link_prefixes'] for a in ('-B',prefix)]];cc=TOOLS/'mingw64/bin/gcc.exe';fc=TOOLS/'mingw64/bin/gfortran.exe'
    def compile_command(name,args):
        t=monotonic()
        with (logs/(name+'.out')).open('xb') as so,(logs/(name+'.err')).open('xb') as se:
            r=subprocess.run(args,cwd=ROOT,stdout=so,stderr=se,creationflags=subprocess.CREATE_NO_WINDOW,
                             timeout=min(cfg['build_seconds_per_command'],max(.1,end-t)))
        record=dict(name=name,arguments=[str(p) for p in args],returncode=r.returncode,seconds=monotonic()-t)
        commands.append(record)
        if r.returncode:raise RuntimeError('compile command failed: '+name)
    try:
        bridge=source_dir/'blas_bridge.c';obj=OUT/'blas_bridge.o'
        compile_command('bridge',[str(cc),'-O2','-ffp-contract=off','-c',str(bridge.relative_to(ROOT)),'-o',str(obj.relative_to(ROOT))])
        for v in cfg['libraries']:
            output=OUT/f'slsqp_{v}.dll'
            compile_command(v,[str(fc),*flags,str((OUT/f'slsqp_{v}.f').relative_to(ROOT)),str(obj.relative_to(ROOT)),
                                '-o',str(output.relative_to(ROOT))])
            libs[v]=dict(path=output.relative_to(ROOT).as_posix(),sha256=sha(output),bytes=output.stat().st_size)
        verify_until(entry,end)
    except Exception as e:failure=type(e).__name__+': '+str(e)
    write_at(OUT,'build.json',dict(status='COMPLETED' if failure is None else 'STOPPED',failure=failure,
        libraries=libs,commands=commands,seconds=monotonic()-start,budget_seconds=cfg['setup_seconds'],
        OpenBLAS=dict(path=str(dll.resolve()),sha256=sha(dll)),algorithm_replacement_blocks=1,
        original_source_sha256=sha(original),batched_source_sha256=sha(batched),numeric_preflight_completed=False,
        native_numeric_calls=0,research_solver_calls=0,training_updates=0,retries=0,installed_SciPy_modified=False))
    seal(entry);manifest=read(OUT/'delivery_manifest.json');verify_until(manifest,monotonic()+120)
    print(dict(status='COMPLETED' if failure is None else 'STOPPED',failure=failure,libraries=len(libs),bindings=len(manifest['bindings'])))


if __name__=='__main__':main()
