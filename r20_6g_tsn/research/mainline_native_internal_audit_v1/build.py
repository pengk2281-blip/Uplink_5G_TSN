from time import monotonic
import difflib,subprocess
from .common import *

def instrument(raw):
    edits=[]
    def change(old,new):
        nonlocal raw
        if raw.count(old)!=1:raise ValueError('instrumentation anchor not unique')
        raw=raw.replace(old,new);edits.append((old,new))
    change('      DO 10 i=1,n\n      j=MIN(i+1,n)', '      CALL profile_enter(1)\n      CALL profile_enter(2)\n      DO 10 i=1,n\n      j=MIN(i+1,n)')
    anchor='   10 CALL h12(2,i,i+1,me,e(1,i),1,t,f     ,1,1 ,1  )'
    change(anchor,anchor+'\n      CALL profile_leave(2)')
    anchor="          CALL native_trsm('R','U','N','N',mg,n,one,e,LE,g,lg)"
    change(anchor,'          CALL profile_enter(3)\n'+anchor+'\n          CALL profile_leave(3)')
    anchor='      DO 30 i=1,mg\n   30     h(i)=h(i)-ddot_sl(n,g(i,1),lg,f,1)'
    change(anchor,'      CALL profile_enter(4)\n'+anchor+'\n      CALL profile_leave(4)')
    change('   50                                    END','   50 CALL profile_leave(1)\n      END')
    change('      mode=2\n      IF(n.LE.0)                    GOTO 50','      CALL profile_enter(5)\n      mode=2\n      IF(n.LE.0)                    GOTO 50')
    change('   50                               END','   50 CALL profile_leave(5)\n      END')
    change('      mode=2\n      IF(m.LE.0.OR.n.LE.0)            GOTO 290','      CALL profile_enter(6)\n      mode=2\n      IF(m.LE.0.OR.n.LE.0)            GOTO 290')
    change('  290                                 END','  290 CALL profile_leave(6)\n      END')
    change('      IF (0.GE.lpivot.OR.lpivot.GE.l1.OR.l1.GT.m) GOTO 80','      CALL profile_enter(7)\n      IF (0.GE.lpivot.OR.lpivot.GE.l1.OR.l1.GT.m) GOTO 80')
    change('   80                                             END','   80 CALL profile_leave(7)\n      END')
    restored=raw
    for old,new in reversed(edits):
        if restored.count(new)!=1:raise ValueError('reverse anchor changed')
        restored=restored.replace(new,old)
    return raw,restored,edits

def main():
    start=monotonic();cfg=read(PLAN);end=start+cfg['build_seconds'];e=freeze()
    original=(NATIVE/'slsqp_batched.f').read_text(encoding='utf-8');new,restored,edits=instrument(original)
    assert restored==original
    path=OUT/'slsqp_profile.f'
    with path.open('x',encoding='utf-8',newline='\n') as f:f.write(new)
    with (OUT/'profile.patch').open('x',encoding='utf-8') as f:
        f.writelines(difflib.unified_diff(original.splitlines(True),new.splitlines(True),fromfile='sealed_batched',tofile='diagnostic_profile'))
    write_at(OUT,'source_restoration.json',dict(passed=True,original_hash=sha(NATIVE/'slsqp_batched.f'),
        inserted_blocks=len(edits),all_original_arithmetic_and_branches_restored=True))
    old=read(NATIVE/'build.json');args=[str(v) for v in old['commands'][-1]['arguments']]
    c=TOOLS/'mingw64/bin/gcc.exe';source=Path(__file__).parent/'profile.c';obj=OUT/'profile.o'
    commands=[[str(c),'-O2','-ffp-contract=off','-c',str(source.relative_to(ROOT)),'-o',str(obj.relative_to(ROOT))]]
    args[args.index(str((NATIVE/'slsqp_batched.f').relative_to(ROOT)))]=str(path.relative_to(ROOT))
    args[-1]=str((OUT/'slsqp_profile.dll').relative_to(ROOT));args.insert(args.index('-o'),str(obj.relative_to(ROOT)));commands.append(args)
    records=[]
    try:
        for i,command in enumerate(commands):
            remaining=end-monotonic()
            if remaining<=0:raise TimeoutError('fixed build budget')
            t=monotonic()
            with (OUT/f'build{i}.out').open('xb') as so,(OUT/f'build{i}.err').open('xb') as se:
                r=subprocess.run(command,cwd=ROOT,stdout=so,stderr=se,creationflags=subprocess.CREATE_NO_WINDOW,
                    timeout=min(cfg['build_command_seconds'],remaining))
            records.append(dict(arguments=command,returncode=r.returncode,seconds=monotonic()-t))
            if r.returncode:raise RuntimeError('diagnostic build failed')
        verify(e['bindings'],e['external'])
        write_at(OUT,'build.json',dict(passed=True,commands=records,seconds=monotonic()-start,
            library_sha256=sha(OUT/'slsqp_profile.dll'),profiling_only=True,research_solver_calls=0))
        print(dict(built=True,arithmetic_restored=True),flush=True)
    except BaseException as exc:
        write_at(OUT,'build_failure.json',dict(error=repr(exc),no_retry=True));raise

if __name__=='__main__':main()
