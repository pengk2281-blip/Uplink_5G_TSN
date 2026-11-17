import subprocess
from pathlib import PurePosixPath
from time import monotonic
from .common import *


def main():
    start=monotonic();cfg=read(PLAN);end=start+cfg['setup_seconds']
    if OUT.exists() or TOOLS.exists():raise FileExistsError('one new local registration only')
    parent_path=ROOT/cfg['parent_manifest'];entry=read(parent_path);verify_until(entry,end)
    files=[parent_path,PLAN,PROTO,*sorted(p for p in Path(__file__).parent.iterdir() if p.is_file())]
    entry=dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
               external=entry['external'],stage=cfg['stage'])
    write_at(OUT,'entry.json',entry);failure=None
    try:
        acquired=ROOT/cfg['verified_acquisition_dir']
        for name,key in [('compiler.7z','compiler_sha256'),('slsqp_optmz.original.f','source_sha256'),('SCIPY_LICENSE.txt','license_sha256')]:
            if sha(acquired/name)!=cfg[key]:raise ValueError('verified acquired bytes changed: '+name)
        archive=acquired/'compiler.7z';tar='C:/WINDOWS/system32/tar.exe'
        def invoke(args,seconds):
            r=subprocess.run([tar,*args],cwd=ROOT,capture_output=True,timeout=min(seconds,max(.1,end-monotonic())),
                             creationflags=subprocess.CREATE_NO_WINDOW)
            if r.returncode:raise RuntimeError('tar failed: '+repr(r.stderr[:400]))
            return r.stdout
        paths=invoke(['-tf',str(archive.relative_to(ROOT))],30).decode('utf-8',errors='strict').splitlines()
        paths=[s for s in paths if s]
        for s in paths:
            p=PurePosixPath(s)
            if p.is_absolute() or '..' in p.parts or not p.parts or p.parts[0]!='mingw64' or ':' in s or '\\' in s:
                raise ValueError('unsafe archive path: '+s)
        raw=invoke(['-tvf',str(archive.relative_to(ROOT))],30);total=0;entries=0
        for line in raw.splitlines():
            if not line:continue
            bits=line.split(maxsplit=8)
            if bits[0][:1] not in (b'd',b'-') or len(bits)<9:raise ValueError('links/special/unrecognized entries refused')
            total+=int(bits[4]);entries+=1
        if entries!=len(paths):raise ValueError('archive listing cardinality mismatch')
        if total>cfg['extracted_bytes_limit']:raise ValueError('archive size cap exceeded')
        TOOLS.mkdir(parents=True,exist_ok=False)
        assert TOOLS.resolve().is_relative_to(ROOT.resolve())
        invoke(['-xf',str(archive.relative_to(ROOT)),'-C',str(TOOLS.relative_to(ROOT))],cfg['extract_seconds'])
        files=[p for p in TOOLS.rglob('*') if p.is_file()];actual=sum(p.stat().st_size for p in files)
        if actual>cfg['extracted_bytes_limit']:raise ValueError('actual size cap exceeded')
        for p in files:
            if monotonic()>=end:raise TimeoutError('local setup budget')
            entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
        r=subprocess.run([str(TOOLS/'mingw64/bin/gfortran.exe'),'--version'],capture_output=True,
                         timeout=min(15,max(.1,end-monotonic())),creationflags=subprocess.CREATE_NO_WINDOW)
        if r.returncode:raise RuntimeError('compiler version failure: '+repr(r.stderr[:300]))
        write_at(OUT,'toolchain.json',dict(version=r.stdout.decode('utf-8'),listed_entries=entries,
             listed_bytes=total,actual_bytes=actual,files=len(files),archive_sha256=cfg['compiler_sha256'],
             raw_byte_listing=True,installed_environment_changes=False))
        verify_until(entry,end)
    except Exception as e:failure=type(e).__name__+': '+str(e)
    write_at(OUT,'extraction.json',dict(status='COMPLETED' if failure is None else 'STOPPED',failure=failure,
         seconds=monotonic()-start,budget_seconds=cfg['setup_seconds'],network_calls=0,retries=0,
         native_numeric_calls=0,research_solver_calls=0,training_updates=0))
    for p in OUT.rglob('*'):
        if p.is_file():entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'extraction_manifest.json',entry)
    print(dict(status='COMPLETED' if failure is None else 'STOPPED',failure=failure))


if __name__=='__main__':main()
