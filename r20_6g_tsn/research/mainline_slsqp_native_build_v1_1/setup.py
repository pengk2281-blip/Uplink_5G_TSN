import json
import os
from pathlib import PurePosixPath
import subprocess
from time import monotonic
import urllib.request
from .common import *


def fetch(url,path,limit,end):
    count=0;request=urllib.request.Request(url,headers={'User-Agent':'bounded-local-research-build/1.0'})
    with urllib.request.urlopen(request,timeout=read(PLAN)['network_timeout_seconds']) as response,path.open('xb') as f:
        while True:
            if monotonic()>=end:raise TimeoutError('dependency setup budget; no retry')
            b=response.read(1048576)
            if not b:break
            count+=len(b)
            if count>limit:raise ValueError('download exceeds frozen byte limit')
            f.write(b)
    return dict(url=url,path=path.relative_to(ROOT).as_posix(),bytes=count,sha256=sha(path))


def main():
    start=monotonic();cfg=read(PLAN);end=start+cfg['setup_seconds']
    if OUT.exists() or TOOLS.exists():raise FileExistsError('one new dependency registration only')
    p=ROOT/cfg['parent_manifest'];parent=read(p);verify_until(parent,end)
    files=[p,PLAN,PROTO,*sorted(Path(__file__).parent.glob('*.py'))]
    entry=dict(bindings={**parent['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
               external=parent['external'],parent_count=len(parent['bindings']),stage=cfg['stage'])
    write_at(OUT,'entry.json',entry);items=[];failure=None
    try:
        items.append(fetch(cfg['source_url'],OUT/'slsqp_optmz.original.f',1048576,end))
        items.append(fetch(cfg['license_url'],OUT/'SCIPY_LICENSE.txt',1048576,end))
        items.append(fetch(cfg['compiler_url'],OUT/'compiler.7z',cfg['compiler_archive_bytes_limit'],end))
        if items[-1]['sha256']!=cfg['compiler_sha256']:raise ValueError('compiler publisher checksum mismatch')
        archive=OUT/'compiler.7z';tar='C:/WINDOWS/system32/tar.exe'
        options=dict(capture_output=True,text=True,encoding='utf-8',errors='strict',creationflags=subprocess.CREATE_NO_WINDOW)
        listing=subprocess.run([tar,'-tf',str(archive)],timeout=min(30,max(.1,end-monotonic())),**options)
        if listing.returncode:raise RuntimeError('archive listing failed: '+listing.stderr[:500])
        paths=listing.stdout.splitlines()
        for s in paths:
            p=PurePosixPath(s)
            if p.is_absolute() or '..' in p.parts or not p.parts or p.parts[0]!='mingw64' or ':' in s or '\\' in s:
                raise ValueError('unsafe archive path: '+s)
        # Archive type/size inspection precedes extraction; reject all links.
        verbose=subprocess.run([tar,'-tvf',str(archive)],timeout=min(30,max(.1,end-monotonic())),**options)
        if verbose.returncode:raise RuntimeError('verbose archive listing failed')
        total=0
        for s in verbose.stdout.splitlines():
            bits=s.split(maxsplit=8)
            if not bits or bits[0][0] not in ('d','-'):raise ValueError('archive links or special files refused')
            if len(bits)<5:raise ValueError('unrecognized archive size format')
            total+=int(bits[4])
        if total>cfg['extracted_bytes_limit']:raise ValueError('extracted size limit exceeded')
        TOOLS.mkdir(parents=True,exist_ok=False)
        assert TOOLS.resolve().is_relative_to(ROOT.resolve())
        unpack=subprocess.run([tar,'-xf',str(archive),'-C',str(TOOLS)],
             timeout=min(cfg['extract_seconds'],max(.1,end-monotonic())),**options)
        if unpack.returncode:raise RuntimeError('archive extraction failed: '+unpack.stderr[:500])
        version=subprocess.run([str(TOOLS/'mingw64/bin/gfortran.exe'),'--version'],
                               timeout=min(15,max(.1,end-monotonic())),**options)
        if version.returncode:raise RuntimeError('portable compiler version failed: '+version.stderr[:500])
        tool_files=[f for f in TOOLS.rglob('*') if f.is_file()]
        actual=sum(f.stat().st_size for f in tool_files)
        if actual>cfg['extracted_bytes_limit']:raise ValueError('extracted actual byte limit exceeded')
        for f in tool_files:
            if monotonic()>=end:raise TimeoutError('compiler full binding time budget')
            entry['bindings'][f.relative_to(ROOT).as_posix()]=sha(f)
        write_at(OUT,'toolchain.json',dict(archive_expected_sha256=cfg['compiler_sha256'],archive_actual_sha256=items[-1]['sha256'],
              listed_files=len(paths),file_count=len(tool_files),listed_bytes=total,actual_bytes=actual,
              version=version.stdout,system_install=False,global_PATH_change=False))
        verify_until(entry,end)
    except Exception as e:failure=type(e).__name__+': '+str(e)
    write_at(OUT,'setup.json',dict(status='COMPLETED' if failure is None else 'STOPPED',failure=failure,
          items=items,seconds_including_preparation=monotonic()-start,budget_seconds=cfg['setup_seconds'],retries=0,
          native_numeric_calls=0,research_solver_calls=0,training_updates=0))
    # New acquired inputs are bound prospectively before any compilation.
    for f in OUT.rglob('*'):
        if f.is_file():entry['bindings'][f.relative_to(ROOT).as_posix()]=sha(f)
    write_at(OUT,'setup_manifest.json',entry)
    print(dict(status='COMPLETED' if failure is None else 'STOPPED',failure=failure,items=len(items)))


if __name__=='__main__':main()
