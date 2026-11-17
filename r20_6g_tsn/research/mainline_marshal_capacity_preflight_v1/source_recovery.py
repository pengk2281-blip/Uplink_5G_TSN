"""Separate read-only dependency acquisition; never resumes the failed preflight."""
import json
import sys
import urllib.request
from pathlib import Path
from time import monotonic
from .common import ROOT,BASE,OUT,PLAN,read,sha

DEST=BASE/'research_runtime/cpython_3_10_20_binding_source_v1'


def save(name,value):
    with (DEST/name).open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def main():
    if DEST.exists():raise FileExistsError('separate source acquisition once; no overwrite/retry')
    cfg=read(PLAN);failure=read(OUT/'failure.json')
    assert 'getaddrinfo failed' in failure['error']
    assert not (OUT/'build.json').exists() and not (OUT/'marshal.original.c').exists()
    DEST.mkdir(parents=True,exist_ok=False);start=monotonic();end=start+60
    entry=dict(stage='READ_ONLY_SOURCE_ACQUISITION_ONLY',authorization='2026-10-11用户：继续；原DNS失败后补齐依赖',
        fixed_urls=[cfg['source_url'],cfg['license_url']],download_bytes_each=cfg['download_bytes'],network_seconds_each=20,
        source_hash=sha(Path(__file__)),old_entry_sha256=sha(OUT/'entry.json'),old_failure_sha256=sha(OUT/'failure.json'),
        old_preflight_resumed=False,compiler_calls=0,numerical_calls=0,retries=0)
    save('entry.json',entry);rows=[]
    try:
        for url,name in [(cfg['source_url'],'marshal.original.c'),(cfg['license_url'],'CPYTHON_LICENSE.txt')]:
            if monotonic()>=end:raise TimeoutError('fixed source acquisition budget')
            req=urllib.request.Request(url,headers={'User-Agent':'bounded-read-only-source-recovery/1.0'})
            with urllib.request.urlopen(req,timeout=min(20,max(.1,end-monotonic()))) as response:
                raw=response.read(cfg['download_bytes']+1)
            if len(raw)>cfg['download_bytes']:raise ValueError('source byte limit')
            with (DEST/name).open('xb') as stream:stream.write(raw)
            rows.append(dict(url=url,file=name,bytes=len(raw),sha256=sha(DEST/name)))
        assert sha(OUT/'entry.json')==entry['old_entry_sha256'] and sha(OUT/'failure.json')==entry['old_failure_sha256']
        save('acquisition.json',dict(status='SOURCE_ACQUISITION_COMPLETED',records=rows,seconds=monotonic()-start,
            old_preflight_resumed=False,compiler_calls=0,numerical_calls=0,retries=0))
        save('manifest.json',dict(bindings={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(DEST.glob('*')) if p.is_file()},
            source_script_sha256=entry['source_hash'],old_failure_preserved=True))
        print(dict(source_acquisition_completed=True,files=len(rows),compiled=False,old_preflight_resumed=False),flush=True)
    except BaseException as error:
        save('failure.json',dict(error=repr(error),retries=0,old_preflight_resumed=False));raise


if __name__=='__main__':main()
