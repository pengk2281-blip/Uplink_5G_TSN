"""Write-once successor protection. Never semantically read certification data."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
REPO=ROOT.parent
OUT=ROOT/'artifacts/stage8c4'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    dest=OUT/'entry.json'
    if dest.exists():raise FileExistsError(dest)
    old=json.loads((ROOT/'artifacts/stage8c3c/entry.json').read_text(encoding='utf-8'))
    bad=[p for p,h in old['hashes'].items() if sha(REPO/p)!=h]
    freeze=json.loads((ROOT/'artifacts/stage8c3c/implementation_freeze.json').read_text(encoding='utf-8'))
    bad += [p for p,h in freeze['bindings'].items() if sha(REPO/p)!=h]
    seal=json.loads((ROOT/'artifacts/stage8c3c/evidence_manifest.json').read_text(encoding='utf-8'))
    bad += [p for p,h in seal['input_hashes'].items() if sha(REPO/p)!=h]
    if bad:raise RuntimeError(bad)
    live=ROOT/'docs/STAGE8C_EXECUTION_INDEX.md'
    archived=OUT/'entry_snapshot/docs/STAGE8C_EXECUTION_INDEX.md'
    archived.parent.mkdir(parents=True,exist_ok=True);archived.write_bytes(live.read_bytes())
    hashes=dict(old['hashes'])
    hashes.update(freeze['bindings']);hashes.update(seal['input_hashes'])
    for folder in ('artifacts/stage8c3c','research/stage8c3c','structured_rl'):
        for p in (ROOT/folder).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:hashes[p.relative_to(REPO).as_posix()]=sha(p)
    for p in (ROOT/'docs').glob('STAGE8C3C*.md'):hashes[p.relative_to(REPO).as_posix()]=sha(p)
    hashes[live.relative_to(REPO).as_posix()]=sha(live)
    data=dict(id='8C4-ENTRY-v1',hashes=hashes,authorized_live_document=live.relative_to(REPO).as_posix(),
              authorized_archive=archived.relative_to(REPO).as_posix(),
              certification_semantically_opened=False,training_budget=dict(seeds=[42,7],episodes=6))
    dest.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Protected',len(hashes),'files; successor-only training work authorized')
if __name__=='__main__':main()
