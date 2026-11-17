"""Protect predecessor evidence before isolated 3C implementation."""
from datetime import datetime,timezone
import hashlib,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];REPO=ROOT.parent;OUT=ROOT/'artifacts/stage8c3c'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    if (OUT/'entry.json').exists():raise SystemExit('entry already frozen')
    OUT.mkdir(parents=True,exist_ok=True)
    prev=ROOT/'artifacts/stage8c_guidance'
    entry=json.loads((prev/'entry.json').read_text(encoding='utf-8'))
    review=json.loads((prev/'review.json').read_text(encoding='utf-8'))
    hashes=dict(entry['hashes']);hashes.update(review['input_hashes']);hashes[(prev/'review.json').relative_to(REPO).as_posix()]=sha(prev/'review.json')
    changes=[p for p,h in hashes.items() if not (REPO/p).is_file() or sha(REPO/p)!=h]
    if changes:raise RuntimeError('pre-existing changes '+repr(changes))
    live=ROOT/'docs/STAGE8C_EXECUTION_INDEX.md';arch=OUT/'entry_snapshot/docs/STAGE8C_EXECUTION_INDEX.md'
    arch.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(live,arch)
    hashes.pop(live.relative_to(REPO).as_posix());hashes[arch.relative_to(REPO).as_posix()]=sha(arch)
    record=dict(id='STAGE8C3C-ENTRY-v1',created_utc=datetime.now(timezone.utc).isoformat(),hashes=hashes,
        protected_files=len(hashes),authorized_live_document=dict(path=live.relative_to(REPO).as_posix(),archive=arch.relative_to(REPO).as_posix(),sha256=sha(arch)),
        scope='new isolated observer/opportunity/forward actor only; no optimizer or training')
    (OUT/'entry.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(protected=len(hashes),changes=0)))
if __name__=='__main__':main()
