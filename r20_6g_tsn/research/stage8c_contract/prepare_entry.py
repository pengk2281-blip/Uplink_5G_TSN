"""Protect prior evidence; archive two explicitly authorized live-doc updates."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[2]
REPO=ROOT.parent
OUT=ROOT/'artifacts/stage8c_contract'
DOCS=('docs/VQ_NEAREST_NEIGHBOR_MATRIX.md','docs/STAGE8C_EXECUTION_INDEX.md')


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if (OUT/'entry.json').exists():
        raise SystemExit('entry already frozen; do not overwrite')
    OUT.mkdir(parents=True,exist_ok=True)
    old=json.loads((ROOT/'artifacts/stage8c2/entry.json').read_text(encoding='utf-8'))
    review=json.loads((ROOT/'artifacts/stage8c2/review.json').read_text(encoding='utf-8'))
    hashes=dict(old['hashes']);hashes.update(review['input_hashes'])
    rel=(ROOT/'artifacts/stage8c2/review.json').relative_to(REPO).as_posix()
    hashes[rel]=sha(REPO/rel)
    authorized=[]
    for name in DOCS:
        source=ROOT/name;target=OUT/'entry_snapshot'/name
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        relative=source.relative_to(REPO).as_posix()
        archived=target.relative_to(REPO).as_posix()
        authorized.append(dict(live_path=relative,before_sha256=sha(source),archive_path=archived,
                               reason='Latest pasted user request explicitly asks to update this documentation. Old bytes/receipts remain archived.'))
        hashes.pop(relative,None);hashes[archived]=sha(target)
    changed=[p for p,want in hashes.items() if not (REPO/p).is_file() or sha(REPO/p)!=want]
    if changed:raise RuntimeError('pre-existing protection mismatch: '+repr(changed))
    record=dict(id='STAGE8C-CONTRACT-ENTRY-v1',created_utc=datetime.now(timezone.utc).isoformat(),
                protected_files=len(hashes),hashes=hashes,authorized_live_doc_updates=authorized,
                scope='Business contract and control-gap mathematical review; no RL training or old algorithm edits')
    (OUT/'entry.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(protected=len(hashes),initial_changes=0,authorized_docs=list(DOCS))))


if __name__=='__main__':main()
