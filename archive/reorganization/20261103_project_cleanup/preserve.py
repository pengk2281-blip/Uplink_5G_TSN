"""One-shot preservation for the authorized 2026-11-03 repository organization.

Copies bytes only; never imports research modules or opens pickle contents.
Existing scientific inputs and results remain in place.
"""
from pathlib import Path
import hashlib
import json
import os
import zipfile
from datetime import datetime, timezone, timedelta

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
FREEZE = ROOT / 'r20_6g_tsn/artifacts/kj1_scenario_learning_efficiency_v2_1_20261103/freeze_manifest.json'
TEXT = {'.py', '.md', '.json', '.jsonl', '.txt', '.csv', '.yaml', '.yml', '.toml', '.ini', '.cfg', '.ps1', '.bat', '.cmd', '.sh', '.f', '.c', '.h', '.cpp', '.tex', '.bib'}
EXCLUDED = {'.git', '.workbuddy', '.research_scratch', '.mplconfig', '__pycache__', 'research_runtime', 'artifacts', 'archive', 'tmp'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    frozen = json.loads(FREEZE.read_text(encoding='utf-8'))['frozen_files']
    chosen = set(frozen)
    chosen.add(FREEZE.relative_to(ROOT).as_posix())
    for directory, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in EXCLUDED]
        for name in files:
            p = Path(directory) / name
            if p.suffix.lower() in TEXT or name in {'.gitignore', '.gitattributes'}:
                chosen.add(p.relative_to(ROOT).as_posix())
    entries = {}
    target = OUT / 'recovery_snapshot.zip'
    with zipfile.ZipFile(target, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for relative in sorted(chosen):
            data = (ROOT / relative).read_bytes()
            digest = sha(data)
            if relative in frozen and digest != frozen[relative]:
                raise ValueError('Frozen input mismatch: ' + relative)
            z.writestr(relative, data)
            entries[relative] = {'bytes': len(data), 'sha256': digest}
    with zipfile.ZipFile(target) as z:
        for relative, entry in entries.items():
            if sha(z.read(relative)) != entry['sha256']:
                raise ValueError('Archive verification failed: ' + relative)
    receipt = {
        'created_at_china': datetime.now(timezone(timedelta(hours=8))).isoformat(),
        'purpose': 'Pre-edit source, document and current frozen-input recovery; not a complete project backup.',
        'archive': target.name, 'archive_sha256': sha(target.read_bytes()),
        'archive_bytes': target.stat().st_size, 'entry_count': len(entries),
        'verified_all_entries': True, 'verified_current_frozen_inputs': len(frozen),
        'excluded': ['live run outputs/checkpoints', 'other historical artifacts not in current freeze', 'external compiler/runtime', 'scratch/cache directories'],
        'files': entries,
    }
    (OUT / 'preservation_manifest.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in receipt.items() if k != 'files'},ensure_ascii=False))


if __name__ == '__main__':
    main()
