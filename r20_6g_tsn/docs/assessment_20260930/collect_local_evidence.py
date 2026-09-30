"""Read-only extraction of local DOCX evidence; simulation code is untouched."""
import hashlib
import json
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
LOCAL = Path('C:/Users/KPP/Desktop/3GPP协议')
OUT = Path(__file__).parent
NS = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
inventory = []
for p in sorted(LOCAL.rglob('*.docx')):
    with zipfile.ZipFile(p) as z:
        tree = ET.fromstring(z.read('word/document.xml'))
    paragraphs = []
    for para in tree.findall('.//w:p', NS):
        text = ''.join(t.text or '' for t in para.findall('.//w:t', NS))
        if text.strip():
            paragraphs.append(text)
    target = OUT / 'local_sources' / (p.stem + '.txt')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('\n'.join(paragraphs), encoding='utf-8')
    inventory.append({'source_path': str(p), 'bytes': p.stat().st_size,
                      'source_sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                      'extracted_path': target.relative_to(ROOT).as_posix(),
                      'paragraphs': len(paragraphs),
                      'tracked_insertions': len(tree.findall('.//w:ins', NS)),
                      'tracked_deletions': len(tree.findall('.//w:del', NS)),
                      'extraction_policy': 'w:t in document order; table cells included; deleted w:delText excluded'} )
(OUT / 'local_inventory.json').write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(inventory, ensure_ascii=False, indent=2))
