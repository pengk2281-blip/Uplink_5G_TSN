"""Archive public primary documents and retrieval failures; no model execution."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request

PACKAGE = Path(__file__).resolve().parents[2]
OUT = PACKAGE / 'artifacts' / 'stage8c2'


def retrieve(job):
    sid, url = job
    row = dict(id=sid, url=url, accessed_utc=datetime.now(timezone.utc).isoformat())
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=25) as response:
            data = response.read()
            row.update(final_url=response.url, content_type=response.headers.get('Content-Type', ''))
        kind = 'pdf' if data.startswith(b'%PDF') else 'json' if 'json' in row['content_type'] else 'html'
        path = OUT / 'sources' / f'{sid}.{kind}'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        row.update(path=path.relative_to(PACKAGE.parent).as_posix(), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), retrieved=True)
        if kind == 'pdf':
            from pypdf import PdfReader
            pdf = PdfReader(path)
            row['pages'] = len(pdf.pages)
            path.with_suffix('.txt').write_text('\n'.join(f'\n=== PDF page {i+1} ===\n'+(p.extract_text() or '') for i,p in enumerate(pdf.pages)), encoding='utf-8')
    except Exception as exc:
        row.update(retrieved=False, error=str(exc))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jobs', help='JSON list [[source-id, public-url], ...]')
    args = ap.parse_args()
    jobs = json.loads(Path(args.jobs).read_text(encoding='utf-8'))
    rows = list(ThreadPoolExecutor(max_workers=4).map(retrieve, jobs))
    log = OUT / 'retrieval_log.json'
    previous = json.loads(log.read_text(encoding='utf-8')) if log.exists() else []
    log.write_text(json.dumps(previous+rows, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    for row in rows:
        print(row['id'], row['retrieved'], row.get('pages', ''), row.get('error', ''))


if __name__ == '__main__':
    main()
