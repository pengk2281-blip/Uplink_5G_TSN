"""Bounded public primary-source retrieval; archive failures, never train."""
import hashlib
import json
from pathlib import Path
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/stage8c_contract/sources'
JOBS=(
 ('N18_availability.pdf','https://i.cs.hku.hk/~cwu/papers/wdeng-icdcs13.pdf'),
 ('N19_configured_grant.pdf','https://opendl.ifip-tc6.org/db/conf/wons2023/wons2023/1570866083.pdf'),
 ('choi_figshare.json','https://api.figshare.com/v2/articles/22091639'),
 ('choi_openalex.json','https://api.openalex.org/works/https://doi.org/10.1109/TWC.2022.3215664'),
 ('yang_openalex.json','https://api.openalex.org/works/https://doi.org/10.1109/TNET.2023.3264583'),
 ('yang_current_path.html','https://uwaterloo.ca/scholar/sites/ca.scholar/files/sshen/files/yang2023burst.pdf'),
)

def fetch(job):
 name,url=job;r=dict(name=name,url=url,success=False)
 try:
  req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 (Academic source verification)'})
  with urllib.request.urlopen(req,timeout=25) as response:
   data=response.read();r.update(final_url=response.url,content_type=response.headers.get('Content-Type'))
  path=OUT/name;path.write_bytes(data);r.update(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),success=True)
  if data.startswith(b'%PDF'):
   pdf=PdfReader(path);r['pages']=len(pdf.pages)
   path.with_suffix('.txt').write_text('\n'.join(f'\n=== PDF page {i+1} ===\n'+(p.extract_text() or '') for i,p in enumerate(pdf.pages)),encoding='utf-8')
  elif name.endswith('.pdf'):r['success']=False;r['error']='expected PDF, received other content'
 except Exception as e:r['error']=str(e)
 return r

if __name__=='__main__':
 OUT.mkdir(parents=True,exist_ok=True)
 rows=list(ThreadPoolExecutor(max_workers=6).map(fetch,JOBS))
 history=OUT.parent/'retrieval_attempts.json'
 past=json.loads(history.read_text(encoding='utf-8')) if history.exists() else []
 old=OUT.parent/'retrieval.json'
 if not past and old.exists():past.append(json.loads(old.read_text(encoding='utf-8')))
 past.append(rows);history.write_text(json.dumps(past,indent=2)+'\n',encoding='utf-8')
 (OUT.parent/'retrieval.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')
 for r in rows:print(json.dumps(r))
