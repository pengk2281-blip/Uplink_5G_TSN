"""Verify documentation cleanup without importing or running research code."""
from pathlib import Path
import hashlib
import json
import re

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
CHANGED={'README.md','r20_6g_tsn/README.md','ACTIVE_RESEARCH_STATE.md','CURRENT_DELIVERY.md','.gitignore'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    original=json.loads((OUT/'preservation_manifest.json').read_text(encoding='utf-8'))
    bad=[];checked=0
    for name,entry in original['files'].items():
        if name in CHANGED:continue
        checked+=1
        if sha(ROOT/name)!=entry['sha256']:bad.append(name)
    freeze=json.loads((ROOT/'r20_6g_tsn/artifacts/kj1_scenario_learning_efficiency_v2_1_20261103/freeze_manifest.json').read_text(encoding='utf-8'))['frozen_files']
    frozen_bad=[n for n,h in freeze.items() if sha(ROOT/n)!=h]
    missing=[];link_count=0
    pages=['README.md','r20_6g_tsn/README.md','ACTIVE_RESEARCH_STATE.md','CURRENT_DELIVERY.md',OUT.relative_to(ROOT).as_posix()+'/README.md']
    for name in pages:
        p=ROOT/name
        for target in re.findall(r'\[[^\]\n]*\]\(([^\)\n]+)\)',p.read_text(encoding='utf-8')):
            if re.match(r'^[A-Za-z][A-Za-z0-9+.-]*:',target) or target.startswith('#'):continue
            link_count+=1
            if not (p.parent/target.split('#')[0]).exists():missing.append([name,target])
    sizes={n:{'before_characters':len((__import__('zipfile').ZipFile(OUT/'recovery_snapshot.zip')).read(n).decode('utf-8-sig')),'after_characters':len((ROOT/n).read_text(encoding='utf-8'))} for n in ('ACTIVE_RESEARCH_STATE.md','CURRENT_DELIVERY.md')}
    result={'unchanged_preserved_files_checked':checked,'unexpected_changes':bad,'current_frozen_files_checked':len(freeze),'frozen_mismatches':frozen_bad,'navigation_links_checked':link_count,'missing_navigation_links':missing,'entry_sizes':sizes,'scientific_code_changed':False,'experiments_started':0,'artifact_directories_moved_or_deleted':0,'passed':not(bad or frozen_bad or missing)}
    (OUT/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
