"""Create a local recovery ref using an isolated Git index, never checkout/push."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
REF='refs/heads/codex/project-cleanup-20261103'
TEXT={'.py','.md','.json','.jsonl','.txt','.csv','.yaml','.yml','.toml','.ini','.cfg','.ps1','.bat','.cmd','.sh','.f','.c','.h','.cpp','.tex','.bib'}


def git(*args,env=None,input=None):
    r=subprocess.run(['git',*args],cwd=ROOT,env=env,input=input,capture_output=True)
    if r.returncode:raise RuntimeError(r.stderr.decode('utf-8',errors='replace'))
    return r.stdout


def blob(data):return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def prepare():
    old=json.loads((OUT/'preservation_manifest.json').read_text(encoding='utf-8'))['files']
    names=set(old)|{'.gitattributes'}
    closed_run=ROOT/'r20_6g_tsn/artifacts/kj1_scenario_learning_efficiency_run_v2_1_20261103'
    if (closed_run/'supervisor_final.json').exists():
        names.update(p.relative_to(ROOT).as_posix() for p in closed_run.rglob('*.json'))
    names.update(p.relative_to(ROOT).as_posix() for p in OUT.iterdir() if p.is_file() and p.suffix in TEXT and p.name not in {'git_snapshot_plan.json','git_snapshot_receipt.json'})
    selected={};excluded=[]
    for name in sorted(names):
        p=ROOT/name
        if p.stat().st_size>1024*1024 or (p.suffix.lower() not in TEXT and p.name not in {'.gitattributes','.gitignore'}):
            excluded.append(name);continue
        data=p.read_bytes();selected[name]={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'git_blob':blob(data)}
    index=Path(git('rev-parse','--git-path','index').decode().strip())
    if not index.is_absolute():index=ROOT/index
    prior=subprocess.run(['git','rev-parse','--verify','--quiet',REF],cwd=ROOT,capture_output=True)
    if prior.returncode not in (0,1):raise RuntimeError(prior.stderr.decode())
    plan={'ref':REF,'previous_snapshot':prior.stdout.decode().strip() or None,'base_head':git('rev-parse','HEAD').decode().strip(),'head_ref':git('symbolic-ref','HEAD').decode().strip(),'original_index_sha256':digest(index),'files':selected,'excluded':excluded,'behavior':'Local snapshot only; no checkout, push, experiment or change to original index.'}
    (OUT/'git_snapshot_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'selected_files':len(selected),'selected_bytes':sum(v['bytes'] for v in selected.values()),'excluded_files':len(excluded),'ref':REF}))


def execute():
    plan=json.loads((OUT/'git_snapshot_plan.json').read_text(encoding='utf-8'))
    for name,e in plan['files'].items():
        if digest(ROOT/name)!=e['sha256']:raise ValueError('Changed after preparation: '+name)
    if git('rev-parse','HEAD').decode().strip()!=plan['base_head']:raise ValueError('HEAD changed')
    index_path=(OUT/'snapshot.index').resolve()
    index_path.relative_to(OUT.resolve())
    if index_path.exists():raise FileExistsError(index_path)
    env=os.environ.copy();env['GIT_INDEX_FILE']=str(index_path)
    git('read-tree',plan['base_head'],env=env)
    names=sorted(plan['files'])+[ (OUT/'git_snapshot_plan.json').relative_to(ROOT).as_posix() ]
    pathfile=OUT/'git_paths.nul';pathfile.write_bytes(b'\0'.join(n.encode('utf-8') for n in names)+b'\0')
    git('add','-f','--pathspec-from-file='+str(pathfile),'--pathspec-file-nul',env=env)
    staged={}
    for item in git('ls-files','--stage','-z',env=env).split(b'\0'):
        if not item:continue
        meta,name=item.split(b'\t',1);staged[name.decode('utf-8')]=meta.split()[1].decode()
    mismatch=[n for n,e in plan['files'].items() if staged.get(n)!=e['git_blob']]
    if mismatch:raise ValueError('Git transformed bytes: '+repr(mismatch))
    tree=git('write-tree',env=env).decode().strip()
    message=b'Preserve research workspace and clarify current project navigation\n\nLocal recovery snapshot of existing scientific files; no new algorithm or experimental claim.\n'
    commit=git('commit-tree',tree,'-p',plan['previous_snapshot'] or plan['base_head'],env=env,input=message).decode().strip()
    git('update-ref','-m','authorized project organization recovery snapshot',REF,commit,plan['previous_snapshot'] or '0'*40)
    original=Path(git('rev-parse','--git-path','index').decode().strip())
    if not original.is_absolute():original=ROOT/original
    unchanged=git('rev-parse','HEAD').decode().strip()==plan['base_head'] and git('symbolic-ref','HEAD').decode().strip()==plan['head_ref'] and digest(original)==plan['original_index_sha256']
    receipt={'ref':REF,'commit':commit,'tree':tree,'files_verified_exact_bytes':len(plan['files']),'source_bytes':sum(e['bytes'] for e in plan['files'].values()),'original_HEAD_branch_and_index_unchanged':unchanged,'remote_push':False}
    (OUT/'git_snapshot_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    index_path.unlink();pathfile.unlink()
    print(json.dumps(receipt))
    if not unchanged:raise ValueError('Unexpected original Git state change')


if __name__=='__main__':
    if sys.argv[1:] == ['prepare']:prepare()
    elif sys.argv[1:] == ['execute']:execute()
    else:raise SystemExit('Use prepare or execute')
