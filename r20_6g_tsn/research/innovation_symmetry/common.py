from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO/'r20_6g_tsn'
OUT = ROOT/'artifacts/innovation_symmetry_audit'
CONFIG = ROOT/'configs/innovation_symmetry_audit.json'
PROTOCOL = ROOT/'docs/INNOVATION_SYMMETRY_AUDIT_PROTOCOL.md'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def encode(obj):
    if isinstance(obj,F):return str(obj)
    if isinstance(obj,dict):return {str(k):encode(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [encode(v) for v in obj]
    return obj


def canonical(obj):
    return json.dumps(encode(obj),ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')


def write(name, obj):
    p=OUT/name
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(p)
    p.write_text(json.dumps(encode(obj),ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def greedy(indices, actions, deadlines):
    return min(indices,key=lambda j:(deadlines.get(actions[j],10**30),actions[j]))


def classify(target, peers, g, X, U):
    regrets={j:g[target]-g[j] for j in peers}
    assert all(v>=0 for v in regrets.values())
    identical=all(X[j]==X[target] and U[j]==U[target] for j in peers)
    positive=any(v>0 for v in regrets.values())
    return dict(category='positive_scalar_regret' if positive else 'identical_X_U' if identical else 'scalar_tie_different_X_U',
                positive_regret=positive,max_regret=max(regrets.values()),regrets=regrets,
                high_regret=any(v>F(1,20) for v in regrets.values()))


def freeze():
    c=read(CONFIG)
    e1=read(ROOT/'artifacts/innovation_readiness_diagnostic/evidence_manifest.json')
    bindings={**e1['files'],**e1['source_and_input_bindings']}
    assert not [p for p,h in bindings.items() if sha(REPO/p)!=h], 'E1 seal changed'
    paths=list(Path(__file__).parent.glob('*.py'))+[CONFIG,PROTOCOL,REPO/c['development_traces']]
    paths += list((ROOT/'model').glob('*.py'))+list((ROOT/'structured_rl').glob('*.py'))
    paths += [ROOT/'research/stage8c4n/runtime.py',ROOT/'research/stage8c4n/common.py',
              ROOT/'research/stage8c4h/runtime.py',ROOT/'research/stage8c4j/runtime.py',
              ROOT/'research/stage8c4g/exact.py']
    for sid in c['train_configs']:
        name=sid.split('/')[-1]
        paths += [ROOT/f'artifacts/stage8c4n/teacher/{name}.json',ROOT/f'artifacts/stage8c4h/rules/{name}_B4.json']
    bindings.update({p.relative_to(REPO).as_posix():sha(p) for p in paths})
    write('entry.json',dict(config=c,utc=datetime.now(timezone.utc).isoformat(),bindings=bindings,
          frozen_before_replay_and_structural_labels=True,policy_updates=0,held_out_reads=0,G8=False))


def integrity():
    return [p for p,h in read(OUT/'entry.json')['bindings'].items() if sha(REPO/p)!=h]
