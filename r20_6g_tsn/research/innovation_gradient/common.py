from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import math

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO/'r20_6g_tsn'
OUT = ROOT/'artifacts/innovation_gradient_audit'
CONFIG = ROOT/'configs/innovation_gradient_audit.json'
PROTOCOL = ROOT/'docs/INNOVATION_GRADIENT_AUDIT_PROTOCOL.md'
E2 = ROOT/'artifacts/innovation_symmetry_audit'


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def write(name, obj):
    p=OUT/name
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists(): raise FileExistsError(p)
    p.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def freeze():
    e=read(E2/'evidence_manifest.json')
    b={**e['files'], **e['source_and_input_bindings']}
    assert not [p for p,h in b.items() if sha(REPO/p)!=h], 'E2 inputs changed'
    paths=list(Path(__file__).parent.glob('*.py'))+[CONFIG, PROTOCOL,
        E2/'evidence_manifest.json', ROOT/'docs/EXPERIMENT_E2_FINDINGS_AND_E3_PLAN.md']
    paths+=list((ROOT/'artifacts/innovation_gradient_audit_attempt1_failed').glob('*'))
    b.update({p.relative_to(REPO).as_posix():sha(p) for p in paths})
    write('entry.json', dict(config=read(CONFIG), bindings=b, utc=datetime.now(timezone.utc).isoformat(),
          frozen_before_numerical_calculation=True, policy_updates=0, environment_steps=0, held_out_reads=0, G8=False))


def integrity():
    return [p for p,h in read(OUT/'entry.json')['bindings'].items() if sha(REPO/p)!=h]


def flatgrad(loss, params, torch, retain_graph=False):
    grads=torch.autograd.grad(loss, params, retain_graph=retain_graph)
    assert all(torch.isfinite(g).all() for g in grads)
    return torch.cat([g.detach().reshape(-1) for g in grads])


def cosine(a, b):
    den=float(a.norm())*float(b.norm())
    return float(a.dot(b))/den if den else None


def sign(value, tol):
    assert math.isfinite(value)
    return 'positive' if value>tol else 'negative' if value<-tol else 'near_zero'


def memory_hash(learner, torch):
    h=sha256()
    def visit(obj):
        h.update(type(obj).__name__.encode())
        if isinstance(obj,torch.Tensor):
            h.update(str((obj.dtype,tuple(obj.shape))).encode());h.update(obj.detach().cpu().numpy().tobytes())
        elif isinstance(obj,dict):
            for k in sorted(obj,key=lambda x:repr(x)):visit(k);visit(obj[k])
        elif isinstance(obj,(list,tuple)):
            for x in obj:visit(x)
        else:h.update(repr(obj).encode())
    visit([learner.policy.state_dict(),learner.value.state_dict(),learner.opt.state_dict(),
           learner.vopt.state_dict(),learner.rng.get_state(),learner.action_rng.get_state(),
           learner.optimizer_steps,learner.teacher_exposures])
    return h.hexdigest()


def load_roots(c):
    roots=[]; choices=[]
    for sid in c['train_configs']:
        q=read(E2/f"configs/{sid.split('/')[-1]}.json")
        roots.extend(q['roots']); choices.extend(q['policy_choices'])
    assert len(roots)==c['expected_roots'] and len({r['root'] for r in roots})==len(roots)
    return roots, {(q['root'],q['variant'],q['seed']):q for q in choices if q['checkpoint']==c['checkpoint']}


def aggregate(rows, c):
    from collections import Counter
    wrong=[r for r in rows if r['selected']!=r['target']]
    return dict(states=len(rows), errors=len(wrong), correct_controls=len(rows)-len(wrong),
        global_direction_counts=dict(Counter(sign(r['global_direction'],c['direction_zero_tolerance']) for r in wrong)),
        self_direction_counts=dict(Counter(sign(r['self_direction'],c['direction_zero_tolerance']) for r in wrong)),
        own_global_cosine_counts=dict(Counter(sign(r['own_global_cosine'],c['direction_zero_tolerance']) for r in wrong if r['own_global_cosine'] is not None)),
        configuration_direction_counts={sid:dict(Counter(sign(r['configuration_directions'][sid],c['direction_zero_tolerance']) for r in wrong)) for sid in c['train_configs']},
        global_direction_range=[min(r['global_direction'] for r in wrong),max(r['global_direction'] for r in wrong)],
        self_direction_range=[min(r['self_direction'] for r in wrong),max(r['self_direction'] for r in wrong)],
        margin_range=[min(r['margin'] for r in wrong),max(r['margin'] for r in wrong)],
        own_global_cosine_range=[min(r['own_global_cosine'] for r in wrong),max(r['own_global_cosine'] for r in wrong)])
