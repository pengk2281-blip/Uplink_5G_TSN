from pathlib import Path
from ..mainline_behavior_repair_timed_trial_v1.common import ROOT, BASE, read, sha, write_at, save_at
from time import monotonic
import hashlib

PLAN=BASE/'configs/mainline_slsqp_backend_audit_v1.json'
PROTO=BASE/'docs/MAINLINE_SLSQP_BACKEND_AUDIT_V1_PROTOCOL.md'
OUT=BASE/'artifacts/mainline_slsqp_backend_audit_v1'


def verify_until(entry,end):
    for p,h in entry['bindings'].items():
        if monotonic()>=end:raise TimeoutError('audit verification budget; no retry')
        if not (ROOT/p).is_file() or sha(ROOT/p)!=h:raise AssertionError('changed frozen file: '+p)
    for p,h in entry['external'].items():
        if monotonic()>=end:raise TimeoutError('audit external verification budget; no retry')
        if not Path(p).is_file() or sha(Path(p))!=h:raise AssertionError('changed external file: '+p)


def freeze(end):
    if OUT.exists():raise FileExistsError('one registration only; preserve previous result')
    cfg=read(PLAN);parent_path=ROOT/cfg['parent_manifest'];parent=read(parent_path)
    verify_until(parent,end)
    files=[PLAN,PROTO,parent_path,*sorted(Path(__file__).parent.glob('*.py'))]
    external=dict(parent['external'])
    # Runtime files used by this diagnostic are bound in addition to the parent.
    import scipy.optimize._slsqp as native
    import scipy.linalg._fblas as blas
    import scipy.optimize._slsqp_py as driver
    for module in (native,blas,driver):external[str(Path(module.__file__).resolve())]=sha(Path(module.__file__))
    for p in Path(native.__file__).parents[2].glob('scipy.libs/*.dll'):external[str(p.resolve())]=sha(p)
    entry=dict(bindings={**parent['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
               external=external,parent_count=len(parent['bindings']),stage=cfg['stage'])
    write_at(OUT,'entry.json',entry);return cfg,entry


def digest_array(a):
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes(order='C')).hexdigest()


def seal(entry):
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    write_at(OUT,'delivery_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))
