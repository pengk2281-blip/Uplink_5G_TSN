import hashlib
import marshal
import sys
from pathlib import Path
from time import monotonic
from unittest.mock import patch
from .common import ROOT,OLD,OUT,PLAN,PROTO,read,sha,values
from ..mainline_marshal_capacity_preflight_v1 import common as io,loader


def main():
    if OUT.exists():raise FileExistsError('one failure audit only')
    end=monotonic()+read(PLAN)['primary_seconds']
    with patch.object(io,'OUT',OUT),patch.object(io,'PLAN',PLAN):
        parent=read(OLD/'build_manifest.json');io.verify(parent,end)
        assert read(OLD/'failure.json')==dict(phase='primary',error="AssertionError('long_integers')",no_retry=True)
        assert read(OLD/'build.json')['passed'] and not (OLD/'primary.json').exists()
        assert not (OLD/'overflow_control.json').exists()
        files=[*OLD.iterdir(),PLAN,PROTO,*Path(__file__).parent.glob('*.py')]
        entry=dict(bindings={**parent['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
            external=parent['external'],audit='FINITE_FAILED_INTEGER_BYTES_ONLY',performance_measurements=0)
        io.write('entry.json',entry)
        try:
            with patch.object(loader,'OUT',OLD):native=loader.load()
            rows=[]
            for name,value in values():
                io.check(end);bodies=[marshal.dumps(value,2),native.reference(value),native.candidate(value)]
                assert all(len(b)<=512 for b in bodies)
                records={kind:dict(bytes_hex=body.hex(),length=len(body),sha256=hashlib.sha256(body).hexdigest(),
                    decoded_repr=repr(marshal.loads(body))) for kind,body in zip(['builtin','reference','candidate'],bodies)}
                def first(a,b):
                    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)) if len(a)!=len(b) else None)
                rows.append(dict(name=name,input_repr=repr(value),records=records,
                    reference_equals_candidate=bodies[1]==bodies[2],builtin_equals_candidate=bodies[0]==bodies[2],
                    first_difference=first(bodies[0],bodies[2])))
            assert any(not r['builtin_equals_candidate'] for r in rows)
            io.write('primary.json',dict(rows=rows,native_serializer_diagnostic_calls=10,builtin_diagnostic_calls=5,
                original_failed_case_reproduced=not rows[0]['builtin_equals_candidate'],
                Python=sys.version,int_info=dict(bits_per_digit=sys.int_info.bits_per_digit,sizeof_digit=sys.int_info.sizeof_digit),
                performance_measurements=0,compiler_attempts=0,research_solver_calls=0,training_updates=0))
            io.verify(entry,end);io.seal(entry,'primary_manifest.json')
            print(dict(integer_counterexample_recorded=True,mismatch_cases=sum(not r['builtin_equals_candidate'] for r in rows),
                reference_candidate_equal=all(r['reference_equals_candidate'] for r in rows),performance_measurements=0),flush=True)
        except BaseException as error:
            io.write('failure.json',dict(error=repr(error),no_retry=True));raise


if __name__=='__main__':main()
