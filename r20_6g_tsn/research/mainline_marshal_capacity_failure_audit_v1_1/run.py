import hashlib
import marshal
import sys
from pathlib import Path
from time import monotonic
from unittest.mock import patch
from .common import ROOT,OLD,STOPPED,OUT,PLAN,PROTO,read,sha,values
from ..mainline_marshal_capacity_preflight_v1 import common as io,loader


def main():
    if OUT.exists():raise FileExistsError('one independent malformed-output audit only')
    cfg=read(PLAN);end=monotonic()+cfg['primary_seconds']
    with patch.object(io,'OUT',OUT),patch.object(io,'PLAN',PLAN):
        entry_old=read(STOPPED/'entry.json');io.verify(entry_old,end)
        assert set(p.name for p in STOPPED.iterdir())=={'entry.json','failure.json'}
        assert read(STOPPED/'failure.json')==dict(error="ValueError('bad marshal data (unnormalized long data)')",no_retry=True)
        assert read(OLD/'failure.json')['error']=="AssertionError('long_integers')"
        assert read(OLD/'build.json')['passed'] and not (OLD/'primary.json').exists()
        files=[*STOPPED.iterdir(),PLAN,PROTO,*Path(__file__).parent.glob('*.py')]
        entry=dict(bindings={**entry_old['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
            external=entry_old['external'],audit='MALFORMED_FAILED_INTEGER_BYTES_ONLY',performance_measurements=0)
        io.write('entry.json',entry)
        try:
            with patch.object(loader,'OUT',OLD):native=loader.load()
            rows=[]
            for i,(name,value) in enumerate(values()):
                io.check(end);bodies=[marshal.dumps(value,2),native.reference(value),native.candidate(value)]
                assert all(len(b)<=cfg['per_encoded_object_bytes'] for b in bodies)
                records={kind:dict(bytes_hex=body.hex(),length=len(body),sha256=hashlib.sha256(body).hexdigest())
                    for kind,body in zip(['builtin','reference','candidate'],bodies)}
                io.write(f'raw_case_{i}.json',dict(name=name,input_repr=repr(value),records=records))
                for kind,body in zip(['builtin','reference','candidate'],bodies):
                    try:records[kind]['decoder']=dict(status='PASS',decoded_repr=repr(marshal.loads(body)))
                    except (ValueError,TypeError,EOFError) as error:
                        records[kind]['decoder']=dict(status='REJECT',error_class=type(error).__name__,error_message=str(error))
                first=next((j for j,(a,b) in enumerate(zip(bodies[0],bodies[2])) if a!=b),
                    min(len(bodies[0]),len(bodies[2])) if len(bodies[0])!=len(bodies[2]) else None)
                rows.append(dict(name=name,input_repr=repr(value),records=records,
                    reference_equals_candidate=bodies[1]==bodies[2],builtin_equals_candidate=bodies[0]==bodies[2],first_difference=first))
            assert not rows[0]['builtin_equals_candidate']
            io.write('primary.json',dict(rows=rows,native_serializer_diagnostic_calls=10,builtin_diagnostic_calls=5,
                original_failed_case_reproduced=True,Python=sys.version,
                int_info=dict(bits_per_digit=sys.int_info.bits_per_digit,sizeof_digit=sys.int_info.sizeof_digit),
                original_failure_audit_native_calls_before_stop=2,performance_measurements=0,compiler_attempts=0,
                research_solver_calls=0,training_updates=0))
            io.verify(entry,end);io.seal(entry,'primary_manifest.json')
            print(dict(integer_bytes_recorded=True,mismatches=sum(not r['builtin_equals_candidate'] for r in rows),
                native_decoder_rejections=sum(v['decoder']['status']=='REJECT' for r in rows for k,v in r['records'].items() if k!='builtin'),
                reference_candidate_equal=all(r['reference_equals_candidate'] for r in rows)),flush=True)
        except BaseException as error:
            io.write('failure.json',dict(error=repr(error),no_retry=True));raise


if __name__=='__main__':main()
