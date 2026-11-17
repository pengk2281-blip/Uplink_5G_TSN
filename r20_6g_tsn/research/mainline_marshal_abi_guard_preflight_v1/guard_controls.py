from types import SimpleNamespace
from .abi import KEYS,expected,validate


def main():
    writer_calls=[]
    def writer(*args):writer_calls.append(args);raise AssertionError('writer must not run in ABI controls')
    signature=expected();cases=[('valid',signature,None)]
    for i,key in enumerate(KEYS):
        changed=list(signature);changed[i]+=1;cases.append((key,tuple(changed),ValueError))
    cases.extend([('list',list(signature),ValueError),('bool',(True,*signature[1:]),ValueError),
                  ('float',(float(signature[0]),*signature[1:]),ValueError)])
    rows=[]
    for name,value,error in cases:
        module=SimpleNamespace(abi=lambda:value,reference=writer,candidate=writer)
        try:
            actual=validate(module);assert error is None
            rows.append(dict(name=name,status='PASS',signature=actual))
        except ValueError as exc:
            assert error is ValueError;rows.append(dict(name=name,status='REJECT',error_class=type(exc).__name__))
    try:validate(SimpleNamespace(reference=writer,candidate=writer))
    except ValueError:rows.append(dict(name='missing',status='REJECT',error_class='ValueError'))
    else:raise AssertionError('missing ABI accepted')
    def denied():raise RuntimeError('ABI getter denied')
    try:validate(SimpleNamespace(abi=denied,reference=writer,candidate=writer))
    except RuntimeError as error:assert str(error)=='ABI getter denied';rows.append(dict(name='getter_exception',status='REJECT',error_class='RuntimeError'))
    else:raise AssertionError('getter exception swallowed')
    assert len(rows)==23 and not writer_calls
    return dict(passed=True,cases=rows,writer_calls=0)
