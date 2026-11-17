from ..mainline_marshal_abi_guard_preflight_v1.abi import KEYS,expected as previous


def expected():
    values=list(previous());values[KEYS.index('long_digit_offset')]=int.__basicsize__
    return tuple(values)


def validate(module):
    getter=getattr(module,'abi',None)
    if not callable(getter):raise ValueError('missing native ABI signature')
    actual=getter();wanted=expected()
    if type(actual) is not tuple or len(actual)!=len(KEYS) or any(type(v) is not int for v in actual):
        raise ValueError('native ABI signature shape/type')
    if actual!=wanted:
        differences=[key for key,a,b in zip(KEYS,actual,wanted) if a!=b]
        raise ValueError('native ABI differs from runtime: '+','.join(differences))
    return dict(zip(KEYS,actual))
