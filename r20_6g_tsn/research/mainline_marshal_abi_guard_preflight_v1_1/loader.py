import types
from unittest.mock import patch
from .common import OUT
from .abi import validate
from ..mainline_marshal_capacity_preflight_v1 import loader as original


def load():
    with patch.object(original,'OUT',OUT):module=original.load()
    validate(module)
    for name in ('abi','reference','candidate'):
        method=getattr(module,name)
        if type(method) is not types.BuiltinFunctionType or method.__self__ is not module:
            raise ValueError('native method identity: '+name)
    return module
