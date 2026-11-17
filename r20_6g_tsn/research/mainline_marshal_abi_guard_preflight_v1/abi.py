import ctypes
import sys
import types

KEYS=('compiler_pointer_bytes','header_pointer_bytes','ssize_bytes','compiler_long_bytes','header_long_bytes',
      'digit_bytes','long_shift','object_bytes','varobject_bytes','long_digit_offset','float_bytes','complex_bytes',
      'list_bytes','dict_bytes','set_bytes','tuple_item_offset','code_bytes')


def expected():
    pointer=ctypes.sizeof(ctypes.c_void_p);long=ctypes.sizeof(ctypes.c_long)
    return (pointer,pointer,ctypes.sizeof(ctypes.c_ssize_t),long,long,sys.int_info.sizeof_digit,sys.int_info.bits_per_digit,
        object.__basicsize__,tuple.__basicsize__,int.__basicsize__-sys.int_info.sizeof_digit,
        float.__basicsize__,complex.__basicsize__,list.__basicsize__,dict.__basicsize__,set.__basicsize__,
        tuple.__basicsize__,types.CodeType.__basicsize__)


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
