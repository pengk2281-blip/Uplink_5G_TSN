import hashlib
import inspect
from ..mainline_marshal_capacity_preflight_v1 import build as original

OLD='static int\\nw_reserve(WFILE *p)'
NEW='static int\\nw_reserve(WFILE *p, Py_ssize_t needed)'


def generate(raw,cfg):
    source=inspect.getsource(original.generate)
    assert source.count(OLD)==1 and source.count(NEW)==0
    corrected=source.replace(OLD,NEW)
    assert corrected.replace(NEW,OLD)==source
    namespace={}
    exec(compile(corrected,__file__,'exec'),namespace)
    result,proof=namespace['generate'](raw,cfg)
    proof['anchor_correction']=dict(old=OLD,new=NEW,occurrences=1,
        original_function_sha256=hashlib.sha256(source.encode()).hexdigest(),
        corrected_function_sha256=hashlib.sha256(corrected.encode()).hexdigest(),
        no_generated_algorithm_change=True)
    return result,proof
