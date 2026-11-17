from contextlib import contextmanager
from unittest.mock import patch
from .common import PREP,RUN
from ..mainline_native_guidance_adapter_v1 import bridge as prior

@contextmanager
def worker_context(*a,**k):
    with patch.object(prior,'PREP',PREP),patch.object(prior,'RUN',RUN):
        with prior.worker_context(*a,**k) as holder:yield holder
