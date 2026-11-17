import sys
from unittest.mock import patch
from .common import PREP,RUN
from . import bridge
from ..mainline_native_guidance_adapter_v1 import runtime as prior
from ..mainline_native_guidance_adapter_v1 import bridge as admission_source
if __name__=='__main__':
    with patch.object(prior,'PREP',PREP),patch.object(prior,'RUN',RUN),patch.object(prior,'bridge',bridge),\
         patch.object(admission_source,'PREP',PREP),patch.object(admission_source,'RUN',RUN):
        # entry originally calls bridge.admission; use the original admission with new paths.
        with patch.object(bridge,'admission',admission_source.admission,create=True):
            if len(sys.argv)==2 and sys.argv[1]=='review':prior.review_main()
            else:prior.cell_main(sys.argv[1])
