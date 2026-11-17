"""Synthetic process for I/O and hard-stop checks; never loads a model or SciPy."""
import json
from pathlib import Path
import sys
from time import monotonic,sleep
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder
from .transport import AppendOnlySink


def main(mode,out):
    sink=AppendOnlySink('synthetic',out);r=Recorder(sink);counts=dict(solver_calls=0,synthetic_calls=0)
    try:
        r.external_phase('preparation',counts)
        if mode=='error':raise RuntimeError('intentional synthetic child error, no solver')
        if mode=='corrupt':
            sink.states.write(b'{invalid complete status}\n');sink.states.flush()
            while True:sleep(1)
        counts['solver_calls']=1;r.external_phase('solver',counts)
        parent=r.begin('solver');r.state();backend=r.begin('slsqp_backend',dict(synthetic_only=True,no_compiled_call=True))
        if mode=='blocked':
            # Incomplete inactive record cannot replace the previous valid active clock.
            inactive=dict(phase='certificate',stack=[],solver_active=False,solver_since=r.solver_since,
                counts=counts,counts_complete=False,last_sequence=r.sequence+1)
            raw=json.dumps(dict(state_sequence=sink.state_sequence+1,state=inactive),separators=(',',':')).encode()
            sink.states.write(raw[:-10]);sink.states.flush()
            while True:sleep(1)
        if mode!='normal':raise ValueError('unregistered synthetic fixture')
        counts['synthetic_calls']=1;r.end(backend);r.end(parent);r.external_phase('complete',counts)
    finally:sink.close()


if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]))
