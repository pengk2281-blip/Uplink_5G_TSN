import sys
from .common import freeze,write,integrity
from .gating import core_audit
from . import census,pairs,analyze,report

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='freeze':freeze()
    elif mode=='core':
        assert not integrity();r=core_audit();write('core_C1.json',r);print(r,flush=True)
    elif mode=='census':census.main()
    elif mode=='pairs':pairs.main()
    elif mode=='analyze':analyze.main()
    elif mode=='report':report.main()
    else:raise ValueError(mode)
