import subprocess
from contextlib import ExitStack
from unittest.mock import patch
from .common import OUT,CLOSED,PLAN,PROTO,settings
from .abi import expected,validate
from .build import build
from .loader import load
from ..mainline_marshal_abi_guard_preflight_v1 import run as inherited,guard_controls


def main():
    with ExitStack() as stack:
        for name,value in [('OUT',OUT),('PARENT',CLOSED),('PLAN',PLAN),('PROTO',PROTO),('settings',settings),
                           ('__file__',__file__),('build',build),('load',load),('validate',validate)]:
            stack.enter_context(patch.object(inherited,name,value))
        stack.enter_context(patch.object(guard_controls,'expected',expected))
        stack.enter_context(patch.object(guard_controls,'validate',validate))
        real_run=subprocess.run
        def child(args,*a,**kw):
            revised=list(args);old='r20_6g_tsn.research.mainline_marshal_abi_guard_preflight_v1.hook_probe'
            if old in revised:revised[revised.index(old)]='r20_6g_tsn.research.mainline_marshal_abi_guard_preflight_v1_1.hook_probe'
            return real_run(revised,*a,**kw)
        stack.enter_context(patch.object(subprocess,'run',child))
        inherited.main()


if __name__=='__main__':main()
