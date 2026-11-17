"""Only explicitly selected no-training tests; never discover training smokes."""
import unittest
from io import StringIO
from .common import *

def main():
    previous=read(PRE/'tests.json');modules=previous['modules']+['r20_6g_tsn.research.stage8c4e.test_causal']
    suite=unittest.defaultTestLoader.loadTestsFromNames(modules);stream=StringIO()
    r=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    write('tests.json',dict(modules=modules,tests=r.testsRun,new_tests=22,passed=r.wasSuccessful(),
        errors=len(r.errors),failures=len(r.failures),log=stream.getvalue(),policy_optimizer_steps=0,
        full_historical_suite_executed=False,historical_receipt_tests=693,
        total_inventory_after_4D_and_4E=693+20+22))
    print('Fresh no-training tests:',r.testsRun,'pass',r.wasSuccessful(),flush=True)
    if not r.wasSuccessful():print(stream.getvalue());raise SystemExit(2)

if __name__=='__main__':main()
