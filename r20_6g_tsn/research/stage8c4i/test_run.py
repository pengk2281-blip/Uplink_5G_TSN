from io import StringIO
import unittest
from .common import *

def main():
    prior=read(PRE/'tests.json');modules=prior['modules']+['r20_6g_tsn.research.stage8c4i.test_validation']
    suite=unittest.defaultTestLoader.loadTestsFromNames(modules);stream=StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    new=unittest.defaultTestLoader.loadTestsFromName(modules[-1]).countTestCases()
    write('tests.json',dict(modules=modules,tests=result.testsRun,new_tests=new,passed=result.wasSuccessful(),
        failures=len(result.failures),errors=len(result.errors),log=stream.getvalue(),policy_optimizer_steps=0,
        total_inventory=prior['total_inventory']+new,full_inventory_fresh_executed=False))
    print('4I fresh tests',result.testsRun,'new',new,'pass',result.wasSuccessful(),flush=True)
    if not result.wasSuccessful():print(stream.getvalue());raise SystemExit(2)

if __name__=='__main__':main()
