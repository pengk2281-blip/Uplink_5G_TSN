from io import StringIO
import unittest
from .common import *

def main():
    prior=read(PRE/'tests.json');modules=prior['modules']+['r20_6g_tsn.research.stage8c4g.test_structure']
    suite=unittest.defaultTestLoader.loadTestsFromNames(modules);s=StringIO();r=unittest.TextTestRunner(stream=s,verbosity=2).run(suite)
    new=unittest.defaultTestLoader.loadTestsFromName(modules[-1]).countTestCases()
    write('tests.json',dict(modules=modules,tests=r.testsRun,new_tests=new,passed=r.wasSuccessful(),failures=len(r.failures),errors=len(r.errors),
        log=s.getvalue(),policy_optimizer_steps=0,total_inventory=prior['total_inventory']+new,full_inventory_fresh_executed=False))
    print('4G fresh tests',r.testsRun,'new',new,'pass',r.wasSuccessful(),flush=True)
    if not r.wasSuccessful():print(s.getvalue());raise SystemExit(2)

if __name__=='__main__':main()
