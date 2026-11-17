from io import StringIO
import unittest
import sys, subprocess, json
from .common import *

def main():
    if '--module' in sys.argv:
        name=sys.argv[sys.argv.index('--module')+1];stream=StringIO()
        suite=unittest.defaultTestLoader.loadTestsFromName(name);count=suite.countTestCases()
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
        print('4J_TEST_RESULT '+json.dumps(dict(module=name,inventory=count,tests=result.testsRun,
            passed=result.wasSuccessful(),failures=len(result.failures),errors=len(result.errors),log=stream.getvalue())))
        return
    prior=read(PRE/'tests.json');modules=prior['modules']+['r20_6g_tsn.research.stage8c4j.test_validation']
    results=[]
    for name in modules:
        # Independent modules keep large historical diagnostic tables from
        # accumulating in one process. Assertions/gates remain identical.
        p=subprocess.run([sys.executable,'-m',__package__+'.test_run','--module',name],capture_output=True,text=True)
        tagged=[x for x in p.stdout.splitlines() if x.startswith('4J_TEST_RESULT ')]
        if not tagged:raise RuntimeError(p.stderr or p.stdout)
        r=json.loads(tagged[-1][len('4J_TEST_RESULT '):]);results.append(r)
        print(name,r['tests'],r['passed'],flush=True)
    new=results[-1]['inventory'];passed=all(r['passed'] for r in results);n=sum(r['tests'] for r in results)
    write('tests.json',dict(modules=modules,tests=n,new_tests=new,passed=passed,
        failures=sum(r['failures'] for r in results),errors=sum(r['errors'] for r in results),
        log='\n'.join(r['log'] for r in results),module_results=results,isolated_modules=True,policy_optimizer_steps=0,
        total_inventory=prior['total_inventory']+new,full_inventory_fresh_executed=False))
    print('4J fresh tests',n,'new',new,'pass',passed,flush=True)
    if not passed:raise SystemExit(2)

if __name__=='__main__':main()
