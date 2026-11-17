from io import StringIO
import unittest,sys,subprocess,json
from .common import *

def main():
    if '--module' in sys.argv:
        module=sys.argv[sys.argv.index('--module')+1];stream=StringIO();suite=unittest.defaultTestLoader.loadTestsFromName(module)
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
        print('4L_TEST_RESULT '+json.dumps(dict(module=module,inventory=suite.countTestCases(),tests=result.testsRun,
            passed=result.wasSuccessful(),failures=len(result.failures),errors=len(result.errors),log=stream.getvalue())))
        return
    prior=read(PRE/'tests.json');modules=prior['modules']+['r20_6g_tsn.research.stage8c4l.test_validation'];results=[]
    for name in modules:
        p=subprocess.run([sys.executable,'-m',__package__+'.test_run','--module',name],capture_output=True,text=True)
        tagged=[v for v in p.stdout.splitlines() if v.startswith('4L_TEST_RESULT ')]
        if not tagged:raise RuntimeError(p.stderr or p.stdout)
        r=json.loads(tagged[-1][len('4L_TEST_RESULT '):]);results.append(r);print(name,r['tests'],r['passed'],flush=True)
    write('tests.json',dict(modules=modules,tests=sum(r['tests'] for r in results),new_tests=results[-1]['tests'],
        passed=all(r['passed'] for r in results),failures=sum(r['failures'] for r in results),errors=sum(r['errors'] for r in results),
        module_results=results,isolated_modules=True,policy_optimizer_steps=0,total_inventory=prior['total_inventory']+results[-1]['tests'],full_inventory_fresh_executed=False))
    if not all(r['passed'] for r in results):raise SystemExit(2)
if __name__=='__main__':main()
