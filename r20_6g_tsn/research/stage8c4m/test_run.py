from io import StringIO
import unittest,sys,subprocess,json
from .common import *
def main():
    if '--module' in sys.argv:
        module=sys.argv[sys.argv.index('--module')+1];stream=StringIO();suite=unittest.defaultTestLoader.loadTestsFromName(module)
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
        print('4M_TEST_RESULT '+json.dumps(dict(module=module,tests=result.testsRun,passed=result.wasSuccessful(),
            failures=len(result.failures),errors=len(result.errors),log=stream.getvalue())))
        return
    prior=read(PRE/'tests.json');mods=prior['modules']+['r20_6g_tsn.research.stage8c4m.test_validation'];rows=[]
    for module in mods:
        p=subprocess.run([sys.executable,'-m',__package__+'.test_run','--module',module],capture_output=True,text=True)
        tagged=[v for v in p.stdout.splitlines() if v.startswith('4M_TEST_RESULT ')]
        if not tagged:raise RuntimeError(p.stderr or p.stdout)
        r=json.loads(tagged[-1][15:]);rows.append(r);print(module,r['tests'],r['passed'],flush=True)
    write('tests.json',dict(modules=mods,tests=sum(v['tests'] for v in rows),new_tests=rows[-1]['tests'],
        passed=all(v['passed'] for v in rows),errors=sum(v['errors'] for v in rows),failures=sum(v['failures'] for v in rows),
        module_results=rows,total_inventory=prior['total_inventory']+rows[-1]['tests'],full_inventory_fresh_executed=False,
        policy_optimizer_steps=0,isolated_modules=True))
    if not all(v['passed'] for v in rows):raise SystemExit(2)
if __name__=='__main__': main()
