"""Ordinary unittest discovery, plus successor research tests; receipts read-only."""
from io import StringIO
import unittest
from .common import ROOT,write
def main():
    suites=[unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test*.py'),
            unittest.defaultTestLoader.loadTestsFromNames([
                'r20_6g_tsn.research.stage8c_guidance.test_contract',
                'r20_6g_tsn.research.stage8c3c.test_structured',
                'r20_6g_tsn.research.stage8c4.test_training'])]
    stream=StringIO();r=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.TestSuite(suites))
    write('regression_tests.json',dict(tests=r.testsRun,passed=r.wasSuccessful(),errors=len(r.errors),failures=len(r.failures),
        log=stream.getvalue(),ordinary_discovery=True,new_tests=24,temporary_historical_training_smokes=True,
        historical_real_training_rerun=False))
    print('Fresh tests:',r.testsRun,'passed:',r.wasSuccessful(),flush=True)
    if not r.wasSuccessful():print(stream.getvalue());raise SystemExit(2)
if __name__=='__main__':main()
