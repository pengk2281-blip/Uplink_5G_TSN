import ast
import copy
import uuid
import unittest
from pathlib import Path
from r20_6g_tsn.research import kj1_stage_reuse_v1 as S


class StageReuseTests(unittest.TestCase):
    def setUp(self):
        self.test_base=S.OUT/'test_scratch'
        self.root=self.test_base/uuid.uuid4().hex
        self.root.mkdir(parents=True)
        self.asset=self.root/'result.json';self.asset.write_text('original')
        self.contract=dict(fixed=dict(all_generated=11500),tape_sha256='tape',namespace='EVAL/0',
            resource_budget=100,common_policy='registered',rule='strong',endpoint='CQF')
        classes={k:dict(generated=n,timely=n,late=0,undelivered=0)
            for k,n in dict(A0=500,A1=500,B0=250,B1=250,E2=10000).items()}
        self.result=dict(complete=True,role='EVAL/0',tape_sha256='tape',
            evaluation=dict(generated=11500,timely=11500,classes=classes))
    def tearDown(self):
        self.assertTrue(self.root.resolve().is_relative_to(self.test_base.resolve()))
        self.asset.unlink();self.root.rmdir()
    def receipt(self,stage='EVAL_RULE'):
        return S.evaluation_receipt(stage,self.result,self.contract,{'result.json':S.sha(self.asset)},'attempt')

    def test_completed_stage_survives_parent_failure(self):
        # Receipt admission depends on the completed child evidence, not a
        # requirement that every stage of a historical parent had completed.
        v=S.verify_receipt(self.receipt(),self.contract,self.root)
        self.assertTrue(v['complete'])

    def test_partial_and_wrong_denominator_rejected(self):
        for key,value in [('complete',False),('tape_sha256','other')]:
            r=copy.deepcopy(self.result);r[key]=value
            with self.assertRaises(ValueError):S.evaluation_receipt('EVAL_FINAL_RL',r,self.contract,{},'attempt')
        r=copy.deepcopy(self.result);r['evaluation']['generated']=100
        with self.assertRaises(ValueError):S.validate_outcome(r,self.contract)

    def test_changed_physics_information_data_endpoint_or_rule_rejected(self):
        for key in ('resource_budget','common_policy','tape_sha256','endpoint','rule'):
            c=copy.deepcopy(self.contract);c[key]='changed'
            with self.assertRaises(ValueError):S.verify_receipt(self.receipt(),c,self.root)

    def test_file_or_receipt_tampering_rejected(self):
        receipt=self.receipt();self.asset.write_text('tampered')
        with self.assertRaises(ValueError):S.verify_receipt(receipt,root=self.root)
        receipt=self.receipt();receipt['payload']['complete']=False
        with self.assertRaises(ValueError):S.verify_receipt(receipt,root=self.root)

    def test_missing_actor_never_becomes_business_zero_or_job(self):
        value=S.aggregate(self.receipt(),None,self.root)
        self.assertIsNone(value['paired_delta_timely']);self.assertFalse(value['run_authorized'])

    def test_independent_dispatch_only_calls_requested_arm(self):
        for name in S.STAGES:
            called=[]
            S.dispatch_one(name,lambda:called.append('EVAL_RULE'),lambda:called.append('EVAL_FINAL_RL'))
            self.assertEqual(called,[name])
        with self.assertRaises(ValueError):S.dispatch_one('TRAIN',lambda:None,lambda:None)

    def test_cost_ledger_deduplicates_shared_source_attempt(self):
        v=S.aggregate(self.receipt(),self.receipt('EVAL_FINAL_RL'),self.root)
        self.assertEqual(v['unique_source_attempts'],['attempt']);self.assertEqual(v['paired_delta_timely'],0)
        self.assertIsNone(v['formal_contract_PASS'])

    def test_deadline_stage_common_and_unselected_phase_guards(self):
        p=dict(execution=dict(stage='EVAL_FINAL_RL'),budget=dict(stage_cap_seconds=10,common_cap_seconds=5,closeout_reserve_seconds=1))
        S.check_stage_budget({'EVAL_FINAL_RL':9},0,1,p)
        for seconds,now in [({'EVAL_FINAL_RL':10},0),({'integration_data_import_save_closeout':4},0),({},1)]:
            with self.assertRaises(TimeoutError):S.check_stage_budget(seconds,now,1,p)
        with self.assertRaises(ValueError):S.check_stage_budget({'EVAL_RULE':1},0,1,p)

    def test_existing_scientific_function_asts_unchanged(self):
        base=S.ROOT/'r20_6g_tsn/research'
        trees=[ast.parse((base/name).read_text('utf-8')) for name in
            ['standard_nr_kj1_windowless_evaluation_v1.py','kj1_independent_evaluation_v1.py']]
        for name in ('Runner','rollout','save_session','timed','switch','stage','tape'):
            values=[]
            for tree in trees:
                found=[x for x in ast.walk(tree) if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name==name]
                self.assertEqual(len(found),1);values.append(ast.dump(found[0],include_attributes=False))
            self.assertEqual(*values,name)
        calls=[x for x in ast.walk(trees[1]) if isinstance(x,ast.Call)]
        self.assertFalse(any(isinstance(x.func,ast.Attribute) and x.func.attr in ('update_episode','backward','step') for x in calls))


if __name__=='__main__':unittest.main()
