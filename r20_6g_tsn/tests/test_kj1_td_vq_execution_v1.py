"""Admission/ledger checks, no simulation, training or new source generation."""
import copy
import inspect
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch,Mock
from r20_6g_tsn.research import kj1_td_vq_execution_checks_v1 as C


class ExecutionAdmissionTests(unittest.TestCase):
    def test_role_gate_rejects_EVAL_training_before_any_data_access(self):
        self.assertEqual(C.require_role('TRAIN/0',for_training=True)['namespace'],
            'KJ1_FINE_RL_ONLY_E1_20261030/TRAIN/0')
        with self.assertRaisesRegex(ValueError,'EVAL'):C.require_role('EVAL/0',for_training=True)
        for role in ('TRAIN/2','CONFIRM/0','TRAIN/TECHNICAL'):
            with self.assertRaises(ValueError):C.require_role(role)

    def test_registered_manifests_hashes_namespaces_and_class_counts(self):
        for role,binding in C.DATA_BINDINGS.items():
            path=C.ROOT/binding['folder']/'manifest.json'
            self.assertEqual(C.sha(path),binding['manifest_sha256'])
            self.assertEqual(C.validate_manifest(C.read(path),role),binding)
        altered=C.read(C.ROOT/C.DATA_BINDINGS['TRAIN/0']['folder']/'manifest.json')
        altered['namespace']=C.DATA_BINDINGS['EVAL/0']['namespace']
        with self.assertRaises(ValueError):C.validate_manifest(altered,'TRAIN/0')

    def test_old_balance_never_added_and_hard_cap_stops(self):
        prior=dict(cumulative_charge_lower_seconds=100.,cumulative_conservative_occupancy_seconds=120.,
                   old_E1_spent_upper_seconds=80.,old_E1_authorized_cap_seconds=90.)
        ledger=C.budget_ledger(prior,new_cap_seconds=24000,spent_lower_seconds=5.,spent_upper_seconds=6.)
        self.assertEqual(ledger['new_remaining_seconds'],23994)
        self.assertEqual(ledger['cumulative_conservative_occupancy_seconds'],126)
        self.assertEqual(ledger['old_balance_added_seconds'],0)
        stopped=C.budget_ledger(prior,new_cap_seconds=24000,spent_lower_seconds=24000,spent_upper_seconds=24001)
        self.assertTrue(stopped['cap_reached']);self.assertEqual(stopped['new_remaining_seconds'],0)
        with self.assertRaises(ValueError):C.budget_ledger(prior,new_cap_seconds=24010,spent_lower_seconds=0,spent_upper_seconds=0)
        with self.assertRaises(ValueError):C.budget_ledger(prior,new_cap_seconds=24000,spent_lower_seconds=2,spent_upper_seconds=1)

    def test_rule_common_contract_refuses_tape_menu_resource_or_threshold_change(self):
        contract=C.read(C.ROOT/C.RULE_RECEIPT)['payload']['comparison_contract']
        self.assertTrue(C.validate_rule_contract(contract,C.require_role('EVAL/0')))
        for section,key,value in (('fixed','UE',9999),('fixed','charged_ms',1000),
                                  ('fixed','NOMA',True),('evaluation','contract_thresholds',dict(rho=.99,delta=None,epsilon=None))):
            bad=copy.deepcopy(contract);bad[section][key]=value
            with self.assertRaises(ValueError):C.validate_rule_contract(bad,C.require_role('EVAL/0'))
        bad=copy.deepcopy(contract);bad['common_policy']='free maintenance'
        with self.assertRaises(ValueError):C.validate_rule_contract(bad,C.require_role('EVAL/0'))
        with self.assertRaises(ValueError):C.validate_rule_contract(contract,C.require_role('TRAIN/0'))

    def test_paired_summary_refuses_partial_and_preserves_all_class_denominators(self):
        payload=C.read(C.ROOT/C.RULE_RECEIPT)['payload']
        admission=dict(comparison_contract=payload['comparison_contract'],evaluation=payload['outcome']['evaluation'])
        def synthetic_identity(arm):
            # Actual pair-driver result shape with frozen numerical fixture;
            # this is not an executed actor result or a migrated rule receipt.
            outcome=dict(complete=True,kind='EVAL',arm=arm,role='EVAL/0',
                tape_sha256=payload['outcome']['tape_sha256'],
                evaluation=copy.deepcopy(payload['outcome']['evaluation']))
            outcome['checkpoint']=dict(tick=30873600,
                completed_commit_boundary=True,loop=dict(complete=True),
                binding=dict(arm=arm,stage='EVAL',role='EVAL/0',
                    tape_sha256=outcome['tape_sha256'],protocol_sha256='0'*64,
                    namespace=C.DATA_BINDINGS['EVAL/0']['namespace'],
                    training_identity='synthetic-fixture/'+arm,behavior_policy_digest='2'*64))
            return outcome
        no_vq,vq=synthetic_identity('no_vq'),synthetic_identity('vq')
        result=C.paired_summary(no_vq,vq,admission)
        self.assertEqual(result['VQ_minus_noVQ_total'],0)
        self.assertIsNone(result['formal_contract_PASS'])
        self.assertFalse(result['automatic_E2_upgrade'])
        bad=copy.deepcopy(no_vq);bad['complete']=False
        with self.assertRaises(ValueError):C.paired_summary(bad,vq,admission)
        bad=copy.deepcopy(vq);bad['evaluation']['classes']['E2']['generated']=9999
        with self.assertRaises(ValueError):C.paired_summary(no_vq,bad,admission)
        with self.assertRaises(ValueError):C.paired_summary(no_vq,no_vq,admission)
        bad=copy.deepcopy(vq);bad['checkpoint']['tick']-=1
        with self.assertRaises(ValueError):C.paired_summary(no_vq,bad,admission)
        bad=copy.deepcopy(vq);bad['checkpoint']['binding']['protocol_sha256']='1'*64
        with self.assertRaises(ValueError):C.paired_summary(no_vq,bad,admission)


class ExplicitResumeAdmissionTests(unittest.TestCase):
    """Synthetic JSON/asset metadata only: no runner, pickle load or update."""
    def setUp(self):
        from r20_6g_tsn.research import kj1_td_vq_pair_v1 as D
        self.D=D;self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)
        for target,value in (('OUT',self.folder),):
            item=patch.object(D,target,value);item.start();self.addCleanup(item.stop)
        for name,value in (('perf_counter',100.),('time_ns',100_000_000_000)):
            item=patch.object(D.time,name,return_value=value);item.start();self.addCleanup(item.stop)
        item=patch.object(D,'pid_alive',return_value=False);self.pid=item.start();self.addCleanup(item.stop)
        self.p=dict(inputs={},closeout_seconds=180,data=copy.deepcopy(C.DATA_BINDINGS))
        self.spec=dict(billing_entry_perf=90.,billing_entry_utc_ns=90_000_000_000,
            wall_cap_seconds=23999.,prelaunch_new_seconds=1.)
        D.atomic(self.folder/'protocol.json',self.p);D.atomic(self.folder/'spec.json',self.spec)
        D.atomic(self.folder/'admission.json',dict(protocol_sha256=D.sha(self.folder/'protocol.json')))
        D.atomic(self.folder/'binding.json',dict(spec_sha256=D.sha(self.folder/'spec.json')))
        self.fee=dict(billing_entry_perf=90.,sampled_perf=99.,whole_new_cap_seconds=24000,
            whole_new_spent_seconds=10.,reason='NORMAL',target_pid=17,supervisor_pid=18,
            optimizer_updates=8)
        D.atomic(self.folder/'preserved_fees.json',self.fee)
        self.request=dict(reason='infrastructure_interruption',attempt_id='resume_fixture',
            protocol_sha256=D.sha(self.folder/'protocol.json'),spec_sha256=D.sha(self.folder/'spec.json'),
            stages_sha256=None,active_checkpoint_sha256=None,
            prior_fees_file='preserved_fees.json',prior_fees_sha256=D.sha(self.folder/'preserved_fees.json'))
        self.write_request()

    def write_request(self):self.D.atomic(self.folder/'resume_request.json',self.request)

    def test_readonly_admit_and_first_worker_default_unchanged(self):
        before={p.name:self.D.sha(p) for p in self.folder.iterdir()}
        value=self.D.resume_admission()
        self.assertTrue(value['admitted']);self.assertEqual(value['completed_stages'],[])
        self.assertEqual(inspect.signature(self.D.worker).parameters['resume'].default,False)
        self.assertEqual(before,{p.name:self.D.sha(p) for p in self.folder.iterdir()})

    def test_final_result_or_stop_cannot_reopen(self):
        for name in ('STOP_REQUEST.json','results.json'):
            path=self.folder/name;self.D.atomic(path,{})
            with self.assertRaisesRegex(ValueError,'final result or scientific stop'):self.D.resume_admission()
            path.unlink()

    def test_old_deadline_and_clock_discontinuity_rejected(self):
        with patch.object(self.D.time,'perf_counter',return_value=24000.),patch.object(self.D.time,'time_ns',return_value=24_000_000_000_000):
            with self.assertRaisesRegex(ValueError,'active deadline'):self.D.resume_admission()
        with patch.object(self.D.time,'time_ns',return_value=103_000_000_000):
            with self.assertRaisesRegex(ValueError,'same boot'):self.D.resume_admission()

    def test_live_pid_hash_change_and_public_root_rejected(self):
        self.pid.return_value=True
        with self.assertRaisesRegex(ValueError,'still live'):self.D.resume_admission()
        self.pid.return_value=False
        self.request['spec_sha256']='changed';self.write_request()
        with self.assertRaisesRegex(ValueError,'protocol/spec'):self.D.resume_admission()
        self.request['spec_sha256']=self.D.sha(self.folder/'spec.json');self.write_request()
        partial=self.folder/'no_vq_TRAIN0';partial.mkdir()
        self.D.atomic(partial/'public_root.json',dict(public_only=True))
        with self.assertRaisesRegex(ValueError,'lacks a bound full checkpoint'):self.D.resume_admission()

    def test_receipt_committed_ahead_of_manifest_is_adopted(self):
        D=self.D;folder=self.folder/'no_vq_TRAIN0';folder.mkdir()
        # Admission checks receipt identity; production restoration additionally
        # loads/verifies full environment format. This fixture is never loaded.
        (folder/'complete.pkl.gz').write_bytes(b'synthetic asset metadata only')
        binding=dict(protocol_sha256=self.request['protocol_sha256'],arm='no_vq',stage='TRAIN0',
            role='TRAIN/0',tape_sha256=C.DATA_BINDINGS['TRAIN/0']['sha256'])
        cp=dict(file='complete.pkl.gz',sha256=D.sha(folder/'complete.pkl.gz'),binding=binding,
            completed_commit_boundary=True,loop=dict(complete=True))
        D.atomic(folder/'complete.json',cp)
        result=dict(complete=True,arm='no_vq',kind='TRAIN0',model_updates=0,checkpoint=cp)
        D.atomic(folder/'results.json',result)
        receipt=dict(complete=True,arm='no_vq',stage='TRAIN0',protocol_sha256=self.request['protocol_sha256'],
            result_sha256=D.sha(folder/'results.json'),checkpoint_sha256=cp['sha256'])
        D.atomic(folder/'stage_receipt.json',receipt)
        value=D.resume_admission()
        self.assertEqual(value['completed_stages'],['no_vq_TRAIN0'])
        self.assertEqual(value['completed']['no_vq_TRAIN0'],receipt)
        (folder/'complete.pkl.gz').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'checkpoint asset changed'):D.resume_admission()

    def test_supervised_resume_requires_bound_live_supervisor(self):
        (self.folder/self.request['attempt_id']).mkdir()
        with self.assertRaises(FileNotFoundError):self.D.resume_admission(supervised=True)
        supervision=dict(request_sha256=self.D.sha(self.folder/'resume_request.json'),
            spec_sha256=self.request['spec_sha256'],protocol_sha256=self.request['protocol_sha256'],
            original_deadline_perf=24089.,attempt_id=self.request['attempt_id'],active=True,supervisor_pid=19)
        self.D.atomic(self.folder/'resume_supervision.json',supervision)
        with self.assertRaisesRegex(ValueError,'live original-deadline'):self.D.resume_admission(supervised=True)
        self.pid.side_effect=lambda pid:pid==19
        self.assertTrue(self.D.resume_admission(supervised=True)['admitted'])

    def test_output_size_ignores_only_disappeared_atomic_temporary(self):
        gone=Mock();gone.stat.side_effect=FileNotFoundError()
        file=Mock();file.stat.return_value=SimpleNamespace(st_mode=stat.S_IFREG,st_size=7)
        folder=Mock();folder.rglob.return_value=[gone,file]
        self.assertEqual(self.D.output_bytes(folder),7)
        gone.stat.side_effect=PermissionError()
        with self.assertRaises(PermissionError):self.D.output_bytes(folder)


if __name__=='__main__':unittest.main()
