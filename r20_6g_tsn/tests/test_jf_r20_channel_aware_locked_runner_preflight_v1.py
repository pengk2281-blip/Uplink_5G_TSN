import json
import tempfile
import unittest
from pathlib import Path

from r20_6g_tsn.research.jf_r20_channel_aware_locked_runner_preflight_v1 import (
    DEFAULT_AUTHORIZATION,
    DEFAULT_CONFIG,
    ROOT,
    budget_guard,
    execute_atomic_stages,
    run,
    validate_authorization,
)


class ChannelAwareLockedRunnerPreflightTest(unittest.TestCase):
    @staticmethod
    def temporary_directory():
        workspace_tmp = ROOT / "tmp"
        workspace_tmp.mkdir(parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(dir=workspace_tmp)

    def test_locked_preflight_passes_without_business_access(self):
        result = run(output_path=None)
        self.assertEqual(
            result["decision"],
            "PASS_LOCKED_TECHNICAL_RUNNER_PREFLIGHT__ELIGIBLE_FOR_SEPARATE_NO_TRAINING_BUSINESS_STAGE1_AUTHORIZATION",
        )
        self.assertTrue(all(result["checks"].values()))
        self.assertTrue(all(value == 0 for value in result["execution"].values()))
        self.assertEqual(result["measurement_summary"]["maximum_total_srs"], 12)
        self.assertEqual(result["measurement_summary"]["maximum_event_srs"], 8)

    def test_authorization_rejects_changed_hash(self):
        authorization = json.loads(DEFAULT_AUTHORIZATION.read_text(encoding="utf-8"))
        authorization["preflight_config_sha256"] = "0" * 64
        with self.temporary_directory() as directory:
            path = Path(directory) / "bad-authorization.json"
            path.write_text(json.dumps(authorization), encoding="utf-8")
            with self.assertRaises(PermissionError):
                validate_authorization(DEFAULT_CONFIG, path)

    def test_checkpoint_identity_mismatch_is_rejected(self):
        with self.temporary_directory() as directory:
            checkpoint = Path(directory) / "checkpoint.json"
            stages = [("one", lambda: {"ok": True})]
            execute_atomic_stages(checkpoint, {"id": "a"}, stages)
            with self.assertRaises(ValueError):
                execute_atomic_stages(checkpoint, {"id": "b"}, stages)

    def test_hard_stop_refuses_next_atomic_stage(self):
        with self.assertRaises(TimeoutError):
            budget_guard(1199.5, 1.0, 1200.0)


if __name__ == "__main__":
    unittest.main()
