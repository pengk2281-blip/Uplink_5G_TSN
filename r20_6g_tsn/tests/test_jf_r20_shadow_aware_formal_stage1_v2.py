import time
import unittest

from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v2 as F
from r20_6g_tsn.research import jf_r20_shadow_aware_v2_hard_stop_preflight_v1 as P


class ShadowAwareFormalStage1V2Tests(unittest.TestCase):
    def test_new_business_authorization_is_absent(self):
        self.assertFalse(F.DEFAULT_AUTHORIZATION.exists())
        with self.assertRaises(PermissionError):
            F.validate_authorization(F.DEFAULT_FORMAL, F.DEFAULT_AUTHORIZATION)

    def test_expired_deadline_refuses_checkpoint_before_work(self):
        checkpoint_dir = F.ROOT / "tmp/jf-shadow-v2-deadline-unit-tech"
        key = "expired"
        path = checkpoint_dir / f"{key}.json"
        self.assertFalse(path.exists())
        called = False

        def forbidden():
            nonlocal called
            called = True
            raise AssertionError("run function must not execute")

        with self.assertRaises(TimeoutError):
            F.checkpointed_replay(
                checkpoint_dir,
                {"technical": True},
                key,
                time.perf_counter() - 1.0,
                forbidden,
            )
        self.assertFalse(called)
        self.assertFalse(path.exists())

    def test_live_timeout_preflight_stops_without_partial_checkpoint(self):
        result = P.run(output_path=None)
        self.assertTrue(all(result["checks"].values()))
        self.assertFalse(result["timeout_fixture"]["partial_checkpoint_written"])


if __name__ == "__main__":
    unittest.main()
