import json
import unittest

from r20_6g_tsn.research import jf_r20_shadow_aware_locked_runner_preflight_v1 as P


class ShadowAwareLockedRunnerPreflightTests(unittest.TestCase):
    def test_locked_preflight_passes_without_business_access(self):
        result = P.run(output_path=None)
        self.assertTrue(all(result["checks"].values()))
        self.assertTrue(all(value == 0 for value in result["execution"].values()))
        self.assertEqual(
            result["decision"],
            "PASS_LOCKED_SHADOW_TECHNICAL_RUNNER_PREFLIGHT__SEPARATE_BUSINESS_AUTHORIZATION_REQUIRED",
        )

    def test_changed_config_hash_is_rejected(self):
        authorization = json.loads(P.DEFAULT_AUTHORIZATION.read_text(encoding="utf-8"))
        authorization["preflight_config_sha256"] = "0" * 64
        bad = P.ROOT / "tmp/jf-shadow-bad-authorization-tech.json"
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_text(json.dumps(authorization), encoding="utf-8")
        try:
            with self.assertRaises(PermissionError):
                P.validate_authorization(P.DEFAULT_CONFIG, bad)
        finally:
            bad.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
