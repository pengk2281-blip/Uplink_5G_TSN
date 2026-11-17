import unittest

from r20_6g_tsn.research.thesis_candidate_s_e1a_v1 import run as S
from r20_6g_tsn.research.thesis_candidate_u_e1_structure_preflight_v2 import run as R


class CandidateUE1StructurePreflightV2Tests(unittest.TestCase):
    def test_bindings_and_profile_count(self):
        self.assertEqual(R.SPEC["bindings"], R.validate_bindings())
        self.assertEqual(25, len(R.profiles()))
        self.assertEqual(25, len(set(R.profiles())))

    def test_representative_positive_probability_paths(self):
        root = S.build_root("EV_FRESH", 0)
        profile = ("g0/A0", "g0/A0")
        for boundary in ("conservative", "optimistic"):
            complete, digest = R.run_path(root, profile, boundary)
            self.assertTrue(complete)
            self.assertEqual(64, len(digest))


if __name__ == "__main__":
    unittest.main()
