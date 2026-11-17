import json
import tempfile
import unittest
from pathlib import Path

from r20_6g_tsn.research import jf_r20_vq_su_resumable_runner_preflight_v1 as P
from r20_6g_tsn.research import jf_r20_vq_su_tape_archive_preflight_v1 as T


class JfR20VqSuResumableRunnerPreflightV1Tests(unittest.TestCase):
    def _temporary_directory(self):
        root = P.ROOT / "artifacts" / "jf_r20_vq_su_resumable_runner_preflight_v1" / "test_tmp"
        root.mkdir(parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(dir=root)

    def _fixture(self, root: Path):
        action = P.A.SuAggregateAction(1, 1, (1, 0, 0))
        candidates = tuple(
            P.Candidate(
                "primary",
                f"c{index}",
                (action, action, action, action),
            )
            for index in range(3)
        )
        tapes = ("d0", "d1", "d2", "d3")
        caps = {"primary": 12, "challenger_seed": 0, "challenger_local": 0, "total": 12}
        identity = {"fixture": "unit", "candidates": 3}
        runner = P.ResumableRunner(root / "checkpoint.json", identity, candidates, tapes, caps)

        def evaluator(candidate, tape_ids):
            value = int(candidate.calendar_id[-1]) + 1
            return T.ExactMetricVector((value,) * 5, (10,) * 5)

        return runner, evaluator

    def test_resume_equals_uninterrupted(self):
        with self._temporary_directory() as directory:
            root = Path(directory)
            first, evaluator = self._fixture(root / "a")
            complete = first.run(evaluator)
            second, evaluator = self._fixture(root / "b")
            paused = second.run(evaluator, max_new_commits=1)
            self.assertEqual(len(paused["committed"]), 1)
            resumed = second.run(evaluator)
            self.assertEqual(complete, resumed)

    def test_identity_mismatch_fails_closed(self):
        with self._temporary_directory() as directory:
            runner, evaluator = self._fixture(Path(directory))
            runner.run(evaluator, max_new_commits=1)
            altered = P.ResumableRunner(
                runner.checkpoint,
                {"fixture": "changed", "candidates": 3},
                runner.candidates,
                runner.tape_ids,
                runner.caps,
            )
            with self.assertRaises(ValueError):
                altered.load()

    def test_corrupt_archive_is_rejected(self):
        with self._temporary_directory() as directory:
            runner, evaluator = self._fixture(Path(directory))
            runner.run(evaluator, max_new_commits=1)
            state = json.loads(runner.checkpoint.read_text(encoding="utf-8"))
            state["archive"] = []
            runner.checkpoint.write_text(json.dumps(state), encoding="utf-8")
            with self.assertRaises(ValueError):
                runner.load()

    def test_full_preflight_passes_but_blocks_formal_launch(self):
        result = P.run_preflight()
        self.assertEqual(
            result["status"],
            "PASS_RESUMABLE_RUNNER_MECHANICS__BLOCK_FORMAL_LAUNCH_SCENARIO_MANIFEST_INCOMPLETE",
        )
        self.assertTrue(all(result["controls"].values()))
        self.assertEqual(result["business_objectives_evaluated"], 0)
        self.assertEqual(result["evaluation_tape_accesses"], 0)


if __name__ == "__main__":
    unittest.main()
