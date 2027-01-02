"""The CI workflow must test the PR head, not silently test a merge ref."""

from pathlib import Path
import unittest


WORKFLOW = (Path(__file__).parents[1] / ".github/workflows/development.yml").read_text()
EXPECTED = "${{ github.event.pull_request.head.sha || github.sha }}"


class CISourceAttributionTests(unittest.TestCase):
    def test_every_runtime_job_checks_out_the_candidate_source(self):
        self.assertEqual(WORKFLOW.count(f"ref: {EXPECTED}"), 4)
        self.assertEqual(WORKFLOW.count(f'expected_sha="{EXPECTED}"'), 5)

    def test_regression_binds_dev_verify_to_candidate_source(self):
        self.assertIn(
            'python -m dev_verify --all --require-browser '
            '--require-clean-source --expected-source "$expected_sha"',
            WORKFLOW,
        )
        self.assertNotIn('--expected-source "$GITHUB_SHA"', WORKFLOW)

    def test_merge_ref_is_not_used_as_the_candidate_identity(self):
        self.assertNotIn('test "$tested_sha" = "$GITHUB_SHA"', WORKFLOW)


if __name__ == "__main__":
    unittest.main()
