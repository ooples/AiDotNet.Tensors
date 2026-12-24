"""Exercise the scheduled fallback without writing to GitHub."""
import unittest
from unittest.mock import patch

import closed_pr_runs as sweep


class ClosedRunsTests(unittest.TestCase):
    def setUp(self):
        self.run_data = dict(event="pull_request", status="in_progress", pull_requests=[],
                             created_at="2026-12-23T22:03:59Z", head_branch="backup/linalg-svd-jacobi",
                             head_sha="abc", head_repository=dict(id=42, owner=dict(login="ooples")))
        self.pr = dict(number=1993, state="closed", closed_at="2026-12-24T00:36:42Z",
                       head=dict(sha="abc", repo=dict(id=42)))

    def test_missing_pr_link_after_merge(self):
        with patch.object(sweep, "pages", return_value=[self.pr]):
            self.assertEqual(sweep.closed_pr(self.run_data, "repo"), 1993)

    def test_reopened_ambiguous_or_different_head(self):
        for choices in ([dict(self.pr, state="open")], [self.pr, self.pr], [],
                        [dict(self.pr, head=dict(sha="xyz", repo=dict(id=42)))],
                        [dict(self.pr, head=dict(sha="abc", repo=dict(id=99)))]):
            with patch.object(sweep, "pages", return_value=choices):
                self.assertIsNone(sweep.closed_pr(self.run_data, "repo"))

    def test_confirm_linked_state_and_avoid_pushes(self):
        linked = dict(self.run_data, pull_requests=[dict(number=1993)])
        with patch.object(sweep, "api", return_value=self.pr):
            self.assertEqual(sweep.closed_pr(linked, "repo"), 1993)
            self.assertIsNone(sweep.closed_pr(dict(linked, event="push"), "repo"))
            self.assertIsNone(sweep.closed_pr(dict(linked, status="completed"), "repo"))
        with patch.object(sweep, "api", return_value=dict(self.pr, state="open")):
            self.assertIsNone(sweep.closed_pr(linked, "repo"))


if __name__ == "__main__":
    unittest.main()
