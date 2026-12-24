"""Check the close workflow against the groups used by the two PR workflows."""
from pathlib import Path
import unittest

import yaml


def workflow(name):
    path = Path(__file__).resolve().parents[2] / ".github" / "workflows" / (name + ".yml")
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


class CloseCancellationTests(unittest.TestCase):
    def test_close_supersedes_only_the_numbered_pr(self):
        close = workflow("cancel-on-pr-close")
        self.assertEqual(close["on"], {"pull_request": {"types": ["closed"]}})
        self.assertEqual(close["permissions"], {})
        self.assertEqual(close["concurrency"]["cancel-in-progress"], "true")
        number = "github.event.pull_request.number"
        ci = workflow("ci")["concurrency"]
        self.assertTrue(ci["group"].startswith("ci-"))
        self.assertIn("format('pr-{0}', " + number + ")", ci["group"])
        self.assertIn("github.run_attempt == 1 && format('ci-pr-{0}', " + number + ")",
                      close["concurrency"]["group"])
        self.assertIn("close-rerun-", close["concurrency"]["group"])
        self.assertNotIn("push-main", close["concurrency"]["group"])

    def test_title_lint_supersedes_without_linting_a_closed_pr(self):
        lint = workflow("pr-title-lint")
        self.assertIn("closed", lint["on"]["pull_request"]["types"])
        self.assertEqual(lint["concurrency"]["cancel-in-progress"], "true")
        self.assertIn("github.run_attempt > 1", lint["concurrency"]["group"])
        self.assertEqual(lint["jobs"]["lint-title"]["if"], "github.event.action != 'closed'")


if __name__ == "__main__":
    unittest.main()
