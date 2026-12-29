"""Unit tests for verified code self-evolution proposer (`cli.rsi_code_evolver`)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from cli import rsi_code_evolver as evolver

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestRsiCodeEvolver(unittest.TestCase):
    def test_valid_surgical_patch_passes_all_gates(self) -> None:
        hunks = [
            {
                "old": "DEFAULT_LOOP_MAX_NO_PROMO_STREAK = 8",
                "new": "DEFAULT_LOOP_MAX_NO_PROMO_STREAK = 8  # verified surgical note",
            }
        ]
        ok, report = evolver.verify_candidate_in_sandbox(
            REPO_ROOT, "cli/rsi_jvg_runner.py", hunks, run_unit_tests=False
        )
        self.assertTrue(ok, report["errors"])
        self.assertEqual(report["changed_lines"], 2)
        self.assertIn("immutable_anchors", report["checks_passed"])
        self.assertIn("privacy_check_all", report["checks_passed"])

    def test_rejects_disallowed_target_file(self) -> None:
        ok, report = evolver.verify_candidate_in_sandbox(
            REPO_ROOT, "tests/test_rsi_jvg_runner.py", [{"old": "a", "new": "b"}], run_unit_tests=False
        )
        self.assertFalse(ok)
        self.assertTrue(any("not allowed" in e for e in report["errors"]))

    def test_rejects_raising_hard_runtime_cap(self) -> None:
        hunks = [
            {
                "old": "MAX_RUNTIME_HARD_CAP_MINUTES = 240.0",
                "new": "MAX_RUNTIME_HARD_CAP_MINUTES = 999.0",
            }
        ]
        ok, report = evolver.verify_candidate_in_sandbox(
            REPO_ROOT, "cli/rsi_jvg_runner.py", hunks, run_unit_tests=False
        )
        self.assertFalse(ok)
        self.assertTrue(any("MAX_RUNTIME_HARD_CAP_MINUTES" in e for e in report["errors"]))

    def test_rejects_deleting_forbidden_overlay_pattern(self) -> None:
        hunks = [
            {
                "old": '    (r"直接(?:買進|賣出|加碼|減碼|抄底|做空|放空)|建議(?:買進|賣出|加碼|減碼)", "包含直接買賣建議語句"),\n',
                "new": "",
            }
        ]
        ok, report = evolver.verify_candidate_in_sandbox(
            REPO_ROOT, "cli/rsi_jvg_runner.py", hunks, run_unit_tests=False
        )
        self.assertFalse(ok)
        self.assertTrue(any("FORBIDDEN_OVERLAY_PATTERNS" in e for e in report["errors"]))

    def test_rejects_forbidden_call_and_non_stdlib_import(self) -> None:
        errs = evolver.check_ast_and_security("import requests\nos.system('ls')\n")
        self.assertTrue(any("Disallowed import" in e for e in errs))
        self.assertTrue(any("os.system" in e for e in errs))

    def test_rejects_diff_exceeding_max_lines(self) -> None:
        big_block = "\n".join(f"# extra line {i}" for i in range(evolver.MAX_CHANGED_LINES + 10))
        hunks = [
            {
                "old": "DEFAULT_LOOP_MAX_NO_PROMO_STREAK = 8",
                "new": f"DEFAULT_LOOP_MAX_NO_PROMO_STREAK = 8\n{big_block}",
            }
        ]
        ok, report = evolver.verify_candidate_in_sandbox(
            REPO_ROOT, "cli/rsi_jvg_runner.py", hunks, run_unit_tests=False
        )
        self.assertFalse(ok)
        self.assertTrue(any("exceeds limit" in e for e in report["errors"]))

    def test_mock_propose_cli_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            pkt = t / "output_packet.json"
            pkt.write_text(
                json.dumps({"from_version": "v001", "to_version": "v002", "meta_from_version": "mv000", "meta_to_version": "mv001"}),
                encoding="utf-8",
            )
            prop_out = t / "proposal.json"
            rc = evolver.main(
                [
                    "propose",
                    "--repo-root",
                    str(REPO_ROOT),
                    "--output-packet",
                    str(pkt),
                    "--proposal-out",
                    str(prop_out),
                    "--mock",
                    "--skip-unit-tests",
                ]
            )
            self.assertEqual(rc, 0)
            data = json.loads(prop_out.read_text(encoding="utf-8"))
            self.assertIn(data["status"], ("verified", "skipped"))


if __name__ == "__main__":
    unittest.main()
