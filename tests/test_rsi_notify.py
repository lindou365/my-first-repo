import importlib.util
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "rsi_notify", Path(__file__).resolve().parents[1] / "scripts" / "rsi_notify.py")
rsi_notify = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rsi_notify)

RUN = {"conclusion": "success", "created_at": "2026-12-28T15:57:55Z", "html_url": "https://example.test/run"}
PACKET = {"generated_at_utc": "2026-12-28T15:59:58Z", "from_version": "v001", "to_version": "v004",
          "elapsed_minutes": 1.88, "rounds_executed": 3, "reason": "ok @someone",
          "llm_calls": [{"model": "m1"}], "comparisons": [{"judge_model": "m1"}]}


class NotifyMessage(unittest.TestCase):
    def test_success(self):
        text = rsi_notify.build_message(RUN, PACKET)
        self.assertIn("v001 → v004（升版）", text)
        self.assertNotIn("🔴", text)
        self.assertNotIn("@someone", text)

    def test_stale_packet_not_reported(self):
        text = rsi_notify.build_message({**RUN, "created_at": "2026-12-29T13:30:00Z"}, PACKET)
        self.assertNotIn("v004", text)

    def test_failure(self):
        self.assertIn("沒跑成功（failure）", rsi_notify.build_message({**RUN, "conclusion": "failure"}, None))

    def test_flags(self):
        packet = {**PACKET, "llm_calls": [{"model": "m1"}, {"model": "m2"}],
                  "comparisons": [{"judge_model": "deterministic-mock"}]}
        self.assertEqual(rsi_notify.build_message(RUN, packet).count("🔴"), 2)


if __name__ == "__main__":
    unittest.main()
