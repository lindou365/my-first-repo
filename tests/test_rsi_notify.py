import importlib.util
import unittest
from pathlib import Path
from unittest import mock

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


    def test_email_sent_directly(self):
        with mock.patch.object(rsi_notify.smtplib, "SMTP_SSL") as ssl:
            smtp = ssl.return_value.__enter__.return_value
            rsi_notify.send_email("sender", "ab cd", "first, second", "內容")
        smtp.login.assert_called_once_with("sender", "abcd")
        msg = smtp.send_message.call_args.args[0]
        self.assertIn("[豆花晨報推送]", msg["Subject"])
        self.assertIn("內容", msg.get_content())

    def test_token_and_stop_reason(self):
        packet = {**PACKET, "total_tokens": 123456, "max_tokens": 1500000, "stop_reason": "TOKEN_BUDGET_REACHED"}
        text = rsi_notify.build_message(RUN, packet)
        self.assertIn("Token 合計：123,456（上限 1,500,000）｜停止原因：TOKEN_BUDGET_REACHED", text)

    def test_meta_evolution_summary(self):
        packet = {**PACKET, "meta_from_version": "mv000", "meta_to_version": "mv002", "meta_rounds_executed": 2, "meta_rollbacks": 1}
        text = rsi_notify.build_message(RUN, packet)
        self.assertIn("Meta 自演化：mv000 → mv002（2 輪，回滾 1 次）", text)


if __name__ == "__main__":
    unittest.main()
