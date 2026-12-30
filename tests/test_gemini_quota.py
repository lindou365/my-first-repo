import io
import json
import os
import unittest
import urllib.error
from unittest import mock

from cli import rsi_jvg_runner as runner


def http_error(code, message="", quota_id="", delay=""):
    details = []
    if quota_id:
        details.append({"violations": [{"quotaId": quota_id}]})
    if delay:
        details.append({"retryDelay": delay})
    body = json.dumps({"error": {"status": "RESOURCE_EXHAUSTED", "message": message, "details": details}})
    return urllib.error.HTTPError("https://example.test", code, "x", {}, io.BytesIO(body.encode()))


PER_MINUTE = "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
PER_DAY = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"


class GeminiQuota(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {"RSI_FAST_TEST": "1"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def client(self, script, models=("m1",)):
        c = runner.PublicGeminiClient(api_key="dummy", models=list(models))
        c._discovered = []
        c.calls, c.waits = [], []

        def call(model, *_args):
            c.calls.append(model)
            step = script.pop(0)
            if isinstance(step, Exception):
                raise step
            return step, runner.UsageStat(model, 1, 1, 2)

        c._call_model = call
        c._pace = lambda: None
        c._sleep = c.waits.append
        return c

    def test_per_minute_limit_waits_as_told_then_recovers(self):
        c = self.client([http_error(429, quota_id=PER_MINUTE, delay="42s"), {"ok": 1}])
        self.assertEqual(c.generate_json("s", "u")[0], {"ok": 1})
        self.assertGreaterEqual(c.waits[0], 42)

    def test_daily_quota_stops_without_waiting(self):
        c = self.client([http_error(429, quota_id=PER_DAY)])
        with self.assertRaises(runner.GeminiUnavailable) as ctx:
            c.generate_json("s", "u")
        self.assertEqual((ctx.exception.kind, c.waits), ("daily_quota", []))
        self.assertIn(PER_DAY, str(ctx.exception))

    def test_pinned_model_is_never_swapped(self):
        c = self.client([{"a": 1}, http_error(503), {"a": 2}], models=("m1", "m2"))
        c.generate_json("s", "u")
        c.generate_json("s", "u")
        self.assertEqual(c.calls, ["m1", "m1", "m1"])

    def test_gives_up_after_max_wait(self):
        c = self.client([http_error(503) for _ in range(50)])
        c.max_wait_seconds = 0
        with self.assertRaises(runner.GeminiUnavailable) as ctx:
            c.generate_json("s", "u")
        self.assertEqual(ctx.exception.kind, "server")

    def test_billing_and_message_is_not_leaked(self):
        kind, _, detail = runner._classify_http_error(
            429, json.dumps({"error": {"message": "prepayment credits are depleted project 12345"}}))
        self.assertEqual(kind, "billing")
        self.assertNotIn("12345", detail)

    def test_formula_score_never_promotes_in_single_mode(self):
        c = self.client([])

        def always_down(*_args, **_kwargs):
            raise runner.GeminiUnavailable("daily_quota", "m1 HTTP 429")

        c.generate_json = always_down
        packet = {
            "current_registry": {"schema_version": 1, "version": "v000", "roles": {}},
            "verifier": {"defects": [{"tag": "ai_echo_chamber", "count": 2, "severity": "medium"}]},
            "training_cases": [], "outcome_entries": [],
        }
        res = runner.run_public_evolution(packet, max_rounds=2, gemini=c, auto_promote=True)
        self.assertEqual(res["to_version"], "v000")


if __name__ == "__main__":
    unittest.main()
