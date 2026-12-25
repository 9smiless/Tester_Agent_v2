# -*- coding: utf-8 -*-
"""FastAPI 服务层离线测试（无需 API Key / Redis；若未安装 fastapi/httpx 则自动跳过）。"""

from __future__ import annotations

import os
import unittest

try:
    from fastapi.testclient import TestClient
    import app as app_module
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


@unittest.skipUnless(HAS_FASTAPI, "未安装 fastapi / httpx，跳过 API 层测试")
class ApiServiceTests(unittest.TestCase):
    def setUp(self):
        os.environ.pop("SERVICE_API_KEY", None)

        def fake_runner(input_content: str, thread_id=None):
            return {
                "thread_id": thread_id or "test1234",
                "input_type": "inline_code",
                "injection_alerts": [],
                "verified_findings": [
                    {
                        "category": "security",
                        "rule": "dynamic_exec",
                        "severity": "high",
                        "line": 1,
                        "evidence": "eval(x)",
                        "reason": "代码执行风险",
                        "fix": "使用 ast.literal_eval",
                    }
                ],
                "rejected_findings": [],
                "report_md": "# mock report",
                "trace": [{"node": "planner", "ms": 1.2}, {"node": "verifier", "ms": 2.3}],
            }

        self.client = TestClient(app_module.create_app(review_fn=fake_runner))

    def test_health(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("X-Request-ID", resp.headers)

    def test_review_and_auth(self):
        resp = self.client.post("/review", json={"input_content": "eval(x)"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(resp.json()["verified_findings"]), 1)

        os.environ["SERVICE_API_KEY"] = "unit-test-token"
        try:
            denied = self.client.post("/review", json={"input_content": "eval(x)"})
            self.assertEqual(denied.status_code, 401)
            allowed = self.client.post(
                "/review",
                headers={"X-API-Key": "unit-test-token"},
                json={"input_content": "eval(x)"},
            )
            self.assertEqual(allowed.status_code, 200)
        finally:
            os.environ.pop("SERVICE_API_KEY", None)

    def test_payload_limit_and_stream(self):
        big = self.client.post("/review", json={"input_content": "a" * (app_module.MAX_INPUT_CHARS + 10)})
        self.assertEqual(big.status_code, 413)

        stream = self.client.post("/review/stream", json={"input_content": "eval(x)"})
        self.assertEqual(stream.status_code, 200)
        self.assertIn("event: start", stream.text)
        self.assertIn("event: node", stream.text)
        self.assertIn("event: done", stream.text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
