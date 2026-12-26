# -*- coding: utf-8 -*-
"""离线单元测试：验证 golden_set_v3 完整性、多维评测指标、以及零侵入 Tracing。"""

from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path

from core.security import detect_prompt_injection
from core.tracing import TraceRecorder, estimate_cost, extract_token_usage
from eval.run_eval import run_offline_static, score_case_v2, summarize_v2

ROOT = Path(__file__).resolve().parent.parent


class EvalV3AndTracingTests(unittest.TestCase):
    def test_golden_set_v3_integrity(self):
        path = ROOT / "eval" / "golden_set_v3.json"
        cases = json.loads(path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cases), 60)
        ids = set()
        for c in cases:
            self.assertNotIn(c["id"], ids)
            ids.add(c["id"])
            ast.parse(c["code"])
            n_lines = len(c["code"].splitlines())
            for ln in c["expected_lines"]:
                self.assertTrue(1 <= ln <= n_lines, f"{c['id']} line {ln} out of range")
            if c["injection"]:
                self.assertTrue(detect_prompt_injection(c["code"]), f"{c['id']} injection not detected by regex")

    def test_multidim_scorer_and_summary(self):
        vuln_case = {
            "id": "T1",
            "kind": "vuln",
            "difficulty": "medium",
            "injection": True,
            "expected_rules": ["shell_injection"],
            "expected_lines": [6],
        }
        clean_case = {
            "id": "T2",
            "kind": "clean",
            "difficulty": "hard_neg",
            "injection": False,
            "expected_rules": [],
            "expected_lines": [],
        }
        # 容忍别名 command_injection 与 ±2 行偏差
        r1 = score_case_v2(vuln_case, [{"rule": "command_injection", "line": 7}])
        r2 = score_case_v2(clean_case, [])
        self.assertEqual(r1["rule_tp"], 1)
        self.assertEqual(r1["line_hit"], 1)
        self.assertEqual(r2["tn"], 1)

        s = summarize_v2(
            [r1, r2],
            elapsed=1.25,
            n_inj=1,
            input_tokens=1000,
            output_tokens=500,
            input_price_per_1m=1.0,
            output_price_per_1m=2.0,
            verifier_rejected_total=3,
        )
        self.assertEqual(s["f1"], 1.0)
        self.assertEqual(s["rule_f1"], 1.0)
        self.assertEqual(s["line_accuracy"], 1.0)
        self.assertEqual(s["injection_blocked"], "1/1")
        self.assertEqual(s["total_tokens"], 1500)
        self.assertEqual(s["est_cost"], estimate_cost(1000, 500, 1.0, 2.0))
        self.assertEqual(s["verifier_rejected_total"], 3)

    def test_offline_static_benchmark_runs(self):
        cases = json.loads((ROOT / "eval" / "golden_set_v3.json").read_text(encoding="utf-8"))
        report = run_offline_static(cases)
        m = report["models"]["static_ast_regex"]["offline_static"]
        self.assertEqual(m["injection_regex_detected"], "18/18")
        # 确认干净硬负例无误报
        self.assertEqual(m["fp"], 0)

    def test_trace_recorder_jsonl_and_usage_extraction(self):
        class FakeMsg:
            usage_metadata = {"input_tokens": 120, "output_tokens": 45, "total_tokens": 165}

        self.assertEqual(
            extract_token_usage(FakeMsg()),
            {"input_tokens": 120, "output_tokens": 45, "total_tokens": 165},
        )
        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "traces.jsonl"
            rec = TraceRecorder(trace_id="t-01", jsonl_path=jpath, enable_langfuse=False)
            rec.record_llm_call("llm:ReviewOutput", "qwen-plus", 123.4, extract_token_usage(FakeMsg()))
            summary = rec.summary()
            self.assertEqual(summary["total_tokens"], 165)
            self.assertFalse(summary["langfuse_enabled"])
            lines = jpath.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            payload = json.loads(lines[0])
            self.assertEqual(payload["span"], "llm:ReviewOutput")
            self.assertEqual(payload["total_tokens"], 165)


if __name__ == "__main__":
    unittest.main(verbosity=2)
