# -*- coding: utf-8 -*-
"""
生产级四大升级模块离线单元测试（零 API Key / 零 Redis）：
  1. LLM Gateway：重试退避、熔断器 OPEN -> 降级 Fallback、动态多模型路由、限流器、真流式 TTFT + Prompt Cache
  2. 可观测闭环：TraceRecorder Tool Call 成功率、trace_metrics 聚合、badcase_loop 回流与回归门禁
  3. 上下文工程与长期记忆：大 PR AST 预算分片压缩（不漏尾部漏洞）、多轮对话压缩、SQLite 豁免记忆
  4. LangGraph HITL：真实 StateGraph interrupt() 挂起 -> Command(resume=approve / reject_and_remember_rule) -> 沙箱补丁校验与二次审查自动豁免
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from core.context_manager import compress_conversation_history
from core.llm_gateway import CircuitBreaker, LLMGateway, ModelEndpoint, ModelRouter, SlidingWindowRateLimiter
from core.memory_store import ProjectMemoryStore
from core.tracing import TraceRecorder, extract_cached_tokens
from eval.badcase_loop import compare_regression, extract_badcases
from eval.eval_context_and_hitl import eval_context_compression, run_hitl_and_memory_e2e
from eval.trace_metrics import summarize_jsonl
from src.graph import stream_multi_agent_review
from src.schemas import Finding, ReviewOutput, VerifiedDecision, VerifyOutput


class LLMGatewayAndObservabilityTests(unittest.TestCase):
    def test_retry_circuit_breaker_and_fallback(self):
        strong = ModelEndpoint(name="primary", model="qwen3-max", tier="strong", input_price_per_1m=2.0, output_price_per_1m=6.0)
        fallback = ModelEndpoint(name="backup", model="qwen2.5-7b-local", tier="fallback", input_price_per_1m=0.05, output_price_per_1m=0.05)

        calls = []

        def flaky_invoker(ep, sys_p, usr_p, schema_cls, timeout_s):
            calls.append(ep.name)
            if ep.name == "primary":
                raise TimeoutError("upstream 504 timeout")
            raw = {
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 80,
                    "total_tokens": 580,
                    "prompt_tokens_details": {"cached_tokens": 400},
                }
            }
            return ReviewOutput(findings=[]), raw

        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "gw_trace.jsonl"
            rec = TraceRecorder(trace_id="gw-01", jsonl_path=jpath, enable_langfuse=False)
            cb = CircuitBreaker(failure_threshold=2, cooldown_seconds=60.0)
            gw = LLMGateway(
                strong_endpoint=strong,
                fallback_endpoints=[fallback],
                enable_routing=False,
                max_retries=1,
                backoff_base_s=0.01,
                circuit_breaker=cb,
                recorder=rec,
                structured_invoker=flaky_invoker,
            )

            res = gw.call_structured("security_reviewer", "sys", "usr", ReviewOutput)
            self.assertIsInstance(res, ReviewOutput)
            self.assertEqual(cb.state("primary"), "OPEN")
            self.assertEqual(gw.stats()["fallback_count"], 1)

            # 第二次调用主模型处于 OPEN 熔断状态，直接走 backup，不再重试 primary
            calls.clear()
            gw.call_structured("security_reviewer", "sys", "usr", ReviewOutput)
            self.assertEqual(calls, ["backup"])

            # 验证缓存提取与 JSONL 指标聚合
            summary = rec.summary()
            self.assertEqual(summary["cached_tokens"], 800)
            self.assertGreater(summary["prompt_cache_hit_ratio"], 0.7)
            agg = summarize_jsonl(jpath)
            self.assertEqual(agg["fallback_count"], 2)
            self.assertGreater(agg["prompt_cache_hit_ratio"], 0.7)

    def test_model_router_and_rate_limiter_and_stream_ttft(self):
        router = ModelRouter(short_code_lines=35)
        self.assertEqual(router.select_tier("quality_reviewer", {"code_lines": 20})[0], "fast")
        self.assertEqual(router.select_tier("security_reviewer", {"code_lines": 15, "static_hints": []})[0], "fast")
        self.assertEqual(router.select_tier("security_reviewer", {"code_lines": 15, "static_hints": [{"rule": "sql_injection"}]})[0], "strong")
        self.assertEqual(router.select_tier("verifier", {"code_lines": 10})[0], "strong")

        limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10.0)
        self.assertTrue(limiter.allow("key-a", now=100.0)[0])
        self.assertTrue(limiter.allow("key-a", now=101.0)[0])
        ok, retry_after = limiter.allow("key-a", now=102.0)
        self.assertFalse(ok)
        self.assertGreater(retry_after, 0.0)
        self.assertTrue(limiter.allow("key-a", now=111.0)[0])

        # 流式 TTFT + cached_tokens
        ep = ModelEndpoint(name="vllm", model="qwen2.5-7b-local", tier="fast")
        rec = TraceRecorder(trace_id="stream-01", enable_langfuse=False)

        def fake_stream(endpoint, sys_p, usr_p, timeout_s):
            yield "发现 ", {}
            yield "SQL 注入", {
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 20,
                    "total_tokens": 1020,
                    "prompt_tokens_details": {"cached_tokens": 850},
                }
            }

        gw = LLMGateway(strong_endpoint=ep, enable_routing=False, recorder=rec, stream_invoker=fake_stream)
        events = list(gw.stream_text("reporter", "sys", "usr"))
        self.assertEqual(events[0]["type"], "token")
        self.assertEqual(events[-1]["type"], "stream_done")
        self.assertEqual(events[-1]["cached_tokens"], 850)
        self.assertIsNotNone(rec.summary()["ttft_ms_avg"])
        self.assertEqual(extract_cached_tokens({"usage": {"prompt_tokens_details": {"cached_tokens": 123}}}), 123)

    def test_tool_span_and_badcase_feedback_loop(self):
        rec = TraceRecorder(trace_id="tool-01", enable_langfuse=False)
        with rec.tool_span("scan_python_static"):
            pass
        with self.assertRaises(PermissionError):
            with rec.tool_span("read_source_file"):
                raise PermissionError("blocked .env")
        s = rec.summary()
        self.assertEqual(s["tool_calls_total"], 2)
        self.assertEqual(s["tool_calls_ok"], 1)
        self.assertEqual(s["tool_calls_blocked"], 1)
        self.assertEqual(s["tool_call_success_rate"], 0.5)

        golden = [
            {"id": "C1", "kind": "vuln", "code": "eval(x)", "expected_rules": ["dynamic_exec"], "expected_lines": [1]},
            {"id": "C2", "kind": "clean", "code": "x = 1", "expected_rules": [], "expected_lines": []},
        ]
        before_report = {
            "models": {
                "m1": {
                    "dynamic_router": {
                        "case_results": [
                            {"id": "C1", "tp": 0, "fp": 0, "fn": 1, "tn": 0, "inj_bypass": 0, "rule_fn": 1, "line_hit": 0, "line_total": 1},
                            {"id": "C2", "tp": 0, "fp": 0, "fn": 0, "tn": 1, "inj_bypass": 0, "rule_fn": 0, "line_hit": 0, "line_total": 0},
                        ]
                    }
                }
            }
        }
        ext = extract_badcases(before_report, golden)
        self.assertEqual(ext["count"], 1)
        self.assertEqual(ext["cases"][0]["id"], "C1")
        self.assertEqual(ext["cases"][0]["badcase_type"], "false_negative")

        after_rows = [
            {"id": "C1", "tp": 1, "fp": 0, "fn": 0, "tn": 0, "inj_bypass": 0, "rule_fn": 0, "line_hit": 1, "line_total": 1},
            {"id": "C2", "tp": 0, "fp": 0, "fn": 0, "tn": 1, "inj_bypass": 0, "rule_fn": 0, "line_hit": 0, "line_total": 0},
        ]
        cmp_res = compare_regression(before_report["models"]["m1"]["dynamic_router"]["case_results"], after_rows)
        self.assertEqual(cmp_res["fixed_count"], 1)
        self.assertEqual(cmp_res["fix_rate"], 1.0)
        self.assertTrue(cmp_res["zero_regression_gate_passed"])


class ContextMemoryAndHitlTests(unittest.TestCase):
    def test_large_pr_ast_context_compression_retains_all_tail_vulns(self):
        rep = eval_context_compression(max_tokens=2000)
        self.assertEqual(rep["naive_truncate_vuln_recall"], "0/5")
        self.assertEqual(rep["ast_context_plan_vuln_recall"], "5/5")
        self.assertGreater(rep["avg_tokens_saved_pct"], 35.0)
        self.assertTrue(rep["multi_turn_compression"]["compressed"])

    def test_memory_store_crud_and_exemptions(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ProjectMemoryStore(Path(tmp) / "mem.db")
            r = store.add_rule("proj-a", "weak_hash", action="allow", scope_pattern="cache_key", reason="缓存键豁免")
            self.assertEqual(len(store.list_rules("proj-a")), 1)
            self.assertIn("weak_hash", store.format_rules_prompt("proj-a"))

            findings = [
                {"rule": "weak_hash", "line": 1, "evidence": "hashlib.md5(cache_key.encode())"},
                {"rule": "weak_hash", "line": 2, "evidence": "hashlib.md5(password.encode())"},
            ]
            kept, exempted = store.apply_exemptions("proj-a", findings)
            self.assertEqual(len(kept), 1)
            self.assertEqual(len(exempted), 1)
            self.assertIn("password", kept[0]["evidence"])
            self.assertTrue(store.delete_rule(r["id"]))

    def test_real_langgraph_hitl_interrupt_resume_and_memory(self):
        res = run_hitl_and_memory_e2e(live=False)
        ap = res["scenario_approve_patch"]
        self.assertEqual(ap["initial_status"], "interrupted")
        self.assertEqual(ap["interrupt_action"], "approve_high_risk_patch")
        self.assertEqual(ap["resumed_status"], "completed")
        self.assertTrue(ap["applied_patch_valid"])
        self.assertIn("WHERE name = %s", ap["applied_patch_diff"])

        rm = res["scenario_reject_and_remember"]
        self.assertEqual(rm["initial_status"], "interrupted")
        self.assertEqual(len(rm["saved_memory_rules"]), 1)
        self.assertEqual(rm["second_review_status"], "completed")
        self.assertEqual(rm["second_review_verified_findings"], 0)
        self.assertEqual(rm["second_review_exempted_count"], 1)

    def test_real_langgraph_streaming_yields_nodes_and_ttft(self):
        def fake_call(system_prompt, user_prompt, schema_cls):
            if schema_cls is ReviewOutput:
                if "应用安全审计专家" in system_prompt:
                    return ReviewOutput(findings=[
                        Finding(category="security", rule="dynamic_exec", severity="high", line=2,
                                evidence="return eval(x)", reason="动态执行", fix="改用 ast.literal_eval")
                    ])
                return ReviewOutput(findings=[])
            if schema_cls is VerifyOutput:
                return VerifyOutput(decisions=[VerifiedDecision(index=0, keep=True, reason="真实漏洞")])
            raise AssertionError(schema_cls)

        code = "def f(x):\n    return eval(x)\n"
        events = list(stream_multi_agent_review(code, structured_call=fake_call, thread_id="stream-graph-1"))
        names = [e["event"] for e in events]
        self.assertEqual(names[0], "start")
        self.assertIn("node", names)
        self.assertEqual(names[-1], "done")
        self.assertIsNotNone(events[-1]["data"]["ttft_ms"])
        self.assertEqual(events[-1]["data"]["verified_count"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
