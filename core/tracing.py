# -*- coding: utf-8 -*-
"""
零侵入可观测与 Token 成本追踪模块（Tester Agent v2 / v3 LLMOps 闭环）：
  - 默认零依赖、零侵入：未配置 LANGFUSE_* 或 TRACE_JSONL_PATH 时纯内存记录或 no-op
  - 完整记录每次 Agent 运行链路：LLM Span（含 TTFT / 端到端耗时 / Token / Prompt Cache 命中 / 路由档位 / 降级状态）
    与 Tool Call Span（工具调用成功率、耗时、沙箱/注入拦截统计）
  - 可选 JSONL 本地 Span 落盘（供 eval/trace_metrics.py 与 eval/badcase_loop.py 离线分析与回流）
  - 可选 Langfuse SDK 上报（兼容 Langfuse v2，缺失依赖或网络故障时自动安全降级）
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


def extract_token_usage(raw_response: Any) -> Dict[str, int]:
    """兼容 LangChain AIMessage、OpenAI Response 与普通字典提取 Token 用量。"""
    inp = out = tot = 0
    if raw_response is None:
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    # 1. LangChain usage_metadata
    usage = getattr(raw_response, "usage_metadata", None)
    if isinstance(usage, dict):
        inp = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        out = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        tot = int(usage.get("total_tokens") or (inp + out))
        return {"input_tokens": inp, "output_tokens": out, "total_tokens": tot}

    # 2. LangChain response_metadata["token_usage"]
    resp_meta = getattr(raw_response, "response_metadata", None)
    if isinstance(resp_meta, dict):
        tu = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(tu, dict):
            inp = int(tu.get("prompt_tokens") or tu.get("input_tokens") or 0)
            out = int(tu.get("completion_tokens") or tu.get("output_tokens") or 0)
            tot = int(tu.get("total_tokens") or (inp + out))
            return {"input_tokens": inp, "output_tokens": out, "total_tokens": tot}

    # 3. OpenAI SDK style object or dict
    usage_obj = getattr(raw_response, "usage", None)
    if usage_obj is not None:
        inp = int(getattr(usage_obj, "prompt_tokens", 0) or getattr(usage_obj, "input_tokens", 0) or 0)
        out = int(getattr(usage_obj, "completion_tokens", 0) or getattr(usage_obj, "output_tokens", 0) or 0)
        tot = int(getattr(usage_obj, "total_tokens", 0) or (inp + out))
        return {"input_tokens": inp, "output_tokens": out, "total_tokens": tot}

    if isinstance(raw_response, dict):
        tu = raw_response.get("usage") or raw_response.get("token_usage") or raw_response
        if isinstance(tu, dict):
            inp = int(tu.get("input_tokens") or tu.get("prompt_tokens") or 0)
            out = int(tu.get("output_tokens") or tu.get("completion_tokens") or 0)
            tot = int(tu.get("total_tokens") or (inp + out))
            return {"input_tokens": inp, "output_tokens": out, "total_tokens": tot}

    return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def extract_cached_tokens(raw_response: Any) -> int:
    """提取 Prompt Caching / vLLM Prefix Caching 命中的 cached_tokens。"""
    if raw_response is None:
        return 0

    # 1. LangChain v1 usage_metadata["input_token_details"]["cache_read"]
    usage = getattr(raw_response, "usage_metadata", None)
    if isinstance(usage, dict):
        details = usage.get("input_token_details") or usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            val = details.get("cache_read") or details.get("cached_tokens") or 0
            if val:
                return int(val)

    # 2. LangChain response_metadata["token_usage"]["prompt_tokens_details"]["cached_tokens"]
    resp_meta = getattr(raw_response, "response_metadata", None)
    if isinstance(resp_meta, dict):
        tu = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(tu, dict):
            details = tu.get("prompt_tokens_details") or tu.get("input_token_details")
            if isinstance(details, dict):
                val = details.get("cached_tokens") or details.get("cache_read") or 0
                if val:
                    return int(val)

    # 3. OpenAI / vLLM response object
    usage_obj = getattr(raw_response, "usage", None)
    if usage_obj is not None:
        details = getattr(usage_obj, "prompt_tokens_details", None)
        if details is not None:
            val = getattr(details, "cached_tokens", 0) if not isinstance(details, dict) else details.get("cached_tokens", 0)
            if val:
                return int(val)

    # 4. Plain dict
    if isinstance(raw_response, dict):
        tu = raw_response.get("usage") or raw_response.get("token_usage") or raw_response
        if isinstance(tu, dict):
            details = tu.get("prompt_tokens_details") or tu.get("input_token_details")
            if isinstance(details, dict):
                return int(details.get("cached_tokens") or details.get("cache_read") or 0)
            if "cached_tokens" in tu:
                return int(tu.get("cached_tokens") or 0)

    return 0


def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    input_price_per_1m: float = 0.0,
    output_price_per_1m: float = 0.0,
    cached_tokens: int = 0,
    cached_discount: float = 0.5,
) -> float:
    """按每百万输入/输出 Token 单价估算调用成本（支持 Prompt Caching 命中折算）。"""
    effective_cached = min(max(cached_tokens, 0), max(input_tokens, 0))
    uncached_input = max(input_tokens - effective_cached, 0)
    inp_cost = (
        (uncached_input / 1_000_000.0) * input_price_per_1m
        + (effective_cached / 1_000_000.0) * input_price_per_1m * cached_discount
    )
    out_cost = (output_tokens / 1_000_000.0) * output_price_per_1m
    return round(inp_cost + out_cost, 6)


class TraceRecorder:
    """轻量级线程安全 Span、TTFT、Tool Call 与 Token 成本追踪器（支持 JSONL 落盘与 Langfuse 上报）。"""

    def __init__(
        self,
        trace_id: str = "default",
        jsonl_path: Optional[str | Path] = None,
        enable_langfuse: Optional[bool] = None,
        input_price_per_1m: float = 0.0,
        output_price_per_1m: float = 0.0,
    ) -> None:
        self.trace_id = trace_id
        self.jsonl_path = Path(jsonl_path) if jsonl_path else (
            Path(os.getenv("TRACE_JSONL_PATH")) if os.getenv("TRACE_JSONL_PATH") else None
        )
        self.input_price_per_1m = input_price_per_1m
        self.output_price_per_1m = output_price_per_1m
        self._lock = threading.Lock()
        self.spans: List[Dict[str, Any]] = []
        self.input_tokens = 0
        self.output_tokens = 0
        self.cached_tokens = 0
        self.tool_calls_total = 0
        self.tool_calls_ok = 0
        self.tool_calls_blocked = 0
        self.fallback_count = 0
        self.ttft_samples_ms: List[float] = []
        self._started_at = time.time()
        self._lf_client = None
        self._lf_trace = None

        want_lf = enable_langfuse if enable_langfuse is not None else bool(
            os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")
        )
        if want_lf:
            self._init_langfuse()

    def _init_langfuse(self) -> None:
        try:
            from langfuse import Langfuse  # type: ignore

            self._lf_client = Langfuse()
            if hasattr(self._lf_client, "trace"):
                self._lf_trace = self._lf_client.trace(
                    id=self.trace_id,
                    name="tester-agent-v2-review",
                )
        except Exception:
            # 缺少可选依赖或网络不可用时安全降级，绝不阻断审查主流程
            self._lf_client = None
            self._lf_trace = None

    def _write_jsonl(self, event: Dict[str, Any]) -> None:
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")

    def record_llm_call(
        self,
        name: str,
        model: str,
        latency_ms: float,
        usage: Dict[str, int],
        meta: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
        ttft_ms: Optional[float] = None,
        cached_tokens: int = 0,
        routed_tier: Optional[str] = None,
        fallback_used: bool = False,
        est_cost: Optional[float] = None,
    ) -> Dict[str, Any]:
        inp = int(usage.get("input_tokens", 0))
        out = int(usage.get("output_tokens", 0))
        tot = int(usage.get("total_tokens", inp + out))
        cached = int(cached_tokens or 0)
        cost = (
            round(est_cost, 6)
            if est_cost is not None
            else estimate_cost(inp, out, self.input_price_per_1m, self.output_price_per_1m, cached_tokens=cached)
        )
        event = {
            "ts": round(time.time(), 3),
            "trace_id": self.trace_id,
            "kind": "llm",
            "span": name,
            "model": model,
            "latency_ms": round(latency_ms, 1),
            "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
            "input_tokens": inp,
            "output_tokens": out,
            "total_tokens": tot,
            "cached_tokens": cached,
            "routed_tier": routed_tier,
            "fallback_used": bool(fallback_used),
            "est_cost": cost,
            "error": error,
            "meta": meta or {},
        }
        with self._lock:
            self.input_tokens += inp
            self.output_tokens += out
            self.cached_tokens += cached
            if ttft_ms is not None:
                self.ttft_samples_ms.append(float(ttft_ms))
            if fallback_used:
                self.fallback_count += 1
            self.spans.append(event)
            self._write_jsonl(event)

        if self._lf_trace is not None:
            try:
                self._lf_trace.generation(
                    name=name,
                    model=model,
                    usage={"input": inp, "output": out, "total": tot},
                    metadata={
                        "latency_ms": round(latency_ms, 1),
                        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "cached_tokens": cached,
                        "routed_tier": routed_tier,
                        "fallback_used": bool(fallback_used),
                        "est_cost": cost,
                        **(meta or {}),
                    },
                    level="ERROR" if error else "DEFAULT",
                    status_message=error or "",
                )
            except Exception:
                pass
        return event

    def record_tool_call(
        self,
        tool_name: str,
        ok: bool,
        latency_ms: float,
        meta: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
        blocked: bool = False,
    ) -> Dict[str, Any]:
        event = {
            "ts": round(time.time(), 3),
            "trace_id": self.trace_id,
            "kind": "tool",
            "span": f"tool:{tool_name}",
            "model": "local_tool",
            "ok": bool(ok),
            "blocked": bool(blocked),
            "latency_ms": round(latency_ms, 1),
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "error": error,
            "meta": meta or {},
        }
        with self._lock:
            self.tool_calls_total += 1
            if ok:
                self.tool_calls_ok += 1
            if blocked:
                self.tool_calls_blocked += 1
            self.spans.append(event)
            self._write_jsonl(event)

        if self._lf_trace is not None and hasattr(self._lf_trace, "span"):
            try:
                self._lf_trace.span(
                    name=f"tool:{tool_name}",
                    metadata={"ok": bool(ok), "blocked": bool(blocked), "latency_ms": round(latency_ms, 1), **(meta or {})},
                    level="ERROR" if error else "DEFAULT",
                    status_message=error or "",
                )
            except Exception:
                pass
        return event

    @contextmanager
    def tool_span(self, tool_name: str, meta: Optional[Dict[str, Any]] = None) -> Iterator[Dict[str, Any]]:
        t0 = time.perf_counter()
        ctx: Dict[str, Any] = {"tool": tool_name, "meta": dict(meta or {}), "blocked": False, "error": None}
        ok = True
        try:
            yield ctx
        except (PermissionError, ValueError) as exc:
            ok = False
            ctx["blocked"] = True
            ctx["error"] = f"{type(exc).__name__}: {exc}"
            raise
        except Exception as exc:
            ok = False
            ctx["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.record_tool_call(
                tool_name=tool_name,
                ok=ok,
                latency_ms=(time.perf_counter() - t0) * 1000,
                meta=ctx["meta"],
                error=ctx["error"],
                blocked=ctx["blocked"],
            )

    @contextmanager
    def span(self, name: str, meta: Optional[Dict[str, Any]] = None) -> Iterator[Dict[str, Any]]:
        t0 = time.perf_counter()
        ctx: Dict[str, Any] = {"span": name, "meta": dict(meta or {}), "error": None}
        try:
            yield ctx
        except Exception as exc:
            ctx["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.record_llm_call(
                name=name,
                model=ctx.get("model", "local"),
                latency_ms=(time.perf_counter() - t0) * 1000,
                usage=ctx.get("usage", {}),
                meta=ctx["meta"],
                error=ctx["error"],
                ttft_ms=ctx.get("ttft_ms"),
                cached_tokens=ctx.get("cached_tokens", 0),
                routed_tier=ctx.get("routed_tier"),
                fallback_used=ctx.get("fallback_used", False),
            )

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            llm_spans = [s for s in self.spans if s.get("kind") == "llm"]
            total_cost = round(sum(float(s.get("est_cost", 0.0)) for s in llm_spans), 6)
            tool_rate = round(self.tool_calls_ok / self.tool_calls_total, 4) if self.tool_calls_total else 1.0
            cache_ratio = round(self.cached_tokens / self.input_tokens, 4) if self.input_tokens else 0.0
            ttft_avg = round(sum(self.ttft_samples_ms) / len(self.ttft_samples_ms), 1) if self.ttft_samples_ms else None
            return {
                "trace_id": self.trace_id,
                "span_count": len(self.spans),
                "llm_calls": len(llm_spans),
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.input_tokens + self.output_tokens,
                "cached_tokens": self.cached_tokens,
                "prompt_cache_hit_ratio": cache_ratio,
                "ttft_ms_avg": ttft_avg,
                "e2e_ms": round((time.time() - self._started_at) * 1000, 1),
                "tool_calls_total": self.tool_calls_total,
                "tool_calls_ok": self.tool_calls_ok,
                "tool_calls_blocked": self.tool_calls_blocked,
                "tool_call_success_rate": tool_rate,
                "fallback_count": self.fallback_count,
                "est_cost": total_cost,
                "langfuse_enabled": self._lf_trace is not None,
                "jsonl_path": str(self.jsonl_path) if self.jsonl_path else None,
            }

    def reset_counters(self) -> Dict[str, Any]:
        with self._lock:
            llm_spans = [s for s in self.spans if s.get("kind") == "llm"]
            snap = {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.input_tokens + self.output_tokens,
                "cached_tokens": self.cached_tokens,
                "fallback_count": self.fallback_count,
                "est_cost": round(sum(float(s.get("est_cost", 0.0)) for s in llm_spans), 6),
            }
            self.input_tokens = 0
            self.output_tokens = 0
            self.cached_tokens = 0
            self.fallback_count = 0
            return snap

    def flush(self) -> None:
        if self._lf_client is not None and hasattr(self._lf_client, "flush"):
            try:
                self._lf_client.flush()
            except Exception:
                pass
