# -*- coding: utf-8 -*-
"""
生产级轻量 LLM Gateway（治理 + 路由 + 限流 + Prompt Caching 指标采集）：
  1. 多模型动态路由（ModelRouter）：
     - 简单步骤 / 短代码无高危线索 / quality_reviewer -> fast 档（本地 vLLM 小模型或 qwen-turbo）
     - 高危安全审查 / 提示注入 / 大 PR / verifier 最终裁决 / patch 生成 -> strong 档（qwen-plus / qwen3-max）
  2. 稳定性治理：
     - 超时控制 + 指数退避重试（含抖动）
     - 线程安全熔断器（CircuitBreaker：CLOSED -> OPEN -> HALF_OPEN）
     - 有序降级链（Fallback Chain）：主模型超时/限流/5xx 或熔断时无缝切备选端点
  3. API 滑动窗口限流（SlidingWindowRateLimiter）
  4. Prompt Caching 命中统计（自动提取 cached_tokens 并写入 TraceRecorder）
  5. 真流式调用（stream_text）采集真实首字延迟 TTFT
"""

from __future__ import annotations

import random
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Sequence, Tuple

from config import settings
from core.tracing import TraceRecorder, estimate_cost, extract_cached_tokens, extract_token_usage


@dataclass(frozen=True)
class ModelEndpoint:
    name: str
    model: str
    base_url: str = ""
    api_key: str = ""
    tier: str = "strong"  # "strong" | "fast" | "fallback"
    input_price_per_1m: float = 0.0
    output_price_per_1m: float = 0.0
    cached_discount: float = 0.5
    disable_thinking: Optional[bool] = None


class CircuitBreaker:
    """线程安全熔断器：按模型端点独立计数，连续失败达阈值后熔断冷却。"""

    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 30.0) -> None:
        self.failure_threshold = max(1, failure_threshold)
        self.cooldown_seconds = max(0.1, cooldown_seconds)
        self._lock = threading.Lock()
        self._failures: Dict[str, int] = defaultdict(int)
        self._opened_until: Dict[str, float] = {}

    def allow_request(self, endpoint_name: str, now: Optional[float] = None) -> bool:
        ts = time.monotonic() if now is None else now
        with self._lock:
            until = self._opened_until.get(endpoint_name)
            if until is None:
                return True
            if ts >= until:
                # 进入 HALF_OPEN：允许一次探活请求
                del self._opened_until[endpoint_name]
                self._failures[endpoint_name] = max(self.failure_threshold - 1, 0)
                return True
            return False

    def record_success(self, endpoint_name: str) -> None:
        with self._lock:
            self._failures[endpoint_name] = 0
            self._opened_until.pop(endpoint_name, None)

    def record_failure(self, endpoint_name: str, now: Optional[float] = None) -> bool:
        """记录一次失败；返回本次是否触发熔断打开。"""
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._failures[endpoint_name] += 1
            if self._failures[endpoint_name] >= self.failure_threshold:
                self._opened_until[endpoint_name] = ts + self.cooldown_seconds
                return True
            return False

    def state(self, endpoint_name: str, now: Optional[float] = None) -> str:
        ts = time.monotonic() if now is None else now
        with self._lock:
            until = self._opened_until.get(endpoint_name)
            if until is not None and ts < until:
                return "OPEN"
            if self._failures.get(endpoint_name, 0) > 0:
                return "DEGRADED"
            return "CLOSED"

    def snapshot(self) -> Dict[str, Dict[str, Any]]:
        ts = time.monotonic()
        with self._lock:
            keys = set(self._failures.keys()) | set(self._opened_until.keys())
            out: Dict[str, Dict[str, Any]] = {}
            for k in sorted(keys):
                until = self._opened_until.get(k)
                open_left = max(0.0, round(until - ts, 1)) if until is not None else 0.0
                out[k] = {
                    "state": "OPEN" if open_left > 0 else ("DEGRADED" if self._failures.get(k, 0) else "CLOSED"),
                    "consecutive_failures": self._failures.get(k, 0),
                    "cooldown_remaining_s": open_left,
                }
            return out


class SlidingWindowRateLimiter:
    """线程安全滑动窗口 API 限流器（按租户/API-Key/IP 维度限流）。"""

    def __init__(self, max_requests: int = 60, window_seconds: float = 60.0) -> None:
        self.max_requests = max(1, max_requests)
        self.window_seconds = max(0.1, window_seconds)
        self._lock = threading.Lock()
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self.total_rejected = 0

    def allow(self, key: str, now: Optional[float] = None) -> Tuple[bool, float]:
        """返回 (是否放行, 若被限流需等待的秒数)。"""
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_seconds
        with self._lock:
            q = self._hits[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                self.total_rejected += 1
                retry_after = max(0.1, round(q[0] + self.window_seconds - ts, 2))
                return False, retry_after
            q.append(ts)
            return True, 0.0


class ModelRouter:
    """
    基于任务角色与代码复杂度的动态多模型路由器：
      - 简单非安全质量审查 / 短且无静态风险与注入线索的代码片段 -> fast（低成本、低延迟）
      - 含高危静态线索 / 提示注入 / 中大型代码 / 独立核验 Verifier / 自动补丁生成 -> strong（高准确率）
    """

    def __init__(self, short_code_lines: int = 35) -> None:
        self.short_code_lines = short_code_lines

    def select_tier(self, role: str, context: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
        ctx = context or {}
        if role in {"verifier", "patch_generator"}:
            return "strong", f"{role} 承担最终核验/补丁决策，路由强模型保障精度"
        if role == "quality_reviewer":
            if ctx.get("code_lines", 0) <= self.short_code_lines * 3:
                return "fast", "质量审查为非安全辅审节点，路由快模型控成本与延迟"
            return "strong", "超长 PR 质量审查路由强模型"
        if role == "security_reviewer":
            has_risk = bool(ctx.get("static_hints")) or bool(ctx.get("injection_alerts"))
            is_short = ctx.get("code_lines", 0) <= self.short_code_lines
            if is_short and not has_risk and not ctx.get("has_custom_rules"):
                return "fast", "短片段且静态/注入零命中，路由快模型快速初筛"
            return "strong", "命中静态安全线索/注入告警或代码规模较大，路由强模型深度审计"
        # 默认单 Agent 审查
        has_risk = bool(ctx.get("static_hints")) or bool(ctx.get("injection_alerts"))
        if ctx.get("code_lines", 0) <= self.short_code_lines and not has_risk:
            return "fast", "低风险短代码路由快模型"
        return "strong", "默认路由强模型"


def _is_retryable_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    retry_signals = (
        "timeout",
        "timed out",
        "ratelimit",
        "rate limit",
        "429",
        "500",
        "502",
        "503",
        "504",
        "connection",
        "temporarily unavailable",
        "service unavailable",
    )
    return any(sig in name or sig in msg for sig in retry_signals)


class LLMGateway:
    """
    统一大模型网关：路由 + 超时重试 + 熔断降级 + Prompt Caching 指标 + TTFT 采集。
    支持注入 `structured_invoker` / `stream_invoker` 以便离线单测故障注入。
    """

    def __init__(
        self,
        strong_endpoint: ModelEndpoint,
        fast_endpoint: Optional[ModelEndpoint] = None,
        fallback_endpoints: Optional[Sequence[ModelEndpoint]] = None,
        enable_routing: bool = True,
        timeout_s: float = 45.0,
        max_retries: int = 2,
        backoff_base_s: float = 0.4,
        circuit_breaker: Optional[CircuitBreaker] = None,
        router: Optional[ModelRouter] = None,
        recorder: Optional[TraceRecorder] = None,
        structured_invoker: Optional[Callable[[ModelEndpoint, str, str, Any, float], Tuple[Any, Any]]] = None,
        stream_invoker: Optional[Callable[[ModelEndpoint, str, str, float], Iterator[Tuple[str, Any]]]] = None,
    ) -> None:
        self.strong_endpoint = strong_endpoint
        self.fast_endpoint = fast_endpoint
        self.fallback_endpoints = list(fallback_endpoints or [])
        self.enable_routing = enable_routing and (fast_endpoint is not None)
        self.timeout_s = timeout_s
        self.max_retries = max(0, max_retries)
        self.backoff_base_s = backoff_base_s
        self.circuit_breaker = circuit_breaker or CircuitBreaker(
            failure_threshold=settings.CIRCUIT_BREAKER_THRESHOLD,
            cooldown_seconds=settings.CIRCUIT_BREAKER_COOLDOWN_S,
        )
        self.router = router or ModelRouter()
        self.recorder = recorder
        self._structured_invoker = structured_invoker
        self._stream_invoker = stream_invoker
        self._llm_cache: Dict[Tuple[str, str, str], Any] = {}
        self._stats_lock = threading.Lock()
        self.route_counts: Dict[str, int] = defaultdict(int)
        self.retry_count = 0
        self.fallback_count = 0

    def _get_chat_client(self, ep: ModelEndpoint) -> Any:
        disable_think = (
            ep.disable_thinking
            if ep.disable_thinking is not None
            else (ep.tier == "fast" and "qwen3" in ep.model.lower())
        )
        key = (ep.model, ep.base_url, ep.api_key, str(disable_think))
        if key not in self._llm_cache:
            from langchain_openai import ChatOpenAI
            from pydantic import SecretStr

            resolved_key = ep.api_key or "EMPTY"
            extra_kwargs: Dict[str, Any] = {"max_tokens": 1024}
            if disable_think:
                extra_kwargs["extra_body"] = {
                    "chat_template_kwargs": {"enable_thinking": False},
                    "repetition_penalty": 1.08,
                }
            self._llm_cache[key] = ChatOpenAI(
                model=ep.model,
                base_url=ep.base_url or None,
                api_key=SecretStr(resolved_key),
                temperature=0,
                timeout=self.timeout_s,
                max_retries=0,  # 由网关自身统一控制退避重试与熔断降级
                **extra_kwargs,
            )
        return self._llm_cache[key]

    def _default_structured_invoke(
        self, ep: ModelEndpoint, system_prompt: str, user_prompt: str, schema_cls: Any, timeout_s: float
    ) -> Tuple[Any, Any]:
        from langchain_core.messages import HumanMessage, SystemMessage

        llm = self._get_chat_client(ep)
        structured = llm.with_structured_output(schema_cls, method="function_calling", include_raw=True)
        msgs = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        res = structured.invoke(msgs)
        if isinstance(res, dict) and "parsed" in res:
            parsed = res["parsed"]
            raw = res.get("raw")
            if parsed is None:
                raise RuntimeError(f"Structured output parsing failed: {res.get('parsing_error')}")
            return parsed, raw
        return res, res

    def _default_stream_invoke(
        self, ep: ModelEndpoint, system_prompt: str, user_prompt: str, timeout_s: float
    ) -> Iterator[Tuple[str, Any]]:
        from langchain_core.messages import HumanMessage, SystemMessage

        llm = self._get_chat_client(ep)
        msgs = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        for chunk in llm.stream(msgs, stream_options={"include_usage": True}):
            text = chunk.content if isinstance(chunk.content, str) else ""
            yield text, chunk

    def _build_candidate_chain(
        self, role: str, routing_context: Optional[Dict[str, Any]] = None
    ) -> Tuple[List[ModelEndpoint], str, str]:
        if self.enable_routing and self.fast_endpoint is not None:
            tier, reason = self.router.select_tier(role, routing_context)
        else:
            tier, reason = "strong", "未启用动态路由，固定主模型"

        chain: List[ModelEndpoint] = []
        if tier == "fast" and self.fast_endpoint is not None:
            chain.append(self.fast_endpoint)
            chain.append(self.strong_endpoint)
        else:
            chain.append(self.strong_endpoint)
            if self.fast_endpoint is not None:
                chain.append(self.fast_endpoint)

        for fb in self.fallback_endpoints:
            if all(ep.name != fb.name for ep in chain):
                chain.append(fb)
        return chain, tier, reason

    def call_structured(
        self,
        role: str,
        system_prompt: str,
        user_prompt: str,
        schema_cls: Any,
        routing_context: Optional[Dict[str, Any]] = None,
    ) -> Any:
        chain, target_tier, route_reason = self._build_candidate_chain(role, routing_context)
        invoker = self._structured_invoker or self._default_structured_invoke
        last_error: Optional[Exception] = None

        for idx, ep in enumerate(chain):
            is_fallback = idx > 0
            if not self.circuit_breaker.allow_request(ep.name):
                last_error = RuntimeError(f"CircuitBreaker OPEN for endpoint '{ep.name}'")
                continue

            for attempt in range(self.max_retries + 1):
                t0 = time.perf_counter()
                try:
                    parsed, raw = invoker(ep, system_prompt, user_prompt, schema_cls, self.timeout_s)
                    latency_ms = (time.perf_counter() - t0) * 1000
                    self.circuit_breaker.record_success(ep.name)
                    usage = extract_token_usage(raw)
                    cached = extract_cached_tokens(raw)
                    cost = estimate_cost(
                        usage["input_tokens"],
                        usage["output_tokens"],
                        ep.input_price_per_1m,
                        ep.output_price_per_1m,
                        cached_tokens=cached,
                        cached_discount=ep.cached_discount,
                    )
                    with self._stats_lock:
                        self.route_counts[ep.tier] += 1
                        if is_fallback:
                            self.fallback_count += 1
                    if self.recorder is not None:
                        self.recorder.record_llm_call(
                            name=f"llm:{role}:{schema_cls.__name__}",
                            model=ep.model,
                            latency_ms=latency_ms,
                            usage=usage,
                            cached_tokens=cached,
                            routed_tier=ep.tier,
                            fallback_used=is_fallback,
                            est_cost=cost,
                            meta={
                                "role": role,
                                "endpoint": ep.name,
                                "target_tier": target_tier,
                                "route_reason": route_reason,
                                "attempt": attempt + 1,
                                "schema": schema_cls.__name__,
                            },
                        )
                    return parsed
                except Exception as exc:
                    latency_ms = (time.perf_counter() - t0) * 1000
                    last_error = exc
                    tripped = self.circuit_breaker.record_failure(ep.name)
                    if self.recorder is not None:
                        self.recorder.record_llm_call(
                            name=f"llm:{role}:{schema_cls.__name__}",
                            model=ep.model,
                            latency_ms=latency_ms,
                            usage={},
                            routed_tier=ep.tier,
                            fallback_used=is_fallback,
                            error=f"{type(exc).__name__}: {exc}",
                            meta={
                                "role": role,
                                "endpoint": ep.name,
                                "attempt": attempt + 1,
                                "circuit_tripped": tripped,
                            },
                        )
                    if attempt < self.max_retries and _is_retryable_error(exc) and not tripped:
                        with self._stats_lock:
                            self.retry_count += 1
                        sleep_s = self.backoff_base_s * (2 ** attempt) + random.uniform(0.0, 0.05)
                        time.sleep(min(sleep_s, 3.0))
                        continue
                    break  # 进入降级链下一个端点

        raise RuntimeError(f"LLMGateway all endpoints failed for role={role}: {last_error}") from last_error

    def stream_text(
        self,
        role: str,
        system_prompt: str,
        user_prompt: str,
        routing_context: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """真流式文本生成：逐 token 产出并精确记录 TTFT（首字延迟）与缓存命中。"""
        chain, target_tier, route_reason = self._build_candidate_chain(role, routing_context)
        invoker = self._stream_invoker or self._default_stream_invoke
        last_error: Optional[Exception] = None

        for idx, ep in enumerate(chain):
            is_fallback = idx > 0
            if not self.circuit_breaker.allow_request(ep.name):
                last_error = RuntimeError(f"CircuitBreaker OPEN for endpoint '{ep.name}'")
                continue

            t0 = time.perf_counter()
            ttft_ms: Optional[float] = None
            usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
            cached = 0
            chunks_emitted = 0
            try:
                for delta, raw_chunk in invoker(ep, system_prompt, user_prompt, self.timeout_s):
                    if delta:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000
                        chunks_emitted += 1
                        yield {"type": "token", "delta": delta, "ttft_ms": round(ttft_ms, 1), "model": ep.model}
                    u = extract_token_usage(raw_chunk)
                    if u["total_tokens"] > 0:
                        usage = u
                    c = extract_cached_tokens(raw_chunk)
                    if c > 0:
                        cached = c
                latency_ms = (time.perf_counter() - t0) * 1000
                self.circuit_breaker.record_success(ep.name)
                cost = estimate_cost(
                    usage["input_tokens"],
                    usage["output_tokens"],
                    ep.input_price_per_1m,
                    ep.output_price_per_1m,
                    cached_tokens=cached,
                    cached_discount=ep.cached_discount,
                )
                if self.recorder is not None:
                    self.recorder.record_llm_call(
                        name=f"llm_stream:{role}",
                        model=ep.model,
                        latency_ms=latency_ms,
                        ttft_ms=ttft_ms if ttft_ms is not None else latency_ms,
                        usage=usage,
                        cached_tokens=cached,
                        routed_tier=ep.tier,
                        fallback_used=is_fallback,
                        est_cost=cost,
                        meta={"role": role, "endpoint": ep.name, "target_tier": target_tier, "route_reason": route_reason},
                    )
                yield {
                    "type": "stream_done",
                    "model": ep.model,
                    "ttft_ms": round(ttft_ms if ttft_ms is not None else latency_ms, 1),
                    "latency_ms": round(latency_ms, 1),
                    "usage": usage,
                    "cached_tokens": cached,
                }
                return
            except Exception as exc:
                last_error = exc
                self.circuit_breaker.record_failure(ep.name)
                if chunks_emitted > 0:
                    raise  # 已向前端输出部分 token 时不再静默切模型拼接乱码
                continue

        raise RuntimeError(f"LLMGateway stream failed for role={role}: {last_error}") from last_error

    def as_structured_call(self) -> Callable[..., Any]:
        """返回一个兼容 build_nodes 的可调用闭包（支持可选 role / routing_context）。"""
        def _call(
            system_prompt: str,
            user_prompt: str,
            schema_cls: Any,
            role: str = "reviewer",
            routing_context: Optional[Dict[str, Any]] = None,
        ) -> Any:
            return self.call_structured(
                role=role,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                schema_cls=schema_cls,
                routing_context=routing_context,
            )

        return _call

    def stats(self) -> Dict[str, Any]:
        with self._stats_lock:
            return {
                "enable_routing": self.enable_routing,
                "route_counts": dict(self.route_counts),
                "retry_count": self.retry_count,
                "fallback_count": self.fallback_count,
                "circuit_breakers": self.circuit_breaker.snapshot(),
            }


def build_default_gateway(
    recorder: Optional[TraceRecorder] = None,
    model_name: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> LLMGateway:
    """从环境变量/settings 构建默认 LLMGateway（支持零配置退化为单主模型）。"""
    resolved_key = api_key or settings.QWEN_API_KEY
    if not resolved_key:
        raise RuntimeError("请先通过环境变量配置 QWEN_API_KEY 与 QWEN_BASE_URL")
    strong = ModelEndpoint(
        name="strong_primary",
        model=model_name or settings.QWEN_MODEL,
        base_url=base_url or settings.QWEN_BASE_URL,
        api_key=resolved_key,
        tier="strong",
    )
    fast = None
    if settings.FAST_MODEL:
        fast = ModelEndpoint(
            name="fast_router",
            model=settings.FAST_MODEL,
            base_url=settings.FAST_BASE_URL or strong.base_url,
            api_key=settings.FAST_API_KEY or "EMPTY",
            tier="fast",
        )
    fallbacks: List[ModelEndpoint] = []
    if settings.FALLBACK_MODEL:
        fallbacks.append(
            ModelEndpoint(
                name="fallback_secondary",
                model=settings.FALLBACK_MODEL,
                base_url=settings.FALLBACK_BASE_URL or strong.base_url,
                api_key=settings.FALLBACK_API_KEY or resolved_key,
                tier="fallback",
            )
        )
    return LLMGateway(
        strong_endpoint=strong,
        fast_endpoint=fast,
        fallback_endpoints=fallbacks,
        enable_routing=settings.ENABLE_MODEL_ROUTING or (fast is not None),
        timeout_s=settings.LLM_TIMEOUT_SECONDS,
        max_retries=settings.LLM_MAX_RETRIES,
        recorder=recorder,
    )
