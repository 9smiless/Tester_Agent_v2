# -*- coding: utf-8 -*-
"""
Tester Agent v2 / v3 FastAPI 生产服务入口：
  - GET  /health                    健康检查（不泄露凭据）
  - GET  /metrics/summary           实时可观测指标快照（请求数、限流数、网关路由与熔断状态）
  - POST /review                    结构化代码审查（支持 project_id 长期记忆、enable_hitl 人工审批挂起）
  - POST /review/stream             真流式 SSE 推送（基于 LangGraph stream_mode="updates"，记录真实 TTFT）
  - POST /review/{thread_id}/resume 恢复被 LangGraph interrupt() 挂起的高危修复审批会话
  - GET/POST /memory/{project_id}   查询与维护项目长期代码规范/豁免记忆
  - 内置 X-API-Key 鉴权、滑动窗口 API 限流（429 + Retry-After）与请求体限长（413）

启动方式：
    uvicorn app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from config import settings
from core.llm_gateway import SlidingWindowRateLimiter
from core.memory_store import ProjectMemoryStore

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("tester_agent.api")

_STARTED_AT = time.time()
MAX_INPUT_CHARS = int(os.getenv("MAX_INPUT_CHARS", "32000"))
SERVICE_API_KEY = os.getenv("SERVICE_API_KEY", "")


class ReviewRequest(BaseModel):
    input_content: str = Field(..., min_length=1, description="待审源码、本地沙箱路径或白名单 GitHub HTTPS URL")
    thread_id: Optional[str] = Field(default=None, max_length=64, description="可选会话 ID")
    project_id: Optional[str] = Field(default=None, max_length=64, description="可选项目 ID，用于加载长期记忆规范")
    enable_hitl: Optional[bool] = Field(default=None, description="是否对高危漏洞开启人工审批 interrupt 挂起")


class ResumeRequest(BaseModel):
    decision: Literal["approve", "reject", "reject_and_remember_rule"] = Field(..., description="人工审批决定")
    note: str = Field(default="", max_length=500, description="审批备注或豁免原因")
    scope_pattern: str = Field(default="*", max_length=128, description="写入长期记忆时的匹配作用域")
    rules: Optional[List[str]] = Field(default=None, description="可选：明确指定要豁免的规则名列表")
    project_id: Optional[str] = Field(default=None, max_length=64, description="可选：覆盖写入长期记忆的项目 ID")


class MemoryRuleRequest(BaseModel):
    rule_name: str = Field(..., min_length=1, max_length=64)
    action: Literal["allow", "enforce"] = Field(default="allow")
    scope_pattern: str = Field(default="*", max_length=128)
    reason: str = Field(default="", max_length=500)


def verify_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    """若配置了 SERVICE_API_KEY 环境变量，则强制校验请求头 X-API-Key。"""
    expected = os.getenv("SERVICE_API_KEY", SERVICE_API_KEY)
    if not expected:
        return
    if not x_api_key or x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


def _default_review_runner(
    input_content: str,
    thread_id: Optional[str] = None,
    project_id: Optional[str] = None,
    enable_hitl: Optional[bool] = None,
) -> Dict[str, Any]:
    from core.llm_gateway import build_default_gateway
    from src.graph import run_multi_agent_review

    gateway = build_default_gateway() if (settings.FAST_MODEL or settings.FALLBACK_MODEL or settings.ENABLE_MODEL_ROUTING) else None
    return run_multi_agent_review(
        input_content=input_content,
        thread_id=thread_id,
        gateway=gateway,
        project_id=project_id,
        enable_hitl=enable_hitl,
    )


def _default_stream_runner(
    input_content: str,
    thread_id: Optional[str] = None,
    project_id: Optional[str] = None,
    enable_hitl: bool = False,
) -> Iterator[Dict[str, Any]]:
    from core.llm_gateway import build_default_gateway
    from src.graph import stream_multi_agent_review

    gateway = build_default_gateway() if (settings.FAST_MODEL or settings.FALLBACK_MODEL or settings.ENABLE_MODEL_ROUTING) else None
    return stream_multi_agent_review(
        input_content=input_content,
        thread_id=thread_id,
        gateway=gateway,
        project_id=project_id,
        enable_hitl=enable_hitl,
    )


def _default_resume_runner(thread_id: str, req: ResumeRequest) -> Dict[str, Any]:
    from core.llm_gateway import build_default_gateway
    from src.graph import resume_multi_agent_review

    gateway = build_default_gateway() if (settings.FAST_MODEL or settings.FALLBACK_MODEL or settings.ENABLE_MODEL_ROUTING) else None
    return resume_multi_agent_review(
        thread_id=thread_id,
        decision=req.decision,
        note=req.note,
        scope_pattern=req.scope_pattern,
        rules=req.rules,
        project_id=req.project_id,
        gateway=gateway,
    )


def _sse_event(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    review_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    stream_fn: Optional[Callable[..., Iterator[Dict[str, Any]]]] = None,
    resume_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    memory_store: Optional[ProjectMemoryStore] = None,
    rate_limit_rpm: Optional[int] = None,
) -> FastAPI:
    runner = review_fn or _default_review_runner
    stream_runner = stream_fn or (_default_stream_runner if review_fn is None else None)
    resumer = resume_fn or _default_resume_runner
    store = memory_store or ProjectMemoryStore()
    limiter = SlidingWindowRateLimiter(max_requests=rate_limit_rpm or settings.RATE_LIMIT_RPM, window_seconds=60.0)
    runtime_metrics = {"requests_total": 0, "reviews_completed": 0, "reviews_interrupted": 0}

    application = FastAPI(title="Tester Agent v2/v3 API", version="3.0.0")

    @application.middleware("http")
    async def request_logging_and_rate_limit_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())[:12]
        runtime_metrics["requests_total"] += 1

        # 对写接口与审查接口启用滑动窗口限流
        if request.url.path.startswith("/review"):
            client_key = request.headers.get("X-API-Key") or (request.client.host if request.client else "anonymous")
            allowed, retry_after = limiter.allow(client_key)
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded", "retry_after_seconds": retry_after},
                    headers={"Retry-After": str(int(retry_after) + 1), "X-Request-ID": req_id},
                )

        t0 = time.perf_counter()
        response = await call_next(request)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        response.headers["X-Request-ID"] = req_id
        logger.info(
            json.dumps(
                {
                    "request_id": req_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "latency_ms": latency_ms,
                },
                ensure_ascii=False,
            )
        )
        return response

    @application.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "3.0.0",
            "model": settings.QWEN_MODEL,
            "fast_model": settings.FAST_MODEL or None,
            "routing_enabled": settings.ENABLE_MODEL_ROUTING or bool(settings.FAST_MODEL),
            "checkpointer": "redis" if settings.REDIS_URL else "memory",
            "auth_enabled": bool(os.getenv("SERVICE_API_KEY", SERVICE_API_KEY)),
            "rate_limit_rpm": limiter.max_requests,
            "uptime_seconds": round(time.time() - _STARTED_AT, 1),
        }

    @application.get("/metrics/summary", dependencies=[Depends(verify_api_key)])
    def metrics_summary() -> Dict[str, Any]:
        return {
            **runtime_metrics,
            "rate_limit_rejected": limiter.total_rejected,
            "uptime_seconds": round(time.time() - _STARTED_AT, 1),
        }

    def _invoke_runner(req: ReviewRequest) -> Dict[str, Any]:
        if review_fn is not None:
            # 保持对单元测试中 2 参数 fake_runner(input_content, thread_id) 的完全兼容
            return runner(input_content=req.input_content, thread_id=req.thread_id)
        return runner(
            input_content=req.input_content,
            thread_id=req.thread_id,
            project_id=req.project_id,
            enable_hitl=req.enable_hitl,
        )

    @application.post("/review", dependencies=[Depends(verify_api_key)])
    def review(req: ReviewRequest) -> Dict[str, Any]:
        if len(req.input_content) > MAX_INPUT_CHARS:
            raise HTTPException(
                status_code=413,
                detail=f"Input exceeds MAX_INPUT_CHARS ({MAX_INPUT_CHARS})",
            )
        t0 = time.perf_counter()
        try:
            result = _invoke_runner(req)
        except (PermissionError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            logger.error("Service configuration/runtime error: %s", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Unhandled review error: %s", exc)
            raise HTTPException(status_code=502, detail="Upstream review failed") from exc

        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        status = result.get("status", "completed")
        if status == "interrupted":
            runtime_metrics["reviews_interrupted"] += 1
        else:
            runtime_metrics["reviews_completed"] += 1

        logger.info(
            json.dumps(
                {
                    "event": "review_completed",
                    "status": status,
                    "thread_id": result.get("thread_id"),
                    "verified_count": len(result.get("verified_findings", [])),
                    "rejected_count": len(result.get("rejected_findings", [])),
                    "injection_alerts": len(result.get("injection_alerts", [])),
                    "latency_ms": latency_ms,
                },
                ensure_ascii=False,
            )
        )
        resp: Dict[str, Any] = {
            "status": status,
            "thread_id": result.get("thread_id"),
            "input_type": result.get("input_type"),
            "injection_alerts": result.get("injection_alerts", []),
            "verified_findings": result.get("verified_findings", []),
            "rejected_findings": result.get("rejected_findings", []),
            "context_stats": result.get("context_stats", {}),
            "trace_summary": result.get("trace_summary", {}),
            "report_md": result.get("report_md", ""),
            "trace": result.get("trace", []),
            "latency_ms": latency_ms,
        }
        if "interrupt_payload" in result:
            resp["interrupt_payload"] = result["interrupt_payload"]
        return resp

    @application.post("/review/stream", dependencies=[Depends(verify_api_key)])
    def review_stream(req: ReviewRequest) -> StreamingResponse:
        if len(req.input_content) > MAX_INPUT_CHARS:
            raise HTTPException(
                status_code=413,
                detail=f"Input exceeds MAX_INPUT_CHARS ({MAX_INPUT_CHARS})",
            )

        def event_gen() -> Iterator[str]:
            if stream_runner is not None:
                try:
                    for item in stream_runner(
                        input_content=req.input_content,
                        thread_id=req.thread_id,
                        project_id=req.project_id,
                        enable_hitl=bool(req.enable_hitl),
                    ):
                        yield _sse_event(item["event"], item["data"])
                except Exception as exc:
                    logger.exception("Stream review failed: %s", exc)
                    yield _sse_event("error", {"detail": "Review stream failed"})
                return

            # 注入了旧版同步 review_fn 时的测试兼容路径
            t0 = time.perf_counter()
            yield _sse_event("start", {"thread_id": req.thread_id or "auto"})
            try:
                result = _invoke_runner(req)
                ttft_ms = round((time.perf_counter() - t0) * 1000, 1)
                for step in result.get("trace", []):
                    yield _sse_event("node", {**step, "ttft_ms": ttft_ms})
                yield _sse_event(
                    "done",
                    {
                        "thread_id": result.get("thread_id"),
                        "ttft_ms": ttft_ms,
                        "verified_count": len(result.get("verified_findings", [])),
                        "rejected_count": len(result.get("rejected_findings", [])),
                        "injection_alerts": len(result.get("injection_alerts", [])),
                        "report_md": result.get("report_md", ""),
                    },
                )
            except Exception as exc:
                logger.exception("Stream review failed: %s", exc)
                yield _sse_event("error", {"detail": "Review stream failed"})

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @application.post("/review/{thread_id}/resume", dependencies=[Depends(verify_api_key)])
    def review_resume(thread_id: str, req: ResumeRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            result = resumer(thread_id, req)
        except Exception as exc:
            logger.exception("HITL resume failed for thread=%s: %s", thread_id, exc)
            raise HTTPException(status_code=502, detail=f"Resume failed: {exc}") from exc
        runtime_metrics["reviews_completed"] += 1
        return {
            "status": result.get("status", "completed"),
            "thread_id": thread_id,
            "hitl_decision": result.get("hitl_decision", {}),
            "applied_patch_valid": result.get("applied_patch_valid", False),
            "applied_patch_diff": result.get("applied_patch_diff", ""),
            "saved_memory_rules": result.get("saved_memory_rules", []),
            "report_md": result.get("report_md", ""),
            "trace_summary": result.get("trace_summary", {}),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    @application.get("/memory/{project_id}", dependencies=[Depends(verify_api_key)])
    def get_memory(project_id: str) -> Dict[str, Any]:
        return {"project_id": project_id, "rules": store.list_rules(project_id)}

    @application.post("/memory/{project_id}", dependencies=[Depends(verify_api_key)])
    def add_memory(project_id: str, req: MemoryRuleRequest) -> Dict[str, Any]:
        rule = store.add_rule(
            project_id=project_id,
            rule_name=req.rule_name,
            action=req.action,
            scope_pattern=req.scope_pattern,
            reason=req.reason,
            source="api",
        )
        return {"status": "ok", "rule": rule}

    return application


app = create_app()
