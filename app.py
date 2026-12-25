# -*- coding: utf-8 -*-
"""
Tester Agent v2 FastAPI 生产服务入口：
  - GET  /health         健康检查（不泄露任何凭据）
  - POST /review         同步结构化代码审查（支持可选 X-API-Key 鉴权与请求体上限）
  - POST /review/stream  SSE 流式推送各审查节点进度与最终报告

启动方式：
    uvicorn app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from typing import Any, Callable, Dict, Iterator, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import settings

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


def verify_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    """若配置了 SERVICE_API_KEY 环境变量，则强制校验请求头 X-API-Key。"""
    expected = os.getenv("SERVICE_API_KEY", SERVICE_API_KEY)
    if not expected:
        return
    if not x_api_key or x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


def _default_review_runner(input_content: str, thread_id: Optional[str] = None) -> Dict[str, Any]:
    from src.graph import run_multi_agent_review

    return run_multi_agent_review(input_content=input_content, thread_id=thread_id)


def _sse_event(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(review_fn: Optional[Callable[..., Dict[str, Any]]] = None) -> FastAPI:
    runner = review_fn or _default_review_runner
    application = FastAPI(title="Tester Agent v2 API", version="2.0.0")

    @application.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())[:12]
        t0 = time.time()
        response = await call_next(request)
        latency_ms = round((time.time() - t0) * 1000, 1)
        response.headers["X-Request-ID"] = req_id
        logger.info(
            json.dumps({
                "request_id": req_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "latency_ms": latency_ms,
            }, ensure_ascii=False)
        )
        return response

    @application.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "2.0.0",
            "model": settings.QWEN_MODEL,
            "checkpointer": "redis" if settings.REDIS_URL else "memory",
            "auth_enabled": bool(os.getenv("SERVICE_API_KEY", SERVICE_API_KEY)),
            "uptime_seconds": round(time.time() - _STARTED_AT, 1),
        }

    @application.post("/review", dependencies=[Depends(verify_api_key)])
    def review(req: ReviewRequest) -> Dict[str, Any]:
        if len(req.input_content) > MAX_INPUT_CHARS:
            raise HTTPException(
                status_code=413,
                detail=f"Input exceeds MAX_INPUT_CHARS ({MAX_INPUT_CHARS})",
            )
        t0 = time.time()
        try:
            result = runner(input_content=req.input_content, thread_id=req.thread_id)
        except (PermissionError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            logger.error("Service configuration/runtime error: %s", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Unhandled review error: %s", exc)
            raise HTTPException(status_code=502, detail="Upstream review failed") from exc

        latency_ms = round((time.time() - t0) * 1000, 1)
        logger.info(
            json.dumps({
                "event": "review_completed",
                "thread_id": result.get("thread_id"),
                "verified_count": len(result.get("verified_findings", [])),
                "rejected_count": len(result.get("rejected_findings", [])),
                "injection_alerts": len(result.get("injection_alerts", [])),
                "latency_ms": latency_ms,
            }, ensure_ascii=False)
        )
        return {
            "thread_id": result.get("thread_id"),
            "input_type": result.get("input_type"),
            "injection_alerts": result.get("injection_alerts", []),
            "verified_findings": result.get("verified_findings", []),
            "rejected_findings": result.get("rejected_findings", []),
            "report_md": result.get("report_md", ""),
            "trace": result.get("trace", []),
            "latency_ms": latency_ms,
        }

    @application.post("/review/stream", dependencies=[Depends(verify_api_key)])
    def review_stream(req: ReviewRequest) -> StreamingResponse:
        if len(req.input_content) > MAX_INPUT_CHARS:
            raise HTTPException(
                status_code=413,
                detail=f"Input exceeds MAX_INPUT_CHARS ({MAX_INPUT_CHARS})",
            )

        def event_gen() -> Iterator[str]:
            yield _sse_event("start", {"thread_id": req.thread_id or "auto"})
            try:
                result = runner(input_content=req.input_content, thread_id=req.thread_id)
                for step in result.get("trace", []):
                    yield _sse_event("node", step)
                yield _sse_event("done", {
                    "thread_id": result.get("thread_id"),
                    "verified_count": len(result.get("verified_findings", [])),
                    "rejected_count": len(result.get("rejected_findings", [])),
                    "injection_alerts": len(result.get("injection_alerts", [])),
                    "report_md": result.get("report_md", ""),
                })
            except Exception as exc:
                logger.exception("Stream review failed: %s", exc)
                yield _sse_event("error", {"detail": "Review stream failed"})

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    return application


app = create_app()
