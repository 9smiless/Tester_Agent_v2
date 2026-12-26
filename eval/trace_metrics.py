# -*- coding: utf-8 -*-
"""
LLMOps 离线可观测性聚合脚本（从 TraceRecorder 输出的 JSONL 计算生产指标）：
  - TTFT (P50 / P95) 与 端到端耗时 (P50 / P95)
  - Tool Call 成功率与安全拦截数
  - Prompt Caching 命中率、Token 消耗分布与单次任务成本
  - 动态路由分布与 Fallback 降级触发率

用法：
  python -m eval.trace_metrics --jsonl eval/traces_v3.jsonl --output eval/trace_summary.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(int(round((len(s) - 1) * p)), len(s) - 1)
    return round(float(s[idx]), 2)


def summarize_jsonl(jsonl_path: Path) -> Dict[str, Any]:
    events: List[Dict[str, Any]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        events.append(json.loads(line))

    llm_events = [e for e in events if e.get("kind", "llm") == "llm" and e.get("model") != "local_tool"]
    tool_events = [e for e in events if e.get("kind") == "tool" or e.get("model") == "local_tool"]

    llm_latencies = [float(e["latency_ms"]) for e in llm_events if e.get("latency_ms") is not None]
    ttfts = [float(e["ttft_ms"]) for e in llm_events if e.get("ttft_ms") is not None]
    llm_errors = [e for e in llm_events if e.get("error")]
    fallbacks = [e for e in llm_events if e.get("fallback_used")]

    tool_ok = [e for e in tool_events if e.get("ok", not e.get("error"))]
    tool_blocked = [e for e in tool_events if e.get("blocked")]

    # 按 trace_id 汇总单次任务端到端耗时与成本
    by_trace_latency: Dict[str, float] = defaultdict(float)
    by_trace_cost: Dict[str, float] = defaultdict(float)
    by_trace_tokens: Dict[str, int] = defaultdict(int)
    for e in events:
        tid = str(e.get("trace_id", "default"))
        by_trace_latency[tid] += float(e.get("latency_ms") or 0.0)
        by_trace_cost[tid] += float(e.get("est_cost") or 0.0)
        by_trace_tokens[tid] += int(e.get("total_tokens") or 0)

    e2e_latencies = list(by_trace_latency.values())
    total_inp = sum(int(e.get("input_tokens") or 0) for e in llm_events)
    total_out = sum(int(e.get("output_tokens") or 0) for e in llm_events)
    total_cached = sum(int(e.get("cached_tokens") or 0) for e in llm_events)
    total_cost = round(sum(float(e.get("est_cost") or 0.0) for e in llm_events), 6)

    tier_counts = Counter(str(e.get("routed_tier") or "default") for e in llm_events)
    model_counts = Counter(str(e.get("model") or "unknown") for e in llm_events)

    return {
        "total_events": len(events),
        "unique_traces": len(by_trace_latency),
        "llm_calls_total": len(llm_events),
        "llm_error_count": len(llm_errors),
        "llm_success_rate": round((len(llm_events) - len(llm_errors)) / max(len(llm_events), 1), 4),
        "fallback_count": len(fallbacks),
        "fallback_rate": round(len(fallbacks) / max(len(llm_events), 1), 4),
        "tool_calls_total": len(tool_events),
        "tool_calls_ok": len(tool_ok),
        "tool_calls_blocked": len(tool_blocked),
        "tool_call_success_rate": round(len(tool_ok) / max(len(tool_events), 1), 4) if tool_events else 1.0,
        "ttft_ms_p50": percentile(ttfts, 0.50) if ttfts else None,
        "ttft_ms_p95": percentile(ttfts, 0.95) if ttfts else None,
        "llm_latency_ms_p50": percentile(llm_latencies, 0.50),
        "llm_latency_ms_p95": percentile(llm_latencies, 0.95),
        "trace_e2e_ms_p50": percentile(e2e_latencies, 0.50),
        "trace_e2e_ms_p95": percentile(e2e_latencies, 0.95),
        "input_tokens": total_inp,
        "output_tokens": total_out,
        "total_tokens": total_inp + total_out,
        "cached_tokens": total_cached,
        "prompt_cache_hit_ratio": round(total_cached / max(total_inp, 1), 4),
        "total_est_cost": total_cost,
        "avg_cost_per_trace": round(total_cost / max(len(by_trace_latency), 1), 6),
        "avg_tokens_per_trace": round(statistics.mean(by_trace_tokens.values()), 1) if by_trace_tokens else 0.0,
        "routed_tier_distribution": dict(tier_counts),
        "model_distribution": dict(model_counts),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jsonl", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    summary = summarize_jsonl(args.jsonl)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
