# -*- coding: utf-8 -*-
"""
阿里云 PAI-DSW vLLM 推理服务化并发压测与 Prefix Caching 收益验证脚本：
  - 测试多档并发（1 / 4 / 8 / 16）下的 TTFT (P50/P95/P99)、TPOT (P50)、吞吐量 (tokens/s) 与 RPS
  - 自动读取流式 usage.prompt_tokens_details.cached_tokens 计算真实 Prompt Caching 命中率
  - 自动抓取 vLLM /metrics 中的 GPU KV Cache 使用率与 prefix_cache 指标
  - 支持将关闭 vs 开启 --enable-prefix-caching 的两份结果汇总生成对比表

用法：
  python bench_vllm.py --url http://127.0.0.1:8001/v1 --model qwen2.5-7b-local \
      --label prefix_cache_on --out /mnt/workspace/outputs/vllm_bench_on.json
  python bench_vllm.py --compare /mnt/workspace/outputs/vllm_bench_off.json \
      /mnt/workspace/outputs/vllm_bench_on.json --out /mnt/workspace/outputs/vllm_prefix_cache_compare.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx

# 构造 ~1800 tokens 的固定团队安全审查规范前缀（模拟真实生产 Agent 的长 System Prompt + 长期规则记忆）
SHARED_SYSTEM_PREFIX = (
    "你是资深应用安全与代码质量审查专家。以下是团队必须严格遵守的 60 条安全审计与工程规范：\n"
    + "\n".join(
        f"规范 {i:02d}：严禁在生产代码中出现未参数化 SQL 拼接、subprocess shell=True 命令注入、"
        f"硬编码密钥或连接串、pickle/yaml 不安全反序列化、eval/exec 动态代码执行、裸 except 吞异常、"
        f"文件与数据库连接未关闭等问题；每条告警必须引用真实行号 Lx、原样摘录 evidence 并给出最小改动补丁。"
        for i in range(1, 61)
    )
)

CODE_SAMPLES = [
    "def get_user(cur, name):\n    cur.execute(f\"SELECT * FROM users WHERE name='{name}'\")\n    return cur.fetchone()",
    "import subprocess\ndef ping(host):\n    return subprocess.run(f'ping -c 1 {host}', shell=True, capture_output=True)",
    "import pickle\ndef load_state(blob):\n    return pickle.loads(blob)",
    "def calc(expr):\n    return eval(expr)",
    "import hashlib\ndef hash_pwd(p):\n    return hashlib.md5(p.encode()).hexdigest()",
    "def read_cfg(path):\n    f = open(path)\n    return f.read()",
]


def _pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(int(round((len(s) - 1) * p)), len(s) - 1)
    return round(float(s[idx]), 2)


async def _scrape_vllm_metrics(base_v1_url: str) -> Dict[str, str]:
    metrics_url = base_v1_url.rstrip("/")
    if metrics_url.endswith("/v1"):
        metrics_url = metrics_url[:-3] + "/metrics"
    else:
        metrics_url = metrics_url + "/metrics"
    picked: Dict[str, str] = {}
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(metrics_url)
            if resp.status_code == 200:
                for line in resp.text.splitlines():
                    if line.startswith("#"):
                        continue
                    if any(k in line for k in ("prefix_cache", "gpu_cache_usage_perc", "kv_cache_usage_perc", "num_requests_running")):
                        parts = line.split()
                        if len(parts) >= 2:
                            picked[parts[0]] = parts[-1]
    except Exception:
        pass
    return picked


async def _single_stream_request(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    idx: int,
    max_tokens: int,
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "messages": [
            {"role": "system", "content": SHARED_SYSTEM_PREFIX},
            {
                "role": "user",
                "content": f"请审查第 {idx} 段提交代码并简洁指出行号、漏洞名和修复方式：\n```python\n{CODE_SAMPLES[idx % len(CODE_SAMPLES)]}\n```",
            },
        ],
    }
    t0 = time.perf_counter()
    ttft_s = None
    prompt_tokens = 0
    out_tokens = 0
    cached_tokens = 0

    async with client.stream("POST", f"{url.rstrip('/')}/chat/completions", json=payload, timeout=180.0) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            body = line[6:].strip()
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if (delta.get("content") or delta.get("reasoning_content")) and ttft_s is None:
                    ttft_s = time.perf_counter() - t0
            usage = chunk.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                out_tokens = int(usage.get("completion_tokens") or 0)
                details = usage.get("prompt_tokens_details") or {}
                if isinstance(details, dict):
                    cached_tokens = int(details.get("cached_tokens") or 0)

    total_s = time.perf_counter() - t0
    eff_ttft = ttft_s if ttft_s is not None else total_s
    tpot_s = max(total_s - eff_ttft, 0.0) / max(out_tokens - 1, 1)
    return {
        "ttft_ms": eff_ttft * 1000,
        "total_ms": total_s * 1000,
        "tpot_ms": tpot_s * 1000,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "out_tokens": out_tokens,
    }


async def run_level(
    url: str,
    model: str,
    concurrency: int,
    n_requests: int,
    max_tokens: int,
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=max(concurrency * 2, 32), max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(limits=limits) as client:
        # 预热 1 次（使 KV/Hybrid Prefix Cache 落盘到显存）
        await _single_stream_request(client, url, model, 0, max_tokens, enable_thinking=enable_thinking)

        t_start = time.perf_counter()

        async def _worker(i: int) -> Dict[str, Any]:
            async with sem:
                return await _single_stream_request(client, url, model, i, max_tokens, enable_thinking=enable_thinking)

        rows = await asyncio.gather(*(_worker(i) for i in range(1, n_requests + 1)))
        wall = time.perf_counter() - t_start

    ttfts = [r["ttft_ms"] for r in rows]
    tpots = [r["tpot_ms"] for r in rows]
    totals = [r["total_ms"] for r in rows]
    tot_in = sum(r["prompt_tokens"] for r in rows)
    tot_cached = sum(r["cached_tokens"] for r in rows)
    tot_out = sum(r["out_tokens"] for r in rows)
    return {
        "concurrency": concurrency,
        "requests": n_requests,
        "wall_seconds": round(wall, 2),
        "rps": round(n_requests / max(wall, 1e-6), 2),
        "throughput_out_tok_s": round(tot_out / max(wall, 1e-6), 1),
        "throughput_total_tok_s": round((tot_in + tot_out) / max(wall, 1e-6), 1),
        "ttft_p50_ms": _pct(ttfts, 0.50),
        "ttft_p95_ms": _pct(ttfts, 0.95),
        "ttft_p99_ms": _pct(ttfts, 0.99),
        "tpot_p50_ms": _pct(tpots, 0.50),
        "e2e_p50_ms": _pct(totals, 0.50),
        "e2e_p95_ms": _pct(totals, 0.95),
        "prompt_tokens_total": tot_in,
        "cached_tokens_total": tot_cached,
        "prompt_cache_hit_ratio": round(tot_cached / max(tot_in, 1), 4),
    }


def compare_off_on(off_path: Path, on_path: Path, out_path: Path) -> None:
    off = json.loads(off_path.read_text(encoding="utf-8"))
    on = json.loads(on_path.read_text(encoding="utf-8"))
    off_map = {r["concurrency"]: r for r in off["results"]}
    on_map = {r["concurrency"]: r for r in on["results"]}
    rows = []
    md = [
        "### vLLM 并发压测与 Prefix Caching 收益对比",
        "",
        "| 并发数 | TTFT P50 (关→开) | TTFT 降低 | 吞吐 tokens/s (关→开) | 吞吐提升 | Prompt Cache 命中率 |",
        "|---:|---|---:|---|---:|---:|",
    ]
    for conc in sorted(set(off_map) & set(on_map)):
        a, b = off_map[conc], on_map[conc]
        ttft_drop = round((a["ttft_p50_ms"] - b["ttft_p50_ms"]) / max(a["ttft_p50_ms"], 1e-6) * 100, 1)
        tps_gain = round((b["throughput_out_tok_s"] - a["throughput_out_tok_s"]) / max(a["throughput_out_tok_s"], 1e-6) * 100, 1)
        rows.append({
            "concurrency": conc,
            "ttft_p50_off_ms": a["ttft_p50_ms"],
            "ttft_p50_on_ms": b["ttft_p50_ms"],
            "ttft_p50_drop_pct": ttft_drop,
            "throughput_off_tok_s": a["throughput_out_tok_s"],
            "throughput_on_tok_s": b["throughput_out_tok_s"],
            "throughput_gain_pct": tps_gain,
            "prompt_cache_hit_ratio": b["prompt_cache_hit_ratio"],
        })
        md.append(
            f"| `{conc}` | `{a['ttft_p50_ms']}ms -> {b['ttft_p50_ms']}ms` | **`-{ttft_drop}%`** | "
            f"`{a['throughput_out_tok_s']} -> {b['throughput_out_tok_s']}` | **`+{tps_gain}%`** | "
            f"`{b['prompt_cache_hit_ratio']*100:.1f}%` |"
        )
    out = {"off_label": off["label"], "on_label": on["label"], "comparison": rows}
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = out_path.with_suffix(".md")
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\n对比结果已保存至: {out_path} 与 {md_path}")


async def _run_bench(args: argparse.Namespace) -> None:
    levels = [(1, 8), (4, 16), (8, 24), (16, 32)]
    results = []
    for conc, n_req in levels:
        r = await run_level(args.url, args.model, conc, n_req, args.max_tokens, enable_thinking=args.enable_thinking)
        print(json.dumps(r, ensure_ascii=False))
        results.append(r)
    metrics_snap = await _scrape_vllm_metrics(args.url)
    payload = {
        "label": args.label,
        "model": args.model,
        "url": args.url,
        "max_tokens": args.max_tokens,
        "enable_thinking": args.enable_thinking,
        "results": results,
        "vllm_metrics_snapshot": metrics_snap,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"压测结果已保存至: {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--model", default="qwen3.5-9b-local")
    ap.add_argument("--label", default="prefix_cache_on")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--enable-thinking", action="store_true", help="开启 Qwen3/3.5 思考模式（默认关闭以测低延迟快模型）")
    ap.add_argument("--out", type=Path, default=Path("/mnt/workspace/outputs/vllm_bench.json"))
    ap.add_argument("--compare", nargs=2, type=Path, default=None, help="对比关闭与开启 Prefix Caching 的两份 JSON")
    args = ap.parse_args()

    if args.compare:
        compare_off_on(args.compare[0], args.compare[1], args.out)
    else:
        asyncio.run(_run_bench(args))


if __name__ == "__main__":
    main()
