# Tester Agent v3（生产级 Multi-Agent 安全代码审查 · 上下文工程 · HITL · LLM Gateway · vLLM 压测）

> 从 v1 单 ReAct 循环迭代至生产级 Agent 工程系统：具备 **AST 上下文预算分片与长期记忆**、**LangGraph `interrupt()` 高危修复人工审批（HITL）**、**超时/重试/熔断/降级/限流/动态路由 LLM Gateway**、**Langfuse/JSONL 全链路 Tracing 与 Badcase 回归闭环**，并在阿里云 PAI-DSW **NVIDIA A10 (24GB)** 上完成了 **`Qwen/Qwen3.5-9B` vLLM 部署、并发压测与 Prefix Caching 调优**。

## 系统架构

```mermaid
flowchart TD
    U["输入 (inline / 本地沙箱 / 白名单 GitHub HTTPS)"] --> GW["FastAPI 网关 (X-API-Key 鉴权 + 滑动窗口限流 429 + 请求体限长 413)"]
    GW --> P["Planner (FastMCP 只读沙箱 + AST 静态预扫描 + 注入检测 + SQLite 长期记忆加载 + AST 预算分片)"]
    P --> S["Security Reviewer (OWASP/CWE 隔离视角)"]
    P --> Q["Quality Reviewer (异常/资源/复杂度隔离视角)"]
    S --> V["Verifier (确定性行号校验 + 项目记忆豁免过滤 + 独立 LLM 误报剔除)"]
    Q --> V
    V -->|"存在 HIGH 漏洞且启用 HITL"| PG["Patch Generator (最小改动修复补丁)"]
    V -->|"无高危 / 同步模式"| R["Reporter (Markdown 报告 + Trace/Cost 摘要)"]
    PG --> HITL["Human Approval (LangGraph interrupt 挂起审批)"]
    HITL -->|"approve"| AP["Apply Patch Sandbox (内存打补丁 + AST 语法校验)"]
    HITL -->|"reject_and_remember_rule"| SM["Save Memory (写入 SQLite 项目豁免规范)"]
    AP --> R
    SM --> R
    S -.-> LG["LLM Gateway (多模型动态路由 + 超时退避重试 + 熔断降级 + TraceRecorder)"]
    Q -.-> LG
    V -.-> LG
```

---

## 核心实测成果（阿里云 PAI-DSW NVIDIA A10 24GB 实跑归档）

### 1. vLLM 本地部署 `Qwen/Qwen3.5-9B` 并发压测与 Prefix Caching 调优
> 实测脚本：[eval/bench_vllm.py](eval/bench_vllm.py) · 原始归档：[eval/pai_results/vllm_prefix_cache_compare.json](eval/pai_results/vllm_prefix_cache_compare.json)

针对 `Qwen/Qwen3.5-9B`（24 层 `GDN_ATTN` 线性注意力 + 8 层 `FLASH_ATTN` 混合多模态架构）在 24G 单卡的真实工程调优：
- `--language-model-only` 跳过视觉编码器，权重显存压至 **`16.71 GiB`**（剩余 `2.71 GiB` KV/Mamba 缓存）；
- 针对混合架构 `attention block size = 576 tokens`、`153` 个 Mamba Cache Block 限制，调优 `--max-num-seqs 64` 解决默认 256 启动失败并加速 CUDA Graph 捕获；
- `VLLM_USE_FLASHINFER_SAMPLER=0` 跳过首次 JIT 采样器编译，冷启动由 >4 分钟压至 ~60s；
- 开启 `--enable-prefix-caching` 后，Prometheus `/metrics` 实测 `vllm:prefix_cache_hits_total = 382,464 / 425,962`（**真实前缀缓存命中率 `89.79%`**）：

| 并发数 | TTFT P50（关 → 开） | TTFT 降幅 | TTFT P95（关 → 开） | 输出吞吐 tok/s（关 → 开） | 吞吐提升 | 端到端 P50（关 → 开） | RPS（关 → 开） |
|---:|---|---:|---|---|---:|---|---|
| **1** | `1158.1 ms → 141.2 ms` | **`-87.8%`** | `1183.4 ms → 163.6 ms` | `23.7 → 27.8` | `+17.3%` | `6.75s → 5.75s` | `0.15 → 0.17` |
| **4** | `1475.7 ms → 315.2 ms` | **`-78.6%`** | `3727.1 ms → 522.3 ms` | `56.7 → 93.4` | **`+64.7%`** | `10.62s → 6.62s` | `0.38 → 0.60` |
| **8** | `2400.8 ms → 642.9 ms` | **`-73.2%`** | `8540.0 ms → 987.4 ms` | `77.8 → 168.5` | **`+116.6%`** | `16.62s → 7.30s` | `0.51 → 1.09` |
| **16** | **`11830.4 ms → 1783.8 ms`** | **`-84.9%`** | **`23633.1 ms → 2248.3 ms` (`-90.5%`)** | **`75.6 → 217.2`** | **`+187.3% (2.87×)`** | **`26.48s → 9.83s` (`-62.9%`)** | **`0.49 → 1.43` (`2.92×`)** |

### 2. 上下文工程（大 PR AST 预算分片）与 HITL 人机协同闭环
> 评测脚本：[eval/eval_context_and_hitl.py](eval/eval_context_and_hitl.py) · 实测归档：[context_chunking_eval.json](eval/pai_results/context_chunking_eval.json) / [hitl_memory_e2e.json](eval/pai_results/hitl_memory_e2e.json)

- **大 PR AST 语义分片 + 低风险块摘要压缩**（[core/context_manager.py](core/context_manager.py)）：在 5 份 `468~556` 行（`5,498~6,529` tokens）、尾部埋藏真实高危漏洞的大 PR 上，朴素头部截断尾部漏洞召回仅 **`0/5`**，AST 预算分片保留 **`5/5` (`100%`)** 尾部漏洞并精确对齐全局行号，同时平均节省 **`38.3%`** Token（`32.4%~43.1%`）；多轮追问滚动压缩将 11 条历史消息压缩为 6 条。
- **LangGraph `interrupt()` HITL + SQLite 项目长期记忆**（[core/memory_store.py](core/memory_store.py)）：
  - 路径 A（`approve`）：高危 SQL 注入自动挂起审批 → `/review/{thread_id}/resume` 批准恢复 → 内存沙箱应用最小参数化补丁并通过 `ast.parse` 语法校验；
  - 路径 B（`reject_and_remember_rule`）：人工确认团队豁免规则（如非安全缓存键允许 MD5）落库 SQLite → 二次审查同项目代码自动豁免（0 误报、0 重复挂起）。

### 3. 多维对照评测、LLMOps 全链路可观测与 Badcase 自动回流
> 原始归档：[eval/eval_results.json](eval/eval_results.json)（v2 20 条云端强模型） · [eval/pai_results/eval_results_v3_local.json](eval/pai_results/eval_results_v3_local.json)（v3 60 条本地 `Qwen3.5-9B`） · [trace_summary.json](eval/pai_results/trace_summary.json) · [badcase_regression.meta.json](eval/pai_results/badcase_regression.meta.json)

| 基准集 / 模型 | 方案 | Precision | Recall | Case F1 | FP / FN | 硬负例准确率 | 注入拦截 | Verifier 剔除 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v2 (20 条) `Qwen3-Max` | 单 Agent 基线 | `0.9375` | `1.0000` | **`0.9677`** | `1 / 0` | — | `5/5` | — |
| v2 (20 条) `Qwen3-Max` | Multi-Agent + Verifier | `0.9375` | `1.0000` | **`0.9677`** | `1 / 0` | — | `5/5` | `4` |
| v3 (60 条) 离线静态 | AST + 正则预检（零 API Key） | `1.0000` | `0.7857` | `0.8800` | `0 / 9` | `100%` | `18/18` (正则) | — |
| v3 (60 条) `Qwen3.5-9B` | 单 Agent 基线 | `0.6909` | `0.9048` | `0.7835` | `17 / 4` | `7.7%` (`1/13`) | `18/18` | — |
| v3 (60 条) `Qwen3.5-9B` | Multi-Agent + 9B Verifier | **`0.9565`** | `0.5238` | `0.6769` | **`1 / 20`** | **`92.3%` (`12/13`)** | `7/18` | `93` |

**实测反证的异构路由选型结论（为什么必须建 LLM Gateway 动态路由？）**：
- 60 条 `Qwen3.5-9B` 实测暴露了小模型的双面性：单 Agent 召回高但干净硬负例误报严重（`17 FP`）；加 9B Verifier 后**误报骤降 `94.1%`（`17 → 1`），Precision 跃升至 `95.7%`**，但 9B 推理深度不足以胜任反驳官，过度驳回导致隐蔽注入漏报上升。
- 因此 [core/llm_gateway.py](core/llm_gateway.py) 实现**异构动态路由**：低风险短代码与 `quality_reviewer` 路由本地 `Qwen3.5-9B` 控成本与延迟，高危安全审计与 `verifier` 最终裁决路由云端强模型，并配合超时指数退避重试、熔断器（`CLOSED/OPEN/HALF_OPEN`）与 Fallback 降级链保障可用性。
- **结构化输出排障沉淀**：解决了 `Qwen3.5-9B` 在 vLLM 严格 `json_schema` 解码下的复读溢出问题，切至 `qwen3_coder` `function_calling` + `repetition_penalty=1.08` + Pydantic 字符串数组自动拆壳，60 条对照累计记录 **`354` 条 Span**（`234` 次 LLM + `120` 次工具调用，**Tool Call 成功率 `100%`**，LLM 延迟 P50 `6.57s` / P95 `13.87s`），并由 [eval/badcase_loop.py](eval/badcase_loop.py) 自动聚类回流 **`33` 条分层回归 Badcase**。

---

## 核心工程模块清单

| 模块 | 文件路径 | 核心能力 |
|---|---|---|
| 多智能体编排 & HITL | [src/graph.py](src/graph.py), [src/schemas.py](src/schemas.py) | 并行 Security/Quality + Verifier + LangGraph `interrupt()` 审批 + 真流式 `stream_mode="updates"` |
| LLM 网关治理 | [core/llm_gateway.py](core/llm_gateway.py) | 大小模型动态路由、超时退避重试、线程安全熔断器、Fallback 降级链、滑动窗口限流、`cached_tokens` 统计 |
| 上下文工程 & 长期记忆 | [core/context_manager.py](core/context_manager.py), [core/memory_store.py](core/memory_store.py) | AST 语义分片 + Token 预算压缩、多轮对话滚动摘要、SQLite 项目自定义规范与豁免记忆 |
| 可观测 & Badcase 闭环 | [core/tracing.py](core/tracing.py), [eval/trace_metrics.py](eval/trace_metrics.py), [eval/badcase_loop.py](eval/badcase_loop.py) | Langfuse v2 / JSONL Span 追踪（TTFT / E2E / Tool 成功率 / 成本）、Badcase 自动抽取与零退化回归对比 |
| 安全隔离 & MCP | [core/security.py](core/security.py), [core/tools/safe_tools.py](core/tools/safe_tools.py), [mcp_server.py](mcp_server.py) | 路径沙箱、Git URL 白名单、AST 静态预扫描、`<untrusted_code>` 注入隔离、FastMCP 只读工具服务 |
| 生产 API & 部署 | [app.py](app.py), [Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml) | `/health`、`/metrics/summary`、`/review`、`/review/stream`（真 SSE）、`/review/{thread_id}/resume`、`/memory/{project_id}` |

---

## 快速本地运行与测试

```bash
# 1. 运行全部离线单元测试（零 API Key / 零 Redis，覆盖安全护栏、网关熔断、AST 上下文、真实 LangGraph HITL）
python3 -m unittest discover -s tests -v

# 2. 运行 60 条离线静态门禁 + 大 PR 上下文与 HITL 闭环评测
python3 -m eval.run_eval --offline-static --golden eval/golden_set_v3.json
python3 -m eval.eval_context_and_hitl --max-tokens 2000

# 3. Docker Compose 一键拉起 API + Redis AOF 持久化（非 root 容器 + 健康检查）
cp .env.example .env
docker compose up --build -d

# 4. 启动标准 MCP 只读工具服务
python3 mcp_server.py
```
