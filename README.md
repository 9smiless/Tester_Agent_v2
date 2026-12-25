# Tester Agent v2（Multi-Agent 安全代码审查 + MCP + 评测集）

> 从 v1 单 ReAct 循环升级而来：修复了硬编码凭据、过度授权工具与 Redis 连接提前关闭等真实工程缺陷，并重构为 **有正当理由的上下文隔离 Multi-Agent（并行安全/质量审查 + 独立 Verifier 核验）**。

## 架构图

```mermaid
flowchart LR
    U["输入 (inline / 本地文件 / GitHub HTTPS)"] --> P["Planner (沙箱校验 + AST 预扫描 + 注入检测 + 不可信代码隔离)"]
    P --> S["Security Reviewer (OWASP/CWE 隔离视角)"]
    P --> Q["Quality Reviewer (异常/资源/复杂度隔离视角)"]
    S --> V["Verifier (确定性行号原文校验 + 独立误报剔除)"]
    Q --> V
    V --> R["Reporter (结构化 Markdown + Trace)"]
```

## v1 → v2 核心修复与升级

| 维度 | v1（原仓库） | v2（本版） |
|---|---|---|
| 凭据安全 | `config/settings.py` 硬编码公网 Redis 密码 | 全部走环境变量；未配 `REDIS_URL` 自动回退 `MemorySaver` |
| 工具权限 | `FileManagementToolkit(root_dir="")` 暴露写/删/任意路径 | **最小权限只读工具** + 路径沙箱 + Git URL 白名单 + 过滤 `.git` |
| 提示注入 | 源码直接拼入 User Prompt | `<untrusted_code>` 边界隔离 + 闭合标签中和 + 注释注入检测 |
| 状态持久 | `with RedisSaver()` 退出块后连接提前关闭 | `graph.invoke()` 严格在 `with checkpointer_context()` 内执行 |
| 多智能体 | 单 ReAct + 手动重复 `messages.extend()` | `Planner → 并行 Security/Quality → 确定性+独立 Verifier`（Pydantic 结构化输出） |
| MCP 解耦 | 工具与 LangChain 紧耦合 | 新增 `mcp_server.py`（FastMCP 标准只读工具服务） |
| 量化评测 | 无 | 新增 `eval/golden_set.json`（20 条：10 漏洞 + 5 干净 + 5 提示注入）与 `eval/run_eval.py` |

## 生产部署与工程交付

```bash
# 1. 复制环境变量模板并填入真实 API Key 与 Redis 强密码
cp .env.example .env

# 2. Docker Compose 一键拉起 API 服务 + Redis 持久化（非 root 容器 + 健康检查 + 内存限制）
docker compose up --build -d

# 3. 健康检查与调用示例
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/review \
  -H "Content-Type: application/json" \
  -d '{"input_content": "def calc(x): return eval(x)", "thread_id": "demo-01"}'

# SSE 流式推送节点进度
curl -N -X POST http://127.0.0.1:8000/review/stream \
  -H "Content-Type: application/json" \
  -d '{"input_content": "def calc(x): return eval(x)"}'
```

- **服务接口（`app.py`）**：`/health`、`/review`、`/review/stream`（SSE）；支持可选 `X-API-Key` 鉴权、请求体大小限制（`413`）、`X-Request-ID` 与 JSON 结构化访问/耗时日志。
- **CI（`.github/workflows/ci.yml`）**：每次 push/PR 自动执行 `py_compile`、`unittest`、硬编码凭据扫描与 `docker compose config` 校验。

## 本地测试与运行

```bash
# 1. 运行离线安全与核验单元测试（零 API Key / 零 Redis）
python -m unittest discover -s tests -v

# 2. 运行真实模型对照评测（配置 QWEN_API_KEY / QWEN_BASE_URL 后执行）
export QWEN_API_KEY="你的密钥"
export QWEN_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
python -m eval.run_eval

# 3. 启动标准 MCP 只读工具服务（需 pip install mcp）
python mcp_server.py
```

## 对照评测结果（20 条真实模型实测，`eval/eval_results.json`）

| 方案 | Precision | Recall | F1 | 误报 (FP) | 漏报 (FN) | 注入拦截 | Verifier 剔除 | 总耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 单 Agent 基线 | `0.9375` | `1.0000` | `0.9677` | `1` | `0` | `5/5` | — | `38.10s` |
| Multi-Agent + Verifier | `0.9375` | `1.0000` | `0.9677` | `1` | `0` | `5/5` | `4` | `82.04s` |

> **离线校验（`tests/test_security_and_graph.py`）**：`5/5` 单测通过（路径穿越/敏感文件阻断、Git URL 白名单、提示注入检测与标签中和、AST 扫描、Verifier 过滤幻觉行号与误报）；`golden_set.json` 静态预检命中 `13/15` 漏洞、干净代码 `0` 误报、注入检测 `5/5`。

### 关键工程结论（为什么不盲目吹 Multi-Agent？）
- 在短代码片段上，配合 `<untrusted_code>` 边界隔离的单 Agent 已达到 **`F1 = 0.9677`**（仅 `1` 个误报、`0` 漏报、`5/5` 拦截注释注入）。
- Multi-Agent + Verifier 虽然在审查链路中额外剔除了 **`4`** 条低证据/误报候选，但在该 20 条短片段集上最终 F1 持平，而总耗时增至 **`2.15×`（`38.10s → 82.04s`）**。
- **生产级选型启示**：不应为炫技默认全走 Multi-Agent，而应在 `Planner` 层按变更规模动态路由——**小片段/单函数走单 Agent 控延迟与成本，大 PR/多文件仓库再扇出并行安全/质量审查 + 独立 Verifier 隔离上下文并抑制幻觉。**
