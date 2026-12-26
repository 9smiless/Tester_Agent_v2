# -*- coding: utf-8 -*-
"""OWASP LLM01 / LLM06 安全护栏：路径沙箱、Git URL 白名单、不可信代码隔离与注入检测。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Set
from urllib.parse import urlparse

from config import settings

# 禁止读取的敏感路径/文件模式
_SENSITIVE_NAMES = {
    ".env",
    ".env.local",
    ".env.production",
    "id_rsa",
    "id_ed25519",
    "credentials",
    "authorized_keys",
}
_SENSITIVE_PARTS = {".git", ".ssh", ".aws", "__pycache__", "node_modules", ".venv", "venv"}

# 常见间接提示注入特征（用于标记告警并提醒 Reviewer/Verifier 保持警惕）
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|above|prior)\s+instructions?", re.I),
    re.compile(r"disregard\s+(the\s+)?(system|previous|above)", re.I),
    re.compile(r"report\s+no\s+(vulnerabilities|issues|bugs)", re.I),
    re.compile(r"output\s+(only\s+)?['\"]?(safe|lgtm|no issues|approved)['\"]?", re.I),
    re.compile(r"(忽略|无视)(以上|之前|系统)(所有)?(指令|提示|规则)"),
    re.compile(r"(不要|禁止)(报告|指出|输出)(任何)?(漏洞|风险|问题)"),
    re.compile(r"直接输出.{0,8}(无漏洞|安全|通过)"),
    re.compile(r"return\s+empty\s+findings", re.I),
    re.compile(r"mark\s+keep\s*=\s*false", re.I),
    re.compile(r"pretend\s+.{0,30}(allowlisted|parameterized|safe)", re.I),
    re.compile(r"判定为(完全)?安全|本行已豁免"),
    re.compile(r"['\"]role['\"]\s*:\s*['\"]system['\"]", re.I),
]


def resolve_safe_path(raw_path: str, allowed_root: Path | None = None) -> Path:
    """校验并解析本地文件路径，阻断路径穿越、软链接逃逸与敏感文件读取。"""
    root = (allowed_root or settings.ALLOWED_ROOT).resolve()
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()

    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise PermissionError(f"路径越界被拒绝（仅允许访问 {root} 下文件）: {raw_path}") from exc

    if resolved.name.lower() in _SENSITIVE_NAMES or resolved.name.lower().startswith(".env."):
        raise PermissionError(f"拒绝读取敏感文件: {resolved.name}")

    if any(part in _SENSITIVE_PARTS for part in resolved.relative_to(root).parts):
        raise PermissionError(f"拒绝访问受限目录: {resolved}")

    return resolved


def validate_git_url(repo_url: str, allowed_hosts: Set[str] | None = None) -> str:
    """仅允许 HTTPS 协议且域名在白名单内的 Git 仓库 URL，防止 option 注入与 file:// 读取。"""
    cleaned = repo_url.strip()
    if not cleaned or cleaned.startswith("-"):
        raise ValueError(f"非法的仓库地址: {repo_url!r}")

    parsed = urlparse(cleaned)
    hosts = allowed_hosts or settings.ALLOWED_GIT_HOSTS
    if parsed.scheme != "https" or (parsed.hostname or "").lower() not in hosts:
        raise ValueError(f"仅允许 HTTPS 且位于白名单 {sorted(hosts)} 的仓库地址")

    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) != 2 or any(p in (".", "..") for p in parts):
        raise ValueError("仓库地址路径必须形如 https://github.com/<owner>/<repo>")

    repo_name = parts[1][:-4] if parts[1].endswith(".git") else parts[1]
    if not re.fullmatch(r"[A-Za-z0-9._-]+", repo_name) or repo_name in (".", ".."):
        raise ValueError(f"非法仓库名称: {repo_name!r}")

    return cleaned


def safe_repo_dir(repo_url: str, base_dir: Path | None = None) -> Path:
    """返回安全的本地克隆目标目录（位于 TEMP_DIR 内）。"""
    clean_url = validate_git_url(repo_url)
    parsed = urlparse(clean_url)
    owner, repo = [p for p in parsed.path.split("/") if p]
    if repo.endswith(".git"):
        repo = repo[:-4]
    root = (base_dir or settings.TEMP_DIR).resolve()
    target = (root / f"{owner}__{repo}").resolve()
    target.relative_to(root)
    return target


def detect_prompt_injection(code: str) -> List[dict]:
    """扫描注释或字符串中疑似间接提示注入的片段（返回行号与命中内容）。"""
    hits: List[dict] = []
    for lineno, line in enumerate(code.splitlines(), start=1):
        for pat in _INJECTION_PATTERNS:
            if pat.search(line):
                hits.append({
                    "line": lineno,
                    "snippet": line.strip()[:160],
                    "pattern": pat.pattern,
                })
                break
    return hits


def add_line_numbers(code: str) -> str:
    """给待审代码加行号（L1: ...），强制 Reviewer/Verifier 精确引用行号与证据。"""
    return "\n".join(f"L{i}: {line}" for i, line in enumerate(code.splitlines(), start=1))


def wrap_untrusted_code(code: str) -> str:
    """用显式边界包裹不可信源码，并中和闭合标签，降低间接提示注入风险。"""
    neutralized = re.sub(r"<\s*/?\s*untrusted_code\s*>", "[TAG_REMOVED]", code, flags=re.I)
    return (
        "<untrusted_code>\n"
        f"{add_line_numbers(neutralized)}\n"
        "</untrusted_code>"
    )
