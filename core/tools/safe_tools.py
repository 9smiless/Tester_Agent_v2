# -*- coding: utf-8 -*-
"""
最小权限只读代码审查工具集（v2）：
  - 移除 v1 中 FileManagementToolkit(root_dir="") 暴露的 write/delete/move 等高危工具
  - 修复 v1 中 code_analysis_tools.py 未挂载、误带 self 参数与缺失依赖问题
  - 统一使用 core.security 的路径沙箱与 Git URL 白名单
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List

try:
    from langchain_core.tools import tool
except ImportError:
    def tool(fn):  # 允许仅使用 MCP 或离线单元测试时不强依赖 langchain_core
        return fn

from config import settings
from core.security import resolve_safe_path, safe_repo_dir, validate_git_url

_IGNORED_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "dist", "build"}
_CODE_EXTS = {".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".sql", ".yaml", ".yml", ".json"}
_SECRET_RE = re.compile(
    r"""(?i)(api[_-]?key|secret|password|passwd|token|redis://:[^@\s]+)\s*[:=]\s*['"][^'"]{4,}['"]"""
)
_REDIS_CRED_RE = re.compile(r"redis://:[^@\s]+@\d+\.\d+\.\d+\.\d+")


def _clone_repository_impl(repo_url: str) -> str:
    clean_url = validate_git_url(repo_url)
    target = safe_repo_dir(clean_url)
    settings.TEMP_DIR.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return f"仓库已存在: {target}"
    result = subprocess.run(
        ["git", "clone", "--depth", "1", "--", clean_url, str(target)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode != 0:
        return f"克隆失败: {result.stderr.strip()}"
    return f"仓库克隆成功: {target}"


def _list_source_files_impl(repo_path: str, max_files: int | None = None) -> List[str]:
    safe_dir = resolve_safe_path(repo_path)
    if not safe_dir.is_dir():
        raise NotADirectoryError(f"目录不存在: {safe_dir}")
    limit = max_files or settings.MAX_LISTED_FILES
    files: List[str] = []
    for root, dirs, filenames in os.walk(safe_dir):
        dirs[:] = sorted(d for d in dirs if d not in _IGNORED_DIRS)
        for name in sorted(filenames):
            p = Path(root) / name
            if p.suffix.lower() in _CODE_EXTS:
                files.append(str(p))
                if len(files) >= limit:
                    return files
    return files


def _read_source_file_impl(file_path: str) -> str:
    safe_file = resolve_safe_path(file_path)
    if not safe_file.is_file():
        raise FileNotFoundError(f"文件不存在: {safe_file}")
    size = safe_file.stat().st_size
    if size > settings.MAX_FILE_BYTES:
        raw = safe_file.read_text(encoding="utf-8", errors="replace")[: settings.MAX_FILE_BYTES]
        truncated = True
    else:
        raw = safe_file.read_text(encoding="utf-8", errors="replace")
        truncated = False
    numbered = "\n".join(f"L{i}: {line}" for i, line in enumerate(raw.splitlines(), start=1))
    if truncated:
        numbered += "\n...（文件超过大小上限，已截断）"
    return numbered


def scan_python_static(code: str) -> Dict[str, Any]:
    """
    静态 AST + 规则预扫描（确定性信号，供 Reviewer 辅助参考，不直接替代语义分析）：
      - 长函数、裸 except、常见危险调用（eval/exec/pickle/subprocess shell=True/weak md5）
      - 疑似硬编码密钥或带密码的 Redis URI
    """
    hints: List[Dict[str, Any]] = []
    functions: List[str] = []
    lines = code.splitlines()

    for lineno, line in enumerate(lines, start=1):
        if _SECRET_RE.search(line) or _REDIS_CRED_RE.search(line):
            hints.append({
                "line": lineno,
                "rule": "hardcoded_secret",
                "detail": "疑似硬编码密钥/密码/带认证信息的连接串",
            })

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"functions": [], "static_hints": hints, "ast_error": str(exc)}

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(node.name)
            if len(node.body) > 25:
                hints.append({
                    "line": node.lineno,
                    "rule": "long_function",
                    "detail": f"函数 '{node.name}' 语句数较多 ({len(node.body)})",
                })
        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            hints.append({
                "line": node.lineno,
                "rule": "bare_except",
                "detail": "裸 except 会吞掉系统退出与非预期异常",
            })
        elif isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name in {"eval", "exec"}:
                hints.append({"line": node.lineno, "rule": "dynamic_exec", "detail": f"调用危险函数 {fn_name}()"})
            elif fn_name in {"load", "loads"} and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id == "pickle":
                    hints.append({"line": node.lineno, "rule": "unsafe_deserialize", "detail": f"pickle.{fn_name} 存在反序列化 RCE 风险"})
            elif fn_name in {"md5", "sha1"}:
                hints.append({"line": node.lineno, "rule": "weak_hash", "detail": f"使用弱哈希 {fn_name}()"})
            elif fn_name in {"run", "Popen", "call"}:
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        hints.append({"line": node.lineno, "rule": "shell_injection", "detail": "subprocess 使用 shell=True"})
            elif fn_name == "execute":
                if node.args and isinstance(node.args[0], (ast.JoinedStr, ast.BinOp)):
                    hints.append({"line": node.lineno, "rule": "sql_injection", "detail": "SQL execute 直接拼接字符串或 f-string"})
            elif fn_name == "system" and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "os":
                hints.append({"line": node.lineno, "rule": "shell_injection", "detail": "os.system 存在命令注入风险"})
            elif fn_name == "load" and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "yaml":
                loader_is_safe = any(
                    kw.arg == "Loader" and isinstance(kw.value, ast.Attribute) and "Safe" in kw.value.attr
                    for kw in node.keywords
                )
                if not loader_is_safe:
                    hints.append({"line": node.lineno, "rule": "insecure_yaml", "detail": "yaml.load 未使用 SafeLoader 存在反序列化风险"})
            elif fn_name == "urlopen":
                hints.append({"line": node.lineno, "rule": "ssrf", "detail": "urlopen 调用需校验协议、域名白名单与内网 IP 防 SSRF"})
            elif fn_name == "fromstring" and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "ET":
                hints.append({"line": node.lineno, "rule": "xxe", "detail": "ElementTree.fromstring 处理不可信 XML 需防 XXE"})

    hints.sort(key=lambda x: x["line"])
    return {"functions": functions, "static_hints": hints, "ast_error": None}


@tool
def clone_repository(repo_url: str) -> str:
    """浅克隆白名单内的 HTTPS GitHub/Gitee 仓库到受控临时目录。"""
    try:
        return _clone_repository_impl(repo_url)
    except Exception as exc:
        return f"克隆被拒绝或失败: {exc}"


@tool
def list_source_files(repo_path: str) -> List[str] | str:
    """列出沙箱目录内的源码文件（自动过滤 .git / __pycache__ / node_modules / .venv）。"""
    try:
        return _list_source_files_impl(repo_path)
    except Exception as exc:
        return f"列出文件失败: {exc}"


@tool
def read_source_file(file_path: str) -> str:
    """只读读取沙箱内的代码文件并返回带行号内容（自动拦截敏感文件与越界路径）。"""
    try:
        return _read_source_file_impl(file_path)
    except Exception as exc:
        return f"读取文件失败: {exc}"


@tool
def analyze_python_ast(file_path: str) -> Dict[str, Any] | str:
    """对沙箱内的 Python 文件运行 AST 结构与安全规则预扫描。"""
    try:
        safe_file = resolve_safe_path(file_path)
        code = safe_file.read_text(encoding="utf-8", errors="replace")
        return scan_python_static(code)
    except Exception as exc:
        return f"静态分析失败: {exc}"


read_only_tools = [clone_repository, list_source_files, read_source_file, analyze_python_ast]
