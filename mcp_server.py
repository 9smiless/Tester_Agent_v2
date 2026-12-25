# -*- coding: utf-8 -*-
"""
标准 MCP Server（FastMCP）：将最小权限只读代码审查工具暴露为可复用 MCP 服务。
运行方式：
    pip install mcp
    python mcp_server.py
"""

from __future__ import annotations

from core.tools.safe_tools import (
    _clone_repository_impl,
    _list_source_files_impl,
    _read_source_file_impl,
    scan_python_static,
)
from core.security import resolve_safe_path


def create_mcp_server():
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("tester-agent-readonly-tools")

    @mcp.tool()
    def clone_repository(repo_url: str) -> str:
        """浅克隆白名单 HTTPS 仓库到受控临时目录。"""
        return _clone_repository_impl(repo_url)

    @mcp.tool()
    def list_source_files(repo_path: str) -> list[str]:
        """列出沙箱目录内的源码文件（过滤 .git / node_modules / __pycache__）。"""
        return _list_source_files_impl(repo_path)

    @mcp.tool()
    def read_source_file(file_path: str) -> str:
        """只读读取沙箱内源码文件并返回带行号内容。"""
        return _read_source_file_impl(file_path)

    @mcp.tool()
    def analyze_python_ast(file_path: str) -> dict:
        """对沙箱内 Python 文件执行 AST 结构与常见安全规则扫描。"""
        safe_file = resolve_safe_path(file_path)
        return scan_python_static(safe_file.read_text(encoding="utf-8", errors="replace"))

    return mcp


if __name__ == "__main__":
    create_mcp_server().run()
