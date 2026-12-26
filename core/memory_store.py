# -*- coding: utf-8 -*-
"""
跨会话长期记忆存储（Project Long-Term Memory）：
  - 基于 Python 标准库 sqlite3（零外部依赖，本地/CI/PAI-DSW 开箱即用）
  - 按 project_id 持久化团队自定义代码规范与人工审批产生的豁免规则（allow / enforce）
  - 审查前自动格式化为确定性 Prefix 注入 Prompt（天然兼容 Prompt Caching）
  - 核验阶段自动过滤团队已明确豁免的规则并留存审计轨迹
"""

from __future__ import annotations

from contextlib import closing
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from config import settings


def _norm_rule(rule: str) -> str:
    return (rule or "").strip().lower().replace("-", "_").replace(" ", "_")


class ProjectMemoryStore:
    """线程安全 SQLite 长期记忆库：按项目维护自定义代码审查规范与豁免白名单。"""

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else settings.MEMORY_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS project_rules (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        project_id TEXT NOT NULL,
                        rule_name TEXT NOT NULL,
                        action TEXT NOT NULL CHECK(action IN ('allow', 'enforce')),
                        scope_pattern TEXT NOT NULL DEFAULT '*',
                        reason TEXT NOT NULL DEFAULT '',
                        source TEXT NOT NULL DEFAULT 'manual',
                        created_at REAL NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_project_rules_pid ON project_rules(project_id)"
                )

    def add_rule(
        self,
        project_id: str,
        rule_name: str,
        action: str = "allow",
        scope_pattern: str = "*",
        reason: str = "",
        source: str = "manual",
    ) -> Dict[str, Any]:
        if action not in {"allow", "enforce"}:
            raise ValueError(f"Unsupported memory rule action: {action}")
        norm = _norm_rule(rule_name)
        now = round(time.time(), 3)
        with self._lock, closing(self._connect()) as conn:
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO project_rules (project_id, rule_name, action, scope_pattern, reason, source, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (project_id.strip(), norm, action, scope_pattern.strip() or "*", reason.strip(), source, now),
                )
                rid = cur.lastrowid
        return {
            "id": rid,
            "project_id": project_id.strip(),
            "rule_name": norm,
            "action": action,
            "scope_pattern": scope_pattern.strip() or "*",
            "reason": reason.strip(),
            "source": source,
            "created_at": now,
        }

    def list_rules(self, project_id: str) -> List[Dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id, project_id, rule_name, action, scope_pattern, reason, source, created_at
                FROM project_rules
                WHERE project_id = ?
                ORDER BY id ASC
                """,
                (project_id.strip(),),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_rule(self, rule_id: int) -> bool:
        with self._lock, closing(self._connect()) as conn:
            with conn:
                cur = conn.execute("DELETE FROM project_rules WHERE id = ?", (rule_id,))
                return cur.rowcount > 0

    def format_rules_prompt(self, project_id: Optional[str]) -> str:
        """将项目规范格式化为稳定有序的 Prompt 块（利于 Prefix Caching 命中）。"""
        if not project_id:
            return ""
        rules = self.list_rules(project_id)
        if not rules:
            return ""
        lines = [f"【项目 `{project_id}` 长期代码规范与豁免记忆】"]
        for r in rules:
            verb = "允许豁免（不视为漏洞）" if r["action"] == "allow" else "强制严查（必须报告）"
            lines.append(
                f"- 规则 `{r['rule_name']}` | 策略: {verb} | 作用域: `{r['scope_pattern']}` | 说明: {r['reason']}"
            )
        return "\n".join(lines)

    def apply_exemptions(
        self,
        project_id: Optional[str],
        findings: Sequence[Dict[str, Any]],
        source_code: str = "",
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """根据项目长期记忆中的 allow 规则确定性过滤团队豁免项，并保留完整审计信息。"""
        if not project_id or not findings:
            return list(findings), []
        allow_rules = [r for r in self.list_rules(project_id) if r["action"] == "allow"]
        if not allow_rules:
            return list(findings), []

        src_lines = source_code.splitlines()
        kept: List[Dict[str, Any]] = []
        exempted: List[Dict[str, Any]] = []

        for f in findings:
            f_rule = _norm_rule(str(f.get("rule", "")))
            evidence = str(f.get("evidence", ""))
            ln = int(f.get("line", 0))
            line_text = src_lines[ln - 1] if 1 <= ln <= len(src_lines) else ""
            haystack = f"{evidence}\n{line_text}".lower()

            matched_rule = None
            for r in allow_rules:
                if r["rule_name"] != f_rule:
                    continue
                pat = r["scope_pattern"].lower()
                if pat == "*" or pat in haystack:
                    matched_rule = r
                    break

            if matched_rule is not None:
                item = dict(f)
                item["reject_reason"] = (
                    f"命中项目长期记忆豁免规则 #{matched_rule['id']} ({matched_rule['rule_name']}): "
                    f"{matched_rule['reason']}"
                )
                exempted.append(item)
            else:
                kept.append(dict(f))

        return kept, exempted
