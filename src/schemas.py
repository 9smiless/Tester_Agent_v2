# -*- coding: utf-8 -*-
"""结构化审查结果 Schema（强制 Reviewer 与 Verifier 输出可校验 JSON）。"""

from __future__ import annotations

from typing import List, Literal
from pydantic import BaseModel, Field


class Finding(BaseModel):
    category: Literal["security", "quality"] = Field(description="问题类别")
    rule: str = Field(description="简短问题标签，如 sql_injection / hardcoded_secret / bare_except")
    severity: Literal["high", "medium", "low"] = Field(description="严重等级")
    line: int = Field(ge=1, description="源码行号（必须严格来自 <untrusted_code> 中的 Lx 编号）")
    evidence: str = Field(description="从对应行原样摘录的代码片段")
    reason: str = Field(description="问题说明与风险")
    fix: str = Field(description="可执行修复建议")


class ReviewOutput(BaseModel):
    findings: List[Finding] = Field(default_factory=list)


class VerifiedDecision(BaseModel):
    index: int = Field(description="待核验 finding 的下标")
    keep: bool = Field(description="证据确凿且确实存在风险则为 true，误报/幻觉则为 false")
    reason: str = Field(description="核验依据")


class VerifyOutput(BaseModel):
    decisions: List[VerifiedDecision] = Field(default_factory=list)
