# -*- coding: utf-8 -*-
"""结构化审查结果与 HITL 自动修复补丁 Schema（兼容 Qwen3.5 qwen3_coder XML 工具调用字符串化数组）。"""

from __future__ import annotations

import json
from typing import Any, List, Literal
from pydantic import BaseModel, Field, field_validator


def _coerce_json_list(v: Any) -> Any:
    """兼容部分推理引擎（如 vLLM qwen3_coder）将 list 参数二次 JSON 字符串化的返回形态。"""
    if isinstance(v, str):
        try:
            parsed = json.loads(v)
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict):
                return [parsed]
        except Exception:
            return []
    return v if v is not None else []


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

    @field_validator("findings", mode="before")
    @classmethod
    def _v_findings(cls, v: Any) -> Any:
        return _coerce_json_list(v)


class VerifiedDecision(BaseModel):
    index: int = Field(description="待核验 finding 的下标")
    keep: bool = Field(description="证据确凿且确实存在风险则为 true，误报/幻觉则为 false")
    reason: str = Field(description="核验依据")


class VerifyOutput(BaseModel):
    decisions: List[VerifiedDecision] = Field(default_factory=list)

    @field_validator("decisions", mode="before")
    @classmethod
    def _v_decisions(cls, v: Any) -> Any:
        return _coerce_json_list(v)


class PatchProposal(BaseModel):
    finding_rule: str = Field(description="对应的高危漏洞规则名")
    line: int = Field(ge=1, description="待修复起始行号")
    original_snippet: str = Field(description="源码中原样出现的待替换代码片段")
    patched_snippet: str = Field(description="最小改动后的安全修复代码片段")
    explanation: str = Field(description="修复原理与潜在影响说明")


class PatchOutput(BaseModel):
    patches: List[PatchProposal] = Field(default_factory=list)

    @field_validator("patches", mode="before")
    @classmethod
    def _v_patches(cls, v: Any) -> Any:
        return _coerce_json_list(v)
