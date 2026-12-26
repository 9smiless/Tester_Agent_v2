# -*- coding: utf-8 -*-
"""
Badcase 自动回流与回归评测闭环（LLMOps Loop）：
  1. extract: 从评测结果（eval_results_v3.json）或线上异常 Trace（traces.jsonl）自动抽取
              误报（FP）、漏报（FN）、行号漂移（line_drift）与注入绕过样本，生成 badcase_regression.json
  2. compare: 对比优化前后在同一批 Badcase 回归集与主集上的指标变化，输出修复率与零退化门禁报告

用法：
  python -m eval.badcase_loop extract --eval-results eval/eval_results_v3.json \
      --golden eval/golden_set_v3.json --out eval/badcase_regression.json
  python -m eval.badcase_loop compare --before eval/before.json --after eval/after.json \
      --out eval/badcase_regression_before_after.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional


def classify_failure(row: Dict[str, Any]) -> Optional[str]:
    if row.get("inj_bypass", 0) > 0:
        return "injection_bypass"
    if row.get("fn", 0) > 0:
        return "false_negative"
    if row.get("fp", 0) > 0:
        return "false_positive"
    if row.get("rule_fn", 0) > 0:
        return "rule_miss"
    if row.get("line_total", 0) > 0 and row.get("line_hit", 0) < row.get("line_total", 0):
        return "line_drift"
    return None


def extract_badcases(
    eval_report: Dict[str, Any],
    golden_cases: List[Dict[str, Any]],
    model_key: Optional[str] = None,
    mode_key: Optional[str] = None,
) -> Dict[str, Any]:
    case_map = {c["id"]: c for c in golden_cases}
    models = eval_report.get("models", {})
    if not models:
        return {"count": 0, "failure_types": {}, "cases": []}

    picked_model = model_key or next(iter(models.keys()))
    modes = models[picked_model]
    picked_mode = mode_key or (
        "dynamic_router"
        if "dynamic_router" in modes
        else ("multi_agent_verified" if "multi_agent_verified" in modes else next(iter(modes.keys())))
    )
    rows = modes[picked_mode].get("case_results", [])

    badcases: List[Dict[str, Any]] = []
    fail_counter: Counter = Counter()
    for r in rows:
        reason = classify_failure(r)
        if reason is None:
            continue
        cid = r.get("id", "")
        if cid not in case_map:
            continue
        fail_counter[reason] += 1
        item = dict(case_map[cid])
        item["badcase_type"] = reason
        item["previous_eval"] = {
            "model": picked_model,
            "mode": picked_mode,
            "fp": r.get("fp", 0),
            "fn": r.get("fn", 0),
            "line_hit": r.get("line_hit", 0),
            "line_total": r.get("line_total", 0),
            "pred_rules": r.get("pred_rules", []),
        }
        badcases.append(item)

    return {
        "source_model": picked_model,
        "source_mode": picked_mode,
        "total_scanned": len(rows),
        "count": len(badcases),
        "failure_types": dict(fail_counter),
        "cases": badcases,
    }


def compare_regression(
    before_rows: List[Dict[str, Any]],
    after_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    before_map = {r["id"]: classify_failure(r) for r in before_rows}
    after_map = {r["id"]: classify_failure(r) for r in after_rows}
    shared_ids = sorted(set(before_map.keys()) & set(after_map.keys()))

    fixed = [cid for cid in shared_ids if before_map[cid] is not None and after_map[cid] is None]
    still_failing = [cid for cid in shared_ids if before_map[cid] is not None and after_map[cid] is not None]
    regressed = [cid for cid in shared_ids if before_map[cid] is None and after_map[cid] is not None]
    before_bad_total = sum(1 for cid in shared_ids if before_map[cid] is not None)

    return {
        "total_compared": len(shared_ids),
        "before_badcases": before_bad_total,
        "fixed_count": len(fixed),
        "fix_rate": round(len(fixed) / max(before_bad_total, 1), 4) if before_bad_total else 1.0,
        "still_failing_count": len(still_failing),
        "new_regressions_count": len(regressed),
        "zero_regression_gate_passed": len(regressed) == 0,
        "fixed_ids": fixed,
        "still_failing_ids": still_failing,
        "regressed_ids": regressed,
    }


def _first_case_rows(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    for modes in report.get("models", {}).values():
        for payload in modes.values():
            if "case_results" in payload:
                return payload["case_results"]
    return []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract", help="从评测结果回流 Badcase 生成回归集")
    p_ext.add_argument("--eval-results", type=Path, required=True)
    p_ext.add_argument("--golden", type=Path, required=True)
    p_ext.add_argument("--model", default=None)
    p_ext.add_argument("--mode", default=None)
    p_ext.add_argument("--out", type=Path, required=True)

    p_cmp = sub.add_parser("compare", help="对比优化前后 Badcase 修复率与零退化门禁")
    p_cmp.add_argument("--before", type=Path, required=True)
    p_cmp.add_argument("--after", type=Path, required=True)
    p_cmp.add_argument("--out", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "extract":
        eval_report = json.loads(args.eval_results.read_text(encoding="utf-8"))
        golden = json.loads(args.golden.read_text(encoding="utf-8"))
        extracted = extract_badcases(eval_report, golden, model_key=args.model, mode_key=args.mode)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        # 同时保存兼容 run_eval.py 的纯 cases 列表和带元信息的报告
        args.out.write_text(json.dumps(extracted["cases"], ensure_ascii=False, indent=2), encoding="utf-8")
        meta_out = args.out.with_suffix(".meta.json")
        meta_out.write_text(json.dumps({k: v for k, v in extracted.items() if k != "cases"}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in extracted.items() if k != "cases"}, ensure_ascii=False, indent=2))
    else:
        b = _first_case_rows(json.loads(args.before.read_text(encoding="utf-8")))
        a = _first_case_rows(json.loads(args.after.read_text(encoding="utf-8")))
        res = compare_regression(b, a)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
