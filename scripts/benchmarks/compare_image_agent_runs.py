#!/usr/bin/env python3
"""成对比较新旧 Agent 答卷：质量、媒体召回、事件覆盖、成本与耗时。

只读取已有 run，不重新评分、不改 GT、不发模型请求。

matrix：
{
  "comparisons": [
    {"id": "D-ATM", "baseline_run": "/.../results/old", "candidate_run": "/.../results/new",
     "scoring": "atm_qs_v1", "cluster_key": "source_qa_id", "ni_margin": -0.02}
  ],
  "seed": 20261125,
  "bootstrap": 10000
}
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                if isinstance(item, dict):
                    rows.append(item)
    return rows


def _score(row: dict[str, Any]) -> float | None:
    for key in ("judge", "evidence_judge", "task_judge"):
        value = row.get(key)
        if isinstance(value, dict) and isinstance(value.get("score"), (int, float)):
            return float(value["score"]) / 2.0
    value = row.get("answer_quality")
    return float(value) if isinstance(value, (int, float)) else None


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return ordered[index]


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [value for row in rows if (value := _score(row)) is not None]
    recalls = [
        float(row["retrieval_recall"])
        for row in rows
        if isinstance(row.get("retrieval_recall"), (int, float))
    ]
    latency = [
        float(row["wall_clock_ms"])
        for row in rows
        if isinstance(row.get("wall_clock_ms"), (int, float))
    ]
    prompt = sum(
        int(item.get("prompt_tokens") or 0)
        for row in rows
        for item in (row.get("model_call_metrics") or [])
        if isinstance(item, dict)
    )
    completion = sum(
        int(item.get("completion_tokens") or 0)
        for row in rows
        for item in (row.get("model_call_metrics") or [])
        if isinstance(item, dict)
    )
    tool_calls = sum(len(row.get("tool_trace") or []) for row in rows)
    hidden = sum(
        1
        for row in rows
        for item in (row.get("model_call_metrics") or [])
        if isinstance(item, dict) and item.get("call_type") in {"runtime_judge", "faithfulness_judge", "claim_verifier"}
    )
    return {
        "n": len(rows),
        "scored": len(scores),
        "answer_quality": round(statistics.fmean(scores), 4) if scores else None,
        "retrieval_recall": round(statistics.fmean(recalls), 4) if recalls else None,
        "completion_rate": round(
            sum(1 for row in rows if row.get("turn_status") == "complete") / len(rows), 4
        )
        if rows else None,
        "p50_latency_ms": _pct(latency, 0.5),
        "p95_latency_ms": _pct(latency, 0.95),
        "tool_calls": tool_calls,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "runtime_judge_calls": hidden,
    }


def _pairs(
    baseline: list[dict[str, Any]], candidate: list[dict[str, Any]], cluster_key: str
) -> tuple[list[tuple[str, float, float]], int]:
    old = {str(row.get("qa_id")): row for row in baseline}
    new = {str(row.get("qa_id")): row for row in candidate}
    pairs: list[tuple[str, float, float]] = []
    missing = 0
    for qa_id, row in new.items():
        other = old.get(qa_id)
        if other is None:
            missing += 1
            continue
        left, right = _score(other), _score(row)
        if left is None or right is None:
            missing += 1
            continue
        cluster = str(row.get(cluster_key) or qa_id)
        pairs.append((cluster, left, right))
    return pairs, missing


def _bootstrap(
    pairs: list[tuple[str, float, float]], *, seed: int, draws: int
) -> dict[str, Any] | None:
    if not pairs:
        return None
    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for cluster, left, right in pairs:
        grouped[cluster].append((left, right))
    clusters = list(grouped)
    if len(clusters) < 2:
        return None
    random.seed(seed)
    deltas: list[float] = []
    for _ in range(draws):
        picked = [clusters[random.randrange(len(clusters))] for _ in clusters]
        diffs = [
            right - left
            for cluster in picked
            for left, right in grouped[cluster]
        ]
        deltas.append(statistics.fmean(diffs))
    deltas.sort()
    observed = statistics.fmean(right - left for _, left, right in pairs)
    return {
        "observed_delta": round(observed, 4),
        "lcb_95": round(deltas[int(0.025 * len(deltas))], 4),
        "ucb_95": round(deltas[int(0.975 * len(deltas)) - 1], 4),
        "clusters": len(clusters),
        "pairs": len(pairs),
        "draws": draws,
    }


def _decide(interval: dict[str, Any] | None, margin: float) -> str:
    if interval is None:
        return "not_estimable"
    if interval["ucb_95"] < margin:
        return "inferior"
    if interval["lcb_95"] > margin:
        return "non_inferior"
    return "inconclusive"


def _markdown(report: dict[str, Any]) -> str:
    lines = ["# 图片 Agent 成对比较", "", f"生成时间：{report['generated_at']}", ""]
    for item in report["comparisons"]:
        lines += [f"## {item['id']}", ""]
        if "error" in item:
            lines += [f"无法比较：{item['error']}", ""]
            continue
        base, cand = item["baseline"], item["candidate"]
        lines += [
            "| 指标 | 基线 | 候选 |",
            "|---|---:|---:|",
            f"| 回答质量 | {base['answer_quality']} | {cand['answer_quality']} |",
            f"| 媒体召回 | {base['retrieval_recall']} | {cand['retrieval_recall']} |",
            f"| 完成率 | {base['completion_rate']} | {cand['completion_rate']} |",
            f"| p95 延迟(ms) | {base['p95_latency_ms']} | {cand['p95_latency_ms']} |",
            f"| 工具调用 | {base['tool_calls']} | {cand['tool_calls']} |",
            f"| runtime judge | {base['runtime_judge_calls']} | {cand['runtime_judge_calls']} |",
            "",
        ]
        interval = item.get("paired")
        if interval is None:
            lines += ["配对区间：not_estimable（无有效配对或共享簇不足）", ""]
        else:
            lines += [
                f"配对差（新−旧）：{interval['observed_delta']}；"
                f"95% CI [{interval['lcb_95']}, {interval['ucb_95']}]；"
                f"簇 {interval['clusters']}，配对 {interval['pairs']}",
                f"非劣判定：**{item['decision']}**（margin {item['ni_margin']}）",
                "",
            ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    matrix = json.loads(Path(args.matrix).read_text(encoding="utf-8"))
    seed = int(matrix.get("seed") or 20261125)
    draws = int(matrix.get("bootstrap") or 10000)
    report: dict[str, Any] = {"generated_at": datetime.now(UTC).isoformat(), "comparisons": []}
    for item in matrix.get("comparisons") or []:
        entry: dict[str, Any] = {
            "id": str(item.get("id") or "comparison"),
            "ni_margin": float(item.get("ni_margin") or -0.02),
        }
        old_dir = Path(str(item.get("baseline_run") or ""))
        new_dir = Path(str(item.get("candidate_run") or ""))
        if not (old_dir / "results.jsonl").is_file() or not (new_dir / "results.jsonl").is_file():
            entry["error"] = "results.jsonl_missing"
            report["comparisons"].append(entry)
            continue
        baseline = _rows(old_dir / "results.jsonl")
        candidate = _rows(new_dir / "results.jsonl")
        entry["baseline"] = _summary(baseline)
        entry["candidate"] = _summary(candidate)
        pairs, missing = _pairs(baseline, candidate, str(item.get("cluster_key") or "source_qa_id"))
        entry["missing_pairs"] = missing
        entry["paired"] = _bootstrap(pairs, seed=seed, draws=draws)
        entry["decision"] = _decide(entry["paired"], entry["ni_margin"])
        report["comparisons"].append(entry)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    (out / "report.md").write_text(_markdown(report), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
