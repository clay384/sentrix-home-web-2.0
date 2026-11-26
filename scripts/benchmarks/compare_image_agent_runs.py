#!/usr/bin/env python3
"""只读比较已有 Agent 答卷：图片旧口径、视频/ATM 正式评分、分区与身份检查。

脚本不重新评分、不改 GT、不发模型请求。两种输入模式：

1. **旧模式（兼容）**：``results.jsonl`` 里的通用 ``judge/evidence_judge/task_judge``
   或 ``answer_quality``。保留既有字段与判定，不能把它当 ATM 正式分数。
2. **ATM 模式**：读取 ``run.json`` 中冻结的 ``atm_qs_v1`` scoring batch 与
   ``scoring_results``，按 qa_id 分成 631 总集、581 图片、50 视频，报告
   **二元正确率**与**QS**（两个不同定义），并检查冻结身份。

matrix 示例：

{
  "mode": "atm",
  "scoring_profile": "atm_qs_v1",
  "qa_sets": {"full": ".../631.jsonl", "image": ".../581.jsonl", "video": ".../50.jsonl"},
  "expected": {"full": 631, "image": 581, "video": 50},
  "comparisons": [
    {"id": "image-581", "baseline_run": ".../old", "candidate_run": ".../new",
     "scoring_profile": "atm_qs_v1", "scoring_batch": "score-...",
     "baseline_scoring_batch": "score-...", "candidate_scoring_batch": "score-...",
     "cluster_key": "source_qa_id", "ni_margin": -0.02,
     "require_same_qa_set": false}
  ],
  "seed": 20261125,
  "bootstrap": 10000
}

``--config`` 可传 ``matrix.resolved.json``：缺省读取其中 ``qa`` 的题集路径/期望数量、
``evaluation`` 的评分 profile、``atm_input_version``、聚类键与非劣 margin。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ATM_PROFILE = "atm_qs_v1"
ATM_RULE_VERSION = "scoring-2026.11.12-v5"
PARTITIONS = ("full", "image", "video")
VIDEO_SOURCE_KINDS = frozenset({"video_group", "video_scene", "video_asset", "video_keyframe"})
_QA_REF_FIELDS = (
    "retrieval_media_refs",
    "answer_evidence_media_refs",
    "evidence_media_refs",
)


class CompareError(RuntimeError):
    """可报告的输入/身份错误；由 CLI 打印，不抛出堆栈。"""


def _rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                if isinstance(item, dict):
                    rows.append(item)
    return rows


def _committed_dir(run_dir: Path) -> Path:
    """长运行以 snapshot-commit 指针为准；缺失时回退旧根文件。"""
    pointer = run_dir / "snapshot-commit.json"
    if pointer.is_file():
        try:
            payload = json.loads(pointer.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
        generation = str(payload.get("generation") or "")
        if generation:
            candidate = run_dir / ".snapshots" / generation
            if (candidate / "run.json").is_file():
                return candidate
    return run_dir


def _results_path(run_dir: Path) -> Path:
    committed = _committed_dir(run_dir)
    path = committed / "results.jsonl"
    return path if path.is_file() else run_dir / "results.jsonl"


def _load_state(run_dir: Path) -> dict[str, Any] | None:
    path = _committed_dir(run_dir) / "run.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise CompareError(f"run.json 解析失败 {path}: {error}") from error
    if not isinstance(payload, dict):
        raise CompareError(f"run.json 顶层必须是对象: {path}")
    return payload


# ---------------------------------------------------------------------------
# 旧模式：通用分数字段（保留原行为）
# ---------------------------------------------------------------------------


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
        if isinstance(item, dict)
        and item.get("call_type") in {"runtime_judge", "faithfulness_judge", "claim_verifier"}
    )
    return {
        "n": len(rows),
        "scored": len(scores),
        "answer_quality": round(statistics.fmean(scores), 4) if scores else None,
        "retrieval_recall": round(statistics.fmean(recalls), 4) if recalls else None,
        "completion_rate": round(
            sum(1 for row in rows if row.get("turn_status") == "complete") / len(rows), 4
        )
        if rows
        else None,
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
        diffs = [right - left for cluster in picked for left, right in grouped[cluster]]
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


def _legacy_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Agent 成对比较（旧版通用评分）",
        "",
        f"生成时间：{report['generated_at']}",
        "",
    ]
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


# ---------------------------------------------------------------------------
# ATM 模式：冻结 atm_qs_v1 批次、分区、身份与媒体 root
# ---------------------------------------------------------------------------


def _dig(value: Any, dotted: str, default: Any = None) -> Any:
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def _batch_signature(batch: dict[str, Any]) -> str:
    return json.dumps(
        {
            "profile_id": batch.get("profile_id"),
            "rule_version": batch.get("rule_version"),
            "config": batch.get("config"),
            "judge": {
                key: (batch.get("judge") or {}).get(key) for key in ("provider_id", "model", "url")
            },
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _select_atm_batch(
    state: dict[str, Any], *, batch_id: str, label: str, profile: str
) -> dict[str, Any]:
    batches = [
        batch
        for batch in state.get("scoring_batches") or []
        if isinstance(batch, dict) and batch.get("profile_id") == profile
    ]
    if not batches:
        raise CompareError(f"{label} 没有 {profile} scoring batch")
    if batch_id:
        match = next((batch for batch in batches if batch.get("batch_id") == batch_id), None)
        if match is None:
            raise CompareError(f"{label} 找不到 scoring batch {batch_id}")
        return match
    signatures = {_batch_signature(batch) for batch in batches}
    if len(signatures) > 1:
        raise CompareError(
            f"{label} 有 {len(batches)} 个不同的 {profile} batch；"
            "请用 scoring_batch / baseline_scoring_batch / candidate_scoring_batch 显式冻结"
        )
    return batches[-1]


def _qa_rows(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = (state.get("qa_snapshot") or {}).get("rows") or []
    return {
        str(row["qa_id"]): row
        for row in rows
        if isinstance(row, dict) and row.get("qa_id") is not None
    }


def _items(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(item["qa_id"]): item
        for item in state.get("items") or []
        if isinstance(item, dict) and item.get("qa_id") is not None
    }


def _evaluation(row: dict[str, Any]) -> dict[str, Any]:
    value = row.get("evaluation")
    return value if isinstance(value, dict) else {}


def _evaluation_turn(row: dict[str, Any]) -> int:
    definition = _evaluation(row)
    value = definition.get("applies_to_turn")
    if type(value) is int and value >= 0:
        return value
    return max(0, len(row.get("conversation") or []) - 1)


def _result_key(batch_id: str, qa_id: str, turn: int) -> str:
    return f"{batch_id}:{qa_id}:{turn}"


def _valid_atm(result: dict[str, Any]) -> bool:
    """按冻结 atm_qs_v1 定义：总分为 1；list 为 Jaccard，其余 0/1。"""
    if not isinstance(result, dict) or result.get("status") != "completed":
        return False
    score = result.get("score")
    if type(score) not in (int, float) or not math.isfinite(score):
        return False
    if result.get("max_score") != 1 or not 0 <= score <= 1:
        return False
    purpose = str(result.get("purpose") or "")
    return purpose == "list" or score in {0, 1}


def _atm_result(
    state: dict[str, Any], batch: dict[str, Any], qa_id: str, row: dict[str, Any]
) -> dict[str, Any]:
    turn = _evaluation_turn(row)
    key = _result_key(str(batch["batch_id"]), qa_id, turn)
    value = (state.get("scoring_results") or {}).get(key)
    result = value if isinstance(value, dict) else {}
    return {
        "qa_id": qa_id,
        "turn": turn,
        "key": key,
        "present": isinstance(value, dict),
        "status": str(result.get("status") or "not_collected"),
        "purpose": str(result.get("purpose") or ""),
        "score": result.get("score"),
        "valid": _valid_atm(result),
        "reason": str(result.get("reason") or ""),
    }


def _row_modality(row: dict[str, Any]) -> str:
    refs: list[dict[str, Any]] = []
    for holder in (row, *((row.get("conversation") or []))):
        if not isinstance(holder, dict):
            continue
        for field in _QA_REF_FIELDS:
            for ref in holder.get(field) or []:
                if isinstance(ref, dict):
                    refs.append(ref)
        for ref in (_evaluation(holder).get("target_media_refs") or []):
            if isinstance(ref, dict):
                refs.append(ref)
    kinds = {str(ref.get("media_type") or "") for ref in refs}
    if "video" in kinds:
        return "video"
    if "image" in kinds:
        return "image"
    return "unknown"


def _read_qa_ids(path: Path) -> list[str]:
    if not path.is_file():
        raise CompareError(f"题集文件不存在: {path}")
    ids: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise CompareError(f"题集第 {number} 行解析失败 {path}: {error}") from error
            if not isinstance(row, dict) or row.get("qa_id") is None:
                raise CompareError(f"题集第 {number} 行缺少 qa_id: {path}")
            ids.append(str(row["qa_id"]))
    return ids


def _qa_config(config: dict[str, Any] | None, entry: dict[str, Any]) -> dict[str, Any]:
    qa = (config or {}).get("qa") or {}
    evaluation = (config or {}).get("evaluation") or {}
    sets = entry.get("qa_sets") if isinstance(entry.get("qa_sets"), dict) else {}
    paths = {
        "full": sets.get("full") or qa.get("full_path"),
        "image": sets.get("image") or qa.get("image_path"),
        "video": sets.get("video") or qa.get("video_path"),
    }
    qa_expected = qa.get("expected") if isinstance(qa.get("expected"), dict) else {}
    entry_expected = entry.get("expected") if isinstance(entry.get("expected"), dict) else {}
    expected = {**qa_expected, **entry_expected}
    return {
        "paths": {name: (str(value) if value else None) for name, value in paths.items()},
        "expected": {
            name: int(value)
            for name, value in expected.items()
            if name in PARTITIONS and type(value) is int
        },
        "names": {
            "full": qa.get("full_set"),
            "image": qa.get("image_set"),
            "video": qa.get("video_set"),
        },
        "full_sha256": qa.get("full_sha256"),
        "profile": entry.get("scoring_profile")
        or (evaluation.get("scoring_profiles") or [ATM_PROFILE])[0],
        "atm_input_version": evaluation.get("atm_input_version"),
        "cluster_key": entry.get("cluster_key") or evaluation.get("cluster_key") or "source_qa_id",
        "ni_margin": float(
            entry.get("ni_margin", evaluation.get("image_non_inferiority_margin", -0.02))
        ),
    }


def _partition_ids(
    state: dict[str, Any], qa_config: dict[str, Any]
) -> tuple[dict[str, list[str]], str]:
    paths = {name: Path(value) for name, value in qa_config["paths"].items() if value}
    if paths:
        explicit = {name: _read_qa_ids(path) for name, path in paths.items()}
        if "full" not in explicit:
            merged: list[str] = []
            for name in ("image", "video"):
                for qa_id in explicit.get(name, []):
                    if qa_id not in merged:
                        merged.append(qa_id)
            explicit["full"] = merged
        full = explicit["full"]
        if "video" not in explicit:
            rows = _qa_rows(state)
            explicit["video"] = [
                qa_id for qa_id in full if qa_id in rows and _row_modality(rows[qa_id]) == "video"
            ]
        video_set = set(explicit["video"])
        if "image" not in explicit:
            explicit["image"] = [qa_id for qa_id in full if qa_id not in video_set]
        return {name: explicit[name] for name in PARTITIONS}, "qa_sets"
    rows = _qa_rows(state)
    full = list(rows)
    video = [qa_id for qa_id in full if _row_modality(rows[qa_id]) == "video"]
    video_set = set(video)
    image = [qa_id for qa_id in full if qa_id not in video_set]
    return {"full": full, "image": image, "video": video}, "run_qa_snapshot"


def _partition_checks(
    partitions: dict[str, list[str]],
    expected: dict[str, int],
    source: str,
) -> dict[str, Any]:
    sets = {name: set(values) for name, values in partitions.items()}
    duplicates = {
        name: len(values) - len(set(values)) for name, values in partitions.items()
    }
    overlap = sorted(sets["image"] & sets["video"])
    union = sets["image"] | sets["video"]
    missing_from_full = sorted(union - sets["full"])
    not_in_partitions = sorted(sets["full"] - union)
    size_checks = {
        name: {
            "expected": expected.get(name),
            "actual": len(sets[name]),
            "ok": expected.get(name) is None or expected.get(name) == len(sets[name]),
        }
        for name in PARTITIONS
    }
    ok = (
        not overlap
        and not missing_from_full
        and not not_in_partitions
        and all(value == 0 for value in duplicates.values())
        and all(item["ok"] for item in size_checks.values())
    )
    return {
        "source": source,
        "ok": ok,
        "image_video_overlap": overlap,
        "union_not_in_full": missing_from_full,
        "full_not_in_partitions": not_in_partitions,
        "duplicates": duplicates,
        "size_checks": size_checks,
        "note": (
            "视频与图片分区不得相交，二者并集必须等于总集；"
            "缺失只报告，不补 0。"
        ),
    }


def _atm_summary(
    state: dict[str, Any],
    batch: dict[str, Any],
    qa_ids: list[str],
) -> dict[str, Any]:
    rows = _qa_rows(state)
    items = _items(state)
    present_rows = 0
    missing_rows: list[str] = []
    missing_answers: list[str] = []
    valid: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    unscored: list[str] = []
    for qa_id in qa_ids:
        row = rows.get(qa_id)
        if row is None:
            missing_rows.append(qa_id)
            continue
        present_rows += 1
        if qa_id not in items:
            missing_answers.append(qa_id)
            continue
        result = _atm_result(state, batch, qa_id, row)
        if result["valid"]:
            valid.append(result)
        elif result["present"]:
            invalid.append(result)
        else:
            unscored.append(qa_id)
    scores = [float(result["score"]) for result in valid]
    correct = sum(1 for score in scores if score == 1)
    by_purpose: dict[str, dict[str, Any]] = {}
    for result in valid:
        purpose = result["purpose"] or "unknown"
        entry = by_purpose.setdefault(
            purpose, {"valid": 0, "binary_correct": 0, "scores": []}
        )
        entry["valid"] += 1
        entry["binary_correct"] += 1 if float(result["score"]) == 1 else 0
        entry["scores"].append(float(result["score"]))
    for entry in by_purpose.values():
        entry["qs"] = round(statistics.fmean(entry.pop("scores")), 4)
        entry["binary_accuracy"] = round(entry["binary_correct"] / entry["valid"], 4)
    return {
        "qa_set_expected": len(qa_ids),
        "rows_present": present_rows,
        "missing_rows": len(missing_rows),
        "missing_row_ids": missing_rows[:50],
        "missing_answers": len(missing_answers),
        "missing_answer_ids": missing_answers[:50],
        "invalid_scores": len(invalid),
        "invalid_score_ids": [result["qa_id"] for result in invalid][:50],
        "invalid_details": [
            {
                "qa_id": result["qa_id"],
                "status": result["status"],
                "purpose": result["purpose"],
                "reason": result["reason"][:200],
            }
            for result in invalid
        ][:50],
        "unscored": len(unscored),
        "scored_valid": len(valid),
        "coverage": round(len(valid) / len(qa_ids), 4) if qa_ids else None,
        "binary_correct": correct,
        "binary_accuracy": round(correct / len(valid), 4) if valid else None,
        "qs": round(statistics.fmean(scores), 4) if scores else None,
        "by_purpose": by_purpose,
        "definitions": {
            "binary_accuracy": (
                "有效评分中 score==1 的占比；"
                "list 只有 Jaccard 恰为 1 才算全对。"
            ),
            "qs": (
                "有效评分的均值；choice/number/open 为 0/1，"
                "list 为 Jaccard，逐题等权。"
            ),
            "denominator": (
                "missing/invalid/unscored 被排除并单列，不得当 0 或假通过。"
            ),
        },
        "score_source": {
            "profile": batch.get("profile_id"),
            "batch_id": batch.get("batch_id"),
            "rule_version": batch.get("rule_version"),
        },
    }


def _batch_identity(state: dict[str, Any], batch: dict[str, Any]) -> dict[str, Any]:
    config = batch.get("config") or {}
    judge = batch.get("judge") or {}
    snapshot = state.get("qa_snapshot") or {}
    runtime = state.get("runtime_snapshot") or {}
    return {
        "run_id": state.get("run_id"),
        "qa_set": snapshot.get("qa_set") or state.get("qa_set"),
        "qa_definition_sha256": batch.get("qa_definition_sha256"),
        "qa_snapshot_sha256": batch.get("qa_snapshot_sha256"),
        "build_revision": state.get("build_revision") or runtime.get("build_revision"),
        "dirty_sha256": state.get("dirty_sha256") or runtime.get("dirty_sha256"),
        "model_identity": state.get("model_identity") or runtime.get("model_identity") or {},
        "batch": {
            "batch_id": batch.get("batch_id"),
            "profile_id": batch.get("profile_id"),
            "rule_version": batch.get("rule_version"),
            "atm_input_version": config.get("atm_input_version"),
            "use_gt_images": config.get("use_gt_images"),
            "use_gt_metadata": config.get("use_gt_metadata"),
            "gt_metadata_mode": config.get("gt_metadata_mode"),
        },
        "judge": {
            "provider_id": judge.get("provider_id"),
            "model": judge.get("model"),
            "url": judge.get("url"),
        },
    }


def _identity_checks(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    expected_profile: str,
    expected_input_version: str | None,
    expected_judge_model: str | None,
    require_same_qa_set: bool,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add(
        field: str,
        left: Any,
        right: Any,
        *,
        critical: bool,
        note: str = "",
    ) -> None:
        checks.append(
            {
                "field": field,
                "baseline": left,
                "candidate": right,
                "ok": left == right,
                "critical": critical,
                "note": note,
            }
        )

    base_batch = baseline.get("batch") or {}
    cand_batch = candidate.get("batch") or {}
    add("profile_id", base_batch.get("profile_id"), expected_profile, critical=True)
    add("candidate_profile_id", cand_batch.get("profile_id"), expected_profile, critical=True)
    add(
        "rule_version",
        base_batch.get("rule_version"),
        cand_batch.get("rule_version"),
        critical=True,
    )
    add(
        "atm_input_version",
        base_batch.get("atm_input_version"),
        cand_batch.get("atm_input_version"),
        critical=True,
    )
    add(
        "use_gt_images",
        base_batch.get("use_gt_images"),
        cand_batch.get("use_gt_images"),
        critical=True,
    )
    add(
        "use_gt_metadata",
        base_batch.get("use_gt_metadata"),
        cand_batch.get("use_gt_metadata"),
        critical=True,
    )
    add(
        "judge_model",
        (baseline.get("judge") or {}).get("model"),
        (candidate.get("judge") or {}).get("model"),
        critical=True,
    )
    add(
        "judge_url",
        (baseline.get("judge") or {}).get("url"),
        (candidate.get("judge") or {}).get("url"),
        critical=False,
        note="同一模型不同端点只报告，不单独阻断；需人工确认端点身份。",
    )
    add(
        "qa_definition_sha256",
        baseline.get("qa_definition_sha256"),
        candidate.get("qa_definition_sha256"),
        critical=require_same_qa_set,
        note="" if require_same_qa_set else "题集不同（如 581 基线对 631 候选）时仅报告。",
    )
    if expected_input_version:
        add(
            "expected_atm_input_version",
            expected_input_version,
            cand_batch.get("atm_input_version"),
            critical=True,
        )
    if expected_judge_model:
        add(
            "expected_judge_model",
            expected_judge_model,
            (candidate.get("judge") or {}).get("model"),
            critical=True,
        )
    comparable = all(check["ok"] for check in checks if check["critical"])
    return {
        "comparable": comparable,
        "require_same_qa_set": require_same_qa_set,
        "checks": checks,
        "baseline": baseline,
        "candidate": candidate,
        "note": (
            "关键评分身份必须一致；构建 revision 不作为必等项，"
            "因基线/候选可能有意不同。"
        ),
    }


def _media_summary(state: dict[str, Any], qa_ids: list[str]) -> dict[str, Any]:
    items = _items(state)
    image_refs = 0
    video_refs = 0
    keyframes: set[str] = set()
    roots: dict[str, int] = {}
    items_with_video = 0
    for qa_id in qa_ids:
        item = items.get(qa_id)
        if not item:
            continue
        has_video = False
        for ref in item.get("predicted_media") or []:
            if not isinstance(ref, dict):
                continue
            kind = str(ref.get("media_type") or "")
            if kind == "image":
                image_refs += 1
            elif kind == "video":
                video_refs += 1
                has_video = True
                root = str(ref.get("asset_id") or ref.get("media_id") or "")
                if root:
                    roots[root] = roots.get(root, 0) + 1
                frame = ref.get("source_keyframe_asset_id")
                if frame:
                    keyframes.add(str(frame))
        if has_video:
            items_with_video += 1
    ordered = sorted(roots.items(), key=lambda pair: (-pair[1], pair[0]))
    return {
        "items_with_video_delivery": items_with_video,
        "delivered_image_refs": image_refs,
        "delivered_video_refs": video_refs,
        "video_root_media": len(roots),
        "keyframe_refs_collapsed": len(keyframes),
        "duplicate_video_refs_by_root": video_refs - len(roots),
        "roots": [{"root": root, "deliveries": count} for root, count in ordered[:50]],
        "roots_truncated": len(ordered) > 50,
        "note": (
            "视频按 root（父视频 asset_id/media_id）去重；"
            "关键帧不另算一组。图片与视频分列。"
        ),
    }


def _pairs_for_partition(
    baseline_state: dict[str, Any],
    candidate_state: dict[str, Any],
    baseline_batch: dict[str, Any],
    candidate_batch: dict[str, Any],
    qa_ids: list[str],
    *,
    cluster_key: str,
    seed: int,
    draws: int,
) -> dict[str, Any]:
    base_rows = _qa_rows(baseline_state)
    cand_rows = _qa_rows(candidate_state)
    score_pairs: list[tuple[str, float, float]] = []
    binary_pairs: list[tuple[str, float, float]] = []
    unpaired = 0
    n01 = 0
    n10 = 0
    for qa_id in qa_ids:
        base_row = base_rows.get(qa_id)
        cand_row = cand_rows.get(qa_id)
        if base_row is None or cand_row is None:
            unpaired += 1
            continue
        base_result = _atm_result(baseline_state, baseline_batch, qa_id, base_row)
        cand_result = _atm_result(candidate_state, candidate_batch, qa_id, cand_row)
        if not base_result["valid"] or not cand_result["valid"]:
            unpaired += 1
            continue
        cluster = str(
            cand_row.get(cluster_key) or base_row.get(cluster_key) or qa_id
        )
        if not cluster:
            cluster = qa_id
        left = float(base_result["score"])
        right = float(cand_result["score"])
        score_pairs.append((cluster, left, right))
        left_bit = 1.0 if left == 1 else 0.0
        right_bit = 1.0 if right == 1 else 0.0
        binary_pairs.append((cluster, left_bit, right_bit))
        if left_bit == 0 and right_bit == 1:
            n01 += 1
        elif left_bit == 1 and right_bit == 0:
            n10 += 1
    mcnemar_n = n01 + n10
    if mcnemar_n:
        tail = sum(
            math.comb(mcnemar_n, index) for index in range(min(n01, n10) + 1)
        ) / (2**mcnemar_n)
        p_value: float | None = min(1.0, 2 * tail)
    else:
        p_value = None
    return {
        "pairs": len(score_pairs),
        "unpaired_or_invalid": unpaired,
        "qs_delta": _bootstrap(score_pairs, seed=seed, draws=draws),
        "binary_delta": _bootstrap(binary_pairs, seed=seed, draws=draws),
        "mcnemar": {
            "baseline_wrong_candidate_correct": n01,
            "baseline_correct_candidate_wrong": n10,
            "discordant": mcnemar_n,
            "p_value_exact_two_sided": round(p_value, 6) if p_value is not None else None,
        },
        "note": "只配对两边都有效的同一 qa_id；缺失/无效不参与配对，也不当 0。",
    }


def _applicability(declared_qa_set: Any, names: dict[str, Any]) -> dict[str, bool]:
    """按 run 声明的题集标记哪些分区真正适用；缺席不是失败，也不能当 0。"""
    declared = str(declared_qa_set or "")
    if declared and declared == str(names.get("image") or ""):
        return {"full": False, "image": True, "video": False}
    if declared and declared == str(names.get("video") or ""):
        return {"full": False, "image": False, "video": True}
    return {"full": True, "image": True, "video": True}


def _decide_partition(
    name: str,
    paired: dict[str, Any] | None,
    *,
    identity_ok: bool,
    baseline_applicable: bool,
    candidate_applicable: bool,
    margin: float,
) -> str:
    if not identity_ok:
        return "identity_mismatch"
    if name != "full" and not (baseline_applicable and candidate_applicable):
        return "not_estimable"
    if not paired:
        return "not_estimable"
    interval = paired.get("qs_delta")
    if interval is None:
        return "not_estimable"
    if name == "image":
        return _decide(interval, margin)
    if name == "video":
        observed = interval["observed_delta"]
        if observed > 0:
            return (
                "positive_observed"
                if interval["lcb_95"] > 0
                else "positive_observed_uncertain"
            )
        if observed < 0:
            return "negative_observed" if interval["ucb_95"] < 0 else "negative_observed_uncertain"
        return "no_observed_difference"
    return "report_only"


def _atm_comparison(
    entry: dict[str, Any],
    *,
    config: dict[str, Any] | None,
    seed: int,
    draws: int,
) -> dict[str, Any]:
    qa_config = _qa_config(config, entry)
    profile = str(qa_config["profile"])
    baseline_dir = _baseline_dir(entry)
    candidate_dir = Path(str(entry.get("candidate_run") or ""))
    baseline_state = _load_state(baseline_dir)
    candidate_state = _load_state(candidate_dir)
    if baseline_state is None or candidate_state is None:
        raise CompareError("ATM 模式需要 baseline_run 和 candidate_run 下都有 run.json")
    baseline_batch = _select_atm_batch(
        baseline_state,
        batch_id=str(entry.get("baseline_scoring_batch") or entry.get("scoring_batch") or ""),
        label="baseline",
        profile=profile,
    )
    candidate_batch = _select_atm_batch(
        candidate_state,
        batch_id=str(entry.get("candidate_scoring_batch") or entry.get("scoring_batch") or ""),
        label="candidate",
        profile=profile,
    )
    partitions, partition_source = _partition_ids(candidate_state, qa_config)
    checks = _partition_checks(partitions, qa_config["expected"], partition_source)
    baseline_identity = _batch_identity(baseline_state, baseline_batch)
    candidate_identity = _batch_identity(candidate_state, candidate_batch)
    identity = _identity_checks(
        baseline_identity,
        candidate_identity,
        expected_profile=profile,
        expected_input_version=qa_config.get("atm_input_version"),
        expected_judge_model=str(_dig(config or {}, "identity.judge.model") or "") or None,
        require_same_qa_set=bool(entry.get("require_same_qa_set")),
    )
    baseline_summaries = {
        name: _atm_summary(baseline_state, baseline_batch, ids)
        for name, ids in partitions.items()
    }
    candidate_summaries = {
        name: _atm_summary(candidate_state, candidate_batch, ids)
        for name, ids in partitions.items()
    }
    base_applicable = _applicability(baseline_identity.get("qa_set"), qa_config["names"])
    cand_applicable = _applicability(candidate_identity.get("qa_set"), qa_config["names"])
    for name in PARTITIONS:
        baseline_summaries[name]["applicable"] = base_applicable[name]
        candidate_summaries[name]["applicable"] = cand_applicable[name]
    paired = {
        name: _pairs_for_partition(
            baseline_state,
            candidate_state,
            baseline_batch,
            candidate_batch,
            ids,
            cluster_key=str(qa_config["cluster_key"]),
            seed=seed,
            draws=draws,
        )
        for name, ids in partitions.items()
    }
    decisions = {
        name: _decide_partition(
            name,
            paired[name],
            identity_ok=bool(identity["comparable"]),
            baseline_applicable=base_applicable[name],
            candidate_applicable=cand_applicable[name],
            margin=float(qa_config["ni_margin"]),
        )
        for name in PARTITIONS
    }
    return {
        "id": str(entry.get("id") or "atm-comparison"),
        "mode": "atm",
        "scoring_profile": profile,
        "scoring_rule_version": ATM_RULE_VERSION,
        "scoring_batch": {
            "baseline": baseline_batch.get("batch_id"),
            "candidate": candidate_batch.get("batch_id"),
        },
        "qa_sets": {
            "source": partition_source,
            "paths": qa_config["paths"],
            "expected": qa_config["expected"],
            "names": qa_config["names"],
            "full_sha256": qa_config["full_sha256"],
            "cluster_key": qa_config["cluster_key"],
            "image_non_inferiority_margin": qa_config["ni_margin"],
        },
        "partition_checks": checks,
        "identity": identity,
        "baseline": {
            "run_dir": str(baseline_dir),
            "partitions": baseline_summaries,
            "media": {
                "full": _media_summary(baseline_state, partitions["full"]),
                "image": _media_summary(baseline_state, partitions["image"]),
                "video": _media_summary(baseline_state, partitions["video"]),
            },
        },
        "candidate": {
            "run_dir": str(candidate_dir),
            "partitions": candidate_summaries,
            "media": {
                "full": _media_summary(candidate_state, partitions["full"]),
                "image": _media_summary(candidate_state, partitions["image"]),
                "video": _media_summary(candidate_state, partitions["video"]),
            },
        },
        "paired": paired,
        "decisions": decisions,
        "notes": [
            "QS 与二元正确率是两个定义，不能互相替代；均只覆盖有效评分。",
            "缺失题、无效评分、未评分不补 0，不把技术失败当模型答错。",
            "视频 50 题一题约 2 个百分点，必须同时报告正确题数与区间。",
            "无有效视频基线时只报绝对成绩，不宣称提升已证明。",
        ],
    }


def _baseline_dir(entry: dict[str, Any]) -> Path:
    for key in ("baseline_run", "baseline_run_dir"):
        value = entry.get(key)
        if value:
            return Path(str(value))
    raise CompareError("comparison 缺少 baseline_run")


def _format_interval(interval: dict[str, Any] | None) -> str:
    if interval is None:
        return "not_estimable"
    return (
        f"{interval['observed_delta']} "
        f"[{interval['lcb_95']}, {interval['ucb_95']}]"
    )


def _atm_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# 视频/ATM 只读比较",
        "",
        f"生成时间：{report['generated_at']}",
        "",
        "只读取已有答卷与冻结评分批次，不重新评分。",
        "QS 与二元正确率定义不同，见下。",
        "",
    ]
    for item in report["comparisons"]:
        lines += [f"## {item['id']}", ""]
        if "error" in item:
            lines += [f"无法比较：{item['error']}", ""]
            continue
        if item.get("mode") != "atm":
            lines.append("旧模式条目，请见 report.json 的 baseline/candidate 汇总。")
            lines.append("")
            continue
        identity = item["identity"]
        lines += [
            f"评分 profile：{item['scoring_profile']}；规则：{item['scoring_rule_version']}",
            "冻结 batch：基线 "
            f"{item['scoring_batch']['baseline']}；"
            f"候选 {item['scoring_batch']['candidate']}",
            f"冻结身份可比：**{identity['comparable']}**",
            "",
            "| 身份字段 | 基线 | 候选 | 通过 | 关键 |",
            "|---|---|---|---|---|",
        ]
        for check in identity["checks"]:
            lines.append(
                "| {field} | {left} | {right} | {ok} | {critical} |".format(
                    field=check["field"],
                    left=str(check["baseline"]).replace("|", "/"),
                    right=str(check["candidate"]).replace("|", "/"),
                    ok=check["ok"],
                    critical=check["critical"],
                )
            )
        lines += ["", "### 分区", ""]
        lines += [
            "| 分区 | 适用(基/候) | 应有 | 基线运行/有效 | 候选运行/有效 |"
            " 缺失 | 无效 | 未评分 | 基线二元 | 候选二元 | 基线QS | 候选QS |"
            " 配对QS差 [95% CI] | 判定 |",
            "|---|---|---:|---|---:|---:|---:|---:|---|---|---|---|---|---|",
        ]
        for name in PARTITIONS:
            base = item["baseline"]["partitions"][name]
            cand = item["candidate"]["partitions"][name]
            pair = item["paired"][name]
            lines.append(
                (
                    "| {name} | {ba}/{ca} | {expected} | {br}/{bv} | {cr}/{cv} |"
                    " {missing} | {invalid} | {unscored} | {bb} | {cb} |"
                    " {bq} | {cq} | {delta} | {decision} |"
                ).format(
                    name=name,
                    ba=base.get("applicable"),
                    ca=cand.get("applicable"),
                    expected=cand["qa_set_expected"],
                    br=base["rows_present"],
                    bv=base["scored_valid"],
                    cr=cand["rows_present"],
                    cv=cand["scored_valid"],
                    missing=f"{base['missing_rows']}/{cand['missing_rows']}",
                    invalid=f"{base['invalid_scores']}/{cand['invalid_scores']}",
                    unscored=f"{base['unscored']}/{cand['unscored']}",
                    bb=base["binary_accuracy"],
                    cb=cand["binary_accuracy"],
                    bq=base["qs"],
                    cq=cand["qs"],
                    delta=_format_interval(pair.get("qs_delta")),
                    decision=item["decisions"][name],
                )
            )
        lines += [
            "",
            "定义：二元正确率 = 有效评分中 score==1 的占比（list 需 Jaccard=1）；",
            "QS = 有效评分均值（choice/number/open 为 0/1，list 为 Jaccard，逐题等权）。",
            "缺失/无效/未评分单列，不补 0。",
            "",
            "### 视频 root 媒体",
            "",
            "| 侧 | 交付视频题数 | 视频引用 | root 媒体 | 关键帧折叠 | 图片引用 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for side in ("baseline", "candidate"):
            media = item[side]["media"]["video"]
            lines.append(
                "| {side} | {items} | {refs} | {roots} | {frames} | {images} |".format(
                    side=side,
                    items=media["items_with_video_delivery"],
                    refs=media["delivered_video_refs"],
                    roots=media["video_root_media"],
                    frames=media["keyframe_refs_collapsed"],
                    images=media["delivered_image_refs"],
                )
            )
        lines += [
            "",
            "视频媒体按 root 去重；关键帧不另算一组。",
            "",
            "### 配对与二元检验",
            "",
        ]
        for name in PARTITIONS:
            pair = item["paired"][name]
            mcnemar = pair["mcnemar"]
            lines.append(
                f"- {name}：配对 {pair['pairs']}，未配对/无效 {pair['unpaired_or_invalid']}；"
                f"二元差 {_format_interval(pair.get('binary_delta'))}；"
                f"McNemar n01={mcnemar['baseline_wrong_candidate_correct']}，"
                f"n10={mcnemar['baseline_correct_candidate_wrong']}，"
                f"exact p={mcnemar['p_value_exact_two_sided']}"
            )
        lines += [
            "",
            "判定：图片分区使用预声明的非劣 margin；视频分区没有合格对照时 "
            "``not_estimable``，不宣称提升已证明。",
            "",
        ]
    return "\n".join(lines) + "\n"


def _legacy_comparison(
    item: dict[str, Any], *, seed: int, draws: int
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": str(item.get("id") or "comparison"),
        "mode": "legacy",
        "ni_margin": float(item.get("ni_margin") or -0.02),
    }
    old_dir = _baseline_dir(item)
    new_dir = Path(str(item.get("candidate_run") or ""))
    old_results = _results_path(old_dir)
    new_results = _results_path(new_dir)
    if not old_results.is_file() or not new_results.is_file():
        entry["error"] = "results.jsonl_missing"
        return entry
    baseline = _rows(old_results)
    candidate = _rows(new_results)
    entry["baseline"] = _summary(baseline)
    entry["candidate"] = _summary(candidate)
    pairs, missing = _pairs(
        baseline, candidate, str(item.get("cluster_key") or "source_qa_id")
    )
    entry["missing_pairs"] = missing
    entry["paired"] = _bootstrap(pairs, seed=seed, draws=draws)
    entry["decision"] = _decide(entry["paired"], entry["ni_margin"])
    return entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", default="", help="可选的 matrix.resolved.json")
    args = parser.parse_args(argv)
    matrix = json.loads(Path(args.matrix).read_text(encoding="utf-8"))
    config = (
        json.loads(Path(args.config).read_text(encoding="utf-8"))
        if args.config
        else None
    )
    seed = int(matrix.get("seed") or 20261125)
    draws = int(matrix.get("bootstrap") or 10000)
    default_mode = str(matrix.get("mode") or "")
    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "comparisons": [],
    }
    for item in matrix.get("comparisons") or []:
        mode = str(item.get("mode") or default_mode or "legacy")
        try:
            if mode == "atm":
                report["comparisons"].append(
                    _atm_comparison(item, config=config, seed=seed, draws=draws)
                )
            else:
                report["comparisons"].append(
                    _legacy_comparison(item, seed=seed, draws=draws)
                )
        except CompareError as error:
            report["comparisons"].append(
                {
                    "id": str(item.get("id") or "comparison"),
                    "mode": mode,
                    "error": str(error),
                }
            )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    legacy = {
        "generated_at": report["generated_at"],
        "comparisons": [
            item for item in report["comparisons"] if item.get("mode") == "legacy"
        ],
    }
    has_atm = any(item.get("mode") == "atm" for item in report["comparisons"])
    if has_atm:
        (out / "report.md").write_text(_atm_markdown(report), encoding="utf-8")
        if legacy["comparisons"]:
            (out / "report-legacy.md").write_text(
                _legacy_markdown(legacy), encoding="utf-8"
            )
    else:
        (out / "report.md").write_text(_legacy_markdown(legacy), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
