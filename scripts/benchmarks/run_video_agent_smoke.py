#!/usr/bin/env python3
"""运行 12 个视频问答机制冒烟场景，输出逐 case 轨迹与人工检查表。

只调用已有候选服务的会话/turn API：创建会话、提交回合、轮询终态。
不启动服务，不构建记忆，不抽帧，不写回记忆，不调用 Judge 判断事实对错。

冒烟结论只回答「链路、工具、来源和定位是否按预期工作」；回答事实准确性
由人工按 ``manual_check`` 检查。正式准确率必须来自 ``atm-media-main-631q``
与冻结的 ``atm_qs_v1`` 评分批次，不能用本脚本冒充。

用法（与执行手册 §7.1 一致）：

    python3 scripts/benchmarks/run_video_agent_smoke.py \
      --config .../matrix.resolved.json \
      --cases evaluation/video-agent/smoke_cases.json \
      --out .../artifacts/smoke
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:  # 作为 ``python scripts/benchmarks/...`` 直接运行时走这里
    from scripts.benchmarks.video_agent_eval_common import (
        ToolError,
        load_config,
        normalized_api_url,
        now_iso,
        write_json,
    )
except ModuleNotFoundError:  # pytest 或独立复制脚本时回退同目录导入
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from video_agent_eval_common import (  # type: ignore[no-redef]
        ToolError,
        load_config,
        normalized_api_url,
        now_iso,
        write_json,
    )

SMOKE_SCHEMA = "video-agent-smoke-v1"
TERMINAL_STATUSES = frozenset({"complete", "partial", "failed", "blocked", "cancelled"})
VIDEO_SOURCE_KINDS = frozenset(
    {"video_group", "video_scene", "video_asset", "video_keyframe"}
)
LOCATOR_KINDS = frozenset({"root_asset", "video_seconds", "text_offset", "any_attachment", "none"})
REQUIRED_CASE_FIELDS = (
    "id",
    "purpose",
    "question",
    "expected_source_kinds",
    "expected_tools",
    "expected_locator",
    "expected_behavior",
    "manual_check",
    "fixture_required",
    "dataset_capability",
)
#: 禁止把事实标准答案写进机制用例；脚本也不读取这些字段。
FORBIDDEN_CASE_FIELDS = frozenset(
    {"gt", "ground_truth", "expected_answer", "reference_answer", "correct_option"}
)
SPEECH_CASES = frozenset({"speech_transcription", "speech_visual_alignment"})


def read_cases(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ToolError(f"用例文件不存在: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ToolError(f"用例 JSON 解析失败 {path}: {error}") from error
    if not isinstance(payload, dict) or payload.get("schema_version") != SMOKE_SCHEMA:
        raise ToolError(f"用例 schema_version 必须是 {SMOKE_SCHEMA}")
    return payload


def validate_cases(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """结构校验；任何事实标准答案或未声明能力都直接失败。"""
    cases = payload.get("cases")
    if not isinstance(cases, list):
        raise ToolError("用例文件缺少 cases 列表")
    if len(cases) != 12:
        raise ToolError(f"固定场景必须是 12 个，实际 {len(cases)} 个；用 --only 运行子集")
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for index, case in enumerate(cases):
        where = f"cases[{index}]"
        if not isinstance(case, dict):
            raise ToolError(f"{where} 必须是对象")
        forbidden = FORBIDDEN_CASE_FIELDS & set(case)
        if forbidden:
            raise ToolError(f"{where} 禁止携带事实标准答案字段: {sorted(forbidden)}")
        for field in REQUIRED_CASE_FIELDS:
            if field not in case:
                raise ToolError(f"{where} 缺少字段: {field}")
        case_id = str(case["id"])
        if not case_id or case_id in seen:
            raise ToolError(f"{where} id 为空或重复: {case_id!r}")
        seen.add(case_id)
        if not isinstance(case["question"], str) or not case["question"].strip():
            raise ToolError(f"{where} question 不能为空")
        if not isinstance(case["manual_check"], str) or not case["manual_check"].strip():
            raise ToolError(f"{where} manual_check 不能为空")
        for field in ("expected_source_kinds", "expected_tools"):
            if not isinstance(case[field], list) or any(
                not isinstance(item, str) or not item for item in case[field]
            ):
                raise ToolError(f"{where}.{field} 必须是字符串列表")
        if case["expected_locator"] not in LOCATOR_KINDS:
            raise ToolError(f"{where}.expected_locator 非法: {case['expected_locator']!r}")
        if type(case["fixture_required"]) is not bool:
            raise ToolError(f"{where}.fixture_required 必须是布尔值")
        if not isinstance(case["dataset_capability"], str) or not case["dataset_capability"]:
            raise ToolError(f"{where}.dataset_capability 不能为空")
        capability = case["dataset_capability"]
        if capability == "no_audio" or case_id in SPEECH_CASES:
            # 已知事实：ATM 的 533 个视频全部无音轨。语音机制只能由隔离 fixture
            # 覆盖；正式集运行必须显式报告无音轨，不能把空转写当通过。
            if case_id in SPEECH_CASES and not (
                case["fixture_required"] or capability == "no_audio"
            ):
                raise ToolError(f"{where} 语音场景必须 fixture_required=true 或 no_audio")
            if capability.startswith("atm_") and not case["fixture_required"]:
                raise ToolError(f"{where} 不能把语音场景声明为 ATM 正式集已覆盖")
        if case["fixture_required"] and capability.startswith("atm_"):
            raise ToolError(f"{where} fixture 场景不能标记为 ATM 正式能力")
        if "expected_min_distinct_roots" in case and (
            type(case["expected_min_distinct_roots"]) is not int
            or case["expected_min_distinct_roots"] < 1
        ):
            raise ToolError(f"{where}.expected_min_distinct_roots 必须是正整数")
        result.append(case)
    missing = SPEECH_CASES - seen
    if missing:
        raise ToolError(f"缺少语音机制场景: {sorted(missing)}")
    return result


def _http_json(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    payload: Any = None,
    timeout: float = 30.0,
    headers: dict[str, str] | None = None,
) -> Any:
    data = None
    merged = {"Accept": "application/json", **(headers or {})}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        merged["Content-Type"] = "application/json"
    request = urllib.request.Request(
        base_url.rstrip("/") + "/" + path.lstrip("/"),
        data=data,
        method=method,
        headers=merged,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:2000]
        raise ToolError(f"HTTP {error.code} {path}: {detail}") from error
    except urllib.error.URLError as error:
        raise ToolError(f"无法连接候选服务 {base_url}: {error.reason}") from error
    try:
        return json.loads(body) if body else None
    except json.JSONDecodeError as error:
        raise ToolError(f"响应不是 JSON {path}: {error}") from error


def create_conversation(
    base_url: str, *, scope_id: str, title: str, timeout: float
) -> str:
    response = _http_json(
        base_url,
        "assistant/conversations",
        method="POST",
        payload={"scope_id": scope_id, "title": title},
        timeout=timeout,
    )
    if not isinstance(response, dict) or not response.get("id"):
        raise ToolError(f"创建会话响应缺少 id: {response!r}")
    return str(response["id"])


def start_turn(
    base_url: str,
    conversation_id: str,
    *,
    question: str,
    idempotency_key: str,
    reasoning: bool,
    graph_enabled: bool,
    include_debug: bool,
    timeout: float,
) -> str:
    response = _http_json(
        base_url,
        f"assistant/conversations/{conversation_id}/turns",
        method="POST",
        payload={
            "message": question,
            "include_debug": include_debug,
            "graph_enabled": graph_enabled,
            "reasoning": reasoning,
        },
        timeout=timeout,
        headers={"Idempotency-Key": idempotency_key},
    )
    if not isinstance(response, dict) or not response.get("turn_id"):
        raise ToolError(f"提交回合响应缺少 turn_id: {response!r}")
    return str(response["turn_id"])


def poll_turn(
    base_url: str,
    turn_id: str,
    *,
    timeout_s: float,
    poll_interval: float,
    request_timeout: float,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        response = _http_json(
            base_url, f"assistant/turns/{turn_id}", timeout=request_timeout
        )
        if not isinstance(response, dict):
            raise ToolError(f"轮询响应不是对象: {response!r}")
        last = response
        if str(response.get("status") or "") in TERMINAL_STATUSES:
            return response
        time.sleep(max(0.05, poll_interval))
    raise ToolError(
        f"回合 {turn_id} 在 {timeout_s:.0f}s 内未到终态；最后状态 {last.get('status')!r}"
    )


def _tool_events(poll: dict[str, Any]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for item in poll.get("public_progress") or []:
        if not isinstance(item, dict):
            continue
        payload = item.get("payload") or {}
        if not isinstance(payload, dict) or not payload.get("tool"):
            continue
        events.append(
            {
                "seq": item.get("step_index"),
                "stage": item.get("stage"),
                "kind": item.get("kind"),
                "status": item.get("status"),
                "text": item.get("text"),
                "timestamp": item.get("timestamp"),
                "tool": payload.get("tool"),
                "tool_call_id": payload.get("tool_call_id"),
                "step_id": payload.get("step_id"),
                "parent_step_id": payload.get("parent_step_id"),
                "arguments": payload.get("arguments"),
                "duration_ms": payload.get("duration_ms"),
                "result": payload.get("result"),
            }
        )
    return events


def consolidate_tool_calls(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把同一 ``tool_call_id`` 的 running/result 两条进度合并为一次调用。"""
    grouped: dict[str, dict[str, Any]] = {}
    for event in events:
        key = str(event.get("tool_call_id") or f"{event.get('seq')}:{event.get('tool')}")
        call = grouped.setdefault(
            key,
            {
                "tool_call_id": event.get("tool_call_id"),
                "tool": event.get("tool"),
                "arguments": None,
                "statuses": [],
                "texts": [],
                "duration_ms": None,
                "result": None,
                "step_id": event.get("step_id"),
                "parent_step_id": event.get("parent_step_id"),
            },
        )
        if event.get("arguments") is not None:
            call["arguments"] = event["arguments"]
        if event.get("duration_ms") is not None:
            call["duration_ms"] = event["duration_ms"]
        if event.get("result") is not None:
            call["result"] = event["result"]
        if event.get("status"):
            call["statuses"].append(str(event["status"]))
        if event.get("text"):
            call["texts"].append(str(event["text"]))
    return list(grouped.values())


def _number(value: Any) -> bool:
    return type(value) in (int, float)


def _attachment_locator(attachment: dict[str, Any], kind: str) -> bool:
    source_kind = str(attachment.get("source_kind") or "")
    media_type = str(attachment.get("media_type") or "")
    root = attachment.get("root_asset_id") or attachment.get("asset_id") or ""
    if kind == "none":
        return False
    if kind == "root_asset":
        return bool(root) or (source_kind in VIDEO_SOURCE_KINDS and bool(attachment.get("asset_id")))
    if kind == "video_seconds":
        return _number(attachment.get("source_start_sec")) or _number(
            attachment.get("source_end_sec")
        )
    if kind == "text_offset":
        end = attachment.get("end_offset")
        return bool(attachment.get("excerpt")) or (_number(attachment.get("offset")) and _number(end))
    if kind == "any_attachment":
        return bool(
            root
            or attachment.get("event_id")
            or _number(attachment.get("source_start_sec"))
            or _number(attachment.get("source_end_sec"))
            or _number(attachment.get("offset"))
            or attachment.get("excerpt")
        )
    return False


def mechanism_checks(
    case: dict[str, Any],
    result: dict[str, Any],
    tool_calls: list[dict[str, Any]],
) -> dict[str, Any]:
    """只记录机械信号：不判断事实对错，也不把信号当准确率。"""
    attachments = [
        item for item in result.get("attachments") or [] if isinstance(item, dict)
    ]
    delivered = [
        item
        for item in (result.get("trace") or {}).get("delivered") or []
        if isinstance(item, dict)
    ]
    observations = attachments or delivered
    source_kinds = sorted(
        {str(item.get("source_kind") or "") for item in observations if item.get("source_kind")}
    )
    expected_kinds = {str(item) for item in case.get("expected_source_kinds") or []}
    expected_tools = {str(item) for item in case.get("expected_tools") or []}
    used_tools = {str(item.get("tool") or "") for item in tool_calls if item.get("tool")}
    roots: list[str] = []
    for item in observations:
        source_kind = str(item.get("source_kind") or "")
        media_type = str(item.get("media_type") or "")
        if source_kind in VIDEO_SOURCE_KINDS or media_type == "video":
            root = str(item.get("root_asset_id") or item.get("asset_id") or "")
            if root and root not in roots:
                roots.append(root)
    locator_kind = str(case.get("expected_locator") or "none")
    locator_ok = (
        None
        if locator_kind == "none"
        else any(_attachment_locator(item, locator_kind) for item in observations)
    )
    min_roots = int(case.get("expected_min_distinct_roots") or 0)
    answer = str(result.get("answer") or "")
    return {
        "manual_verdict_required": True,
        "answer_chars": len(answer),
        "attachment_count": len(observations),
        "observed_source_kinds": source_kinds,
        "expected_source_kind_observed": (
            bool(expected_kinds & set(source_kinds)) if expected_kinds else None
        ),
        "used_tools": sorted(used_tools),
        "expected_tool_observed": bool(expected_tools & used_tools) if expected_tools else None,
        "expected_locator": locator_kind,
        "locator_observed": locator_ok,
        "distinct_video_roots": roots,
        "distinct_video_root_count": len(roots),
        "min_distinct_roots_met": (len(roots) >= min_roots) if min_roots else None,
        "note": (
            "这些只是机械信号；事实准确性、无编造姓名/台词/地点等"
            "由人工核对 manual_check。"
        ),
    }


def run_case(
    case: dict[str, Any],
    *,
    base_url: str,
    scope_id: str,
    reasoning: bool,
    graph_enabled: bool,
    include_debug: bool,
    turn_timeout: float,
    poll_interval: float,
    request_timeout: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    record: dict[str, Any] = {
        "case": case,
        "started_at": now_iso(),
        "conversation_id": None,
        "turn_id": None,
        "wall_clock_ms": None,
        "status": None,
        "termination_reason": None,
        "answer": "",
        "attachments": [],
        "tool_events": [],
        "tool_calls": [],
        "poll": None,
        "mechanism_checks": None,
        "error": None,
        "manual_check": {
            "instruction": case["manual_check"],
            "verdict": None,
            "notes": "",
        },
    }
    try:
        conversation_id = create_conversation(
            base_url,
            scope_id=scope_id,
            title=f"smoke:{case['id']}",
            timeout=request_timeout,
        )
        record["conversation_id"] = conversation_id
        turn_id = start_turn(
            base_url,
            conversation_id,
            question=str(case["question"]),
            idempotency_key=f"video-smoke:{case['id']}",
            reasoning=reasoning,
            graph_enabled=graph_enabled,
            include_debug=include_debug,
            timeout=request_timeout,
        )
        record["turn_id"] = turn_id
        poll = poll_turn(
            base_url,
            turn_id,
            timeout_s=turn_timeout,
            poll_interval=poll_interval,
            request_timeout=request_timeout,
        )
        result = poll.get("result") if isinstance(poll.get("result"), dict) else {}
        events = _tool_events(poll)
        calls = consolidate_tool_calls(events)
        record.update(
            status=poll.get("status"),
            termination_reason=result.get("termination_reason") or poll.get("error") or "",
            answer=str(result.get("answer") or ""),
            attachments=list(result.get("attachments") or []),
            tool_events=events,
            tool_calls=calls,
            poll=poll,
            mechanism_checks=mechanism_checks(case, result, calls),
        )
    except Exception as error:  # noqa: BLE001 - 单 case 失败不能中断其余 11 个
        record["error"] = f"{type(error).__name__}: {error}"
    finally:
        record["finished_at"] = now_iso()
        record["wall_clock_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return record


def _safe_name(index: int, case_id: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in case_id)
    return f"{index:02d}_{cleaned}.json"


def manual_markdown(records: list[dict[str, Any]], *, generated_at: str) -> str:
    lines = [
        "# 视频问答机制冒烟人工检查表",
        "",
        f"生成时间：{generated_at}",
        "",
        "本表只覆盖机制与来源，不提供事实标准答案；"
        "回答事实准确性由人工填写。",
        "“工具/来源/定位”是机械信号，不代表回答正确。",
        "",
        "| # | case | 状态 | 终止原因 | 工具 | source_kind | 定位信号 | 人工结论 | 备注 |",
        "|---:|---|---|---|---|---|---|---|---|",
    ]
    for index, record in enumerate(records, start=1):
        case = record["case"]
        checks = record.get("mechanism_checks") or {}
        tools = ", ".join(checks.get("used_tools") or []) or "-"
        kinds = ", ".join(checks.get("observed_source_kinds") or []) or "-"
        locator = (
            f"{checks.get('expected_locator')}={checks.get('locator_observed')}"
            if checks.get("expected_locator")
            else "-"
        )
        lines.append(
            "| {index} | {case_id} | {status} | {reason} | {tools} | {kinds} | {locator} |  |  |".format(
                index=index,
                case_id=case["id"],
                status=record.get("status") or ("error" if record.get("error") else "pending"),
                reason=record.get("termination_reason") or "-",
                tools=tools.replace("|", "/"),
                kinds=kinds.replace("|", "/"),
                locator=locator,
            )
        )
    for index, record in enumerate(records, start=1):
        case = record["case"]
        checks = record.get("mechanism_checks") or {}
        lines += [
            "",
            f"## {index}. {case['id']}",
            "",
            f"- 目的：{case['purpose']}",
            f"- 问题：{case['question']}",
            f"- 期望行为：{case['expected_behavior']}",
            "- fixture_required："
            f"{str(case['fixture_required']).lower()}；"
            f"dataset_capability：{case['dataset_capability']}",
            f"- 期望 source_kind：{', '.join(case['expected_source_kinds']) or '（不要求）'}",
            f"- 期望工具：{', '.join(case['expected_tools']) or '（不要求）'}",
            f"- 期望定位：{case['expected_locator']}；观测：{checks.get('locator_observed')}",
            f"- 视频 root 数：{checks.get('distinct_video_root_count')}",
            f"- 人工检查：{case['manual_check']}",
            f"- 状态/终止：{record.get('status')} / {record.get('termination_reason') or '-'}",
            f"- 耗时(ms)：{record.get('wall_clock_ms')}",
            "",
            "回答全文：",
            "",
            "```text",
            str(record.get("answer") or ""),
            "```",
            "",
            "人工结论：待填写（正确 / 不正确 / 机制失败；不得用机械信号代替）",
            "",
            "备注：",
            "",
        ]
        if record.get("error"):
            lines += ["错误：", "", "```text", str(record["error"]), "```", ""]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="matrix.resolved.json")
    parser.add_argument("--cases", required=True, help="evaluation/video-agent/smoke_cases.json")
    parser.add_argument("--out", required=True, help="输出目录")
    parser.add_argument("--base-url", default="", help="覆盖 candidate.api_url")
    parser.add_argument("--scope-id", default="", help="覆盖 config.scope_id")
    parser.add_argument(
        "--only", default="", help="逗号分隔的 case id 子集（仍校验完整 12 个）"
    )
    parser.add_argument("--reasoning", dest="reasoning", action="store_true", default=None)
    parser.add_argument("--no-reasoning", dest="reasoning", action="store_false")
    parser.add_argument("--graph-enabled", dest="graph_enabled", action="store_true", default=None)
    parser.add_argument("--no-graph", dest="graph_enabled", action="store_false")
    parser.add_argument(
        "--include-debug", action="store_true", help="让 turn 记录完整模型输入输出"
    )
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument("--request-timeout", type=float, default=60.0)
    parser.add_argument("--turn-timeout", type=float, default=0.0, help="0 表示取身份配置并加 120s")
    parser.add_argument("--dry-run", action="store_true", help="只校验用例与配置，不发请求")
    args = parser.parse_args(argv)

    config = load_config(Path(args.config))
    payload = read_cases(Path(args.cases))
    cases = validate_cases(payload)
    wanted = {item.strip() for item in args.only.split(",") if item.strip()}
    if wanted:
        unknown = wanted - {case["id"] for case in cases}
        if unknown:
            raise ToolError(f"--only 含未知 case: {sorted(unknown)}")
        cases = [case for case in cases if case["id"] in wanted]

    base_url = normalized_api_url(
        args.base_url or str(config.get("candidate", {}).get("api_url") or "")
    )
    if not base_url or base_url == "/api/v1":
        raise ToolError("缺少 candidate.api_url 或 --base-url")
    scope_id = args.scope_id or str(config.get("scope_id") or "")
    if not scope_id:
        raise ToolError("缺少 scope_id")
    agent_identity = (config.get("identity") or {}).get("agent") or {}
    reasoning = (
        bool(agent_identity.get("reasoning", False))
        if args.reasoning is None
        else args.reasoning
    )
    graph_enabled = (
        bool(agent_identity.get("graph_enabled", True))
        if args.graph_enabled is None
        else args.graph_enabled
    )
    turn_timeout = args.turn_timeout or float(agent_identity.get("turn_timeout") or 3600) + 120.0

    out = Path(args.out)
    plan = {
        "generated_at": now_iso(),
        "schema_version": SMOKE_SCHEMA,
        "config": str(Path(args.config)),
        "cases_file": str(Path(args.cases)),
        "base_url": base_url,
        "scope_id": scope_id,
        "reasoning": reasoning,
        "graph_enabled": graph_enabled,
        "include_debug": args.include_debug,
        "turn_timeout_s": turn_timeout,
        "cases": [
            {
                "id": case["id"],
                "fixture_required": case["fixture_required"],
                "dataset_capability": case["dataset_capability"],
            }
            for case in cases
        ],
    }
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    records: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] {case['id']}", file=sys.stderr)
        record = run_case(
            case,
            base_url=base_url,
            scope_id=scope_id,
            reasoning=reasoning,
            graph_enabled=graph_enabled,
            include_debug=args.include_debug,
            turn_timeout=turn_timeout,
            poll_interval=max(0.05, args.poll_interval),
            request_timeout=max(1.0, args.request_timeout),
        )
        records.append(record)
        write_json(out / "cases" / _safe_name(index, case["id"]), record)
        if record.get("error"):
            print(f"  error: {record['error']}", file=sys.stderr)

    generated_at = now_iso()
    transport_errors = sum(1 for record in records if record.get("error"))
    non_complete = sum(
        1
        for record in records
        if record.get("status") not in {None, "complete"}
    )
    summary = {
        "generated_at": generated_at,
        "schema_version": SMOKE_SCHEMA,
        "plan": plan,
        "cases_total": len(records),
        "completed": sum(1 for record in records if record.get("status") == "complete"),
        "non_complete": non_complete,
        "transport_errors": transport_errors,
        "fixture_required": sum(
            1 for record in records if record["case"]["fixture_required"]
        ),
        "results": [
            {
                "id": record["case"]["id"],
                "status": record.get("status"),
                "termination_reason": record.get("termination_reason"),
                "wall_clock_ms": record.get("wall_clock_ms"),
                "conversation_id": record.get("conversation_id"),
                "turn_id": record.get("turn_id"),
                "error": record.get("error"),
                "mechanism_checks": record.get("mechanism_checks"),
            }
            for record in records
        ],
    }
    write_json(out / "summary.json", summary)
    (out / "manual_check.md").write_text(
        manual_markdown(records, generated_at=generated_at), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if transport_errors else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ToolError as error:
        print(f"错误: {error}", file=sys.stderr)
        raise SystemExit(2) from error
