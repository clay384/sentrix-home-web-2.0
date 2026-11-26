"""run-execution 主链的**全部纯计算**（S9b-2）。

与 ``domain.runs.analysis`` 的分工：``analysis`` 是**读侧**（把已落盘的 run 变成列表页
与详情页要的东西），这里是**写侧**（把主产品的一次问答变成要落盘的 item）。
两者都落在 domain，因为两侧都不碰 IO，而 infrastructure 的结果写入要能用这里的形状。

**这一层与 1.0 的关系是一半照搬、一半重算，分界线是「2.0 是否还暴露那个信息」：**

照搬（2.0 有等价物的）：

- ``normalize_media_refs``  1.0 ``:955``——题面里的 GT 媒体引用，两代都是数据集里的字段。
- ``resolve_predicted_media``  1.0 ``:1129``——把 asset_id 解成带类型/文件名的记录。
- ``resolve_gt_media``  1.0 ``:1364``——把 GT 引用按已入库资产解出映射状态。
- ``modality_metrics``  1.0 ``:1206``——GT 与交付集的 precision/recall/f1。
- ``safe_slug`` / ``album_media_entries``  1.0 ``:1581`` / ``:1587``。

**不能照搬、只能重算的**（1.0 有、2.0 根本没有的信息）：

1.0 的 item 里有一整套模型侧轨迹——``model_call_metrics``（每次调用的 ttft/token）、
``execution_trace`` / ``tool_trace``（工具入参、结果、``debug_asset_ids``）、
``retrieval_trace``、``agent2_trace``、``answer_grounding``、``tool_perf``，
以及由它们算出的 ``image_ranking`` / ``timing_breakdown``。**2.0 一个都没有**：
``GET /assistant/turns/{id}`` 只给 ``{status, termination_reason, answer, attachments,
requirements, public_progress}``，``public_progress`` 的 payload 里只有**工具名与
tool_call_id**，没有参数、没有结果、没有 asset_id、没有耗时、没有 token
（S9b-2 逐行核过 ``domain/assistant/task_state.py`` 的 ``emit`` 与 ``run_turn.py`` 的
全部发射点，并实跑一轮确认）。2.0 也没有任何别的端点能把它们读出来——
``agent_turn_events`` 表的唯一读取者是这两个轮询/SSE 端点。

所以本层**不发明**这些字段：``predicted_media`` 与召回指标只对齐到 2.0 真的给了的
**交付集**（``result.attachments[].asset_id``），``retrieved_candidate_media`` /
``evidence_source_media`` / ``image_ranking`` **留空并说明原因**——把候选集与交付集
混成一个数字，正是 1.0 ``_extract_media_sets`` 那段注释反复警告的事；而在 2.0 里
连候选集都拿不到，编一个只会让指标看起来完整。
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from photobench.domain.evaluation.contract import MEDIA_MAPPING_VERSION
from photobench.domain.evaluation.profiles import item_scoring_error
from photobench.domain.runs.analysis import (
    VIDEO_EXTENSIONS,
    infer_media_type,
    judge_score_for_summary,
    media_key,
    metric_triplet,
)

#: 原生视频来源。组/场景/关键帧必须按真实 ``root_asset_id`` 落到源视频；
#: 关键帧另记 ``source_keyframe_asset_id`` 与秒数，不能伪装成普通图片。
VIDEO_SOURCE_KINDS = frozenset({"video_asset", "video_group", "video_scene", "video_keyframe"})
VIDEO_EVENT_SOURCE_KINDS = frozenset({"video_group", "video_scene"})
KEYFRAME_SOURCE_KINDS = frozenset({"video_keyframe"})
KEYFRAME_DERIVED_KINDS = frozenset({"video_keyframe", "video_keyframe_webp"})

#: 2.0 的 ``POST /api/v1/imports`` 用 ``Path.iterdir()`` **非递归**扫目录
#: （``application/media/import_album.py:100-102``），所以导入的单位是「一个扁平目录」，
#: 不是「一份 manifest 里的文件清单」。这条是由 2.0 的端点形状决定的，不是选择。
IMPORT_DIRECTORY_IS_FLAT = True


class RunCancelledError(RuntimeError):
    """一次 run 被取消时，正在等待的那一段抛它（1.0 ``:905`` 同名类）。

    **它继承 ``RuntimeError`` 而不是 ``DomainError``**，这一点是有意的：取消是**运行
    状态**，不是请求错误。如果它是 ``DomainError``，``api/errors.py`` 会把它映射成
    400 回给发起取消的那个 HTTP 请求——而取消请求本身是成功的，应该是 202/200。
    1.0 也是 ``RuntimeError``。

    抛出点有三处（与 1.0 相同）：judge 重试退避、judge 限流等待、模型/回合等待。
    ``RunExecution.execute`` 接住它并把 run 收成 ``cancelled``——它必须与「某个相位
    失败」分开，否则一次主动取消会在 run.json 里显示成一个错误。
    """

    def __init__(self, message: str = "run cancelled") -> None:
        super().__init__(message)
        self.message = message


TASK_FAILURE_REASONS = frozenset(
    {
        "no_tool_call_stopped",
        "tool_budget_exhausted",
        "step_budget_exhausted",
        "timeout",
        "model_error",
        "guard_blocked",
        "parse_failure",
        "planner_blocked",
    }
)


def agent_completion_error(item: Mapping[str, Any]) -> str | None:
    """Assess final product turns, never intermediate model/tool recovery events."""
    facts = [item, *(turn for turn in item.get("runtime_turns") or [] if isinstance(turn, Mapping))]
    for fact in facts:
        status = fact.get("turn_status") if fact is item else fact.get("agent_status") or fact.get("status")
        if status in {"pending", "running", "started", "queued"}:
            raise ValueError(f"QA result integrity: {item.get('qa_id')} has a nonterminal product turn")
    for fact in facts:
        status = fact.get("turn_status") if fact is item else fact.get("agent_status") or fact.get("status")
        reason = fact.get("termination_reason")
        if (
            reason in TASK_FAILURE_REASONS
            or reason == "cancelled"
            or status in {"failed", "blocked", "cancelled", "error", "timeout"}
            or fact.get("error")
        ):
            return str(reason or fact.get("error") or status)
    return None


def qa_completion_errors(
    rows: Sequence[Mapping[str, Any]],
    items: Sequence[Mapping[str, Any]],
    *,
    judge_required: bool,
    scoring_state: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Assess final QA facts without IO or changing scores/history.

    Missing/duplicate IDs or nonterminal Agent results are execution integrity
    defects and raise ValueError. Terminal task/scoring failures return one
    existing error-detail record per sample; a legitimate zero is a valid score.
    Deliberately disabled Judge is not a scoring failure.
    """
    expected = [str(row.get("qa_id") or "") for row in rows]
    actual = [str(item.get("qa_id") or "") for item in items]
    if (
        not all(expected)
        or len(set(expected)) != len(expected)
        or len(set(actual)) != len(actual)
        or set(actual) != set(expected)
    ):
        raise ValueError("QA result integrity: missing, duplicate or unexpected sample IDs")
    errors: list[dict[str, Any]] = []
    for item in items:
        status = item.get("execution_status")
        if status not in {"completed", "failed", "timeout"}:
            raise ValueError(f"QA result integrity: {item.get('qa_id')} has no terminal Agent result")
        agent_error = agent_completion_error(item)
        if status in {"failed", "timeout"} or item.get("failed") or item.get("error") or agent_error:
            errors.append(
                {
                    "sample_id": item["qa_id"],
                    "status": status,
                    "error_type": "agent_error",
                    "reason": str(item.get("error") or agent_error or "QA execution failed"),
                }
            )
            continue
        if not judge_required:
            continue
        if scoring_state is not None and scoring_state.get("primary_scoring_batch_ids"):
            reason = item_scoring_error(scoring_state, item)
            if reason:
                errors.append(
                    {
                        "sample_id": item["qa_id"],
                        "status": "failed",
                        "error_type": "judge_error",
                        "reason": reason,
                    }
                )
            continue
        outputs = [item.get(key) for key in ("judge", "task_judge", "evidence_judge")]
        outputs.extend(item.get("task_judges") or [])
        for turn in item.get("runtime_turns") or []:
            if isinstance(turn, Mapping):
                outputs.extend(turn.get(key) for key in ("judge", "task_judge", "evidence_judge"))
        failed_output = next(
            (value for value in outputs if isinstance(value, dict) and value.get("judge_status") == "failed"),
            None,
        )
        quality = item.get("judge")
        score = judge_score_for_summary(quality if isinstance(quality, dict) else None)
        if item.get("judge_status") != "completed" or score is None or failed_output is not None:
            detail = failed_output or (quality if isinstance(quality, dict) else {})
            errors.append(
                {
                    "sample_id": item["qa_id"],
                    "status": "failed",
                    "error_type": "judge_error",
                    "reason": f"Judge scoring incomplete ({item.get('judge_status') or 'unrecorded'}): "
                    f"{detail.get('reason') or 'missing valid score or final scoring result'}",
                }
            )
    return errors


def safe_slug(value: str, fallback: str = "x") -> str:
    """1.0 ``:1581``。给 scope 名与 run 目录名用，所以只留 ``[a-z0-9._-]``。"""
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-._").lower()
    return slug or fallback


def album_media_entries(manifest: dict[str, Any]) -> list[str]:
    """1.0 ``:1587``：manifest 里 photo 在前、video 在后，去重保序。"""
    entries: list[str] = []
    seen: set[str] = set()
    for key in ("photos", "videos", "documents"):
        for item in manifest.get(key) or []:
            relative = str(item).strip()
            if relative and relative not in seen:
                seen.add(relative)
                entries.append(relative)
    return entries


def import_directories(manifest: dict[str, Any]) -> list[str]:
    """manifest 的媒体条目落在哪几个**扁平目录**里（相对路径，保序）。

    2.0 的整册导入一次只吃一个目录，而一个 album 的 manifest 里 photos 与 videos
    可能在不同的子目录（``photos/`` 与 ``videos/``）。所以主链按这个函数的返回值
    **逐目录导一次**，scope 相同、结果累加——1.0 没有这一步，它的 ``/api/import``
    是按文件收的，2026-10-04 的范围调整把这一层差异落在这里。

    没有条目的 album 返回空表（主链据此判「没有可导的东西」，与 1.0
    ``_phase_photo_import`` 对 ``missing`` 的处理是同一条路）。
    """
    directories: list[str] = []
    seen: set[str] = set()
    for relative in album_media_entries(manifest):
        parent = str(Path(relative).parent)
        if parent in {".", ""}:
            parent = ""
        if parent not in seen:
            seen.add(parent)
            directories.append(parent)
    return directories


def index_assets_by_name(assets: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """1.0 ``_phase_qa_eval`` ``:3108``：按**文件名 basename** 归组。

    用 list 而不是单值：同一张照片在同一个 scope 里只该有一行，但跨 scope 查询
    （``scope_id`` 为空）会拿到重名——那时 ``resolve_gt_media`` 会把映射标成
    ``ambiguous`` 而不是随手挑一张。
    """
    index: dict[str, list[dict[str, Any]]] = {}
    for asset in assets:
        name = Path(str(asset.get("file_name") or "")).name
        index.setdefault(name, []).append(asset)
    return index


def normalize_media_refs(record: dict[str, Any], prefix: str = "retrieval") -> list[dict[str, str]]:
    """1.0 ``:955``：``{prefix}_media_refs`` 优先，否则从 ``_image_ids`` / ``_video_ids`` 升级。

    ``_video_ids`` 那一路显式给 ``"video"`` 类型——那是 1.0 的兼容路径，光看 id 猜不出
    是视频（视频 id 常常就是一个普通文件名）。这条不能省：2.0 的评测题库还是同一批
    ``.jsonl``，老题只有 ``retrieval_image_ids`` 与新题有 ``retrieval_media_refs``。
    """
    refs = record.get(f"{prefix}_media_refs")
    candidates: list[tuple[object, object]] = []
    if isinstance(refs, list):
        for ref in refs:
            if isinstance(ref, dict):
                candidates.append((ref.get("media_type"), ref.get("media_id") or ref.get("id")))
    else:
        for value in record.get(f"{prefix}_image_ids") or []:
            candidates.append((None, value))
        for value in record.get(f"{prefix}_video_ids") or []:
            candidates.append(("video", value))

    normalized: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for explicit_type, value in candidates:
        media_id = str(value or "").strip()
        if not media_id:
            continue
        media_type = infer_media_type(media_id, explicit_type)
        key = media_key(media_type, media_id)
        if key in seen:
            continue
        seen.add(key)
        normalized.append({"media_type": media_type, "media_id": media_id})
    return normalized


def selected_asset_ids(turn_result: dict[str, Any]) -> list[str]:
    """2.0 的**交付集**：``result.attachments[].asset_id``。

    对应 1.0 ``_extract_media_sets``（``:984``）里的 ``selected_asset_ids`` 那一支。
    1.0 那一支有六七个来源（``image_delivery`` / ``answer_grounding.selected_delivery``
    / ``debug_preview_handles`` 的映射…），2.0 只有一个：``AttachmentSummary``
    （``api/schemas/assistant.py:47``）。**这不是简化，是 2.0 的权威定义**——
    交付给用户的就是这三个字段那一份，别的都没有对外。

    保序去重（1.0 用 ``dict.fromkeys``）：交付顺序是模型的选择顺序，后面
    ``delivery_matched_file_names`` 的排序才是另一回事。
    """
    attachments = turn_result.get("attachments")
    ids = [
        str(item.get("asset_id"))
        for item in (attachments or [])
        if isinstance(item, dict) and item.get("asset_id")
    ]
    return list(dict.fromkeys(ids))


def retrieved_candidate_asset_ids(turn_result: dict[str, Any]) -> list[str]:
    """2.0 的**候选集**：``result.retrieved_candidates``——检索捞回来的那批 ``asset_id``。

    **它与 ``selected_asset_ids`` 是两个不同的问题**，合起来才分得出锅：
    ``selected`` 是「模型从候选里挑了哪几张交出去」，这个是「检索给了它哪些」。
    只有交付集的时候，「检索没找到」与「找到了没交付」在指标上完全一样——而这才是
    ``retrieval_*`` 那一族此前失真的根因：分母是 GT、分子是交付集，394 道零交付的题
    recall 一道不差全是 0.0。

    契约在 ``api/schemas/assistant.py`` 的 ``CompleteEventPayload.retrieved_candidates``。
    老结果（这次放宽之前跑的）没有这个字段，读到**空列表**而不是回填交付集——
    回填就又把两件事合成一件了。
    """
    candidates = turn_result.get("retrieved_candidates")
    ids = [str(item) for item in (candidates or []) if item]
    return list(dict.fromkeys(ids))


def selected_media_refs(turn_result: dict[str, Any]) -> list[dict[str, Any]]:
    """**交付**的 typed 引用：``attachments`` 里能落到一个媒体身份的那些。

    与 ``selected_asset_ids`` 的区别：后者只有 ``asset_id``，于是视频组/场景
    （``object_kind='event'`` 且没有 ``asset_id``）会被静默丢掉——交付了视频却
    在指标里算成没交。这里保留真实 ``source_kind`` / ``root_asset_id`` /
    ``event_id`` / 秒数；图片事件整体交付没有单一媒体身份，保持原有的「不参与
    媒体集」口径，不把它误标成映射失败。
    """
    refs: list[dict[str, Any]] = []
    for item in turn_result.get("attachments") or []:
        if not isinstance(item, Mapping):
            continue
        source_kind = str(item.get("source_kind") or "")
        object_kind = str(item.get("object_kind") or "asset")
        asset_id = str(item.get("asset_id") or "")
        event_id = str(item.get("event_id") or "")
        if object_kind == "event" and source_kind not in VIDEO_EVENT_SOURCE_KINDS:
            # 图片事件是一个事件文档，不是一张可计分的媒体；沿用旧口径跳过。
            continue
        if not asset_id and not event_id:
            continue
        refs.append(
            {
                "handle": str(item.get("handle") or ""),
                "asset_id": asset_id,
                "event_id": event_id,
                "object_kind": object_kind,
                "media_type": str(item.get("media_type") or ""),
                "file_name": str(item.get("file_name") or ""),
                "source_kind": source_kind,
                "root_asset_id": str(item.get("root_asset_id") or ""),
                "source_start_sec": item.get("source_start_sec"),
                "source_end_sec": item.get("source_end_sec"),
            }
        )
    return refs


def retrieved_candidate_refs(turn_result: dict[str, Any]) -> list[dict[str, Any]]:
    """**召回候选**的 typed 引用，来自当次检索真正返回的对象。

    ``trace.candidate_objects`` 是 P7 新增的投影（每个对象带 ``source_kind`` /
    ``root_asset_id`` / ``native_locator``），**只含最后一次成功检索**，与
    ``retrieved_candidates`` 同口径。它让视频组/场景命中也能按真实 root 计分，
    而不是只剩非事件 ``asset_ids``。缺失时回落到既有 ``retrieved_candidates``——
    老 run 仍是「资产 id 列表」，候选集也不会因为中间多搜一次而变大。
    """
    trace = turn_result.get("trace") or {}
    objects = trace.get("candidate_objects")
    refs: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    if isinstance(objects, Sequence) and not isinstance(objects, (str, bytes)):
        for obj in objects:
            if not isinstance(obj, Mapping):
                continue
            object_kind = str(obj.get("object_kind") or "asset")
            source_kind = str(obj.get("source_kind") or "")
            if object_kind == "event" and source_kind not in VIDEO_EVENT_SOURCE_KINDS:
                # 图片事件的成员在 ``member_asset_ids`` 单独记录，不在这里冒充候选媒体。
                continue
            object_id = str(obj.get("object_id") or obj.get("asset_id") or "")
            if not object_id:
                continue
            ref = {
                "asset_id": object_id if object_kind != "event" else "",
                "event_id": object_id if object_kind == "event" else "",
                "object_kind": object_kind,
                "source_kind": source_kind,
                "root_asset_id": str(obj.get("root_asset_id") or ""),
                "document_id": str(obj.get("document_id") or ""),
                "document_revision": obj.get("document_revision"),
                "read_fingerprint": str(obj.get("read_fingerprint") or ""),
                "native_locator": dict(obj.get("native_locator") or {})
                if isinstance(obj.get("native_locator"), Mapping)
                else {},
            }
            key = (ref["asset_id"], ref["event_id"], source_kind, ref["root_asset_id"])
            if key in seen:
                continue
            seen.add(key)
            refs.append(ref)
    if refs:
        return refs
    identifiers = turn_result.get("retrieved_candidates") or []
    return [{"asset_id": str(item)} for item in identifiers if item]


def retrieved_member_refs(turn_result: dict[str, Any]) -> list[dict[str, Any]]:
    """**事件成员展开**：当次检索命中的事件按真实成员返回的资产。

    这是与「直接候选」并列的一层，不是它的替代：图片事件会把成员图片列进来，
    视频组/场景的成员是关键帧，解析时再按 ``parent_asset_id`` 落到源视频 root。
    """
    observations = (turn_result.get("trace") or {}).get("retrieval_observations") or {}
    identifiers = observations.get("member_asset_ids")
    if not isinstance(identifiers, Sequence) or isinstance(identifiers, (str, bytes)):
        return []
    return [{"asset_id": str(item)} for item in identifiers if item]


def event_member_expansion(turn_result: dict[str, Any]) -> dict[str, Any]:
    """冻结当次返回的事件成员口径，并显式记录「没有回读当前成员」。

    GT 覆盖只能用这次追问时真的返回/冻结的成员计算；评测时再去读事件的最新成员
    会把后来的修改补进历史答卷。这里保存当次返回与已读扩展的差异，并写明
    ``current_members_reread=False``，让读侧知道这是运行快照而不是当前库状态。
    """
    observations = (turn_result.get("trace") or {}).get("retrieval_observations") or {}
    returned = [
        str(item) for item in observations.get("member_asset_ids") or [] if str(item).strip()
    ]
    read = [
        str(item) for item in observations.get("read_expanded_asset_ids") or [] if str(item).strip()
    ]
    returned_set, read_set = set(returned), set(read)
    return {
        "basis": "run_returned_members",
        "returned_member_asset_ids": returned,
        "read_expanded_asset_ids": read,
        "read_minus_returned": [item for item in read if item not in returned_set],
        "returned_minus_read": [item for item in returned if item not in read_set],
        "current_members_reread": False,
    }


def answer_references(turn_result: dict[str, Any]) -> list[dict[str, Any]]:
    """**回答引用**的原始记录（result_set_id + handle），与交付/召回分开。

    引用只证明「回答引用了哪条已返回对象」，不证明「检索召回了它」或「已交付给
    用户」。句柄本身不映射媒体身份，避免在没有结果集上下文时猜。
    """
    trace = turn_result.get("trace") or {}
    raw = trace.get("answer_references")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    return [dict(item) for item in raw if isinstance(item, Mapping)]


def _assets_by_id(assets_by_name: Mapping[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    return {
        str(asset["id"]): dict(asset)
        for assets in assets_by_name.values()
        for asset in assets
        if isinstance(asset, Mapping) and asset.get("id")
    }


def _asset_metadata(asset: Mapping[str, Any]) -> Mapping[str, Any]:
    raw = asset.get("metadata_json")
    return raw if isinstance(raw, Mapping) else {}


def _seconds(value: object) -> float | None:
    """``0`` 是合法的源视频秒数，不能像 ``value or fallback`` 那样被丢掉。"""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first_seconds(*values: object) -> float | None:
    for value in values:
        parsed = _seconds(value)
        if parsed is not None:
            return parsed
    return None


def _asset_media_fields(asset: Mapping[str, Any]) -> tuple[str, str, str]:
    file_name = str(asset.get("file_name") or "")
    media_type = infer_media_type(file_name, asset.get("media_type") or asset.get("asset_type"))
    media_id = Path(file_name).stem if media_type == "video" else file_name
    return file_name, media_type, media_id


def _unavailable_media(ref: Mapping[str, Any], reason: str) -> dict[str, Any]:
    return {
        "asset_id": str(ref.get("asset_id") or ""),
        "event_id": str(ref.get("event_id") or ""),
        "file_name": "",
        "media_type": str(ref.get("media_type") or ""),
        "media_id": "",
        "source_kind": str(ref.get("source_kind") or ""),
        "root_asset_id": str(ref.get("root_asset_id") or ""),
        "source_start_sec": _first_seconds(ref.get("source_start_sec")),
        "source_end_sec": _first_seconds(ref.get("source_end_sec")),
        "mapping_status": "unavailable",
        "mapping_reason": reason,
        "mapping_version": MEDIA_MAPPING_VERSION,
    }


def _typed_media_record(
    *,
    asset: Mapping[str, Any],
    asset_id: str,
    source_kind: str,
    root_asset_id: str,
    event_id: str = "",
    source_start_sec: float | None = None,
    source_end_sec: float | None = None,
    source_keyframe_asset_id: str = "",
) -> dict[str, Any]:
    file_name, media_type, media_id = _asset_media_fields(asset)
    record: dict[str, Any] = {
        "asset_id": asset_id,
        "file_name": file_name,
        "media_type": media_type,
        "media_id": media_id,
        "source_kind": source_kind,
        "root_asset_id": root_asset_id,
        "mapping_status": "ok",
        "mapping_version": MEDIA_MAPPING_VERSION,
    }
    if event_id:
        record["event_id"] = event_id
    if source_start_sec is not None:
        record["source_start_sec"] = source_start_sec
    if source_end_sec is not None:
        record["source_end_sec"] = source_end_sec
    if source_keyframe_asset_id:
        # 兼容既有读取器：视频帧仍记具体帧 id，但 ``asset_id`` 是源视频。
        record["source_keyframe_asset_id"] = source_keyframe_asset_id
        record["source_timestamp_sec"] = source_start_sec
    media_url = asset.get("media_url")
    if isinstance(media_url, str) and media_url:
        record["media_url"] = media_url
    return record


def _resolve_typed_ref(
    ref: Mapping[str, Any], assets_by_id: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any] | None:
    source_kind = str(ref.get("source_kind") or "")
    event_id = str(ref.get("event_id") or "")
    asset_id = str(ref.get("asset_id") or "")
    locator = ref.get("native_locator") if isinstance(ref.get("native_locator"), Mapping) else {}
    root_asset_id = str(ref.get("root_asset_id") or locator.get("video_id") or "")
    if not root_asset_id and ":group:" in event_id:
        # 组 id 的稳定格式是 ``<video_id>:group:<n>``（与 P3 解析一致）；
        # 这是确定性解析，不是从返回顺序里猜。
        root_asset_id = event_id.rsplit(":group:", 1)[0]

    if not asset_id and (event_id or source_kind in VIDEO_EVENT_SOURCE_KINDS):
        if source_kind not in VIDEO_EVENT_SOURCE_KINDS:
            # 没有媒体身份的图片事件文档：不参与媒体集，也不标成失败。
            return None
        root = assets_by_id.get(root_asset_id)
        if root is None:
            return _unavailable_media(ref, "root_asset_missing")
        file_name, media_type, _ = _asset_media_fields(root)
        if media_type != "video":
            return _unavailable_media(ref, "root_asset_not_video")
        return _typed_media_record(
            asset=root,
            asset_id=root_asset_id,
            source_kind=source_kind,
            root_asset_id=root_asset_id,
            event_id=event_id,
            source_start_sec=_first_seconds(
                ref.get("source_start_sec"),
                locator.get("first_frame_sec"),
                locator.get("source_start_sec"),
            ),
            source_end_sec=_first_seconds(
                ref.get("source_end_sec"),
                locator.get("last_frame_sec"),
                locator.get("source_end_sec"),
            ),
        )

    if not asset_id:
        return None
    asset = assets_by_id.get(asset_id)
    if asset is None:
        return _unavailable_media(ref, "asset_not_found")
    metadata = _asset_metadata(asset)
    derived_kind = str(asset.get("derived_kind") or metadata.get("derived_kind") or "")
    parent_asset_id = str(asset.get("parent_asset_id") or metadata.get("parent_asset_id") or "")
    is_keyframe = source_kind in KEYFRAME_SOURCE_KINDS or derived_kind in KEYFRAME_DERIVED_KINDS
    if is_keyframe:
        root_id = root_asset_id or parent_asset_id
        root = assets_by_id.get(root_id)
        if root is not None:
            _, root_type, _ = _asset_media_fields(root)
            if root_type == "video":
                start = _first_seconds(
                    ref.get("source_start_sec"),
                    asset.get("source_timestamp_sec"),
                    metadata.get("source_timestamp_sec"),
                    locator.get("timestamp_sec"),
                )
                return _typed_media_record(
                    asset=root,
                    asset_id=root_id,
                    source_kind=source_kind or "video_keyframe",
                    root_asset_id=root_id,
                    source_start_sec=start,
                    source_end_sec=start,
                    source_keyframe_asset_id=asset_id,
                )
        if source_kind in KEYFRAME_SOURCE_KINDS:
            return _unavailable_media(ref, "parent_asset_missing")
        # 只是带 derived_kind 的普通图片且父级不是视频：按图片本身计，保持旧口径。
    file_name, media_type, media_id = _asset_media_fields(asset)
    if media_type == "text":
        return None
    return _typed_media_record(
        asset=asset,
        asset_id=asset_id,
        source_kind=source_kind or ("video_asset" if media_type == "video" else "image_asset"),
        root_asset_id=asset_id if media_type == "video" else "",
        source_start_sec=_first_seconds(ref.get("source_start_sec")),
        source_end_sec=_first_seconds(ref.get("source_end_sec")),
    )


def _resolve_legacy_asset_ids(
    asset_ids: list[str], assets_by_name: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """旧调用方式（纯 asset id）保持原输出形状，避免改写历史读侧与既有指标。"""
    assets_by_id = {
        str(asset["id"]): (file_name, asset)
        for file_name, assets in assets_by_name.items()
        for asset in assets
        if asset.get("id")
    }
    resolved: list[dict[str, Any]] = []
    for asset_id in asset_ids:
        match = assets_by_id.get(str(asset_id))
        if not match:
            continue
        file_name, asset = match
        metadata = _asset_metadata(asset)
        derived_kind = str(asset.get("derived_kind") or metadata.get("derived_kind") or "")
        parent_asset_id = str(asset.get("parent_asset_id") or metadata.get("parent_asset_id") or "")
        if derived_kind in KEYFRAME_DERIVED_KINDS and parent_asset_id in assets_by_id:
            source_file_name, source_asset = assets_by_id[parent_asset_id]
            source_type = infer_media_type(
                source_file_name, source_asset.get("media_type") or source_asset.get("asset_type")
            )
            if source_type == "video":
                media: dict[str, Any] = {
                    "asset_id": parent_asset_id,
                    "file_name": source_file_name,
                    "media_type": "video",
                    "media_id": Path(source_file_name).stem,
                    "source_timestamp_sec": _first_seconds(
                        asset.get("source_timestamp_sec"), metadata.get("source_timestamp_sec")
                    ),
                    "source_keyframe_asset_id": str(asset_id),
                }
                if source_asset.get("media_url"):
                    media["media_url"] = source_asset["media_url"]
                resolved.append(media)
                continue
        if asset.get("media_type") == "text":
            continue
        media_type = infer_media_type(file_name, asset.get("media_type") or asset.get("asset_type"))
        media = {
            "asset_id": str(asset_id),
            "file_name": file_name,
            "media_type": media_type,
            "media_id": Path(file_name).stem if media_type == "video" else file_name,
        }
        if asset.get("media_url"):
            media["media_url"] = asset["media_url"]
        resolved.append(media)
    return resolved


def resolve_predicted_media(
    refs: Sequence[str | Mapping[str, Any]],
    assets_by_name: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """引用 → 媒体记录。**按真实 id/root 映射，不按返回列表顺序猜。**

    - 纯字符串（旧调用：chat 投影、typed scoring）走旧口径，输出形状不变；
    - typed 引用（交付附件、候选对象、事件成员）记录 ``source_kind`` /
      ``root_asset_id`` / ``event_id`` / 源视频秒数。视频帧落到父视频；组/场景
      按其真实 ``root_asset_id`` 落到源视频；源视频定位 0 秒保留为 0；
    - 映射失败返回 ``mapping_status='unavailable'``，不产生可计分的假媒体键。
    """
    if all(isinstance(ref, str) for ref in refs):
        return _resolve_legacy_asset_ids([str(ref) for ref in refs], assets_by_name)
    assets_by_id = _assets_by_id(assets_by_name)
    resolved: list[dict[str, Any]] = []
    seen: set[tuple[object, ...]] = set()
    for raw in refs:
        ref: Mapping[str, Any] = {"asset_id": raw} if isinstance(raw, str) else raw
        if not isinstance(ref, Mapping):
            continue
        record = _resolve_typed_ref(ref, assets_by_id)
        if record is None:
            continue
        record = _attach_native_reference(record, ref)
        key = (
            record.get("media_type"),
            record.get("media_id"),
            record.get("event_id"),
            record.get("source_keyframe_asset_id"),
            record.get("mapping_status"),
        )
        if key in seen:
            continue
        seen.add(key)
        resolved.append(record)
    return resolved


def _attach_native_reference(
    record: dict[str, Any], ref: Mapping[str, Any]
) -> dict[str, Any]:
    """保留引用自带的原生定位/指纹；组/场景没有文档 revision 时指纹仍可核对。"""
    fingerprint = str(ref.get("read_fingerprint") or "")
    if fingerprint:
        record["read_fingerprint"] = fingerprint
    locator = ref.get("native_locator")
    if isinstance(locator, Mapping) and locator:
        record["native_locator"] = dict(locator)
    document_id = str(ref.get("document_id") or "")
    if document_id:
        record["document_id"] = document_id
    revision = ref.get("document_revision")
    if revision is not None:
        record["document_revision"] = revision
    return record


def media_mapping_complete(resolved: Sequence[Mapping[str, Any]]) -> bool:
    """所有需要定位的引用都映射成功才算完整；失败用 ``unavailable`` 表达。"""
    return all(item.get("mapping_status", "ok") == "ok" for item in resolved)


def resolve_gt_media(
    gt_refs: list[dict[str, str]],
    assets_by_name: dict[str, list[dict[str, Any]]],
    retrieved_media: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """1.0 ``:1364``：GT 引用 → 已入库资产，带 ``mapping_status``。

    ``mapping_status`` 三态（``ok`` / ``missing`` / ``ambiguous``）是 1.0 就有的诊断：
    GT 在库里找不到时，召回率的分母仍然算它，但**原因要留下来**——否则「题目标错了」
    与「导入漏了这张」看起来一模一样。
    """
    asset_index: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for file_name, assets in assets_by_name.items():
        for asset in assets:
            media_type = infer_media_type(file_name, asset.get("media_type") or asset.get("asset_type"))
            asset_index.setdefault(media_key(media_type, file_name), []).append(asset)
    retrieved_keys = {
        media_key(item.get("media_type"), item.get("media_id") or item.get("file_name"))
        for item in retrieved_media
    }
    result: list[dict[str, Any]] = []
    for ref in gt_refs:
        media_type = ref["media_type"]
        media_id = ref["media_id"]
        key = media_key(media_type, media_id)
        candidates = asset_index.get(key, [])
        file_name = Path(media_id).name
        if media_type == "video" and Path(file_name).suffix.lower() not in VIDEO_EXTENSIONS:
            file_name = f"{file_name}.mp4"
        result.append(
            {
                "media_type": media_type,
                "media_id": media_id,
                "image_id": media_id if media_type == "image" else None,
                "video_id": media_id if media_type == "video" else None,
                "file_name": file_name,
                "asset_id": candidates[0].get("id") if len(candidates) == 1 else None,
                "matched": key in retrieved_keys,
                "mapping_status": (
                    "ok" if len(candidates) == 1 else "missing" if not candidates else "ambiguous"
                ),
            }
        )
    return result


def modality_metrics(
    gt_refs: list[dict[str, str]],
    predicted_media: list[dict[str, Any]],
    *,
    available: bool = True,
) -> dict[str, dict[str, Any]]:
    """1.0 ``:1206``：总量、图片、视频三组 triplet。

    ``predicted_media`` 是**哪一批**由调用方决定，函数本身不关心。调用方现在传三次：
    交付集、直接候选集、事件成员展开——三者必须分别记录，不能拿交付或引用冒充召回。

    ``mapping_status='unavailable'`` 的记录没有可信媒体键，**不参与**预测集合；
    ``available=False`` 时比值一律为 ``None``（缺失不是 0，也不是假通过）。
    """
    gt_keys = {media_key(ref.get("media_type"), ref.get("media_id")) for ref in gt_refs}
    predicted_keys = {
        media_key(item.get("media_type"), item.get("media_id") or item.get("file_name"))
        for item in predicted_media
        if item.get("mapping_status", "ok") != "unavailable"
        and (item.get("media_id") or item.get("file_name"))
    }
    result = {"media": metric_triplet(gt_keys, predicted_keys)}
    for media_type in ("image", "video"):
        result[media_type] = metric_triplet(
            {key for key in gt_keys if key[0] == media_type},
            {key for key in predicted_keys if key[0] == media_type},
        )
    if not available:
        for triplet in result.values():
            triplet.update({"precision": None, "recall": None, "f1": None, "status": "unavailable"})
    return result


def summarize_progress(public_progress: list[Any]) -> dict[str, Any]:
    """把 2.0 的 ``public_progress`` 收成一份可读的轨迹摘要。

    **这是本切片对「轨迹」能做的全部**——原始事件在 item 的 ``trace`` 里逐条落盘，
    这里只是给读侧一个不用自己解析 JSON 的入口。四项都直接从事件本身取，不做推断：

    - ``steps``：事件条数（``step_index`` 的最大值，1.0 没有对应物）；
    - ``stages`` / ``kinds``：阶段与种类的计数（规划/工具循环/终态各几次）；
    - ``tools``：**工具名与出现次数**——2.0 的 payload 只给 ``tool`` 与
      ``tool_call_id``（``run_turn.py:651-657``），没有入参与结果。1.0 的
      ``tool_trace`` 有入参、结果与 ``debug_asset_ids``，**2.0 没有**，所以这里
      不编 ``tool_trace``：一个只有工具名的列表，叫 ``tools`` 才是诚实的名字。

    ``tool_result`` 的对账按 ``tool_call_id`` 配对：2.0 会为同一次调用发
    ``model_action``（发出调用）与 ``tool_result``/``tool_error``（收结果）两条，
    后者才是「真的执行了」。1.0 的 ``_extract_tool_perf`` 同样按结果计数。
    """
    stages: dict[str, int] = {}
    kinds: dict[str, int] = {}
    tools: dict[str, int] = {}
    errors: dict[str, int] = {}
    max_step = 0
    executed: dict[str, int] = {}
    for event in public_progress or []:
        if not isinstance(event, dict):
            continue
        kind = str(event.get("kind") or "")
        stage = str(event.get("stage") or "")
        if kind:
            kinds[kind] = kinds.get(kind, 0) + 1
        if stage:
            stages[stage] = stages.get(stage, 0) + 1
        step_index = event.get("step_index")
        if isinstance(step_index, int):
            max_step = max(max_step, step_index)
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        tool = str(payload.get("tool") or "") if payload else ""
        if tool:
            tools[tool] = tools.get(tool, 0) + 1
            if kind in {"tool_result", "tool_error"}:
                executed[tool] = executed.get(tool, 0) + 1
        if kind in {"tool_error", "guard"} and payload:
            code = str(payload.get("code") or "unknown")
            errors[code] = errors.get(code, 0) + 1
    return {
        "steps": max_step,
        "stages": stages,
        "kinds": kinds,
        "tools": tools,
        "executed_tools": executed,
        "error_codes": errors,
    }


#: 2.0 的进度事件里，哪些 kind 是「一次工具调用」的两半。
_TOOL_EVENT_KINDS = frozenset({"model_action", "tool_result", "tool_error"})


def traces_from_progress(
    turns: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """把 2.0 的 ``public_progress`` 事件流合成为 1.0 的 ``tool_trace`` 与 ``execution_trace``。

    **为什么是「合成」而不是「照搬」。** 1.0 的助手把 ``tool_trace`` / ``execution_trace``
    当成两个现成的字段返回；2.0 的助手只返回**一条事件流**（``public_progress``），
    它是前端进度条与本层轨迹的**同一个来源**。所以这里做的是一次投影：事件流 → 两条轨迹。
    这样只有一个真相，不存在「轨迹说 A、进度条说 B」。

    形状对齐 1.0 是**必须的**，因为读侧的 ``bind_tool_calls_to_model_rounds`` /
    ``annotate_model_calls``（``analysis.py``）早就写好了，它们按
    ``(conversation_turn, parent_step_id)`` 把工具挂回模型轮次——挂不上那整棵
    Agent Loop 调用树就是空的。**读侧没缺过代码，缺的一直是这两格**：

    - 一次工具调用在事件流里是**两条**（``model_action`` 发起、``tool_result`` 收尾），
      这里按 ``tool_call_id`` 合成一条；
    - ``step_id`` 取 ``tool_call_id``（工具自己的 id），``parent_step_id`` 取发起它那次
      模型调用的 ``step_N``——两者恰好是 1.0 那套绑定要找的键。
    """
    tool_trace: list[dict[str, Any]] = []
    execution_trace: list[dict[str, Any]] = []
    # 键 -> **那一行本身**。存下标会在第二次事件时把 int 当 dict 用。
    row_by_call: dict[tuple[Any, str], dict[str, Any]] = {}
    for turn in turns:
        turn_index = turn.get("index")
        for event in turn.get("trace") or []:
            if not isinstance(event, Mapping):
                continue
            payload = event.get("payload") or {}
            step_id = payload.get("step_id")
            execution_trace.append(
                {
                    "step_id": step_id,
                    "parent_step_id": payload.get("parent_step_id"),
                    "conversation_turn": turn_index,
                    "stage": event.get("stage"),
                    "type": event.get("kind"),
                    "status": event.get("status"),
                    "text": event.get("text"),
                    "timestamp": event.get("timestamp"),
                }
            )
            if event.get("kind") not in _TOOL_EVENT_KINDS or not payload.get("tool"):
                continue
            key = (turn_index, str(payload.get("tool_call_id") or step_id))
            row = row_by_call.get(key)
            if row is None:
                row = {
                    "step_id": step_id,
                    "tool_call_id": payload.get("tool_call_id"),
                    "parent_step_id": payload.get("parent_step_id"),
                    "parent_call_id": payload.get("parent_call_id"),
                    "conversation_turn": turn_index,
                    "tool": str(payload.get("tool")),
                    "status": None,
                    "arguments": {},
                    "duration_ms": None,
                    "result": {},
                    "text": "",
                }
                row_by_call[key] = row
                tool_trace.append(row)
            # 后到的那条（收尾）覆盖状态与结果；``arguments`` 只有发起那条有。
            if payload.get("arguments") is not None:
                row["arguments"] = dict(payload["arguments"])
            if event.get("kind") != "model_action":
                row["status"] = str(event.get("status") or "")
                row["text"] = str(event.get("text") or "")
                if payload.get("duration_ms") is not None:
                    row["duration_ms"] = payload["duration_ms"]
                if payload.get("result") is not None:
                    row["result"] = dict(payload["result"])
        # **每次模型调用也是一条执行步骤**，而且必须带 ``stage="model"``：读侧的
        # ``analysis.agent_stability`` 只认这一种（``stage/type == "model"`` +
        # ``call_type``），数出来的 ``json_parse_total`` 喂给「主 Agent 稳定性」那张卡。
        # 不带它，那张卡恒显示「未记录」——而模型调用的事实**就在手上**。
        for call in (turn.get("trace_bundle") or {}).get("model_calls") or []:
            tools = [str(name) for name in (call.get("tool_calls") or [])]
            execution_trace.append(
                {
                    "step_id": call.get("step_id"),
                    "conversation_turn": turn_index,
                    "stage": "model",
                    "type": "model_call",
                    "call_type": str(call.get("call_type") or "agent"),
                    "status": call.get("status", "complete"),
                    "tool_argument_parse_facts": call.get("tool_argument_parse_facts"),
                    "json_output": call.get("json_output"),
                    "streamed": call.get("streamed"),
                    "tokens_per_second": call.get("tokens_per_second"),
                    "token_rate_basis": call.get("token_rate_basis"),
                    "error_type": call.get("error_type"),
                    "call_id": call.get("call_id"),
                    "diagnostics": call.get("diagnostics"),
                    "recovered_by_call_id": call.get("recovered_by_call_id"),
                    "attempt": call.get("attempt"),
                    # ``action`` 是「这一步做了什么」：调了哪个工具，或者就是收口。
                    # ``agent_stability`` 的 ``parsed_success`` 按它判「这一步解析出了动作」。
                    "action": tools[0] if tools else "final",
                    "prompt_tokens": call.get("prompt_tokens"),
                    "completion_tokens": call.get("completion_tokens"),
                    "duration_ms": call.get("duration_ms"),
                }
            )
    return tool_trace, execution_trace


def agent2_trace_from(trace: Mapping[str, Any] | None, *, termination_reason: str) -> dict[str, Any]:
    """把助手报的**回合级事实**摆成 1.0 的 ``agent2_trace`` 形状。

    1.0 的助手直接返回 ``agent2_trace``；2.0 只返回事实（``task_state`` / ``planner`` /
    ``evidence_ledger`` / ``budget``），**摆盘是评测侧的事**——同一个事实在三个消费者那里
    可以有不同摆法，而它只有一个来源。

    前端 ``Agent2SummaryPanel`` 整块依赖这个形状：没有它，那个面板**从来不会出现**
    （``getAgent2Trace`` 返回 null 就 ``return null``）；记忆层那张「证据账本」卡也
    一直显示「未记录」。
    """
    if not trace:
        return {}
    task_state = trace.get("task_state") or {}
    requirements = [item for item in (task_state.get("requirements") or []) if isinstance(item, Mapping)]
    status_counts: dict[str, int] = {}
    for requirement in requirements:
        status = str(requirement.get("status") or "")
        if status:
            status_counts[status] = status_counts.get(status, 0) + 1
    planner = trace.get("planner") or {}
    decisions = (
        [
            {
                "status": planner.get("status"),
                "reason": planner.get("fallback_reason") or "",
                "detail": planner.get("detail") or "",
            }
        ]
        if planner
        else []
    )
    # ``partial_entries``：1.0 判的是「取到的条数少于要的条数」，2.0 没有那个计数，
    # 用 ``unmet_reason``——它回答的是同一个问题「这条需求是不是没凑齐」，而且更准
    # （W7 把「取了没取到」与「根本没去取」分开记了）。
    return {
        "planner_decisions": decisions,
        "task_declaration": {
            "goal": planner.get("goal") or "",
            "requirements": requirements,
        },
        "task_state": dict(task_state),
        "evidence_ledger": dict(trace.get("evidence_ledger") or {}),
        "requirement_status_counts": status_counts,
        "evidence_coverage": {
            "entries": len(requirements),
            "partial_entries": sum(1 for item in requirements if item.get("unmet_reason")),
        },
        "terminal_reason": termination_reason,
        "budget_outcome": dict(trace.get("budget") or {}),
        "guard": list(trace.get("guard") or []),
    }


def debug_steps_from(events: Sequence[Any]) -> list[dict[str, Any]]:
    """``DebugTracePanel`` 要的逐步轨迹（2.0 的进度事件投影）。

    这里**不复制**模型的完整输入输出：它们在回合的 ``trace_bundle.debug_calls`` 里，
    一条调用一份。本函数只保留「这条事件对应哪次模型调用」的锚点
    （``step_id`` / ``parent_step_id`` / ``call_id``），让前端按锚点去取，
    避免同一份 prompt 在 run.json 里出现两次。
    """
    steps: list[dict[str, Any]] = []
    for event in events or []:
        if not isinstance(event, Mapping):
            continue
        payload = event.get("payload") or {}
        step: dict[str, Any] = {
            "type": str(event.get("kind") or ""),
            "status": str(event.get("status") or ""),
            "text": str(event.get("text") or ""),
        }
        for key in ("step_id", "parent_step_id", "call_id"):
            if payload.get(key) is not None:
                step[key] = payload[key]
        if payload.get("tool"):
            step["tool"] = payload["tool"]
        if payload.get("arguments") is not None:
            step["arguments"] = dict(payload["arguments"])
        if payload.get("result") is not None:
            step["observation"] = dict(payload["result"])
        if payload.get("duration_ms") is not None:
            step["duration_ms"] = payload["duration_ms"]
        steps.append(step)
    return steps


def model_identity(payload: dict[str, Any], requested: str = "") -> dict[str, Any]:
    """Select an unambiguous endpoint identity without guessing among multiple models."""
    candidates: list[str] = []
    for entry in payload.get("data") or payload.get("models") or []:
        value = (
            entry.get("id") or entry.get("name") or entry.get("model") if isinstance(entry, dict) else entry
        )
        if isinstance(value, str) and value.strip() and value.strip() not in candidates:
            candidates.append(value.strip())
    selected = requested if requested in candidates else candidates[0] if len(candidates) == 1 else ""
    if requested and requested not in candidates:
        selected = ""
    name = selected.replace("\\", "/").rsplit("/", 1)[-1]
    for extension in (".gguf", ".safetensors", ".onnx", ".bin", ".pt", ".pth"):
        if name.lower().endswith(extension):
            name = name[: -len(extension)]
            break
    return {
        "raw_id": selected or None,
        "display_name": name or None,
        "source": "endpoint_models",
        "status": "resolved" if selected else "unavailable",
        "reason": None
        if selected
        else "requested_model_missing"
        if requested
        else "ambiguous_or_empty_models",
        "candidates": candidates,
    }
