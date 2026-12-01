"""五个工具的执行器：把工具调用接到真正的检索、资产、人物目录与人脸绑定上。

对应 1.0 ``agent_runtime/tools.py`` 的五个 handler（``_search_memories`` 1513 行起、
``_get_result_page`` 2044、``_get_original_photos`` 1966、``_get_person_profile`` 2651、
``_query_photo_people`` 2555）。

**交付不在这里的工具表里。** 1.0 的 ``get_original_photos`` 工具在生产上被调用 **0 次**
——239 道图片题全部靠 ``final`` 动作的 ``selected_image_handles`` 字段交付。2.0 一度把它
做成必须单独调用的一次工具，代价是多一个模型步、而模型并没有因此更愿意交付；现在按
1.0 的形状收回到终止动作的字段上（``deliver()`` 只被收尾分支调用，不接 ``execute()``）。

**每个工具产出两份投影，这是本模块最重要的设计。** 1.0 在 handler 与模型之间夹了两层
过滤（``ToolPolicy._sanitize`` 的键白名单 + ``runtime.py:131-180`` 的
``_model_visible_observation``），当时没有人解释为什么需要两层。原因在 ``runtime.py:116``
的注释里：检索工具一旦把 ``total`` 交给模型，模型就会把候选池的数量当成统计答案报出去。
2.0 把这件事写成一份显式的 ``ToolOutcome``：

- ``observation``：内部用。含 ``asset_id``、``total``、``degraded`` 这些**不该给模型看**
  的东西，供门禁、账本与交付使用；
- ``model_visible``：发回模型的那一份。只有 handle、文件名、拍摄时间和一句「还有没有更多」。

两者的差集就是这个工具的信息边界。``ToolOutcome`` 上没有「把两份合并」的入口，所以
新增字段时必须先回答它属于哪一边。
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

from sentrix.application.memory_api import AggregateQuery
from sentrix.application.memory_engine.query_memory_facts import QueryMemoryFacts
from sentrix.application.memory_engine.tool_reads import MemoryReadTools
from sentrix.application.memory_result import ToolOutcome, failure
from sentrix.application.retrieval.retrieve_evidence import RetrieveEvidence
from sentrix.domain.assistant.evidence_binding import fact_value_type
from sentrix.domain.assistant.evidence_ledger import (
    EvidenceRequirement,
    EvidenceType,
    RequirementValueType,
    clean_person_name,
)
from sentrix.domain.assistant.models import AmbiguousPersonName, Attachment
from sentrix.domain.assistant.ports import PersonDirectory, ResultSetRepository
from sentrix.domain.assistant.tools import (
    MAX_DELIVERED_OBJECTS,
    SOURCE_TEXT_PAGE_CHARS,
)
from sentrix.domain.identity.ports import FaceRepository, PersonCropRenderer
from sentrix.domain.media.delivery_selection import (
    DeliverySelection,
    DeliverySelectionItem,
    normalize_delivery_selection,
)
from sentrix.domain.media.memory_refs import (
    IMAGE_ASSET,
    VIDEO_ASSET,
    VIDEO_GROUP,
    VIDEO_KEYFRAME,
    VIDEO_SCENE,
    MemoryObjectRef,
)
from sentrix.domain.media.models import Asset, MediaType
from sentrix.domain.media.ports import (
    AssetRepository,
    ObservationRepository,
    PhotoInspector,
)
from sentrix.domain.media.scenes import KEYFRAME_DERIVED_KIND
from sentrix.domain.memories.ports import EventRepository
from sentrix.domain.places.ports import AssetPlaceRepository
from sentrix.domain.retrieval.fact_query import FactRejection
from sentrix.domain.spaces.ports import SpaceRepository

log = logging.getLogger("sentrix.assistant.tools")

_failure = failure

# 1.0 ``tools.py:2125`` 的 ``arguments.get("question") or "请描述这张照片"``。
DEFAULT_INSPECT_QUESTION = "请描述这张照片"

DEFAULT_SEARCH_LIMIT = 20
MAX_SEARCH_LIMIT = 20

_WHO_SUFFIX = re.compile(r"(?:请问\s*)?([^，。？！?！]{1,80}?)\s*是谁(?:呀|啊|呢)?")
_WHO_PREFIX = re.compile(r"(?:请问\s*)?谁是\s*([^，。？！?！]{1,80})")
_PERSON_PHOTOS = re.compile(
    r"(?:请\s*)?(?:给我看看|给我找|帮我找|找一下|查找|找|看看|看一下)?\s*"
    r"([^，。？！?！]{1,80}?)\s*的\s*(?:照片|图片)"
)


_SUMMARY_TEXT_LIMIT = 300
_SUMMARY_OCR_LIMIT = 120
_SUMMARY_LIST_LIMIT = 8


def _empty_delivery(result_set_id: str, selection: DeliverySelection) -> ToolOutcome:
    """显式 ``[]``/未选择：合法空交付，不再带 ``rejected`` 误导模型。"""
    detail = {
        "result_set_id": result_set_id,
        "delivered": 0,
        "delivered_object_count": 0,
        "delivered_root_count": 0,
        "requested_count": selection.requested_count,
        "normalized_count": 0,
        "resolved_count": 0,
        "delivery_status": "none_requested",
        "rejected": [],
        "rejected_items": [],
        "normalized_selection": _selection_payload(selection),
        "resolution_sources": [],
    }
    return ToolOutcome(
        observation=detail,
        model_visible={**_model_delivery(detail), "note": "这一轮没有要展示给用户的素材。"},
    )


def _selection_failure(
    reason: str,
    message: str,
    *,
    selection: DeliverySelection,
    result_set_id: str,
) -> ToolOutcome:
    """非空选择但没有进入解析循环时的失败，保留原始选择和逐项原因。"""
    rejected_items = [
        {
            "position": item.position,
            "reason": item.reason or item.error or reason,
            "value": item.display,
        }
        for item in selection.items
    ]
    if not rejected_items:
        rejected_items = [{"position": 0, "reason": selection.reason or reason, "value": ""}]
    detail = {
        "result_set_id": result_set_id,
        "delivered": 0,
        "delivered_object_count": 0,
        "delivered_root_count": 0,
        "requested_count": selection.requested_count,
        "normalized_count": sum(1 for item in selection.items if not item.error),
        "resolved_count": 0,
        "delivery_status": "invalid_selection" if reason == "invalid_selection" else "failed",
        "rejected": [item["value"] for item in rejected_items if item["value"]],
        "rejected_items": rejected_items,
        "normalized_selection": _selection_payload(selection),
        "resolution_sources": [],
    }
    return ToolOutcome(
        observation=detail,
        model_visible={**_model_delivery(detail), "error": reason, "message": message},
        failure_reason=reason,
    )


def _rejection(item: DeliverySelectionItem, reason: str, message: str = "") -> dict[str, object]:
    row: dict[str, object] = {
        "position": item.position,
        "reason": reason,
        "value": item.display,
    }
    if message:
        row["message"] = message
    return row


_INTERNAL_DELIVERY_FIELDS = {"normalized_selection", "resolution_sources"}


def _model_delivery(detail: Mapping[str, object]) -> dict[str, object]:
    """模型可见的交付结果不重复暴露内部解析表；原始参数已在轨迹里。"""
    return {key: value for key, value in detail.items() if key not in _INTERNAL_DELIVERY_FIELDS}


def _selection_payload(selection: DeliverySelection) -> list[dict[str, object]]:
    return [
        {
            "position": item.position,
            "tokens": list(item.tokens),
            "object_ids": list(item.object_ids),
            "object_kind": item.object_kind,
            "scope_id": item.scope_id,
            "root_asset_id": item.root_asset_id,
            "error": item.error,
            "reason": item.reason,
        }
        for item in selection.items
    ]


def _delivery_counts(attachments: Sequence[Attachment]) -> dict[str, int]:
    objects = {(item.object_kind, item.source_kind, item.event_id or item.asset_id) for item in attachments}
    roots = {item.root_asset_id or item.asset_id or item.event_id for item in attachments}
    return {
        "delivered_object_count": len(objects),
        "delivered_root_count": len(roots),
    }


@dataclass(frozen=True, slots=True)
class ToolLimits:
    """模型可见结果的长度上限。local 等于今天的常量；cloud 可放大。"""

    summary_text_chars: int = _SUMMARY_TEXT_LIMIT
    summary_ocr_chars: int = _SUMMARY_OCR_LIMIT
    summary_list_items: int = _SUMMARY_LIST_LIMIT
    speech_segments: int = 12
    speech_chars: int = 1000
    read_text_chars: int = 1600
    read_text_lines: int = 8
    read_text_line_chars: int = 150


#: 「合影」的判据：**这张照片上有两个人以上**。1.0 判的是「caption/activity 里出现了
#: 「合影」两个字」——一条硬编码的题型关键词，而它服务的是 487 道评测题里的 **1 道**
#: （「一共拍了几张不同人数的合影」）。人数据已经在了（人脸绑定 + 观察快照），按数据判
#: 既不用关键词、也不再依赖模型把「合影」写进描述里。
GROUP_PHOTO_MIN_PEOPLE = 2


def _text_source_metadata(asset: Asset) -> dict[str, str]:
    metadata = {}
    if asset.external_source_id is not None:
        metadata["external_source_id"] = asset.external_source_id
    if asset.capture_time.source == "text_source":
        metadata["source_timestamp"] = asset.capture_time.raw
    metadata.update(
        document_type=asset.source_metadata.document_type or "document",
        title=asset.source_metadata.title,
        summary=asset.source_metadata.summary,
        source_version=asset.content_sha256,
    )
    return metadata


class AssistantToolbox:
    def __init__(
        self,
        *,
        retrieval: RetrieveEvidence | None = None,
        assets: AssetRepository,
        result_sets: ResultSetRepository,
        people: PersonDirectory,
        memory_facts: QueryMemoryFacts,
        faces: FaceRepository | None = None,
        observations: ObservationRepository,
        photo_inspector: PhotoInspector | None = None,
        person_crops: PersonCropRenderer | None = None,
        asset_places: AssetPlaceRepository | None = None,
        events: EventRepository | None = None,
        limits: ToolLimits | None = None,
        spaces: SpaceRepository | None = None,
        reads: MemoryReadTools | None = None,
        validate_attachment: Callable[[MemoryObjectRef, str], bool] | None = None,
        source_ids: Callable[[str, str], list[str]] | None = None,
    ) -> None:
        # Historical constructors accepted retrieval/face/crop/preview collaborators.
        # The v1 engine gets these through the native search/read operations where needed.
        self._assets = assets
        self._result_sets = result_sets
        self._people = people
        self._memory_facts = memory_facts
        self._observations = observations
        self._reads = reads
        self._validate_attachment = validate_attachment
        self._source_ids = source_ids

    def execute(
        self,
        name: str,
        arguments: Mapping[str, Any],
        *,
        scope_id: str,
        now: datetime,
        question: str = "",
        graph_enabled: bool = True,
        requirements: Sequence[EvidenceRequirement] = (),
    ) -> ToolOutcome:
        if name == "search_memories" and self._reads is not None:
            return self._reads.search(arguments, scope_id=scope_id, now=now)
        if name == "read_memory" and self._reads is not None:
            return self._reads.read(arguments, scope_id=scope_id)
        if name == "inspect_asset" and self._reads is not None:
            return self._reads.inspect(arguments, scope_id=scope_id)
        if name == "read_source_text":
            # 历史结果集/文本来源的读取适配：不进入模型工具表，仅供旧 run 与内部调用。
            # 未来文本模态接入时会合并进 read_memory 的 source 投影。
            return self.read_source_text(arguments, scope_id=scope_id)
        if name == "get_person_profile":
            return self.person_profile(
                str(arguments.get("person") or "").strip(),
                scope_id=scope_id,
                include_portrait=any(
                    item.evidence_type is EvidenceType.PERSON_PROFILE
                    and item.value_type is RequirementValueType.DESCRIPTION
                    for item in requirements
                ),
            )
        if name == "query_memory_facts":
            return self._facts(arguments, scope_id=scope_id, now=now)
        return _failure("unknown_tool", f"没有名为 {name} 的工具。")

    # ---- query_memory_facts -------------------------------------------------

    def _facts(self, arguments: Mapping[str, Any], *, scope_id: str, now: datetime) -> ToolOutcome:
        """精确统计。**与检索工具相反：这里的 ``total`` 是答案本身，要给模型看。**

        ``is_empty_result`` 读的是 ``observation["total"]``，看上去会让「一共 0 张」
        被当成「检索没找到」。不会——``final_guard`` 先按 ``RETRIEVAL_TOOLS`` 过滤工具名，
        而本工具不在那个集合里，所以「拒绝」与「空结果」在那一边是分开的。
        """
        answer = self._memory_facts.execute(
            arguments,
            scope_id=scope_id,
            viewer_id="owner",
            conversation_id="tool_loop",
            now=now,
        )
        raw_filters = arguments.get("filters")
        requested = (
            {
                str(key): str(value)
                for key, value in raw_filters.items()
                if key in {"time", "media", "place", "person"} and str(value or "").strip()
            }
            if isinstance(raw_filters, Mapping)
            else {}
        )
        return self._fact_result(answer, requested)

    def aggregate(self, request: AggregateQuery, *, scope_id: str, now: datetime) -> ToolOutcome:
        answer = self._memory_facts.execute_request(
            request.request, scope_id=scope_id, viewer_id="owner", conversation_id="tool_loop", now=now
        )
        return self._fact_result(answer, request.requested_filters)

    @staticmethod
    def _fact_result(answer, requested: Mapping[str, str]) -> ToolOutcome:
        if isinstance(answer, FactRejection):
            return ToolOutcome(
                observation={
                    "status": answer.status,
                    "reason": answer.reason,
                    "filters_applied": {},
                    "filters_not_applied": [],
                },
                model_visible={"status": answer.status, "reason": answer.reason},
                failure_reason=answer.reason,
            )
        applied = dict(answer.filters_applied)
        not_applied = sorted(key for key in requested if key not in applied)
        value_type = fact_value_type(answer.fact_type)
        return ToolOutcome(
            observation={
                "fact_type": answer.fact_type,
                # **把「这个工具实际产出的是什么值类型」写在观察里。** 绑定器读它，
                # 轨迹也读它；少了这一格，``asset_count`` 与「婚宴花了多少钱」在
                # 观察层就没有区别。
                "value_type": value_type.value if value_type else "",
                "value": answer.value,
                "total": answer.total,
                "filters_applied": applied,
                "filters_requested": requested,
                # 参数里有、实际没应用：不能当已应用。时间表达式解析失败就是这条，
                # 静默忽略会把「2017 年那场婚礼」的统计退化成整个相册。
                "filters_not_applied": not_applied,
                "person_names": answer.person_names,
                "coverage": dict(answer.coverage),
                "confidence": 1.0,
            },
            model_visible=answer.visible(),
        )

    # ---- search_memories ----------------------------------------------------

    def deliver(
        self,
        result_set_id: str,
        handles: object = None,
        *,
        scope_id: str,
        fallback_result_set_ids: Sequence[str] = (),
    ) -> ToolOutcome:
        """把终止动作里的选择解成可打开的附件。

        **它不是一次工具调用**：调用方是 ``run_turn`` 的收尾分支，交付与作答在同一步里
        完成（1.0 ``runtime.py:309`` 的 ``final`` 动作字段）。走 ``execute()`` 那条路
        等于把它重新变成一次独立的工具调用——那正是这一版要修掉的东西。

        ``fallback_result_set_ids`` 是本轮更早的结果集。模型可能先检索 A、再检索 B，
        最后交付 A 里的 handle；只认 ``current_result_set_id`` 会把这种正确交付判成
        ``unknown_result_set``（实测 41 次）。按顺序尝试，第一个存在且 scope 匹配的胜出。

        ``handles`` 是 final 的原始参数，不是字符串数组。模型实际会传结构化引用对象
        （item6 的 ``{ref_token, object_id, kind}``）；旧入口只保留字符串，把非空选择
        静默过滤成 ``[]``，随后被当成合法的「本轮不交付」。这里先归一化，再逐项解析，
        任何未交付的选择都必须带原因出现在结果里。
        """
        return self.deliver_selection(
            result_set_id,
            normalize_delivery_selection(handles),
            scope_id=scope_id,
            fallback_result_set_ids=fallback_result_set_ids,
        )

    def deliver_selection(
        self,
        result_set_id: str,
        selection: DeliverySelection,
        *,
        scope_id: str,
        fallback_result_set_ids: Sequence[str] = (),
    ) -> ToolOutcome:
        if selection.status == "invalid":
            return _selection_failure(
                "invalid_selection",
                "selected_object_handles 必须是数组；请传字符串 delivery_ref/ref_token 或含 "
                "ref_token/token/object_id 的对象。",
                selection=selection,
                result_set_id="",
            )

        candidates = [result_set_id, *fallback_result_set_ids]
        result_sets = []
        seen_sets: set[str] = set()
        for candidate in candidates:
            if not candidate or candidate in seen_sets:
                continue
            seen_sets.add(candidate)
            found = self._result_sets.get(candidate)
            if found is not None and found.scope_id == scope_id:
                result_sets.append(found)
        result_set = result_sets[0] if result_sets else None
        if result_set is None:
            # **空交付在没有结果集时是合法的。** 模型明确回答「这轮不交图」，
            # 不该因为一次检索都没做就变成 unknown_result_set。
            if selection.status == "none_requested":
                return _empty_delivery("", selection)
            return _selection_failure(
                "unknown_result_set",
                "结果集不存在。请先调用 search_memories，或明确不交付。",
                selection=selection,
                result_set_id="",
            )

        # **空数组是合法的「这一轮不交图」，不是错误。** 产品口径写在
        # ``domain/assistant/tools.py`` 的 ``FINAL_ANSWER`` 注释里：「模型没选 → 交付为空
        # 合法」；``tool_policy`` 判「缺」的判据同样是键不在/null/空串，**不是 falsy**。
        if selection.status == "none_requested":
            return _empty_delivery(result_set.id, selection)

        attachments: list[Attachment] = []
        rejected: list[str] = []
        rejected_items: list[dict[str, object]] = []
        resolved_keys: set[str] = set()
        normalized_count = 0
        resolved_count = 0
        resolution_sources: list[dict[str, object]] = []
        for item in selection.items:
            if len(attachments) >= MAX_DELIVERED_OBJECTS:
                rejected.append(item.display)
                rejected_items.append(
                    _rejection(item, "limit_exceeded", f"超过单次交付上限 {MAX_DELIVERED_OBJECTS}")
                )
                continue
            if item.error:
                rejected.append(item.display)
                rejected_items.append(_rejection(item, item.reason or item.error))
                continue
            normalized_count += 1
            ref, reason, source = self._resolve_delivery_item(
                item, scope_id=scope_id, result_sets=result_sets
            )
            resolution_sources.append({"position": item.position, "source": source, "ok": ref is not None})
            if ref is None:
                rejected.append(item.display)
                rejected_items.append(_rejection(item, reason or "unresolved_reference"))
                continue
            resolved_count += 1
            if ref.key() in resolved_keys:
                continue
            resolved_keys.add(ref.key())
            handle = item.tokens[0] if item.tokens else ref.object_id
            attachment = self._attachment_for_ref(ref, handle, scope_id=scope_id)
            if attachment is None:
                rejected.append(item.display)
                rejected_items.append(_rejection(item, "unavailable_reference", "引用的对象已不可打开"))
                continue
            attachments.append(attachment)

        attachments = self._dedupe_video_roots(attachments)
        delivery_status = (
            "partial" if attachments and rejected_items else "delivered" if attachments else "failed"
        )
        counts = _delivery_counts(attachments)
        detail = {
            "result_set_id": result_set.id,
            "delivered": len(attachments),
            **counts,
            "requested_count": selection.requested_count,
            "normalized_count": normalized_count,
            "resolved_count": resolved_count,
            "delivery_status": delivery_status,
            "rejected": rejected,
            "rejected_items": rejected_items,
            "normalized_selection": _selection_payload(selection),
            "resolution_sources": resolution_sources,
        }
        if not attachments:
            # **非空选择不能以 delivered:0 正常结束。** 此前这里直接 `_failure`，
            # 但错误细节被压成一句话；现在逐项原因随观察一起返回。
            return ToolOutcome(
                observation=detail,
                model_visible={
                    **_model_delivery(detail),
                    "note": (
                        "没有任何选择被交付；逐项原因见 rejected_items。"
                        "请改用 search_memories/read_memory 返回的 delivery_ref 字符串。"
                    ),
                },
                failure_reason="bad_handle",
            )
        return ToolOutcome(
            observation=detail,
            model_visible={
                **_model_delivery(detail),
                # **交的是什么，让模型自己看得见。** 此前只有条数，「我交的这张是照片
                # 还是视频」在模型这一侧无从判断——而它正是「交付了视频抽帧、同时说
                # 没找到视频」那个矛盾的来源。
                "media_types": sorted({item.media_type for item in attachments if item.media_type}),
                "source_kinds": sorted({item.source_kind for item in attachments if item.source_kind}),
                "note": (
                    "这些素材已经展示给用户了；原视频按 root 去重，引用仍保留具体命中组/片段。"
                    + (
                        f"另有 {len(rejected_items)} 项未被接受，见 rejected_items。"
                        if rejected_items
                        else ""
                    )
                ),
            },
            attachments=tuple(attachments),
        )

    def _resolve_delivery_item(
        self,
        item: DeliverySelectionItem,
        *,
        scope_id: str,
        result_sets: Sequence[object] = (),
    ) -> tuple[object | None, str, str]:
        """解析一项选择，返回 (ref, 具体原因, 解析来源)。

        多条身份线索必须解析到同一个对象；任何一条线索失败都不能静默忽略。
        """
        refs: list[tuple[object, str]] = []
        for token in item.tokens:
            ref, reason = self._resolve_delivery_token(token, scope_id=scope_id, result_sets=result_sets)
            if ref is None:
                return None, reason, "token"
            refs.append((ref, token))
        for object_id in item.object_ids:
            ref, reason = self._resolve_delivery_token(object_id, scope_id=scope_id, result_sets=result_sets)
            if ref is None:
                return None, reason, "object_id"
            refs.append((ref, object_id))
        if not refs:
            return None, "invalid_reference", ""
        first, source = refs[0]
        for other, _ in refs[1:]:
            if other.key() != first.key():
                # 模型常把同一视频的关键帧/组 ref 与它的 root 原片放在一个对象里：
                # 这不是两个无关对象，而是「这段视频的这一片段」。按 root 归一到
                # 原视频交付；只有共享 root 且选择里确实有该原片时才允许。
                root_ref = self._root_lineage_candidate([item[0] for item in refs])
                if root_ref is None:
                    return None, "conflicting_reference", source
                first, source = root_ref, "root_lineage"
                break
        if item.object_kind and item.object_kind != first.object_kind.value:
            return None, "conflicting_reference", source
        if item.scope_id and first.scope_id and item.scope_id != first.scope_id:
            return None, "cross_scope", source
        if item.root_asset_id and first.root_asset_id and item.root_asset_id != first.root_asset_id:
            return None, "conflicting_reference", source
        if first.stale:
            return None, "stale_reference", source
        if first.scope_id and first.scope_id != scope_id:
            return None, "cross_scope", source
        return first, "", source

    def _root_lineage_candidate(self, refs: Sequence[object]) -> object | None:
        """同一 root 的关键帧/组 + 原片：选择存在歧义时归一到原视频。

        仅当所有引用共享同一个非空 root，且其中确实有一个已解析的原视频资产
        时成立；两条无 root 的图片、不同 root 的候选仍按冲突处理。
        """
        roots = [str(getattr(ref, "root_asset_id", "") or "") for ref in refs]
        if not roots or any(not root for root in roots) or len(set(roots)) != 1:
            return None
        root_id = next(iter(roots))
        for ref in refs:
            if getattr(ref, "object_id", "") != root_id:
                continue
            if not getattr(ref, "is_event", False):
                asset = self._assets.get(root_id)
                if asset is not None and asset.media_type is MediaType.VIDEO:
                    return ref
        return None

    def _resolve_delivery_token(
        self, token: str, *, scope_id: str, result_sets: Sequence[object] = ()
    ) -> tuple[object | None, str]:
        """优先走本回合登记表；没有读取器时按本轮结果集条目兜底。"""
        if self._reads is not None:
            detail = getattr(self._reads, "resolve_deliverable_detail", None)
            if detail is not None:
                ref, reason = detail(token, scope_id=scope_id)
                if ref is not None:
                    return ref, ""
                reason = reason or "unknown_handle"
            else:
                ref = self._reads.resolve_deliverable(token, scope_id=scope_id)
                if ref is not None:
                    return ref, ""
                reason = "unknown_handle"
            # 读取器只认通过它登记的条目；测试/旧装配可能直接写结果集仓储。
            # 歧义/冲突不能被「按结果集顺序找第一个」消解，只有确实没登记时才兜底；
            # 裸句柄同时存在于多个集合时也不猜。
            if reason not in {"unknown_handle", "unseen_object"}:
                return None, reason
            if ":" not in token and len(result_sets) > 1:
                return None, reason
            ref = self._ref_from_result_sets(token, result_sets, scope_id=scope_id)
            if ref is not None:
                return ref, ""
            return None, reason
        ref = self._ref_from_result_sets(token, result_sets, scope_id=scope_id)
        return (ref, "") if ref is not None else (None, "unseen_object")

    def _ref_from_result_sets(
        self, token: str, result_sets: Sequence[object], *, scope_id: str
    ) -> object | None:
        text = str(token or "").strip()
        if not text:
            return None
        target_sets = result_sets
        handle = text
        if ":" in text:
            prefix, _, suffix = text.partition(":")
            matched = [item for item in result_sets if getattr(item, "id", None) == prefix]
            if matched:
                target_sets = matched
                handle = suffix
        for result_set in target_sets:
            if getattr(result_set, "scope_id", scope_id) != scope_id:
                continue
            resolve = getattr(result_set, "resolve_object", None)
            entry = resolve(handle) if resolve is not None else None
            if entry is None:
                # object_id 形选择（read_memory 的 token）不是结果集句柄。
                objects = getattr(result_set, "objects", None)
                for candidate in objects() if objects is not None else ():
                    if handle in {
                        getattr(candidate, "object_id", ""),
                        getattr(candidate, "asset_id", ""),
                    }:
                        entry = candidate
                        break
            if entry is None:
                continue
            if getattr(entry, "stale", False):
                return None
            if self._reads is not None:
                ref_for_entry = getattr(self._reads, "ref_for_entry", None)
                if ref_for_entry is not None:
                    return ref_for_entry(entry, scope_id=scope_id)
            return None
        return None

    @staticmethod
    def _dedupe_video_roots(items: Sequence[Attachment]) -> list[Attachment]:
        """原视频按 root 去重；事件/关键帧引用仍各自保留具体命中。"""
        seen_roots: set[str] = set()
        result: list[Attachment] = []
        for item in items:
            if item.media_type == MediaType.VIDEO.value:
                root = item.root_asset_id or item.asset_id
                if root in seen_roots:
                    continue
                seen_roots.add(root)
            result.append(item)
        return result

    def cite_objects(
        self,
        citations: Sequence[Mapping[str, Any]],
        *,
        scope_id: str,
        allowed_result_set_ids: Sequence[str] = (),
        reads: Sequence[Mapping[str, Any]] = (),
    ) -> tuple[Attachment, ...]:
        """``final_answer.source_citations``：只接受本回合实际返回/读取过的对象。

        引用有效 != 内容被核实：这里只校验对象确实在本轮结果里出现过，信任状态仍由
        工具事实（``facts_from_state``）决定。旧短句柄在本回合有歧义时明确拒绝。
        """
        allowed = set(allowed_result_set_ids)
        items: list[Attachment] = []
        seen: set[tuple[str, str, int, int]] = set()
        for citation in citations[:50]:
            if not isinstance(citation, Mapping):
                raise ValueError("source_citation_invalid")
            set_id = str(citation.get("result_set_id") or "").strip()
            handle = str(
                citation.get("handle") or citation.get("ref_token") or citation.get("object_id") or ""
            ).strip()
            if not handle:
                raise ValueError("source_citation_missing_handle")
            if set_id and set_id not in allowed:
                raise ValueError("source_citation_unknown_result_set")
            token = f"{set_id}:{handle}" if set_id and ":" not in handle else handle
            ref = (
                self._reads.resolve_deliverable(token, scope_id=scope_id) if self._reads is not None else None
            )
            if ref is None:
                raise ValueError("source_citation_unresolved")
            attachment = self._attachment_for_ref(ref, handle, scope_id=scope_id)
            if attachment is None:
                raise ValueError("source_citation_unavailable")
            if ref.resolved_source_kind == "text_asset":
                attachment = self._read_text_citation(attachment, citation, ref, reads)
            key = (
                attachment.object_kind,
                attachment.event_id or attachment.asset_id,
                attachment.offset,
                attachment.end_offset,
            )
            if key in seen:
                continue
            seen.add(key)
            items.append(attachment)
        return tuple(items)

    @staticmethod
    def _read_text_citation(attachment, citation, ref, reads) -> Attachment:
        pages = [
            page
            for page in reads
            if page.get("asset_id") == ref.object_id
            and page.get("scope_id") == ref.scope_id
            and page.get("source_version") == ref.read_fingerprint
            and isinstance(page.get("text"), str)
            and isinstance(page.get("offset"), int)
            and isinstance(page.get("end_offset"), int)
        ]
        if not pages:
            raise ValueError("text_citation_requires_read_memory")
        start = citation.get("offset", pages[-1]["offset"])
        end = citation.get("end_offset", pages[-1]["end_offset"])
        if type(start) is int and type(end) is int:
            for page in reversed(pages):
                if page["offset"] <= start < end <= page["end_offset"]:
                    return replace(
                        attachment,
                        offset=start,
                        end_offset=end,
                        excerpt=page["text"][start - page["offset"] : end - page["offset"]],
                    )
        raise ValueError("text_citation_outside_read_range")

    def _attachment_for_ref(self, ref, handle: str, *, scope_id: str) -> Attachment | None:
        if self._validate_attachment and not self._validate_attachment(ref, scope_id):
            return None
        source_kind = ref.resolved_source_kind
        if ref.is_event:
            # 视频组/场景是原生事件，没有图片 document_id；不因缺它判坏。
            if source_kind in {VIDEO_GROUP, VIDEO_SCENE}:
                if ref.stale:
                    return None
                start, end = self._video_event_seconds(source_kind, ref.native_locator)
                root = self._assets.get(ref.root_asset_id)
                return Attachment(
                    handle=handle,
                    object_kind="event",
                    event_id=ref.object_id,
                    title=(self._reads.label_ref(ref, scope_id=scope_id) if self._reads is not None else ""),
                    source_kind=source_kind,
                    source_id=self._official_source(root, scope_id),
                    root_asset_id=ref.root_asset_id,
                    source_start_sec=start,
                    source_end_sec=end,
                )
            if ref.stale or not ref.document_id:
                return None
            return Attachment(
                handle=handle,
                object_kind="event",
                event_id=ref.object_id,
                document_id=ref.document_id,
                document_revision=ref.document_revision,
                title=(self._reads.label_ref(ref, scope_id=scope_id) if self._reads is not None else ""),
                source_kind=source_kind,
                root_asset_id=ref.root_asset_id,
            )
        asset = self._assets.get(ref.object_id)
        if asset is None or asset.scope_id != scope_id:
            return None
        if asset.media_type is MediaType.TEXT and (
            source_kind != "text_asset" or ref.read_fingerprint != asset.content_sha256
        ):
            return None
        return self._asset_attachment(
            handle,
            asset,
            source_kind=source_kind,
            root_asset_id=ref.root_asset_id,
        )

    @staticmethod
    def _video_event_seconds(
        source_kind: str, locator: Mapping[str, object] | None
    ) -> tuple[float | None, float | None]:
        """视频组/场景的源视频定位秒数；``0`` 是合法起点，不能用 ``or`` 丢掉。"""
        if not isinstance(locator, Mapping):
            return None, None
        if source_kind == VIDEO_GROUP:
            start_key, end_key = "first_frame_sec", "last_frame_sec"
        elif source_kind == VIDEO_SCENE:
            start_key, end_key = "source_start_sec", "source_end_sec"
        else:
            return None, None

        def seconds(value: object) -> float | None:
            if value is None or value == "":
                return None
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        return seconds(locator.get(start_key)), seconds(locator.get(end_key))

    @staticmethod
    def _asset_source_kind(asset: Asset, declared: str = "") -> str:
        if declared:
            return declared
        if asset.parent_asset_id and asset.derived_kind == KEYFRAME_DERIVED_KIND:
            return VIDEO_KEYFRAME
        if asset.media_type is MediaType.TEXT:
            return "text_asset"
        if asset.media_type is MediaType.VIDEO:
            return VIDEO_ASSET
        return IMAGE_ASSET

    def _official_source(self, asset: Asset | None, scope_id: str) -> str:
        if asset is None or asset.scope_id != scope_id:
            return ""
        if asset.external_source_id:
            return asset.external_source_id
        ids = self._source_ids(scope_id, asset.id) if self._source_ids else []
        return ids[0] if ids else ""

    def _asset_attachment(
        self,
        handle: str,
        asset: Asset,
        *,
        source_kind: str = "",
        root_asset_id: str = "",
    ) -> Attachment:
        """资产 → 可打开附件。视频关键帧保留源视频与真实秒数，不伪装成普通原图。"""
        kind = self._asset_source_kind(asset, source_kind)
        start = end = None
        root = root_asset_id
        if kind == VIDEO_KEYFRAME:
            start = end = asset.source_timestamp_sec
            root = root or asset.parent_asset_id or ""
        elif kind == VIDEO_ASSET:
            root = root or asset.id
        source = self._assets.get(root) if root and root != asset.id else asset
        return Attachment(
            handle=handle,
            source_id=self._official_source(source, asset.scope_id),
            source_type=asset.source_metadata.document_type,
            title=asset.source_metadata.title,
            source_timestamp=asset.capture_time.raw if asset.media_type is MediaType.TEXT else "",
            asset_id=asset.id,
            file_name=asset.file_name,
            media_type=asset.media_type.value,
            source_kind=kind,
            root_asset_id=root,
            source_start_sec=start,
            source_end_sec=end,
        )

    # ---- query_photo_people -------------------------------------------------

    def cite_sources(
        self, citations: Sequence[Mapping[str, Any]], *, scope_id: str, reads: Sequence[Mapping[str, Any]]
    ) -> tuple[Attachment, ...]:
        """引用必须绑定本轮实际读取的原文范围，句柄在其所属结果集内解析。"""
        items: list[Attachment] = []
        seen: set[tuple[str, int, int]] = set()
        for citation in citations[:20]:
            set_id, handle = str(citation.get("result_set_id") or ""), str(citation.get("asset_handle") or "")
            matching = [
                read
                for read in reads
                if read.get("result_set_id") == set_id and read.get("asset_handle") == handle
            ]
            if not matching:
                raise ValueError("来源引用需先使用 read_source_text 读取原文")
            result = self._result_sets.get(set_id)
            asset_id = result.resolve(handle) if result is not None and result.scope_id == scope_id else None
            asset = self._assets.get(asset_id) if asset_id else None
            if asset is None or asset.scope_id != scope_id or asset.media_type is not MediaType.TEXT:
                raise ValueError("来源引用不属于本轮可访问的文本资料")
            read = matching[-1]
            offset = citation.get("offset", read["offset"])
            end = citation.get("end_offset", int(read["offset"]) + len(str(read["text"])))
            if (
                type(offset) is not int
                or type(end) is not int
                or not any(
                    int(r["offset"]) <= offset < end <= int(r["offset"]) + len(str(r["text"]))
                    for r in matching
                )
            ):
                raise ValueError("引用范围需位于实际读取的原文内")
            key = (asset.id, offset, end)
            if key in seen:
                continue
            seen.add(key)
            original = self._observations.list_by_asset(asset.id)[0].source_text
            items.append(
                Attachment(
                    handle=handle,
                    asset_id=asset.id,
                    file_name=asset.file_name,
                    media_type="text",
                    source_type=asset.source_metadata.document_type or "document",
                    source_id=asset.external_source_id or asset.id,
                    title=asset.source_metadata.title,
                    source_timestamp=asset.capture_time.raw,
                    offset=offset,
                    end_offset=end,
                    excerpt=original[offset:end],
                )
            )
        return tuple(items)

    def read_source_text(self, arguments: Mapping[str, Any], *, scope_id: str) -> ToolOutcome:
        result_set = self._result_sets.get(str(arguments.get("result_set_id") or ""))
        if result_set is None:
            return _failure("unknown_result_set", "请先检索相关文本资料。")
        if result_set.scope_id != scope_id:
            return _failure("scope_mismatch", "这个结果集不属于当前资料范围。")

        handle = str(arguments.get("asset_handle") or "").strip()
        asset_id = result_set.resolve(handle)
        if asset_id is None:
            return _failure("bad_handle", "请使用当前检索预览中返回的 handle。")
        asset = self._assets.get(asset_id)
        if asset is None or asset.scope_id != scope_id:
            return _failure("asset_unavailable", "当前资料范围内已无法读取这条资料。")
        if asset.media_type is not MediaType.TEXT:
            return _failure("unsupported_media_type", "请选择 media_kind=text 的资料。")

        observations = self._observations.list_by_asset(asset.id)
        text = observations[0].source_text if observations else ""
        if not text:
            return _failure("source_text_unavailable", "这条资料没有可读取的原文。")
        offset = arguments.get("offset", 0)
        if type(offset) is not int or not 0 <= offset < len(text):
            return _failure("bad_offset", "请从 0 开始，或用上一段返回的 next_offset 续读。")
        end = min(offset + SOURCE_TEXT_PAGE_CHARS, len(text))
        page = {
            "result_set_id": result_set.id,
            "asset_handle": handle,
            "text": text[offset:end],
            "offset": offset,
            "next_offset": end if end < len(text) else None,
            "total_chars": len(text),
            **_text_source_metadata(asset),
        }
        return ToolOutcome(
            observation={**page, "asset_id": asset.id, "result_set_id": result_set.id},
            model_visible=page,
        )

    # ---- get_person_profile -------------------------------------------------

    def person_profile(self, name: str, *, scope_id: str, include_portrait: bool = False) -> ToolOutcome:
        if not name:
            return _failure("empty_person", "person 不能为空。")
        try:
            profile = self._people.lookup(
                clean_person_name(name), scope_id, include_portrait=include_portrait
            )
        except AmbiguousPersonName:
            return _failure("ambiguous_person", "有多位已确认人物匹配这个姓名，请补充信息。")
        if profile is None or not profile.confirmed:
            return ToolOutcome(
                observation={"person": name, "found": False},
                model_visible={
                    "person": name,
                    "found": False,
                    "note": "没有找到这位已确认人物的档案，请如实说明无法确认，不要编造。",
                },
                # 身份层还没建起来（S5）。封口而不是让门禁反复逼模型去查一个查不到的东西。
                blocks=EvidenceType.PERSON_PROFILE,
            )
        visible: dict[str, Any] = {
            "person": profile.name,
            "aliases": list(profile.aliases),
            "membership": profile.membership,
            "relationships": [
                {"predicate": item.predicate, "other_name": item.other_name, "source": item.source}
                for item in profile.relationships
            ],
        }
        if profile.membership_source:
            visible["membership_source"] = profile.membership_source
        if profile.family_role_label:
            visible["family_role_label"] = profile.family_role_label
        if include_portrait:
            if profile.photo_portrait:
                visible["photo_portrait"] = profile.photo_portrait
            elif profile.summary and profile.summary_source:
                visible.update(summary=profile.summary, summary_source=profile.summary_source)
        return ToolOutcome(
            # 两份投影的差集就是这个工具的信息边界（见模块 docstring）：内部那份多一个
            # 「有几条关系」——那是给账本与门禁看的量，模型不需要它，给了反而会拿数量
            # 当答案。关系本身逐条进 model_visible，因为模型要答的就是「谁是谁的谁」。
            observation={
                "person": profile.name,
                "found": True,
                "membership": profile.membership,
                "relationship_count": len(profile.relationships),
                "entity_id": profile.entity_id,
                "aliases": list(profile.aliases),
                "relationships": [
                    {
                        "predicate": item.predicate,
                        "other_name": item.other_name,
                        "aliases": item.other_aliases,
                    }
                    for item in profile.relationships
                ],
            },
            model_visible=visible,
        )


def asset_ids_of(outcome: ToolOutcome) -> Sequence[str]:
    """内部投影里的资产 id。交付与统计走这里，不走 ``model_visible``。"""
    raw = outcome.observation.get("asset_ids")
    if isinstance(raw, list):
        return [str(item) for item in raw]
    return []
