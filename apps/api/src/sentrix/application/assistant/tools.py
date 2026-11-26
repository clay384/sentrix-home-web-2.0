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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from sentrix.application.assistant.query_memory_facts import QueryMemoryFacts
from sentrix.application.assistant.tool_outcome import ToolOutcome, failure
from sentrix.application.assistant.tool_reads import MemoryReadTools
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
from sentrix.domain.media.memory_refs import (
    IMAGE_ASSET,
    VIDEO_ASSET,
    VIDEO_GROUP,
    VIDEO_KEYFRAME,
    VIDEO_SCENE,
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
        retrieval: RetrieveEvidence,
        assets: AssetRepository,
        result_sets: ResultSetRepository,
        people: PersonDirectory,
        memory_facts: QueryMemoryFacts,
        faces: FaceRepository,
        observations: ObservationRepository,
        photo_inspector: PhotoInspector,
        person_crops: PersonCropRenderer,
        asset_places: AssetPlaceRepository | None = None,
        events: EventRepository | None = None,
        limits: ToolLimits | None = None,
        spaces: SpaceRepository | None = None,
        reads: MemoryReadTools | None = None,
    ) -> None:
        self._limits = limits or ToolLimits()
        self._retrieval = retrieval
        self._assets = assets
        self._result_sets = result_sets
        self._people = people
        self._memory_facts = memory_facts
        self._spaces = spaces
        # 照片的**行政地点**（导入期由 EXIF GPS 反解而来）。preview 的 ``place``
        # 必须取这一份而不是 ``observations.place``——理由见 ``_place_label``。
        self._asset_places = asset_places
        # A video/keyframe result must expose its scene-aligned transcript to the agent.
        # Retrieval can find the video from transcript text, but an asset-only preview
        # would otherwise hide the event memory and send spoken-content questions to OCR.
        self._events = events
        # ``query_photo_people`` 的两条读路径（T122）。两者都是**只读**，
        # 且都只被这一个工具用——不是通用能力。
        self._faces = faces
        self._observations = observations
        # ``inspect_photo`` 的两件（T123）：把问题问给图的那一层，与目标人物的
        # 头肩裁剪件。裁剪走端口而不是在这里 import PIL——domain-purity 把 PIL 点名禁了。
        self._photo_inspector = photo_inspector
        self._crops = person_crops
        # 统一检索/读取/临时查看的 handler；装配根按新契约注入。
        self._reads = reads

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
            return self._read_source_text(arguments, scope_id=scope_id)
        if name == "get_person_profile":
            return self._person(
                arguments,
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
        handles: Sequence[Any],
        *,
        scope_id: str,
        fallback_result_set_ids: Sequence[str] = (),
    ) -> ToolOutcome:
        """把终止动作里的 ``selected_image_handles`` 解成可打开的附件。

        **它不是一次工具调用**：调用方是 ``run_turn`` 的收尾分支，交付与作答在同一步里
        完成（1.0 ``runtime.py:309`` 的 ``final`` 动作字段）。走 ``execute()`` 那条路
        等于把它重新变成一次独立的工具调用——那正是这一版要修掉的东西。

        ``fallback_result_set_ids`` 是本轮更早的结果集。模型可能先检索 A、再检索 B，
        最后交付 A 里的 handle；只认 ``current_result_set_id`` 会把这种正确交付判成
        ``unknown_result_set``（实测 41 次）。按顺序尝试，第一个存在且 scope 匹配的胜出。
        """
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
            if not handles:
                return ToolOutcome(
                    observation={"result_set_id": "", "delivered": 0, "rejected": []},
                    model_visible={
                        "result_set_id": "",
                        "delivered": 0,
                        "rejected": [],
                        "note": "这一轮没有要展示给用户的素材。",
                    },
                )
            return _failure("unknown_result_set", "结果集不存在。请先调用 search_memories。")

        raw_handles = handles
        if not isinstance(raw_handles, (list, tuple)):
            return _failure("missing_handle", 'handles 必须是 handle 数组，例如 ["photo_1"]。')
        # **空数组是合法的「这一轮不交图」，不是错误。** 产品口径写在
        # ``domain/assistant/tools.py`` 的 ``FINAL_ANSWER`` 注释里：「模型没选 → 交付为空
        # 合法」；``tool_policy`` 判「缺」的判据同样是键不在/null/空串，**不是 falsy**。
        # 此前这里收 ``[]`` 就回 ``missing_handle``，于是「模型明确回答这轮不交图」在轨迹里
        # 被记成一次失败——同一件事在策略层合法、在交付层是错误码。
        if not raw_handles:
            return ToolOutcome(
                observation={"result_set_id": result_set.id, "delivered": 0, "rejected": []},
                model_visible={
                    "result_set_id": result_set.id,
                    "delivered": 0,
                    "rejected": [],
                    "note": "这一轮没有要展示给用户的素材。",
                },
            )

        attachments: list[Attachment] = []
        rejected: list[str] = []
        seen: set[str] = set()
        for item in raw_handles:
            handle = str(item or "").strip()
            # 去重与上限照 1.0 ``_normalize_selected_image_handles``（``runtime.py:239-251``）：
            # 重复的忽略，凑够 ``MAX_DELIVERED_PHOTOS`` 就停。2.0 此前两者都没有——上限
            # 只在 JSON Schema 的 ``maxItems`` 里声明，那不保证端点会守。
            if not handle or handle in seen:
                continue
            if len(attachments) >= MAX_DELIVERED_OBJECTS:
                break
            seen.add(handle)
            # 统一解析器优先：裸短句柄在本回合有歧义时必须拒绝，不能因为当前结果集
            # 恰好也有一个同名 handle 就任选一个。
            if self._reads is not None:
                ref = self._reads.resolve_deliverable(handle, scope_id=scope_id)
                if ref is None:
                    rejected.append(handle)
                    continue
                attachment = self._attachment_for_ref(ref, handle, scope_id=scope_id)
                if attachment is None:
                    rejected.append(handle)
                    continue
                attachments.append(attachment)
                continue
            # 旧装配（没有统一读取器）保底走结果集条目。
            entry = None
            for candidate_set in result_sets:
                entry = candidate_set.resolve_object(handle)
                if entry is not None:
                    break
            if entry is None:
                rejected.append(handle)
                continue
            if entry.is_event:
                # 事件交付指向已有详情；视频组/场景没有图片 document_id，不能因此判坏。
                if entry.stale:
                    rejected.append(handle)
                    continue
                if entry.source_kind in {VIDEO_GROUP, VIDEO_SCENE}:
                    start, end = self._video_event_seconds(
                        entry.source_kind, entry.native_locator
                    )
                    attachments.append(
                        Attachment(
                            handle=handle,
                            object_kind="event",
                            event_id=entry.object_id,
                            title=(
                                self._reads.label(entry, scope_id=scope_id)
                                if self._reads is not None
                                else ""
                            ),
                            source_kind=entry.source_kind,
                            root_asset_id=entry.root_asset_id,
                            source_start_sec=start,
                            source_end_sec=end,
                        )
                    )
                    continue
                if not entry.document_id:
                    rejected.append(handle)
                    continue
                attachments.append(
                    Attachment(
                        handle=handle,
                        object_kind="event",
                        event_id=entry.object_id,
                        document_id=entry.document_id,
                        document_revision=entry.document_revision,
                        title=(
                            self._reads.label(entry, scope_id=scope_id)
                            if self._reads is not None
                            else ""
                        ),
                        source_kind=entry.source_kind,
                        root_asset_id=entry.root_asset_id,
                    )
                )
                continue
            asset_id = entry.asset_id
            if not asset_id:
                rejected.append(handle)
                continue
            asset = self._assets.get(asset_id)
            if asset is None:
                # 向量还在、资产没了。产品硬约束第 5 条：只返回**可打开的**原图。
                log.warning("交付的 handle 指向一个已不存在的资产，已丢弃: %s", asset_id)
                rejected.append(handle)
                continue
            if asset.media_type is MediaType.TEXT:
                rejected.append(handle)
                continue
            attachments.append(
                self._asset_attachment(
                    handle,
                    asset,
                    source_kind=entry.source_kind,
                    root_asset_id=entry.root_asset_id,
                )
            )

        attachments = self._dedupe_video_roots(attachments)
        if not attachments:
            return _failure(
                "bad_handle",
                "这些 handle 都不在当前结果集里。请只用 search_memories / get_result_page 返回的 handle。",
            )
        return ToolOutcome(
            observation={
                "result_set_id": result_set.id,
                "delivered": len(attachments),
                "rejected": rejected,
            },
            model_visible={
                "result_set_id": result_set.id,
                "delivered": len(attachments),
                "rejected": rejected,
                # **交的是什么，让模型自己看得见。** 此前只有条数，「我交的这张是照片
                # 还是视频」在模型这一侧无从判断——而它正是「交付了视频抽帧、同时说
                # 没找到视频」那个矛盾的来源。
                "media_types": sorted({item.media_type for item in attachments if item.media_type}),
                "source_kinds": sorted({item.source_kind for item in attachments if item.source_kind}),
                "note": "这些素材已经展示给用户了；原视频按 root 去重，引用仍保留具体命中组/片段。",
            },
            attachments=tuple(attachments),
        )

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
    ) -> tuple[Attachment, ...]:
        """``final_answer.source_citations``：只接受本回合实际返回/读取过的对象。

        引用有效 != 内容被核实：这里只校验对象确实在本轮结果里出现过，信任状态仍由
        工具事实（``facts_from_state``）决定。旧短句柄在本回合有歧义时明确拒绝。
        """
        allowed = set(allowed_result_set_ids)
        items: list[Attachment] = []
        seen: set[tuple[str, str]] = set()
        for citation in citations[:50]:
            if not isinstance(citation, Mapping):
                raise ValueError("source_citation_invalid")
            set_id = str(citation.get("result_set_id") or "").strip()
            handle = str(
                citation.get("handle")
                or citation.get("ref_token")
                or citation.get("object_id")
                or ""
            ).strip()
            if not handle:
                raise ValueError("source_citation_missing_handle")
            if set_id and set_id not in allowed:
                raise ValueError("source_citation_unknown_result_set")
            token = f"{set_id}:{handle}" if set_id and ":" not in handle else handle
            ref = (
                self._reads.resolve_deliverable(token, scope_id=scope_id)
                if self._reads is not None
                else None
            )
            if ref is None:
                raise ValueError("source_citation_unresolved")
            attachment = self._attachment_for_ref(ref, handle, scope_id=scope_id)
            if attachment is None:
                raise ValueError("source_citation_unavailable")
            key = (attachment.object_kind, attachment.event_id or attachment.asset_id)
            if key in seen:
                continue
            seen.add(key)
            items.append(attachment)
        return tuple(items)

    def _attachment_for_ref(
        self, ref, handle: str, *, scope_id: str
    ) -> Attachment | None:
        source_kind = ref.resolved_source_kind
        if ref.is_event:
            # 视频组/场景是原生事件，没有图片 document_id；不因缺它判坏。
            if source_kind in {VIDEO_GROUP, VIDEO_SCENE}:
                if ref.stale:
                    return None
                start, end = self._video_event_seconds(source_kind, ref.native_locator)
                return Attachment(
                    handle=handle,
                    object_kind="event",
                    event_id=ref.object_id,
                    title=(
                        self._reads.label_ref(ref, scope_id=scope_id)
                        if self._reads is not None
                        else ""
                    ),
                    source_kind=source_kind,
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
                title=(
                    self._reads.label_ref(ref, scope_id=scope_id)
                    if self._reads is not None
                    else ""
                ),
                source_kind=source_kind,
                root_asset_id=ref.root_asset_id,
            )
        asset = self._assets.get(ref.object_id)
        if asset is None or asset.scope_id != scope_id or asset.media_type is MediaType.TEXT:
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
        if asset.media_type is MediaType.VIDEO:
            return VIDEO_ASSET
        return IMAGE_ASSET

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
        return Attachment(
            handle=handle,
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

    def _read_source_text(self, arguments: Mapping[str, Any], *, scope_id: str) -> ToolOutcome:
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

    def _person(
        self, arguments: Mapping[str, Any], *, scope_id: str, include_portrait: bool = False
    ) -> ToolOutcome:
        name = str(arguments.get("person") or "").strip()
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


def is_empty_result(outcome: ToolOutcome) -> bool:
    total = outcome.observation.get("total")
    return isinstance(total, int) and total == 0


@dataclass(frozen=True, slots=True)
class DeliveredPhotos:
    """本回合累计交付的照片。只由模型在终止动作里**显式**填的 ``selected_image_handles``
    产生——1.0 的交付口径（``runtime.py:1404``）明确不做回填：「模型没选、或答案本就没有
    依据图（拒答/闲聊）→ 交付为空，这是合法状态」。"""

    items: tuple[Attachment, ...] = field(default_factory=tuple)

    def merge(self, attachments: Sequence[Attachment]) -> DeliveredPhotos:
        def key(item: Attachment) -> tuple[str, str]:
            # 事件没有 asset_id；按 object_kind+event_id 去重，否则第二个事件会被空串吞掉。
            if item.object_kind == "event":
                return ("event", item.event_id)
            return ("asset", item.asset_id)

        seen = {key(item) for item in self.items}
        return DeliveredPhotos(
            items=self.items + tuple(item for item in attachments if key(item) not in seen)
        )

    @property
    def asset_ids(self) -> tuple[str, ...]:
        return tuple(item.asset_id for item in self.items)
