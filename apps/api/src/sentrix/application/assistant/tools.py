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

import dataclasses
import logging
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from sentrix.application.assistant.query_memory_facts import QueryMemoryFacts
from sentrix.application.assistant.tool_outcome import ToolOutcome, failure
from sentrix.application.assistant.tool_reads import MemoryReadTools
from sentrix.application.retrieval.retrieve_evidence import EvidenceRequest, RetrieveEvidence
from sentrix.application.retrieval.retrieve_graph import graph_direction, graph_intent
from sentrix.domain.assistant.evidence_binding import fact_value_type
from sentrix.domain.assistant.evidence_ledger import (
    EvidenceRequirement,
    EvidenceType,
    RequirementValueType,
    clean_person_name,
    split_person_scope,
)
from sentrix.domain.assistant.models import AmbiguousPersonName, Attachment, PersonProfile
from sentrix.domain.assistant.ports import PersonDirectory, ResultSetRepository
from sentrix.domain.assistant.result_set import PAGE_SIZE, ResultSet, ResultSetEntry
from sentrix.domain.assistant.tools import (
    MAX_DELIVERED_OBJECTS,
    MAX_DELIVERED_PHOTOS,
    SOURCE_TEXT_PAGE_CHARS,
)
from sentrix.domain.identity.ports import FaceRepository, PersonCropRenderer
from sentrix.domain.media.inspection import CERTAINTY_SUPPORTED
from sentrix.domain.media.models import Asset, MediaType, Observation
from sentrix.domain.media.ports import (
    AssetRepository,
    ObservationRepository,
    PhotoInspector,
    RecordedPhotoInspector,
)
from sentrix.domain.memories.ports import EventRepository
from sentrix.domain.places.ports import AssetPlaceRepository
from sentrix.domain.retrieval.conditions import Condition, Strictness
from sentrix.domain.retrieval.fact_query import FactRejection
from sentrix.domain.retrieval.time_expression import parse_time_expression
from sentrix.domain.spaces.ports import SpaceRepository

log = logging.getLogger("sentrix.assistant.tools")

# 1.0 ``tools.py:2125`` 的 ``arguments.get("question") or "请描述这张照片"``。
DEFAULT_INSPECT_QUESTION = "请描述这张照片"

DEFAULT_SEARCH_LIMIT = 6
MAX_SEARCH_LIMIT = 6

_WHO_SUFFIX = re.compile(r"(?:请问\s*)?([^，。？！?！]{1,80}?)\s*是谁(?:呀|啊|呢)?")
_WHO_PREFIX = re.compile(r"(?:请问\s*)?谁是\s*([^，。？！?！]{1,80})")
_PERSON_PHOTOS = re.compile(
    r"(?:请\s*)?(?:给我看看|给我找|帮我找|找一下|查找|找|看看|看一下)?\s*"
    r"([^，。？！?！]{1,80}?)\s*的\s*(?:照片|图片)"
)


def _person_question(question: str) -> tuple[str, bool] | None:
    query = question.strip().rstrip("？?。!！").strip()
    for pattern, photos_requested in ((_WHO_SUFFIX, False), (_WHO_PREFIX, False), (_PERSON_PHOTOS, True)):
        if match := pattern.fullmatch(query):
            return clean_person_name(match.group(1)), photos_requested
    return None


@dataclass(frozen=True, slots=True)
class KnownPersonAnswer:
    answer: str
    person: PersonProfile | None = None
    result_set: ResultSet | None = None
    attachments: tuple[Attachment, ...] = ()
    photos_requested: bool = False


# 复合摘要的三个上限，逐条取自 1.0 ``agent_runtime/tools.py:371-414`` 的
# ``_observation_summary``（单段文字 120 字、整串 300 字、列表取前 8 项）。
#
# **它们不是节流阀。** 实测这份摘要在真机上的中位数只有 136 字，上限几乎从不生效；
# 它是防「一条异常长的 caption 或一份 1000 字的 OCR 把上下文吃掉」的兜底。
# 不加的话，一页 12 条 preview 的摘要最坏可以是 12×1000 字——而最小窗口只有 6144。
_SUMMARY_TEXT_LIMIT = 300
_SUMMARY_OCR_LIMIT = 120
_SUMMARY_LIST_LIMIT = 8

# 融合层的证据分级 → 给模型看的相关性强度。1.0 用的正是这三个词
# （``agent_runtime/tools.py:1770``：``"strong" if _aid in event_member_ids else
# "approximate"``），但它判的是「是不是事件成员」——那个判据在 2.0 没有对应物。
# 2.0 判的是**这条候选被哪一类通道召回**：``anchor``（metadata / entity，确定性锚点，
# 融合时还额外加过 1.0 的固定加成）比 ``semantic``（相似度命中）更硬。
_LEVEL_BY_EVIDENCE_CLASS: Mapping[str, str] = {
    "anchor": "exact",
    "semantic": "strong",
    "expander": "approximate",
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


def _group_photo_rows(preview: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """这一页里人数 ≥ 2 的候选，按 handle 列出。

    **不搬 1.0 的 ``description`` 那一格**（它存的是 ``caption[:240]``）：预览里已经有
    ``evidence_summary`` 了，同一段文字发两遍是白花 token。
    """
    return [
        {"handle": item["handle"], "group_size": int(item["people_count"])}
        for item in preview
        if int(item["people_count"]) >= GROUP_PHOTO_MIN_PEOPLE
    ]


def _observation_summary(observation: Observation | None, *, limits: ToolLimits | None = None) -> str:
    """一条观察压成给模型看的一句话。分段顺序照 1.0，用 2.0 现成的列。

    ``caption → activity → place → objects[:8] → clothing[:8] → 文字：…``

    2.0 原先只给 ``caption``，而 ``Observation`` 上有八个语义列。**这正是那条因果链
    的起点**：``objects`` / ``clothing`` / ``ocr_text`` 恰恰是模型会去调
    ``inspect_photo`` / ``read_photo_text`` 才拿得到的东西，摘要里没有它们，模型就
    只能逐张精读去确认「这张是不是我要找的」——精读调用从 0.97 次/题涨到 3.4 次/题，
    撞上 ``max_inspections = 3`` 之后开始成片被拒。
    """
    if observation is None:
        return ""
    limit = limits or ToolLimits()
    parts: list[str] = []
    for value in (observation.caption, observation.activity, observation.place):
        text = (value or "").strip()
        if text and text not in parts:
            parts.append(text)
    for values in (observation.objects, observation.clothing):
        labels: list[str] = []
        for value in values:
            text = str(value or "").strip()
            if text and text not in labels:
                labels.append(text)
        if labels:
            parts.append("、".join(labels[: limit.summary_list_items]))
    ocr = (observation.ocr_text or "").strip()
    if ocr:
        parts.append(f"文字：{ocr[: limit.summary_ocr_chars]}")
    return "；".join(parts)[: limit.summary_text_chars]


# 工具结果封套已拆到 ``tool_outcome``；这里保留名字导入，旧调用方不用改。
_failure = failure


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


def _clamp_limit(value: Any) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return DEFAULT_SEARCH_LIMIT
    return min(MAX_SEARCH_LIMIT, max(1, parsed))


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

    def _search(
        self,
        arguments: Mapping[str, Any],
        *,
        scope_id: str,
        now: datetime,
        graph_enabled: bool = True,
        question: str = "",
        requirements: Sequence[EvidenceRequirement] = (),
    ) -> ToolOutcome:
        query = str(arguments.get("query") or "").strip()
        if not query:
            return _failure("empty_query", "query 不能为空，请用用户问题里的实词。")
        source_type = str(arguments.get("source_type") or "all")
        if source_type not in {"all", "email", "document"}:
            return _failure("invalid_source_type", "source_type 需为 all、email 或 document")

        scopes = [dict(item.scope) for item in requirements]
        names = tuple(dict.fromkeys(scope["person"] for scope in scopes if scope.get("person")))
        try:
            groups = [self._search_people(name, scope_id) for name in names]
            if not groups:
                simple = _person_question(question or query)
                exact_name = simple[0] if simple else ""
                if not exact_name and query == question.strip().rstrip("？?。!！"):
                    exact_name = clean_person_name(query)
                if exact_name:
                    person = self._people.lookup(exact_name, scope_id)
                    if person and person.confirmed and person.entity_id:
                        groups = [(person,)]
        except AmbiguousPersonName:
            return _failure("ambiguous_person", "有多位已确认人物匹配这个姓名，请补充信息。")
        if any(not group for group in groups):
            return _failure("unresolved_person", "无法确认提到的相册人物，请核对姓名或别名。")

        if re.search(r"合照|合影", question or query) and len(groups) > 1:
            groups = [tuple(dict.fromkeys(person for group in groups for person in group))]
        person_assets: dict[str, tuple[str, ...]] = {}
        people_by_asset: dict[str, dict[str, tuple[str, ...]]] = {}
        for group in groups:
            for person in group:
                if person.entity_id not in person_assets:
                    person_assets[person.entity_id] = self._people.asset_ids(person)
            # The first person's ordering is by capture time. Keep it when intersecting.
            first_ids = person_assets[group[0].entity_id]
            common = set(first_ids)
            for person in group[1:]:
                common.intersection_update(person_assets[person.entity_id])
            names_and_aliases = {person.name: person.aliases for person in group}
            for asset_id in first_ids:
                if asset_id in common:
                    people_by_asset.setdefault(asset_id, {}).update(names_and_aliases)

        times = {scope["time"] for scope in scopes if scope.get("time")}
        places = {scope["place"] for scope in scopes if scope.get("place")}
        time = next(iter(times)) if groups and len(times) == 1 else ""
        place = next(iter(places)) if groups and len(places) == 1 else ""
        bounds = parse_time_expression(time)
        conditions = [Condition("time", time, key="time")] if bounds else []
        if place:
            conditions.append(Condition("place", place, key="place", strictness=Strictness.SEMANTIC))
        excluded_scopes = (
            frozenset(space.id for space in self._spaces.list_all() if not space.include_in_people)
            if not scope_id and self._spaces is not None
            else frozenset()
        )

        result = self._retrieval.execute(
            EvidenceRequest(
                text=query,
                scope_id=scope_id,
                limit=DEFAULT_SEARCH_LIMIT,
                graph_enabled=graph_enabled,
                linked_person_assets=tuple(people_by_asset) if groups else None,
                time_bounds=bounds,
                place=place,
                conditions=tuple(conditions),
                excluded_scopes=excluded_scopes,
                source_types=(source_type,) if source_type != "all" else (),
            )
        )
        result_set = ResultSet(
            id=f"rs_{uuid.uuid4().hex[:12]}",
            scope_id=scope_id,
            query=query,
            asset_ids=tuple(hit.asset_id for hit in result.hits),
            created_at=now,
            evidence_classes={hit.asset_id: hit.evidence_class for hit in result.hits},
        )
        self._result_sets.add(result_set)
        channel_trace = [
            {
                "channel": trace.channel,
                "status": trace.status,
                "candidate_count": trace.candidate_count,
                "latency_ms": trace.latency_ms,
                "backend": trace.backend,
                "reason": trace.reason,
            }
            for trace in result.channel_trace
        ]
        graph_trace = next((trace for trace in channel_trace if trace["channel"] == "graph"), None)
        return self._page_outcome(
            result_set,
            page_no=1,
            confirmed_people=people_by_asset,
            extra={
                "backend": result.backend,
                "degraded": result.degraded,
                "degraded_reason": result.degraded_reason,
                "authoritative_vectors": result.authoritative_vectors,
                # 图评测只读这份内部遥测；不要放进 model_visible，避免模型把
                # 「图前/图后」候选数量当作答案事实。
                "retrieval_channels": channel_trace,
                "graph_routed": graph_trace is not None,
                # degraded 只表示图通道被尝试但不可用；只有 ok 才能说图实际参与了检索。
                "graph_enabled": graph_trace is not None and graph_trace["status"] == "ok",
                "graph_candidate_asset_ids": list(result.graph_asset_ids),
                "graph_primary_asset_ids": list(result.primary_asset_ids),
                "graph_fused_asset_ids": list(result.fused_asset_ids),
                "graph_policy": {"intent": graph_intent(query), "direction": graph_direction(query)},
                "filters_applied": {"time": time} if bounds else {},
            },
        )

    def _search_people(self, name: str, scope_id: str) -> tuple[PersonProfile, ...]:
        profile = self._people.lookup(clean_person_name(name), scope_id)
        if profile and profile.confirmed and profile.entity_id:
            return (profile,)
        parts = split_person_scope(name)
        if len(parts) == 1:
            return ()
        people: dict[str, PersonProfile] = {}
        for part in parts:
            profile = self._people.lookup(part, scope_id)
            if profile is None or not profile.confirmed or not profile.entity_id:
                return ()
            people[profile.entity_id] = profile
        return tuple(people.values())

    # ---- get_result_page ----------------------------------------------------

    def _page(self, arguments: Mapping[str, Any], *, scope_id: str) -> ToolOutcome:
        result_set = self._result_sets.get(str(arguments.get("result_set_id") or ""))
        if result_set is None:
            return _failure("unknown_result_set", "结果集不存在。请重新调用 search_memories。")
        if result_set.scope_id != scope_id:
            return _failure("scope_mismatch", "这个结果集不属于当前相册。")
        try:
            page_no = max(1, int(arguments.get("page") or 1))
        except (TypeError, ValueError):
            page_no = 1
        total = len(result_set.asset_ids)
        # **候选只有一页时没有“下一页”可翻。** 旧行为是照常返回第 1 页，模型于是
        # 养成“检索完再翻一次”的习惯（158 实测 15 次翻页里 14 次要的是第 1 页，
        # 每次白花一个约 22s 的模型步）。现在直接拒绝，并在文案里说清“已经全给过”。
        if total <= PAGE_SIZE:
            return _failure(
                "single_page_only",
                f"这次检索只找到 {total} 张候选，已经在 search_memories 的返回里全部给出，"
                "没有第二页。请直接基于已经看到的内容作答。",
            )
        # 第 1 页就是 search 的返回，再要一次是纯重复；而翻页工具整个回合只会出现
        # 一次（成功后 JIT 剪掉），把这一次用在重读第 1 页上等于放弃了第 13 张之后的
        # 候选。直接拒绝，并告诉它该用 page=2。
        if page_no < 2:
            return _failure(
                "first_page_already_shown",
                "第 1 页就是 search_memories 返回的那 6 张，内容相同。"
                "翻页请用 page=2（第 7 张起，直到最后）。",
            )
        return self._page_outcome(result_set, page_no=page_no)

    def _page_outcome(
        self,
        result_set: ResultSet,
        *,
        page_no: int,
        extra: Mapping[str, Any] | None = None,
        confirmed_people: Mapping[str, Mapping[str, tuple[str, ...]]] | None = None,
    ) -> ToolOutcome:
        page = result_set.page(page_no)
        preview = [self._preview(entry) for entry in page.entries]
        people_by_asset: dict[str, tuple[str, ...]] = {}
        if confirmed_people:
            for entry, row in zip(page.entries, preview, strict=True):
                if matched := confirmed_people.get(entry.asset_id):
                    row["people"] = list(dict.fromkeys([*row.get("people", []), *matched]))
                    row["people_count"] = max(row["people_count"], len(matched))
                    people_by_asset[entry.asset_id] = tuple(
                        dict.fromkeys(
                            name for canonical, aliases in matched.items() for name in (canonical, *aliases)
                        )
                    )
        # 1.0 ``_RETRIEVAL_TOP_KEEP`` 里那三个 ``group_photo_*`` 的等价物，**判据换了**
        # （见 ``_group_photo_rows``）。
        group_rows = _group_photo_rows(preview)
        model_visible: dict[str, Any] = {
            "result_set_id": result_set.id,
            "query": result_set.query,
            "page": page.page,
            "page_size": page.page_size,
            # ``total`` 从 2026-10-27 起进 model_visible：模型需要知道“一共几张、
            # 还有没有第二页”。1.0 隐藏它是怕模型把候选池数量直接当成答案里的统计
            # 数字；工具描述里已明确写「这是本次检索的候选数，不是相册里的真实数量」，
            # ``has_more`` 的布尔语义也保留。
            "total": page.total,
            "has_more": page.has_more,
            # 1.0 ``_RETRIEVAL_TOP_KEEP`` 里的一个字段：这一页**有没有东西可以精读**。
            # 与 ``has_more`` 不是一件事——前者问「这批候选能不能继续取证」，后者问
            # 「后面还有没有更多候选」。翻到最后一页时前者为真、后者为假。
            "can_inspect": bool(preview),
            # 「这一页里有几张合影、各是几人」。**这是从 ``preview[].people_count``
            # 现算的聚合**，不是另一次推理——模型数 6–12 行不可靠，这一句替它数。
            "group_photo_count": len(group_rows),
            "group_photo_sizes": sorted({row["group_size"] for row in group_rows}),
            "group_photo_rows": group_rows,
            "preview": preview,
        }
        # 第一页只保留模型真正需要读的候选与合影汇总；内部 observation 仍保存全部
        # 控制字段，JIT / 证据绑定 / 翻页判定继续从 observation 读。
        if page_no == 1:
            for key in ("result_set_id", "query", "page", "page_size", "total", "has_more", "can_inspect"):
                model_visible.pop(key, None)
        if not preview and page.total:
            # **越界页仍然是 ``ok``**（1.0 的行为，``test_a_page_past_the_end_is_empty_not_an_error``
            # 钉着）：越界不是错误，是「没有更多了」。但**光给一个空数组不够**——实测模型
            # 拿到空页之后会换个页码接着试，一直试到模型步耗尽。这一句把「到底了」说成
            # 一句人话，让它没有理由再翻。
            pages = (page.total + page.page_size - 1) // page.page_size
            model_visible["note"] = (
                f"第 {page.page} 页没有内容：这个结果集一共 {page.total} 张、共 {pages} 页，"
                "已经到底了。请基于已经看到的内容作答。"
            )
        # ``total`` 刻意**不进** model_visible：1.0 实测过模型会把候选池的数量直接当成
        # 答案里的统计数字（``runtime.py:116``）。模型要判断「还有没有更多」看 has_more
        # 就够了，那是个布尔，不会被当成计数。
        observation: dict[str, Any] = {
            "result_set_id": result_set.id,
            "query": result_set.query,
            "total": page.total,
            "has_more": page.has_more,
            "asset_ids": list(result_set.asset_ids),
            "returned_asset_ids": [entry.asset_id for entry in page.entries],
            # Persist exactly the evidence shown to the model. IDs alone cannot
            # reconstruct the scene/event provenance used during this turn.
            "preview": preview,
            "page": page.page,
        }
        if extra:
            observation.update(extra)
        if people_by_asset:
            observation["people_by_asset"] = people_by_asset
        return ToolOutcome(observation=observation, model_visible=model_visible)

    def _place_label(self, asset_id: str) -> str:
        """这张照片的**行政地点**，形如 ``河北省石家庄市正定县 · 正定北门里村附近``。

        来自 ``asset_places``——导入期用 EXIF GPS 反解出来的（PyGeoCN 出面得省市区县、
        GeoNames 出点得乡镇村）。**解析不到返回空串**：那表示这张图没有 GPS 或反解失败，
        与「这里没有地名」不是一回事，但模型侧只能给空串（``Place`` 的注释里写过
        同一条区分）。
        """
        if self._asset_places is None:
            # 只在不关心地点的用例里出现（生产装配一定给）。**不给假的兜底地名**——
            # 编一个出来会让「没有反解」与「反解出这个地名」分不开。
            return ""
        place = self._asset_places.get(asset_id)
        return place.display() if place is not None else ""

    def _preview(self, entry: ResultSetEntry) -> dict[str, Any]:
        """一条候选在**模型眼里**的样子。

        **这是模型获取照片信息的主要手段，字段按 1.0 的 ``_preview_entry``
        （``agent_runtime/tools.py:564-615``）补齐，不做删减。** 1.0 给 14 个字段，
        其中 ``place`` / ``people`` / ``evidence_summary`` / ``level`` / ``media_kind``
        是回答「这张照片在哪、有谁、是什么、有多相关、是照片还是视频」的全部依据；
        它的 ``search_memories`` 描述里还专门写了一句「单张照片的地点、时间、人物
        **直接在 preview 里读，不要为此再调用其他工具**」。

        2.0 的 ``_preview`` 是 S3（Task 40）写的，那时这些都还不存在。S4 加了地点、
        S5 加了人物与语义——**没有一个切片回头把它加宽**。后果是可测的：模型无法从
        检索结果判断"这张是不是我要找的"，只能逐张 ``inspect_photo``。地点类题平均
        调用工具 6.63 次、``inspect_photo`` 用掉 308 次，而 1.0 同题分别是 1.83 次
        与 55 次；地点类错率 38.7% → 75.3%。

        读**最新一条观察**（1.0 也是 ``updated_at DESC LIMIT 1``）。没有观察时那几个
        字段留空——空串的意思是「这张图没有记录到」，与「字段没给我们」是两回事，
        所以键恒在。

        **血缘只搬「这一条是什么」**（``source_kind`` ← ``derived_kind``），不搬
        「它属于哪个视频」（``parent_asset_id`` / ``source_timestamp_sec`` /
        ``source_scene_index`` / ``source_video_file_name``）。1.0 一个血缘字段都没给，
        代价是模型分不清视频帧与真照片——2026-10-19 那轮 48 道视频题里 9 道答
        「相册里没有视频」。回答一个问题只需要知道「这是帧」，不需要整条视频的血缘。
        也不搬 ``condition_summary`` / ``priority_rank`` / ``selection_reason``——
        前者的条件判定在 2.0 走的是另一条路（``evaluate_conditions``），后两者是
        1.0 在问题文本上做关键词匹配的产物，2.0 不搬那套判据。
        """
        asset = self._assets.get(entry.asset_id)
        observations = self._observations.list_by_asset(entry.asset_id)
        latest = observations[0] if observations else None
        if asset is not None and asset.media_type is MediaType.TEXT:
            text = latest.source_text if latest else ""
            return {
                "handle": entry.handle,
                "file_name": asset.file_name,
                "media_kind": "text",
                "source_kind": asset.source_metadata.document_type or "text",
                "level": _LEVEL_BY_EVIDENCE_CLASS.get(entry.evidence_class, ""),
                "people_count": 0,
                "evidence_summary": "\n".join(
                    part
                    for part in (
                        asset.source_metadata.title,
                        asset.source_metadata.summary,
                        text[:_SUMMARY_TEXT_LIMIT],
                    )
                    if part
                ),
                "text_truncated": len(text) > _SUMMARY_TEXT_LIMIT,
                **_text_source_metadata(asset),
            }
        location = self._asset_places.get(entry.asset_id) if self._asset_places is not None else None
        row: dict[str, Any] = {
            "handle": entry.handle,
            "file_name": asset.file_name if asset else "",
            "media_kind": asset.media_type.value if asset else "",
            # **这一条是视频抽出来的帧，还是一张真照片。** 派生物的 ``media_type`` 就是
            # ``image``（1.0 ``video/processor.py:188``），只看 ``media_kind`` 时模型
            # 无从判断——2026-10-19 那轮里 48 道视频题有 9 道直接答「相册里没有视频，
            # 只有静态照片」，它甚至找到了帧，只是不知道那是帧。
            #
            # 取 ``derived_kind``（``video_keyframe``）而不是 ``parent_asset_id``：
            # 模型需要的是「这是什么」，不是「它爸爸是谁」——后者会把整条视频血缘
            # 带进上下文，而回答一个问题只需要前者。
            "source_kind": (asset.derived_kind if asset and asset.derived_kind else "photo"),
            "captured_at": asset.captured_at.isoformat() if asset and asset.captured_at else "",
            "capture_time": asdict(asset.capture_time) if asset else {},
            "location_evidence": {
                "gps": asdict(asset.captured_location) if asset and asset.captured_location else None,
                "admin": asdict(location.admin) if location else {},
                "nearby": asdict(location.nearest) if location else {},
                "source": location.source.value if location else "unknown",
                "precision": location.precision.value if location else "unknown",
                "nearby_is_containment": False,
            },
            "level": _LEVEL_BY_EVIDENCE_CLASS.get(entry.evidence_class, ""),
            # **地点取 GPS 反解，不取 VLM 的场景描述。** 1.0 的 preview ``place``
            # 就是反地理编码出来的地名（``_short_place_label``，``tools.py:1862``
            # 「从资产**反地理编码**取短地点标签（城市/区县名）」）；2.0 此前错取了
            # ``observations.place``——那是 VLM 按提示词写出的**语义场景**
            # （提示词原文：「``place`` 是语义地点，例如家中客厅、餐厅、公园」）。
            #
            # 后果是可测的：同一批题在 1.0 上答「保定市易县」「石家庄市赵县」
            # 「宜昌市夷陵区」，2.0 答「户外水泥地面区域」「河流或湖泊中的开阔水域」，
            # 且**与 ``observations.place`` 逐字相同**——模型就是在照抄这一格。
            # 而反解数据一直好好地躺在 ``asset_places`` 里（354/362 张有 GPS 的图全解析出来了）。
            "place": self._place_label(entry.asset_id),
            # 场景描述留着，但换个名字——「这是室内还是室外」它仍然有用，
            # 只是不该冒充地点。
            "scene_hint": latest.place if latest else "",
            "people": list(latest.people) if latest else [],
            # **这张照片上有几个人**（已确认 + 未确认同行者）。它回答的是一类具体问题
            # ——「里面有谁」「有几个人」「一共拍了几张不同人数的合影」——而这几个问题
            # 此前只能靠逐张 ``query_photo_people`` 或 ``inspect_photo`` 去凑。
            "people_count": self._people_count(entry.asset_id),
            "evidence_summary": _observation_summary(latest, limits=self._limits),
            **self._speech_preview(asset),
        }
        # 全未知的子字段只保留“未知”信号，不发送空壳；有真实来源/坐标/行政区时原样保留。
        capture_time = row["capture_time"]
        if capture_time == {"raw": "", "source": "unknown", "timezone": "", "status": "unknown"}:
            row["capture_time"] = {"source": "unknown", "status": "unknown"}

        location = row["location_evidence"]
        if (
            location["gps"] is None
            and not location["admin"]
            and not location["nearby"]
            and location["source"] == "unknown"
            and location["precision"] == "unknown"
        ):
            row["location_evidence"] = {"gps": None, "source": "unknown", "precision": "unknown"}

        hint = row["scene_hint"]
        summary = row["evidence_summary"]
        if hint and hint in summary:
            row.pop("scene_hint")
        return row

    def _speech_preview(self, asset: Any) -> Mapping[str, Any]:
        """Expose transcript evidence only for a video or its timestamped keyframe.

        Video previews include their scene transcript with scene bounds. A derived
        keyframe includes only transcript segments overlapping its source timestamp,
        keeping speech aligned to the frame instead of copying the whole video's audio.
        """
        if self._events is None or asset is None:
            return {}
        video_asset_id = asset.id if asset.media_type.value == "video" else asset.parent_asset_id
        if not video_asset_id:
            return {}
        scenes = self._events.list_video_scenes(video_asset_id)
        if not scenes:
            return {}

        frame_time = asset.source_timestamp_sec if asset.media_type.value != "video" else None
        evidence: list[dict[str, Any]] = []
        for scene in scenes:
            if frame_time is not None and not (
                (scene.source_start_sec or 0.0) <= frame_time <= (scene.source_end_sec or 0.0)
            ):
                continue
            metadata = scene.source_metadata
            segments = metadata.get("speech_segments", [])
            if not isinstance(segments, list):
                segments = []
            for segment in segments:
                if not isinstance(segment, dict):
                    continue
                try:
                    start_sec = float(segment.get("start_sec", 0.0))
                    end_sec = float(segment.get("end_sec", start_sec))
                except (TypeError, ValueError):
                    continue
                if frame_time is not None and not start_sec <= frame_time <= end_sec:
                    continue
                text = str(segment.get("text") or "").strip()
                if text:
                    evidence.append(
                        {
                            "start_sec": start_sec,
                            "end_sec": end_sec,
                            "text": text[: self._limits.speech_chars],
                            "speaker": str(segment.get("speaker") or ""),
                        }
                    )
            if not segments:
                transcript = str(metadata.get("speech_transcript") or "").strip()
                if transcript:
                    evidence.append(
                        {
                            "scene_start_sec": scene.source_start_sec,
                            "scene_end_sec": scene.source_end_sec,
                            "text": transcript[: self._limits.speech_chars],
                        }
                    )
        if not evidence:
            return {}
        return {
            "speech_evidence": evidence[: self._limits.speech_segments],
            "speech_evidence_note": (
                "语音证据来自视频 ASR 转写；关键帧仅显示与该帧时间戳重叠的语音片段。"
                "可直接用于回答说话内容，不要改用图片 OCR。"
            ),
        }

    def _people_count(self, asset_id: str) -> int:
        """这张照片上有几个**人**（已确认的 + 未确认身份的同行者）。

        **与 ``query_photo_people`` 用同一份数据、同一套算法，这不是巧合而是要求**：
        预览里说 4 个人、工具里说 3 个，模型只能以为自己看错了，然后反复调工具去核。
        两处一旦分家，就是又一条「指示与现实矛盾」。

        未确认那一项要减掉已绑定的脸数——命名流程会把已确认的人**追加**进同一份快照，
        不减就会把已经认出来的人再数一遍（1.0 ``tools.py:2582-2588`` 的注释写的就是
        这件事）。
        """
        identities = self._faces.list_photo_identities(asset_id)
        snapshot = self._observations.latest_people_snapshot(asset_id)
        described = sum(1 for entry in snapshot if not entry.entity_id)
        return len(identities) + max(0, described - len(identities))

    # ---- 交付（终止动作上的一个字段）-----------------------------------------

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
        result_set = None
        for candidate in candidates:
            if not candidate:
                continue
            found = self._result_sets.get(candidate)
            if found is not None and found.scope_id == scope_id:
                result_set = found
                break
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
                        "note": "这一轮没有要展示给用户的照片。",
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
                    "note": "这一轮没有要展示给用户的照片。",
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
            entry = result_set.resolve_object(handle)
            if entry is None:
                rejected.append(handle)
                continue
            if entry.is_event:
                # 事件交付指向已有详情；不伪造 asset_id/文件名。过期引用不静默换来源。
                if entry.stale or not entry.document_id:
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
                Attachment(
                    handle=handle,
                    asset_id=asset_id,
                    file_name=asset.file_name,
                    media_type=asset.media_type.value,
                )
            )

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
                "note": "这些素材已经展示给用户了。",
            },
            attachments=tuple(attachments),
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

    def _photo_people(self, arguments: Mapping[str, Any], *, scope_id: str) -> ToolOutcome:
        """一张照片自己的已确认人物 + 未确认同行者。1.0 ``tools.py:2555-2608``。

        **这个工具只回答「这张照片里有谁」，不做跨照片的人名搬运**——1.0 的工具描述
        把这条写死了（``:2724``），因为模型很容易从候选集里另一张照片借一个名字过来。

        三处判据逐条照 1.0：

        1. ``resolve`` 失败与「结果集不属于本 scope」都**各自**回一句——1.0 是
           ``bad_handle`` 与 ``scope_mismatch`` 两个码，合起来会让「handle 打错了」
           与「结果集过期了」在轨迹里长得一样；
        2. 未确认同行者 = ``people_json`` 里**没有 entity_id** 的条目数
           ``- 已绑定的脸数``，下限 0。减这一下是必须的：命名流程会把已确认的人
           **追加**进同一份快照，不减就会把已经认出来的人再数一遍
           （1.0 ``:2582-2588`` 的注释写的就是这件事）；
        3. ``summary`` 那一句是给模型看的，未确认时明说「没有已确认姓名」，
           而不是留空——空串会让模型以为这个字段坏了。
        """
        result_set_id = str(arguments.get("result_set_id") or "").strip()
        handle = str(arguments.get("asset_handle") or "").strip()
        result_set = self._result_sets.get(result_set_id)
        if result_set is None:
            return _failure("unknown_result_set", "结果集不存在。请先调用 search_memories。")
        if result_set.scope_id != scope_id:
            return _failure("scope_mismatch", "这个结果集不属于当前相册。")

        asset_id = result_set.resolve(handle)
        if asset_id is None:
            return _failure(
                "bad_handle",
                "这个 handle 不在当前结果集里。请只用 search_memories / get_result_page 返回的 handle。",
            )

        identities = self._faces.list_photo_identities(asset_id)
        snapshot = self._observations.latest_people_snapshot(asset_id)
        described = sum(1 for entry in snapshot if not entry.entity_id)
        unconfirmed = max(0, described - len(identities))

        named = [
            {
                "person_name": row.person_name,
                # 端口那层叫 ``family_role``，工具契约那一格叫 ``membership``（1.0 的名字）。
                # 映射写在这里，不写进仓储——仓储不该知道助手工具的字段名。
                "membership": row.family_role or "unknown",
                "identity_status": "bound",
                "asset_id": row.asset_id,
            }
            for row in identities
            if row.person_name
        ]
        summary = "、".join(row["person_name"] for row in named) or "没有已确认姓名"
        if unconfirmed:
            summary += f"；另有 {unconfirmed} 名未确认身份同行者"

        return ToolOutcome(
            observation={
                "result_set_id": result_set.id,
                "asset_id": asset_id,
                "people": named,
                "unconfirmed_people_count": unconfirmed,
                "described_people_count": described,
            },
            model_visible={
                "asset_handle": handle,
                "people": [
                    {
                        "person_name": row["person_name"],
                        "membership": row["membership"],
                        "identity_status": row["identity_status"],
                    }
                    for row in named
                ],
                "unconfirmed_people_count": unconfirmed,
                "summary": summary,
            },
        )

    # ---- inspect_photo ------------------------------------------------------

    def _inspect_photo(self, arguments: Mapping[str, Any], *, scope_id: str, question: str) -> ToolOutcome:
        """拿一个问题去复核一张照片。1.0 ``tools.py:2123-2267``。

        **这个工具的产出是「一次观察」，不是一条记忆**：1.0 的返回里写死
        ``"persisted": False``（``:2266``）——它看一眼就完了，不落库、不产生新事实。
        2.0 的 ``ToolOutcome`` 没有 ``persisted`` 这一格：**不落库是默认行为**，
        没有第二个工具会顺手落，所以那个字段在这里是多余的。

        三处与 1.0 的差别，都是 2.0 的结构决定的：

        1. **裁剪件的坐标不做归一化。** 1.0 有一段 ``max(bbox) <= 1.0`` 就按图宽高换算的
           防御（``:2178-2183``），而它要 PIL 才能拿到图宽高——2.0 的 domain-purity
           不许 application 碰 PIL。**2.0 的框本来就是像素**（``observe_appearance``
           把 ``instance.bbox`` 直接交给 ``render_person_crop``，没有换算），
           所以那一段在 2.0 没有对应的输入；真来了归一化的框，
           ``render_person_crop`` 会抛 ``ValueError``，落进下面那个 ``not_located``。
        2. **``target_person`` 的来源少一路。** 1.0 还看 ``task_state.active_person``
           （``:2127``），2.0 的 ``TaskState`` 没有这一格——**不补**，那是 1.0 主循环的
           可变状态，与「策略无状态」的分界冲突。留下的两路是显式参数与「问题里提到的
           已确认人名」（``:2162-2165``），后者才是常用的那一路。
        3. **模型不可用与文件不可用会封口 ``VISUAL_OBSERVATION``。** 1.0 只回一个
           ``blocked`` 列表，不做别的；2.0 的账本认这个封口，好让门禁不再逼模型重试
           一件这一轮拿不到的东西。``bad_handle`` **不封**——换一张图还有机会。
        """
        result_set_id = str(arguments.get("result_set_id") or "").strip()
        result_set = self._result_sets.get(result_set_id)
        if result_set is None:
            return _failure("unknown_result_set", "结果集不存在。请先调用 search_memories。")
        if result_set.scope_id != scope_id:
            return _failure("scope_mismatch", "这个结果集不属于当前相册。")

        # 1.0 ``:2128-2131``：不给 handle 就用预览第一张。``photo_1`` 就是预览第一张
        # （``ResultSet.resolve`` 的序号口径），所以这里不必先去翻一页。
        handle = str(arguments.get("asset_handle") or "").strip() or "photo_1"
        asset_id = result_set.resolve(handle)
        if asset_id is None:
            return _failure(
                "bad_handle",
                "这个 handle 不在当前结果集里。请只用 search_memories / get_result_page 返回的 handle。",
            )

        asset = self._assets.get(asset_id)
        if asset is None or not Path(asset.path).is_file():
            return ToolOutcome(
                observation={"failure_reason": "file_unavailable", "asset_id": asset_id},
                model_visible={"error": "file_unavailable", "message": "照片文件不可用。"},
                failure_reason="file_unavailable",
                blocks=EvidenceType.VISUAL_OBSERVATION,
            )

        asked = str(arguments.get("question") or "").strip() or DEFAULT_INSPECT_QUESTION
        # Parent video/audio assets can appear beside image keyframes in a result set.
        # They are not image payloads; never send their bytes to the photo inspector.
        if asset.media_type is not MediaType.IMAGE:
            return ToolOutcome(
                observation={
                    "failure_reason": "unsupported_media_type",
                    "asset_id": asset_id,
                    "media_kind": asset.media_type.value,
                },
                model_visible={
                    "error": "unsupported_media_type",
                    "message": (
                        "inspect_photo 只接受图片，当前 handle 是视频或音频原件。"
                        "请从检索结果选择 media_kind=image、source_kind=video_keyframe 的视频关键帧"
                        "或普通照片复核；没有相关关键帧时请重新检索，不要把未查看的原片当作视觉证据。"
                    ),
                },
                failure_reason="unsupported_media_type",
            )
        identities = self._faces.list_photo_identities(asset_id)
        manifest = self._faces.list_face_manifest(asset_id)
        described = sum(
            1 for entry in self._observations.latest_people_snapshot(asset_id) if not entry.entity_id
        )

        target_person = str(arguments.get("target_person") or "").strip()
        if not target_person:
            # 1.0 ``:2162-2165``：问题（或用户目标）里提到的、且这张照片里已确认的人。
            mentioned = question + asked
            target_person = next(
                (row.person_name for row in identities if row.person_name and row.person_name in mentioned),
                "",
            )

        target_identity = next(
            (row for row in identities if target_person and row.person_name == target_person), None
        )
        target_face = next(
            (row for row in manifest if target_person and row.person_name == target_person), None
        )

        crop_path: str | None = None
        target_status = "not_requested"
        target_bbox: list[float] | None = None
        if target_person:
            target_status = "not_located"
            if target_identity is not None and target_identity.bbox:
                try:
                    crop_path, crop_bbox = self._crops.render(asset.path, target_identity.bbox)
                    target_status = "located"
                    target_bbox = list(crop_bbox)
                except (OSError, ValueError, TypeError):
                    # 1.0 ``:2186-2200``：裁不出来**不让整次检查失败**——原图照样发出去，
                    # 提示词里那句「第一张图（如有）」就是为这一路写的。
                    crop_path = None
                    target_bbox = None

        model_observations: list[dict[str, Any]] = []
        try:
            inspect = (
                self._photo_inspector.inspect_recorded
                if isinstance(self._photo_inspector, RecordedPhotoInspector)
                else self._photo_inspector.inspect
            )
            inspected = inspect(
                asset.path,
                asked,
                faces=[dataclasses.asdict(row) for row in manifest],
                target_person=target_person,
                crop=crop_path,
            )
            if isinstance(inspected, tuple):
                parsed, model_observations = inspected
            else:
                parsed = inspected
        finally:
            # 临时件由调用方删（``render_person_crop`` 的契约）。
            if crop_path:
                Path(crop_path).unlink(missing_ok=True)

        if parsed is None:
            return ToolOutcome(
                observation={
                    "failure_reason": "model_unavailable",
                    "asset_id": asset_id,
                    "model_call_observations": model_observations,
                },
                model_visible={"error": "model_unavailable", "message": "模型不可用，这次没能复核这张照片。"},
                failure_reason="model_unavailable",
                blocks=EvidenceType.VISUAL_OBSERVATION,
            )

        # 1.0 ``:2242-2248``：没人脸时退回「快照里说不上名字的条目数」。
        # 有清单就以清单为准——清单是**这次真的检出来的脸**，比模型当时写的描述更可信。
        unconfirmed = (
            max(0, len(manifest) - len(identities)) if manifest else max(0, described - len(identities))
        )
        photo_identities = [
            {
                "person_name": row.person_name,
                "membership": row.family_role or "unknown",
                "identity_status": "bound",
            }
            for row in identities
            if row.person_name
        ]
        face_candidates = [
            {
                "face_id": row.face_id,
                "identity_status": row.identity_status,
                "person_name": row.person_name,
            }
            for row in manifest
        ]
        certainty = str(parsed.get("certainty") or CERTAINTY_SUPPORTED)
        return ToolOutcome(
            observation={
                "result_set_id": result_set.id,
                "asset_handle": handle,
                "asset_id": asset_id,
                "question": asked,
                "certainty": certainty,
                "selected_face_id": str(parsed.get("target_face_id") or ""),
                "target_person": target_person,
                "target_face_id": target_face.face_id if target_face else "",
                "target_face_status": target_status,
                "target_bbox": target_bbox,
                "model_call_observations": model_observations,
                "confirms_visual_only": not identities,
                "unconfirmed_people_count": unconfirmed,
            },
            model_visible={
                "asset_handle": handle,
                "question": asked,
                "observation": str(parsed.get("observation") or parsed.get("scene") or ""),
                "certainty": certainty,
                "target_person": target_person,
                "target_face_status": target_status,
                "photo_identities": photo_identities,
                "face_candidates": face_candidates,
                "unconfirmed_people_count": unconfirmed,
            },
        )

    # ---- read_photo_text ----------------------------------------------------

    def _read_photo_text(self, arguments: Mapping[str, Any], *, scope_id: str) -> ToolOutcome:
        """读这张照片**已经存下来的**图内文字。1.0 ``ocr_tool.py:544-559``。

        **这条路是 1.0 的第一条路，也是它唯一跑过的那条之外剩下的那条。**
        1.0 的 ``_ocr_single_asset`` 在任何 OCR 引擎之前先查 ``observations.ocr_text``，
        命中就返回、零推理；2.0 的导入期 ``OpenAIVlmObserver`` 本来就往这一列写
        「图中文字，1000 字内」，所以这一路在 2.0 一直有数据。

        **没有第二条路。** 1.0 的模块注释承诺「读不到回退 VLM」，而那两个 VLM OCR 提示词
        （``_OCR_PROMPT`` / ``_OCR_PROMPT_FULL``）在全仓**从未被引用过**，``ocr_tool.py``
        整条链上一次模型调用都没有——那段回退是死代码（2026-09-30 实测，记在
        ``behaviour-baseline.md``）。1.0 真正跑的是 PaddleOCR，而 2.0 没有它。
        所以这里**只有**「读已落库的那份」，读不到就如实说读不到。

        **读不到不是「图上没有字」。** 这条区分很重要：模型拿到一个空的 ``full_text``
        会倾向于回答「照片里没有文字」。返回的措辞专门挡住了它。
        """
        result_set_id = str(arguments.get("result_set_id") or "").strip()
        result_set = self._result_sets.get(result_set_id)
        if result_set is None:
            return _failure("unknown_result_set", "结果集不存在。请先调用 search_memories。")
        if result_set.scope_id != scope_id:
            return _failure("scope_mismatch", "这个结果集不属于当前相册。")

        handle = str(arguments.get("asset_handle") or "").strip() or "photo_1"
        asset_id = result_set.resolve(handle)
        if asset_id is None:
            return _failure(
                "bad_handle",
                "这个 handle 不在当前结果集里。请只用 search_memories / get_result_page 返回的 handle。",
            )

        text = self._observations.latest_ocr_text(asset_id)
        if not text:
            return _failure(
                "no_text_detected",
                "这张照片里没有存下文字。可能是画面里本来就没有字，也可能是导入时没读出来"
                "——不要据此断言照片里没有字。",
            )
        return ToolOutcome(
            observation={
                "result_set_id": result_set.id,
                "asset_handle": handle,
                "asset_id": asset_id,
                "source": "ingestion_ocr",
                "full_text": text,
            },
            model_visible={
                "asset_handle": handle,
                "full_text": text[: self._limits.read_text_chars],
                "text_regions": [
                    {"text": line[: self._limits.read_text_line_chars], "source": "ingestion_ocr"}
                    for line in text.splitlines()[: self._limits.read_text_lines]
                ],
                "certainty": CERTAINTY_SUPPORTED,
                "source": "ingestion_ocr",
                "note": "这些字是导入时从画面里读出来并保存的。",
            },
        )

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

    def _person_result_set(
        self, person: PersonProfile, scope_id: str, query: str, now: datetime
    ) -> ResultSet:
        visible: list[str] = []
        for asset_id in self._people.asset_ids(person):
            asset = self._assets.get(asset_id)
            if asset is not None and asset.media_type is MediaType.IMAGE and Path(asset.path).is_file():
                visible.append(asset_id)
                if len(visible) >= DEFAULT_SEARCH_LIMIT:
                    break
        result_set = ResultSet(
            id=f"rs_{uuid.uuid4().hex[:12]}",
            scope_id=scope_id,
            query=query,
            asset_ids=tuple(visible),
            created_at=now,
            evidence_classes=dict.fromkeys(visible, "exact"),
        )
        self._result_sets.add(result_set)
        return result_set

    def known_person_answer(self, question: str, scope_id: str, now: datetime) -> KnownPersonAnswer | None:
        intent = _person_question(question)
        if intent is None or not intent[0]:
            return None
        name, photos_requested = intent
        try:
            person = self._people.lookup(name, scope_id)
        except AmbiguousPersonName:
            return KnownPersonAnswer(f"有多位已确认人物匹配「{name}」。你指的是哪一位？")
        if person is None or not person.entity_id or not person.confirmed:
            return None
        paragraphs: list[str] = []
        if not photos_requested:
            paragraphs.append(
                f"「{name}」是相册里「{person.name}」的别名。"
                if name != person.name
                else f"「{person.name}」是相册中已确认的人物。"
            )
            membership = {"family": "家人", "friend": "朋友"}.get(person.membership)
            if membership:
                paragraphs.append(f"相册中记录的归属是{membership}。")
            if person.relationships:
                paragraphs.append(
                    "相册中记录的关系是"
                    + "、".join(
                        f"「{relation.other_name}」的{relation.predicate}"
                        for relation in person.relationships
                    )
                    + "。"
                )
        result_set = self._person_result_set(person, scope_id, question, now)
        handles = [entry.handle for entry in result_set.page(1, page_size=3).entries]
        attachments = self.deliver(result_set.id, handles, scope_id=scope_id).attachments
        if attachments:
            paragraphs.append(f"下面是与「{person.name}」关联的照片。")
        elif photos_requested:
            paragraphs.append(f"当前没有可显示的「{person.name}」的关联照片。")
        return KnownPersonAnswer("\n\n".join(paragraphs), person, result_set, attachments, photos_requested)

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
        seen = {item.asset_id for item in self.items}
        return DeliveredPhotos(
            items=self.items + tuple(item for item in attachments if item.asset_id not in seen)
        )

    @property
    def asset_ids(self) -> tuple[str, ...]:
        return tuple(item.asset_id for item in self.items)
