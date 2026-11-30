"""检索/读取/临时查看三个工具的 handler。

约束：
- search 只返回真实对象；事件成员保留真实资产/观察引用，不删掉又不补替代引用。
- read 只按引用读，不重做语义检索；展开出来的成员可直接交给 inspect/final。
- 图片 search 预览沿用既定精简口径；视频原生内容完整返回或显式分页，不静默截断。
- inspect 是显式临时查看：单图或已有关键帧、只记本轮、不写回长期记忆、不确认姓名、
  不抽新帧、不把原视频整片发给模型。
- 引用解析只认本回合注册的结果集/引用；不再跨回合猜最近 5 个 scope 结果集。
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Mapping
from datetime import datetime

from sentrix.application.memories.read_memory_view import ReadMemoryViews
from sentrix.application.memory_engine.read_memory import (
    ReadMemory,
    ReadMemoryRequest,
    build_video_asset_payload,
    build_video_event_payload,
    build_video_frame_payload,
)
from sentrix.application.memory_result import ToolOutcome, failure
from sentrix.application.retrieval.search_memories import SearchMemories
from sentrix.application.retrieval.source_search import SearchSources
from sentrix.domain.assistant.ports import ResultSetRepository
from sentrix.domain.assistant.result_set import ResultSet, ResultSetEntry
from sentrix.domain.media.memory_refs import (
    VIDEO_ASSET,
    VIDEO_GROUP,
    VIDEO_KEYFRAME,
    VIDEO_SCENE,
    VIDEO_SOURCE_KINDS,
    MemoryObjectRef,
    ObjectKind,
    fingerprint,
)
from sentrix.domain.media.models import MediaType
from sentrix.domain.media.ports import AssetRepository, ObservationRepository, PhotoInspector
from sentrix.domain.media.scenes import KEYFRAME_DERIVED_KIND
from sentrix.domain.retrieval.memory_search import (
    ConditionScope,
    MatchMode,
    SearchFilters,
    SearchGranularity,
    SearchHit,
    SearchRequest,
    SearchResult,
)

log = logging.getLogger("sentrix.assistant.tool_reads")

_TOP_LEVEL_KEYS = {
    "query",
    "granularity",
    "modalities",
    "content_sources",
    "match",
    "filters",
    "condition_scope",
    "limit",
    "continuation",
    # 结构化时间入口；统一交给编译器，不再按粒度粗化。
    "time_range",
    "date_range",
    "start_date",
    "end_date",
    "start_time",
    "end_time",
}
_FILTER_KEYS = {
    "time",
    "time_role",
    "time_strict",
    "place",
    "place_strict",
    "scene",
    "person_ids",
    "person_names",
    "media_types",
    "fields",
}


def _str_list(value: object, name: str) -> tuple[str, ...]:
    if value is None or value == "":
        return ()
    if isinstance(value, str):
        return (value.strip(),) if value.strip() else ()
    if isinstance(value, (list, tuple)):
        if any(not isinstance(item, (str, int, float)) for item in value):
            raise ValueError(f"{name} 必须是字符串数组")
        return tuple(str(item).strip() for item in value if str(item).strip())
    raise ValueError(f"{name} 必须是字符串或字符串数组")


def _bool(value: object, default: bool, name: str) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    raise ValueError(f"{name} 必须是布尔值")


def _first_str(value: object) -> str:
    """模型偶尔把单值写成数组（object_handles / asset_ids）；取第一个作为引用。"""
    if isinstance(value, (list, tuple)):
        return str(value[0]).strip() if value else ""
    return str(value or "").strip()


_RELATION_ALIASES = {
    "asset": "self",
    "event": "self",
    "itself": "self",
    "related_assets": "assets",
    "member_assets": "assets",
    "members": "assets",
    "related_events": "events",
    "member_events": "events",
}


def _relation_alias(value: str) -> str:
    """模型常把 relation 写成对象类型或自然语言；只做等价归一，不猜新语义。"""
    text = value.strip().lower()
    return _RELATION_ALIASES.get(text, text or "self")


def _limit(value: object, default: int = 20) -> int:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError("limit 必须是整数")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    raise ValueError("limit 必须是整数")


def _range_payload(arguments: Mapping[str, object]) -> tuple[str, str]:
    """``time_range`` / ``start_date`` 等 → ``(time_start, time_end)``。

    这里**只传递原始端点**，不做「同月扩月、同年扩年」的粗化——粗化会改变用户
    明确给出的区间，而结果看起来仍然正常。
    """
    raw = arguments.get("time_range") or arguments.get("date_range")
    start = _first_str(arguments.get("start_date") or arguments.get("start_time"))
    end = _first_str(arguments.get("end_date") or arguments.get("end_time"))
    if isinstance(raw, Mapping):
        start = start or _first_str(raw.get("start") or raw.get("from") or raw.get("begin"))
        end = end or _first_str(raw.get("end") or raw.get("to"))
    elif isinstance(raw, (list, tuple)) and len(raw) == 2:
        start = start or _first_str(raw[0])
        end = end or _first_str(raw[1])
    elif isinstance(raw, str) and raw.strip():
        # 字符串区间（``a 至 b`` / ``a/b``）由时间编译器拆，不在这里猜。
        if not start and not end:
            return raw.strip(), ""
        start = start or raw.strip()
    return start, end


class MemoryReadTools:
    def __init__(
        self,
        *,
        search: SearchMemories,
        read: ReadMemory,
        views: ReadMemoryViews,
        assets: AssetRepository,
        observations: ObservationRepository,
        result_sets: ResultSetRepository,
        photo_inspector: PhotoInspector,
    ) -> None:
        self._search = search
        self._read = read
        self._views = views
        self._assets = assets
        self._observations = observations
        self._result_sets = result_sets
        self._inspector = photo_inspector
        # 本回合的引用登记。短句柄只在本回合唯一时保留；重名直接标歧义。
        self._handles: dict[str, MemoryObjectRef] = {}
        self._ambiguous: set[str] = set()
        self._refs: dict[str, MemoryObjectRef] = {}
        self._turn_result_sets: set[str] = set()

    # ---- search ---------------------------------------------------------

    def search(self, arguments: Mapping[str, object], *, scope_id: str, now: datetime) -> ToolOutcome:
        try:
            arguments = dict(arguments)
            variants = arguments.pop("queries", ())
            if (
                not isinstance(variants, (list, tuple))
                or len(variants) > 2
                or any(not isinstance(item, str) or not item.strip() for item in variants)
            ):
                raise ValueError("queries must contain at most two nonempty strings")
            request = self._request(arguments, now=now)
            if variants:
                if not isinstance(self._search, SearchSources) or (
                    request.granularity is not SearchGranularity.ASSET
                    or request.match is not MatchMode.SEMANTIC
                    or not request.query.strip()
                ):
                    raise ValueError("query variants require semantic asset source search")
                result = self._search.execute(
                    request, scope_id=scope_id, graph_enabled=False, queries=variants
                )
            else:
                result = self._search.execute(request, scope_id=scope_id, graph_enabled=False)
        except ValueError as error:
            return failure("invalid_search_request", str(error))
        if result.unsupported:
            return ToolOutcome(
                observation={
                    "failure_reason": "unsupported_filter",
                    "unsupported": list(result.unsupported),
                    "normalized_request": request.normalized(),
                },
                model_visible={
                    "error": "unsupported_filter",
                    "message": (
                        "这些条件本轮无法执行："
                        + "、".join(result.unsupported)
                        + "。请改用支持的字段/来源，或使用 match=exact 指定真实字段。"
                    ),
                    "unsupported": list(result.unsupported),
                },
                failure_reason="unsupported_filter",
            )
        if result.coverage.get("invalid_request"):
            reason = str(result.coverage.get("invalid_reason") or "invalid_request")
            return ToolOutcome(
                observation={
                    "failure_reason": reason,
                    "normalized_request": request.normalized(),
                    "coverage": dict(result.coverage),
                },
                model_visible={
                    "error": reason,
                    "message": f"这次请求的过滤条件无效（{reason}"
                    "），检索没有执行；请修正时间/媒体等条件后重试。",
                },
                failure_reason=reason,
            )
        result_set = self._persist(result, scope_id=scope_id, now=now)
        visible = self._visible(result, result_set)
        return ToolOutcome(
            observation={
                "result_set_id": result_set.id,
                "total": len(result.hits),
                "query_spec_hash": fingerprint(request.normalized()),
                "granularity": request.granularity.value,
                "cache_hit": False,
                "asset_ids": [hit.ref.object_id for hit in result.hits if not hit.ref.is_event],
                "event_ids": [hit.ref.object_id for hit in result.hits if hit.ref.is_event],
                "returned_asset_ids": [hit.ref.object_id for hit in result.hits if not hit.ref.is_event],
                "returned_event_ids": [hit.ref.object_id for hit in result.hits if hit.ref.is_event],
                # 事件命中的成员是「已展示」而非「已交付」；评测分层读这两组。
                "member_asset_ids": sorted(
                    {
                        related.object_id
                        for hit in result.hits
                        if hit.ref.is_event
                        for related in hit.related
                        if not related.is_event
                    }
                ),
                "objects": [
                    {
                        **self._ref_payload(hit),
                        "handle": entry.handle,
                        "ref_token": f"{result_set.id}:{entry.handle}",
                        "title": str(hit.content.get("title") or hit.content.get("file_name") or ""),
                        "summary": str(hit.content.get("short_summary") or ""),
                    }
                    for entry, hit in zip(result_set.entries, result.hits, strict=False)
                ],
                "channels": [self._channel_payload(item) for item in result.channels],
                "unsupported": list(result.unsupported),
                "coverage": dict(result.coverage),
                "candidate_count": result.candidate_count,
                "returned": result.returned,
                "has_more": result.has_more,
                "continuation": result.continuation,
            },
            model_visible=visible,
        )

    def _request(self, arguments: Mapping[str, object], *, now: datetime) -> SearchRequest:
        unknown = sorted(set(arguments) - _TOP_LEVEL_KEYS - _FILTER_KEYS - {"filters"})
        if unknown:
            raise ValueError("unknown_request_keys:" + ",".join(unknown))
        raw_filters = arguments.get("filters") or {}
        if not isinstance(raw_filters, Mapping):
            raise ValueError("filters 必须是对象")
        unknown_filters = sorted(set(raw_filters) - _FILTER_KEYS)
        if unknown_filters:
            raise ValueError("unknown_filter_keys:" + ",".join(unknown_filters))
        filters_payload = dict(raw_filters)
        # 模型常把筛选条件平铺在顶层；同义字段归一到 filters 再校验。
        for key in _FILTER_KEYS:
            if key not in filters_payload and key in arguments:
                filters_payload[key] = arguments[key]

        time_start, time_end = _range_payload(arguments)
        if time_start:
            filters_payload["time_start"] = time_start
        if time_end:
            filters_payload["time_end"] = time_end

        filters = SearchFilters(
            time=str(filters_payload.get("time") or "").strip(),
            time_start=str(filters_payload.get("time_start") or "").strip(),
            time_end=str(filters_payload.get("time_end") or "").strip(),
            time_role=str(filters_payload.get("time_role") or "capture").strip(),
            time_strict=_bool(filters_payload.get("time_strict"), True, "filters.time_strict"),
            place=str(filters_payload.get("place") or "").strip(),
            place_strict=_bool(filters_payload.get("place_strict"), True, "filters.place_strict"),
            scene=str(filters_payload.get("scene") or "").strip(),
            person_ids=_str_list(filters_payload.get("person_ids"), "filters.person_ids"),
            person_names=_str_list(filters_payload.get("person_names"), "filters.person_names"),
            media_types=_str_list(filters_payload.get("media_types"), "filters.media_types"),
            fields=_str_list(filters_payload.get("fields"), "filters.fields"),
        )
        modalities = _str_list(arguments.get("modalities"), "modalities")
        default_level = "asset" if (modalities or filters.media_types) == ("text",) else "event"
        try:
            granularity = SearchGranularity(str(arguments.get("granularity") or default_level))
            match = MatchMode(str(arguments.get("match") or "semantic"))
            scope = ConditionScope(str(arguments.get("condition_scope") or "same_asset"))
        except ValueError as error:
            raise ValueError(f"unknown_enum_value:{error}") from error
        # 服务器/运行时用的 UTC 不是用户声明的查询时区。把 now.tzinfo 注入请求会让
        # 无时区的日历查询变成绝对时刻，而媒体 captured_at 多为当地墙上时间——那会把
        # 所有候选判成 unknown 后按硬条件删光。只有请求本身带 timezone 才按绝对边界。
        return SearchRequest(
            query=str(arguments.get("query") or "").strip(),
            granularity=granularity,
            modalities=modalities,
            content_sources=_str_list(arguments.get("content_sources"), "content_sources"),
            match=match,
            filters=filters,
            condition_scope=scope,
            limit=_limit(arguments.get("limit")),
            continuation=str(arguments.get("continuation") or "").strip(),
            as_of_date=now.date().isoformat(),
            timezone="",
        )

    def _persist(self, result: SearchResult, *, scope_id: str, now: datetime) -> ResultSet:
        entries: list[ResultSetEntry] = []
        for index, hit in enumerate(result.hits, start=1):
            event = hit.ref.is_event
            prefix = (
                "event" if event else ("text" if hit.ref.resolved_source_kind == "text_asset" else "photo")
            )
            handle = f"{prefix}_{index}"
            entry = ResultSetEntry(
                handle=handle,
                asset_id="" if event else hit.ref.object_id,
                evidence_class=str(hit.channels.get("evidence_class") or ""),
                object_kind=hit.ref.object_kind.value,
                object_id=hit.ref.object_id,
                document_id=hit.ref.document_id,
                document_revision=hit.ref.document_revision,
                view_version=hit.ref.view_version,
                authority_fingerprint=hit.ref.authority_fingerprint,
                stale=hit.ref.stale,
                stale_reason=hit.ref.stale_reason,
                # 原生来源与定位必须随结果集持久化，否则交付/续读/重启后会把视频组
                # 当成图片事件或丢掉源视频秒数。
                source_kind=hit.ref.resolved_source_kind,
                root_asset_id=hit.ref.root_asset_id,
                native_locator=dict(hit.ref.native_locator),
                read_fingerprint=hit.ref.read_fingerprint,
            )
            entries.append(entry)
            self._register(handle, hit.ref, result_set_id=None)
            for related in hit.related:
                self._register(related.object_id, related, result_set_id=None)
        result_set = ResultSet(
            id=f"rs_{uuid.uuid4().hex[:12]}",
            scope_id=scope_id,
            query=result.request.query,
            asset_ids=tuple(entry.asset_id for entry in entries if entry.asset_id),
            created_at=now,
            evidence_classes={},
            entries=tuple(entries),
            query_spec=result.request.normalized(),
            coverage=dict(result.coverage),
            continuation={"token": result.continuation},
        )
        self._result_sets.add(result_set)
        self._turn_result_sets.add(result_set.id)
        for entry, hit in zip(entries, result.hits, strict=False):
            self._register(entry.handle, hit.ref, result_set_id=result_set.id)
        return result_set

    def _register(self, token: str, ref: MemoryObjectRef, *, result_set_id: str | None) -> None:
        if not token:
            return
        self._refs.setdefault(ref.object_id, ref)
        if result_set_id is not None:
            self._handles[f"{result_set_id}:{token}"] = ref
        existing = self._handles.get(token)
        if token in self._ambiguous:
            return
        if existing is None:
            self._handles[token] = ref
        elif existing.key() != ref.key():
            # 同名短句柄指向不同对象：不能任选一个，后续解析必须报歧义。
            self._ambiguous.add(token)
            self._handles.pop(token, None)

    def _register_video_content(
        self, content: Mapping[str, object], *, scope_id: str
    ) -> list[dict[str, object]]:
        """登记工具这次真正展示给模型的视频成员/组/场景/帧。

        搜索的资产载荷与 read_memory 的视频载荷里都带 ``groups[*].ref``、
        ``frames[*].ref``、``source_refs``；旧实现只登记顶层命中与 ``members``，
        于是模型照着这些 ref 选组时得到 ``unseen_object``——「看得到却交不了」。
        这里只登记载荷里实际出现的引用，不做全 scope 放行。
        """
        tokens: list[dict[str, object]] = []
        seen: set[str] = set()

        def add(ref: MemoryObjectRef) -> None:
            if ref.object_id in seen or ref.stale:
                return
            seen.add(ref.object_id)
            self._register(ref.object_id, ref, result_set_id=None)
            tokens.append(self._ref_token(ref))

        def visit(row: object) -> None:
            if not isinstance(row, Mapping):
                return
            raw_ref = row.get("ref")
            if isinstance(raw_ref, Mapping):
                ref = self._ref_from_payload(raw_ref, scope_id)
                if ref is not None:
                    add(ref)
                    if isinstance(row, dict):
                        row.setdefault("delivery_ref", ref.object_id)
                return
            object_id = str(row.get("object_id") or "").strip()
            source_kind = str(row.get("source_kind") or "").strip()
            if not object_id or not source_kind:
                return
            view = self._video_view_for(
                object_id,
                source_kind,
                scope_id=scope_id,
                root_id=str(row.get("root_asset_id") or ""),
            )
            if view is None or view.ref.stale:
                return
            add(view.ref)
            if isinstance(row, dict):
                row.setdefault("delivery_ref", view.ref.object_id)

        for key in ("ref", "root_ref", "source_video"):
            visit(content.get(key))
        for key in ("members", "frames", "groups", "events", "source_refs", "scenes"):
            rows = content.get(key)
            if isinstance(rows, (list, tuple)):
                for row in rows:
                    visit(row)
        root_id = str(content.get("video_id") or content.get("root_asset_id") or "")
        root_token = self._register_video_root(root_id, scope_id=scope_id)
        if root_token is not None and not any(
            item.get("source") == "root_video" and item.get("object_id") == root_token.get("object_id")
            for item in tokens
        ):
            tokens.append(root_token)
            seen.add(str(root_token.get("object_id") or ""))
        return tokens

    def _video_view_for(self, object_id: str, source_kind: str, *, scope_id: str, root_id: str = ""):
        views = self._views
        if views is None:
            return None
        try:
            if source_kind == VIDEO_GROUP:
                return views.video_group(object_id, scope_id=scope_id, video_id=root_id)
            if source_kind == VIDEO_SCENE:
                return views.video_scene(object_id, scope_id=scope_id)
            if source_kind == VIDEO_KEYFRAME:
                return views.video_frame(object_id, scope_id=scope_id)
            if source_kind == VIDEO_ASSET:
                return views.video_asset(object_id, scope_id=scope_id)
        except Exception as error:  # noqa: BLE001 - 预览补引用不能吞掉内容
            log.warning("video member registration failed for %s: %s", object_id, error)
        return None

    def _register_video_root(self, video_id: str, *, scope_id: str) -> dict[str, object] | None:
        """登记工具这次真正展示过的父视频，供有效帧/组/场景题交付原片。

        只登记视图里真实存在、同 scope、未失效的视频；不做任意 asset_id 放行。
        """
        text = str(video_id or "").strip()
        views = self._views
        if not text or views is None:
            return None
        getter = getattr(views, "video_asset", None)
        if getter is None:
            return None
        try:
            view = getter(text, scope_id=scope_id)
        except Exception as error:  # noqa: BLE001 - 预览补父引用不能吞掉检索结果
            log.warning("video root registration failed for %s: %s", text, error)
            return None
        if view is None or view.ref.scope_id != scope_id or view.ref.stale:
            return None
        self._register(text, view.ref, result_set_id=None)
        return {**self._ref_token(view.ref), "source": "root_video"}

    #: 搜索预览不把整份事件正文/全部成员塞进首次上下文；完整内容由 read_memory 返回。
    _EVENT_PREVIEW_LIST = 4
    _EVENT_PREVIEW_TEXT = 300
    _ASSET_PREVIEW_LIST = 12
    _ASSET_PREVIEW_TEXT = 1600

    @classmethod
    def _preview_content(cls, hit: SearchHit) -> Mapping[str, object]:
        # **图片的预精简口径保持不变**（用户在实测后选定）：event 4 条/300 字、
        # asset 12 条/1600 字、总预览 32k。视频原生内容不走这条路径——它要么完整
        # 返回，要么显式提示按字段/章节读取，不静默截断。
        if hit.ref.resolved_source_kind in VIDEO_SOURCE_KINDS:
            return cls._video_content(hit)
        is_event = hit.ref.is_event
        text_limit = cls._EVENT_PREVIEW_TEXT if is_event else cls._ASSET_PREVIEW_TEXT
        list_limit = cls._EVENT_PREVIEW_LIST if is_event else cls._ASSET_PREVIEW_LIST
        content = dict(hit.content)
        for key in (
            "summary",
            "short_summary",
            "detail_caption",
            "short_caption",
            "caption",
            "ocr_text",
            "text",
        ):
            value = content.get(key)
            if isinstance(value, str) and len(value) > text_limit:
                content[key] = value[:text_limit] + "…"
        for key in ("members", "content_items", "people", "tags", "entities"):
            value = content.get(key)
            if not isinstance(value, list):
                continue
            if len(value) > list_limit:
                content[key] = value[:list_limit]
                content[key + "_truncated"] = True
            else:
                content[key] = list(value)
        for key in ("members", "content_items"):
            items = content.get(key)
            if not isinstance(items, list):
                continue
            trimmed = []
            for item in items:
                if isinstance(item, dict):
                    item = dict(item)
                    for text_key in ("text", "summary", "content", "ocr_text", "detail"):
                        value = item.get(text_key)
                        if isinstance(value, str) and len(value) > text_limit:
                            item[text_key] = value[:text_limit] + "…"
                trimmed.append(item)
            content[key] = trimmed
        content["preview"] = True
        return content

    #: 视频原生对象在单条预览里的硬预算。超过时**显式**给出读取入口，而不是截断正文。
    _VIDEO_OBJECT_HARD_CHARS = 60000

    @classmethod
    def _video_content(cls, hit: SearchHit) -> Mapping[str, object]:
        """视频原生对象：正文完整返回；超端点硬预算时显式要求按字段/章节读取。"""
        return cls._bounded_video_payload(dict(hit.content), hit.ref.resolved_source_kind)

    @classmethod
    def _bounded_video_payload(cls, content: Mapping[str, object], source_kind: str) -> Mapping[str, object]:
        payload = dict(content)
        payload["source_kind"] = source_kind
        payload["preview"] = False
        payload["content_complete"] = True
        if len(json.dumps(payload, ensure_ascii=False, default=str)) <= cls._VIDEO_OBJECT_HARD_CHARS:
            return payload
        return {
            "source_kind": source_kind,
            "preview": False,
            "content_complete": False,
            "content_omitted": True,
            "reason": "video_object_exceeds_endpoint_budget",
            "read_with": "read_memory",
            "read_note": (
                "这是视频原生对象，正文超过单次端点预算。请用 read_memory 按 relation/fields "
                "读取具体章节（组/场景/原文/转写）；不会自动截断或反复压缩。"
            ),
        }

    def _video_result_content(
        self, hit: SearchHit, *, scope_id: str, fallback: Mapping[str, object]
    ) -> Mapping[str, object]:
        """把视频检索结果补成与 read_memory 相同的事件/资产字段。

        搜索侧负责召回与排序；这里只把命中引用投影成统一读取形状。视图缺失时
        退回搜索侧已给的原文，不伪造字段。
        """
        kind = hit.ref.resolved_source_kind
        views = self._views
        if views is None:
            return fallback
        try:
            if kind == VIDEO_GROUP:
                view = views.video_group(hit.ref.object_id, scope_id=scope_id, video_id=hit.ref.root_asset_id)
                if view is not None:
                    return self._bounded_video_payload(build_video_event_payload(view), kind)
            elif kind == VIDEO_SCENE:
                view = views.video_scene(hit.ref.object_id, scope_id=scope_id)
                if view is not None:
                    return self._bounded_video_payload(build_video_event_payload(view), kind)
            elif kind == VIDEO_KEYFRAME:
                view = views.video_frame(hit.ref.object_id, scope_id=scope_id)
                if view is not None:
                    asset_view = views.video_asset(view.video_id, scope_id=scope_id)
                    return self._bounded_video_payload(
                        build_video_frame_payload(view, asset_view=asset_view), kind
                    )
            elif kind == VIDEO_ASSET:
                view = views.video_asset(hit.ref.object_id, scope_id=scope_id)
                if view is not None:
                    return self._bounded_video_payload(build_video_asset_payload(view), kind)
        except Exception as error:  # noqa: BLE001 - 预览补字段失败不能吞掉检索结果
            log.warning("video preview enrichment failed for %s: %s", kind, error)
        return fallback

    _PREVIEW_TOTAL_CHARS = 32000

    @classmethod
    def _cap_total_preview(cls, objects: list[dict[str, object]]) -> list[dict[str, object]]:
        total = 0
        for obj in objects:
            # 视频原生对象不参与图片预览的总量缩水：它已经按单条硬预算显式处理。
            if str(obj.get("source_kind") or "") in VIDEO_SOURCE_KINDS:
                continue
            size = len(json.dumps(obj, ensure_ascii=False))
            if total and total + size > cls._PREVIEW_TOTAL_CHARS:
                content = obj.get("content")
                if isinstance(content, Mapping):
                    slim: dict[str, object] = {}
                    for key in (
                        "title",
                        "event_type",
                        "summary",
                        "short_summary",
                        "ocr_text",
                        "captured_at",
                    ):
                        value = content.get(key)
                        if isinstance(value, str) and value:
                            slim[key] = value[:160] + ("…" if len(value) > 160 else "")
                    slim["preview_omitted"] = True
                    slim["preview_note"] = (
                        "本条超出单次检索预览预算；完整内容用 read_memory，看图用 inspect_asset。"
                    )
                    obj["content"] = slim
                    size = len(json.dumps(obj, ensure_ascii=False))
            total += size
        return objects

    def _visible(self, result: SearchResult, result_set: ResultSet) -> Mapping[str, object]:
        objects = []
        for entry, hit in zip(result_set.entries, result.hits, strict=False):
            content = self._preview_content(hit)
            root_ref: dict[str, object] | None = None
            if hit.ref.resolved_source_kind in VIDEO_SOURCE_KINDS:
                content = self._video_result_content(hit, scope_id=result_set.scope_id, fallback=content)
                content = {
                    **content,
                    **{
                        key: hit.content[key]
                        for key in ("source_search_preview", "matched_refs")
                        if key in hit.content
                    },
                }
                tokens = self._register_video_content(content, scope_id=result_set.scope_id)
                root_id = entry.root_asset_id or str(content.get("video_id") or "")
                root_ref = next((item for item in tokens if item.get("object_id") == root_id), None)
            delivery_ref = f"{result_set.id}:{entry.handle}"
            objects.append(
                {
                    "handle": entry.handle,
                    "ref_token": delivery_ref,
                    "delivery_ref": delivery_ref,
                    "object_kind": entry.object_kind,
                    "object_id": entry.object_id,
                    "source_kind": entry.source_kind,
                    "root_asset_id": entry.root_asset_id,
                    "root_video_ref": root_ref,
                    "stale": entry.stale,
                    "stale_reason": entry.stale_reason,
                    "score": round(float(hit.score), 6),
                    "channels": dict(hit.channels),
                    "matched_fields": list(hit.matched_fields),
                    "content": content,
                }
            )
        self._cap_total_preview(objects)
        return {
            "result_set_id": result_set.id,
            "objects": objects,
            "has_more": result.has_more,
            "continuation": result.continuation,
            "channels": [self._channel_payload(item) for item in result.channels],
            "coverage": dict(result.coverage),
            "note": (
                "图片对象是有界预览：event 的 members/content_items 最多 4 条、单条 300 字；"
                "asset 的 OCR/正文也有截断。完整 OCR/正文/成员/关联用 read_memory；看图细节用 inspect_asset。"
                "视频事件（组/场景）带与图片事件同构的 title/summary/members/content_items，"
                "视频关键帧带 root、源片秒数与观察字段；视频原生正文完整返回，"
                "content_complete=false 时请用 read_memory 按 relation/fields 读取，不静默截断。"
                "交付时把 delivery_ref 字符串直接填进 final_answer.selected_object_handles；"
                "inspect/read 也使用 ref_token/delivery_ref，以避免跨结果集同名句柄歧义。"
                "视频事件的 root_video_ref 是已登记的父视频，可直接交付原片；"
                "事件成员不等同于已交付图片。"
            ),
        }

    @staticmethod
    def _channel_payload(item) -> Mapping[str, object]:
        return {
            "channel": item.channel,
            "status": item.status.value,
            "candidate_count": item.candidate_count,
            "backend": item.backend,
            "reason": item.reason,
        }

    @staticmethod
    def _ref_payload(hit: SearchHit) -> Mapping[str, object]:
        return {**hit.ref.as_dict(), "source_kind": hit.ref.resolved_source_kind}

    def label(self, entry: ResultSetEntry, *, scope_id: str) -> str:
        """交付时的稳定标题：事件用当前标题，资产用文件名。"""
        if entry.is_event:
            return self._event_label(entry.object_id, entry.source_kind, scope_id=scope_id)
        asset = self._assets.get(entry.asset_id)
        return asset.file_name if asset is not None else ""

    def _event_label(self, object_id: str, source_kind: str, *, scope_id: str) -> str:
        """按真实来源取标题；视频组/场景没有图片文档身份。"""
        if source_kind == VIDEO_GROUP:
            view = self._views.video_group(object_id, scope_id=scope_id)
            return (view.short_caption or view.caption) if view is not None else ""
        if source_kind == VIDEO_SCENE:
            view = self._views.video_scene(object_id, scope_id=scope_id)
            return view.title if view is not None else ""
        view = self._views.event(object_id, scope_id=scope_id)
        return view.title if view is not None else ""

    # ---- 引用解析 ---------------------------------------------------------

    def resolve_ref(self, token: str, *, scope_id: str) -> MemoryObjectRef | None:
        return self._resolve(token, scope_id=scope_id)[0]

    def resolve_deliverable(self, token: str, *, scope_id: str) -> MemoryObjectRef | None:
        """交付/引用只接受本回合实际返回或读取过的对象，不做全 scope 直接 ID 放行。"""
        return self.resolve_deliverable_detail(token, scope_id=scope_id)[0]

    def resolve_deliverable_detail(self, token: str, *, scope_id: str) -> tuple[MemoryObjectRef | None, str]:
        """与 ``resolve_deliverable`` 相同，但把失败原因带出来。

        调用方需要区分「没见过」「跨 scope」「同名歧义」「已失效」，不能全部压成
        ``None``；否则非空选择最终只剩一句 ``bad_handle``。
        """
        text = str(token or "").strip()
        if not text:
            return None, "missing_reference"
        if ":" in text:
            prefix, _, handle = text.partition(":")
            if prefix in self._turn_result_sets:
                result_set = self._result_sets.get(prefix)
                if result_set is None:
                    return None, "unknown_result_set"
                if result_set.scope_id != scope_id:
                    return None, "cross_scope"
                entry = result_set.resolve_object(handle)
                if entry is None:
                    return None, "unknown_handle"
                if entry.stale:
                    return None, "stale_reference"
                ref = self._entry_ref(entry, scope_id)
                return (ref, "") if ref is not None else (None, "invalid_reference")
            if prefix.startswith("rs_"):
                return None, "unknown_result_set"
            # 视频组/场景的对象 ID 自带冒号；继续按已登记对象查。
        if text in self._ambiguous:
            return None, "ambiguous_reference"
        ref = self._handles.get(text) or self._refs.get(text)
        if ref is None:
            return None, "unseen_object"
        if ref.scope_id and ref.scope_id != scope_id:
            return None, "cross_scope"
        if ref.stale:
            return None, "stale_reference"
        return ref, ""

    def ref_for_entry(self, entry: ResultSetEntry, *, scope_id: str) -> MemoryObjectRef | None:
        """结果集条目的类型化引用；交付兜底路径不再自己拼 ref。"""
        return self._entry_ref(entry, scope_id)

    def label_ref(self, ref: MemoryObjectRef, *, scope_id: str) -> str:
        if ref.is_event:
            return self._event_label(ref.object_id, ref.resolved_source_kind, scope_id=scope_id)
        asset = self._assets.get(ref.object_id)
        return asset.file_name if asset is not None else ""

    def _resolve(self, token: str, *, scope_id: str) -> tuple[MemoryObjectRef | None, str]:
        text = str(token or "").strip()
        if not text:
            return None, "missing_reference"
        if ":" in text:
            prefix, _, handle = text.partition(":")
            if prefix in self._turn_result_sets:
                result_set = self._result_sets.get(prefix)
                if result_set is not None and result_set.scope_id == scope_id:
                    entry = result_set.resolve_object(handle)
                    if entry is None:
                        return None, "unknown_handle"
                    ref = self._entry_ref(entry, scope_id)
                    return (ref, "") if ref is not None else (None, "unknown_handle")
        if text in self._ambiguous:
            return None, "ambiguous_reference"
        ref = self._handles.get(text) or self._refs.get(text)
        if ref is not None:
            return ref, ""
        if text.startswith(("asset_", "evt_")):
            if text.startswith("evt_"):
                view = self._views.event(text, scope_id=scope_id)
                return (view.ref, "") if view is not None else (None, "unknown_handle")
            view = self._views.asset(text, scope_id=scope_id)
            return (view.ref, "") if view is not None else (None, "unknown_handle")
        return None, "unknown_handle"

    def _entry_ref(self, entry: ResultSetEntry, scope_id: str) -> MemoryObjectRef | None:
        try:
            return MemoryObjectRef(
                object_kind=ObjectKind.parse(entry.object_kind),
                scope_id=scope_id,
                object_id=entry.object_id,
                document_id=entry.document_id,
                document_revision=entry.document_revision,
                view_version=entry.view_version,
                authority_fingerprint=entry.authority_fingerprint,
                stale=entry.stale,
                stale_reason=entry.stale_reason,
                source_kind=entry.source_kind,
                root_asset_id=entry.root_asset_id,
                native_locator=dict(entry.native_locator),
                read_fingerprint=entry.read_fingerprint,
            )
        except ValueError:
            # 历史结果集可能没有文档身份也没有 stale 原因；不能造一个非法引用。
            return None

    # ---- read -----------------------------------------------------------

    @staticmethod
    def _normalize_ref_argument(arguments: Mapping[str, object]) -> Mapping[str, object]:
        """模型偶尔把完整引用对象塞进 ref/object_ref，而不是句柄字符串。"""
        for key in ("ref", "object_ref"):
            raw = arguments.get(key)
            if isinstance(raw, Mapping):
                normalized = dict(arguments)
                normalized[key] = _first_str(raw.get("object_id"))
                if not normalized.get("object_kind"):
                    normalized["object_kind"] = raw.get("object_kind") or ""
                return normalized
        return arguments

    def read_published(self, arguments: Mapping[str, object], *, scope_id: str) -> ToolOutcome:
        """Resolve a persisted search receipt without discarding its version or video lineage."""
        read_args = {
            key: arguments[key] for key in ("fields", "limit", "continuation", "relation") if key in arguments
        }
        raw = arguments.get("ref") or arguments.get("object_ref")
        if isinstance(raw, Mapping):
            try:
                ref = MemoryObjectRef.from_dict(raw)
            except (TypeError, ValueError):
                return failure("invalid_reference", "Invalid versioned evidence reference")
            if ref.scope_id != scope_id:
                return failure("unknown_reference", "Evidence unavailable in this scope")
            if not self._published_version(ref):
                return failure("unversioned_reference", "Search again to obtain a versioned reference")
            read_args["ref"] = raw
        else:
            token = arguments.get("ref_token") or arguments.get("handle") or raw
            if not isinstance(token, str) or not token.startswith("rs_") or ":" not in token:
                return failure(
                    "unknown_reference", "Provide a search receipt or a complete versioned reference"
                )
            set_id, _, handle = token.partition(":")
            result_set = self._result_sets.get(set_id)
            if result_set is None or result_set.scope_id != scope_id:
                return failure("unknown_reference", "Evidence unavailable in this scope")
            entry = result_set.resolve_object(handle)
            ref = self._entry_ref(entry, scope_id) if entry else None
            if ref is None:
                return failure("unknown_reference", "Evidence unavailable in this scope")
            if not self._published_version(ref):
                return failure("unversioned_reference", "Search again to obtain a versioned reference")
            read_args["ref"] = ref.as_dict()
        return self.read(read_args, scope_id=scope_id)

    @staticmethod
    def _published_version(ref: MemoryObjectRef) -> bool:
        if ref.resolved_source_kind in VIDEO_SOURCE_KINDS:
            return bool(ref.read_fingerprint)
        if ref.resolved_source_kind == "text_asset":
            return bool(ref.read_fingerprint and ref.authority_fingerprint)
        return bool(ref.authority_fingerprint)

    @staticmethod
    def _same_revision(ref: MemoryObjectRef, current: MemoryObjectRef | None) -> bool:
        if current is None or ref.scope_id != current.scope_id or ref.stale or current.stale:
            return False
        if ref.key() != current.key():
            return False
        return all(
            not getattr(ref, field) or getattr(ref, field) == getattr(current, field)
            for field in (
                "document_id",
                "document_revision",
                "read_fingerprint",
                "authority_fingerprint",
                "content_sha256",
                "root_asset_id",
            )
        )

    def reference_is_current(self, ref: MemoryObjectRef, scope_id: str) -> bool:
        if ref.scope_id != scope_id:
            return False
        if ref.resolved_source_kind in VIDEO_SOURCE_KINDS:
            view = self._video_view_for(
                ref.object_id, ref.resolved_source_kind, scope_id=scope_id, root_id=ref.root_asset_id
            )
        elif ref.is_event:
            view = self._views.event(ref.object_id, scope_id=scope_id)
        else:
            view = self._views.asset(ref.object_id, scope_id=scope_id)
        return self._same_revision(ref, view.ref if view else None)

    def read(self, arguments: Mapping[str, object], *, scope_id: str) -> ToolOutcome:
        raw = arguments.get("ref") or arguments.get("object_ref")
        supplied_ref = None
        if isinstance(raw, Mapping) and any(
            raw.get(key) for key in ("authority_fingerprint", "read_fingerprint", "document_revision")
        ):
            try:
                supplied_ref = MemoryObjectRef.from_dict(raw)
            except (ValueError, TypeError):
                return failure("invalid_reference", "Invalid versioned evidence reference")
            if supplied_ref.scope_id != scope_id:
                return failure("unknown_reference", "Evidence unavailable in this scope")
        arguments = self._normalize_ref_argument(arguments)
        kind = (
            str(arguments.get("object_kind") or arguments.get("object_type") or arguments.get("type") or "")
            .strip()
            .lower()
        )
        handle = _first_str(
            arguments.get("handle")
            # note/描述都让模型直接传 result_set_id:handle；此前只认 handle 别名，
            # 模型按契约传 ref_token 时 inspect/read 反而报 missing_reference。
            or arguments.get("ref_token")
            or arguments.get("ref")
            or arguments.get("object_ref")
            or arguments.get("object_refs")
            or arguments.get("object_handle")
            or arguments.get("object_handles")
            or arguments.get("handles")
        )
        object_id = _first_str(
            arguments.get("object_id")
            or arguments.get("object_ids")
            or arguments.get("asset_id")
            or arguments.get("asset_ids")
        )
        ref = supplied_ref
        if ref is None and handle:
            ref, reason = self._resolve(handle, scope_id=scope_id)
            if ref is None:
                return failure(reason, "这个引用不在本回合可用的对象里，或同名句柄有歧义。")
        elif ref is None and object_id:
            ref, _reason = self._resolve(object_id, scope_id=scope_id)
        if ref is not None:
            object_id = ref.object_id
            kind = ref.object_kind.value
        if not object_id:
            return failure("missing_reference", "需要 handle、ref_token 或 object_id。")
        if kind not in {"asset", "event"}:
            if object_id.startswith("evt_"):
                kind = "event"
            elif object_id.startswith("asset_"):
                kind = "asset"
        if kind not in {"asset", "event"}:
            return failure("invalid_object_kind", "object_kind 需为 asset 或 event。")
        relation = _relation_alias(str(arguments.get("relation") or "self"))
        try:
            fields = _str_list(arguments.get("fields"), "fields")
            limit = min(100, max(1, _limit(arguments.get("limit"))))
        except ValueError as error:
            return failure("invalid_arguments", str(error))
        result = self._read.execute(
            ReadMemoryRequest(
                object_kind=ObjectKind.parse(kind),
                object_id=object_id,
                scope_id=scope_id,
                relation=relation,
                fields=fields,
                limit=limit,
                continuation=arguments.get("continuation") or "",
                handle_ref=ref,
            )
        )
        if not result.ok:
            return failure(result.reason, f"读取失败：{result.reason}")
        if ref is not None and not self._same_revision(ref, result.ref):
            return failure("stale_reference", "The evidence changed after this reference was issued")
        deliverable = self._register_payload(result.payload, scope_id=scope_id)
        returned_assets = sorted(
            {
                str(item.get("object_id") or "")
                for item in deliverable
                if item.get("object_kind") == "asset" and item.get("object_id")
            }
        )
        source_read = {}
        if result.ref and result.ref.resolved_source_kind == "text_asset" and "text" in result.payload:
            source_read = {
                "asset_id": result.ref.object_id,
                "source_version": result.ref.read_fingerprint,
                "scope_id": result.ref.scope_id,
                **{
                    key: result.payload[key]
                    for key in ("text", "offset", "end_offset", "external_source_id")
                    if key in result.payload
                },
            }
        return ToolOutcome(
            observation={
                **({"source_read": source_read} if source_read else {}),
                "payload": dict(result.payload),
                "ref": result.ref.as_dict() if result.ref is not None else {},
                "continuation": dict(result.continuation),
                "deliverable_refs": deliverable,
                "returned_asset_ids": returned_assets,
            },
            model_visible={
                "content": dict(result.payload),
                "continuation": dict(result.continuation),
                "deliverable_refs": deliverable,
                "note": "这里返回的成员/关联对象可直接用 ref_token 或 object_id 交付。",
            },
        )

    def _register_payload(self, payload: Mapping[str, object], *, scope_id: str) -> list[dict[str, object]]:
        tokens: list[dict[str, object]] = []
        for key in ("ref",):
            raw = payload.get(key)
            if isinstance(raw, Mapping):
                ref = self._ref_from_payload(raw, scope_id)
                if ref is not None:
                    self._register(ref.object_id, ref, result_set_id=None)
                    tokens.append(self._ref_token(ref))
        for key in ("members", "events"):
            rows = payload.get(key)
            if not isinstance(rows, (list, tuple)):
                continue
            for row in rows:
                if not isinstance(row, Mapping):
                    continue
                raw = row.get("ref")
                if not isinstance(raw, Mapping):
                    continue
                ref = self._ref_from_payload(raw, scope_id)
                if ref is None or ref.stale:
                    continue
                self._register(ref.object_id, ref, result_set_id=None)
                tokens.append(self._ref_token(ref))
        source_kind = str(payload.get("source_kind") or "")
        if source_kind in VIDEO_SOURCE_KINDS:
            known = {str(item.get("object_id") or "") for item in tokens}
            for token in self._register_video_content(payload, scope_id=scope_id):
                object_id = str(token.get("object_id") or "")
                if object_id and object_id not in known:
                    known.add(object_id)
                    tokens.append(token)
                elif token.get("source") == "root_video":
                    for existing in tokens:
                        if existing.get("object_id") == object_id:
                            existing["source"] = "root_video"
        return tokens

    @staticmethod
    def _ref_from_payload(raw: Mapping[str, object], scope_id: str) -> MemoryObjectRef | None:
        try:
            ref = MemoryObjectRef.from_dict(raw)
        except (ValueError, TypeError):
            return None
        if ref.scope_id and scope_id and ref.scope_id != scope_id:
            return None
        return ref

    @staticmethod
    def _ref_token(ref: MemoryObjectRef) -> dict[str, object]:
        return {
            "token": ref.object_id,
            "delivery_ref": ref.object_id,
            "object_kind": ref.object_kind.value,
            "object_id": ref.object_id,
            "stale": ref.stale,
            "stale_reason": ref.stale_reason,
        }

    # ---- inspect --------------------------------------------------------

    def inspect(self, arguments: Mapping[str, object], *, scope_id: str) -> ToolOutcome:
        arguments = self._normalize_ref_argument(arguments)
        question = str(arguments.get("question") or arguments.get("query") or "").strip()
        if not question:
            question = "请阅读这张图片中可见的文字、菜单、招牌、价格、服饰和关键细节。"
        handle = _first_str(
            arguments.get("handle")
            # note/描述都让模型直接传 result_set_id:handle；此前只认 handle 别名，
            # 模型按契约传 ref_token 时 inspect/read 反而报 missing_reference。
            or arguments.get("ref_token")
            or arguments.get("ref")
            or arguments.get("object_ref")
            or arguments.get("object_refs")
            or arguments.get("object_handle")
            or arguments.get("object_handles")
            or arguments.get("handles")
        )
        object_id = _first_str(
            arguments.get("object_id")
            or arguments.get("object_ids")
            or arguments.get("asset_id")
            or arguments.get("asset_ids")
        )
        ref: MemoryObjectRef | None = None
        if handle:
            ref, reason = self._resolve(handle, scope_id=scope_id)
            if ref is None:
                return failure(reason, "这个引用不在本回合可用的对象里，或同名句柄有歧义。")
        elif object_id:
            ref, _reason = self._resolve(object_id, scope_id=scope_id)
        if ref is not None:
            if ref.is_event:
                return self._not_an_asset(ref)
            object_id = ref.object_id
        if not object_id:
            return failure("missing_reference", "需要 handle、ref_token 或 object_id。")
        if object_id.startswith("evt_"):
            view = self._views.event(object_id, scope_id=scope_id)
            if view is not None:
                return self._not_an_asset(view.ref)
        asset = self._assets.get(object_id)
        if asset is None or asset.scope_id != scope_id:
            return failure("asset_missing_or_cross_scope", "资产不存在或不在当前范围。")
        if asset.media_type is MediaType.VIDEO:
            # 原视频不是已选帧：不默认第一帧、不抽帧、不把整片发给模型。
            root_ref = {
                "object_kind": "asset",
                "object_id": asset.id,
                "source_kind": "video_asset",
                "root_asset_id": asset.id,
            }
            return ToolOutcome(
                observation={
                    "failure_reason": "video_requires_frame",
                    "asset_id": asset.id,
                    "root_ref": root_ref,
                    "read_entry": {"tool": "read_memory", "object_kind": "asset", "relation": "self"},
                },
                model_visible={
                    "error": "video_requires_frame",
                    "message": (
                        "这是原视频，不是已有关键帧；不会自动抽帧或把整片发给模型。"
                        "请先 read_memory(object_kind=asset, relation=self) 读取该视频的组/帧，"
                        "再用已有帧的引用调用 inspect_asset。"
                    ),
                    "root_ref": root_ref,
                },
                failure_reason="video_requires_frame",
            )
        if asset.media_type is not MediaType.IMAGE:
            return failure("unsupported_media", "本轮临时查看只支持图片或已有视频关键帧。")
        parsed = self._inspector.inspect(asset.path, question)
        if not parsed:
            return failure(
                "inspect_unavailable",
                "这次临时查看没有返回可用结果；不要据此断言图中没有该内容。",
            )
        observation = self._observations.list_by_asset(asset.id)
        effective = [item for item in observation if item.active_build_id] or observation
        selected = effective[0] if effective else None
        is_frame = bool(asset.parent_asset_id and asset.derived_kind == KEYFRAME_DERIVED_KIND)
        frame_source: dict[str, object] | None = None
        if is_frame:
            parent = self._assets.get(asset.parent_asset_id or "")
            frame_source = {
                "object_kind": "asset",
                "object_id": asset.parent_asset_id,
                "source_kind": "video_asset",
                "root_asset_id": asset.parent_asset_id,
                "file_name": parent.file_name if parent is not None else "",
                "captured_at": parent.captured_at.isoformat() if parent and parent.captured_at else "",
                "source_start_sec": asset.source_timestamp_sec,
                "source_end_sec": asset.source_timestamp_sec,
            }
        observation_payload: dict[str, object] = {
            "asset_id": asset.id,
            "content_sha256": asset.content_sha256,
            "observation_revision": selected.revision if selected is not None else 0,
            "question": question,
            "result": dict(parsed),
            "model_source": "photo_inspector",
        }
        visible: dict[str, object] = {
            "asset_ref": {
                "token": asset.id,
                "object_kind": "asset",
                "object_id": asset.id,
            },
            "asset_handle": handle,
            "question": question,
            "result": dict(parsed),
            "note": "这是按问题做的临时查看，未写回长期记忆，也不确认任何人物身份。",
        }
        if is_frame:
            observation_payload.update(
                source_kind=VIDEO_KEYFRAME,
                root_asset_id=asset.parent_asset_id,
                source_start_sec=asset.source_timestamp_sec,
                source_end_sec=asset.source_timestamp_sec,
            )
            visible["source_kind"] = VIDEO_KEYFRAME
            visible["root_asset_id"] = asset.parent_asset_id
            visible["source_video"] = frame_source
            visible["note"] = (
                "这是对已有视频关键帧的临时查看；不会抽取新帧。"
                "source_video 给出源视频与真实秒数；未写回长期记忆，也不确认任何人物身份。"
            )
        return ToolOutcome(observation=observation_payload, model_visible=visible)

    @staticmethod
    def _not_an_asset(ref: MemoryObjectRef) -> ToolOutcome:
        return ToolOutcome(
            observation={
                "failure_reason": "not_an_asset",
                "event_ref": ref.as_dict(),
                "usable_relation": "assets",
            },
            model_visible={
                "error": "not_an_asset",
                "message": (
                    "inspect_asset 只接受资产（图片或已有视频关键帧）。要看这个事件/视频组的成员，"
                    "请先 read_memory object_kind=event relation=assets，再用返回的成员 ref/object_id "
                    "调用 inspect_asset；原视频本身不会自动抽帧。"
                ),
                "event_ref": ref.as_dict(),
            },
            failure_reason="not_an_asset",
        )
