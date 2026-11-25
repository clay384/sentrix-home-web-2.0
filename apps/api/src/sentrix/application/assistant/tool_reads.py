"""检索/读取/临时查看三个工具的 handler。

从执行器搬出来的原因只有一个：这三种能力需要 result_set、读取视图和模型端口，
放在 1500 行的总执行器里会让「改一个检索参数」牵动全部交付逻辑。

约束：
- search 只返回真实对象，不把 event_id 塞进 asset_id。
- read 只按引用读，不重做语义检索。
- inspect 是显式临时查看：单图、只记本轮、不写回长期记忆、不确认姓名。
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime

from sentrix.application.assistant.read_memory import ReadMemory, ReadMemoryRequest
from sentrix.application.assistant.tool_outcome import ToolOutcome, failure
from sentrix.application.memories.read_memory_view import ReadMemoryViews
from sentrix.application.retrieval.search_memories import SearchMemories
from sentrix.domain.assistant.models import Attachment
from sentrix.domain.assistant.ports import ResultSetRepository
from sentrix.domain.assistant.result_set import ResultSet, ResultSetEntry
from sentrix.domain.media.memory_refs import MemoryObjectRef, ObjectKind, fingerprint
from sentrix.domain.media.models import MediaType
from sentrix.domain.media.ports import AssetRepository, ObservationRepository, PhotoInspector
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


def _str_list(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if value.strip() else ()
    if isinstance(value, (list, tuple)):
        return tuple(str(item) for item in value if str(item).strip())
    return ()


def _bool(value: object, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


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
        # 本回合 search 产生的句柄索引；只在当前 toolbox 实例内有效。
        self._handles: dict[str, MemoryObjectRef] = {}

    # ---- search ---------------------------------------------------------

    def search(self, arguments: Mapping[str, object], *, scope_id: str, now: datetime) -> ToolOutcome:
        try:
            request = self._request(arguments, now=now)
        except ValueError as error:
            return failure("invalid_search_request", str(error))
        result = self._search.execute(request, scope_id=scope_id, graph_enabled=False)
        if result.unsupported:
            return failure(
                "unsupported_filter",
                "这些条件本轮无法执行：" + "、".join(result.unsupported) + "。请改用支持的字段或粒度。",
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
                "asset_ids": [
                    hit.ref.object_id for hit in result.hits if not hit.ref.is_event
                ],
                "event_ids": [hit.ref.object_id for hit in result.hits if hit.ref.is_event],
                "returned_asset_ids": [
                    hit.ref.object_id for hit in result.hits if not hit.ref.is_event
                ],
                "returned_event_ids": [
                    hit.ref.object_id for hit in result.hits if hit.ref.is_event
                ],
                "objects": [
                    {
                        **self._ref_payload(hit),
                        "handle": entry.handle,
                        "title": str(
                            hit.content.get("title") or hit.content.get("file_name") or ""
                        ),
                        "summary": str(
                            hit.content.get("short_summary") or ""
                        ),
                    }
                    for entry, hit in zip(result_set.entries, result.hits)
                ],
                "channels": [self._channel_payload(item) for item in result.channels],
                "unsupported": list(result.unsupported),
                "coverage": dict(result.coverage),
                "candidate_count": result.candidate_count,
                "returned": result.returned,
                "has_more": result.has_more,
                "continuation": dict(result.continuation),
            },
            model_visible=visible,
        )

    def _request(self, arguments: Mapping[str, object], *, now: datetime) -> SearchRequest:
        filters_payload = arguments.get("filters") or {}
        if not isinstance(filters_payload, Mapping):
            filters_payload = {}
        filters = SearchFilters(
            time=str(filters_payload.get("time") or ""),
            time_role=str(filters_payload.get("time_role") or "capture"),
            time_strict=_bool(filters_payload.get("time_strict"), True),
            place=str(filters_payload.get("place") or ""),
            place_strict=_bool(filters_payload.get("place_strict"), True),
            scene=str(filters_payload.get("scene") or ""),
            person_ids=_str_list(filters_payload.get("person_ids")),
            person_names=_str_list(filters_payload.get("person_names")),
            media_types=_str_list(filters_payload.get("media_types")),
            fields=_str_list(filters_payload.get("fields")),
        )
        return SearchRequest(
            query=str(arguments.get("query") or "").strip(),
            granularity=SearchGranularity(str(arguments.get("granularity") or "event")),
            modalities=_str_list(arguments.get("modalities")),
            content_sources=_str_list(arguments.get("content_sources")),
            match=MatchMode(str(arguments.get("match") or "semantic")),
            filters=filters,
            condition_scope=ConditionScope(str(arguments.get("condition_scope") or "same_asset")),
            limit=int(arguments.get("limit") or 20),
            continuation=str(arguments.get("continuation") or ""),
            as_of_date=now.date().isoformat(),
            timezone=str(now.tzinfo or ""),
        )

    def _persist(self, result: SearchResult, *, scope_id: str, now: datetime) -> ResultSet:
        entries: list[ResultSetEntry] = []
        for index, hit in enumerate(result.hits, start=1):
            event = hit.ref.is_event
            handle = f"event_{index}" if event else f"photo_{index}"
            entry = ResultSetEntry(
                handle=handle,
                asset_id="" if event else hit.ref.object_id,
                evidence_class=str(hit.content.get("evidence_class") or ""),
                object_kind=hit.ref.object_kind.value,
                object_id=hit.ref.object_id,
                document_id=hit.ref.document_id,
                document_revision=hit.ref.document_revision,
                view_version=hit.ref.view_version,
                authority_fingerprint=hit.ref.authority_fingerprint,
                stale=hit.ref.stale,
                stale_reason=hit.ref.stale_reason,
            )
            entries.append(entry)
            self._handles[handle] = hit.ref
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
            continuation=dict(result.continuation),
        )
        self._result_sets.add(result_set)
        return result_set

    def _visible(self, result: SearchResult, result_set: ResultSet) -> Mapping[str, object]:
        objects = []
        for entry, hit in zip(result_set.entries, result.hits):
            objects.append(
                {
                    "handle": entry.handle,
                    "object_kind": entry.object_kind,
                    "stale": entry.stale,
                    "stale_reason": entry.stale_reason,
                    "score": round(float(hit.score), 6),
                    "channels": dict(hit.channels),
                    "matched_fields": list(hit.matched_fields),
                    "content": self._sanitize(hit),
                }
            )
        return {
            "result_set_id": result_set.id,
            "objects": objects,
            "has_more": result.has_more,
            "continuation": dict(result.continuation),
            "channels": [self._channel_payload(item) for item in result.channels],
            "coverage": dict(result.coverage),
            "note": (
                "交付对象时使用这里的 handle。事件成员不等同于已交付图片；"
                "同句柄只在本结果集内有效。"
            ),
        }

    @staticmethod
    def _sanitize(hit: SearchHit) -> Mapping[str, object]:
        content = dict(hit.content)
        if hit.ref.is_event:
            members = content.get("members")
            if isinstance(members, list):
                content["members"] = [
                    {key: value for key, value in item.items() if key not in {"asset_id", "observation_id"}}
                    if isinstance(item, dict)
                    else item
                    for item in members
                ]
            items = content.get("content_items")
            if isinstance(items, list):
                content["content_items"] = [
                    {key: value for key, value in item.items() if key not in {"asset_id", "observation_id"}}
                    if isinstance(item, dict)
                    else item
                    for item in items
                ]
        return content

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
        return {
            "object_kind": hit.ref.object_kind.value,
            "scope_id": hit.ref.scope_id,
            "object_id": hit.ref.object_id,
            "document_id": hit.ref.document_id,
            "document_revision": hit.ref.document_revision,
            "observation_id": hit.ref.observation_id,
            "observation_revision": hit.ref.observation_revision,
            "view_version": hit.ref.view_version,
        }

    def label(self, entry: ResultSetEntry, *, scope_id: str) -> str:
        """交付时的稳定标题：事件用当前标题，资产用文件名。"""
        if entry.is_event:
            view = self._views.event(entry.object_id, scope_id=scope_id)
            return view.title if view is not None else ""
        asset = self._assets.get(entry.asset_id)
        return asset.file_name if asset is not None else ""

    # ---- read -----------------------------------------------------------

    def read(self, arguments: Mapping[str, object], *, scope_id: str) -> ToolOutcome:
        kind = str(arguments.get("object_kind") or "").strip().lower()
        if kind not in {"asset", "event"}:
            return failure("invalid_object_kind", "object_kind 需为 asset 或 event。")
        handle = str(arguments.get("handle") or "").strip()
        object_id = str(arguments.get("object_id") or "").strip()
        ref = self._resolve(scope_id, handle) if handle else None
        if handle and ref is None:
            return failure("unknown_handle", "这个 handle 不在本回合结果集里。")
        if ref is not None:
            object_id = ref.object_id
        if not object_id:
            return failure("missing_reference", "需要 handle 或 object_id。")
        relation = str(arguments.get("relation") or "self")
        result = self._read.execute(
            ReadMemoryRequest(
                object_kind=ObjectKind.parse(kind),
                object_id=object_id,
                scope_id=scope_id,
                relation=relation,
                fields=_str_list(arguments.get("fields")),
                limit=min(100, max(1, int(arguments.get("limit") or 20))),
                continuation=str(arguments.get("continuation") or ""),
            )
        )
        if not result.ok:
            return failure(result.reason, f"读取失败：{result.reason}")
        return ToolOutcome(
            observation={
                "payload": dict(result.payload),
                "ref": result.ref.as_dict() if result.ref is not None else {},
                "continuation": dict(result.continuation),
            },
            model_visible={
                "content": dict(result.payload),
                "continuation": dict(result.continuation),
            },
        )

    def _resolve(self, scope_id: str, handle: str) -> MemoryObjectRef | None:
        if handle in self._handles:
            return self._handles[handle]
        # 同一个 toolbox 实例内通常已经有索引；没有时只在最近结果集里找，
        # 不跨 scope、不猜同名句柄。
        for result_set in self._result_sets.list_for_scope(scope_id, limit=5):
            entry = result_set.resolve_object(handle)
            if entry is None:
                continue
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
            )
        return None

    # ---- inspect --------------------------------------------------------

    def inspect(self, arguments: Mapping[str, object], *, scope_id: str) -> ToolOutcome:
        question = str(arguments.get("question") or "").strip()
        if not question:
            return failure("missing_question", "inspect_asset 需要具体问题。")
        handle = str(arguments.get("handle") or "").strip()
        object_id = str(arguments.get("object_id") or "").strip()
        ref = self._resolve(scope_id, handle) if handle else None
        if handle and ref is None:
            return failure("unknown_handle", "这个 handle 不在本回合结果集里。")
        if ref is not None:
            if ref.is_event:
                return failure("not_an_asset", "inspect_asset 只接受资产引用。")
            object_id = ref.object_id
        if not object_id:
            return failure("missing_reference", "需要 handle 或 object_id。")
        asset = self._assets.get(object_id)
        if asset is None or asset.scope_id != scope_id:
            return failure("asset_missing_or_cross_scope", "资产不存在或不在当前范围。")
        if asset.media_type is not MediaType.IMAGE:
            return failure("unsupported_media", "本轮临时查看只支持图片。")
        parsed = self._inspector.inspect(asset.path, question)
        if not parsed:
            return failure(
                "inspect_unavailable",
                "这次临时查看没有返回可用结果；不要据此断言图中没有该内容。",
            )
        observation = self._observations.list_by_asset(asset.id)
        selected = observation[0] if observation else None
        return ToolOutcome(
            observation={
                "asset_id": asset.id,
                "content_sha256": asset.content_sha256,
                "observation_revision": selected.revision if selected is not None else 0,
                "question": question,
                "result": dict(parsed),
                "model_source": "photo_inspector",
            },
            model_visible={
                "asset_handle": handle,
                "question": question,
                "result": dict(parsed),
                "note": "这是按问题做的临时查看，未写回长期记忆，也不确认任何人物身份。",
            },
        )
