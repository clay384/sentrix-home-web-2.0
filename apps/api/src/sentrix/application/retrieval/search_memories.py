"""统一记忆搜索编排：一个入口，本轮实现图片事件/资产。

- 资产：复用既有 metadata/entity/lexical/text/visual 通道与融合，严格条件在融合后复核。
- 事件：event_fts / event_vector / member_detail 三路按名次 RRF（k=60，同权 1.0）。
- 每个命中都经 ADR-001 读取视图，姓名与成员按当前权威状态重新验证。

不调用视觉模型做隐式复核；原图查看只属于显式 inspect_asset。
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import datetime

from sentrix.application.memories.read_memory_view import ReadMemoryViews
from sentrix.application.memories.search_events import SearchEventDocuments
from sentrix.application.retrieval.retrieve_evidence import EvidenceRequest, RetrieveEvidence
from sentrix.domain.assistant.models import AmbiguousPersonName, PersonProfile
from sentrix.domain.assistant.ports import PersonDirectory
from sentrix.domain.media.capture_time import within_time_bounds
from sentrix.domain.media.memory_refs import MemoryObjectRef
from sentrix.domain.identity.ports import FaceRepository
from sentrix.domain.media.models import MediaType
from sentrix.domain.media.ports import ObservationRepository
from sentrix.domain.memories.ports import EventRepository
from sentrix.domain.retrieval.conditions import Condition
from sentrix.domain.retrieval.memory_search import (
    ChannelReport,
    ChannelStatus,
    ConditionScope,
    MatchMode,
    SearchFilters,
    SearchGranularity,
    SearchHit,
    SearchRequest,
    SearchResult,
)
from sentrix.domain.retrieval.ports import LexicalSearch
from sentrix.domain.retrieval.query_contracts import Strictness
from sentrix.domain.retrieval.time_expression import parse_time_expression
from sentrix.infrastructure.persistence.repositories.scope_versions import SqliteScopeVersions

log = logging.getLogger("sentrix.retrieval.search_memories")

_STATUS = {
    "ok": ChannelStatus.OK,
    "degraded": ChannelStatus.DEGRADED,
    "error": ChannelStatus.ERROR,
}


def _media_types(values: Sequence[str]) -> tuple[MediaType, ...]:
    types: list[MediaType] = []
    for item in values:
        try:
            types.append(MediaType(str(item)))
        except ValueError:
            continue
    return tuple(types)


def _iso(value: datetime | None) -> str:
    return value.isoformat() if value is not None else ""


class SearchMemories:
    def __init__(
        self,
        *,
        retrieval: RetrieveEvidence,
        lexical: LexicalSearch,
        observations: ObservationRepository,
        events: EventRepository,
        event_search: SearchEventDocuments,
        people: PersonDirectory,
        faces: FaceRepository,
        views: ReadMemoryViews,
        versions: SqliteScopeVersions,
    ) -> None:
        self._retrieval = retrieval
        self._lexical = lexical
        self._observations = observations
        self._event_repository = events
        self._event_search = event_search
        self._people = people
        self._faces = faces
        self._views = views
        self._versions = versions

    def execute(
        self, request: SearchRequest, *, scope_id: str, graph_enabled: bool = False
    ) -> SearchResult:
        problems = request.unsupported()
        if problems:
            return SearchResult(
                request=request,
                hits=(),
                channels=(ChannelReport("capability", ChannelStatus.UNSUPPORTED, reason=",".join(problems)),),
                unsupported=problems,
                coverage={"complete": False, "reason": "unsupported_capability"},
            )
        if request.granularity is SearchGranularity.ASSET:
            return self._assets(request, scope_id=scope_id, graph_enabled=graph_enabled)
        return self._events(request, scope_id=scope_id)

    # ---- 资产 -----------------------------------------------------------

    def _person_assets(
        self, filters: SearchFilters, scope_id: str
    ) -> tuple[tuple[set[str], ...] | None, set[str] | None, tuple[ChannelReport, ...]]:
        """返回每人各自的资产集合、用于 same_asset 的交集，以及通道报告。

        姓名必须解析成已确认实体；同名歧义不偷偷选一个。人物 ID 直接查出现关联，
        未确认 ID 的关联照片保持 candidate 口径，不称作“这个人的照片”。
        """
        reports: list[ChannelReport] = []
        sets: list[set[str]] = []
        for name in filters.person_names:
            try:
                profile = self._people.lookup(name, scope_id)
            except AmbiguousPersonName:
                reports.append(
                    ChannelReport("person", ChannelStatus.ERROR, reason=f"ambiguous_person:{name}")
                )
                return None, set(), tuple(reports)
            if profile is None or not profile.confirmed:
                reports.append(
                    ChannelReport("person", ChannelStatus.ERROR, reason=f"unresolved_person:{name}")
                )
                return None, set(), tuple(reports)
            sets.append(set(self._people.asset_ids(profile)))
        for person_id in filters.person_ids:
            sets.append(set(self._faces.asset_ids_for_person(person_id, scope_id=scope_id)))
        if not sets:
            return None, None, tuple(reports)
        intersection = set(sets[0])
        for item in sets[1:]:
            intersection &= item
        reports.append(
            ChannelReport("person", ChannelStatus.OK, candidate_count=len(intersection))
        )
        return tuple(sets), intersection, tuple(reports)

    def _assets(
        self, request: SearchRequest, *, scope_id: str, graph_enabled: bool
    ) -> SearchResult:
        _sets, linked, person_reports = self._person_assets(request.filters, scope_id)
        if linked is not None and not linked:
            return SearchResult(
                request=request,
                hits=(),
                channels=person_reports,
                candidate_count=0,
                coverage={"complete": False, "reason": "person_condition_unresolved_or_empty"},
            )
        bounds = None
        if request.filters.time:
            bounds = parse_time_expression(request.filters.time)
        conditions: list[Condition] = []
        if bounds is not None:
            conditions.append(
                Condition(
                    "time",
                    request.filters.time,
                    key="time",
                    strictness=Strictness.HARD if request.filters.time_strict else Strictness.SEMANTIC,
                )
            )
        if request.filters.place:
            conditions.append(
                Condition(
                    "place",
                    request.filters.place,
                    key="place",
                    strictness=Strictness.HARD if request.filters.place_strict else Strictness.SEMANTIC,
                )
            )
        media = _media_types(request.filters.media_types) or (MediaType.IMAGE,)
        if request.match is MatchMode.EXACT:
            return self._exact_assets(
                request, scope_id=scope_id, linked=linked, media=media, person_reports=person_reports
            )
        result = self._retrieval.execute(
            EvidenceRequest(
                text=request.query.strip()
                or request.filters.place
                or request.filters.scene
                or request.filters.time,
                scope_id=scope_id or None,
                limit=max(1, request.limit) * 4,
                graph_enabled=graph_enabled,
                media_types=media,
                time_bounds=bounds,
                place=request.filters.place,
                linked_person_assets=tuple(sorted(linked)) if linked is not None else None,
                conditions=tuple(conditions),
            )
        )
        channels = tuple(
            ChannelReport(
                trace.channel,
                _STATUS.get(str(trace.status), ChannelStatus.ERROR),
                candidate_count=trace.candidate_count,
                backend=trace.backend,
                reason=trace.reason,
            )
            for trace in result.channel_trace
        ) + person_reports
        offset = self._offset(request)
        hits: list[SearchHit] = []
        for candidate in result.hits[offset : offset + request.limit]:
            view = self._views.asset(candidate.asset_id, scope_id=scope_id)
            if view is None:
                continue
            content = {
                "file_name": view.file_name,
                "media_type": view.media_type,
                "captured_at": _iso(view.captured_at),
                "captured_location": view.captured_location,
                "observation_revision": view.ref.observation_revision,
                "short_caption": view.selected.short_caption if view.selected else "",
                "detail_caption": view.selected.detail_caption if view.selected else "",
                "caption": view.selected.caption if view.selected else "",
                "ocr_text": view.selected.ocr_text if view.selected else "",
                "tags": list(view.selected.tags) if view.selected else [],
                "entities": [item.name for item in view.selected.entities] if view.selected else [],
                "place": self._place_text(view),
                "people": [
                    {
                        "person_id": item.person_id,
                        "label": item.label,
                        "name": item.name,
                        "identity_state": item.identity_state,
                        "description": item.description,
                    }
                    for item in view.occurrences
                ],
                "stale_reason": view.stale_reason,
            }
            hits.append(
                SearchHit(
                    ref=view.ref,
                    score=float(candidate.score),
                    channels=dict(candidate.channels),
                    evidence_refs=(), 
                    content=content,
                    related=view.event_refs,
                )
            )
        returned = len(hits)
        exhausted = offset + returned >= len(result.hits)
        continuation = (
            {}
            if exhausted
            else {"offset": offset + returned, "candidate_pool": len(result.hits)}
        )
        return SearchResult(
            request=request,
            hits=tuple(hits),
            channels=channels,
            candidate_count=len(result.hits),
            returned=returned,
            has_more=bool(continuation),
            continuation=continuation,
            coverage={
                "complete": all(item.status is ChannelStatus.OK for item in channels),
                "excluded_count": result.excluded_count,
                "backend": result.backend,
                "degraded_reason": result.degraded_reason,
                "cacheable": self._versions.cacheable(scope_id),
                "candidate_pool_exhausted": exhausted,
            },
        )

    def _exact_assets(
        self,
        request: SearchRequest,
        *,
        scope_id: str,
        linked: set[str] | None,
        media: tuple[MediaType, ...],
        person_reports: tuple[ChannelReport, ...],
    ) -> SearchResult:
        whole = request.query.strip()
        found = self._lexical.exact_assets(whole, scope_id=scope_id or None)
        if linked is not None:
            found = found & linked
        asset_ids = sorted(found)
        offset = self._offset(request)
        window = asset_ids[offset : offset + request.limit]
        hits: list[SearchHit] = []
        for asset_id in window:
            view = self._views.asset(asset_id, scope_id=scope_id)
            if view is None or MediaType(view.media_type) not in media:
                continue
            hits.append(
                SearchHit(
                    ref=view.ref,
                    score=1.0,
                    channels={"exact": 1},
                    matched_fields=("capture_text",),
                    content={
                        "file_name": view.file_name,
                        "media_type": view.media_type,
                        "captured_at": _iso(view.captured_at),
                        "short_caption": view.selected.short_caption if view.selected else "",
                        "detail_caption": view.selected.detail_caption if view.selected else "",
                        "ocr_text": view.selected.ocr_text if view.selected else "",
                        "place": self._place_text(view),
                        "stale_reason": view.stale_reason,
                    },
                    related=view.event_refs,
                )
            )
        exhausted = offset + len(hits) >= len(asset_ids)
        return SearchResult(
            request=request,
            hits=tuple(hits),
            channels=(ChannelReport("exact", ChannelStatus.OK, candidate_count=len(asset_ids)),)
            + person_reports,
            candidate_count=len(asset_ids),
            returned=len(hits),
            has_more=not exhausted,
            continuation={} if exhausted else {"offset": offset + len(hits)},
            coverage={"complete": True, "match": "exact"},
        )

    # ---- 事件 -----------------------------------------------------------

    def _events(self, request: SearchRequest, *, scope_id: str) -> SearchResult:
        person_sets, linked, person_reports = self._person_assets(request.filters, scope_id)
        if linked is not None and not linked:
            return SearchResult(
                request=request,
                hits=(),
                channels=person_reports,
                coverage={"complete": False, "reason": "person_condition_unresolved_or_empty"},
            )
        detail_ranks = self._member_detail_ranks(request.query, scope_id, request.limit)
        results = self._event_search.execute(
            query=request.query,
            scope_id=scope_id,
            limit=max(request.limit * 4, 20),
            member_detail_ranks=detail_ranks,
        )
        vector_status = _STATUS.get(
            str(getattr(self._event_search, "last_vector_status", "not_configured")),
            ChannelStatus.NOT_RUN,
        )
        channels: list[ChannelReport] = [
            ChannelReport("event_fts", ChannelStatus.OK),
            ChannelReport(
                "event_vector",
                vector_status,
                reason=str(getattr(self._event_search, "last_vector_reason", "")),
            ),
            ChannelReport(
                "member_detail",
                ChannelStatus.OK if request.query.strip() else ChannelStatus.NOT_RUN,
                candidate_count=len(detail_ranks),
            ),
        ] + list(person_reports)
        bounds = parse_time_expression(request.filters.time) if request.filters.time else None
        offset = self._offset(request)
        hits: list[SearchHit] = []
        for result in results:
            view = self._views.event(result.event_id, scope_id=scope_id)
            if view is None:
                continue
            if not self._event_passes(
                view, request, person_sets=person_sets, linked=linked, bounds=bounds
            ):
                continue
            content = {
                "title": view.title,
                "event_type": view.event_type,
                "summary": view.summary,
                "short_summary": view.short_summary,
                "summary_state": view.summary_state,
                "summary_source": view.summary_source,
                "stale_reason": view.stale_reason,
                "content_items": [
                    {"text": item.text, "asset_id": item.asset_id, "observation_id": item.observation_id}
                    for item in view.content_items
                ],
                "members": [
                    {
                        "asset_id": member.ref.object_id,
                        "observation_id": member.ref.observation_id,
                        "media_type": member.media_type,
                        "captured_at": _iso(member.captured_at),
                        "text": member.text,
                    }
                    for member in view.members
                ],
                "people": [
                    {
                        "person_id": person.person_id,
                        "label": person.label,
                        "name": person.name,
                        "identity_states": list(person.identity_states),
                        "pending": person.pending,
                    }
                    for person in view.people
                ],
                "time": {
                    "capture_start": _iso(view.time.capture_start),
                    "capture_end": _iso(view.time.capture_end),
                    "precision": view.time.precision,
                    "display_time": view.time.display_time,
                },
                "place": {
                    "display_place": view.place.display_place,
                    "physical_locations": list(view.place.physical_locations),
                    "scene": list(view.place.scene),
                    "conflict": view.place.conflict,
                },
                "coverage": {
                    "included_members": view.coverage.included_members,
                    "excluded_members": view.coverage.excluded_members,
                },
            }
            hits.append(
                SearchHit(
                    ref=view.ref,
                    score=float(result.score),
                    channels={name: 1 for name in result.channels},
                    matched_fields=result.matched_fields,
                    evidence_refs=result.evidence_refs,
                    content=content,
                    related=tuple(member.ref for member in view.members),
                )
            )
        window = hits[offset : offset + request.limit]
        exhausted = offset + len(window) >= len(hits)
        return SearchResult(
            request=request,
            hits=tuple(window),
            channels=tuple(channels),
            candidate_count=len(hits),
            returned=len(window),
            has_more=not exhausted,
            continuation={} if exhausted else {"offset": offset + len(window)},
            coverage={
                "complete": all(
                    item.status in {ChannelStatus.OK, ChannelStatus.NOT_RUN} for item in channels
                ),
                "cacheable": self._versions.cacheable(scope_id),
                "candidate_pool_exhausted": exhausted,
            },
        )

    def _member_detail_ranks(self, query: str, scope_id: str, limit: int) -> dict[str, int]:
        text = query.strip()
        if not text:
            return {}
        asset_hits = self._lexical.search_fts(text, scope_id=scope_id or None, limit=max(limit * 4, 20))
        ranks: dict[str, int] = {}
        for rank, (asset_id, _count) in enumerate(asset_hits, start=1):
            observations = self._observations.list_by_asset(asset_id)
            if not observations:
                continue
            mapping = self._event_repository.events_for_observations(
                [item.id for item in observations]
            )
            for event_ids in mapping.values():
                for event_id in event_ids:
                    ranks.setdefault(event_id, rank)
        return ranks

    def _event_passes(
        self,
        view,
        request: SearchRequest,
        *,
        person_sets: tuple[set[str], ...] | None,
        linked: set[str] | None,
        bounds: tuple[datetime, datetime] | None,
    ) -> bool:
        member_assets = {member.ref.object_id for member in view.members}
        if person_sets:
            if request.condition_scope is ConditionScope.EVENT_MEMBERS:
                # 每个人各自要有成员支持，允许分布在不同成员上。
                if any(not (member_assets & item) for item in person_sets):
                    return False
            elif linked is not None and not (member_assets & linked):
                return False
        if bounds is not None:
            dated = [member.captured_at for member in view.members if member.captured_at is not None]
            if request.filters.time_strict and not any(
                within_time_bounds(bounds, value) for value in dated
            ):
                return False
        if request.filters.place and request.filters.place_strict:
            haystack = " ".join(
                [view.place.display_place, *view.place.physical_locations, *view.place.scene]
            ).casefold()
            if request.filters.place.casefold() not in haystack:
                return False
        return True

    @staticmethod
    def _place_text(view) -> str:
        if view.place is None:
            return ""
        parts = [
            view.place.admin.district or view.place.admin.city or view.place.admin.province,
            view.place.nearest.township or view.place.nearest.locality,
        ]
        return " · ".join(dict.fromkeys(item for item in parts if item))

    @staticmethod
    def _offset(request: SearchRequest) -> int:
        try:
            return max(0, int(str(request.continuation or "0")))
        except ValueError:
            return 0
