"""统一记忆搜索编排：一个入口，本轮实现图片事件/资产。

顺序是这份实现的核心：

1. ``MemoryQueryCompiler`` 先把请求编译成**可执行资格**（时间边界、媒体边界、人物、
   时地硬条件）与 ``unsupported`` / ``invalid``；
2. 资格传给各通道，在取 top-k **之前**生效；
3. 读出时再用当前读取视图复核，防止派生索引落后；
4. query 为空的纯条件请求走确定性枚举，零 embedding 调用；
5. ``match=exact`` 是规范化字面子串，事件 exact 不跑语义向量。

不调用视觉模型做隐式复核；原图查看只属于显式 inspect_asset。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from sentrix.application.memories.read_memory_view import EventReadView, ReadMemoryViews
from sentrix.application.memories.search_events import SearchEventDocuments
from sentrix.application.retrieval.compile_memory_query import (
    CompiledQuery,
    MemoryQueryCompiler,
)
from sentrix.application.retrieval.retrieve_evidence import EvidenceRequest, RetrieveEvidence
from sentrix.application.retrieval.search_video_memories import (
    SearchVideoMemories,
    VideoCandidate,
)
from sentrix.domain.media.capture_time import within_time_bounds
from sentrix.domain.media.memory_refs import (
    IMAGE_ASSET,
    TEXT_ASSET,
    VIDEO_ASSET,
    VIDEO_KEYFRAME,
    MemoryObjectRef,
    ObjectKind,
)
from sentrix.domain.media.models import MediaType, Observation
from sentrix.domain.media.ports import AssetRepository, ObservationRepository
from sentrix.domain.memories.events import EventDocument
from sentrix.domain.memories.ports import EventRepository
from sentrix.domain.places.matching import place_admin_matches
from sentrix.domain.retrieval.fusion import DEFAULT_CHANNEL_WEIGHTS, fuse
from sentrix.domain.retrieval.lexical import normalize_text
from sentrix.domain.retrieval.memory_search import (
    MAX_LIMIT,
    RANKING_PROTOCOL_VERSION,
    ChannelReport,
    ChannelStatus,
    ConditionScope,
    RankingDetail,
    SearchGranularity,
    SearchHit,
    SearchRequest,
    SearchResult,
    decode_continuation,
    encode_continuation,
)
from sentrix.domain.retrieval.models import CandidateHit
from sentrix.domain.retrieval.ports import LexicalSearch
from sentrix.infrastructure.persistence.repositories.scope_versions import (
    SqliteScopeVersions,
    query_embedding_turn,
)

_STATUS = {
    "ok": ChannelStatus.OK,
    "degraded": ChannelStatus.DEGRADED,
    "error": ChannelStatus.ERROR,
    "not_run": ChannelStatus.NOT_RUN,
}


def _iso(value) -> str:
    return value.isoformat() if value is not None else ""


def _fragment(value: str, needle: str, width: int = 80) -> str:
    text = str(value or "")
    position = normalize_text(text).find(normalize_text(needle))
    if position < 0:
        return text[:width]
    start = max(0, position - width // 3)
    end = min(len(text), position + len(needle) + width // 3)
    return text[start:end]


class SearchMemories:
    def __init__(
        self,
        *,
        retrieval: RetrieveEvidence,
        lexical: LexicalSearch,
        observations: ObservationRepository,
        events: EventRepository,
        event_search: SearchEventDocuments,
        views: ReadMemoryViews,
        versions: SqliteScopeVersions,
        compiler: MemoryQueryCompiler,
        assets: AssetRepository,
        video: SearchVideoMemories | None = None,
    ) -> None:
        self._retrieval = retrieval
        self._lexical = lexical
        self._observations = observations
        self._event_repository = events
        self._event_search = event_search
        self._views = views
        self._versions = versions
        self._compiler = compiler
        self._assets = assets
        self._video = video

    def execute(
        self, request: SearchRequest, *, scope_id: str, graph_enabled: bool = False
    ) -> SearchResult:
        with query_embedding_turn():
            return self._execute(request, scope_id=scope_id, graph_enabled=graph_enabled)

    def _execute(
        self, request: SearchRequest, *, scope_id: str, graph_enabled: bool = False
    ) -> SearchResult:
        compiled = self._compiler.compile(request, scope_id=scope_id)
        if compiled.unsupported:
            return SearchResult(
                request=request,
                hits=(),
                channels=(
                    ChannelReport(
                        "capability",
                        ChannelStatus.UNSUPPORTED,
                        reason=",".join(compiled.unsupported),
                    ),
                ),
                unsupported=compiled.unsupported,
                coverage={
                    "execution_complete": False,
                    "invalid_request": True,
                    "applied_filters": list(compiled.applied_filters),
                },
            )
        if compiled.invalid_reason:
            return SearchResult(
                request=request,
                hits=(),
                channels=(
                    ChannelReport("capability", ChannelStatus.ERROR, reason=compiled.invalid_reason),
                ),
                coverage={
                    "execution_complete": False,
                    "invalid_request": True,
                    "invalid_reason": compiled.invalid_reason,
                    "applied_filters": list(compiled.applied_filters),
                },
            )
        if request.granularity is SearchGranularity.ASSET:
            if compiled.exactly and compiled.has_content:
                return self._exact_assets(compiled, scope_id=scope_id)
            if not compiled.has_content:
                return self._condition_assets(compiled, scope_id=scope_id)
            return self._semantic_assets(compiled, scope_id=scope_id, graph_enabled=graph_enabled)
        if compiled.exactly and compiled.has_content:
            return self._exact_events(compiled, scope_id=scope_id)
        if not compiled.has_content:
            return self._condition_events(compiled, scope_id=scope_id)
        return self._semantic_events(compiled, scope_id=scope_id)

    # ---- 公共 -------------------------------------------------------------

    def _generations(self, scope_id: str) -> tuple[int | None, int | None]:
        try:
            version = self._versions.get(scope_id)
        except Exception:  # noqa: BLE001 - 读代际失败不阻断检索；令牌少一层绑定
            return None, None
        generations = dict(getattr(version, "index_generations", {}) or {})
        return (
            int(getattr(version, "content_generation", 0) or 0),
            int(generations.get("memory_source_search", 0) or 0),
        )

    def _offset(self, compiled: CompiledQuery, scope_id: str) -> tuple[int, int | None]:
        content_generation, index_generation = self._generations(scope_id)
        return decode_continuation(
            compiled.request.continuation,
            query_hash=compiled.request.query_hash(),
            scope_id=scope_id,
            granularity=compiled.request.granularity.value,
            modalities=compiled.request.effective_modalities,
            ranking_protocol=RANKING_PROTOCOL_VERSION,
            content_generation=content_generation,
            index_generation=index_generation,
        )

    def _continuation(
        self, compiled: CompiledQuery, offset: int, pool: int, scope_id: str
    ) -> str:
        content_generation, index_generation = self._generations(scope_id)
        return encode_continuation(
            offset=offset,
            query_hash=compiled.request.query_hash(),
            candidate_pool=pool,
            scope_id=scope_id,
            granularity=compiled.request.granularity.value,
            modalities=compiled.request.effective_modalities,
            ranking_protocol=RANKING_PROTOCOL_VERSION,
            content_generation=content_generation,
            index_generation=index_generation,
        )

    def _invalid_continuation(self, compiled: CompiledQuery, error: ValueError) -> SearchResult:
        return SearchResult(
            request=compiled.request,
            hits=(),
            channels=(ChannelReport("pagination", ChannelStatus.ERROR, reason=str(error)),),
            coverage={
                "execution_complete": False,
                "invalid_request": True,
                "invalid_reason": str(error),
            },
        )

    def _base_coverage(self, compiled: CompiledQuery, *, scope_id: str) -> dict[str, object]:
        return {
            "applied_filters": list(compiled.applied_filters),
            "invalid_reason": "",
            "cacheable": self._versions.cacheable(scope_id),
            "eligible_assets": (
                len(compiled.eligible_assets) if compiled.eligible_assets is not None else None
            ),
            "eligible_events": (
                len(compiled.eligible_events) if compiled.eligible_events is not None else None
            ),
            "time_bounds": (
                [_iso(compiled.bounds[0]), _iso(compiled.bounds[1])]
                if compiled.bounds is not None
                else []
            ),
            "time_precision": compiled.time.precision if compiled.time is not None else "",
        }

    # ---- 资产：语义 -------------------------------------------------------

    def _semantic_assets(
        self, compiled: CompiledQuery, *, scope_id: str, graph_enabled: bool
    ) -> SearchResult:
        if MediaType.VIDEO in compiled.media:
            return self._semantic_unified_assets(
                compiled, scope_id=scope_id, graph_enabled=graph_enabled
            )
        try:
            offset, _pool = self._offset(compiled, scope_id)
        except ValueError as error:
            return self._invalid_continuation(compiled, error)
        request = compiled.request
        result = self._retrieval.execute(
            EvidenceRequest(
                text=request.query.strip(),
                scope_id=scope_id or None,
                limit=max(1, request.limit) * 4,
                graph_enabled=graph_enabled,
                # 媒体/时地只作资格，不再作为 metadata 锚点输入（F01）。
                media_types=(),
                time_bounds=None,
                place="",
                eligible_asset_ids=compiled.eligible_assets,
                conditions=(),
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
        )
        allowed: list[SearchHit] = []
        for candidate in result.hits:
            view = self._views.asset(candidate.asset_id, scope_id=scope_id)
            if view is None or not self._asset_passes(compiled, view):
                continue
            allowed.append(
                SearchHit(
                    ref=view.ref,
                    score=float(candidate.score),
                    channels=dict(candidate.channels),
                    evidence_refs=self._asset_evidence(view),
                    content=self._asset_content(view),
                    related=view.event_refs,
                )
            )
        window = allowed[offset : offset + request.limit]
        exhausted = offset + len(window) >= len(allowed)
        coverage = self._base_coverage(compiled, scope_id=scope_id)
        coverage.update(
            {
                "execution_complete": all(
                    item.status in {ChannelStatus.OK, ChannelStatus.NOT_RUN} for item in channels
                ),
                "search_partial": any(
                    item.status in {ChannelStatus.DEGRADED, ChannelStatus.ERROR} for item in channels
                ),
                "candidate_pool_exhausted": exhausted,
                "scope_exhausted": False,
                "no_match": not allowed,
                "backend": result.backend,
                "degraded_reason": result.degraded_reason,
                "excluded_count": result.excluded_count,
            }
        )
        return SearchResult(
            request=request,
            hits=tuple(window),
            channels=channels,
            candidate_count=len(allowed),
            returned=len(window),
            has_more=not exhausted,
            continuation=(
                ""
                if exhausted
                else self._continuation(compiled, offset + len(window), len(allowed), scope_id)
            ),
            coverage=coverage,
        )

    # ---- 资产：纯条件 -----------------------------------------------------

    def _condition_assets(self, compiled: CompiledQuery, *, scope_id: str) -> SearchResult:
        if MediaType.VIDEO in compiled.media:
            return self._condition_unified_assets(compiled, scope_id=scope_id)
        try:
            offset, _pool = self._offset(compiled, scope_id)
        except ValueError as error:
            return self._invalid_continuation(compiled, error)
        candidates = self._compiler.scope_assets(scope_id)
        eligible = compiled.eligible_assets
        ordered: list = []
        for asset in candidates:
            if eligible is not None and asset.id not in eligible:
                continue
            view = self._views.asset(asset.id, scope_id=scope_id)
            if view is None or not self._asset_passes(compiled, view):
                continue
            ordered.append(view)
        ordered.sort(key=lambda view: view.ref.object_id)
        ordered.sort(
            key=lambda view: view.captured_at.isoformat() if view.captured_at else "",
            reverse=True,
        )
        hits = [
            SearchHit(
                ref=view.ref,
                score=1.0,
                channels={"conditions": rank},
                evidence_refs=self._asset_evidence(view),
                content=self._asset_content(view),
                related=view.event_refs,
            )
            for rank, view in enumerate(ordered, start=1)
        ]
        window = hits[offset : offset + compiled.request.limit]
        exhausted = offset + len(window) >= len(hits)
        coverage = self._base_coverage(compiled, scope_id=scope_id)
        coverage.update(
            {
                "execution_complete": True,
                "search_partial": False,
                "candidate_pool_exhausted": exhausted,
                "scope_exhausted": exhausted,
                "no_match": not hits,
                "backend": "deterministic_conditions",
            }
        )
        return SearchResult(
            request=compiled.request,
            hits=tuple(window),
            channels=(
                ChannelReport(
                    "conditions", ChannelStatus.OK, candidate_count=len(hits), backend="sqlite"
                ),
                ChannelReport(
                    "embedding", ChannelStatus.NOT_RUN, reason="pure_condition_query"
                ),
            ),
            candidate_count=len(hits),
            returned=len(window),
            has_more=not exhausted,
            continuation=(
                ""
                if exhausted
                else self._continuation(compiled, offset + len(window), len(hits), scope_id)
            ),
            coverage=coverage,
        )

    # ---- 资产：exact ------------------------------------------------------

    def _exact_assets(self, compiled: CompiledQuery, *, scope_id: str) -> SearchResult:
        if MediaType.VIDEO in compiled.media:
            return self._exact_unified_assets(compiled, scope_id=scope_id)
        try:
            offset, _pool = self._offset(compiled, scope_id)
        except ValueError as error:
            return self._invalid_continuation(compiled, error)
        fetch_limit = max(400, compiled.request.limit * 40)
        rows = self._lexical.search_terms_substring(
            compiled.query,
            scope_id=scope_id or None,
            field_types=compiled.exact_field_types,
            limit=fetch_limit,
            eligible_asset_ids=compiled.eligible_assets,
        )
        truncated = len(rows) >= fetch_limit
        grouped: dict[str, dict[str, set[str]]] = {}
        for asset_id, field_type, value in rows:
            grouped.setdefault(asset_id, {}).setdefault(field_type, set()).add(value)
        ordered = sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0]))
        hits: list[SearchHit] = []
        for asset_id, field_values in ordered:
            view = self._views.asset(asset_id, scope_id=scope_id)
            if view is None or not self._asset_passes(compiled, view):
                continue
            matched = tuple(sorted(field_values))
            fragments = [
                _fragment(value, compiled.query)
                for values in field_values.values()
                for value in sorted(values)[:1]
            ]
            content = self._asset_content(view)
            content["matching_fragments"] = fragments
            hits.append(
                SearchHit(
                    ref=view.ref,
                    score=float(sum(len(values) for values in field_values.values())),
                    channels={"exact": len(hits) + 1},
                    matched_fields=matched,
                    evidence_refs=self._asset_evidence(view),
                    content=content,
                    related=view.event_refs,
                )
            )
        window = hits[offset : offset + compiled.request.limit]
        exhausted = offset + len(window) >= len(hits)
        coverage = self._base_coverage(compiled, scope_id=scope_id)
        coverage.update(
            {
                "execution_complete": not truncated,
                "search_partial": truncated,
                "truncated_reason": "exact_fetch_limit" if truncated else "",
                "candidate_pool_exhausted": exhausted,
                "scope_exhausted": exhausted and not truncated,
                "no_match": not hits,
                "match": "exact",
                "exact_field_types": list(compiled.exact_field_types),
            }
        )
        return SearchResult(
            request=compiled.request,
            hits=tuple(window),
            channels=(
                ChannelReport("exact", ChannelStatus.OK, candidate_count=len(hits), backend="sqlite"),
                ChannelReport(
                    "vector",
                    ChannelStatus.NOT_RUN,
                    reason="exact_never_uses_semantic",
                ),
            ),
            candidate_count=len(hits),
            returned=len(window),
            has_more=not exhausted,
            continuation=(
                ""
                if exhausted
                else self._continuation(compiled, offset + len(window), len(hits), scope_id)
            ),
            coverage=coverage,
        )

    # ---- 事件：语义 -------------------------------------------------------

    def _semantic_events(self, compiled: CompiledQuery, *, scope_id: str) -> SearchResult:
        if MediaType.VIDEO in compiled.media:
            return self._semantic_unified_events(compiled, scope_id=scope_id)
        try:
            offset, _pool = self._offset(compiled, scope_id)
        except ValueError as error:
            return self._invalid_continuation(compiled, error)
        request = compiled.request
        detail_ranks = self._member_detail_ranks(request.query, scope_id, request.limit)
        outcome = self._event_search.search(
            query=request.query,
            scope_id=scope_id,
            limit=max(request.limit * 4, 20),
            member_detail_ranks=detail_ranks,
            eligible_event_ids=compiled.eligible_events,
        )
        hits: list[SearchHit] = []
        for result in outcome.results:
            if not self._is_image_event(result.event_id):
                continue
            view = self._views.event(result.event_id, scope_id=scope_id)
            if view is None or not self._event_passes(compiled, view):
                continue
            matched_conditions = self._event_witness_fields(compiled, result.event_id)
            hits.append(
                SearchHit(
                    ref=view.ref,
                    score=float(result.score),
                    channels=dict(result.rank_by_channel),
                    matched_fields=tuple(
                        dict.fromkeys((*result.matched_fields, *matched_conditions))
                    ),
                    evidence_refs=result.evidence_refs,
                    content=self._event_content(view, result.matched_observation_ids),
                    related=self._event_related(view),
                )
            )
        window = hits[offset : offset + request.limit]
        exhausted = offset + len(window) >= len(hits)
        channels = tuple(
            ChannelReport(
                item.channel,
                _STATUS.get(item.status, ChannelStatus.ERROR),
                candidate_count=item.candidate_count,
                backend=item.backend,
                reason=item.reason,
            )
            for item in outcome.channels
        )
        coverage = self._base_coverage(compiled, scope_id=scope_id)
        coverage.update(dict(outcome.coverage))
        coverage.update(
            {
                "candidate_pool_exhausted": exhausted,
                "no_match": not hits,
                "scope_exhausted": False,
            }
        )
        return SearchResult(
            request=request,
            hits=tuple(window),
            channels=channels,
            candidate_count=len(hits),
            returned=len(window),
            has_more=not exhausted,
            continuation=(
                ""
                if exhausted
                else self._continuation(compiled, offset + len(window), len(hits), scope_id)
            ),
            coverage=coverage,
        )

    # ---- 事件：纯条件 -----------------------------------------------------

    def _condition_events(self, compiled: CompiledQuery, *, scope_id: str) -> SearchResult:
        if MediaType.VIDEO in compiled.media:
            return self._condition_unified_events(compiled, scope_id=scope_id)
        try:
            offset, _pool = self._offset(compiled, scope_id)
        except ValueError as error:
            return self._invalid_continuation(compiled, error)
        views: list[EventReadView] = []
        for document in self._compiler.scope_events(scope_id):
            if not self._is_image_event(document.event_id):
                continue
            if compiled.eligible_events is not None and document.event_id not in compiled.eligible_events:
                continue
            view = self._views.event(document.event_id, scope_id=scope_id)
            if view is None or not self._event_passes(compiled, view):
                continue
            views.append(view)
        views.sort(key=lambda view: view.ref.object_id)
        views.sort(
            key=lambda view: view.time.capture_start.isoformat() if view.time.capture_start else "",
            reverse=True,
        )
        hits = [
            SearchHit(
                ref=view.ref,
                score=1.0,
                channels={"conditions": rank},
                matched_fields=self._event_condition_fields(compiled, view.ref.object_id),
                content=self._event_content(view, ()),
                related=self._event_related(view),
            )
            for rank, view in enumerate(views, start=1)
        ]
        window = hits[offset : offset + compiled.request.limit]
        exhausted = offset + len(window) >= len(hits)
        coverage = self._base_coverage(compiled, scope_id=scope_id)
        coverage.update(
            {
                "execution_complete": True,
                "search_partial": False,
                "candidate_pool_exhausted": exhausted,
                "scope_exhausted": exhausted,
                "no_match": not hits,
                "backend": "deterministic_conditions",
            }
        )
        return SearchResult(
            request=compiled.request,
            hits=tuple(window),
            channels=(
                ChannelReport(
                    "conditions", ChannelStatus.OK, candidate_count=len(hits), backend="sqlite"
                ),
                ChannelReport(
                    "embedding", ChannelStatus.NOT_RUN, reason="pure_condition_query"
                ),
            ),
            candidate_count=len(hits),
            returned=len(window),
            has_more=not exhausted,
            continuation=(
                ""
                if exhausted
                else self._continuation(compiled, offset + len(window), len(hits), scope_id)
            ),
            coverage=coverage,
        )

    # ---- 事件：exact ------------------------------------------------------

    def _exact_events(self, compiled: CompiledQuery, *, scope_id: str) -> SearchResult:
        if MediaType.VIDEO in compiled.media:
            return self._exact_unified_events(compiled, scope_id=scope_id)
        try:
            offset, _pool = self._offset(compiled, scope_id)
        except ValueError as error:
            return self._invalid_continuation(compiled, error)
        needle = normalize_text(compiled.query)
        documents = list(self._compiler.scope_events(scope_id))
        observation_ids = [
            member.observation_id
            for document in documents
            for member in document.members
            if member.observation_id
        ]
        observations = self._observations.get_many(observation_ids) if observation_ids else {}
        hits: list[SearchHit] = []
        for document in documents:
            if not self._is_image_event(document.event_id):
                continue
            if compiled.eligible_events is not None and document.event_id not in compiled.eligible_events:
                continue
            allowed = (
                frozenset(compiled.exact_field_types)
                if (compiled.request.filters.fields or compiled.request.content_sources)
                else None
            )
            fields, fragments = _event_exact_matches(
                document, needle, compiled.request, observations, allowed=allowed
            )
            if not fields:
                continue
            view = self._views.event(document.event_id, scope_id=scope_id)
            if view is None or not self._event_passes(compiled, view):
                continue
            content = self._event_content(view, ())
            content["matching_fragments"] = fragments
            hits.append(
                SearchHit(
                    ref=view.ref,
                    score=float(len(fields)),
                    channels={"exact": len(hits) + 1},
                    matched_fields=fields,
                    content=content,
                    related=self._event_related(view),
                )
            )
        hits.sort(key=lambda hit: (-hit.score, hit.ref.object_id))
        window = hits[offset : offset + compiled.request.limit]
        exhausted = offset + len(window) >= len(hits)
        coverage = self._base_coverage(compiled, scope_id=scope_id)
        coverage.update(
            {
                "execution_complete": True,
                "search_partial": False,
                "candidate_pool_exhausted": exhausted,
                "scope_exhausted": exhausted,
                "no_match": not hits,
                "match": "exact",
                "exact_field_types": list(compiled.exact_field_types),
            }
        )
        return SearchResult(
            request=compiled.request,
            hits=tuple(window),
            channels=(
                ChannelReport("exact", ChannelStatus.OK, candidate_count=len(hits), backend="sqlite"),
                ChannelReport("vector", ChannelStatus.NOT_RUN, reason="exact_never_uses_semantic"),
            ),
            candidate_count=len(hits),
            returned=len(window),
            has_more=not exhausted,
            continuation=(
                ""
                if exhausted
                else self._continuation(compiled, offset + len(window), len(hits), scope_id)
            ),
            coverage=coverage,
        )

    # ---- 统一 image + video -------------------------------------------------

    def _native_asset_eligible(self, compiled: CompiledQuery) -> frozenset[str] | None:
        """选取当前请求涵盖的原图及文档；视频由自己的原生查询读取。"""
        if compiled.eligible_assets is None:
            return None
        ids = sorted(compiled.eligible_assets)
        eligible: set[str] = set()
        for start in range(0, len(ids), 900):
            assets = self._assets.get_many(ids[start : start + 900])
            eligible.update(
                asset_id
                for asset_id, asset in assets.items()
                if asset.media_type in {MediaType.IMAGE, MediaType.TEXT} & set(compiled.media)
                and not asset.parent_asset_id
                and not asset.derived_kind
            )
        return frozenset(eligible)

    def _nonvideo_subresult(
        self, compiled: CompiledQuery, *, scope_id: str, mode: str, event: bool = False
    ) -> list[SearchHit]:
        """资产复用原图和文档检索；事件仅来自图片事件文档。"""
        media = (MediaType.IMAGE,) if event else tuple(
            item for item in compiled.media if item in {MediaType.IMAGE, MediaType.TEXT}
        )
        request = replace(
            compiled.request,
            modalities=tuple(item.value for item in media),
            continuation="",
            limit=MAX_LIMIT,
            filters=replace(compiled.request.filters, media_types=()),
        )
        image_compiled = replace(
            compiled,
            request=request,
            media=media,
            eligible_assets=self._native_asset_eligible(compiled),
            exact_field_types=request.exact_field_types() if mode == "exact" else (),
        )
        if event:
            if mode == "exact":
                result = self._exact_events(image_compiled, scope_id=scope_id)
            elif mode == "condition":
                result = self._condition_events(image_compiled, scope_id=scope_id)
            else:
                result = self._semantic_events(image_compiled, scope_id=scope_id)
        elif mode == "exact":
            result = self._exact_assets(image_compiled, scope_id=scope_id)
        elif mode == "condition":
            result = self._condition_assets(image_compiled, scope_id=scope_id)
        else:
            result = self._semantic_assets(image_compiled, scope_id=scope_id, graph_enabled=False)
        return list(result.hits)

    @staticmethod
    def _rank_details(channels: Mapping[str, int]) -> tuple[RankingDetail, ...]:
        return tuple(
            RankingDetail(
                channel=channel,
                rank=int(rank),
                weight=float(DEFAULT_CHANNEL_WEIGHTS.get(channel, 1.0)),
                contribution=float(DEFAULT_CHANNEL_WEIGHTS.get(channel, 1.0)) / (60 + int(rank)),
            )
            for channel, rank in sorted(channels.items())
            if int(rank) > 0
        )

    @staticmethod
    def _object_dedupe(hits: Sequence[SearchHit]) -> list[SearchHit]:
        unique: list[SearchHit] = []
        seen: set[str] = set()
        for hit in hits:
            key = hit.ref.key()
            if key in seen:
                continue
            seen.add(key)
            unique.append(hit)
        return unique

    def _video_hit(self, candidate: VideoCandidate) -> SearchHit:
        return SearchHit(
            ref=candidate.ref,
            score=float(candidate.score),
            channels=dict(candidate.channels),
            matched_fields=candidate.matched_fields,
            content=dict(candidate.content),
            related=candidate.related,
            match_location=candidate.match_location,
            ranking_details=candidate.ranking_details,
        )

    def _chart_result(
        self,
        compiled: CompiledQuery,
        *,
        scope_id: str,
        offset: int,
        hits: Sequence[SearchHit],
        channels: Sequence[ChannelReport],
        extra_coverage: Mapping[str, object] | None = None,
    ) -> SearchResult:
        request = compiled.request
        unique = [
            hit if hit.ranking_details else replace(hit, ranking_details=self._rank_details(hit.channels))
            for hit in self._object_dedupe(hits)
        ]
        window = unique[offset : offset + request.limit]
        exhausted = offset + len(window) >= len(unique)
        coverage = self._base_coverage(compiled, scope_id=scope_id)
        coverage["execution_complete"] = all(
            item.status is ChannelStatus.OK for item in channels
        )
        coverage["search_partial"] = not coverage["execution_complete"]
        coverage.update(dict(extra_coverage or {}))
        coverage["candidate_pool_exhausted"] = exhausted
        coverage["no_match"] = not unique
        return SearchResult(
            request=request,
            hits=tuple(window),
            channels=tuple(channels),
            candidate_count=len(unique),
            returned=len(window),
            has_more=not exhausted,
            continuation=(
                ""
                if exhausted
                else self._continuation(compiled, offset + len(window), len(unique), scope_id)
            ),
            coverage=coverage,
        )

    def _semantic_unified_assets(
        self, compiled: CompiledQuery, *, scope_id: str, graph_enabled: bool
    ) -> SearchResult:
        try:
            offset, _pool = self._offset(compiled, scope_id)
        except ValueError as error:
            return self._invalid_continuation(compiled, error)
        request = compiled.request
        media = set(compiled.media)
        channel_hits: dict[str, list[CandidateHit]] = {}
        native_hits: dict[str, SearchHit] = {}
        video_hits: dict[str, VideoCandidate] = {}
        reports: list[ChannelReport] = []
        if media.intersection({MediaType.IMAGE, MediaType.TEXT}):
            result = self._retrieval.execute(
                EvidenceRequest(
                    text=request.query.strip(),
                    scope_id=scope_id or None,
                    limit=max(1, request.limit) * 4,
                    graph_enabled=graph_enabled,
                    media_types=(),
                    time_bounds=None,
                    place="",
                    eligible_asset_ids=self._native_asset_eligible(compiled),
                    conditions=(),
                )
            )
            reports.extend(
                ChannelReport(
                    trace.channel,
                    _STATUS.get(str(trace.status), ChannelStatus.ERROR),
                    candidate_count=trace.candidate_count,
                    backend=trace.backend,
                    reason=trace.reason,
                )
                for trace in result.channel_trace
            )
            for candidate in result.hits:
                view = self._views.asset(candidate.asset_id, scope_id=scope_id)
                if view is None or not self._asset_passes(compiled, view):
                    continue
                if view.ref.resolved_source_kind not in {IMAGE_ASSET, TEXT_ASSET}:
                    continue
                native_hits[candidate.asset_id] = SearchHit(
                    ref=view.ref,
                    score=float(candidate.score),
                    channels=dict(candidate.channels),
                    evidence_refs=self._asset_evidence(view),
                    content=self._asset_content(view),
                    related=view.event_refs,
                )
                for channel, rank in candidate.channels.items():
                    channel_hits.setdefault(channel, []).append(
                        CandidateHit(
                            candidate.asset_id,
                            channel,
                            int(rank),
                            float(candidate.raw_scores.get(channel, 0.0)),
                        )
                    )
        if MediaType.VIDEO in media and self._video is not None:
            video_result = self._video.asset_hits(
                compiled, scope_id=scope_id, limit=max(1, request.limit) * 4
            )
            reports.extend(video_result.channels)
            for candidate in video_result.hits:
                video_hits[candidate.ref.object_id] = candidate
                for channel, rank in candidate.channels.items():
                    channel_hits.setdefault(channel, []).append(
                        CandidateHit(candidate.ref.object_id, channel, int(rank), 0.0, score_kind="rank")
                    )
        if not channel_hits:
            return self._chart_result(
                compiled,
                scope_id=scope_id,
                offset=offset,
                hits=(),
                channels=reports
                or (ChannelReport("capability", ChannelStatus.NOT_RUN, reason="no_channels"),),
                extra_coverage={"search_partial": True},
            )
        fused = fuse(
            channel_hits,
            channel_weights={**DEFAULT_CHANNEL_WEIGHTS, "graph": 0.5},
        )
        ordered: list[SearchHit] = []
        for candidate in fused:
            if candidate.asset_id in video_hits:
                video = video_hits[candidate.asset_id]
                ordered.append(
                    SearchHit(
                        ref=video.ref,
                        score=float(candidate.score),
                        channels=dict(candidate.channels),
                        matched_fields=video.matched_fields,
                        content=dict(video.content),
                        related=video.related,
                        match_location=video.match_location,
                        ranking_details=self._rank_details(candidate.channels),
                    )
                )
            elif candidate.asset_id in native_hits:
                base = native_hits[candidate.asset_id]
                ordered.append(
                    replace(
                        base,
                        score=float(candidate.score),
                        channels=dict(candidate.channels),
                        ranking_details=self._rank_details(candidate.channels),
                    )
                )
        return self._chart_result(
            compiled,
            scope_id=scope_id,
            offset=offset,
            hits=ordered,
            channels=reports,
            extra_coverage={"search_partial": any(
                item.status in {ChannelStatus.DEGRADED, ChannelStatus.ERROR} for item in reports
            )},
        )

    def _semantic_unified_events(
        self, compiled: CompiledQuery, *, scope_id: str
    ) -> SearchResult:
        try:
            offset, _pool = self._offset(compiled, scope_id)
        except ValueError as error:
            return self._invalid_continuation(compiled, error)
        request = compiled.request
        media = set(compiled.media)
        channel_hits: dict[str, list[CandidateHit]] = {}
        image_hits: dict[str, SearchHit] = {}
        video_hits: dict[str, VideoCandidate] = {}
        reports: list[ChannelReport] = []
        if MediaType.IMAGE in media:
            detail_ranks = self._member_detail_ranks(request.query, scope_id, request.limit)
            outcome = self._event_search.search(
                query=request.query,
                scope_id=scope_id,
                limit=max(request.limit * 4, 20),
                member_detail_ranks=detail_ranks,
                eligible_event_ids=compiled.eligible_events,
                modalities=frozenset({"image"}),
            )
            reports.extend(
                ChannelReport(
                    item.channel,
                    _STATUS.get(item.status, ChannelStatus.ERROR),
                    candidate_count=item.candidate_count,
                    backend=item.backend,
                    reason=item.reason,
                )
                for item in outcome.channels
            )
            for result in outcome.results:
                if not self._is_image_event(result.event_id):
                    continue
                view = self._views.event(result.event_id, scope_id=scope_id)
                if view is None or not self._event_passes(compiled, view):
                    continue
                image_hits[result.event_id] = SearchHit(
                    ref=view.ref,
                    score=float(result.score),
                    channels=dict(result.rank_by_channel),
                    matched_fields=tuple(
                        dict.fromkeys(
                            (*result.matched_fields, *self._event_witness_fields(compiled, result.event_id))
                        )
                    ),
                    evidence_refs=result.evidence_refs,
                    content=self._event_content(view, result.matched_observation_ids),
                    related=self._event_related(view),
                )
                for channel, rank in result.rank_by_channel.items():
                    channel_hits.setdefault(channel, []).append(
                        CandidateHit(result.event_id, channel, int(rank), 0.0, score_kind="rank")
                    )
        if MediaType.VIDEO in media and self._video is not None:
            video_result = self._video.event_hits(
                compiled, scope_id=scope_id, limit=max(request.limit * 4, 20)
            )
            reports.extend(video_result.channels)
            for candidate in video_result.hits:
                video_hits[candidate.ref.object_id] = candidate
                for channel, rank in candidate.channels.items():
                    channel_hits.setdefault(channel, []).append(
                        CandidateHit(candidate.ref.object_id, channel, int(rank), 0.0, score_kind="rank")
                    )
        if not channel_hits:
            return self._chart_result(
                compiled,
                scope_id=scope_id,
                offset=offset,
                hits=(),
                channels=reports
                or (ChannelReport("capability", ChannelStatus.NOT_RUN, reason="no_channels"),),
                extra_coverage={"search_partial": True},
            )
        fused = fuse(channel_hits)
        ordered: list[SearchHit] = []
        for candidate in fused:
            if candidate.asset_id in video_hits:
                video = video_hits[candidate.asset_id]
                ordered.append(
                    SearchHit(
                        ref=video.ref,
                        score=float(candidate.score),
                        channels=dict(candidate.channels),
                        matched_fields=video.matched_fields,
                        content=dict(video.content),
                        related=video.related,
                        match_location=video.match_location,
                        ranking_details=self._rank_details(candidate.channels),
                    )
                )
            elif candidate.asset_id in image_hits:
                base = image_hits[candidate.asset_id]
                ordered.append(
                    replace(
                        base,
                        score=float(candidate.score),
                        channels=dict(candidate.channels),
                        ranking_details=self._rank_details(candidate.channels),
                    )
                )
        return self._chart_result(
            compiled,
            scope_id=scope_id,
            offset=offset,
            hits=ordered,
            channels=reports,
            extra_coverage={"search_partial": any(
                item.status in {ChannelStatus.DEGRADED, ChannelStatus.ERROR} for item in reports
            )},
        )

    def _merge_video_fixed(
        self,
        compiled: CompiledQuery,
        *,
        scope_id: str,
        mode: str,
        event: bool,
    ) -> SearchResult:
        try:
            offset, _pool = self._offset(compiled, scope_id)
        except ValueError as error:
            return self._invalid_continuation(compiled, error)
        media = set(compiled.media)
        hits: list[SearchHit] = []
        reports: list[ChannelReport] = []
        if MediaType.IMAGE in media or (not event and MediaType.TEXT in media):
            hits.extend(
                self._nonvideo_subresult(compiled, scope_id=scope_id, mode=mode, event=event)
            )
        if MediaType.VIDEO in media and self._video is not None:
            if event and mode == "exact":
                outcome = self._video.exact_event_hits(compiled, scope_id=scope_id, limit=MAX_LIMIT)
            elif event:
                outcome = self._video.condition_event_hits(compiled, scope_id=scope_id, limit=MAX_LIMIT)
            elif mode == "exact":
                outcome = self._video.exact_asset_hits(compiled, scope_id=scope_id, limit=MAX_LIMIT)
            else:
                outcome = self._video.condition_asset_hits(compiled, scope_id=scope_id, limit=MAX_LIMIT)
            reports.extend(outcome.channels)
            hits.extend(self._video_hit(item) for item in outcome.hits)
        hits.sort(key=lambda item: (-item.score, item.ref.object_id))
        return self._chart_result(
            compiled,
            scope_id=scope_id,
            offset=offset,
            hits=hits,
            channels=reports
            or (ChannelReport("conditions", ChannelStatus.OK, candidate_count=len(hits), backend="mixed"),),
        )

    def _exact_unified_assets(self, compiled: CompiledQuery, *, scope_id: str) -> SearchResult:
        return self._merge_video_fixed(compiled, scope_id=scope_id, mode="exact", event=False)

    def _condition_unified_assets(self, compiled: CompiledQuery, *, scope_id: str) -> SearchResult:
        return self._merge_video_fixed(compiled, scope_id=scope_id, mode="condition", event=False)

    def _exact_unified_events(self, compiled: CompiledQuery, *, scope_id: str) -> SearchResult:
        return self._merge_video_fixed(compiled, scope_id=scope_id, mode="exact", event=True)

    def _condition_unified_events(self, compiled: CompiledQuery, *, scope_id: str) -> SearchResult:
        return self._merge_video_fixed(compiled, scope_id=scope_id, mode="condition", event=True)

    # ---- 判定辅助 ---------------------------------------------------------

    def _is_image_event(self, event_id: str) -> bool:
        """图片事件路径只能返回非 ``video_scene`` 事件。

        视频场景也会发布事件文档，但它必须由 group/scene 的视频读取链路交付；
        让它进入图片事件榜会用占位场景摘要冒充事件正文，并让附件 source_kind 变成
        ``image_event_document``。
        """
        if self._event_repository is None:
            return True
        record = self._event_repository.get(event_id)
        return record is None or record.source_type != "video_scene"

    def _asset_passes(self, compiled: CompiledQuery, view) -> bool:
        request = compiled.request
        try:
            media = MediaType(view.media_type)
        except ValueError:
            return False
        if media not in compiled.media:
            return False
        # 来源隔离：image 指原始图片来源，不含派生视频帧；video 才允许视频根与关键帧。
        source_kind = view.ref.resolved_source_kind
        if source_kind == VIDEO_KEYFRAME and MediaType.VIDEO not in compiled.media:
            return False
        if source_kind == VIDEO_ASSET and MediaType.VIDEO not in compiled.media:
            return False
        if compiled.eligible_assets is not None and view.ref.object_id not in compiled.eligible_assets:
            return False
        if compiled.bounds is not None and request.filters.time_strict:
            captured = view.captured_at
            if captured is None and view.selected is not None:
                captured = view.selected.captured_at
            if within_time_bounds(compiled.bounds, captured) is not True:
                return False
        if request.filters.place and request.filters.place_strict:
            if view.place is None or not place_admin_matches(
                request.filters.place, view.place, self._compiler_aliases
            ):
                return False
        if compiled.scene and not _asset_scene_matches(compiled.scene, view):
            return False
        return True

    @property
    def _compiler_aliases(self):
        return self._compiler.aliases

    def _event_passes(self, compiled: CompiledQuery, view: EventReadView) -> bool:
        request = compiled.request
        if compiled.eligible_events is not None and view.ref.object_id not in compiled.eligible_events:
            return False
        if view.members and not any(
            _media_ok(member.media_type, compiled.media) for member in view.members
        ):
            return False
        if request.filters.time_role == "occurrence":
            occurrence = view.time.occurrence_time
            if occurrence is None:
                return False
            if compiled.bounds is not None and within_time_bounds(compiled.bounds, occurrence) is not True:
                return False
            return True
        if compiled.bounds is not None:
            bounds = compiled.bounds
            dated = [member.captured_at for member in view.members if member.captured_at is not None]
            if dated:
                if not any(within_time_bounds(bounds, value) is True for value in dated):
                    return False
            elif not request.filters.time_strict:
                pass
            elif view.stale_reason or view.time.capture_start is None:
                return False
            else:
                start = view.time.capture_start
                end = view.time.capture_end or start
                if (start.utcoffset() is None) != (bounds[0].utcoffset() is None):
                    return False
                if (
                    within_time_bounds(bounds, start) is not True
                    and within_time_bounds(bounds, end) is not True
                    and not (start < bounds[1] and end >= bounds[0])
                ):
                    return False
        if request.filters.place:
            values = [normalize_text(view.place.admin_district)]
            values.extend(normalize_text(item) for item in view.place.physical_locations)
            wanted = normalize_text(request.filters.place)
            if not any(wanted and wanted in value for value in values):
                if request.filters.place_strict:
                    return False
        if compiled.scene:
            values = [normalize_text(item) for item in view.place.scene]
            if not any(compiled.scene and normalize_text(compiled.scene) in value for value in values):
                return False
        if compiled.person_sets:
            if request.condition_scope is ConditionScope.EVENT_MEMBERS:
                for person_set in compiled.person_sets:
                    if not any(member.ref.object_id in person_set for member in view.members):
                        return False
            else:
                member_conditions = compiled.bounds is not None or bool(request.filters.place)
                if member_conditions:
                    if not any(
                        _view_member_supports_all(compiled, view, member) for member in view.members
                    ):
                        return False
                elif not any(
                    all(member.ref.object_id in item for item in compiled.person_sets)
                    for member in view.members
                ):
                    return False
        return True

    def _event_witness_fields(self, compiled: CompiledQuery, event_id: str) -> tuple[str, ...]:
        rows = compiled.event_witnesses.get(event_id, ())
        fields: list[str] = []
        if rows and compiled.bounds is not None:
            fields.append("time")
        if rows and compiled.request.filters.place:
            fields.append("place")
        if compiled.person_sets:
            fields.append("person")
        if compiled.scene:
            fields.append("scene")
        return tuple(fields)

    def _event_condition_fields(self, compiled: CompiledQuery, event_id: str) -> tuple[str, ...]:
        return self._event_witness_fields(compiled, event_id)

    def _member_detail_ranks(self, query: str, scope_id: str, limit: int) -> dict[str, int]:
        text = query.strip()
        if not text:
            return {}
        asset_hits = self._lexical.search_fts(
            text, scope_id=scope_id or None, limit=max(limit * 4, 20)
        )
        ranks: dict[str, int] = {}
        for rank, (asset_id, _count) in enumerate(asset_hits, start=1):
            observations = self._observations.list_by_asset(asset_id)
            effective = _effective_observations(observations)
            if not effective:
                continue
            mapping = self._event_repository.events_for_observations([item.id for item in effective])
            for event_ids in mapping.values():
                for event_id in event_ids:
                    if not self._is_image_event(event_id):
                        continue
                    ranks.setdefault(event_id, rank)
        return ranks

    # ---- 内容投影 ---------------------------------------------------------

    @staticmethod
    def _asset_evidence(view) -> tuple[str, ...]:
        selected = view.selected
        if selected is None:
            return ()
        return (f"observation:{selected.id}@{selected.revision}",)

    @staticmethod
    def _asset_content(view) -> dict[str, object]:
        selected = view.selected
        if view.media_type == "text":
            text = selected.source_text if selected else ""
            return {
                "file_name": view.file_name,
                "media_type": "text",
                "document_type": view.source_metadata.document_type or "document",
                "external_source_id": view.external_source_id,
                "title": view.source_metadata.title,
                "summary": view.source_metadata.summary,
                "captured_at": _iso(view.captured_at),
                "text": text[:300],
                "total_chars": len(text),
                "preview": True,
                "stale_reason": view.stale_reason,
            }
        return {
            "file_name": view.file_name,
            "media_type": view.media_type,
            "captured_at": _iso(view.captured_at),
            "captured_location": view.captured_location,
            "observation_revision": view.ref.observation_revision,
            "short_caption": selected.short_caption if selected else "",
            "detail_caption": selected.detail_caption if selected else "",
            "caption": selected.caption if selected else "",
            "ocr_text": selected.ocr_text if selected else "",
            "tags": list(selected.tags) if selected else [],
            "entities": [item.name for item in selected.entities] if selected else [],
            "place": SearchMemories._place_text(view),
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

    def _event_content(
        self, view: EventReadView, matched_observation_ids: Sequence[str]
    ) -> dict[str, object]:
        matched = set(matched_observation_ids)
        member_refs = {member.ref.observation_id: member.ref for member in view.members}
        return {
            "title": view.title,
            "event_type": view.event_type,
            "summary": view.summary,
            "short_summary": view.short_summary,
            "summary_state": view.summary_state,
            "summary_source": view.summary_source,
            "stale_reason": view.stale_reason,
            "content_items": [
                {
                    "text": item.text,
                    "asset_id": item.asset_id,
                    "observation_id": item.observation_id,
                    "ref": member_refs[item.observation_id].as_dict()
                    if item.observation_id in member_refs
                    else {},
                    "evidence_refs": list(item.evidence_refs),
                }
                for item in view.content_items
            ],
            "members": [
                {
                    "asset_id": member.ref.object_id,
                    "observation_id": member.ref.observation_id,
                    "ref": member.ref.as_dict(),
                    "media_type": member.media_type,
                    "captured_at": _iso(member.captured_at),
                    "text": member.text,
                    "file_name": member.file_name,
                    "matched": member.ref.observation_id in matched,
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
                "occurrence_time": _iso(view.time.occurrence_time),
                "occurrence_time_state": view.time.occurrence_time_state,
                "display_time": view.time.display_time,
            },
            "place": {
                "display_place": view.place.display_place,
                "physical_locations": list(view.place.physical_locations),
                "scene": list(view.place.scene),
                "admin_district": view.place.admin_district,
                "conflict": view.place.conflict,
            },
            "coverage": {
                "included_members": view.coverage.included_members,
                "excluded_members": view.coverage.excluded_members,
            },
        }

    @staticmethod
    def _event_related(view: EventReadView) -> tuple[MemoryObjectRef, ...]:
        refs: list[MemoryObjectRef] = [member.ref for member in view.members]
        for item in view.content_items:
            if not item.asset_id:
                continue
            refs.append(
                MemoryObjectRef(
                    object_kind=ObjectKind.ASSET,
                    scope_id=view.ref.scope_id,
                    object_id=item.asset_id,
                    observation_id=item.observation_id,
                    observation_revision=item.observation_revision,
                )
            )
        unique: dict[str, MemoryObjectRef] = {}
        for ref in refs:
            unique.setdefault(f"{ref.object_kind.value}:{ref.object_id}:{ref.observation_id}", ref)
        return tuple(unique.values())

    @staticmethod
    def _place_text(view) -> str:
        if view.place is None:
            return ""
        # Place.display() 优先返回 precise_address（ATM 源地址）；没有地址时才退回
        # 行政区/最近地名。只拼 admin/nearest 会把「Hilton Porto Gaia」这类答案丢掉。
        return view.place.display()


def _media_ok(media_type: str, allowed: Sequence[MediaType]) -> bool:
    try:
        return MediaType(str(media_type)) in set(allowed)
    except ValueError:
        return False


def _effective_observations(observations: Sequence[Observation]) -> list[Observation]:
    """当前有效观察：优先 active_build 的那条，而不是资产的全部历史观察。"""
    active = [item for item in observations if item.active_build_id]
    return active or list(observations)


def _asset_scene_matches(scene: str, view) -> bool:
    wanted = normalize_text(scene)
    if not wanted:
        return True
    selected = view.selected
    if selected is None:
        return False
    values = [
        normalize_text(selected.place),
        normalize_text(selected.activity),
        normalize_text(selected.event_type),
    ]
    return any(wanted in value for value in values if value)


def _view_member_supports_all(compiled: CompiledQuery, view: EventReadView, member) -> bool:
    request = compiled.request
    if compiled.bounds is not None and within_time_bounds(compiled.bounds, member.captured_at) is not True:
        return False
    # 成员视图没有 admin/physical 两列；事件级地点已由编译阶段的成员 witness 校验过。
    if compiled.person_sets and not all(
        _view_member_has_person(member, item) for item in compiled.person_sets
    ):
        return False
    return True


def _view_member_has_person(member, person_assets: frozenset[str]) -> bool:
    # 人物集合是资产集合（编译阶段已解析）；成员 ref 的对象 id 就是资产 id。
    return member.ref.object_id in person_assets


def _event_exact_matches(
    document: EventDocument,
    needle: str,
    request: SearchRequest,
    observations: Mapping[str, Observation],
    *,
    allowed: frozenset[str] | None = None,
) -> tuple[tuple[str, ...], list[str]]:
    if not needle:
        return (), []
    fields: list[str] = []
    fragments: list[str] = []

    def match(field: str, value: str) -> None:
        if allowed is not None and field not in allowed:
            return
        normalized = normalize_text(value)
        if normalized and needle in normalized:
            fields.append(field)
            fragments.append(_fragment(value, needle))

    match("summary", document.title)
    match("summary", document.short_summary)
    match("summary", document.summary)
    for item in document.content_items:
        match("content", item.text)
    for observation_id in dict.fromkeys(
        item.observation_id for item in document.content_items if item.observation_id
    ):
        observation = observations.get(observation_id)
        if observation is not None:
            _match_observation(match, observation)
    for person in document.participants:
        match("participant", person.verified_name)
        match("participant", person.display_label)
        for description in person.descriptions:
            match("participant", description)
    for value in document.place.physical_locations:
        match("physical_place", value)
    match("physical_place", document.place.admin_district)
    for value in document.place.scene:
        match("scene", value)
    for member in document.members:
        match("member_text", member.text)
        for person in member.person_refs:
            match("person", person.verified_name)
            match("person", person.display_label)
            for description in person.descriptions:
                match("person", description)
    unique = tuple(dict.fromkeys(fields))
    return unique, list(dict.fromkeys(fragments))[:8]


def _match_observation(match, observation: Observation) -> None:
    match("caption", observation.caption)
    match("short_caption", observation.short_caption)
    match("detail_caption", observation.detail_caption)
    match("ocr", observation.ocr_text)
    match("source_text", observation.source_text)
    match("activity", observation.activity)
    match("place", observation.place)
    for value in observation.tags:
        match("tags", value)
    for entity in observation.entities:
        match("entities", entity.name)
    for value in observation.objects:
        match("object", value)
    for value in observation.clothing:
        match("clothing", value)


__all__ = ["SearchMemories"]
