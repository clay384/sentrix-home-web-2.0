"""视频记忆的实际召回与映射：group/scene/frame/segment → root 视频。

这里**只做召回和映射**，不复制图片搜索的整套编排（资格编译、分页、hits 组装仍在
``SearchMemories``）：

- 事件级：共同词法投影里的 ``video_group`` 行，按真实 group 去重；同组 caption 被多帧
  命中不加票；
- 资产级：视频先按 ``root_asset_id`` 归并——整片向量直接是 root，关键帧回到其
  ``parent_asset_id``；同一 root 在每个逻辑通道最多一票；
- 视觉召回只比较兼容模型空间，映射阶段不调用任何视觉模型；
- 片段转写只在真实 ``video_start_sec``/``video_end_sec`` 上使用，不按“最近一帧”补位。

``same_segment`` 的 witness 只能来自落在组记录区间内的 segment；没有 witness 的组在
资格阶段就被排除，不静默放宽成整片。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from sentrix.application.memories.read_memory_view import ReadMemoryViews
from sentrix.application.memories.video_memory_view import VideoAssetView, VideoGroupView
from sentrix.application.retrieval.compile_memory_query import CompiledQuery
from sentrix.application.retrieval.retrieve_visual import RetrieveVisual, VisualSearchRequest
from sentrix.domain.media.memory_refs import MemoryObjectRef
from sentrix.domain.media.models import MediaType
from sentrix.domain.media.ports import AssetRepository
from sentrix.domain.retrieval.fusion import DEFAULT_CHANNEL_WEIGHTS, fuse
from sentrix.domain.retrieval.lexical import normalize_text
from sentrix.domain.retrieval.memory_search import (
    ChannelReport,
    ChannelStatus,
    RankingDetail,
)
from sentrix.domain.retrieval.models import CandidateHit
from sentrix.domain.retrieval.ports import MemorySourceSearch, MemorySourceSearchHit

RRF_K = 60
VIDEO_TEXT_CHANNEL = "video_source_text"
VIDEO_EXACT_CHANNEL = "exact"
VIDEO_CONDITION_CHANNEL = "conditions"
ASSET_TEXT_CHANNEL = "lexical"
ASSET_VISUAL_CHANNEL = "visual_ann"
#: 一次候选扫描的上界，不是有语义的配额。
SCAN_LIMIT = 10_000


@dataclass(frozen=True, slots=True)
class VideoCandidate:
    """一条视频候选；``root_asset_id`` 是资产级去重键，事件级是真实 group。"""

    ref: MemoryObjectRef
    root_asset_id: str
    score: float
    channels: Mapping[str, int] = field(default_factory=dict)
    ranking_details: tuple[RankingDetail, ...] = ()
    matched_fields: tuple[str, ...] = ()
    content: Mapping[str, object] = field(default_factory=dict)
    related: tuple[MemoryObjectRef, ...] = ()
    match_location: str = "unknown"


@dataclass(frozen=True, slots=True)
class VideoRecallResult:
    hits: tuple[VideoCandidate, ...] = ()
    channels: tuple[ChannelReport, ...] = ()
    coverage: Mapping[str, object] = field(default_factory=dict)
    candidate_count: int = 0


def segment_witnesses_for_group(group: VideoGroupView) -> tuple[str, ...]:
    """只返回真实落在组记录区间内的片段 id；这是 ``same_segment`` 的唯一依据。"""
    first = group.first_frame_sec
    last = group.last_frame_sec
    if first is None or last is None:
        return ()
    found: list[str] = []
    for segment in group.segments:
        start = segment.video_start_sec
        end = segment.video_end_sec
        if start is None or end is None:
            continue
        if start >= float(first) - 0.001 and end <= float(last) + 0.001:
            found.append(segment.segment_id)
    return tuple(dict.fromkeys(found))


def _ranking_details(channels: Mapping[str, int]) -> tuple[RankingDetail, ...]:
    return tuple(
        RankingDetail(
            channel=channel,
            rank=rank,
            weight=float(DEFAULT_CHANNEL_WEIGHTS.get(channel, 1.0)),
            contribution=float(DEFAULT_CHANNEL_WEIGHTS.get(channel, 1.0)) / (RRF_K + rank),
        )
        for channel, rank in sorted(channels.items())
        if rank > 0
    )


class SearchVideoMemories:
    """视频事件/资产召回。``source_search`` 是 P3 的共同词法投影读取侧。"""

    def __init__(
        self,
        *,
        source_search: MemorySourceSearch | None = None,
        views: ReadMemoryViews | None = None,
        assets: AssetRepository | None = None,
        retrieval: RetrieveVisual | None = None,
    ) -> None:
        self._source = source_search
        self._views = views
        self._assets = assets
        self._retrieval = retrieval

    # ---- 事件级 ---------------------------------------------------------

    def event_hits(
        self, compiled: CompiledQuery, *, scope_id: str, limit: int = 20
    ) -> VideoRecallResult:
        query = compiled.query.strip()
        if not query:
            return self.condition_event_hits(compiled, scope_id=scope_id, limit=limit)
        if self._source is None or self._views is None:
            return VideoRecallResult(
                channels=(
                    ChannelReport(
                        VIDEO_TEXT_CHANNEL,
                        ChannelStatus.NOT_RUN,
                        reason="source_index_not_configured",
                    ),
                ),
                coverage={"execution_complete": False, "no_match": True},
            )
        try:
            rows = self._source.search(
                query,
                scope_id=scope_id,
                source_kinds=("video_group",),
                object_kinds=("event",),
                limit=max(limit * 4, 40),
            )
            total = self._source.count(scope_id)
        except Exception as error:  # noqa: BLE001 - 单通道失败要单独报
            return VideoRecallResult(
                channels=(
                    ChannelReport(
                        VIDEO_TEXT_CHANNEL,
                        ChannelStatus.ERROR,
                        reason=f"source_index_error:{type(error).__name__}:{error}",
                    ),
                ),
                coverage={"execution_complete": False},
            )
        if total == 0:
            return VideoRecallResult(
                channels=(
                    ChannelReport(
                        VIDEO_TEXT_CHANNEL,
                        ChannelStatus.NOT_RUN,
                        reason="source_index_empty",
                    ),
                ),
                coverage={"execution_complete": False, "no_match": True, "index_gap": True},
            )
        best: dict[str, MemorySourceSearchHit] = {}
        for row in rows:
            current = best.get(row.object_id)
            if current is None or row.lexical_rank < current.lexical_rank:
                best[row.object_id] = row
        hits: list[VideoCandidate] = []
        for group_id, row in sorted(best.items(), key=lambda item: item[1].lexical_rank):
            if compiled.video_groups is not None and group_id not in compiled.video_groups:
                continue
            if (
                compiled.request.condition_scope.value == "same_segment"
                and group_id not in compiled.segment_witnesses
            ):
                continue
            view = self._views.video_group(
                group_id, scope_id=scope_id, video_id=row.root_asset_id
            )
            if view is None:
                continue
            rank = row.lexical_rank
            hits.append(
                self._group_candidate(
                    view,
                    score=1.0 / (RRF_K + rank),
                    channels={VIDEO_TEXT_CHANNEL: rank},
                    matched_fields=(row.field_type,),
                    location="group",
                )
            )
        scan_limited = len(rows) >= max(limit * 4, 40)
        return VideoRecallResult(
            hits=tuple(hits),
            channels=(
                ChannelReport(
                    VIDEO_TEXT_CHANNEL,
                    ChannelStatus.DEGRADED if scan_limited else ChannelStatus.OK,
                    candidate_count=len(hits),
                    backend="sqlite",
                    reason="candidate_scan_limit" if scan_limited else "",
                ),
            ),
            coverage={
                "execution_complete": not scan_limited,
                "no_match": not hits,
                "index_gap": False,
                "candidate_scan_limited": scan_limited,
            },
            candidate_count=len(hits),
        )

    def condition_event_hits(
        self, compiled: CompiledQuery, *, scope_id: str, limit: int = 20
    ) -> VideoRecallResult:
        group_ids = sorted(compiled.video_groups or ())
        if compiled.request.condition_scope.value == "same_segment":
            group_ids = [gid for gid in group_ids if gid in compiled.segment_witnesses]
        hits: list[VideoCandidate] = []
        for group_id in group_ids:
            view = self._views.video_group(group_id, scope_id=scope_id) if self._views else None
            if view is None:
                continue
            hits.append(
                self._group_candidate(
                    view,
                    score=1.0,
                    channels={VIDEO_CONDITION_CHANNEL: len(hits) + 1},
                    location="group",
                )
            )
        hits.sort(
            key=lambda item: (
                item.content.get("first_frame_sec") is None,
                -(item.content.get("first_frame_sec") or 0.0),
                item.ref.object_id,
            )
        )
        return VideoRecallResult(
            hits=tuple(hits),
            channels=(
                ChannelReport(
                    VIDEO_CONDITION_CHANNEL,
                    ChannelStatus.OK,
                    candidate_count=len(hits),
                    backend="native_video_records",
                ),
            ),
            coverage={"execution_complete": True, "no_match": not hits},
            candidate_count=len(hits),
        )

    def exact_event_hits(
        self, compiled: CompiledQuery, *, scope_id: str, limit: int = 20
    ) -> VideoRecallResult:
        needle = normalize_text(compiled.query)
        if not needle:
            return VideoRecallResult()
        allowed = set(compiled.request.video_field_types())
        if (compiled.request.filters.fields or compiled.request.content_sources) and not allowed:
            # 只限定了图片字段时，不能退回扫描全部视频字段冒充同一条件。
            return VideoRecallResult()
        group_ids = sorted(compiled.video_groups or ())
        if compiled.request.condition_scope.value == "same_segment":
            group_ids = [gid for gid in group_ids if gid in compiled.segment_witnesses]
        hits: list[VideoCandidate] = []
        for group_id in group_ids:
            view = self._views.video_group(group_id, scope_id=scope_id) if self._views else None
            if view is None:
                continue
            fields = _group_exact_fields(view, needle, allowed)
            if not fields:
                continue
            hits.append(
                self._group_candidate(
                    view,
                    score=float(len(fields)),
                    channels={VIDEO_EXACT_CHANNEL: len(hits) + 1},
                    matched_fields=fields,
                    location="group",
                )
            )
        hits.sort(key=lambda item: (-item.score, item.ref.object_id))
        return VideoRecallResult(
            hits=tuple(hits),
            channels=(
                ChannelReport(
                    VIDEO_EXACT_CHANNEL,
                    ChannelStatus.OK,
                    candidate_count=len(hits),
                    backend="native_video_records",
                ),
            ),
            coverage={"execution_complete": True, "no_match": not hits},
            candidate_count=len(hits),
        )

    # ---- 资产级 ---------------------------------------------------------

    def asset_hits(
        self, compiled: CompiledQuery, *, scope_id: str, limit: int = 20
    ) -> VideoRecallResult:
        query = compiled.query.strip()
        if not query:
            return self.condition_asset_hits(compiled, scope_id=scope_id, limit=limit)
        allowed_roots = compiled.video_roots
        per_channel: dict[str, dict[str, int]] = {}
        location: dict[str, str] = {}
        reports: list[ChannelReport] = []

        text_rank = self._text_asset_ranks(
            query, scope_id=scope_id, limit=limit, allowed_roots=allowed_roots, reports=reports
        )
        if text_rank:
            per_channel[ASSET_TEXT_CHANNEL] = text_rank

        visual_rank, visual_location, visual_report = self._visual_asset_ranks(
            query, scope_id=scope_id, limit=limit, allowed_roots=allowed_roots
        )
        if visual_report is not None:
            reports.append(visual_report)
        if visual_rank:
            per_channel[ASSET_VISUAL_CHANNEL] = visual_rank
            for root, where in visual_location.items():
                location[root] = where

        if not per_channel:
            return VideoRecallResult(
                hits=(),
                channels=tuple(reports)
                or (
                    ChannelReport(ASSET_TEXT_CHANNEL, ChannelStatus.NOT_RUN, reason="no_query"),
                ),
                coverage={"execution_complete": False, "no_match": True},
            )

        channel_hits = {
            channel: [
                CandidateHit(
                    asset_id=root,
                    channel=channel,
                    rank=rank,
                    raw_score=float(1.0 / rank),
                    score_kind="rank",
                )
                for root, rank in ranks.items()
            ]
            for channel, ranks in per_channel.items()
        }
        fused = fuse(channel_hits, channel_weights=DEFAULT_CHANNEL_WEIGHTS)
        hits: list[VideoCandidate] = []
        for candidate in fused:
            if allowed_roots is not None and candidate.asset_id not in allowed_roots:
                continue
            view = (
                self._views.video_asset(candidate.asset_id, scope_id=scope_id)
                if self._views is not None
                else None
            )
            if view is None:
                continue
            hits.append(self._asset_candidate(view, candidate, location.get(candidate.asset_id, "unknown")))
        degraded = any(item.status in {ChannelStatus.DEGRADED, ChannelStatus.ERROR} for item in reports)
        return VideoRecallResult(
            hits=tuple(hits),
            channels=tuple(reports),
            coverage={
                "execution_complete": not degraded,
                "search_partial": degraded,
                "no_match": not hits,
            },
            candidate_count=len(hits),
        )

    def condition_asset_hits(
        self, compiled: CompiledQuery, *, scope_id: str, limit: int = 20
    ) -> VideoRecallResult:
        roots = sorted(compiled.video_roots or ())
        hits: list[VideoCandidate] = []
        for root in roots:
            view = self._views.video_asset(root, scope_id=scope_id) if self._views else None
            if view is None:
                continue
            hits.append(
                self._asset_condition_candidate(view, rank=len(hits) + 1)
            )
        hits.sort(key=lambda item: (-item.score, item.ref.object_id))
        return VideoRecallResult(
            hits=tuple(hits),
            channels=(
                ChannelReport(
                    VIDEO_CONDITION_CHANNEL,
                    ChannelStatus.OK,
                    candidate_count=len(hits),
                    backend="native_video_records",
                ),
            ),
            coverage={"execution_complete": True, "no_match": not hits},
            candidate_count=len(hits),
        )

    def exact_asset_hits(
        self, compiled: CompiledQuery, *, scope_id: str, limit: int = 20
    ) -> VideoRecallResult:
        needle = normalize_text(compiled.query)
        if not needle:
            return VideoRecallResult()
        field_types = set(compiled.request.video_field_types())
        if (compiled.request.filters.fields or compiled.request.content_sources) and not field_types:
            return VideoRecallResult()
        roots = sorted(compiled.video_roots or ())
        hits: list[VideoCandidate] = []
        for root in roots:
            view = self._views.video_asset(root, scope_id=scope_id) if self._views else None
            if view is None:
                continue
            fields = _asset_exact_fields(view, needle, field_types)
            if not fields:
                continue
            fused_channels = {VIDEO_EXACT_CHANNEL: len(hits) + 1}
            hits.append(
                self._asset_candidate(
                    view,
                    _FusedStub(root, float(len(fields)), fused_channels),
                    "frame" if any(item.startswith("segment:") for item in fields) else "unknown",
                )
            )
        hits.sort(key=lambda item: (-item.score, item.ref.object_id))
        return VideoRecallResult(
            hits=tuple(hits),
            channels=(
                ChannelReport(
                    VIDEO_EXACT_CHANNEL,
                    ChannelStatus.OK,
                    candidate_count=len(hits),
                    backend="native_video_records",
                ),
            ),
            coverage={"execution_complete": True, "no_match": not hits},
            candidate_count=len(hits),
        )

    # ---- 视频内部召回 ---------------------------------------------------

    def _text_asset_ranks(
        self,
        query: str,
        *,
        scope_id: str,
        limit: int,
        allowed_roots: frozenset[str] | None,
        reports: list[ChannelReport],
    ) -> dict[str, int]:
        if self._source is None:
            reports.append(
                ChannelReport(
                    ASSET_TEXT_CHANNEL,
                    ChannelStatus.NOT_RUN,
                    reason="source_index_not_configured",
                )
            )
            return {}
        try:
            total = self._source.count(scope_id)
        except Exception as error:  # noqa: BLE001
            reports.append(
                ChannelReport(
                    ASSET_TEXT_CHANNEL,
                    ChannelStatus.ERROR,
                    reason=f"source_index_error:{type(error).__name__}:{error}",
                )
            )
            return {}
        if total == 0:
            reports.append(
                ChannelReport(
                    ASSET_TEXT_CHANNEL,
                    ChannelStatus.NOT_RUN,
                    reason="source_index_empty",
                )
            )
            return {}
        try:
            rows = self._source.search(
                query,
                scope_id=scope_id,
                source_kinds=("video_asset",),
                object_kinds=("asset",),
                limit=max(limit * 4, 40),
            )
        except Exception as error:  # noqa: BLE001
            reports.append(
                ChannelReport(
                    ASSET_TEXT_CHANNEL,
                    ChannelStatus.ERROR,
                    reason=f"source_index_error:{type(error).__name__}:{error}",
                )
            )
            return {}
        best: dict[str, int] = {}
        for row in rows:
            root = row.root_asset_id or row.object_id
            if allowed_roots is not None and root not in allowed_roots:
                continue
            current = best.get(root)
            if current is None or row.lexical_rank < current:
                best[root] = row.lexical_rank
        scan_limited = len(rows) >= max(limit * 4, 40)
        reports.append(
            ChannelReport(
                ASSET_TEXT_CHANNEL,
                ChannelStatus.DEGRADED if scan_limited else ChannelStatus.OK,
                candidate_count=len(best),
                backend="sqlite",
                reason="candidate_scan_limit" if scan_limited else "",
            )
        )
        return best

    def _visual_asset_ranks(
        self,
        query: str,
        *,
        scope_id: str,
        limit: int,
        allowed_roots: frozenset[str] | None,
    ) -> tuple[dict[str, int], dict[str, str], ChannelReport | None]:
        if self._retrieval is None or self._assets is None:
            return {}, {}, ChannelReport(
                ASSET_VISUAL_CHANNEL, ChannelStatus.NOT_RUN, reason="visual_not_configured"
            )
        try:
            result = self._retrieval.execute(
                VisualSearchRequest(
                    text=query,
                    scope_id=scope_id or None,
                    limit=max(limit * 4, 40),
                    eligible_asset_ids=None,
                )
            )
        except Exception as error:  # noqa: BLE001 - 视觉失败只让这一路降级
            return {}, {}, ChannelReport(
                ASSET_VISUAL_CHANNEL,
                ChannelStatus.ERROR,
                reason=f"visual_error:{type(error).__name__}:{error}",
            )
        best: dict[str, int] = {}
        location: dict[str, str] = {}
        for hit in result.hits:
            rank = hit.channels.get(ASSET_VISUAL_CHANNEL)
            if not rank:
                continue
            asset = self._assets.get(hit.asset_id)
            if asset is None:
                continue
            if asset.media_type is MediaType.VIDEO and not asset.parent_asset_id:
                # 整片向量没有 locator：保留原视频候选，定位 unknown。
                root = asset.id
                where = "unknown"
            elif asset.parent_asset_id and asset.derived_kind:
                root = asset.parent_asset_id
                where = "frame"
            else:
                # 原始图片属于 image 通道，不混进视频候选。
                continue
            if allowed_roots is not None and root not in allowed_roots:
                continue
            current = best.get(root)
            if current is None or rank < current:
                best[root] = rank
            if location.get(root) != "frame":
                location[root] = where
        report = ChannelReport(
            ASSET_VISUAL_CHANNEL,
            ChannelStatus.DEGRADED if result.degraded else ChannelStatus.OK,
            candidate_count=len(best),
            backend=result.backend,
            reason=result.degraded_reason if result.degraded else "",
        )
        return best, location, report

    # ---- 组装 -----------------------------------------------------------

    def _group_candidate(
        self,
        view: VideoGroupView,
        *,
        score: float,
        channels: Mapping[str, int],
        matched_fields: Sequence[str] = (),
        location: str,
    ) -> VideoCandidate:
        return VideoCandidate(
            ref=view.ref,
            root_asset_id=view.video_id,
            score=float(score),
            channels=dict(channels),
            ranking_details=_ranking_details(channels),
            matched_fields=tuple(matched_fields),
            content={
                "caption": view.caption,
                "short_caption": view.short_caption,
                "ocr_text": view.ocr_text,
                "tags": list(view.tags),
                "entities": list(view.entities),
                "group_id": view.group_id,
                "video_id": view.video_id,
                "first_frame_sec": view.first_frame_sec,
                "last_frame_sec": view.last_frame_sec,
                "status": view.status,
                "stale_reason": view.stale_reason,
            },
            related=tuple(frame.ref for frame in view.frames),
            match_location=location,
        )

    def _asset_candidate(self, view: VideoAssetView, fused, location: str) -> VideoCandidate:
        return VideoCandidate(
            ref=view.ref,
            root_asset_id=view.video_id,
            score=float(fused.score),
            channels=dict(fused.channels),
            ranking_details=_ranking_details(fused.channels),
            content={
                "video_id": view.video_id,
                "status": view.status,
                "audio_status": view.audio_status,
                "short_caption": view.native.get("short_caption", ""),
                "caption": view.native.get("caption", ""),
                "transcript": view.native.get("transcript", ""),
                "group_count": len(view.groups),
                "segment_count": len(view.segments),
                "stale_reason": view.stale_reason,
            },
            related=tuple(group.ref for group in view.groups),
            match_location=location,
        )

    def _asset_condition_candidate(self, view: VideoAssetView, *, rank: int) -> VideoCandidate:
        return VideoCandidate(
            ref=view.ref,
            root_asset_id=view.video_id,
            score=1.0,
            channels={VIDEO_CONDITION_CHANNEL: rank},
            ranking_details=_ranking_details({VIDEO_CONDITION_CHANNEL: rank}),
            content={
                "video_id": view.video_id,
                "status": view.status,
                "audio_status": view.audio_status,
                "captured_at": view.time.captured_at.isoformat() if view.time.captured_at else "",
                "stale_reason": view.stale_reason,
            },
            related=tuple(group.ref for group in view.groups),
            match_location="unknown",
        )


@dataclass(frozen=True, slots=True)
class _FusedStub:
    asset_id: str
    score: float
    channels: Mapping[str, int]


def _group_exact_fields(view: VideoGroupView, needle: str, allowed: set[str]) -> tuple[str, ...]:
    fields: list[str] = []
    values = {
        "group_caption": view.caption,
        "group_short_caption": view.short_caption,
        "group_ocr": view.ocr_text,
        "group_tags": " ".join(view.tags),
        "group_entities": " ".join(view.entities),
        "group_transcript": " ".join(segment.text for segment in view.segments),
    }
    for field_type, value in values.items():
        if allowed and field_type not in allowed:
            continue
        if value and needle in normalize_text(value):
            fields.append(field_type)
    return tuple(dict.fromkeys(fields))


def _asset_exact_fields(
    view: VideoAssetView, needle: str, allowed: set[str]
) -> tuple[str, ...]:
    fields: list[str] = []
    root_values = {
        "video_caption": view.native.get("caption", ""),
        "video_short_caption": view.native.get("short_caption", ""),
        "video_transcript": view.native.get("transcript", ""),
        "video_ocr": view.native.get("ocr_text", ""),
    }
    for field_type, value in root_values.items():
        if allowed and field_type not in allowed:
            continue
        if value and needle in normalize_text(str(value)):
            fields.append(field_type)
    for group in view.groups:
        for field_type in _group_exact_fields(group, needle, allowed):
            fields.append(field_type)
    for segment in view.segments:
        if allowed and "segment_transcript" not in allowed:
            continue
        if segment.text and needle in normalize_text(segment.text):
            fields.append(f"segment:{segment.segment_id}")
    return tuple(dict.fromkeys(fields))


__all__ = [
    "SearchVideoMemories",
    "VideoCandidate",
    "VideoRecallResult",
    "segment_witnesses_for_group",
]
