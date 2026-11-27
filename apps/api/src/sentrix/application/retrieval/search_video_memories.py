"""视频记忆的实际召回与映射：group/scene/frame/segment → 事件或关键帧。

这里**只做召回和映射**，不复制图片搜索的整套编排（资格编译、分页、hits 组装仍在
``SearchMemories``）：

- 事件级：共同词法投影里的 ``video_group`` 行，按真实 group 去重；同组 caption 被多帧
  命中不加票。返回的 content 与图片事件同构（title/summary/time/place/members/
  participants/coverage/content_items），描述只来自组记录，不拿 ``events.summary``
  的“视频场景 N”占位。
- 资产级：视频不再以 root 为主结果。文本 ``video_asset``/``video_group`` 行和视觉命中
  都映射到**关键帧 asset**（优先组代表帧，无法确定时用组内第一个有效帧）；同一 root
  的多个关键帧各自保留，不被压成一个 root 候选。
- 视觉召回只比较兼容模型空间，映射阶段不调用任何视觉模型；
- 片段转写只在真实 ``video_start_sec``/``video_end_sec`` 上使用，不按“最近一帧”补位。

``same_segment`` 的 witness 只能来自落在组记录区间内的 segment；没有 witness 的组在
资格阶段就被排除，不静默放宽成整片。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from sentrix.application.memories.read_memory_view import ReadMemoryViews
from sentrix.application.memories.video_memory_view import (
    VideoAssetView,
    VideoFrameView,
    VideoGroupView,
    VideoOccurrenceView,
)
from sentrix.application.retrieval.compile_memory_query import CompiledQuery
from sentrix.application.retrieval.retrieve_visual import RetrieveVisual, VisualSearchRequest
from sentrix.domain.media.memory_refs import VIDEO_KEYFRAME, MemoryObjectRef
from sentrix.domain.media.models import MediaType
from sentrix.domain.media.ports import AssetRepository
from sentrix.domain.media.scenes import KEYFRAME_DERIVED_KIND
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
VIDEO_GROUP_SOURCE = "video_group"
#: 一次候选扫描的上界，不是有语义的配额。
SCAN_LIMIT = 10_000

#: 命中定位的优先级：更具体的组/片段定位优先于代表帧/整片。
_LOCATION_PRIORITY = {"group": 4, "segment": 4, "frame": 3, "whole": 2, "unknown": 1}


def _iso(value: datetime | None) -> str:
    return value.isoformat() if value is not None else ""


def _value(value: object) -> str:
    return str(value) if value not in (None, "") else ""


@dataclass(frozen=True, slots=True)
class VideoCandidate:
    """一条视频候选；``root_asset_id`` 是来源根，事件级是真实 group，资产级是关键帧。"""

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


@dataclass(frozen=True, slots=True)
class _FrameMatch:
    """一个关键帧候选及其组/定位上下文。"""

    frame: VideoFrameView
    root_asset_id: str
    group: VideoGroupView | None = None
    location: str = "unknown"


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


def _valid_frames(group: VideoGroupView) -> list[VideoFrameView]:
    frames = list(group.frames)
    valid = [frame for frame in frames if getattr(frame, "valid", True)]
    return valid or frames


def _representative_frame(group: VideoGroupView) -> VideoFrameView | None:
    """组代表帧：第一个有效帧；没有有效帧时退回组内第一帧。"""
    frames = _valid_frames(group)
    return frames[0] if frames else None


def _ordered_groups(asset: VideoAssetView) -> list[VideoGroupView]:
    return sorted(
        asset.groups,
        key=lambda group: (
            group.group_index is None,
            group.group_index if group.group_index is not None else 0,
            group.group_id,
        ),
    )


def _merge_match(current: _FrameMatch, new: _FrameMatch) -> _FrameMatch:
    if _LOCATION_PRIORITY[new.location] > _LOCATION_PRIORITY[current.location]:
        return _FrameMatch(
            frame=new.frame,
            root_asset_id=new.root_asset_id,
            group=new.group or current.group,
            location=new.location,
        )
    if current.group is None and new.group is not None:
        return _FrameMatch(
            frame=current.frame,
            root_asset_id=current.root_asset_id,
            group=new.group,
            location=current.location,
        )
    return current


class _KeyframeResolver:
    """把 group/segment/root 命中定位到可交付的关键帧，并缓存读取视图。"""

    def __init__(self, searcher: SearchVideoMemories, scope_id: str) -> None:
        self._searcher = searcher
        self._scope = scope_id
        self._groups: dict[tuple[str, str], VideoGroupView | None] = {}
        self._assets: dict[str, VideoAssetView | None] = {}
        self._frames: dict[tuple[str, str], VideoFrameView | None] = {}

    @property
    def available(self) -> bool:
        return self._searcher._views is not None

    def group(self, group_id: str, root_asset_id: str) -> VideoGroupView | None:
        if not group_id or self._searcher._views is None:
            return None
        key = (root_asset_id, group_id)
        if key not in self._groups:
            self._groups[key] = self._searcher._views.video_group(
                group_id, scope_id=self._scope, video_id=root_asset_id
            )
        return self._groups[key]

    def asset(self, root_asset_id: str) -> VideoAssetView | None:
        if not root_asset_id or self._searcher._views is None:
            return None
        if root_asset_id not in self._assets:
            self._assets[root_asset_id] = self._searcher._views.video_asset(
                root_asset_id, scope_id=self._scope
            )
        return self._assets[root_asset_id]

    def frame(self, frame_id: str, root_asset_id: str) -> VideoFrameView | None:
        if not frame_id or self._searcher._views is None:
            return None
        key = (root_asset_id, frame_id)
        if key in self._frames:
            return self._frames[key]
        view: VideoFrameView | None = None
        getter = getattr(self._searcher._views, "video_frame", None)
        if getter is not None:
            view = getter(frame_id, scope_id=self._scope)
        if view is None:
            asset = self.asset(root_asset_id)
            if asset is not None:
                view = next((item for item in asset.frames if item.frame_id == frame_id), None)
        self._frames[key] = view
        return view

    def root_ref(self, root_asset_id: str) -> MemoryObjectRef | None:
        asset = self.asset(root_asset_id)
        return asset.ref if asset is not None else None

    def for_group(self, group_id: str, root_asset_id: str) -> _FrameMatch | None:
        group = self.group(group_id, root_asset_id)
        if group is None:
            return None
        frame = _representative_frame(group)
        if frame is None:
            return None
        return _FrameMatch(frame=frame, root_asset_id=root_asset_id, group=group, location="group")

    def for_root(self, root_asset_id: str, *, location: str = "unknown") -> _FrameMatch | None:
        asset = self.asset(root_asset_id)
        if asset is None:
            return None
        for group in _ordered_groups(asset):
            frame = _representative_frame(group)
            if frame is not None:
                return _FrameMatch(frame=frame, root_asset_id=root_asset_id, group=group, location=location)
        frames = [frame for frame in asset.frames if getattr(frame, "valid", True)] or list(asset.frames)
        if not frames:
            return None
        return _FrameMatch(frame=frames[0], root_asset_id=root_asset_id, group=None, location=location)

    def for_segment(
        self,
        root_asset_id: str,
        *,
        start_sec: float | None,
        end_sec: float | None,
    ) -> _FrameMatch | None:
        asset = self.asset(root_asset_id)
        if asset is None:
            return None
        if start_sec is not None and end_sec is not None:
            for group in _ordered_groups(asset):
                first = group.first_frame_sec
                last = group.last_frame_sec
                if first is None or last is None:
                    continue
                if start_sec >= float(first) - 0.001 and end_sec <= float(last) + 0.001:
                    frame = _representative_frame(group)
                    if frame is not None:
                        return _FrameMatch(
                            frame=frame,
                            root_asset_id=root_asset_id,
                            group=group,
                            location="segment",
                        )
            for frame in asset.frames:
                timestamp = frame.timestamp_sec
                if timestamp is None:
                    continue
                if start_sec - 0.001 <= float(timestamp) <= end_sec + 0.001:
                    return _FrameMatch(
                        frame=frame,
                        root_asset_id=root_asset_id,
                        group=self._group_for_frame(asset, frame),
                        location="segment",
                    )
        return self.for_root(root_asset_id, location="segment")

    def for_frame(self, frame_id: str, root_asset_id: str) -> _FrameMatch | None:
        frame = self.frame(frame_id, root_asset_id)
        if frame is None:
            return None
        asset = self.asset(root_asset_id)
        return _FrameMatch(
            frame=frame,
            root_asset_id=root_asset_id,
            group=self._group_for_frame(asset, frame),
            location="frame",
        )

    @staticmethod
    def _group_for_frame(
        asset: VideoAssetView | None, frame: VideoFrameView
    ) -> VideoGroupView | None:
        if asset is None:
            return None
        wanted = set(frame.group_ids)
        for group in asset.groups:
            if group.group_id in wanted:
                return group
        return None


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
        resolver = _KeyframeResolver(self, scope_id)
        per_channel: dict[str, dict[str, int]] = {}
        reports: list[ChannelReport] = []

        text_rank, text_matches = self._text_asset_ranks(
            query,
            scope_id=scope_id,
            limit=limit,
            allowed_roots=allowed_roots,
            resolver=resolver,
            reports=reports,
        )
        if text_rank:
            per_channel[ASSET_TEXT_CHANNEL] = text_rank

        visual_rank, visual_matches, visual_report = self._visual_asset_ranks(
            query,
            scope_id=scope_id,
            limit=limit,
            allowed_roots=allowed_roots,
            resolver=resolver,
        )
        if visual_report is not None:
            reports.append(visual_report)
        if visual_rank:
            per_channel[ASSET_VISUAL_CHANNEL] = visual_rank

        matches: dict[str, _FrameMatch] = dict(text_matches)
        for frame_id, match in visual_matches.items():
            current = matches.get(frame_id)
            matches[frame_id] = match if current is None else _merge_match(current, match)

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
                    asset_id=frame_id,
                    channel=channel,
                    rank=rank,
                    raw_score=float(1.0 / rank),
                    score_kind="rank",
                )
                for frame_id, rank in ranks.items()
            ]
            for channel, ranks in per_channel.items()
        }
        fused = fuse(channel_hits, channel_weights=DEFAULT_CHANNEL_WEIGHTS)
        hits: list[VideoCandidate] = []
        for candidate in fused:
            match = matches.get(candidate.asset_id)
            if match is None:
                continue
            if allowed_roots is not None and match.root_asset_id not in allowed_roots:
                continue
            hits.append(self._keyframe_candidate(match, candidate, resolver=resolver))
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
        resolver = _KeyframeResolver(self, scope_id)
        hits: list[VideoCandidate] = []
        for root in roots:
            match = resolver.for_root(root)
            if match is None:
                continue
            hits.append(
                self._keyframe_candidate(
                    match,
                    _FusedStub(
                        match.frame.frame_id,
                        1.0,
                        {VIDEO_CONDITION_CHANNEL: len(hits) + 1},
                    ),
                    resolver=resolver,
                )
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
        resolver = _KeyframeResolver(self, scope_id)
        hits: list[VideoCandidate] = []
        for root in roots:
            view = resolver.asset(root)
            if view is None:
                continue
            root_fields = _root_exact_fields(view, needle, field_types)
            group_matches: list[tuple[VideoGroupView, tuple[str, ...]]] = []
            for group in view.groups:
                fields = _group_exact_fields(group, needle, field_types)
                if fields:
                    group_matches.append((group, fields))
            segment_matches = [
                segment
                for segment in view.segments
                if (not field_types or "segment_transcript" in field_types)
                and segment.text
                and needle in normalize_text(segment.text)
            ]
            if not root_fields and not group_matches and not segment_matches:
                continue
            frames: dict[str, tuple[_FrameMatch, list[str]]] = {}

            def collect(match: _FrameMatch | None, fields: Sequence[str]) -> None:
                if match is None:
                    return
                frame_id = match.frame.frame_id
                current = frames.get(frame_id)
                if current is None:
                    frames[frame_id] = (match, list(dict.fromkeys(fields)))
                else:
                    current[1].extend(item for item in fields if item not in current[1])

            for group, fields in group_matches:
                collect(resolver.for_group(group.group_id, root), (*root_fields, *fields))
            for segment in segment_matches:
                collect(
                    resolver.for_segment(
                        root,
                        start_sec=segment.video_start_sec,
                        end_sec=segment.video_end_sec,
                    ),
                    (
                        *root_fields,
                        f"segment:{segment.segment_id}",
                    ),
                )
            if not frames and root_fields:
                collect(resolver.for_root(root), root_fields)
            for match, matched_fields in frames.values():
                hits.append(
                    self._keyframe_candidate(
                        match,
                        _FusedStub(
                            match.frame.frame_id,
                            float(len(matched_fields)),
                            {VIDEO_EXACT_CHANNEL: len(hits) + 1},
                        ),
                        resolver=resolver,
                        matched_fields=matched_fields,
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
        resolver: _KeyframeResolver,
        reports: list[ChannelReport],
    ) -> tuple[dict[str, int], dict[str, _FrameMatch]]:
        if self._source is None:
            reports.append(
                ChannelReport(
                    ASSET_TEXT_CHANNEL,
                    ChannelStatus.NOT_RUN,
                    reason="source_index_not_configured",
                )
            )
            return {}, {}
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
            return {}, {}
        if total == 0:
            reports.append(
                ChannelReport(
                    ASSET_TEXT_CHANNEL,
                    ChannelStatus.NOT_RUN,
                    reason="source_index_empty",
                )
            )
            return {}, {}
        try:
            rows = self._source.search(
                query,
                scope_id=scope_id,
                source_kinds=("video_asset", "video_group"),
                object_kinds=("asset", "event"),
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
            return {}, {}
        best: dict[str, int] = {}
        matches: dict[str, _FrameMatch] = {}
        for row in rows:
            root = row.root_asset_id or _root_from_row(row)
            if not root:
                continue
            if allowed_roots is not None and root not in allowed_roots:
                continue
            match = self._row_keyframe(row, root, resolver)
            if match is None:
                continue
            if allowed_roots is not None and match.root_asset_id not in allowed_roots:
                continue
            frame_id = match.frame.frame_id
            current = matches.get(frame_id)
            matches[frame_id] = match if current is None else _merge_match(current, match)
            rank = row.lexical_rank
            previous = best.get(frame_id)
            if previous is None or rank < previous:
                best[frame_id] = rank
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
        return best, matches

    def _row_keyframe(
        self, row: MemorySourceSearchHit, root: str, resolver: _KeyframeResolver
    ) -> _FrameMatch | None:
        locator = row.locator if isinstance(row.locator, Mapping) else {}
        group_id = _value(locator.get("group_id")) or (
            row.object_id if row.source_kind == "video_group" else ""
        )
        if group_id:
            return resolver.for_group(group_id, root)
        segment_id = _value(locator.get("segment_id"))
        if segment_id:
            return resolver.for_segment(
                root,
                start_sec=_as_float(locator.get("video_start_sec")),
                end_sec=_as_float(locator.get("video_end_sec")),
            )
        return resolver.for_root(root)

    def _visual_asset_ranks(
        self,
        query: str,
        *,
        scope_id: str,
        limit: int,
        allowed_roots: frozenset[str] | None,
        resolver: _KeyframeResolver,
    ) -> tuple[dict[str, int], dict[str, _FrameMatch], ChannelReport | None]:
        if self._retrieval is None or self._assets is None or not resolver.available:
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
        matches: dict[str, _FrameMatch] = {}
        for hit in result.hits:
            rank = hit.channels.get(ASSET_VISUAL_CHANNEL)
            if not rank:
                continue
            asset = self._assets.get(hit.asset_id)
            if asset is None:
                continue
            if (
                asset.media_type is MediaType.IMAGE
                and asset.parent_asset_id
                and asset.derived_kind == KEYFRAME_DERIVED_KIND
            ):
                root = asset.parent_asset_id
                if allowed_roots is not None and root not in allowed_roots:
                    continue
                match = resolver.for_frame(asset.id, root)
            elif asset.media_type is MediaType.VIDEO and not asset.parent_asset_id:
                # 整片向量没有帧 locator：映射到该 root 的代表关键帧，定位 unknown。
                root = asset.id
                if allowed_roots is not None and root not in allowed_roots:
                    continue
                match = resolver.for_root(root)
            else:
                # 原始图片属于 image 通道，不混进视频候选。
                continue
            if match is None:
                continue
            frame_id = match.frame.frame_id
            current = matches.get(frame_id)
            matches[frame_id] = match if current is None else _merge_match(current, match)
            previous = best.get(frame_id)
            if previous is None or rank < previous:
                best[frame_id] = rank
        report = ChannelReport(
            ASSET_VISUAL_CHANNEL,
            ChannelStatus.DEGRADED if result.degraded else ChannelStatus.OK,
            candidate_count=len(best),
            backend=result.backend,
            reason=result.degraded_reason if result.degraded else "",
        )
        return best, matches, report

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
            content=self._group_event_content(view, matched_fields),
            related=tuple(frame.ref for frame in view.frames),
            match_location=location,
        )

    def _group_event_content(
        self, view: VideoGroupView, matched_fields: Sequence[str]
    ) -> dict[str, object]:
        """与图片事件同构的片段内容；描述只来自组记录。"""
        frames = list(view.frames)
        valid_frames = [frame for frame in frames if getattr(frame, "valid", True)]
        representative = (valid_frames or frames)[0] if frames else None
        captured = view.time.captured_at if view.time is not None else None
        first = view.first_frame_sec
        last = view.last_frame_sec
        caption = view.caption or ""
        short_caption = view.short_caption or ""
        occurrences = list(view.occurrences)
        confirmed: list[VideoOccurrenceView] = []
        confirmed_keys: set[str] = set()
        for occurrence in occurrences:
            if not (occurrence.name or occurrence.identity_state == "confirmed"):
                continue
            key = occurrence.person_id or occurrence.face_instance_id or occurrence.label
            if key in confirmed_keys:
                continue
            confirmed_keys.add(key)
            confirmed.append(occurrence)
        people: dict[str, dict[str, object]] = {}
        for occurrence in occurrences:
            key = occurrence.person_id or occurrence.face_instance_id or occurrence.label
            entry = people.setdefault(
                key,
                {
                    "person_id": occurrence.person_id,
                    "label": occurrence.label,
                    "name": occurrence.name,
                    "identity_states": [],
                    "pending": not bool(occurrence.name),
                },
            )
            states = entry["identity_states"]
            if isinstance(states, list) and occurrence.identity_state not in states:
                states.append(occurrence.identity_state)
        frame_refs = {frame.frame_id: frame.ref for frame in frames}
        content_items: list[dict[str, object]] = [
            {
                "text": item.text,
                "asset_id": item.asset_id,
                "observation_id": item.observation_id,
                "observation_revision": item.observation_revision,
                "ref": frame_refs[item.asset_id].as_dict() if item.asset_id in frame_refs else {},
                "evidence_refs": list(item.evidence_refs),
                "group_id": item.group_id,
                "source": item.source,
            }
            for item in getattr(view, "content_items", ()) or ()
        ]
        if not content_items and representative is not None and (caption or short_caption):
            content_items.append(
                {
                    "text": caption or short_caption,
                    "asset_id": representative.frame_id,
                    "observation_id": "",
                    "ref": representative.ref.as_dict(),
                    "evidence_refs": [],
                }
            )
        members = []
        for frame in frames:
            observation = getattr(frame, "observation", None)
            member_text = (getattr(observation, "text", "") or "") if observation is not None else ""
            if not member_text and representative is not None and frame.frame_id == representative.frame_id:
                member_text = caption or short_caption
            members.append(
                {
                    "asset_id": frame.frame_id,
                    "observation_id": getattr(observation, "id", "") if observation is not None else "",
                    "ref": frame.ref.as_dict(),
                    "media_type": frame.media_type,
                    "captured_at": _iso(captured),
                    "timestamp_sec": frame.timestamp_sec,
                    "text": member_text,
                    "file_name": frame.file_name,
                    "matched": representative is not None
                    and frame.frame_id == representative.frame_id
                    and any(field.startswith("group_") for field in matched_fields),
                    "valid": frame.valid,
                    "stale_reason": frame.stale_reason,
                }
            )
        available_fields = [
            name
            for name, present in (
                ("caption", bool(caption)),
                ("short_caption", bool(short_caption)),
                ("ocr", bool(view.ocr_text)),
                ("tags", bool(view.tags)),
                ("entities", bool(view.entities)),
                ("transcript", bool(view.segments)),
                ("frames", bool(frames)),
                ("time", bool(first is not None or last is not None or captured)),
                ("place", bool(view.place and (view.place.resolved_place or view.place.captured_location))),
                ("people", bool(occurrences)),
            )
            if present
        ]
        place_display = ""
        place_physical: list[str] = []
        place_scene: list[str] = []
        place_precision = "unknown"
        inherited_gps = False
        if view.place is not None:
            place_display = view.place.resolved_place or view.place.captured_location
            if view.place.resolved_place:
                place_physical.append(view.place.resolved_place)
            if view.place.captured_location:
                place_physical.append(view.place.captured_location)
            if view.place.scene_place:
                place_scene.append(view.place.scene_place)
            place_precision = view.place.precision
            inherited_gps = view.place.inherited_gps
        seconds = ""
        if first is not None:
            seconds = f"+{float(first):.1f}s"
        if last is not None:
            seconds = f"{seconds}~{float(last):.1f}s" if seconds else f"~{float(last):.1f}s"
        display_time = f"{_iso(captured)} {seconds}".strip() if captured else seconds
        return {
            "title": short_caption or caption,
            "event_type": "video_group",
            "summary": caption,
            "short_summary": short_caption,
            "summary_state": "ready" if (caption or short_caption) else "missing",
            "summary_source": VIDEO_GROUP_SOURCE,
            "stale_reason": view.stale_reason,
            "content_items": content_items,
            "members": members,
            "people": list(people.values()),
            "participants": [
                {
                    "person_id": occurrence.person_id,
                    "label": occurrence.label,
                    "name": occurrence.name,
                    "identity_state": occurrence.identity_state,
                    "description": occurrence.description,
                    "confirmed": bool(occurrence.name) or occurrence.identity_state == "confirmed",
                }
                for occurrence in confirmed
            ],
            "time": {
                "capture_start": _iso(captured),
                "capture_end": _iso(captured),
                "precision": "second" if captured else "unknown",
                "occurrence_time": "",
                "occurrence_time_state": "unknown",
                "display_time": display_time,
                "relative_start_sec": first,
                "relative_end_sec": last,
                "basis": "source_video_seconds",
            },
            "place": {
                "display_place": place_display,
                "physical_locations": list(dict.fromkeys(place_physical)),
                "scene": place_scene,
                "admin_district": "",
                "conflict": False,
                "precision": place_precision,
                "inherited_gps": inherited_gps,
            },
            "coverage": {
                "included_members": len(valid_frames),
                "excluded_members": len(frames) - len(valid_frames),
                "missing_description": 0 if (caption or short_caption) else 1,
                "missing_people": 0 if occurrences else 1,
                "missing_source": 0 if view.video_id else 1,
                "fields": available_fields,
                "notes": [reason for reason in (view.stale_reason,) if reason],
            },
            "source_kind": view.ref.source_kind,
            "root_asset_id": view.video_id,
            "locator": dict(view.ref.native_locator),
            "matched_fields": list(dict.fromkeys(matched_fields)),
            "group_id": view.group_id,
            "video_id": view.video_id,
            "first_frame_sec": first,
            "last_frame_sec": last,
            "status": view.status,
            "caption": caption,
            "short_caption": short_caption,
            "ocr_text": view.ocr_text,
            "tags": list(view.tags),
            "entities": list(view.entities),
        }

    def _keyframe_candidate(
        self,
        match: _FrameMatch,
        fused,
        *,
        resolver: _KeyframeResolver,
        matched_fields: Sequence[str] = (),
    ) -> VideoCandidate:
        frame = match.frame
        group = match.group
        observation = getattr(frame, "observation", None)
        if observation is None:
            observation = self._frame_observation(frame.frame_id, frame.ref.scope_id)
        observation_id = getattr(observation, "id", "") if observation is not None else ""
        related: list[MemoryObjectRef] = []
        if group is not None:
            related.append(group.ref)
        else:
            for group_id in frame.group_ids:
                view = resolver.group(group_id, match.root_asset_id)
                if view is not None:
                    related.append(view.ref)
        root_ref = resolver.root_ref(match.root_asset_id)
        if root_ref is not None:
            related.append(root_ref)
        unique: dict[str, MemoryObjectRef] = {}
        for ref in related:
            unique.setdefault(ref.key(), ref)
        fields = tuple(matched_fields)
        return VideoCandidate(
            ref=frame.ref,
            root_asset_id=match.root_asset_id,
            score=float(fused.score),
            channels=dict(fused.channels),
            ranking_details=_ranking_details(fused.channels),
            matched_fields=fields,
            content=self._keyframe_content(
                frame,
                match,
                root_view=resolver.asset(match.root_asset_id),
                observation=observation,
                observation_id=observation_id,
                matched_fields=fields,
            ),
            related=tuple(unique.values()),
            match_location=match.location,
        )

    def _keyframe_content(
        self,
        frame: VideoFrameView,
        match: _FrameMatch,
        *,
        root_view: VideoAssetView | None,
        observation: object | None,
        observation_id: str,
        matched_fields: Sequence[str],
    ) -> dict[str, object]:
        group = match.group
        captured_at = (
            root_view.time.captured_at
            if root_view is not None
            else (group.time.captured_at if group is not None and group.time is not None else None)
        )
        captured_location = ""
        place_text = ""
        if group is not None and group.place is not None:
            captured_location = group.place.captured_location
            place_text = group.place.resolved_place or group.place.captured_location
        elif root_view is not None and root_view.place is not None:
            captured_location = root_view.place.captured_location
            place_text = root_view.place.resolved_place or root_view.place.captured_location
        caption = (
            _value(getattr(observation, "caption", ""))
            if observation is not None
            else (group.caption if group else "")
        )
        short_caption = (
            _value(getattr(observation, "short_caption", ""))
            if observation is not None
            else (group.short_caption if group else "")
        )
        detail_caption = _value(getattr(observation, "detail_caption", "")) if observation is not None else ""
        ocr_text = (
            _value(getattr(observation, "ocr_text", ""))
            if observation is not None
            else (group.ocr_text if group else "")
        )
        tags = (
            [str(item) for item in (getattr(observation, "tags", ()) or ())]
            if observation is not None
            else list(group.tags if group else ())
        )
        entities = (
            _entity_names(getattr(observation, "entities", ()) or ())
            if observation is not None
            else list(group.entities if group else ())
        )
        return {
            "object_kind": "asset",
            "source_kind": frame.ref.source_kind or VIDEO_KEYFRAME,
            "root_asset_id": match.root_asset_id,
            "video_id": frame.video_id,
            "group_id": group.group_id if group is not None else (frame.group_ids[0] if frame.group_ids else ""),
            "group_ids": list(frame.group_ids),
            "scene_ids": list(frame.scene_ids),
            "frame_id": frame.frame_id,
            "file_name": frame.file_name,
            "path": frame.path,
            "media_type": frame.media_type,
            "source_timestamp_sec": frame.timestamp_sec,
            "timestamp_sec": frame.timestamp_sec,
            "captured_at": _iso(captured_at),
            "captured_location": captured_location,
            "place": place_text,
            "observation_id": observation_id,
            "observation_revision": int(getattr(observation, "revision", 0) or 0)
            if observation is not None
            else 0,
            "caption": caption,
            "short_caption": short_caption,
            "detail_caption": detail_caption,
            "ocr_text": ocr_text,
            "tags": tags,
            "entities": entities,
            "group_caption": group.caption if group is not None else "",
            "group_short_caption": group.short_caption if group is not None else "",
            "group_ocr_text": group.ocr_text if group is not None else "",
            "group_tags": list(group.tags) if group is not None else [],
            "group_entities": list(group.entities) if group is not None else [],
            "status": frame.status,
            "content_sha256": frame.content_sha256,
            "valid": frame.valid,
            "stale_reason": frame.stale_reason,
            "people": [
                {
                    "person_id": occurrence.person_id,
                    "label": occurrence.label,
                    "name": occurrence.name,
                    "identity_state": occurrence.identity_state,
                    "description": occurrence.description,
                }
                for occurrence in frame.occurrences
            ],
            "locator": dict(frame.ref.native_locator),
            "matched_fields": list(matched_fields),
        }

    def _frame_observation(self, frame_id: str, scope_id: str) -> object | None:
        if self._views is None or not frame_id:
            return None
        getter = getattr(self._views, "asset", None)
        if getter is None:
            return None
        try:
            view = getter(frame_id, scope_id=scope_id)
        except Exception:  # noqa: BLE001 - 观察读失败不阻断帧结果
            return None
        return getattr(view, "selected", None)


@dataclass(frozen=True, slots=True)
class _FusedStub:
    asset_id: str
    score: float
    channels: Mapping[str, int]


def _root_from_row(row: MemorySourceSearchHit) -> str:
    if ":group:" in row.object_id:
        return row.object_id.rsplit(":group:", 1)[0]
    return ""


def _as_float(value: object) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _joined(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence):
        return " ".join(str(item) for item in value if str(item).strip())
    return str(value) if value not in (None, "") else ""


def _entity_names(value: object) -> list[str]:
    if isinstance(value, str):
        return [value] if value else []
    if not isinstance(value, Sequence):
        return []
    return [getattr(item, "name", str(item)) for item in value if str(getattr(item, "name", item))]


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


def _root_exact_fields(
    view: VideoAssetView, needle: str, allowed: set[str]
) -> tuple[str, ...]:
    fields: list[str] = []
    values = {
        "video_caption": view.native.get("caption", ""),
        "video_short_caption": view.native.get("short_caption", ""),
        "video_transcript": view.native.get("transcript", ""),
        "video_ocr": view.native.get("ocr_text", ""),
        "video_tags": _joined(view.native.get("tags")),
        "video_entities": _joined(view.native.get("entities")),
    }
    for field_type, value in values.items():
        if allowed and field_type not in allowed:
            continue
        if value and needle in normalize_text(str(value)):
            fields.append(field_type)
    return tuple(dict.fromkeys(fields))


__all__ = [
    "SearchVideoMemories",
    "VideoCandidate",
    "VideoRecallResult",
    "segment_witnesses_for_group",
]
