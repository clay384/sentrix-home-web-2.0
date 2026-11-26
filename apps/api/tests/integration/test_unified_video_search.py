"""统一 image/video 搜索的集成断言。

覆盖 P4 验收里的关键行为：事件路径零视觉调用、image-only 不混视频帧、video-only
资产都是 root 视频、mixed 只有一条总榜、同一视频多帧不加票、``same_segment`` 需要
真实定位范围内的片段 witness、续页令牌绑定 scope 与代际。

这些用例用确定性假件构造通道与读取视图，不依赖真模型或 Qdrant。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sentrix.application.retrieval.compile_memory_query import CompiledQuery
from sentrix.application.retrieval.retrieve_evidence import EvidenceHit, EvidenceResult
from sentrix.application.retrieval.search_memories import SearchMemories
from sentrix.application.retrieval.search_video_memories import (
    SearchVideoMemories,
    VideoCandidate,
    VideoRecallResult,
    segment_witnesses_for_group,
)
from sentrix.domain.media.memory_refs import (
    IMAGE_ASSET,
    VIDEO_ASSET,
    VIDEO_GROUP,
    VIDEO_KEYFRAME,
    MemoryObjectRef,
    ObjectKind,
)
from sentrix.domain.media.models import MediaType
from sentrix.domain.retrieval.memory_search import (
    RANKING_PROTOCOL_VERSION,
    ChannelReport,
    ChannelStatus,
    ConditionScope,
    SearchGranularity,
    SearchRequest,
    decode_continuation,
    encode_continuation,
)
from sentrix.domain.retrieval.models import ChannelTrace


def _ref(kind: ObjectKind, object_id: str, source_kind: str, *, root: str = "") -> MemoryObjectRef:
    return MemoryObjectRef(
        object_kind=kind,
        scope_id="s",
        object_id=object_id,
        source_kind=source_kind,
        root_asset_id=root,
        read_fingerprint="fp" if source_kind != IMAGE_ASSET else "",
    )


def _compiled(
    request: SearchRequest,
    *,
    media: tuple[MediaType, ...],
    eligible_assets: frozenset[str] | None = None,
    video_roots: frozenset[str] | None = None,
    video_groups: frozenset[str] | None = None,
    segment_witnesses=None,
) -> CompiledQuery:
    return CompiledQuery(
        request=request,
        query=request.query.strip(),
        has_content=bool(request.query.strip()),
        media=media,
        eligible_assets=eligible_assets,
        eligible_events=frozenset(),
        video_roots=video_roots,
        video_groups=video_groups,
        segment_witnesses=segment_witnesses or {},
    )


class _Source:
    def __init__(self, rows, total: int = 1):
        self.rows = rows
        self.total = total

    def search(self, query, *, scope_id, source_kinds=(), field_types=(), object_kinds=(), limit=50):
        return tuple(self.rows)

    def count(self, scope_id):
        return self.total


class _Views:
    def __init__(self, group=None, asset=None):
        self._group = group
        self._asset = asset

    def video_group(self, group_id, *, scope_id, video_id=""):
        return self._group

    def video_asset(self, video_id, *, scope_id):
        return self._asset

    def asset(self, asset_id, *, scope_id):
        return self._asset


class _Assets:
    def __init__(self, mapping, eligible=None):
        self._mapping = mapping
        self._eligible = eligible or mapping

    def get(self, asset_id):
        return self._mapping.get(asset_id)

    def get_many(self, asset_ids):
        return {aid: self._mapping[aid] for aid in asset_ids if aid in self._mapping}


class _SpyVisual:
    def __init__(self):
        self.calls = 0

    def execute(self, request):
        self.calls += 1
        raise AssertionError("event 路径不得调用视觉通道")


def _group_view():
    return SimpleNamespace(
        ref=_ref(ObjectKind.EVENT, "v1:group:1", VIDEO_GROUP, root="v1"),
        video_id="v1",
        group_id="v1:group:1",
        caption="海边散步",
        short_caption="海边",
        ocr_text="",
        tags=(),
        entities=(),
        first_frame_sec=0.0,
        last_frame_sec=4.0,
        status="complete",
        stale_reason="",
        frames=(),
        segments=(),
    )


def test_event_path_never_calls_visual() -> None:
    request = SearchRequest(query="海边", modalities=("video",))
    compiled = _compiled(
        request,
        media=(MediaType.VIDEO,),
        video_roots=frozenset({"v1"}),
        video_groups=frozenset({"v1:group:1"}),
    )
    spy = _SpyVisual()
    searcher = SearchVideoMemories(
        source_search=_Source(
            [
                SimpleNamespace(
                    object_id="v1:group:1",
                    root_asset_id="v1",
                    lexical_rank=1,
                    field_type="group_caption",
                )
            ]
        ),
        views=_Views(group=_group_view()),
        assets=_Assets({}),
        retrieval=spy,
    )

    result = searcher.event_hits(compiled, scope_id="s")

    assert spy.calls == 0
    assert len(result.hits) == 1
    assert result.hits[0].ref.source_kind == VIDEO_GROUP
    assert result.hits[0].root_asset_id == "v1"


def test_video_assets_map_to_roots_and_frames_add_no_extra_vote() -> None:
    request = SearchRequest(query="海边", modalities=("video",))
    compiled = _compiled(
        request,
        media=(MediaType.VIDEO,),
        eligible_assets=frozenset({"v1"}),
        video_roots=frozenset({"v1"}),
    )
    video_ref = _ref(ObjectKind.ASSET, "v1", VIDEO_ASSET, root="v1")
    video_view = SimpleNamespace(
        ref=video_ref,
        video_id="v1",
        status="complete",
        audio_status="ok",
        native={"caption": "", "short_caption": "", "transcript": ""},
        groups=(),
        segments=(),
        stale_reason="",
        time=SimpleNamespace(captured_at=None),
    )
    visual = SimpleNamespace(
        hits=[
            SimpleNamespace(asset_id="f1", channels={"visual_ann": 1}, raw_scores={}),
            SimpleNamespace(asset_id="f2", channels={"visual_ann": 2}, raw_scores={}),
            SimpleNamespace(asset_id="v1", channels={"visual_ann": 5}, raw_scores={}),
            SimpleNamespace(asset_id="img", channels={"visual_ann": 1}, raw_scores={}),
        ],
        backend="sqlite_exact",
        degraded=False,
        degraded_reason="",
    )
    assets = _Assets(
        {
            "f1": SimpleNamespace(
                media_type=MediaType.IMAGE, parent_asset_id="v1", derived_kind="video_keyframe"
            ),
            "f2": SimpleNamespace(
                media_type=MediaType.IMAGE, parent_asset_id="v1", derived_kind="video_keyframe"
            ),
            "v1": SimpleNamespace(
                media_type=MediaType.VIDEO, parent_asset_id=None, derived_kind=None
            ),
            "img": SimpleNamespace(
                media_type=MediaType.IMAGE, parent_asset_id=None, derived_kind=None
            ),
        }
    )
    searcher = SearchVideoMemories(
        source_search=_Source(
            [
                SimpleNamespace(
                    object_id="v1",
                    root_asset_id="v1",
                    lexical_rank=4,
                    field_type="segment_transcript",
                )
            ]
        ),
        views=_Views(asset=video_view),
        assets=assets,
        retrieval=SimpleNamespace(execute=lambda request: visual),
    )

    result = searcher.asset_hits(compiled, scope_id="s")

    assert len(result.hits) == 1, "帧与整片必须归并成一个 root 候选"
    hit = result.hits[0]
    assert hit.ref.source_kind == VIDEO_ASSET
    assert hit.root_asset_id == "v1"
    # 多帧命中只取最好的名次，不累加票数。
    assert hit.channels["visual_ann"] == 1
    assert hit.match_location == "frame"


def test_image_only_rejects_derived_video_sources() -> None:
    request = SearchRequest(query="海边", modalities=("image",))
    compiled = _compiled(request, media=(MediaType.IMAGE,))
    searcher = SearchMemories(
        retrieval=None,
        lexical=None,
        observations=None,
        events=None,
        event_search=None,
        views=None,
        versions=None,
        compiler=None,
        assets=None,
        video=None,
    )
    keyframe = SimpleNamespace(
        ref=_ref(ObjectKind.ASSET, "f1", VIDEO_KEYFRAME, root="v1"),
        media_type="image",
        captured_at=None,
        selected=None,
        place=None,
    )
    video = SimpleNamespace(
        ref=_ref(ObjectKind.ASSET, "v1", VIDEO_ASSET, root="v1"),
        media_type="video",
        captured_at=None,
        selected=None,
        place=None,
    )
    assert searcher._asset_passes(compiled, keyframe) is False
    assert searcher._asset_passes(compiled, video) is False


class _MixedRetrieval:
    def __init__(self):
        self.calls = 0

    def execute(self, request):
        self.calls += 1
        return EvidenceResult(
            hits=(
                EvidenceHit(
                    asset_id="img1",
                    score=2.5 / 61,
                    channels={"visual_ann": 1},
                    raw_scores={"visual_ann": 0.9},
                ),
            ),
            backend="sqlite_exact",
            degraded=False,
            channel_trace=(ChannelTrace(channel="visual_ann", status="ok", candidate_count=1, latency_ms=0.0),),
        )


class _MixedVideo:
    def __init__(self):
        self.calls = 0

    def asset_hits(self, compiled, *, scope_id, limit=20):
        self.calls += 1
        return VideoRecallResult(
            hits=(
                VideoCandidate(
                    ref=_ref(ObjectKind.ASSET, "v1", VIDEO_ASSET, root="v1"),
                    root_asset_id="v1",
                    score=1.0 / 61,
                    channels={"video_source_text": 1},
                    content={"video_id": "v1"},
                    match_location="unknown",
                ),
            ),
            channels=(ChannelReport("video_source_text", ChannelStatus.OK, candidate_count=1),),
            candidate_count=1,
        )


class _Versions:
    def cacheable(self, scope_id):
        return True

    def get(self, scope_id):
        return SimpleNamespace(
            content_generation=1, index_generations={"memory_source_search": 2}
        )


class _Compiler:
    def __init__(self, compiled):
        self._compiled = compiled
        self.aliases = SimpleNamespace()

    def compile(self, request, *, scope_id):
        return self._compiled

    def scope_assets(self, scope_id):
        return ()

    def scope_events(self, scope_id):
        return ()


def _image_view():
    return SimpleNamespace(
        ref=_ref(ObjectKind.ASSET, "img1", IMAGE_ASSET),
        media_type="image",
        captured_at=None,
        selected=None,
        place=None,
        occurrences=(),
        file_name="img1.jpg",
        captured_location="",
        event_refs=(),
        stale_reason="",
    )


def _mixed_memories(compiled, *, image_view):
    retrieval = _MixedRetrieval()
    video = _MixedVideo()
    memories = SearchMemories(
        retrieval=retrieval,
        lexical=None,
        observations=None,
        events=None,
        event_search=None,
        views=_Views(asset=image_view),
        versions=_Versions(),
        compiler=_Compiler(compiled),
        assets=_Assets(
            {
                "img1": SimpleNamespace(
                    media_type=MediaType.IMAGE, parent_asset_id=None, derived_kind=None
                ),
                "v1": SimpleNamespace(
                    media_type=MediaType.VIDEO, parent_asset_id=None, derived_kind=None
                ),
            }
        ),
        video=video,
    )
    return memories, retrieval, video


def test_mixed_assets_return_one_ranked_list() -> None:
    request = SearchRequest(query="海边", modalities=("image", "video"), limit=10)
    compiled = _compiled(
        request,
        media=(MediaType.IMAGE, MediaType.VIDEO),
        eligible_assets=frozenset({"img1", "v1"}),
        video_roots=frozenset({"v1"}),
    )
    memories, retrieval, video = _mixed_memories(compiled, image_view=_image_view())

    result = memories.execute(request, scope_id="s")

    assert retrieval.calls == 1 and video.calls == 1
    assert len(result.hits) == 2
    assert {hit.ref.source_kind for hit in result.hits} == {IMAGE_ASSET, VIDEO_ASSET}
    assert all(hit.ranking_details for hit in result.hits)


def test_image_only_does_not_include_video_candidates() -> None:
    request = SearchRequest(query="海边", modalities=("image",), limit=10)
    compiled = _compiled(
        request,
        media=(MediaType.IMAGE,),
        eligible_assets=frozenset({"img1"}),
    )
    memories, retrieval, video = _mixed_memories(compiled, image_view=_image_view())

    result = memories.execute(request, scope_id="s")

    assert retrieval.calls == 1
    assert video.calls == 0
    assert [hit.ref.source_kind for hit in result.hits] == [IMAGE_ASSET]


def test_same_segment_requires_real_located_witness() -> None:
    group = SimpleNamespace(
        first_frame_sec=0.0,
        last_frame_sec=10.0,
        segments=[
            SimpleNamespace(segment_id="seg_in", video_start_sec=2.0, video_end_sec=4.0),
            SimpleNamespace(segment_id="seg_out", video_start_sec=12.0, video_end_sec=14.0),
        ],
    )
    assert segment_witnesses_for_group(group) == ("seg_in",)

    without_video = SearchRequest(
        query="海边", modalities=("image",), condition_scope=ConditionScope.SAME_SEGMENT
    )
    assert "unsupported_condition_scope:same_segment_without_video" in without_video.unsupported()

    as_asset = SearchRequest(
        query="海边",
        modalities=("video",),
        granularity=SearchGranularity.ASSET,
        condition_scope=ConditionScope.SAME_SEGMENT,
    )
    assert "unsupported_condition_scope:same_segment_requires_event" in as_asset.unsupported()

    video_event = SearchRequest(
        query="海边",
        modalities=("video",),
        granularity=SearchGranularity.EVENT,
        condition_scope=ConditionScope.SAME_SEGMENT,
    )
    assert video_event.unsupported() == ()


def test_continuation_binds_scope_and_generation() -> None:
    token = encode_continuation(
        offset=5,
        query_hash="h",
        candidate_pool=10,
        scope_id="s",
        granularity="event",
        modalities=("image", "video"),
        ranking_protocol=RANKING_PROTOCOL_VERSION,
        content_generation=3,
        index_generation=4,
    )
    assert decode_continuation(
        token,
        query_hash="h",
        scope_id="s",
        granularity="event",
        modalities=("image", "video"),
        ranking_protocol=RANKING_PROTOCOL_VERSION,
        content_generation=3,
        index_generation=4,
    ) == (5, 10)

    with pytest.raises(ValueError):
        decode_continuation(token, query_hash="h", scope_id="other")

    with pytest.raises(ValueError) as stale:
        decode_continuation(token, query_hash="h", content_generation=9)
    assert "continuation_stale" in str(stale.value)
