"""统一 image/video 搜索的集成断言。

覆盖 P4b 的结果契约：事件路径零视觉调用且返回与图片事件同构的组内容；资产路径
只返回**关键帧**（同一 root 的多个关键帧不合并）；image-only 不混视频帧；
``same_segment`` 需要真实定位范围内的片段 witness、续页令牌绑定 scope 与代际。

这些用例用确定性假件构造通道与读取视图，不依赖真模型或 Qdrant。
"""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pytest

from sentrix.application.assistant.read_memory import ReadMemory, ReadMemoryRequest
from sentrix.application.memories.search_events import SearchEventDocuments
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
    IMAGE_EVENT_DOCUMENT,
    VIDEO_ASSET,
    VIDEO_GROUP,
    VIDEO_KEYFRAME,
    MemoryObjectRef,
    ObjectKind,
)
from sentrix.domain.media.models import MediaType
from sentrix.domain.media.scenes import KEYFRAME_DERIVED_KIND
from sentrix.domain.retrieval.memory_search import (
    RANKING_PROTOCOL_VERSION,
    ChannelReport,
    ChannelStatus,
    ConditionScope,
    MatchMode,
    SearchFilters,
    SearchGranularity,
    SearchRequest,
    decode_continuation,
    encode_continuation,
)
from sentrix.domain.retrieval.models import ChannelTrace

SCOPE = "s"


def _ref(
    kind: ObjectKind,
    object_id: str,
    source_kind: str,
    *,
    root: str = "",
    locator=None,
) -> MemoryObjectRef:
    return MemoryObjectRef(
        object_kind=kind,
        scope_id=SCOPE,
        object_id=object_id,
        source_kind=source_kind,
        root_asset_id=root,
        native_locator=dict(locator or {}),
        read_fingerprint="fp" if source_kind != IMAGE_ASSET else "",
    )


def _frame_ref(frame_id: str, root: str, seconds: float | None) -> MemoryObjectRef:
    return MemoryObjectRef(
        object_kind=ObjectKind.ASSET,
        scope_id=SCOPE,
        object_id=frame_id,
        source_kind=VIDEO_KEYFRAME,
        root_asset_id=root,
        native_locator={"video_id": root, "frame_id": frame_id, "timestamp_sec": seconds},
        read_fingerprint=f"fp-{frame_id}",
    )


def _frame(
    frame_id: str,
    root: str,
    seconds: float | None,
    *,
    group_id: str = "v1:group:1",
    valid: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        ref=_frame_ref(frame_id, root, seconds),
        frame_id=frame_id,
        video_id=root,
        timestamp_sec=seconds,
        file_name=f"{frame_id}.jpg",
        path=f"/media/{root}/{frame_id}.jpg",
        media_type="image",
        status="ready" if valid else "failed",
        content_sha256=f"sha-{frame_id}",
        source_frame_index=None,
        scene_index=None,
        scene_ids=(),
        group_ids=(group_id,),
        occurrences=(),
        valid=valid,
        stale_reason="",
    )


def _occurrence() -> SimpleNamespace:
    return SimpleNamespace(
        face_instance_id="face1",
        person_id="p1",
        label="人物…p1",
        name="张三",
        identity_state="confirmed",
        description="",
        evidence_refs=(),
    )


def _group_view(
    group_id: str = "v1:group:1",
    frames=(),
    *,
    root: str = "v1",
    caption: str = "海边散步",
    short_caption: str = "海边",
) -> SimpleNamespace:
    if not frames:
        frames = (
            _frame("f1", root, 0.0, group_id=group_id),
            _frame("f2", root, 2.0, group_id=group_id),
        )
    return SimpleNamespace(
        ref=_ref(
            ObjectKind.EVENT,
            group_id,
            VIDEO_GROUP,
            root=root,
            locator={"video_id": root, "group_id": group_id},
        ),
        video_id=root,
        group_id=group_id,
        group_index=1,
        selection_group=None,
        status="complete",
        caption=caption,
        short_caption=short_caption,
        ocr_text="",
        tags=("海边",),
        entities=("沙滩",),
        first_frame_sec=0.0,
        last_frame_sec=4.0,
        signature=(),
        frames=tuple(frames),
        scene_ids=(),
        segment_ids=(),
        segments=(),
        occurrences=(_occurrence(),),
        native={},
        time=SimpleNamespace(
            captured_at=datetime(2026, 1, 1, 12, 0, 0),
            recorded_at=None,
            relative_start_sec=0.0,
            relative_end_sec=4.0,
            event_time_start=None,
            event_time_end=None,
            basis="source_video_seconds",
        ),
        place=SimpleNamespace(
            captured_location="",
            resolved_place="三亚",
            scene_place="海边",
            precision="city",
            inherited_gps=False,
        ),
        read_fingerprint="fp-group",
        stale_reason="",
    )


def _asset_view(root: str = "v1", groups=()) -> SimpleNamespace:
    groups = tuple(groups) or (_group_view(root=root),)
    frames = tuple(frame for group in groups for frame in group.frames)
    return SimpleNamespace(
        ref=_ref(ObjectKind.ASSET, root, VIDEO_ASSET, root=root),
        video_id=root,
        native={"caption": "", "short_caption": "", "transcript": "", "ocr_text": ""},
        status="complete",
        audio_status="ok",
        processing_version="v1",
        groups=groups,
        frames=frames,
        segments=(),
        scene_ids=(),
        occurrences=(),
        time=SimpleNamespace(captured_at=datetime(2026, 1, 1, 12, 0, 0)),
        place=SimpleNamespace(
            captured_location="", resolved_place="三亚", scene_place=""
        ),
        read_fingerprint="fp-video",
        stale_reason="",
    )


def _compiled(
    request: SearchRequest,
    *,
    media: tuple[MediaType, ...],
    eligible_assets: frozenset[str] | None = None,
    eligible_events: frozenset[str] | None = frozenset(),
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
        eligible_events=eligible_events,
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
    """确定性读取视图：group/asset/frame 分别缓存，`asset()` 只服务图片观察。"""

    def __init__(self, *, group=None, asset=None, groups=(), assets=(), frames=()):
        self._group = group
        self._asset_view = asset
        self._groups = {item.group_id: item for item in groups}
        self._assets = {item.video_id: item for item in assets}
        self._frames = {item.frame_id: item for item in frames}

    def video_group(self, group_id, *, scope_id, video_id=""):
        if self._group is not None:
            return self._group
        return self._groups.get(group_id)

    def video_asset(self, video_id, *, scope_id):
        return self._assets.get(video_id)

    def video_frame(self, frame_id, *, scope_id):
        return self._frames.get(frame_id)

    def asset(self, asset_id, *, scope_id):
        return self._asset_view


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


def test_event_path_never_calls_visual_and_returns_group_contract() -> None:
    group = _group_view()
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
                    source_kind="video_group",
                    lexical_rank=1,
                    field_type="group_caption",
                    locator={"video_id": "v1", "group_id": "v1:group:1"},
                )
            ]
        ),
        views=_Views(groups=(group,)),
        assets=_Assets({}),
        retrieval=spy,
    )

    result = searcher.event_hits(compiled, scope_id=SCOPE)

    assert spy.calls == 0
    assert len(result.hits) == 1
    hit = result.hits[0]
    assert hit.ref.source_kind == VIDEO_GROUP
    assert hit.ref.object_kind is ObjectKind.EVENT
    assert hit.root_asset_id == "v1"
    content = hit.content
    assert content["title"] == "海边"
    assert content["short_summary"] == "海边"
    assert content["summary"] == "海边散步"
    assert "视频场景" not in (
        str(content["title"]) + str(content["summary"]) + str(content["short_summary"])
    )
    assert content["time"]["capture_start"].startswith("2026-01-01")
    assert content["time"]["relative_start_sec"] == 0.0
    assert content["time"]["relative_end_sec"] == 4.0
    assert content["place"]["display_place"] == "三亚"
    assert content["members"], "组内关键帧必须作为成员返回"
    member = content["members"][0]
    assert member["asset_id"] == "f1"
    assert member["timestamp_sec"] == 0.0
    assert member["ref"]["source_kind"] == VIDEO_KEYFRAME
    assert content["participants"][0]["name"] == "张三"
    assert "caption" in content["coverage"]["fields"]
    assert content["source_kind"] == VIDEO_GROUP
    assert content["root_asset_id"] == "v1"
    assert content["locator"]["group_id"] == "v1:group:1"
    assert "group_caption" in hit.matched_fields


def test_asset_hits_return_keyframes_and_keep_multiple_per_root() -> None:
    frame1 = _frame("f1", "v1", 0.0)
    frame2 = _frame("f2", "v1", 2.0)
    group = _group_view(frames=(frame1, frame2))
    video_view = _asset_view("v1", (group,))
    request = SearchRequest(query="海边", modalities=("video",))
    compiled = _compiled(
        request,
        media=(MediaType.VIDEO,),
        eligible_assets=frozenset({"v1"}),
        video_roots=frozenset({"v1"}),
    )
    visual = SimpleNamespace(
        hits=[
            SimpleNamespace(asset_id="f1", channels={"visual_ann": 2}, raw_scores={}),
            SimpleNamespace(asset_id="f2", channels={"visual_ann": 1}, raw_scores={}),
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
                media_type=MediaType.IMAGE,
                parent_asset_id="v1",
                derived_kind=KEYFRAME_DERIVED_KIND,
            ),
            "f2": SimpleNamespace(
                media_type=MediaType.IMAGE,
                parent_asset_id="v1",
                derived_kind=KEYFRAME_DERIVED_KIND,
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
                    object_id="v1:group:1",
                    root_asset_id="v1",
                    source_kind="video_group",
                    lexical_rank=3,
                    field_type="group_caption",
                    locator={"video_id": "v1", "group_id": "v1:group:1"},
                ),
                SimpleNamespace(
                    object_id="v1",
                    root_asset_id="v1",
                    source_kind="video_asset",
                    lexical_rank=4,
                    field_type="video_caption",
                    locator={"video_id": "v1", "record_id": "v1"},
                ),
            ]
        ),
        views=_Views(groups=(group,), assets=(video_view,), frames=(frame1, frame2)),
        assets=assets,
        retrieval=SimpleNamespace(execute=lambda request: visual),
    )

    result = searcher.asset_hits(compiled, scope_id=SCOPE)

    assert len(result.hits) == 2, "同一 root 的多个关键帧不能被压成一个 root 候选"
    by_id = {hit.ref.object_id: hit for hit in result.hits}
    assert set(by_id) == {"f1", "f2"}
    assert all(hit.ref.source_kind == VIDEO_KEYFRAME for hit in result.hits)
    assert all(hit.ref.object_kind is ObjectKind.ASSET for hit in result.hits)
    assert all(hit.root_asset_id == "v1" for hit in result.hits)
    for hit in result.hits:
        content = hit.content
        assert content["source_kind"] == VIDEO_KEYFRAME
        assert content["root_asset_id"] == "v1"
        assert content["source_timestamp_sec"] is not None
        assert content["file_name"]
        assert content["path"]
        assert any(ref.resolved_source_kind == VIDEO_GROUP for ref in hit.related)
        assert any(
            ref.object_id == "v1" and ref.resolved_source_kind == VIDEO_ASSET
            for ref in hit.related
        )
    # 组文本命中代表帧 f1；root 级文本也映射到 f1 但不额外加票。
    assert by_id["f1"].channels["lexical"] == 3
    # 多帧命中只取最好的视觉名次。
    assert by_id["f1"].channels["visual_ann"] == 2
    assert by_id["f2"].channels["visual_ann"] == 1
    assert by_id["f1"].match_location == "group"


def test_exact_asset_hits_map_matched_groups_to_keyframes() -> None:
    frame1 = _frame("f1", "v1", 0.0, group_id="v1:group:1")
    frame2 = _frame("f2", "v1", 6.0, group_id="v1:group:2")
    group1 = _group_view("v1:group:1", (frame1,), caption="海边散步")
    group2 = _group_view("v1:group:2", (frame2,), caption="海边日落")
    video_view = _asset_view("v1", (group1, group2))
    request = SearchRequest(
        query="海边",
        modalities=("video",),
        granularity=SearchGranularity.ASSET,
        match=MatchMode.EXACT,
    )
    compiled = _compiled(
        request,
        media=(MediaType.VIDEO,),
        video_roots=frozenset({"v1"}),
    )
    searcher = SearchVideoMemories(
        views=_Views(
            groups=(group1, group2),
            assets=(video_view,),
            frames=(frame1, frame2),
        ),
        assets=_Assets({}),
    )

    result = searcher.exact_asset_hits(compiled, scope_id=SCOPE)

    assert len(result.hits) == 2, "每个真实匹配组一条关键帧结果"
    assert {hit.ref.object_id for hit in result.hits} == {"f1", "f2"}
    assert all(hit.ref.source_kind == VIDEO_KEYFRAME for hit in result.hits)
    assert all(hit.root_asset_id == "v1" for hit in result.hits)
    assert all("group_caption" in hit.matched_fields for hit in result.hits)


def test_condition_asset_hits_return_keyframe_not_root() -> None:
    frame = _frame("f1", "v1", 0.0)
    group = _group_view(frames=(frame,))
    video_view = _asset_view("v1", (group,))
    request = SearchRequest(query="", filters=SearchFilters(media_types=("video",)))
    compiled = _compiled(
        request,
        media=(MediaType.VIDEO,),
        video_roots=frozenset({"v1"}),
    )
    searcher = SearchVideoMemories(
        views=_Views(groups=(group,), assets=(video_view,), frames=(frame,)),
        assets=_Assets({}),
    )

    result = searcher.condition_asset_hits(compiled, scope_id=SCOPE)

    assert len(result.hits) == 1
    hit = result.hits[0]
    assert hit.ref.source_kind == VIDEO_KEYFRAME
    assert hit.ref.object_id == "f1"
    assert hit.root_asset_id == "v1"
    assert hit.content["source_timestamp_sec"] == 0.0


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


class _EventTypeRepo:
    def __init__(self, types):
        self._types = types

    def get(self, event_id):
        if event_id not in self._types:
            return None
        return SimpleNamespace(source_type=self._types[event_id])

    def events_for_observations(self, observation_ids):
        return {}


class _EventDocRepo:
    def __init__(self, documents, hits):
        self._documents = documents
        self._hits = hits

    def search_terms(self, text, *, scope_id, limit, eligible_event_ids=None):
        return tuple(self._hits)

    def canonical_event_id(self, event_id):
        return event_id, ""

    def active_for_events(self, event_ids):
        return {eid: self._documents[eid] for eid in event_ids if eid in self._documents}

    def count_active(self, scope_id):
        return len(self._documents)


def _event_document(event_id: str, *, title: str, short: str = "", summary: str = ""):
    return SimpleNamespace(
        id=f"doc_{event_id}",
        event_id=event_id,
        revision=1,
        title=title,
        short_summary=short,
        summary=summary,
        content_items=(),
        participants=(),
        members=(),
        place=SimpleNamespace(physical_locations=(), admin_district="", scene=()),
    )


def _image_event_view():
    ref = MemoryObjectRef(
        object_kind=ObjectKind.EVENT,
        scope_id=SCOPE,
        object_id="evt_img",
        document_id="doc_evt_img",
        document_revision=1,
        source_kind=IMAGE_EVENT_DOCUMENT,
        read_fingerprint="",
    )
    return SimpleNamespace(
        ref=ref,
        title="海边婚礼",
        event_type="wedding",
        summary="海边婚礼正文",
        short_summary="海边",
        summary_state="ready",
        summary_source="event_summary",
        stale_reason="",
        content_items=(),
        members=(),
        people=(),
        time=SimpleNamespace(
            capture_start=None,
            capture_end=None,
            precision="unknown",
            occurrence_time=None,
            occurrence_time_state="unknown",
            display_time="",
        ),
        place=SimpleNamespace(
            display_place="",
            physical_locations=(),
            scene=(),
            admin_district="",
            conflict=False,
        ),
        coverage=SimpleNamespace(included_members=0, excluded_members=0),
    )


class _EventViews:
    def __init__(self):
        self._image = _image_event_view()

    def event(self, event_id, *, scope_id):
        if event_id == "evt_scene":
            raise AssertionError("video_scene 不得进入图片事件读取路径")
        return self._image


class _EventCompiler:
    def __init__(self, documents):
        self._documents = documents
        self.aliases = SimpleNamespace()

    def scope_events(self, scope_id):
        return tuple(self._documents)


def test_semantic_image_event_search_excludes_video_scene_documents() -> None:
    documents = {
        "evt_scene": _event_document("evt_scene", title="海边场景"),
        "evt_img": _event_document("evt_img", title="海边婚礼"),
    }
    hits = [
        SimpleNamespace(
            event_id="evt_scene",
            score=3.0,
            matched_fields=("summary",),
            evidence_refs=(),
            content_observation_ids=(),
        ),
        SimpleNamespace(
            event_id="evt_img",
            score=2.0,
            matched_fields=("summary",),
            evidence_refs=(),
            content_observation_ids=(),
        ),
    ]
    search = SearchEventDocuments(
        documents=_EventDocRepo(documents, hits),
        events=_EventTypeRepo({"evt_scene": "video_scene", "evt_img": ""}),
    )

    outcome = search.search(query="海边", scope_id=SCOPE, limit=10)

    assert [result.event_id for result in outcome.results] == ["evt_img"]


def test_image_event_exact_and_condition_skip_video_scene_documents() -> None:
    documents = [
        _event_document("evt_scene", title="海边场景"),
        _event_document("evt_img", title="海边婚礼", short="海边"),
    ]
    searcher = SearchMemories(
        retrieval=None,
        lexical=None,
        observations=None,
        events=_EventTypeRepo({"evt_scene": "video_scene", "evt_img": ""}),
        event_search=None,
        views=_EventViews(),
        versions=_Versions(),
        compiler=_EventCompiler(documents),
        assets=None,
        video=None,
    )
    exact_request = SearchRequest(
        query="海边", modalities=("image",), match=MatchMode.EXACT
    )
    exact = searcher._exact_events(
        _compiled(exact_request, media=(MediaType.IMAGE,), eligible_events=None),
        scope_id=SCOPE,
    )
    assert [hit.ref.object_id for hit in exact.hits] == ["evt_img"]

    condition_request = SearchRequest(query="", filters=SearchFilters(media_types=("image",)))
    condition = searcher._condition_events(
        _compiled(condition_request, media=(MediaType.IMAGE,), eligible_events=None),
        scope_id=SCOPE,
    )
    assert [hit.ref.object_id for hit in condition.hits] == ["evt_img"]


class _SceneReadViews:
    def __init__(self):
        self.scene = SimpleNamespace(
            ref=_ref(
                ObjectKind.EVENT,
                "evt_scene",
                VIDEO_SCENE,
                root="v1",
                locator={"video_id": "v1", "scene_id": "evt_scene"},
            ),
            video_id="v1",
            scene_id="evt_scene",
            scene_index=1,
            title="视频场景 1",
            summary="视频场景 · 0.0s~0.7s",
            event_type="视频场景",
            frames=(),
            group_ids=("v1:group:1",),
            segment_ids=(),
            segments=(),
            occurrences=(),
            native={},
            read_fingerprint="fp-scene",
            group_captions=(
                SimpleNamespace(
                    group_id="v1:group:1",
                    group_index=1,
                    caption="海边散步",
                    short_caption="海边",
                    ocr_text="",
                    first_frame_sec=0.0,
                    last_frame_sec=4.0,
                ),
            ),
            content_items=(),
            stale_reason="",
            time=SimpleNamespace(
                captured_at=datetime(2026, 1, 1, 12, 0, 0),
                recorded_at=None,
                relative_start_sec=0.0,
                relative_end_sec=0.7,
                event_time_start=None,
                event_time_end=None,
                basis="source_video_seconds",
            ),
            place=SimpleNamespace(
                resolved_place="三亚",
                captured_location="",
                scene_place="",
                precision="city",
                inherited_gps=False,
            ),
        )

    def event_source_kind(self, event_id):
        return VIDEO_SCENE

    def video_scene(self, scene_id, *, scope_id):
        return self.scene if scene_id == "evt_scene" else None


def test_read_memory_routes_mislabeled_video_scene_ref_to_scene() -> None:
    views = _SceneReadViews()
    mislabeled = MemoryObjectRef(
        object_kind=ObjectKind.EVENT,
        scope_id=SCOPE,
        object_id="evt_scene",
        document_id="doc_evt_scene",
        document_revision=1,
        source_kind=IMAGE_EVENT_DOCUMENT,
        read_fingerprint="",
    )

    result = ReadMemory(views=views).execute(  # type: ignore[arg-type]
        ReadMemoryRequest(
            object_kind=ObjectKind.EVENT,
            object_id="evt_scene",
            scope_id=SCOPE,
            handle_ref=mislabeled,
        )
    )

    assert result.ok, result.reason
    payload = dict(result.payload)
    assert payload["source_kind"] == VIDEO_SCENE
    assert payload["video_id"] == "v1"
    assert payload["title"] == "海边"
    assert payload["summary"] == "海边散步"
    assert payload["time"]["relative_start_sec"] == 0.0
    assert payload["ref"]["source_kind"] == VIDEO_SCENE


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
                    ref=_ref(ObjectKind.ASSET, "f1", VIDEO_KEYFRAME, root="v1"),
                    root_asset_id="v1",
                    score=1.0 / 61,
                    channels={"video_source_text": 1},
                    content={"video_id": "v1", "source_timestamp_sec": 0.0},
                    match_location="frame",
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


def test_mixed_assets_return_one_ranked_list_of_images_and_keyframes() -> None:
    request = SearchRequest(
        query="海边",
        modalities=("image", "video"),
        granularity=SearchGranularity.ASSET,
        limit=10,
    )
    compiled = _compiled(
        request,
        media=(MediaType.IMAGE, MediaType.VIDEO),
        eligible_assets=frozenset({"img1", "v1"}),
        video_roots=frozenset({"v1"}),
    )
    memories, retrieval, video = _mixed_memories(compiled, image_view=_image_view())

    result = memories.execute(request, scope_id=SCOPE)

    assert retrieval.calls == 1 and video.calls == 1
    assert len(result.hits) == 2
    assert {hit.ref.source_kind for hit in result.hits} == {
        IMAGE_ASSET,
        VIDEO_KEYFRAME,
    }
    assert all(hit.ranking_details for hit in result.hits)


def test_image_only_does_not_include_video_candidates() -> None:
    request = SearchRequest(
        query="海边",
        modalities=("image",),
        granularity=SearchGranularity.ASSET,
        limit=10,
    )
    compiled = _compiled(
        request,
        media=(MediaType.IMAGE,),
        eligible_assets=frozenset({"img1"}),
    )
    memories, retrieval, video = _mixed_memories(compiled, image_view=_image_view())

    result = memories.execute(request, scope_id=SCOPE)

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
