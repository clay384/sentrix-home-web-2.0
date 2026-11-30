"""P5：统一 Agent 的视频原生读取、交付定位与 final 软提醒。

只做纯规则/投影断言：不建库、不调模型、不抽帧。
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

from sentrix.application.assistant.read_memory import (
    ReadMemory,
    ReadMemoryRequest,
    build_video_asset_payload,
)
from sentrix.application.assistant.run_turn import RunTurn, _Session, _tool_status_text
from sentrix.application.assistant.tool_outcome import ToolOutcome
from sentrix.application.assistant.tool_reads import MemoryReadTools
from sentrix.application.assistant.tools import AssistantToolbox
from sentrix.application.memories.read_memory_view import AssetReadView, EventReadView
from sentrix.application.memories.video_memory_view import (
    VideoAssetView,
    VideoContentItemView,
    VideoFrameView,
    VideoGroupCaptionView,
    VideoGroupView,
    VideoMemoryViews,
    VideoObservationView,
    VideoOccurrenceView,
    VideoPlaceView,
    VideoSceneView,
    VideoTimeView,
)
from sentrix.domain.assistant.evidence_ledger import (
    EvidenceLedger,
    EvidenceRequirement,
    EvidenceType,
    RequirementValueType,
)
from sentrix.domain.assistant.profile import DEFAULT_PROFILE
from sentrix.domain.assistant.result_set import ResultSet
from sentrix.domain.assistant.task_state import TaskState, ToolCallRecord
from sentrix.domain.media.memory_refs import MemoryObjectRef, ObjectKind, ReadViewStamp
from sentrix.domain.media.models import Asset, AssetStatus, MediaType
from sentrix.domain.memories.events import EventCoverage, EventPlaceProjection, EventTimeProjection
from sentrix.domain.retrieval.memory_search import SearchHit

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SCOPE = "s"


def _asset(
    asset_id: str,
    *,
    media_type: MediaType,
    file_name: str,
    parent: str | None = None,
    derived: str | None = None,
    timestamp: float | None = None,
) -> Asset:
    return Asset(
        id=asset_id,
        scope_id=SCOPE,
        file_name=file_name,
        media_type=media_type,
        path=f"/tmp/{asset_id}",
        mime_type=None,
        size_bytes=1,
        status=AssetStatus.PROCESSED,
        content_sha256=f"hash-{asset_id}",
        captured_at=NOW,
        captured_location=None,
        created_at=NOW,
        updated_at=NOW,
        parent_asset_id=parent,
        derived_kind=derived,
        source_timestamp_sec=timestamp,
    )


# ---- 预览口径：图片保持精简，视频原生完整 ---------------------------------


def test_image_preview_keeps_the_existing_caps() -> None:
    ref = MemoryObjectRef(object_kind=ObjectKind.ASSET, scope_id=SCOPE, object_id="a1")
    hit = SearchHit(
        ref=ref,
        content={"caption": "海" * 1700, "members": [{"text": "成员"}] * 13},
    )
    content = MemoryReadTools._preview_content(hit)
    assert content["preview"] is True
    assert str(content["caption"]).endswith("…")
    assert len(str(content["caption"])) == 1601
    assert content["members_truncated"] is True
    assert len(content["members"]) == 12


def test_video_native_content_is_not_silently_truncated() -> None:
    ref = MemoryObjectRef(
        object_kind=ObjectKind.EVENT,
        scope_id=SCOPE,
        object_id="video1:group:0",
        source_kind="video_group",
        root_asset_id="video1",
    )
    caption = "组" * 400
    hit = SearchHit(ref=ref, content={"caption": caption})
    content = MemoryReadTools._preview_content(hit)
    assert content["preview"] is False
    assert content["content_complete"] is True
    assert content["source_kind"] == "video_group"
    assert content["caption"] == caption


def test_oversized_video_object_returns_an_explicit_read_entry() -> None:
    ref = MemoryObjectRef(
        object_kind=ObjectKind.ASSET,
        scope_id=SCOPE,
        object_id="video1",
        source_kind="video_asset",
        root_asset_id="video1",
    )
    hit = SearchHit(ref=ref, content={"transcript": "字" * 70000})
    content = MemoryReadTools._preview_content(hit)
    assert content["content_omitted"] is True
    assert content["read_with"] == "read_memory"
    assert "不会自动截断" in str(content["read_note"])


# ---- 交付：视频事件不要求 document_id，原视频按 root 去重 ------------------


class _FakeAssets:
    def __init__(self, assets: dict[str, Asset]) -> None:
        self._assets = assets

    def get(self, asset_id: str) -> Asset | None:
        return self._assets.get(asset_id)


class _FakeResultSets:
    def __init__(self, result: ResultSet) -> None:
        self._result = result

    def get(self, result_set_id: str) -> ResultSet | None:
        return self._result if result_set_id == self._result.id else None


class _FakeReads:
    def __init__(self, refs: dict[str, MemoryObjectRef]) -> None:
        self._refs = refs

    def resolve_deliverable(self, token: str, *, scope_id: str) -> MemoryObjectRef | None:
        return self._refs.get(token)

    def label_ref(self, ref: MemoryObjectRef, *, scope_id: str) -> str:
        return f"label:{ref.object_id}"

    def label(self, entry, *, scope_id: str) -> str:
        return f"label:{entry.object_id}"


def _toolbox(refs: dict[str, MemoryObjectRef], assets: dict[str, Asset]) -> AssistantToolbox:
    result = ResultSet(
        id="rs1",
        scope_id=SCOPE,
        query="",
        asset_ids=(),
        created_at=NOW,
        entries=(),
    )
    return AssistantToolbox(
        retrieval=None,  # type: ignore[arg-type]
        assets=_FakeAssets(assets),  # type: ignore[arg-type]
        result_sets=_FakeResultSets(result),  # type: ignore[arg-type]
        people=None,  # type: ignore[arg-type]
        memory_facts=None,  # type: ignore[arg-type]
        faces=None,  # type: ignore[arg-type]
        observations=None,  # type: ignore[arg-type]
        photo_inspector=None,  # type: ignore[arg-type]
        person_crops=None,  # type: ignore[arg-type]
        reads=_FakeReads(refs),  # type: ignore[arg-type]
    )


def test_video_group_delivery_keeps_its_native_reference() -> None:
    group_ref = MemoryObjectRef(
        object_kind=ObjectKind.EVENT,
        scope_id=SCOPE,
        object_id="video1:group:0",
        source_kind="video_group",
        root_asset_id="video1",
    )
    outcome = _toolbox({"g1": group_ref}, {}).deliver("rs1", ["g1"], scope_id=SCOPE)
    assert outcome.ok
    attachment = outcome.attachments[0]
    assert attachment.object_kind == "event"
    assert attachment.event_id == "video1:group:0"
    assert attachment.document_id == ""
    assert attachment.source_kind == "video_group"
    assert attachment.root_asset_id == "video1"


def test_keyframe_delivery_keeps_source_video_and_seconds() -> None:
    frame_ref = MemoryObjectRef(
        object_kind=ObjectKind.ASSET,
        scope_id=SCOPE,
        object_id="frame1",
        source_kind="video_keyframe",
        root_asset_id="video1",
    )
    assets = {
        "frame1": _asset(
            "frame1",
            media_type=MediaType.IMAGE,
            file_name="frame1.jpg",
            parent="video1",
            derived="video_keyframe",
            timestamp=12.5,
        )
    }
    outcome = _toolbox({"f1": frame_ref}, assets).deliver("rs1", ["f1"], scope_id=SCOPE)
    attachment = outcome.attachments[0]
    assert attachment.asset_id == "frame1"
    assert attachment.source_kind == "video_keyframe"
    assert attachment.root_asset_id == "video1"
    assert attachment.source_start_sec == 12.5
    assert attachment.source_end_sec == 12.5


def test_structured_object_selection_is_not_silently_dropped() -> None:
    asset = _asset("asset_f07", media_type=MediaType.IMAGE, file_name="f07.jpg")
    ref = MemoryObjectRef(
        object_kind=ObjectKind.ASSET,
        scope_id=SCOPE,
        object_id="asset_f07",
        source_kind="image_asset",
    )
    selection = [
        {
            "kind": "asset",
            "ref_token": "rs1:photo_1",
            "object_id": "asset_f07",
        }
    ]
    outcome = _toolbox(
        {"rs1:photo_1": ref, "asset_f07": ref}, {"asset_f07": asset}
    ).deliver("rs1", selection, scope_id=SCOPE)
    assert outcome.ok
    assert outcome.observation["delivered"] == 1
    assert outcome.observation["delivery_status"] == "delivered"
    assert outcome.observation["requested_count"] == 1
    assert outcome.observation["normalized_count"] == 1
    assert outcome.attachments[0].asset_id == "asset_f07"


def test_explicit_empty_selection_is_none_requested() -> None:
    outcome = _toolbox({}, {}).deliver("rs1", [], scope_id=SCOPE)
    assert outcome.ok
    assert outcome.observation["delivery_status"] == "none_requested"
    assert outcome.observation["requested_count"] == 0
    assert outcome.observation["rejected_items"] == []


def test_nonempty_selection_cannot_end_as_successful_zero() -> None:
    outcome = _toolbox({}, {}).deliver(
        "rs1",
        [{"ref_token": "rs1:photo_9", "object_id": "asset_missing"}],
        scope_id=SCOPE,
    )
    assert not outcome.ok
    assert outcome.failure_reason == "bad_handle"
    assert outcome.observation["delivered"] == 0
    assert outcome.observation["delivery_status"] == "failed"
    assert outcome.observation["requested_count"] == 1
    assert outcome.observation["rejected_items"][0]["reason"] == "unknown_handle"


def test_conflicting_identity_clues_are_rejected_with_reason() -> None:
    first = MemoryObjectRef(
        object_kind=ObjectKind.ASSET,
        scope_id=SCOPE,
        object_id="asset_a",
        source_kind="image_asset",
    )
    second = MemoryObjectRef(
        object_kind=ObjectKind.ASSET,
        scope_id=SCOPE,
        object_id="asset_b",
        source_kind="image_asset",
    )
    assets = {
        "asset_a": _asset("asset_a", media_type=MediaType.IMAGE, file_name="a.jpg"),
        "asset_b": _asset("asset_b", media_type=MediaType.IMAGE, file_name="b.jpg"),
    }
    outcome = _toolbox(
        {"rs1:photo_1": first, "asset_b": second}, assets
    ).deliver(
        "rs1",
        [{"ref_token": "rs1:photo_1", "object_id": "asset_b"}],
        scope_id=SCOPE,
    )
    assert not outcome.ok
    assert outcome.observation["rejected_items"][0]["reason"] == "conflicting_reference"


def test_partial_selection_reports_both_delivery_and_rejection() -> None:
    ref = MemoryObjectRef(
        object_kind=ObjectKind.ASSET,
        scope_id=SCOPE,
        object_id="asset_a",
        source_kind="image_asset",
    )
    assets = {"asset_a": _asset("asset_a", media_type=MediaType.IMAGE, file_name="a.jpg")}
    outcome = _toolbox({"rs1:photo_1": ref}, assets).deliver(
        "rs1",
        ["rs1:photo_1", "rs1:photo_9"],
        scope_id=SCOPE,
    )
    assert outcome.ok
    assert outcome.observation["delivery_status"] == "partial"
    assert outcome.observation["delivered"] == 1
    assert outcome.observation["rejected_items"][0]["value"] == "rs1:photo_9"


def test_non_object_scalar_selection_is_an_explicit_invalid_selection() -> None:
    outcome = _toolbox({}, {}).deliver("rs1", 123, scope_id=SCOPE)
    assert not outcome.ok
    assert outcome.failure_reason == "invalid_selection"
    assert outcome.observation["delivery_status"] == "invalid_selection"
    assert outcome.observation["rejected_items"][0]["reason"] == (
        "unsupported_selection_type:int"
    )


def test_json_stringified_selection_is_expanded_to_one_object() -> None:
    ref = MemoryObjectRef(
        object_kind=ObjectKind.ASSET,
        scope_id=SCOPE,
        object_id="asset_a",
        source_kind="image_asset",
    )
    assets = {"asset_a": _asset("asset_a", media_type=MediaType.IMAGE, file_name="a.jpg")}
    outcome = _toolbox({"rs1:photo_1": ref}, assets).deliver(
        "rs1", '["rs1:photo_1"]', scope_id=SCOPE
    )
    assert outcome.ok
    assert outcome.observation["delivery_status"] == "delivered"
    assert outcome.attachments[0].asset_id == "asset_a"


def test_single_object_and_single_string_are_one_selection() -> None:
    ref = MemoryObjectRef(
        object_kind=ObjectKind.ASSET,
        scope_id=SCOPE,
        object_id="asset_a",
        source_kind="image_asset",
    )
    assets = {"asset_a": _asset("asset_a", media_type=MediaType.IMAGE, file_name="a.jpg")}
    for raw in ({"ref_token": "rs1:photo_1"}, "rs1:photo_1"):
        outcome = _toolbox({"rs1:photo_1": ref, "asset_a": ref}, assets).deliver(
            "rs1", raw, scope_id=SCOPE
        )
        assert outcome.ok
        assert outcome.observation["requested_count"] == 1
        assert outcome.attachments[0].asset_id == "asset_a"


def test_original_video_delivery_is_deduped_by_root() -> None:
    video = _asset("video1", media_type=MediaType.VIDEO, file_name="video1.mp4")
    refs = {
        "v_a": MemoryObjectRef(
            object_kind=ObjectKind.ASSET,
            scope_id=SCOPE,
            object_id="video1",
            source_kind="video_asset",
            root_asset_id="video1",
        ),
        "v_b": MemoryObjectRef(
            object_kind=ObjectKind.ASSET,
            scope_id=SCOPE,
            object_id="video1",
            source_kind="video_asset",
            root_asset_id="video1",
        ),
    }
    outcome = _toolbox(refs, {"video1": video}).deliver(
        "rs1", ["v_a", "v_b"], scope_id=SCOPE
    )
    assert len(outcome.attachments) == 1
    assert outcome.attachments[0].asset_id == "video1"
    assert outcome.attachments[0].source_kind == "video_asset"


# ---- inspect：原视频给读取入口，已有帧才看 ---------------------------------


class _FakeViews:
    def event(self, object_id: str, *, scope_id: str):
        return None

    def video_group(self, group_id: str, *, scope_id: str, video_id: str = ""):
        return None

    def video_scene(self, scene_id: str, *, scope_id: str):
        return None


class _FakeObservations:
    def list_by_asset(self, asset_id: str):
        return ()


class _RecordingInspector:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def inspect(self, path: str, question: str, **kwargs: object):
        self.calls.append((path, question))
        return {"answer": "图中文字：欢迎光临", "certainty": "supported"}


def _read_tools(assets: dict[str, Asset], inspector: _RecordingInspector) -> MemoryReadTools:
    return MemoryReadTools(
        search=None,  # type: ignore[arg-type]
        read=None,  # type: ignore[arg-type]
        views=_FakeViews(),  # type: ignore[arg-type]
        assets=_FakeAssets(assets),  # type: ignore[arg-type]
        observations=_FakeObservations(),  # type: ignore[arg-type]
        result_sets=None,  # type: ignore[arg-type]
        photo_inspector=inspector,  # type: ignore[arg-type]
    )


def test_inspect_on_the_root_video_does_not_extract_a_frame() -> None:
    inspector = _RecordingInspector()
    tools = _read_tools(
        {"video1": _asset("video1", media_type=MediaType.VIDEO, file_name="v.mp4")},
        inspector,
    )
    outcome = tools.inspect({"object_id": "video1"}, scope_id=SCOPE)
    assert not outcome.ok
    assert outcome.failure_reason == "video_requires_frame"
    assert outcome.model_visible["root_ref"]["object_id"] == "video1"
    # 原视频只给 read 入口，不精读。
    assert outcome.observation["read_entry"] == {
        "tool": "read_memory",
        "object_kind": "asset",
        "relation": "self",
    }
    assert inspector.calls == []


def test_inspect_on_an_existing_keyframe_returns_the_source_video() -> None:
    inspector = _RecordingInspector()
    tools = _read_tools(
        {
            "frame1": _asset(
                "frame1",
                media_type=MediaType.IMAGE,
                file_name="frame1.jpg",
                parent="video1",
                derived="video_keyframe",
                timestamp=7.0,
            ),
            "video1": _asset("video1", media_type=MediaType.VIDEO, file_name="v.mp4"),
        },
        inspector,
    )
    outcome = tools.inspect({"object_id": "frame1"}, scope_id=SCOPE)
    assert outcome.ok
    assert len(inspector.calls) == 1
    assert outcome.model_visible["source_kind"] == "video_keyframe"
    source = outcome.model_visible["source_video"]
    assert source["object_id"] == "video1"
    assert source["source_start_sec"] == 7.0


# ---- final：最多一次软提醒 --------------------------------------------------


def _state(*, records: list[ToolCallRecord] | None = None) -> TaskState:
    return TaskState(
        turn_id="t",
        conversation_id="c",
        scope_id=SCOPE,
        question="妈妈说了什么？",
        profile=DEFAULT_PROFILE,
        records=list(records or []),
    )


def _session(state: TaskState, evidence_type: EvidenceType) -> _Session:
    requirement = EvidenceRequirement(
        id="req_1",
        evidence_type=evidence_type,
        description="需要视频转写",
        predicate="spoken",
        value_type=RequirementValueType.DESCRIPTION,
    )
    return _Session(state=state, ledger=EvidenceLedger(scope_id=SCOPE, requirements=[requirement]))


def _runner() -> RunTurn:
    runner = object.__new__(RunTurn)
    runner._publish = lambda *args, **kwargs: None  # type: ignore[method-assign]
    return runner


def test_final_soft_reminder_is_issued_at_most_once() -> None:
    runner = _runner()
    session = _session(_state(), EvidenceType.SPOKEN_CONTENT)
    messages: list[str] = []

    first = runner._finalize_answer(session, messages, "妈妈说要去上海。")
    assert first is None
    assert session.final_reminder_issued is True
    assert "尚有必要内容未核对" in session.pending_reminder
    assert len(messages) == 1

    second = runner._finalize_answer(session, messages, "妈妈说要去上海。")
    assert second == "妈妈说要去上海。"
    assert len(messages) == 1


def test_final_progress_text_distinguishes_partial_and_failure() -> None:
    partial = ToolOutcome(
        observation={
            "delivered": 1,
            "delivery_status": "partial",
            "rejected_items": [{"position": 2, "reason": "unseen_object"}],
        },
        model_visible={},
        attachments=(),
    )
    assert "1 项未被接受" in _tool_status_text("final_answer", partial)

    failed = ToolOutcome(
        observation={"delivered": 0, "delivery_status": "failed", "rejected_items": []},
        model_visible={"error": "bad_handle"},
        failure_reason="bad_handle",
    )
    assert "交付失败" in _tool_status_text("final_answer", failed)

    none_requested = ToolOutcome(
        observation={"delivered": 0, "delivery_status": "none_requested"},
        model_visible={},
    )
    assert "未要求交付" in _tool_status_text("final_answer", none_requested)


def test_an_attempted_type_is_not_re_nagged() -> None:
    runner = _runner()
    state = _state(
        records=[
            ToolCallRecord(
                call_id="c1",
                tool="search_memories",
                signature="s1",
                status="ok",
                observation={"total": 0},
                model_visible={"objects": []},
            )
        ]
    )
    session = _session(state, EvidenceType.SPOKEN_CONTENT)
    answer = runner._finalize_answer(session, [], "现有记录不足以确认。")
    assert answer == "现有记录不足以确认。"
    assert session.final_reminder_issued is False


# ---- read 契约：视频事件/资产与图片同构 ------------------------------------

VIDEO = "video1"
GROUP = f"{VIDEO}:group:0"
SCENE = "evt_scene_0"
FRAME = "frame1"


def _ref(object_kind: ObjectKind, object_id: str, source_kind: str, root: str = "") -> MemoryObjectRef:
    return MemoryObjectRef(
        object_kind=object_kind,
        scope_id=SCOPE,
        object_id=object_id,
        source_kind=source_kind,
        root_asset_id=root,
    )


def _video_time(start: float | None = 1.0, end: float | None = 3.0) -> VideoTimeView:
    return VideoTimeView(
        captured_at=NOW,
        recorded_at=NOW,
        relative_start_sec=start,
        relative_end_sec=end,
    )


def _video_place() -> VideoPlaceView:
    return VideoPlaceView(
        captured_location="31.2,121.5",
        resolved_place="青岛",
        scene_place="海边",
        precision="gps",
        inherited_gps=True,
    )


def _observation() -> VideoObservationView:
    return VideoObservationView(
        id="obs_frame1",
        revision=2,
        active_build_id="build1",
        source_type="vision",
        caption="画面里在海边玩球",
        short_caption="海边玩球",
        detail_caption="画面里在海边玩球，远处有人",
        ocr_text="禁止游泳",
        tags=("海边", "排球"),
        entities=("张三",),
        place="青岛",
        activity="玩球",
        event_type="户外",
        field_states={"caption": "present", "ocr_text": "present"},
    )


def _frame() -> VideoFrameView:
    return VideoFrameView(
        ref=_ref(ObjectKind.ASSET, FRAME, "video_keyframe", VIDEO),
        frame_id=FRAME,
        video_id=VIDEO,
        timestamp_sec=1.0,
        file_name="frame1.jpg",
        path="/media/frame1.jpg",
        media_type="image",
        status="processed",
        content_sha256="sha-frame1",
        source_frame_index=1,
        scene_index=0,
        scene_ids=(SCENE,),
        group_ids=(GROUP,),
        occurrences=(
            VideoOccurrenceView(
                face_instance_id="face1",
                person_id="p1",
                label="candidate-1",
                name="",
                identity_state="candidate",
                description="戴帽子的人",
            ),
        ),
        observation=_observation(),
    )


def _group_view() -> VideoGroupView:
    frame = _frame()
    return VideoGroupView(
        ref=_ref(ObjectKind.EVENT, GROUP, "video_group", VIDEO),
        video_id=VIDEO,
        group_id=GROUP,
        group_index=0,
        selection_group=0,
        status="complete",
        caption="沙滩排球 sunsetball",
        short_caption="海边玩球",
        ocr_text="禁止游泳",
        tags=("海边", "排球"),
        entities=("张三",),
        first_frame_sec=1.0,
        last_frame_sec=3.0,
        signature=(("frame1", "sha-frame1", 1.0),),
        frames=(frame,),
        scene_ids=(SCENE,),
        segment_ids=(),
        segments=(),
        occurrences=frame.occurrences,
        native={"caption": "沙滩排球 sunsetball", "short_caption": "海边玩球"},
        time=_video_time(),
        place=_video_place(),
        read_fingerprint="fp-group",
        content_items=VideoMemoryViews._group_content_items(
            {"group_id": GROUP, "caption": "沙滩排球 sunsetball", "short_caption": "海边玩球"}, (frame,)
        ),
    )


def _scene_view() -> VideoSceneView:
    frame = _frame()
    group_caption = VideoGroupCaptionView(
        group_id=GROUP,
        group_index=0,
        caption="沙滩排球 sunsetball",
        short_caption="海边玩球",
        ocr_text="禁止游泳",
        first_frame_sec=1.0,
        last_frame_sec=3.0,
    )
    return VideoSceneView(
        ref=_ref(ObjectKind.EVENT, SCENE, "video_scene", VIDEO),
        video_id=VIDEO,
        scene_id=SCENE,
        scene_index=0,
        # 构建产物里的占位标题/摘要必须被组 caption 取代。
        title="视频场景 0",
        summary="视频场景 · 1.0~3.0",
        event_type="video_scene",
        frames=(frame,),
        group_ids=(GROUP,),
        segment_ids=(),
        segments=(),
        occurrences=frame.occurrences,
        native={"title": "视频场景 0", "summary": "视频场景 · 1.0~3.0"},
        time=_video_time(1.0, 3.0),
        place=_video_place(),
        read_fingerprint="fp-scene",
        group_captions=(group_caption,),
        content_items=(
            VideoContentItemView(
                text="沙滩排球 sunsetball", group_id=GROUP, source="group_caption"
            ),
        ),
    )


def _asset_view() -> VideoAssetView:
    return VideoAssetView(
        ref=_ref(ObjectKind.ASSET, VIDEO, "video_asset", VIDEO),
        video_id=VIDEO,
        native={"source_file": "video1.mp4", "source_path": "/media/video1.mp4"},
        status="complete",
        audio_status="complete",
        processing_version="v3",
        groups=(),
        frames=(),
        segments=(),
        scene_ids=(SCENE,),
        occurrences=(),
        time=_video_time(None, None),
        place=_video_place(),
        read_fingerprint="fp-asset",
    )


class _Stamp:
    content_generation = 3


class _VideoReadViews:
    def __init__(self) -> None:
        self.group = _group_view()
        self.scene = _scene_view()
        self.frame = _frame()
        self.asset = _asset_view()

    def video_group(self, group_id: str, *, scope_id: str, video_id: str = ""):
        return self.group if group_id == GROUP else None

    def video_scene(self, scene_id: str, *, scope_id: str):
        return self.scene if scene_id == SCENE else None

    def video_frame(self, frame_id: str, *, scope_id: str):
        return self.frame if frame_id == FRAME else None

    def video_asset(self, video_id: str, *, scope_id: str):
        return self.asset if video_id == VIDEO else None

    def stamp(self, scope_id: str):
        return _Stamp()


def _read_event(views, view) -> dict[str, object]:
    result = ReadMemory(views=views).execute(  # type: ignore[arg-type]
        ReadMemoryRequest(
            object_kind=ObjectKind.EVENT,
            object_id=view.ref.object_id,
            scope_id=SCOPE,
            handle_ref=view.ref,
        )
    )
    assert result.ok, result.reason
    return dict(result.payload)


def _read_asset(views, view) -> dict[str, object]:
    result = ReadMemory(views=views).execute(  # type: ignore[arg-type]
        ReadMemoryRequest(
            object_kind=ObjectKind.ASSET,
            object_id=view.ref.object_id,
            scope_id=SCOPE,
            handle_ref=view.ref,
        )
    )
    assert result.ok, result.reason
    return dict(result.payload)


def test_video_group_read_has_image_event_fields_and_group_caption_summary() -> None:
    views = _VideoReadViews()
    payload = _read_event(views, views.group)

    assert payload["object_kind"] == "event"
    assert payload["source_kind"] == "video_group"
    assert payload["title"] == "海边玩球"
    assert payload["short_summary"] == "海边玩球"
    assert payload["summary"] == "沙滩排球 sunsetball"
    assert payload["time"]["relative_start_sec"] == 1.0
    assert payload["time"]["relative_end_sec"] == 3.0
    assert payload["time"]["absolute_start"].startswith("2026-01-01T00:00:01")
    assert payload["place"]["resolved_place"] == "青岛"
    assert payload["members"][0]["file_name"] == "frame1.jpg"
    assert payload["members"][0]["timestamp_sec"] == 1.0
    assert payload["participants"][0]["face_instance_id"] == "face1"
    assert payload["coverage"]["included_members"] == 1
    assert any(
        item["text"] == "沙滩排球 sunsetball" for item in payload["content_items"]
    )
    # 帧观察也进入内容条目，且带真实 observation 引用。
    assert any(item["observation_id"] == "obs_frame1" for item in payload["content_items"])
    assert payload["source_refs"][0]["object_id"] == VIDEO


def test_video_scene_read_uses_group_caption_and_content_items_not_placeholder() -> None:
    views = _VideoReadViews()
    payload = _read_event(views, views.scene)

    assert payload["source_kind"] == "video_scene"
    assert payload["title"] != "视频场景 0"
    assert payload["title"] == "海边玩球"
    assert payload["summary"] == "沙滩排球 sunsetball"
    assert "视频场景" not in str(payload["summary"])
    assert payload["group_captions"][0]["group_id"] == GROUP
    assert payload["group_captions"][0]["caption"] == "沙滩排球 sunsetball"
    assert payload["content_items"][0]["text"] == "沙滩排球 sunsetball"
    assert payload["group_ids"] == [GROUP]


def test_video_keyframe_read_aligns_with_image_asset_observation_and_seconds() -> None:
    views = _VideoReadViews()
    payload = _read_asset(views, views.frame)

    assert payload["object_kind"] == "asset"
    assert payload["source_kind"] == "video_keyframe"
    assert payload["root_asset_id"] == VIDEO
    assert payload["root_ref"]["object_id"] == VIDEO
    assert payload["source_start_sec"] == 1.0
    assert payload["source_end_sec"] == 1.0
    assert payload["file_name"] == "frame1.jpg"
    assert payload["path"] == "/media/frame1.jpg"
    assert payload["captured_at"] == NOW.isoformat()
    assert payload["place"]["resolved_place"] == "青岛"
    observation = payload["observation"]
    assert observation is not None
    assert observation["caption"] == "画面里在海边玩球"
    assert observation["ocr_text"] == "禁止游泳"
    assert observation["revision"] == 2
    assert observation["tags"] == ["海边", "排球"]
    assert observation["entities"] == ["张三"]
    # 与图片资产 read 的 observation 形状对齐。
    assert set(observation) == {
        "id",
        "revision",
        "active_build_id",
        "source_type",
        "caption",
        "short_caption",
        "detail_caption",
        "ocr_text",
        "tags",
        "entities",
        "place",
        "activity",
        "event_type",
        "field_states",
    }


def _read_tools_shell(views) -> MemoryReadTools:
    tools = object.__new__(MemoryReadTools)
    tools._views = views  # type: ignore[attr-defined]
    tools._handles = {}  # type: ignore[attr-defined]
    tools._ambiguous = set()  # type: ignore[attr-defined]
    tools._refs = {}  # type: ignore[attr-defined]
    tools._turn_result_sets = set()  # type: ignore[attr-defined]
    return tools


def test_group_read_registers_parent_video_as_deliverable() -> None:
    views = _VideoReadViews()
    tools = _read_tools_shell(views)
    payload = _read_event(views, views.group)

    tokens = tools._register_payload(payload, scope_id=SCOPE)
    root = next(item for item in tokens if item.get("source") == "root_video")
    assert root["delivery_ref"] == VIDEO

    ref, reason = tools.resolve_deliverable_detail(VIDEO, scope_id=SCOPE)
    assert reason == ""
    assert ref is not None
    assert ref.object_id == VIDEO
    assert ref.resolved_source_kind == "video_asset"


def test_video_asset_content_registers_every_returned_group() -> None:
    views = _VideoReadViews()
    tools = _read_tools_shell(views)
    payload = build_video_asset_payload(replace(views.asset, groups=(views.group,)))

    tokens = tools._register_video_content(payload, scope_id=SCOPE)
    assert any(item["object_id"] == GROUP for item in tokens)
    ref, reason = tools.resolve_deliverable_detail(GROUP, scope_id=SCOPE)
    assert reason == ""
    assert ref is not None and ref.object_id == GROUP


def test_keyframe_plus_its_root_video_is_delivered_as_the_video() -> None:
    keyframe = MemoryObjectRef(
        object_kind=ObjectKind.ASSET,
        scope_id=SCOPE,
        object_id="frame1",
        source_kind="video_keyframe",
        root_asset_id="video1",
    )
    video = MemoryObjectRef(
        object_kind=ObjectKind.ASSET,
        scope_id=SCOPE,
        object_id="video1",
        source_kind="video_asset",
        root_asset_id="video1",
    )
    assets = {
        "frame1": _asset(
            "frame1",
            media_type=MediaType.IMAGE,
            file_name="frame1.jpg",
            parent="video1",
            derived="video_keyframe",
            timestamp=12.5,
        ),
        "video1": _asset("video1", media_type=MediaType.VIDEO, file_name="video1.mp4"),
    }
    outcome = _toolbox({"rs1:photo_1": keyframe, "video1": video}, assets).deliver(
        "rs1",
        [{"ref_token": "rs1:photo_1", "object_id": "video1", "kind": "asset"}],
        scope_id=SCOPE,
    )
    assert outcome.ok
    assert outcome.observation["delivery_status"] == "delivered"
    assert outcome.attachments[0].asset_id == "video1"
    assert outcome.attachments[0].source_kind == "video_asset"


class _ImageReadViews:
    def __init__(self) -> None:
        stamp = ReadViewStamp(view_version="v", authority_fingerprint="")
        self.event_view = EventReadView(
            ref=MemoryObjectRef(
                object_kind=ObjectKind.EVENT, scope_id=SCOPE, object_id="evt_img",
                source_kind="image_event_document", document_id="doc_img", document_revision=1,
            ),
            stamp=stamp,
            title="婚礼",
            event_type="wedding",
            summary="婚礼正文",
            short_summary="婚礼",
            content_items=(),
            members=(),
            people=(),
            time=EventTimeProjection(),
            place=EventPlaceProjection(),
            coverage=EventCoverage(),
            dependencies={},
            evidence_refs=(),
        )
        self.asset_view = AssetReadView(
            ref=_ref(ObjectKind.ASSET, "a1", "image_asset"),
            stamp=stamp,
            file_name="a1.jpg",
            media_type="image",
            captured_at=NOW,
            captured_location="",
            size_bytes=1,
            observations=(),
            selected=None,
            place=None,
            occurrences=(),
        )

    def event_source_kind(self, event_id: str) -> str:
        return "image_event_document"

    def asset_source_kind(self, asset_id: str) -> str:
        return "image_asset"

    def event(self, event_id: str, *, scope_id: str):
        return self.event_view if event_id == "evt_img" else None

    def asset(self, asset_id: str, *, scope_id: str):
        return self.asset_view if asset_id == "a1" else None


def test_image_event_and_asset_payload_fields_are_unchanged() -> None:
    views = _ImageReadViews()
    event = dict(
        ReadMemory(views=views).execute(  # type: ignore[arg-type]
            ReadMemoryRequest(object_kind=ObjectKind.EVENT, object_id="evt_img", scope_id=SCOPE)
        ).payload
    )
    asset = dict(
        ReadMemory(views=views).execute(  # type: ignore[arg-type]
            ReadMemoryRequest(object_kind=ObjectKind.ASSET, object_id="a1", scope_id=SCOPE)
        ).payload
    )

    for key in ("title", "summary", "short_summary", "members", "people", "time", "place", "coverage", "content_items"):
        assert key in event
    for key in ("file_name", "media_type", "captured_at", "captured_location", "observation", "people", "place", "events"):
        assert key in asset
    assert asset["observation"] is None


def test_video_search_preview_carries_unified_event_fields() -> None:
    views = _VideoReadViews()
    tools = object.__new__(MemoryReadTools)
    tools._views = views  # type: ignore[attr-defined]
    hit = SearchHit(
        ref=views.group.ref,
        content={"caption": "搜索侧原始 content"},
        matched_fields=("group_description",),
    )
    content = tools._video_result_content(hit, scope_id=SCOPE, fallback={})
    assert content["title"] == "海边玩球"
    assert content["summary"] == "沙滩排球 sunsetball"
    assert content["members"][0]["file_name"] == "frame1.jpg"
    assert content["content_items"]


def test_video_keyframe_search_preview_carries_root_seconds_and_observation() -> None:
    views = _VideoReadViews()
    tools = object.__new__(MemoryReadTools)
    tools._views = views  # type: ignore[attr-defined]
    hit = SearchHit(ref=views.frame.ref, content={})
    content = tools._video_result_content(hit, scope_id=SCOPE, fallback={})
    assert content["root_asset_id"] == VIDEO
    assert content["source_start_sec"] == 1.0
    assert content["source_end_sec"] == 1.0
    assert content["observation"]["caption"] == "画面里在海边玩球"
    assert content["observation"]["ocr_text"] == "禁止游泳"
