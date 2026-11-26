"""P5：统一 Agent 的视频原生读取、交付定位与 final 软提醒。

只做纯规则/投影断言：不建库、不调模型、不抽帧。
"""

from __future__ import annotations

from datetime import UTC, datetime

from sentrix.application.assistant.run_turn import RunTurn, _Session
from sentrix.application.assistant.tool_reads import MemoryReadTools
from sentrix.application.assistant.tools import AssistantToolbox
from sentrix.domain.assistant.evidence_ledger import (
    EvidenceLedger,
    EvidenceRequirement,
    EvidenceType,
    RequirementValueType,
)
from sentrix.domain.assistant.profile import DEFAULT_PROFILE
from sentrix.domain.assistant.result_set import ResultSet
from sentrix.domain.assistant.task_state import TaskState, ToolCallRecord
from sentrix.domain.media.memory_refs import MemoryObjectRef, ObjectKind
from sentrix.domain.media.models import Asset, AssetStatus, MediaType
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
