from __future__ import annotations

from datetime import UTC, datetime

from sentrix.domain.assistant.models import Attachment
from sentrix.domain.assistant.result_set import ResultSet, ResultSetEntry


def _result_set() -> ResultSet:
    return ResultSet(
        id="rs1",
        scope_id="s",
        query="海边",
        asset_ids=("a1",),
        created_at=datetime(2024, 1, 1, tzinfo=UTC),
        entries=(
            ResultSetEntry(handle="event_1", object_kind="event", object_id="e1", document_id="d1", document_revision=2),
            ResultSetEntry(handle="photo_1", object_kind="asset", asset_id="a1", object_id="a1"),
        ),
    )


def test_event_and_asset_handles_resolve_to_typed_entries() -> None:
    result = _result_set()
    assert result.resolve_object("event_1").object_kind == "event"
    assert result.resolve("event_1") is None  # 事件不伪装成资产
    assert result.resolve("photo_1") == "a1"
    assert result.handle_for("a1") == "photo_1"


def test_event_attachment_has_no_fake_asset_fields() -> None:
    attachment = Attachment(
        handle="event_1",
        object_kind="event",
        event_id="e1",
        document_id="d1",
        document_revision=2,
        title="海边的一天",
    )
    assert attachment.asset_id == ""
    assert attachment.file_name == ""
    assert attachment.event_id == "e1"


def test_video_native_attachment_uses_seconds_not_text_offsets() -> None:
    attachment = Attachment(
        handle="photo_1",
        asset_id="frame1",
        object_kind="asset",
        media_type="image",
        source_kind="video_keyframe",
        root_asset_id="video1",
        source_start_sec=12.5,
        source_end_sec=12.5,
    )
    assert attachment.root_asset_id == "video1"
    assert attachment.source_start_sec == 12.5
    # 文本 offset 保持 0，不用它假装秒数。
    assert attachment.offset == 0
    assert attachment.end_offset == 0


def test_video_group_entry_does_not_require_a_document_id() -> None:
    entry = ResultSetEntry(
        handle="event_1",
        object_kind="event",
        object_id="video1:group:0",
        source_kind="video_group",
        root_asset_id="video1",
    )
    assert entry.is_event
    assert entry.document_id == ""
    assert entry.source_kind == "video_group"
    assert entry.root_asset_id == "video1"
