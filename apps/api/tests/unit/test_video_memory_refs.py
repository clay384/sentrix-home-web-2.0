"""P1：视频原生来源引用不靠图片文档身份，也不伪造 document/revision。"""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from sentrix.domain.media.memory_refs import (
    IMAGE_ASSET,
    IMAGE_EVENT_DOCUMENT,
    VIDEO_ASSET,
    VIDEO_GROUP,
    VIDEO_KEYFRAME,
    VIDEO_SCENE,
    MemoryObjectRef,
    NativeSourceMissing,
    NativeSourceStale,
    ObjectKind,
    ScopeViolation,
    default_source_kind,
    ensure_ref_scope,
    fingerprint,
    validate_native_source,
)


class _Reader:
    """最小原生读取器：按 (source_kind, object_id) 返回固定 payload。"""

    def __init__(self, payloads: Mapping[tuple[str, str], Mapping[str, object]]) -> None:
        self._payloads = dict(payloads)
        self.calls: list[tuple[str, str, str]] = []

    def read_native(
        self, source_kind: str, object_id: str, root_asset_id: str
    ) -> Mapping[str, object] | None:
        self.calls.append((source_kind, object_id, root_asset_id))
        return self._payloads.get((source_kind, object_id))


def _video_group(
    *,
    object_id: str = "vid1:group:1",
    root: str = "vid1",
    locator: Mapping[str, object] | None = None,
    read_fingerprint: str = "",
) -> MemoryObjectRef:
    return MemoryObjectRef(
        object_kind=ObjectKind.EVENT,
        scope_id="album1",
        object_id=object_id,
        source_kind=VIDEO_GROUP,
        root_asset_id=root,
        native_locator=locator or {"video_id": root, "group_index": 1},
        read_fingerprint=read_fingerprint,
    )


def test_legacy_refs_resolve_source_kind_deterministically() -> None:
    event = MemoryObjectRef(
        object_kind=ObjectKind.EVENT,
        scope_id="s",
        object_id="evt_1",
        document_id="doc_1",
    )
    asset = MemoryObjectRef(object_kind=ObjectKind.ASSET, scope_id="s", object_id="asset_1")

    assert event.source_kind == ""
    assert event.resolved_source_kind == IMAGE_EVENT_DOCUMENT
    assert asset.resolved_source_kind == IMAGE_ASSET
    assert default_source_kind(ObjectKind.EVENT) == IMAGE_EVENT_DOCUMENT
    assert default_source_kind(ObjectKind.ASSET) == IMAGE_ASSET


def test_image_event_still_requires_a_document_or_stale_reason() -> None:
    with pytest.raises(ValueError):
        MemoryObjectRef(
            object_kind=ObjectKind.EVENT,
            scope_id="s",
            object_id="evt_1",
            source_kind=IMAGE_EVENT_DOCUMENT,
        )

    # 未就绪可以构造，但必须说明原因——不是把空文档当成有效身份。
    not_ready = MemoryObjectRef(
        object_kind=ObjectKind.EVENT,
        scope_id="s",
        object_id="evt_1",
        source_kind=IMAGE_EVENT_DOCUMENT,
        stale=True,
        stale_reason="event_document_not_ready",
    )
    assert not_ready.document_id == ""


def test_video_group_is_valid_without_a_document_identity() -> None:
    ref = _video_group()

    assert ref.document_id == ""
    assert ref.document_revision == 0
    assert ref.source_kind == VIDEO_GROUP
    assert ref.root_id == "vid1"
    assert ref.native_locator["group_index"] == 1


def test_video_sources_reject_fabricated_documents() -> None:
    for source_kind in (VIDEO_GROUP, VIDEO_SCENE, VIDEO_ASSET, VIDEO_KEYFRAME):
        with pytest.raises(ValueError):
            MemoryObjectRef(
                object_kind=ObjectKind.EVENT
                if source_kind in (VIDEO_GROUP, VIDEO_SCENE)
                else ObjectKind.ASSET,
                scope_id="s",
                object_id="native_1",
                source_kind=source_kind,
                root_asset_id="vid1",
                document_id="fake_document",
            )


def test_rooted_video_sources_require_the_source_video() -> None:
    for source_kind in (VIDEO_GROUP, VIDEO_SCENE, VIDEO_KEYFRAME):
        with pytest.raises(ValueError):
            MemoryObjectRef(
                object_kind=ObjectKind.EVENT
                if source_kind in (VIDEO_GROUP, VIDEO_SCENE)
                else ObjectKind.ASSET,
                scope_id="s",
                object_id="native_1",
                source_kind=source_kind,
            )


def test_source_kind_must_match_the_object_kind() -> None:
    with pytest.raises(ValueError):
        MemoryObjectRef(
            object_kind=ObjectKind.ASSET,
            scope_id="s",
            object_id="x",
            source_kind=VIDEO_GROUP,
            root_asset_id="vid1",
        )
    with pytest.raises(ValueError):
        MemoryObjectRef(
            object_kind=ObjectKind.EVENT,
            scope_id="s",
            object_id="x",
            document_id="doc",
            source_kind=IMAGE_ASSET,
        )


def test_a_video_group_survives_serialization() -> None:
    ref = _video_group(read_fingerprint="abc123")

    restored = MemoryObjectRef.from_dict(ref.as_dict())

    assert restored == ref
    assert restored.source_kind == VIDEO_GROUP
    assert restored.root_asset_id == "vid1"
    assert restored.native_locator == {"video_id": "vid1", "group_index": 1}
    assert restored.read_fingerprint == "abc123"


def test_historical_payload_without_native_fields_parses_deterministically() -> None:
    restored = MemoryObjectRef.from_dict(
        {
            "object_kind": "event",
            "scope_id": "s",
            "object_id": "evt_1",
            "document_id": "doc_1",
        }
    )

    assert restored.resolved_source_kind == IMAGE_EVENT_DOCUMENT
    assert restored.root_asset_id == ""
    assert dict(restored.native_locator) == {}
    assert restored.read_fingerprint == ""


def test_key_includes_source_kind_so_ids_do_not_collide() -> None:
    image = MemoryObjectRef(object_kind=ObjectKind.ASSET, scope_id="s", object_id="same")
    video = MemoryObjectRef(
        object_kind=ObjectKind.ASSET,
        scope_id="s",
        object_id="same",
        source_kind=VIDEO_ASSET,
    )

    assert image.key() != video.key()
    assert VIDEO_ASSET in video.key()
    assert IMAGE_ASSET in image.key()


def test_cross_scope_references_are_rejected() -> None:
    ref = _video_group()

    ensure_ref_scope(ref, "album1")
    with pytest.raises(ScopeViolation):
        ensure_ref_scope(ref, "album2")


def test_video_group_validation_uses_native_existence_and_fingerprint() -> None:
    payload = {"scope_id": "album1", "group_id": "vid1:group:1", "caption": "海边"}
    ref = _video_group(read_fingerprint=fingerprint(payload))
    reader = _Reader({(VIDEO_GROUP, ref.object_id): payload})

    assert validate_native_source(ref, scope_id="album1", reader=reader) is ref
    assert reader.calls == [(VIDEO_GROUP, ref.object_id, "vid1")]


def test_video_group_missing_native_record_is_not_a_bad_document() -> None:
    ref = _video_group(read_fingerprint="fp")

    with pytest.raises(NativeSourceMissing):
        validate_native_source(ref, scope_id="album1", reader=_Reader({}))


def test_video_group_validation_requires_a_read_fingerprint() -> None:
    ref = _video_group()

    with pytest.raises(ValueError):
        validate_native_source(ref, scope_id="album1", reader=_Reader({}))


def test_video_group_fingerprint_mismatch_is_reported_as_stale() -> None:
    ref = _video_group(read_fingerprint="stale")
    reader = _Reader(
        {(VIDEO_GROUP, ref.object_id): {"scope_id": "album1", "caption": "已经改过"}}
    )

    with pytest.raises(NativeSourceStale):
        validate_native_source(ref, scope_id="album1", reader=reader)


def test_native_payload_from_another_scope_is_rejected() -> None:
    payload = {"scope_id": "album2", "caption": "别人的相册"}
    ref = _video_group(read_fingerprint=fingerprint(payload))
    reader = _Reader({(VIDEO_GROUP, ref.object_id): payload})

    with pytest.raises(ScopeViolation):
        validate_native_source(ref, scope_id="album1", reader=reader)


def test_image_event_validation_does_not_read_video_native_records() -> None:
    class _ExplodingReader:
        def read_native(
            self, source_kind: str, object_id: str, root_asset_id: str
        ) -> Mapping[str, object] | None:
            raise AssertionError("图片事件不应走视频原生读取")

    ref = MemoryObjectRef(
        object_kind=ObjectKind.EVENT,
        scope_id="album1",
        object_id="evt_1",
        document_id="doc_1",
    )

    assert (
        validate_native_source(ref, scope_id="album1", reader=_ExplodingReader()) is ref
    )


def test_a_keyframe_is_an_asset_reference_rooted_at_the_source_video() -> None:
    payload = {"scope_id": "album1", "frame_id": "frame_1", "timestamp_sec": 7.5}
    ref = MemoryObjectRef(
        object_kind=ObjectKind.ASSET,
        scope_id="album1",
        object_id="frame_1",
        source_kind=VIDEO_KEYFRAME,
        root_asset_id="vid1",
        native_locator={"video_id": "vid1", "source_timestamp_sec": 7.5},
        read_fingerprint=fingerprint(payload),
    )
    reader = _Reader({(VIDEO_KEYFRAME, "frame_1"): payload})

    assert validate_native_source(ref, scope_id="album1", reader=reader) is ref
    assert reader.calls == [(VIDEO_KEYFRAME, "frame_1", "vid1")]
