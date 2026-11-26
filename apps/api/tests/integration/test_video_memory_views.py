"""P3：视频原生读取、可重建来源索引与 read_memory 视频分页。

全部用真 SQLite + 真迁移；不调用任何模型或观察器。
"""

from __future__ import annotations

from datetime import UTC, datetime

from sentrix.application.assistant.read_memory import ReadMemory, ReadMemoryRequest
from sentrix.application.memories.read_memory_view import ReadMemoryViews
from sentrix.application.memories.video_memory_view import VideoMemoryViews
from sentrix.application.retrieval.index_memory_sources import IndexMemorySources
from sentrix.domain.media.memory_refs import (
    NativeSourceStale,
    ObjectKind,
    validate_native_source,
)
from sentrix.domain.media.models import Asset, AssetStatus, MediaType, Observation
from sentrix.infrastructure.persistence.database import Database
from sentrix.infrastructure.persistence.repositories.asset_places import SqliteAssetPlaceRepository
from sentrix.infrastructure.persistence.repositories.assets import (
    SqliteAssetRepository,
    SqliteObservationRepository,
)
from sentrix.infrastructure.persistence.repositories.event_documents import (
    SqliteEventDocumentRepository,
)
from sentrix.infrastructure.persistence.repositories.events import SqliteEventRepository
from sentrix.infrastructure.persistence.repositories.faces import SqliteFaceRepository
from sentrix.infrastructure.persistence.repositories.memory_source_search import (
    SqliteMemorySourceSearchRepository,
)
from sentrix.infrastructure.persistence.repositories.participants import (
    SqliteEventParticipantRepository,
)
from sentrix.infrastructure.persistence.repositories.scope_versions import SqliteScopeVersions
from sentrix.infrastructure.persistence.repositories.video import SqliteVideoRepository

NOW = datetime(2026, 11, 26, tzinfo=UTC)
SCOPE = "album1"
VIDEO = "vid1"
GROUP1 = f"{VIDEO}:group:1"
GROUP2 = f"{VIDEO}:group:2"
GROUP3 = f"{VIDEO}:group:3"
GROUP_OLD = f"{VIDEO}:group:99"
AUDIO = f"{VIDEO}:audio:1"
SEGMENT = f"{AUDIO}:segment:1"
SCENE0 = "evt_scene_0"
SCENE1 = "evt_scene_1"


def _asset(
    asset_id: str,
    media_type: MediaType,
    path: str,
    *,
    content_sha256: str | None = None,
    scope_id: str = SCOPE,
) -> Asset:
    return Asset(
        id=asset_id,
        scope_id=scope_id,
        file_name=f"{asset_id}{'.mp4' if media_type is MediaType.VIDEO else '.jpg'}",
        media_type=media_type,
        path=path,
        mime_type="video/mp4" if media_type is MediaType.VIDEO else "image/jpeg",
        size_bytes=1,
        status=AssetStatus.PROCESSED,
        content_sha256=content_sha256 or asset_id,
        captured_at=NOW,
        captured_location=None,
        created_at=NOW,
        updated_at=NOW,
    )


def _observation(observation_id: str, asset_id: str, caption: str) -> Observation:
    return Observation(
        id=observation_id,
        scope_id=SCOPE,
        asset_id=asset_id,
        source_type="vision",
        captured_at=NOW,
        confidence=1.0,
        created_at=NOW,
        updated_at=NOW,
        caption=caption,
        short_caption=caption,
        ocr_text=f"{caption} OCR",
    )


def _seed(db: Database) -> None:
    assets = SqliteAssetRepository(db)
    videos = SqliteVideoRepository(db)
    events = SqliteEventRepository(db)

    assets.add(_asset(VIDEO, MediaType.VIDEO, "/media/vid1.mp4"))
    for frame_id, seconds, scene, sha in (
        ("f1", 1.0, 0, "sha1"),
        ("f2", 3.0, 0, "sha2"),
        ("f3", 9.0, 1, "sha3"),
    ):
        videos.add_derived(
            parent_asset_id=VIDEO,
            asset=_asset(frame_id, MediaType.IMAGE, f"/current/{frame_id}.jpg", content_sha256=sha),
            derived_kind="video_keyframe",
            source_timestamp_sec=seconds,
            source_frame_index=int(seconds),
            source_scene_index=scene,
        )

    events.create_video_scene(
        event_id=SCENE0,
        scope_id=SCOPE,
        title="海边",
        summary="海边场景",
        place="青岛",
        time_start=NOW,
        time_end=NOW,
        source_asset_id=VIDEO,
        source_scene_index=0,
        source_start_sec=0.0,
        source_end_sec=5.0,
    )
    events.create_video_scene(
        event_id=SCENE1,
        scope_id=SCOPE,
        title="夜景",
        summary="夜景场景",
        place="青岛",
        time_start=NOW,
        time_end=NOW,
        source_asset_id=VIDEO,
        source_scene_index=1,
        source_start_sec=8.0,
        source_end_sec=10.0,
    )

    group1 = {
        "group_id": GROUP1,
        "group_index": 1,
        "selection_group": 0,
        "video_id": VIDEO,
        "frame_ids": ["f1", "f2"],
        "frames": [
            {"frame_id": "f1", "video_id": VIDEO, "frame_path": "/stale/f1.jpg", "timestamp_sec": 1.0},
            {"frame_id": "f2", "video_id": VIDEO, "frame_path": "/stale/f2.jpg", "timestamp_sec": 3.0},
        ],
        "first_frame_sec": 1.0,
        "last_frame_sec": 3.0,
        "signature": [["f1", "sha1", 1.0], ["f2", "sha2", 3.0]],
        "status": "complete",
        "caption": "沙滩排球 sunsetball",
        "short_caption": "海边玩球",
        "ocr_text": "禁止游泳",
        "tags": ["海边", "排球"],
        "entities": ["张三"],
    }
    group2 = {
        "group_id": GROUP2,
        "group_index": 2,
        "selection_group": 1,
        "video_id": VIDEO,
        "frame_ids": ["f3"],
        "frames": [{"frame_id": "f3", "video_id": VIDEO, "timestamp_sec": 9.0}],
        "first_frame_sec": 9.0,
        "last_frame_sec": 9.0,
        "signature": [["f3", "sha3", 9.0]],
        "status": "failed",
        "caption": "",
        "short_caption": "",
        "ocr_text": "",
        "tags": [],
        "entities": [],
    }
    group3 = {
        "group_id": GROUP3,
        "group_index": 3,
        "selection_group": 2,
        "video_id": VIDEO,
        "frame_ids": ["ghost"],
        "frames": [{"frame_id": "ghost", "video_id": VIDEO, "timestamp_sec": 12.0}],
        "first_frame_sec": 12.0,
        "last_frame_sec": 12.0,
        "signature": [["ghost", "sha_ghost", 12.0]],
        "status": "complete",
        "caption": "幽灵帧组",
        "short_caption": "",
        "ocr_text": "",
        "tags": [],
        "entities": [],
    }
    for group in (group1, group2, group3):
        videos.save_video_memory_record(VIDEO, group["group_id"], group)
    # 存在但已不被当前 root 引用的旧组记录。
    videos.save_video_memory_record(
        VIDEO,
        GROUP_OLD,
        {**group1, "group_id": GROUP_OLD, "group_index": 99, "caption": "旧组"},
    )

    segment = {
        "segment_id": SEGMENT,
        "audio_id": AUDIO,
        "video_id": VIDEO,
        "memory_id": VIDEO,
        "start_sec": 0.5,
        "end_sec": 1.5,
        "source_start_sec": 0.0,
        "video_start_sec": 1.5,
        "video_end_sec": 2.5,
        "text": "你好世界 hellomarker",
        "speaker_label": "S1",
    }
    root = {
        "id": VIDEO,
        "type": "video",
        "source_file": "vid1.mp4",
        "timestamp": NOW.isoformat(),
        "duration": 12.0,
        "processing_version": "video-memory-v2",
        "audio_status": "complete",
        "status": "partial",
        "groups": [group1, group2, group3],
        "audio_track": {"audio_id": AUDIO, "video_id": VIDEO, "stream_index": 1},
        "segments": [segment],
        "source_group_ids": [GROUP1, GROUP2, GROUP3],
        "source_segment_ids": [SEGMENT],
        "evidence_refs": [],
        "short_caption": "海边视频",
        "caption": "[1.500s] 画面：视频片段 clipmarker",
        "transcript": "你好世界 hellomarker",
        "ocr_text": "禁止游泳",
        "tags": ["海边"],
        "entities": ["张三"],
    }
    videos.save_video_memory_record(VIDEO, VIDEO, root)


def _views(db: Database) -> tuple[VideoMemoryViews, ReadMemoryViews]:
    assets = SqliteAssetRepository(db)
    observations = SqliteObservationRepository(db)
    events = SqliteEventRepository(db)
    videos = SqliteVideoRepository(db)
    versions = SqliteScopeVersions(db)
    video_views = VideoMemoryViews(
        assets=assets,
        video=videos,
        events=events,
        faces=SqliteFaceRepository(db),
        places=SqliteAssetPlaceRepository(db),
        versions=versions,
    )
    read_views = ReadMemoryViews(
        assets=assets,
        observations=observations,
        events=events,
        documents=SqliteEventDocumentRepository(db),
        participants=SqliteEventParticipantRepository(db),
        faces=SqliteFaceRepository(db),
        places=SqliteAssetPlaceRepository(db),
        versions=versions,
        video=video_views,
    )
    return video_views, read_views


def test_group_frame_scene_segment_round_trip_uses_current_asset_path(
    migrations_ready_db: Database,
) -> None:
    _seed(migrations_ready_db)
    video_views, _ = _views(migrations_ready_db)

    group = video_views.group(GROUP1, scope_id=SCOPE)
    assert group is not None
    assert group.status == "complete"
    assert group.native["caption"] == "沙滩排球 sunsetball"
    assert group.first_frame_sec == 1.0 and group.last_frame_sec == 3.0
    assert [frame.frame_id for frame in group.frames] == ["f1", "f2"]
    # JSON 里是 /stale/...，读取必须走当前 Asset.path。
    assert group.frames[0].path == "/current/f1.jpg"
    assert group.frames[0].group_ids == (GROUP1,)
    assert group.frames[0].scene_ids == (SCENE0,)
    assert group.scene_ids == (SCENE0,)
    assert group.segment_ids == (SEGMENT,)
    assert group.segments[0].text == "你好世界 hellomarker"
    assert group.ref.source_kind == "video_group"
    assert group.ref.root_asset_id == VIDEO
    assert group.ref.native_locator["segment_ids"] == [SEGMENT]

    asset = video_views.source_asset(VIDEO, scope_id=SCOPE)
    assert asset is not None
    assert asset.status == "partial"
    assert asset.audio_status == "complete"
    assert [group.group_id for group in asset.groups] == [GROUP1, GROUP2, GROUP3]
    assert {frame.frame_id for frame in asset.frames} == {"f1", "f2", "f3", "ghost"}
    assert [segment.segment_id for segment in asset.segments] == [SEGMENT]
    assert asset.scene_ids == (SCENE0, SCENE1)

    frame = video_views.frame("f1", scope_id=SCOPE)
    assert frame is not None and frame.valid
    assert frame.path == "/current/f1.jpg"
    assert frame.group_ids == (GROUP1,)
    assert frame.scene_ids == (SCENE0,)
    assert frame.ref.source_kind == "video_keyframe"
    assert frame.ref.root_asset_id == VIDEO

    scene = video_views.scene(SCENE0, scope_id=SCOPE)
    assert scene is not None
    assert {frame.frame_id for frame in scene.frames} == {"f1", "f2"}
    assert scene.group_ids == (GROUP1,)
    assert scene.segment_ids == (SEGMENT,)
    assert scene.ref.source_kind == "video_scene"
    assert scene.ref.root_asset_id == VIDEO


def test_cross_scope_is_rejected(migrations_ready_db: Database) -> None:
    _seed(migrations_ready_db)
    video_views, _ = _views(migrations_ready_db)

    assert video_views.source_asset(VIDEO, scope_id="other") is None
    assert video_views.group(GROUP1, scope_id="other") is None
    assert video_views.frame("f1", scope_id="other") is None
    assert video_views.scene(SCENE0, scope_id="other") is None


def test_failed_group_missing_frame_and_old_root_reference_are_distinct(
    migrations_ready_db: Database,
) -> None:
    _seed(migrations_ready_db)
    video_views, _ = _views(migrations_ready_db)

    failed = video_views.group(GROUP2, scope_id=SCOPE)
    assert failed is not None
    assert failed.status == "failed"
    assert failed.stale_reason == "group_failed"
    assert failed.caption == ""

    broken = video_views.group(GROUP3, scope_id=SCOPE)
    assert broken is not None
    assert broken.frames[0].valid is False
    assert broken.frames[0].stale_reason == "frame_missing"
    assert broken.frames[0].path == ""
    assert broken.stale_reason == "frame_missing"

    old = video_views.group(GROUP_OLD, scope_id=SCOPE)
    assert old is not None
    assert old.stale_reason == "group_not_in_current_root"

    assert video_views.group("vid1:group:404", scope_id=SCOPE) is None

    # 原生引用可往返校验；内容变化只能报 stale，不能证明历史版本。
    group = video_views.group(GROUP1, scope_id=SCOPE)
    assert group is not None
    assert validate_native_source(group.ref, scope_id=SCOPE, reader=video_views) == group.ref
    frame = video_views.frame("f1", scope_id=SCOPE)
    assert frame is not None
    assert validate_native_source(frame.ref, scope_id=SCOPE, reader=video_views) == frame.ref

    changed = dict(group.native)
    changed["caption"] = "已修改"
    SqliteVideoRepository(migrations_ready_db).save_video_memory_record(VIDEO, GROUP1, changed)
    try:
        validate_native_source(group.ref, scope_id=SCOPE, reader=video_views)
    except NativeSourceStale:
        pass
    else:  # pragma: no cover - 断言路径
        raise AssertionError("原生内容变化必须报 NativeSourceStale")


def _indexer(db: Database) -> tuple[IndexMemorySources, SqliteMemorySourceSearchRepository]:
    store = SqliteMemorySourceSearchRepository(db)
    indexer = IndexMemorySources(
        assets=SqliteAssetRepository(db),
        observations=SqliteObservationRepository(db),
        events=SqliteEventRepository(db),
        documents=SqliteEventDocumentRepository(db),
        video=SqliteVideoRepository(db),
        store=store,
        versions=SqliteScopeVersions(db),
    )
    return indexer, store


def test_index_memory_sources_builds_group_ocr_and_segment_fields_zero_model(
    migrations_ready_db: Database,
) -> None:
    _seed(migrations_ready_db)
    indexer, store = _indexer(migrations_ready_db)

    first = indexer.rebuild_scope(SCOPE)
    assert first.inserted > 0
    assert first.index_generation > 0

    rows = store.list_for_scope(SCOPE)
    fields = {(row.object_id, row.field_type) for row in rows}
    assert (GROUP1, "group_caption") in fields
    assert (GROUP1, "group_ocr") in fields
    assert (VIDEO, "video_caption") in fields
    assert (VIDEO, "segment_transcript") in fields
    # 旧组记录不在当前 root，不能独立进入搜索。
    assert GROUP_OLD not in {row.object_id for row in rows}

    second = indexer.rebuild_scope(SCOPE)
    assert second.changed == 0
    assert second.unchanged == len(rows)
    assert store.count(SCOPE) == len(rows)
    # 全程零模型：没有写任何文本/视觉向量。
    with migrations_ready_db.connect() as connection:
        assert connection.execute("SELECT COUNT(*) FROM text_vectors").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM memory_vectors").fetchone()[0] == 0

    hits = store.search("sunsetball", scope_id=SCOPE)
    assert hits and hits[0].source_kind == "video_group"
    assert hits[0].object_id == GROUP1
    assert hits[0].lexical_rank == 1

    segment_hits = store.search("hellomarker", scope_id=SCOPE)
    assert any(
        hit.field_type == "segment_transcript"
        and hit.object_id == VIDEO
        and hit.locator["video_start_sec"] == 1.5
        for hit in segment_hits
    )


def test_changed_native_group_updates_only_its_rows(
    migrations_ready_db: Database,
) -> None:
    _seed(migrations_ready_db)
    indexer, store = _indexer(migrations_ready_db)
    indexer.rebuild_scope(SCOPE)

    group = SqliteVideoRepository(migrations_ready_db).read_video_memory_record(VIDEO, GROUP1)
    assert group is not None
    group["caption"] = "礁石钓鱼 reefmarker"
    SqliteVideoRepository(migrations_ready_db).save_video_memory_record(VIDEO, GROUP1, group)

    outcome = indexer.refresh_video(VIDEO)
    assert outcome.updated > 0
    assert not store.search("sunsetball", scope_id=SCOPE)
    hits = store.search("reefmarker", scope_id=SCOPE)
    assert hits and hits[0].object_id == GROUP1


def test_refresh_observation_projects_only_the_exact_native_target(
    migrations_ready_db: Database,
) -> None:
    _seed(migrations_ready_db)
    assets = SqliteAssetRepository(migrations_ready_db)
    observations = SqliteObservationRepository(migrations_ready_db)
    assets.add(_asset("img1", MediaType.IMAGE, "/media/img1.jpg"))
    assets.add(_asset("img2", MediaType.IMAGE, "/media/img2.jpg"))
    observations.add(_observation("o1", "img1", "旧描述一"))
    observations.add(_observation("o2", "img2", "旧描述二"))

    indexer, store = _indexer(migrations_ready_db)
    indexer.rebuild_scope(SCOPE)
    before = {
        (row.object_id, row.field_type): row.search_text for row in store.list_for_scope(SCOPE)
    }

    with migrations_ready_db.connect() as connection, connection:
        connection.execute(
            "UPDATE observations SET caption='新描述一', revision=revision+1 WHERE id='o1'"
        )

    outcome = indexer.refresh_observation("o1")
    assert outcome.updated > 0
    after = {
        (row.object_id, row.field_type): row.search_text for row in store.list_for_scope(SCOPE)
    }

    assert after[("img1", "image_caption")] == "新描述一"
    assert after[("img2", "image_caption")] == before[("img2", "image_caption")] == "旧描述二"


def test_read_memory_video_self_assets_and_pagination_sections(
    migrations_ready_db: Database,
) -> None:
    _seed(migrations_ready_db)
    _, read_views = _views(migrations_ready_db)
    read = ReadMemory(views=read_views)

    group = read.execute(
        ReadMemoryRequest(
            object_kind=ObjectKind.EVENT,
            object_id=GROUP1,
            scope_id=SCOPE,
            relation="self",
        )
    )
    assert group.ok
    assert group.payload["source_kind"] == "video_group"
    assert group.payload["native"]["caption"] == "沙滩排球 sunsetball"
    assert [frame["frame_id"] for frame in group.payload["frames"]] == ["f1", "f2"]
    assert group.payload["segments"][0]["segment_id"] == SEGMENT

    first_page = read.execute(
        ReadMemoryRequest(
            object_kind=ObjectKind.EVENT,
            object_id=GROUP1,
            scope_id=SCOPE,
            relation="assets",
            limit=1,
        )
    )
    assert first_page.ok
    assert first_page.payload["section"] == "assets"
    assert first_page.payload["total_assets"] == 3
    assert first_page.payload["assets"][0]["role"] == "source_video"
    assert first_page.continuation["section"] == "assets"
    assert first_page.continuation["read_fingerprint"]
    assert first_page.continuation["offset"] == 1

    second_page = read.execute(
        ReadMemoryRequest(
            object_kind=ObjectKind.EVENT,
            object_id=GROUP1,
            scope_id=SCOPE,
            relation="assets",
            limit=1,
            continuation=first_page.continuation,
        )
    )
    assert second_page.ok
    assert second_page.payload["assets"][0]["role"] == "evidence_frame"
    assert second_page.payload["assets"][0]["ref"]["source_kind"] == "video_keyframe"

    stale = dict(first_page.continuation)
    stale["read_fingerprint"] = "bogus"
    stale_result = read.execute(
        ReadMemoryRequest(
            object_kind=ObjectKind.EVENT,
            object_id=GROUP1,
            scope_id=SCOPE,
            relation="assets",
            continuation=stale,
        )
    )
    assert not stale_result.ok
    assert stale_result.reason == "continuation_stale"

    asset = read.execute(
        ReadMemoryRequest(object_kind=ObjectKind.ASSET, object_id=VIDEO, scope_id=SCOPE)
    )
    assert asset.ok
    assert asset.payload["source_kind"] == "video_asset"
    assert asset.payload["section_counts"] == {"groups": 3, "frames": 4, "segments": 1}
    assert asset.payload["groups"][0]["ref"]["source_kind"] == "video_group"

    frame = read.execute(
        ReadMemoryRequest(object_kind=ObjectKind.ASSET, object_id="f1", scope_id=SCOPE)
    )
    assert frame.ok
    assert frame.payload["source_kind"] == "video_keyframe"
    assert frame.payload["root_ref"]["object_id"] == VIDEO
    assert frame.payload["groups"][0]["object_id"] == GROUP1
    assert frame.payload["scenes"][0]["object_id"] == SCENE0

    frame_events = read.execute(
        ReadMemoryRequest(
            object_kind=ObjectKind.ASSET,
            object_id="f1",
            scope_id=SCOPE,
            relation="events",
        )
    )
    assert frame_events.ok
    assert [item["role"] for item in frame_events.payload["events"]] == [
        "video_group",
        "video_scene",
    ]


def test_memory_source_search_repository_is_idempotent_and_scoped(
    migrations_ready_db: Database,
) -> None:
    store = SqliteMemorySourceSearchRepository(migrations_ready_db)
    row = {
        "scope_id": SCOPE,
        "object_kind": "event",
        "source_kind": "video_group",
        "object_id": GROUP1,
        "root_asset_id": VIDEO,
        "source_ref": GROUP1,
        "field_type": "group_caption",
        "search_text": "海边日落 sundownmarker",
        "locator": {"group_index": 1},
        "source_fingerprint": "fp1",
    }

    assert store.upsert_many([row]).inserted == 1
    assert store.upsert_many([row]).unchanged == 1
    assert store.count(SCOPE) == 1
    assert store.search("sundownmarker", scope_id=SCOPE)[0].object_id == GROUP1
    assert store.search("sundownmarker", scope_id="other") == ()

    changed = {**row, "search_text": "海边日出 sunraymarker", "source_fingerprint": "fp2"}
    assert store.upsert_many([changed]).updated == 1
    assert store.search("sundownmarker", scope_id=SCOPE) == ()
    assert store.search("sunraymarker", scope_id=SCOPE)[0].object_id == GROUP1

    assert store.reconcile_scope(SCOPE, ()).deleted == 1
    assert store.count(SCOPE) == 0
    assert store.search("sunraymarker", scope_id=SCOPE) == ()
