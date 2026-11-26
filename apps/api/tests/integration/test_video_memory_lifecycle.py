"""P6：视频记忆的删除、重处理、索引清理重试与调用账本。

所有路径都应该是零模型调用：读取/统计/清理不新增 VLM/ASR 账本行；重复相同输入
不重复成功的组模型；失败的索引清理可重试，且失败时不保留旧的可交付来源。
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from sentrix.application.media.build_video_memory import build_video_memory
from sentrix.application.media.delete_asset import DeleteAsset
from sentrix.application.media.model_call_ledger import ModelCallLedger
from sentrix.application.memories.video_memory_view import VideoMemoryViews
from sentrix.application.retrieval.compile_memory_query import CompiledQuery
from sentrix.application.retrieval.index_memory_sources import IndexMemorySources
from sentrix.application.retrieval.retrieve_visual import (
    VisualSearchHit,
    VisualSearchResult,
)
from sentrix.application.retrieval.search_video_memories import SearchVideoMemories
from sentrix.domain.media.models import Asset, AssetStatus, MediaType
from sentrix.domain.media.ports import TranscriptionSegment
from sentrix.domain.retrieval.memory_search import SearchRequest
from sentrix.infrastructure.media.storage import FileSystemMediaStorage
from sentrix.infrastructure.persistence.repositories.asset_places import (
    SqliteAssetPlaceRepository,
)
from sentrix.infrastructure.persistence.repositories.assets import (
    SqliteAssetRepository,
    SqliteObservationRepository,
)
from sentrix.infrastructure.persistence.repositories.event_documents import (
    SqliteEventDocumentRepository,
)
from sentrix.infrastructure.persistence.repositories.events import SqliteEventRepository
from sentrix.infrastructure.persistence.repositories.faces import SqliteFaceRepository
from sentrix.infrastructure.persistence.repositories.media_deletion import (
    SqliteMediaDeletionRepository,
)
from sentrix.infrastructure.persistence.repositories.memory_source_search import (
    SqliteMemorySourceSearchRepository,
)
from sentrix.infrastructure.persistence.repositories.scope_versions import (
    SqliteScopeVersions,
    memoized_embed_query,
    query_embedding_turn,
)
from sentrix.infrastructure.persistence.repositories.video import SqliteVideoRepository

SCOPE = "scope-video"
VIDEO = "video-root"
FRAME = "video-frame"
OTHER = "other-photo"
GROUP = f"{VIDEO}:group:1"
OLD_GROUP = f"{VIDEO}:group:99"
SCENE = "scene-1"
SHARED = "shared-event"
NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def _seed_assets(db, tmp_path: Path) -> dict[str, Path]:
    files = {}
    with db.connect() as conn, conn:
        conn.execute(
            "INSERT INTO memory_spaces(id,name,created_at,updated_at) VALUES(?,?,?,?)",
            (SCOPE, SCOPE, "now", "now"),
        )
        for asset_id, media_type, parent, kind in (
            (VIDEO, "video", None, None),
            (FRAME, "image", VIDEO, "video_keyframe"),
            (OTHER, "image", None, None),
        ):
            path = tmp_path / f"{asset_id}.bin"
            path.write_bytes(asset_id.encode())
            files[asset_id] = path
            conn.execute(
                "INSERT INTO assets(id,scope_id,file_name,media_type,path,size_bytes,status,"
                "content_sha256,parent_asset_id,derived_kind,source_timestamp_sec,"
                "source_frame_index,source_scene_index,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    asset_id,
                    SCOPE,
                    path.name,
                    media_type,
                    str(path),
                    path.stat().st_size,
                    "processed",
                    asset_id,
                    parent,
                    kind,
                    1.5 if kind else None,
                    0 if kind else None,
                    0 if kind else None,
                    "now",
                    "now",
                ),
            )
        for observation_id, asset_id in (("obs-video", VIDEO), ("obs-frame", FRAME), ("obs-other", OTHER)):
            conn.execute(
                "INSERT INTO observations(id,scope_id,asset_id,source_type,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?)",
                (observation_id, SCOPE, asset_id, "image", "now", "now"),
            )
        conn.execute(
            "INSERT INTO events(id,scope_id,source_asset_id,source_type,source_scene_index,status,"
            "created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
            (SCENE, SCOPE, VIDEO, "video_scene", 0, "active", "now", "now"),
        )
        conn.execute(
            "INSERT INTO events(id,scope_id,source_asset_id,created_at,updated_at) VALUES(?,?,?,?,?)",
            (SHARED, SCOPE, VIDEO, "now", "now"),
        )
        for event_id, observation_id in ((SCENE, "obs-frame"), (SHARED, "obs-frame"), (SHARED, "obs-other")):
            conn.execute(
                "INSERT INTO event_observations(event_id,observation_id,created_at) VALUES(?,?,?)",
                (event_id, observation_id, "now"),
            )
        conn.execute(
            "INSERT INTO event_documents(id,scope_id,event_id,revision,status,title,created_at,updated_at) "
            "VALUES(?,?,?,?,?,?,?,?)",
            ("doc-shared", SCOPE, SHARED, 1, "active", "旧摘要", "now", "now"),
        )
        conn.execute(
            "INSERT INTO observation_search_terms"
            "(id,observation_id,asset_id,scope_id,field_type,normalized_value,created_at,updated_at) "
            "VALUES('term','obs-frame',?,?, 'caption','海边','now','now')",
            (FRAME, SCOPE),
        )
        conn.execute(
            "INSERT INTO observation_search_fts(tokens,scope_id,field_type,asset_id,observation_id) "
            "VALUES('海边',?, 'caption', ?, 'obs-frame')",
            (SCOPE, FRAME),
        )
        conn.execute(
            "INSERT INTO memory_vectors"
            "(id,scope_id,space,source_type,source_id,model_name,dimension,vector_json,"
            "created_at,updated_at) VALUES('frame-vec',?, 'visual','asset',?,'m',2,'[1,0]','now','now')",
            (SCOPE, FRAME),
        )
    videos = SqliteVideoRepository(db)
    group = {
        "group_id": GROUP,
        "group_index": 1,
        "selection_group": 0,
        "video_id": VIDEO,
        "frame_ids": [FRAME],
        "frames": [{"frame_id": FRAME, "video_id": VIDEO, "timestamp_sec": 1.5}],
        "first_frame_sec": 1.5,
        "last_frame_sec": 1.5,
        "signature": [[FRAME, FRAME, 1.5]],
        "status": "complete",
        "caption": "海边",
        "short_caption": "",
        "ocr_text": "",
        "tags": [],
        "entities": [],
    }
    videos.save_video_memory_record(VIDEO, GROUP, group)
    videos.save_video_memory_record(VIDEO, OLD_GROUP, {**group, "group_id": OLD_GROUP, "caption": "旧组"})
    videos.save_video_memory_record(
        VIDEO,
        VIDEO,
        {
            "id": VIDEO,
            "type": "video",
            "processing_version": "video-memory-v2",
            "status": "complete",
            "audio_status": "success",
            "groups": [group],
            "segments": [],
            "caption": "海边",
        },
    )
    return files


def _search_rows(scope_id: str = SCOPE) -> list[dict[str, object]]:
    return [
        {
            "scope_id": scope_id,
            "object_kind": "event",
            "source_kind": "video_group",
            "object_id": GROUP,
            "root_asset_id": VIDEO,
            "source_ref": GROUP,
            "field_type": "group_caption",
            "search_text": "海边",
            "source_fingerprint": "fp-current",
            "locator": {"video_id": VIDEO, "group_id": GROUP},
        },
        {
            "scope_id": scope_id,
            "object_kind": "event",
            "source_kind": "video_group",
            "object_id": OLD_GROUP,
            "root_asset_id": VIDEO,
            "source_ref": OLD_GROUP,
            "field_type": "group_caption",
            "search_text": "旧组",
            "source_fingerprint": "fp-old",
            "locator": {"video_id": VIDEO, "group_id": OLD_GROUP},
        },
        {
            "scope_id": scope_id,
            "object_kind": "event",
            "source_kind": "image_event_document",
            "object_id": SHARED,
            "root_asset_id": "",
            "source_ref": "document:doc-shared",
            "field_type": "event_summary",
            "search_text": "旧摘要",
            "source_fingerprint": "fp-doc",
            "locator": {"document_id": "doc-shared"},
        },
    ]


class _Vectors:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.deleted: tuple[tuple[str, str], ...] = ()

    def delete_sources(self, sources: tuple[tuple[str, str], ...]) -> None:
        if self.fail:
            raise RuntimeError("index unavailable")
        self.deleted = sources


class _Views:
    """SearchVideoMemories 只需要两个读方法；直接委托给真实视频视图。"""

    def __init__(self, views: VideoMemoryViews) -> None:
        self._views = views

    def video_group(self, group_id: str, *, scope_id: str, video_id: str = ""):
        return self._views.group(group_id, scope_id=scope_id, video_id=video_id)

    def video_asset(self, video_id: str, *, scope_id: str):
        return self._views.source_asset(video_id, scope_id=scope_id)


def _video_views(db) -> VideoMemoryViews:
    return VideoMemoryViews(
        assets=SqliteAssetRepository(db),
        video=SqliteVideoRepository(db),
        events=SqliteEventRepository(db),
        faces=SqliteFaceRepository(db),
        places=SqliteAssetPlaceRepository(db),
        versions=SqliteScopeVersions(db),
    )


def test_delete_immediately_rejects_reads_and_purges_projections(
    migrations_ready_db, tmp_path: Path
) -> None:
    db = migrations_ready_db
    paths = _seed_assets(db, tmp_path)
    store = SqliteMemorySourceSearchRepository(db)
    store.upsert_many(_search_rows())
    versions = SqliteScopeVersions(db)
    before = versions.get(SCOPE).content_generation
    ledger = ModelCallLedger(tmp_path / "model-call-ledger.jsonl")

    vectors = _Vectors(fail=True)
    repository = SqliteMediaDeletionRepository(db)
    use_case = DeleteAsset(repository, FileSystemMediaStorage(tmp_path / "media"), vectors)  # type: ignore[arg-type]
    result = use_case.execute(VIDEO)
    assert result is not None and result.warnings

    with db.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM video_memory_records").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM memory_source_search").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM memory_source_search_fts").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM observation_search_fts").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM memory_vectors").fetchone()[0] == 0
        assert not conn.execute("PRAGMA foreign_key_check").fetchall()
        # 共享事件保留，但其来源与旧摘要必须失效。
        assert conn.execute("SELECT id FROM events").fetchall()
        assert conn.execute("SELECT source_asset_id FROM events WHERE id=?", (SHARED,)).fetchone()[0] is None
        assert conn.execute("SELECT status FROM event_documents WHERE id='doc-shared'").fetchone()[0] == "superseded"
    assert versions.get(SCOPE).content_generation > before

    views = _video_views(db)
    assert views.source_asset(VIDEO, scope_id=SCOPE) is None
    assert views.group(GROUP, scope_id=SCOPE, video_id=VIDEO) is None
    assert views.scene(SCENE, scope_id=SCOPE) is None
    assert views.frame(FRAME, scope_id=SCOPE) is None

    # 模拟外部索引残留：数据库已删，读取仍必须拒绝，不能复活。
    stale = _search_rows()[0]
    store.upsert_many([stale])
    compiled = CompiledQuery(
        request=SearchRequest(query="海边"),
        query="海边",
        video_roots=frozenset({VIDEO}),
    )
    searcher = SearchVideoMemories(source_search=store, views=_Views(views), assets=SqliteAssetRepository(db))
    assert searcher.event_hits(compiled, scope_id=SCOPE).hits == ()

    class ResidualVisual:
        def execute(self, request):
            return VisualSearchResult(
                hits=(VisualSearchHit(asset_id=VIDEO, score=1.0, channels={"visual_ann": 1}),)
            )

    searcher_visual = SearchVideoMemories(
        source_search=store,
        views=_Views(views),
        assets=SqliteAssetRepository(db),
        retrieval=ResidualVisual(),  # type: ignore[arg-type]
    )
    assert searcher_visual.asset_hits(compiled, scope_id=SCOPE).hits == ()

    # 外部清理失败保留任务；重试只走存储/索引，不写任何 VLM/ASR 账本。
    assert repository.was_deleted(VIDEO)
    assert repository.pending_cleanup(VIDEO)
    assert ledger.count(kind="video_group_vlm") == 0
    assert ledger.count(kind="video_asr") == 0
    vectors.fail = False
    retry_warnings = use_case.retry(VIDEO)
    assert not repository.pending_cleanup(VIDEO)
    assert all("外部清理待重试" not in warning for warning in retry_warnings)
    assert ("asset", FRAME) in vectors.deleted


def test_cleanup_derivatives_removes_v3_tables_and_projection(
    migrations_ready_db, tmp_path: Path
) -> None:
    db = migrations_ready_db
    _seed_assets(db, tmp_path)
    store = SqliteMemorySourceSearchRepository(db)
    store.upsert_many(_search_rows())
    versions = SqliteScopeVersions(db)
    before = versions.get(SCOPE).content_generation
    repository = SqliteVideoRepository(db)

    removed = repository.cleanup_derivatives(VIDEO)

    assert removed == 1
    with db.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM video_memory_records").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM memory_source_search").fetchone()[0] == 0
        # 视频场景事件删掉；共享事件保留但旧摘要失效。
        assert conn.execute("SELECT id FROM events").fetchall()[0][0] == SHARED
        assert conn.execute("SELECT status FROM event_documents WHERE id='doc-shared'").fetchone()[0] == "superseded"
        assert conn.execute("SELECT COUNT(*) FROM memory_vectors").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM assets WHERE parent_asset_id=?", (VIDEO,)).fetchone()[0] == 0
    assert versions.get(SCOPE).content_generation > before
    # 重试清理是幂等的，不清掉源视频本身，也不新增模型调用。
    assert repository.cleanup_derivatives(VIDEO) == 0
    assert SqliteAssetRepository(db).get(VIDEO) is not None


class _FlakyStore:
    def __init__(self, inner: SqliteMemorySourceSearchRepository) -> None:
        self.inner = inner
        self.fail = True

    def reconcile_root(self, root_asset_id, records, *, content_generation=0):
        if self.fail:
            raise RuntimeError("projection write failed")
        return self.inner.reconcile_root(
            root_asset_id, records, content_generation=content_generation
        )

    def set_index_generation(self, scope_id, generation):
        self.inner.set_index_generation(scope_id, generation)


def test_projection_rebuild_is_retryable_and_drops_old_groups(
    migrations_ready_db, tmp_path: Path
) -> None:
    db = migrations_ready_db
    _seed_assets(db, tmp_path)
    store = SqliteMemorySourceSearchRepository(db)
    store.upsert_many(_search_rows())
    versions = SqliteScopeVersions(db)
    before = versions.get(SCOPE).index_generations.get("memory_source_search", 0)
    flaky = _FlakyStore(store)
    indexer = IndexMemorySources(
        assets=SqliteAssetRepository(db),
        observations=SqliteObservationRepository(db),
        events=SqliteEventRepository(db),
        documents=SqliteEventDocumentRepository(db),
        video=SqliteVideoRepository(db),
        store=flaky,  # type: ignore[arg-type]
        versions=versions,
    )

    with pytest.raises(RuntimeError):
        indexer.refresh_video(VIDEO)
    assert versions.get(SCOPE).index_generations.get("memory_source_search", 0) == before
    assert store.count(SCOPE) == 3

    flaky.fail = False
    outcome = indexer.refresh_video(VIDEO)
    assert outcome.changed > 0
    assert versions.get(SCOPE).index_generations.get("memory_source_search", 0) > before
    remaining = {hit.object_id for hit in store.list_for_scope(SCOPE)}
    assert GROUP in remaining
    assert OLD_GROUP not in remaining


class _CountingObserver:
    def __init__(self) -> None:
        self.calls = 0

    def observe_group(self, frames):
        self.calls += 1
        return {
            "caption": "画面",
            "short_caption": "",
            "ocr_text": "",
            "tags": [],
            "entities": [],
            "model_used": "fake-vlm",
        }


def _frame_asset(frame_id: str, video_id: str) -> Asset:
    return Asset(
        id=frame_id,
        scope_id=SCOPE,
        file_name=f"{frame_id}.jpg",
        media_type=MediaType.IMAGE,
        path=f"/nonexistent/{frame_id}.jpg",
        mime_type="image/jpeg",
        size_bytes=1,
        status=AssetStatus.PROCESSED,
        content_sha256=frame_id,
        captured_at=NOW,
        captured_location=None,
        created_at=NOW,
        updated_at=NOW,
    )


def test_same_input_retry_reuses_complete_group_models(migrations_ready_db, tmp_path: Path) -> None:
    db = migrations_ready_db
    _seed_assets(db, tmp_path)
    fresh_video = "fresh-video"
    with db.connect() as conn, conn:
        conn.execute(
            "INSERT INTO assets(id,scope_id,file_name,media_type,path,size_bytes,status,"
            "content_sha256,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (fresh_video, SCOPE, "fresh.mp4", "video", "/nonexistent/fresh.mp4", 1, "processed",
             fresh_video, "now", "now"),
        )
    repository = SqliteVideoRepository(db)
    observer = _CountingObserver()
    video = Asset(
        id=fresh_video,
        scope_id=SCOPE,
        file_name="clip.mp4",
        media_type=MediaType.VIDEO,
        path=f"/nonexistent/{fresh_video}.mp4",
        mime_type="video/mp4",
        size_bytes=1,
        status=AssetStatus.PROCESSED,
        content_sha256=fresh_video,
        captured_at=NOW,
        captured_location=None,
        created_at=NOW,
        updated_at=NOW,
    )
    frames = [(1.5, 0, _frame_asset(FRAME, fresh_video))]
    segments = (TranscriptionSegment(start_sec=0.0, end_sec=1.0, text="你好", speaker=""),)

    build_video_memory(video, frames, segments, None, "success", observer, repository)  # type: ignore[arg-type]
    assert observer.calls == 1
    build_video_memory(video, frames, segments, None, "success", observer, repository)  # type: ignore[arg-type]
    assert observer.calls == 1


class _Embedder:
    model_id = "same-encoder"
    dimension = 2

    def __init__(self) -> None:
        self.calls = 0

    def embed_query(self, text: str):
        self.calls += 1
        return [1.0, 0.0]


def test_query_embedding_reuses_true_encoding_signature_within_turn() -> None:
    embedder = _Embedder()
    with query_embedding_turn():
        assert memoized_embed_query(embedder, "海边") == [1.0, 0.0]
        assert memoized_embed_query(embedder, "海边") == [1.0, 0.0]
    assert embedder.calls == 1
    # 跨回合不复用：索引/模型代际可能在回合之间变化。
    assert memoized_embed_query(embedder, "海边") == [1.0, 0.0]
    assert embedder.calls == 2


def test_ledger_separates_runtime_and_offline(tmp_path: Path) -> None:
    ledger = ModelCallLedger(tmp_path / "ledger.jsonl")
    ledger.record(kind="video_group_vlm", prompt_tokens=10, completion_tokens=5, duration_ms=12.0)
    ledger.record(kind="offline_judge", accounting="offline", duration_ms=3.0)
    assert ledger.count(kind="video_group_vlm", accounting="runtime") == 1
    assert ledger.count(accounting="offline") == 1
    entries = ledger.entries()
    assert json.loads(json.dumps(entries[0]["counts"])) == {}
    assert ledger.size_bytes() > 0
