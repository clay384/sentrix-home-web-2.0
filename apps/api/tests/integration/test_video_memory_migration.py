"""P1：视频原生记录与跨来源检索投影的迁移；不执行回填、不调模型。"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import pytest

from sentrix.domain.assistant.result_set import ResultSet, ResultSetEntry
from sentrix.domain.media.models import Asset, AssetStatus, MediaType
from sentrix.infrastructure.persistence.database import Database
from sentrix.infrastructure.persistence.repositories.assets import SqliteAssetRepository
from sentrix.infrastructure.persistence.repositories.result_sets import SqliteResultSetRepository
from sentrix.infrastructure.persistence.repositories.video import SqliteVideoRepository

NOW = datetime(2026, 11, 26, tzinfo=UTC)


def _video(asset_id: str = "vid1") -> Asset:
    return Asset(
        id=asset_id,
        scope_id="album1",
        file_name=f"{asset_id}.mp4",
        media_type=MediaType.VIDEO,
        path=f"/media/{asset_id}.mp4",
        mime_type="video/mp4",
        size_bytes=1,
        status=AssetStatus.PROCESSED,
        content_sha256=asset_id,
        captured_at=NOW,
        captured_location=None,
        created_at=NOW,
        updated_at=NOW,
    )


def test_new_video_migrations_are_recorded(migrations_ready_db: Database) -> None:
    applied = migrations_ready_db.applied_versions()

    assert {"0044", "0045"} <= applied


def test_video_memory_records_keep_the_native_primary_key_and_cascade(
    migrations_ready_db: Database,
) -> None:
    with migrations_ready_db.connect() as connection:
        columns = {
            row["name"]: row for row in connection.execute("PRAGMA table_info(video_memory_records)")
        }
        foreign_keys = list(connection.execute("PRAGMA foreign_key_list(video_memory_records)"))

    assert set(columns) == {"video_id", "record_id", "payload"}
    primary_key = {name for name, row in columns.items() if row["pk"]}
    assert primary_key == {"video_id", "record_id"}
    assert len(foreign_keys) == 1
    assert foreign_keys[0]["table"] == "assets"
    assert foreign_keys[0]["on_delete"] == "CASCADE"

    SqliteAssetRepository(migrations_ready_db).add(_video())
    repository = SqliteVideoRepository(migrations_ready_db)
    repository.save_video_memory_record("vid1", "vid1:group:1", {"group_id": "vid1:group:1"})

    with migrations_ready_db.connect() as connection, connection:
        connection.execute("DELETE FROM assets WHERE id = ?", ("vid1",))

    assert repository.read_video_memory_record("vid1", "vid1:group:1") is None
    with migrations_ready_db.connect() as connection:
        assert (
            connection.execute("SELECT COUNT(*) FROM video_memory_records").fetchone()[0] == 0
        )


def test_memory_source_search_has_scope_root_source_indexes_and_fts(
    migrations_ready_db: Database,
) -> None:
    with migrations_ready_db.connect() as connection:
        indexes = {
            row["name"] for row in connection.execute("PRAGMA index_list(memory_source_search)")
        }
        tables = {
            row["name"] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }

    assert {"idx_mss_scope_object", "idx_mss_root", "idx_mss_source", "idx_mss_field"} <= indexes
    assert "memory_source_search" in tables
    assert "memory_source_search_fts" in tables

    with migrations_ready_db.connect() as connection, connection:
        connection.execute(
            "INSERT INTO memory_source_search"
            " (id, scope_id, object_kind, source_kind, object_id, root_asset_id, source_ref,"
            " field_type, locator_json, search_text, source_fingerprint, created_at, updated_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "mss_1",
                "album1",
                "event",
                "video_group",
                "vid1:group:1",
                "vid1",
                "vid1:group:1",
                "group_caption",
                '{"group_index": 1}',
                "海边 sunset",
                "fp1",
                NOW.isoformat(),
                NOW.isoformat(),
            ),
        )
        connection.execute(
            "INSERT INTO memory_source_search_fts(rowid, search_text, record_id, scope_id,"
            " object_kind, source_kind, object_id, root_asset_id, field_type, source_ref)"
            " VALUES ((SELECT rowid FROM memory_source_search WHERE id='mss_1'), ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "海边 sunset",
                "mss_1",
                "album1",
                "event",
                "video_group",
                "vid1:group:1",
                "vid1",
                "group_caption",
                "vid1:group:1",
            ),
        )
        hits = list(
            connection.execute(
                "SELECT record_id FROM memory_source_search_fts WHERE memory_source_search_fts MATCH 'sunset'"
            )
        )

    assert [row["record_id"] for row in hits] == ["mss_1"]


_MSS_INSERT = (
    "INSERT INTO memory_source_search"
    " (id, scope_id, object_kind, source_kind, object_id, root_asset_id, source_ref,"
    " field_type, locator_json, search_text, source_fingerprint, created_at, updated_at)"
    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)"
)


def _mss_row(row_id: str, *, locator_json: str = '{"group_index": 1}') -> tuple[object, ...]:
    return (
        row_id,
        "album1",
        "event",
        "video_group",
        "vid1:group:1",
        "vid1",
        "vid1:group:1",
        "group_caption",
        locator_json,
        "海边",
        "fp1",
        NOW.isoformat(),
        NOW.isoformat(),
    )


def test_memory_source_search_is_idempotent_by_scope_target_field_and_locator(
    migrations_ready_db: Database,
) -> None:
    with migrations_ready_db.connect() as connection, connection:
        connection.execute(_MSS_INSERT, _mss_row("mss_1"))
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(_MSS_INSERT, _mss_row("mss_2"))
        # 位置不同就是另一条投影，不算重复。
        connection.execute(_MSS_INSERT, _mss_row("mss_3", locator_json='{"group_index": 2}'))

    with migrations_ready_db.connect() as connection:
        assert connection.execute("SELECT COUNT(*) FROM memory_source_search").fetchone()[0] == 2


def test_legacy_entries_json_reads_back_with_deterministic_sources(
    migrations_ready_db: Database,
) -> None:
    with migrations_ready_db.connect() as connection, connection:
        connection.execute(
            "INSERT INTO agent_result_sets"
            " (id, scope_id, query, asset_ids_json, total, created_at, entries_json)"
            " VALUES (?,?,?,?,?,?,?)",
            (
                "rs_legacy",
                "album1",
                "海边",
                '["asset_1"]',
                1,
                NOW.isoformat(),
                '[{"handle": "photo_1", "asset_id": "asset_1", "object_kind": "asset",'
                ' "object_id": "asset_1"}]',
            ),
        )

    loaded = SqliteResultSetRepository(migrations_ready_db).get("rs_legacy")

    assert loaded is not None
    entry = loaded.page(1).entries[0]
    assert entry.source_kind == "image_asset"
    assert entry.root_asset_id == ""
    assert dict(entry.native_locator) == {}
    assert entry.read_fingerprint == ""


def test_video_group_result_entry_round_trips_through_entries_json(
    migrations_ready_db: Database,
) -> None:
    entry = ResultSetEntry(
        handle="event_1",
        object_kind="event",
        object_id="vid1:group:1",
        source_kind="video_group",
        root_asset_id="vid1",
        native_locator={"video_id": "vid1", "group_index": 1, "selection_group": 0},
        read_fingerprint="fp_group",
    )
    repository = SqliteResultSetRepository(migrations_ready_db)
    repository.add(
        ResultSet(
            id="rs_video",
            scope_id="album1",
            query="海边",
            asset_ids=("vid1",),
            created_at=NOW,
            entries=(entry,),
        )
    )

    loaded = repository.get("rs_video")

    assert loaded is not None
    restored = loaded.page(1).entries[0]
    assert restored.source_kind == "video_group"
    assert restored.root_asset_id == "vid1"
    assert dict(restored.native_locator) == {
        "video_id": "vid1",
        "group_index": 1,
        "selection_group": 0,
    }
    assert restored.read_fingerprint == "fp_group"
    assert restored.key() == "event:video_group:vid1:group:1"
