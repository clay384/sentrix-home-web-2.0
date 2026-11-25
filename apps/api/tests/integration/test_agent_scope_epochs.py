from __future__ import annotations

from pathlib import Path

from sentrix.infrastructure.persistence.database import Database
from sentrix.infrastructure.persistence.repositories.scope_versions import (
    SqliteScopeVersions,
    touch_content,
    touch_index,
)


def _database(tmp_path: Path) -> Database:
    db = Database(tmp_path / "sentrix.db", tmp_path)
    with db.connect() as connection, connection:
        connection.execute(
            "CREATE TABLE memory_scope_state ("
            " scope_id TEXT PRIMARY KEY,"
            " content_generation INTEGER NOT NULL DEFAULT 1,"
            " index_generation_json TEXT NOT NULL DEFAULT '{}',"
            " updated_at TEXT NOT NULL)"
        )
    return db


def test_content_and_index_epochs_are_separate(tmp_path: Path) -> None:
    db = _database(tmp_path)
    versions = SqliteScopeVersions(db)
    with db.connect() as connection, connection:
        touch_content(connection, "s1")
        touch_index(connection, "s1", "fts")
    first = versions.get("s1")
    with db.connect() as connection, connection:
        touch_content(connection, "s1")
    second = versions.get("s1")
    assert second.content_generation == first.content_generation + 1
    assert second.index_generations["fts"] == first.index_generations["fts"]


def test_cache_disabled_until_coverage_marker(tmp_path: Path) -> None:
    db = _database(tmp_path)
    versions = SqliteScopeVersions(db)
    with db.connect() as connection, connection:
        touch_content(connection, "s1")
    assert versions.cacheable("s1") is False
    with db.connect() as connection, connection:
        touch_index(connection, "s1", "coverage_complete")
    assert versions.cacheable("s1") is True  # 显式标记一次，表示覆盖审计已通过
    with db.connect() as connection, connection:
        touch_index(connection, "s1", "coverage_complete")
    # 值不再等于 1：标记失效，缓存重新关闭，不用 TTL 假装一致。
    assert versions.get("s1").index_generations["coverage_complete"] == 2
    assert versions.cacheable("s1") is False
