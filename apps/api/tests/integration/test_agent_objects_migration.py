from __future__ import annotations

import sqlite3
from pathlib import Path


def _statements(text: str) -> list[str]:
    lines = [line for line in text.splitlines() if not line.strip().startswith("--")]
    return [item.strip() for item in "\n".join(lines).split(";") if item.strip()]


def _migration() -> str:
    root = Path(__file__).resolve().parents[4]
    path = (
        root
        / "apps/api/src/sentrix/infrastructure/persistence/migrations/0043_agent_memory_objects.sql"
    )
    return path.read_text(encoding="utf-8")


def test_0043_adds_typed_entries_and_scope_state(tmp_path: Path) -> None:
    db = tmp_path / "sentrix.db"
    connection = sqlite3.connect(db)
    connection.executescript(
        """
        CREATE TABLE memory_spaces (id TEXT PRIMARY KEY);
        CREATE TABLE agent_result_sets (
            id TEXT PRIMARY KEY, scope_id TEXT NOT NULL, query TEXT NOT NULL DEFAULT '',
            asset_ids_json TEXT NOT NULL DEFAULT '[]', total INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        INSERT INTO memory_spaces (id) VALUES ('s1');
        INSERT INTO agent_result_sets (id, scope_id, created_at) VALUES ('r1', 's1', 'now');
        """
    )
    connection.commit()
    for statement in _statements(_migration()):
        connection.execute(statement)
    connection.commit()
    columns = {row[1] for row in connection.execute("PRAGMA table_info(agent_result_sets)")}
    assert {"entries_json", "query_spec_json", "coverage_json", "continuation_json"} <= columns
    assert connection.execute("SELECT count(*) FROM memory_scope_state").fetchone()[0] == 1
    # 历史结果集不重写。
    row = connection.execute("SELECT asset_ids_json FROM agent_result_sets WHERE id='r1'").fetchone()
    assert row[0] == "[]"
    connection.close()
