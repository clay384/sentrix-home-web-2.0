"""结果集的 SQLite 仓储。

1.0 把结果集同时放在内存 dict 和 ``agent_result_sets`` 表里（``result_set.py:167-220``），
读取时内存优先。2.0 只留 SQLite 一份：内存副本带来的是「同一份数据两个真相」，而它换来
的加速在一次单行查询上量不出来。

1.0 还有两处没写进库的字段（``ordering`` / ``owner`` / ``revision`` / ``page_size`` /
``shown``），进程重启后静默变默认值。2.0 的表列就是结果集的全部字段，不存在这种半持久化。
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from datetime import datetime

from sentrix.domain.assistant.result_set import ResultSet, ResultSetEntry
from sentrix.infrastructure.persistence.database import Database
from sentrix.runtime.turn import current_turn


def _entries(value: object) -> tuple[ResultSetEntry, ...]:
    rows = json.loads(str(value or "[]"))
    if not isinstance(rows, list):
        return ()
    entries: list[ResultSetEntry] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        entries.append(
            ResultSetEntry(
                handle=str(row.get("handle") or ""),
                asset_id=str(row.get("asset_id") or ""),
                evidence_class=str(row.get("evidence_class") or ""),
                graph_provenance=dict(row.get("graph_provenance") or {}),
                object_kind=str(row.get("object_kind") or "asset"),
                object_id=str(row.get("object_id") or ""),
                document_id=str(row.get("document_id") or ""),
                document_revision=int(row.get("document_revision") or 0),
                view_version=str(row.get("view_version") or ""),
                authority_fingerprint=str(row.get("authority_fingerprint") or ""),
                stale=bool(row.get("stale")),
                stale_reason=str(row.get("stale_reason") or ""),
                source_kind=str(row.get("source_kind") or ""),
                root_asset_id=str(row.get("root_asset_id") or ""),
                native_locator=dict(row.get("native_locator") or {}),
                read_fingerprint=str(row.get("read_fingerprint") or ""),
            )
        )
    return tuple(entries)


def _row_to_result_set(row: sqlite3.Row) -> ResultSet:
    return ResultSet(
        id=row["id"],
        scope_id=row["scope_id"],
        query=row["query"],
        asset_ids=tuple(json.loads(row["asset_ids_json"] or "[]")),
        created_at=datetime.fromisoformat(row["created_at"]),
        evidence_classes=dict(json.loads(row["evidence_classes_json"] or "{}")),
        graph_provenance=dict(json.loads(row["graph_provenance_json"] or "{}")),
        entries=_entries(row["entries_json"] if "entries_json" in row.keys() else "[]"),  # noqa: SIM118
        query_spec=dict(json.loads(row["query_spec_json"] or "{}"))
        if "query_spec_json" in row.keys()  # noqa: SIM118
        else {},
        coverage=dict(json.loads(row["coverage_json"] or "{}"))
        if "coverage_json" in row.keys()  # noqa: SIM118
        else {},
        continuation=dict(json.loads(row["continuation_json"] or "{}"))
        if "continuation_json" in row.keys()  # noqa: SIM118
        else {},
    )


class SqliteResultSetRepository:
    def __init__(self, database: Database) -> None:
        self._database = database

    def add(self, result_set: ResultSet) -> None:
        context = current_turn()
        entries = [
            {
                "handle": entry.handle,
                "asset_id": entry.asset_id,
                "evidence_class": entry.evidence_class,
                "graph_provenance": dict(entry.graph_provenance),
                "object_kind": entry.object_kind,
                "object_id": entry.object_id,
                "document_id": entry.document_id,
                "document_revision": entry.document_revision,
                "view_version": entry.view_version,
                "authority_fingerprint": entry.authority_fingerprint,
                "stale": entry.stale,
                "stale_reason": entry.stale_reason,
                "source_kind": entry.source_kind,
                "root_asset_id": entry.root_asset_id,
                "native_locator": dict(entry.native_locator),
                "read_fingerprint": entry.read_fingerprint,
            }
            for entry in result_set.entries
        ]
        # asset_ids_json 只作为历史同义投影（资产对象 ID），权威序列是 entries_json。
        asset_ids = [
            entry.asset_id
            for entry in result_set.entries
            if entry.object_kind == "asset" and entry.asset_id
        ] or list(result_set.asset_ids)
        with self._database.connect() as connection, connection:
            connection.execute(
                "INSERT OR REPLACE INTO agent_result_sets"
                " (id, scope_id, query, asset_ids_json, evidence_classes_json,"
                " graph_provenance_json, total, created_at, turn_id, attempt_no,"
                " entries_json, query_spec_json, coverage_json, continuation_json)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    result_set.id,
                    result_set.scope_id,
                    result_set.query,
                    json.dumps(asset_ids),
                    json.dumps(dict(result_set.evidence_classes)),
                    json.dumps(dict(result_set.graph_provenance)),
                    len(result_set.objects()),
                    result_set.created_at.isoformat(),
                    context.turn_id if context is not None else "",
                    context.attempt_no if context is not None else 0,
                    json.dumps(entries, ensure_ascii=False),
                    json.dumps(dict(result_set.query_spec), ensure_ascii=False),
                    json.dumps(dict(result_set.coverage), ensure_ascii=False),
                    json.dumps(dict(result_set.continuation), ensure_ascii=False),
                ),
            )

    def purge_other_attempts(self, turn_id: str, attempt_no: int) -> int:
        """同一回合只保留当前尝试的结果集。"""
        with self._database.connect() as connection, connection:
            cursor = connection.execute(
                "DELETE FROM agent_result_sets WHERE turn_id = ? AND attempt_no <> ?",
                (turn_id, attempt_no),
            )
        return cursor.rowcount

    def get(self, result_set_id: str) -> ResultSet | None:
        with self._database.connect() as connection:
            row = connection.execute(
                "SELECT * FROM agent_result_sets WHERE id = ?", (result_set_id,)
            ).fetchone()
        return _row_to_result_set(row) if row else None

    def list_for_scope(self, scope_id: str, limit: int) -> Sequence[ResultSet]:
        with self._database.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM agent_result_sets WHERE scope_id = ?"
                " ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (scope_id, max(1, limit)),
            ).fetchall()
        return [_row_to_result_set(row) for row in rows]
