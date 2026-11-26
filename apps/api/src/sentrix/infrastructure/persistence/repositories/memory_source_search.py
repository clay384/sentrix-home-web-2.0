"""可重建的跨来源检索投影（迁移 0045）的读写层。

这张表**不是记忆权威**：每一行都能从当前图片事件/观察或视频原生记录重建，
``source_fingerprint`` 只用于判断“这次要不要重写”，不证明历史版本。

两类调用：

- ``reconcile_scope``：整 scope 重建（先写/更新，再删本次不再存在的行）；
- ``reconcile_target`` / ``reconcile_root``：只重建一个目标或一部源视频。

FTS 与主表在同一事务里同步；查询只有一个 FTS 表，因此调用方拿到的就是同一统计
口径下的名次，**不要在调用方把两张独立 FTS 表的原始 BM25 分相加**。
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sentrix.infrastructure.persistence.database import Database

#: 视频来源的投影在 root 维度整体重建时只清这几种 source_kind。
_VIDEO_SOURCE_KINDS = ("video_asset", "video_group", "video_scene", "video_keyframe")

_REQUIRED_FIELDS = (
    "scope_id",
    "object_kind",
    "source_kind",
    "object_id",
    "source_ref",
    "field_type",
    "search_text",
    "source_fingerprint",
)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _locator_json(value: object) -> str:
    locator = dict(value) if isinstance(value, Mapping) else {}
    return json.dumps(locator, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def purge_projection_rows(
    connection: sqlite3.Connection,
    *,
    root_asset_ids: Sequence[str] = (),
    object_ids: Sequence[str] = (),
    scope_id: str = "",
) -> int:
    """在调用方事务里清掉不再可交付的视频投影。

    删除/重处理必须与权威写入同一事务：``memory_source_search`` 没有外键，资产行删掉
    后这些行仍会被 FTS 扫到。这里按 **root**（整片/组/片段都以 root_asset_id 归属）
    和 **object_id**（共享事件失效后的旧摘要）两种键清，且同步清 FTS 行。
    """
    roots = tuple(dict.fromkeys(str(value) for value in root_asset_ids if str(value)))
    objects = tuple(dict.fromkeys(str(value) for value in object_ids if str(value)))
    if not roots and not objects:
        return 0
    clauses: list[str] = []
    params: list[object] = []
    if scope_id:
        clauses.append("scope_id = ?")
        params.append(scope_id)
    parts: list[str] = []
    if roots:
        parts.append("root_asset_id IN (" + ",".join("?" for _ in roots) + ")")
        params.extend(roots)
    if objects:
        parts.append("object_id IN (" + ",".join("?" for _ in objects) + ")")
        params.extend(objects)
    clauses.append("(" + " OR ".join(parts) + ")")
    deleted = 0
    rows = connection.execute(
        "SELECT id,rowid FROM memory_source_search WHERE " + " AND ".join(clauses),
        tuple(params),
    ).fetchall()
    for row in rows:
        connection.execute("DELETE FROM memory_source_search_fts WHERE rowid = ?", (int(row["rowid"]),))
    ids = [str(row["id"]) for row in rows]
    for start in range(0, len(ids), 500):
        chunk = tuple(ids[start : start + 500])
        holes = ",".join("?" for _ in chunk)
        cursor = connection.execute(f"DELETE FROM memory_source_search WHERE id IN ({holes})", chunk)
        deleted += int(cursor.rowcount)
    return deleted


def _record_id(
    *,
    scope_id: str,
    object_kind: str,
    source_kind: str,
    object_id: str,
    source_ref: str,
    field_type: str,
    locator_json: str,
) -> str:
    key = "\x1f".join(
        (scope_id, object_kind, source_kind, object_id, source_ref, field_type, locator_json)
    )
    return "mss_" + hashlib.sha256(key.encode()).hexdigest()[:32]


def _fts_query(text: str) -> str:
    """把用户输入变成 FTS5 的短语串；空查询返回空串。

    每个空白分隔的片段都整体加引号，既能挡住 FTS5 的 ``:`` / ``*`` / ``OR`` 语法，
    又让中文连续串保持为一个短语而不是被拆成运算符。
    """
    tokens = [token for token in re.split(r"\s+", text.strip()) if token]
    return " ".join('"' + token.replace('"', '""') + '"' for token in tokens)


@dataclass(frozen=True, slots=True)
class MemorySourceHit:
    record_id: str
    scope_id: str
    object_kind: str
    source_kind: str
    object_id: str
    root_asset_id: str
    source_ref: str
    field_type: str
    locator: Mapping[str, object]
    search_text: str
    source_fingerprint: str
    content_generation: int = 0
    index_generation: int = 0
    bm25: float = 0.0
    lexical_rank: int = 0


@dataclass(frozen=True, slots=True)
class ReconcileOutcome:
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    deleted: int = 0

    @property
    def changed(self) -> int:
        return self.inserted + self.updated + self.deleted

    def as_dict(self) -> dict[str, int]:
        return {
            "inserted": self.inserted,
            "updated": self.updated,
            "unchanged": self.unchanged,
            "deleted": self.deleted,
        }


class SqliteMemorySourceSearchRepository:
    def __init__(self, database: Database) -> None:
        self._database = database

    # ---- 写 -------------------------------------------------------------

    @staticmethod
    def _normalize(record: Mapping[str, object]) -> dict[str, object]:
        missing = [name for name in _REQUIRED_FIELDS if name not in record]
        if missing:
            raise ValueError("memory_source_search 行缺少字段: " + ",".join(missing))
        locator_json = _locator_json(record.get("locator"))
        values = {
            "scope_id": str(record["scope_id"]),
            "object_kind": str(record["object_kind"]),
            "source_kind": str(record["source_kind"]),
            "object_id": str(record["object_id"]),
            "root_asset_id": str(record.get("root_asset_id") or ""),
            "source_ref": str(record["source_ref"]),
            "field_type": str(record["field_type"]),
            "locator_json": locator_json,
            "search_text": str(record["search_text"]),
            "source_fingerprint": str(record["source_fingerprint"]),
        }
        values["id"] = _record_id(
            scope_id=str(values["scope_id"]),
            object_kind=str(values["object_kind"]),
            source_kind=str(values["source_kind"]),
            object_id=str(values["object_id"]),
            source_ref=str(values["source_ref"]),
            field_type=str(values["field_type"]),
            locator_json=locator_json,
        )
        return values

    @staticmethod
    def _sync_fts(connection: sqlite3.Connection, row: Mapping[str, object]) -> None:
        found = connection.execute(
            "SELECT rowid FROM memory_source_search WHERE id = ?", (row["id"],)
        ).fetchone()
        if found is None:
            return
        rowid = int(found["rowid"])
        connection.execute("DELETE FROM memory_source_search_fts WHERE rowid = ?", (rowid,))
        connection.execute(
            "INSERT INTO memory_source_search_fts"
            " (rowid, search_text, record_id, scope_id, object_kind, source_kind, object_id,"
            " root_asset_id, field_type, source_ref)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                rowid,
                row["search_text"],
                row["id"],
                row["scope_id"],
                row["object_kind"],
                row["source_kind"],
                row["object_id"],
                row["root_asset_id"],
                row["field_type"],
                row["source_ref"],
            ),
        )

    @classmethod
    def _write(
        cls,
        connection: sqlite3.Connection,
        record: Mapping[str, object],
        *,
        content_generation: int,
    ) -> str:
        row = cls._normalize(record)
        existing = connection.execute(
            "SELECT id, search_text, source_fingerprint, locator_json, content_generation"
            " FROM memory_source_search WHERE id = ?",
            (row["id"],),
        ).fetchone()
        now = _now()
        if existing is None:
            connection.execute(
                "INSERT INTO memory_source_search"
                " (id, scope_id, object_kind, source_kind, object_id, root_asset_id, source_ref,"
                " field_type, locator_json, search_text, source_fingerprint,"
                " content_generation, index_generation, created_at, updated_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0,?,?)",
                (
                    row["id"],
                    row["scope_id"],
                    row["object_kind"],
                    row["source_kind"],
                    row["object_id"],
                    row["root_asset_id"],
                    row["source_ref"],
                    row["field_type"],
                    row["locator_json"],
                    row["search_text"],
                    row["source_fingerprint"],
                    int(content_generation),
                    now,
                    now,
                ),
            )
            cls._sync_fts(connection, row)
            return "inserted"
        if (
            str(existing["search_text"]) == row["search_text"]
            and str(existing["source_fingerprint"]) == row["source_fingerprint"]
            and str(existing["locator_json"]) == row["locator_json"]
        ):
            # 原生 hash 没变就不重复写；content_generation 是诊断列，不单独触发重写。
            return "unchanged"
        connection.execute(
            "UPDATE memory_source_search SET scope_id=?, object_kind=?, source_kind=?,"
            " object_id=?, root_asset_id=?, source_ref=?, field_type=?, locator_json=?,"
            " search_text=?, source_fingerprint=?, content_generation=?, updated_at=?"
            " WHERE id=?",
            (
                row["scope_id"],
                row["object_kind"],
                row["source_kind"],
                row["object_id"],
                row["root_asset_id"],
                row["source_ref"],
                row["field_type"],
                row["locator_json"],
                row["search_text"],
                row["source_fingerprint"],
                int(content_generation),
                now,
                row["id"],
            ),
        )
        cls._sync_fts(connection, row)
        return "updated"

    def upsert_many(
        self,
        records: Sequence[Mapping[str, object]],
        *,
        content_generation: int = 0,
    ) -> ReconcileOutcome:
        counts = {"inserted": 0, "updated": 0, "unchanged": 0}
        with self._database.connect() as connection, connection:
            for record in records:
                counts[self._write(connection, record, content_generation=content_generation)] += 1
        return ReconcileOutcome(**counts, deleted=0)

    @staticmethod
    def _delete_ids(connection: sqlite3.Connection, ids: Sequence[str]) -> int:
        deleted = 0
        for start in range(0, len(ids), 500):
            chunk = tuple(ids[start : start + 500])
            holes = ",".join("?" for _ in chunk)
            rowids = [
                int(row["rowid"])
                for row in connection.execute(
                    f"SELECT rowid FROM memory_source_search WHERE id IN ({holes})", chunk
                ).fetchall()
            ]
            for rowid in rowids:
                connection.execute("DELETE FROM memory_source_search_fts WHERE rowid = ?", (rowid,))
            cursor = connection.execute(
                f"DELETE FROM memory_source_search WHERE id IN ({holes})", chunk
            )
            deleted += int(cursor.rowcount)
        return deleted

    @staticmethod
    def _stale_ids(
        connection: sqlite3.Connection, where: str, params: Sequence[object], keep: set[str]
    ) -> list[str]:
        rows = connection.execute(
            f"SELECT id FROM memory_source_search WHERE {where}", tuple(params)
        ).fetchall()
        return [str(row["id"]) for row in rows if str(row["id"]) not in keep]

    def reconcile_scope(
        self,
        scope_id: str,
        records: Sequence[Mapping[str, object]],
        *,
        content_generation: int = 0,
    ) -> ReconcileOutcome:
        keep = {str(self._normalize(record)["id"]) for record in records}
        counts = {"inserted": 0, "updated": 0, "unchanged": 0}
        with self._database.connect() as connection, connection:
            for record in records:
                counts[self._write(connection, record, content_generation=content_generation)] += 1
            stale = self._stale_ids(connection, "scope_id = ?", (scope_id,), keep)
            deleted = self._delete_ids(connection, stale)
        return ReconcileOutcome(**counts, deleted=deleted)

    def reconcile_target(
        self,
        *,
        scope_id: str,
        object_kind: str,
        source_kind: str,
        object_id: str,
        records: Sequence[Mapping[str, object]],
        content_generation: int = 0,
    ) -> ReconcileOutcome:
        keep = {self._normalize(record)["id"] for record in records}
        counts = {"inserted": 0, "updated": 0, "unchanged": 0}
        with self._database.connect() as connection, connection:
            for record in records:
                counts[self._write(connection, record, content_generation=content_generation)] += 1
            stale = self._stale_ids(
                connection,
                "scope_id = ? AND object_kind = ? AND source_kind = ? AND object_id = ?",
                (scope_id, object_kind, source_kind, object_id),
                {str(item) for item in keep},
            )
            deleted = self._delete_ids(connection, stale)
        return ReconcileOutcome(**counts, deleted=deleted)

    def reconcile_root(
        self,
        root_asset_id: str,
        records: Sequence[Mapping[str, object]],
        *,
        content_generation: int = 0,
    ) -> ReconcileOutcome:
        keep = {self._normalize(record)["id"] for record in records}
        counts = {"inserted": 0, "updated": 0, "unchanged": 0}
        slots = ",".join("?" for _ in _VIDEO_SOURCE_KINDS)
        with self._database.connect() as connection, connection:
            for record in records:
                counts[self._write(connection, record, content_generation=content_generation)] += 1
            stale = self._stale_ids(
                connection,
                f"root_asset_id = ? AND source_kind IN ({slots})",
                (root_asset_id, *_VIDEO_SOURCE_KINDS),
                {str(item) for item in keep},
            )
            deleted = self._delete_ids(connection, stale)
        return ReconcileOutcome(**counts, deleted=deleted)

    def purge(
        self,
        *,
        root_asset_ids: Sequence[str] = (),
        object_ids: Sequence[str] = (),
        scope_id: str = "",
    ) -> int:
        """删除/重处理用的独立事务入口；同事务调用方请用 ``purge_projection_rows``。"""
        with self._database.connect() as connection, connection:
            return purge_projection_rows(
                connection,
                root_asset_ids=root_asset_ids,
                object_ids=object_ids,
                scope_id=scope_id,
            )

    def count_for_root(self, root_asset_id: str) -> int:
        with self._database.connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS n FROM memory_source_search WHERE root_asset_id = ?",
                (root_asset_id,),
            ).fetchone()
        return int(row["n"]) if row else 0

    def delete_scope(self, scope_id: str) -> int:
        with self._database.connect() as connection, connection:
            ids = [
                str(row["id"])
                for row in connection.execute(
                    "SELECT id FROM memory_source_search WHERE scope_id = ?", (scope_id,)
                ).fetchall()
            ]
            return self._delete_ids(connection, ids)

    def delete_target(
        self, *, scope_id: str, object_kind: str, source_kind: str, object_id: str
    ) -> int:
        with self._database.connect() as connection, connection:
            ids = [
                str(row["id"])
                for row in connection.execute(
                    "SELECT id FROM memory_source_search"
                    " WHERE scope_id = ? AND object_kind = ? AND source_kind = ? AND object_id = ?",
                    (scope_id, object_kind, source_kind, object_id),
                ).fetchall()
            ]
            return self._delete_ids(connection, ids)

    def set_index_generation(self, scope_id: str, generation: int) -> None:
        with self._database.connect() as connection, connection:
            connection.execute(
                "UPDATE memory_source_search SET index_generation = ?, updated_at = ?"
                " WHERE scope_id = ?",
                (int(generation), _now(), scope_id),
            )

    # ---- 读 -------------------------------------------------------------

    @staticmethod
    def _hit(row: Mapping[str, Any], *, rank: int = 0, bm25: float = 0.0) -> MemorySourceHit:
        try:
            locator = json.loads(str(row["locator_json"] or "{}"))
        except json.JSONDecodeError:
            locator = {}
        return MemorySourceHit(
            record_id=str(row["id"]),
            scope_id=str(row["scope_id"]),
            object_kind=str(row["object_kind"]),
            source_kind=str(row["source_kind"]),
            object_id=str(row["object_id"]),
            root_asset_id=str(row["root_asset_id"]),
            source_ref=str(row["source_ref"]),
            field_type=str(row["field_type"]),
            locator=locator if isinstance(locator, Mapping) else {},
            search_text=str(row["search_text"]),
            source_fingerprint=str(row["source_fingerprint"]),
            content_generation=int(row["content_generation"]),
            index_generation=int(row["index_generation"]),
            bm25=float(bm25),
            lexical_rank=rank,
        )

    def list_for_scope(self, scope_id: str, *, limit: int = 10_000) -> tuple[MemorySourceHit, ...]:
        with self._database.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM memory_source_search WHERE scope_id = ?"
                " ORDER BY object_kind, source_kind, object_id, source_ref, field_type, locator_json"
                " LIMIT ?",
                (scope_id, int(limit)),
            ).fetchall()
        return tuple(self._hit(row) for row in rows)

    def list_for_object(
        self,
        *,
        scope_id: str,
        object_kind: str,
        source_kind: str,
        object_id: str,
    ) -> tuple[MemorySourceHit, ...]:
        with self._database.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM memory_source_search"
                " WHERE scope_id = ? AND object_kind = ? AND source_kind = ? AND object_id = ?"
                " ORDER BY field_type, source_ref, locator_json",
                (scope_id, object_kind, source_kind, object_id),
            ).fetchall()
        return tuple(self._hit(row) for row in rows)

    def search(
        self,
        query: str,
        *,
        scope_id: str,
        source_kinds: Sequence[str] = (),
        field_types: Sequence[str] = (),
        object_kinds: Sequence[str] = (),
        limit: int = 50,
    ) -> tuple[MemorySourceHit, ...]:
        """单一 FTS 表内的名次；返回值里的 ``bm25`` 不能被调用方跨表相加。"""
        match = _fts_query(query)
        if not match:
            return ()
        clauses = ["memory_source_search_fts MATCH ?", "m.scope_id = ?"]
        params: list[object] = [match, scope_id]
        for label, values in (
            ("m.source_kind", source_kinds),
            ("m.field_type", field_types),
            ("m.object_kind", object_kinds),
        ):
            unique = list(dict.fromkeys(str(value) for value in values if str(value)))
            if unique:
                clauses.append(f"{label} IN ({','.join('?' for _ in unique)})")
                params.extend(unique)
        params.append(int(limit))
        with self._database.connect() as connection:
            rows = connection.execute(
                "SELECT m.*, bm25(memory_source_search_fts) AS bm25"
                " FROM memory_source_search_fts"
                " JOIN memory_source_search m ON m.rowid = memory_source_search_fts.rowid"
                " WHERE " + " AND ".join(clauses) +
                " ORDER BY bm25(memory_source_search_fts) ASC, m.id ASC LIMIT ?",
                tuple(params),
            ).fetchall()
        return tuple(
            self._hit(row, rank=index + 1, bm25=float(row["bm25"]))
            for index, row in enumerate(rows)
        )

    def count(self, scope_id: str) -> int:
        with self._database.connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS n FROM memory_source_search WHERE scope_id = ?", (scope_id,)
            ).fetchone()
        return int(row["n"]) if row else 0
