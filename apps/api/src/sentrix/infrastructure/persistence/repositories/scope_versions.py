"""scope 内容/索引 epoch：缓存一致性只看这里的真实令牌。

旧 ``scope_postprocess.dirty_generation`` 只覆盖部分导入后处理，不能当全部修正、删除、
关系更新和索引刷新的依据。新表把“权威内容变了”和“某一页索引刷新了”分开记：

- ``content_generation``：观察、时地、有效证据、face 归属/描述/确认、人物关系、
  事件成员/文档/redirect、删除等权威写入都要递增。
- ``index_generation_json``：按索引名分别递增；只有该索引成功更新后才加。

没有覆盖完整的写入口时，调用方必须 ``cacheable=False``，不能用 TTL 假装一致。
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sentrix.domain.retrieval.query_embedding import (
    QueryEmbedder as QueryEmbedder,
)
from sentrix.domain.retrieval.query_embedding import (
    memoized_embed_query as memoized_embed_query,
)
from sentrix.domain.retrieval.query_embedding import (
    query_embedding_signature as query_embedding_signature,
)
from sentrix.domain.retrieval.query_embedding import (
    query_embedding_turn as query_embedding_turn,
)
from sentrix.infrastructure.persistence.database import Database

#: 本轮真实存在的索引令牌名。未来模态接入时新增名字，不复用旧名。
INDEX_NAMES = (
    "fts",
    "lexical",
    "text_vector",
    "visual_vector",
    "event_document_vector",
    "occurrence_terms",
    "video_memory",
    "memory_source_search",
)


@dataclass(frozen=True, slots=True)
class ScopeVersion:
    scope_id: str
    content_generation: int
    index_generations: Mapping[str, int] = field(default_factory=dict)
    updated_at: str = ""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _load(value: object) -> dict[str, int]:
    try:
        payload = json.loads(str(value or "{}"))
    except (TypeError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return {str(key): int(val) for key, val in payload.items() if isinstance(val, (int, float))}


def touch_content(connection: sqlite3.Connection, scope_id: str) -> None:
    """在权威写入的同一事务里递增内容 epoch。"""
    now = _now()
    connection.execute(
        "INSERT INTO memory_scope_state"
        " (scope_id, content_generation, index_generation_json, updated_at)"
        " VALUES (?, 2, '{}', ?)"
        " ON CONFLICT(scope_id) DO UPDATE SET"
        " content_generation = content_generation + 1, updated_at = excluded.updated_at",
        (scope_id, now),
    )


def touch_index(connection: sqlite3.Connection, scope_id: str, index_name: str) -> None:
    """某个索引成功更新后，在写事务内递增对应令牌。"""
    connection.execute(
        "INSERT OR IGNORE INTO memory_scope_state"
        " (scope_id, content_generation, index_generation_json, updated_at)"
        " VALUES (?, 1, '{}', ?)",
        (scope_id, _now()),
    )
    row = connection.execute(
        "SELECT index_generation_json FROM memory_scope_state WHERE scope_id = ?", (scope_id,)
    ).fetchone()
    generations = _load(row["index_generation_json"] if row else "{}")
    generations[index_name] = int(generations.get(index_name, 0)) + 1
    connection.execute(
        "UPDATE memory_scope_state SET index_generation_json = ?, updated_at = ?"
        " WHERE scope_id = ?",
        (json.dumps(generations, ensure_ascii=False, sort_keys=True), _now(), scope_id),
    )


class SqliteScopeVersions:
    def __init__(self, database: Database) -> None:
        self._database = database

    def ensure(self, scope_id: str) -> ScopeVersion:
        with self._database.connect() as connection, connection:
            connection.execute(
                "INSERT OR IGNORE INTO memory_scope_state"
                " (scope_id, content_generation, index_generation_json, updated_at)"
                " VALUES (?, 1, '{}', ?)",
                (scope_id, _now()),
            )
        return self.get(scope_id)

    def get(self, scope_id: str) -> ScopeVersion:
        with self._database.connect() as connection:
            row = connection.execute(
                "SELECT scope_id, content_generation, index_generation_json, updated_at"
                " FROM memory_scope_state WHERE scope_id = ?",
                (scope_id,),
            ).fetchone()
        if row is None:
            # 未登记不等于“版本 0”；调用方通过 exists() 判断是否可缓存。
            return ScopeVersion(scope_id=scope_id, content_generation=0)
        return ScopeVersion(
            scope_id=str(row["scope_id"]),
            content_generation=int(row["content_generation"]),
            index_generations=_load(row["index_generation_json"]),
            updated_at=str(row["updated_at"]),
        )

    def exists(self, scope_id: str) -> bool:
        with self._database.connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM memory_scope_state WHERE scope_id = ?", (scope_id,)
            ).fetchone()
        return row is not None

    def bump_content(self, scope_id: str) -> int:
        """权威内容写入事务内调用。返回新 generation。"""
        with self._database.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute(
                    "INSERT INTO memory_scope_state"
                    " (scope_id, content_generation, index_generation_json, updated_at)"
                    " VALUES (?, 2, '{}', ?)"
                    " ON CONFLICT(scope_id) DO UPDATE SET"
                    " content_generation = content_generation + 1, updated_at = excluded.updated_at",
                    (scope_id, _now()),
                )
                row = connection.execute(
                    "SELECT content_generation FROM memory_scope_state WHERE scope_id = ?",
                    (scope_id,),
                ).fetchone()
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        return int(row["content_generation"]) if row is not None else 1

    def bump_index(self, scope_id: str, index_name: str) -> int:
        """某个索引成功更新后调用。未登记的 scope 先登记。"""
        name = index_name.strip()
        if not name:
            raise ValueError("index_name 不能为空")
        with self._database.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute(
                    "INSERT OR IGNORE INTO memory_scope_state"
                    " (scope_id, content_generation, index_generation_json, updated_at)"
                    " VALUES (?, 1, '{}', ?)",
                    (scope_id, _now()),
                )
                row = connection.execute(
                    "SELECT index_generation_json FROM memory_scope_state WHERE scope_id = ?",
                    (scope_id,),
                ).fetchone()
                generations = _load(row["index_generation_json"] if row else "{}")
                generations[name] = int(generations.get(name, 0)) + 1
                connection.execute(
                    "UPDATE memory_scope_state SET index_generation_json = ?, updated_at = ?"
                    " WHERE scope_id = ?",
                    (json.dumps(generations, ensure_ascii=False, sort_keys=True), _now(), scope_id),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        return generations[name]

    def cacheable(self, scope_id: str) -> bool:
        """跨回合缓存需要写入口覆盖完整的证明。

        本轮 epoch 只覆盖了主要写入面，尚未证明 FTS/向量/关系/修正全部闭合；
        因此默认 cacheable=False。只有显式登记 ``coverage_complete=1`` 的 scope
        才允许复用，不用 TTL 假装一致。
        """
        version = self.get(scope_id)
        return int(version.index_generations.get("coverage_complete", 0)) == 1
