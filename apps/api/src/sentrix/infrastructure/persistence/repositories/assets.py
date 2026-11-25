"""Asset / Observation 仓储。SQL 只出现在这一层。"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
from collections.abc import Sequence
from datetime import datetime

from sentrix.domain.media.capture_time import CaptureTime, restore_capture_timezone
from sentrix.domain.media.models import (
    OBSERVATION_ENTITY_TYPES,
    TEXT_IMPORT_SOURCE,
    Asset,
    AssetStatus,
    GpsPoint,
    MediaType,
    Observation,
    ObservationEntity,
    ObservationFact,
)
from sentrix.domain.media.ports import ObservationSemantics, PeopleSnapshotEntry
from sentrix.domain.media.source_metadata import SourceMetadata
from sentrix.infrastructure.persistence.database import Database
from sentrix.infrastructure.persistence.repositories.scope_versions import touch_content

_ASSET_COLUMNS = (
    "id, scope_id, file_name, media_type, path, mime_type, size_bytes, status,"
    " content_sha256, captured_at, gps_latitude, gps_longitude, created_at, updated_at,"
    " derived_kind, parent_asset_id, source_timestamp_sec, capture_time_json,"
    " external_source_id, metadata_json"
)


def _parse_datetime(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _row_to_asset(row: sqlite3.Row) -> Asset:
    latitude, longitude = row["gps_latitude"], row["gps_longitude"]
    capture_time = CaptureTime(**json.loads(row["capture_time_json"]))
    return Asset(
        id=row["id"],
        scope_id=row["scope_id"],
        file_name=row["file_name"],
        media_type=MediaType(row["media_type"]),
        path=row["path"],
        mime_type=row["mime_type"],
        size_bytes=row["size_bytes"],
        status=AssetStatus(row["status"]),
        content_sha256=row["content_sha256"] or "",
        captured_at=restore_capture_timezone(_parse_datetime(row["captured_at"]), capture_time),
        capture_time=capture_time,
        captured_location=(
            GpsPoint(latitude, longitude) if latitude is not None and longitude is not None else None
        ),
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
        # 迁移 0010 的三列。1.0 的 ``SELECT *`` 顺带把它们回了，PhotoBench 的关键帧
        # 分析读它们认血缘、算时间跨度——窄投影漏掉之后那条链在 2.0 就断了。
        derived_kind=row["derived_kind"],
        parent_asset_id=row["parent_asset_id"],
        source_timestamp_sec=row["source_timestamp_sec"],
        external_source_id=row["external_source_id"],
        source_metadata=SourceMetadata.from_dict(
            json.loads(row["metadata_json"] or "{}").get("source_metadata", {})
        ),
    )


class SqliteAssetRepository:
    def __init__(self, database: Database) -> None:
        self._database = database

    def add(self, asset: Asset) -> None:
        """插入一条**通用**资产（新导入的照片/视频/音频）。

        **血缘三列不在这里的列清单里**：这条路进来的从来不是派生物，它们的
        ``derived_kind`` / ``parent_asset_id`` / ``source_timestamp_sec`` 恒为 NULL
        （``Asset`` 上那三位就是默认 ``None``）。派生帧由 ``SqliteVideoRepository.add_derived``
        一次写齐。所以 ``_ASSET_COLUMNS``（读）比这里的 INSERT 列清单多三列是**有意**的——
        读要带回派生物的血缘，写只服务非派生物。
        """
        with self._database.connect() as connection, connection:
            self._insert(connection, asset)
            touch_content(connection, asset.scope_id)

    def get_or_add_text_source(self, asset: Asset) -> tuple[Asset, bool]:
        with self._database.connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if asset.external_source_id is None:
                row = connection.execute(
                    f"SELECT {_ASSET_COLUMNS} FROM assets WHERE scope_id = ?"
                    " AND content_sha256 = ? AND external_source_id IS NULL LIMIT 1",
                    (asset.scope_id, asset.content_sha256),
                ).fetchone()
            else:
                row = connection.execute(
                    f"SELECT {_ASSET_COLUMNS} FROM assets WHERE scope_id = ? AND external_source_id = ?",
                    (asset.scope_id, asset.external_source_id),
                ).fetchone()
            if row is not None:
                return _row_to_asset(row), False
            self._insert(connection, asset)
        return asset, True

    @staticmethod
    def _insert(connection: sqlite3.Connection, asset: Asset) -> None:
        connection.execute(
            "INSERT INTO assets (id, scope_id, file_name, media_type, path, mime_type,"
            " size_bytes, status, content_sha256, captured_at, gps_latitude, gps_longitude,"
            " created_at, updated_at, capture_time_json,"
            " external_source_id, metadata_json)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                asset.id,
                asset.scope_id,
                asset.file_name,
                asset.media_type.value,
                asset.path,
                asset.mime_type,
                asset.size_bytes,
                asset.status.value,
                asset.content_sha256,
                asset.captured_at.isoformat() if asset.captured_at else None,
                asset.captured_location.latitude if asset.captured_location else None,
                asset.captured_location.longitude if asset.captured_location else None,
                asset.created_at.isoformat(),
                asset.updated_at.isoformat(),
                json.dumps(dataclasses.asdict(asset.capture_time)),
                asset.external_source_id,
                json.dumps({"source_metadata": asset.source_metadata.to_dict()}, ensure_ascii=False),
            ),
        )

    def get(self, asset_id: str) -> Asset | None:
        with self._database.connect() as connection:
            row = connection.execute(
                f"SELECT {_ASSET_COLUMNS} FROM assets WHERE id = ?", (asset_id,)
            ).fetchone()
        return _row_to_asset(row) if row else None

    def get_many(self, asset_ids: Sequence[str]) -> dict[str, Asset]:
        unique = list(dict.fromkeys(asset_ids))
        if not unique:
            return {}
        placeholders = ",".join("?" for _ in unique)
        with self._database.connect() as connection:
            rows = connection.execute(
                f"SELECT {_ASSET_COLUMNS} FROM assets WHERE id IN ({placeholders})",
                tuple(unique),
            ).fetchall()
        return {str(row["id"]): _row_to_asset(row) for row in rows}

    def list_by_scope(self, scope_id: str | None, limit: int = 200) -> Sequence[Asset]:
        """``scope_id=None`` = 跨全部相册。

        过滤条件**只在有 scope 时才拼**（1.0 ``db.py:1514`` 的 ``if scope_id:``）——
        写成无条件的 ``WHERE scope_id = ?`` 会让空串查 ``scope_id = ''``，返回空表，
        而那个空表看起来与「这个相册真的没照片」一模一样。
        """
        where, params = ("", ()) if scope_id is None else (" WHERE scope_id = ?", (scope_id,))
        with self._database.connect() as connection:
            rows = connection.execute(
                f"SELECT {_ASSET_COLUMNS} FROM assets{where}"
                " ORDER BY capture_sort_key(COALESCE(captured_at, created_at)) DESC, id DESC LIMIT ?",
                (*params, limit),
            ).fetchall()
        return [_row_to_asset(row) for row in rows]

    def list_page(
        self,
        scope_id: str | None,
        *,
        media_type: str | None = None,
        sort: str = "captured",
        order: str = "desc",
        offset: int = 0,
        limit: int = 200,
    ) -> tuple[Sequence[Asset], int, dict[str, int]]:
        """资料库分页：返回 (当页资产, 当前筛选总数, 当前范围各类型计数)。

        计数查询覆盖完整范围，先取 200 条再统计会把「前 200 条」冒充总量。
        排序键与方向由调用方按白名单给；SQL 里只拼这两列常量表达式。
        """
        scope_clause = "" if scope_id is None else " WHERE scope_id = ?"
        scope_params: tuple[object, ...] = () if scope_id is None else (scope_id,)
        type_clause = " WHERE media_type = ?" if media_type else ""
        type_params: tuple[object, ...] = (media_type,) if media_type else ()
        if scope_id is None:
            where = type_clause
            params = type_params
        else:
            where = scope_clause if not media_type else f"{scope_clause} AND media_type = ?"
            params = (*scope_params, *type_params)

        sort_expression = "COALESCE(captured_at, created_at)" if sort == "captured" else "created_at"
        direction = "ASC" if order == "asc" else "DESC"

        with self._database.connect() as connection:
            counts_rows = connection.execute(
                f"SELECT media_type, COUNT(*) AS n FROM assets{scope_clause} GROUP BY media_type",
                scope_params,
            ).fetchall()
            counts = {str(row["media_type"]): int(row["n"]) for row in counts_rows}
            counts["all"] = sum(counts.values())
            total = counts.get(media_type or "", 0) if media_type else counts["all"]
            rows = connection.execute(
                f"SELECT {_ASSET_COLUMNS} FROM assets{where}"
                f" ORDER BY {sort_expression} {direction}, id {direction}"
                " LIMIT ? OFFSET ?",
                (*params, max(1, limit), max(0, offset)),
            ).fetchall()
        return [_row_to_asset(row) for row in rows], total, counts

    def find_by_hash(self, scope_id: str, content_sha256: str) -> Asset | None:
        with self._database.connect() as connection:
            row = connection.execute(
                f"SELECT {_ASSET_COLUMNS} FROM assets WHERE scope_id = ?"
                " AND content_sha256 = ? AND external_source_id IS NULL LIMIT 1",
                (scope_id, content_sha256),
            ).fetchone()
        return _row_to_asset(row) if row else None

    def update_status(self, asset_id: str, status: AssetStatus) -> None:
        with self._database.connect() as connection, connection:
            connection.execute(
                "UPDATE assets SET status = ?, updated_at = datetime('now') WHERE id = ?",
                (status.value, asset_id),
            )

    def find_file_by_hash(self, content_sha256: str) -> str | None:
        with self._database.connect() as connection:
            row = connection.execute(
                "SELECT path FROM assets WHERE content_sha256 = ? AND parent_asset_id IS NULL"
                " ORDER BY created_at, id LIMIT 1",
                (content_sha256,),
            ).fetchone()
        return str(row["path"]) if row else None


_OBSERVATION_COLUMNS = (
    "id, scope_id, asset_id, source_type, captured_at, confidence, caption, place, activity,"
    " event_type, ocr_text, objects_json, clothing_json, people_json, facts_json, revision,"
    " created_at, updated_at, source_text, short_caption, detail_caption, tags_json,"
    " entities_json, field_states_json, active_build_id"
)


def _json_facts(value: str | None) -> tuple[ObservationFact, ...]:
    """模型自报的候选事实。与 ``people_json`` 一样，**这里只解析，不校验**：
    字段齐不齐是 ``is_writable_fact`` 的判据，落库层再判一次会让那条规则有一半走不到。"""
    try:
        parsed = json.loads(value or "[]")
    except json.JSONDecodeError:
        return ()
    if not isinstance(parsed, list):
        return ()
    return tuple(
        ObservationFact(
            subject=str(item.get("subject") or ""),
            predicate=str(item.get("predicate") or ""),
            object=str(item.get("object") or ""),
            confidence=float(item.get("confidence") or 0.0),
        )
        for item in parsed
        if isinstance(item, dict)
    )


def people_names(value: str | None) -> tuple[str, ...]:
    """``people_json`` → 名字元组。

    写入侧（``entities.py`` 的 ``_append_person_snapshot``）存的是
    ``{"entity_id":…, "name":…, "status":…}``；1.0 把它整条 ``str()`` 进了词法投影
    （见 ``domain/retrieval/lexical.py`` 的字段表注释），2.0 只取名字。

    公开是因为 ``search_terms.sync_person_bridge`` 在**同一个事务里**直接从这一列
    重写 ``person_bridge`` 行：两处必须是同一个解析，否则「快照里有、投影里没有」。
    """
    try:
        parsed = json.loads(value or "[]")
    except json.JSONDecodeError:
        return ()
    if not isinstance(parsed, list):
        return ()
    names: list[str] = []
    for item in parsed:
        name = str(item.get("name") or "").strip() if isinstance(item, dict) else str(item).strip()
        if name and name not in names:
            names.append(name)
    return tuple(names)


def people_snapshot(value: str | None) -> tuple[PeopleSnapshotEntry, ...]:
    """``people_json`` → 带绑定状态的条目。**只解析，不校验**（与 ``people_names`` 同）。

    写入侧存的是 ``{"entity_id":…, "name":…, "status":…}``；模型自报的那一批可能只是
    字符串（``people_names`` 两种都吃）。两种都收成同一个形状：

    - dict → ``name`` 取 ``name``，``entity_id`` 取 ``entity_id``；
    - 裸字符串 → ``name`` 是它，``entity_id`` 是空串。

    **不去重。** ``people_names`` 去重是因为它产出的是给人看的名字表；这里产出的是
    「这张照片里有几个说不上名字的人」，去重会把这个计数改小——而 1.0 的
    ``sum(1 for p in people_values if not ...)`` 是在**原始列表**上数的。
    """
    try:
        parsed = json.loads(value or "[]")
    except json.JSONDecodeError:
        return ()
    if not isinstance(parsed, list):
        return ()
    entries: list[PeopleSnapshotEntry] = []
    for item in parsed:
        if isinstance(item, dict):
            entries.append(
                PeopleSnapshotEntry(
                    name=str(item.get("name") or "").strip(),
                    entity_id=str(item.get("entity_id") or ""),
                )
            )
        else:
            entries.append(PeopleSnapshotEntry(name=str(item).strip()))
    return tuple(entries)


def _json_list(value: str | None) -> tuple[str, ...]:
    try:
        parsed = json.loads(value or "[]")
    except json.JSONDecodeError:
        return ()
    if not isinstance(parsed, list):
        return ()
    return tuple(str(item) for item in parsed if isinstance(item, (str, int, float)))


def _json_entities(value: str | None) -> tuple[ObservationEntity, ...]:
    try:
        parsed = json.loads(value or "[]")
    except json.JSONDecodeError:
        return ()
    if not isinstance(parsed, list):
        return ()
    entities: list[ObservationEntity] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        entity_type = str(item.get("type") or item.get("entity_type") or "other").strip() or "other"
        if entity_type not in OBSERVATION_ENTITY_TYPES:
            entity_type = "other"
        evidence = item.get("evidence")
        entities.append(
            ObservationEntity(
                name=name,
                entity_type=entity_type,
                entity_id=str(item.get("entity_id") or ""),
                status=str(item.get("status") or "candidate"),
                evidence=tuple(str(value) for value in evidence) if isinstance(evidence, list) else (),
            )
        )
    return tuple(entities)


def _json_mapping(value: str | None) -> dict[str, str]:
    try:
        parsed = json.loads(value or "{}")
    except json.JSONDecodeError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {str(key): str(item) for key, item in parsed.items()}


def row_to_observation(row: sqlite3.Row) -> Observation:
    return Observation(
        id=row["id"],
        scope_id=row["scope_id"],
        asset_id=row["asset_id"],
        source_type=row["source_type"],
        captured_at=_parse_datetime(row["captured_at"]),
        confidence=row["confidence"],
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
        caption=row["caption"] or "",
        short_caption=row["short_caption"] or "",
        detail_caption=row["detail_caption"] or "",
        tags=_json_list(row["tags_json"]),
        entities=_json_entities(row["entities_json"]),
        field_states=_json_mapping(row["field_states_json"]),
        active_build_id=row["active_build_id"] or "",
        place=row["place"],
        activity=row["activity"],
        event_type=row["event_type"],
        ocr_text=row["ocr_text"] or "",
        objects=_json_list(row["objects_json"]),
        clothing=_json_list(row["clothing_json"]),
        people=people_names(row["people_json"]),
        facts=_json_facts(row["facts_json"]),
        revision=row["revision"],
        source_text=row["source_text"],
    )


class SqliteObservationRepository:
    def __init__(self, database: Database) -> None:
        self._database = database

    def add(self, observation: Observation) -> None:
        # 文本原件的观察 ID 由资产 ID 确定。并发重试保留第一次提交的观察。
        conflict = " ON CONFLICT(id) DO NOTHING" if observation.source_type == TEXT_IMPORT_SOURCE else ""
        with self._database.connect() as connection, connection:
            connection.execute(
                "INSERT INTO observations (id, scope_id, asset_id, source_type, captured_at,"
                " confidence, caption, place, activity, event_type, ocr_text, objects_json,"
                " clothing_json, people_json, facts_json, revision, created_at, updated_at, source_text,"
                " short_caption, detail_caption, tags_json, entities_json, field_states_json,"
                " active_build_id)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)" + conflict,
                (
                    observation.id,
                    observation.scope_id,
                    observation.asset_id,
                    observation.source_type,
                    observation.captured_at.isoformat() if observation.captured_at else None,
                    observation.confidence,
                    observation.caption,
                    observation.place,
                    observation.activity,
                    observation.event_type,
                    observation.ocr_text,
                    json.dumps(list(observation.objects), ensure_ascii=False),
                    json.dumps(list(observation.clothing), ensure_ascii=False),
                    json.dumps(
                        [{"name": name, "status": "confirmed"} for name in observation.people],
                        ensure_ascii=False,
                    ),
                    json.dumps([dataclasses.asdict(item) for item in observation.facts], ensure_ascii=False),
                    observation.revision,
                    observation.created_at.isoformat(),
                    observation.updated_at.isoformat(),
                    observation.source_text,
                    observation.short_caption,
                    observation.detail_caption,
                    json.dumps(list(observation.tags), ensure_ascii=False),
                    json.dumps(
                        [dataclasses.asdict(item) for item in observation.entities], ensure_ascii=False
                    ),
                    json.dumps(dict(observation.field_states), ensure_ascii=False),
                    observation.active_build_id or None,
                ),
            )
            touch_content(connection, observation.scope_id)

    def get(self, observation_id: str) -> Observation | None:
        with self._database.connect() as connection:
            row = connection.execute(
                f"SELECT {_OBSERVATION_COLUMNS} FROM observations WHERE id = ?", (observation_id,)
            ).fetchone()
        return row_to_observation(row) if row else None

    def get_many(self, observation_ids: Sequence[str]) -> dict[str, Observation]:
        unique = list(dict.fromkeys(observation_ids))
        if not unique:
            return {}
        placeholders = ",".join("?" for _ in unique)
        with self._database.connect() as connection:
            rows = connection.execute(
                f"SELECT {_OBSERVATION_COLUMNS} FROM observations WHERE id IN ({placeholders})",
                tuple(unique),
            ).fetchall()
        return {str(row["id"]): row_to_observation(row) for row in rows}

    def list_by_asset(self, asset_id: str) -> Sequence[Observation]:
        with self._database.connect() as connection:
            rows = connection.execute(
                f"SELECT {_OBSERVATION_COLUMNS} FROM observations WHERE asset_id = ?"
                " ORDER BY created_at DESC",
                (asset_id,),
            ).fetchall()
        return [row_to_observation(row) for row in rows]

    def latest_ocr_text(self, asset_id: str) -> str:
        """1.0 ``ocr_tool.py:544-548`` 的原样，只取一列、只取最新那条。"""
        with self._database.connect() as connection:
            row = connection.execute(
                "SELECT ocr_text FROM observations WHERE asset_id = ? ORDER BY updated_at DESC LIMIT 1",
                (asset_id,),
            ).fetchone()
        return str(row["ocr_text"] or "").strip() if row else ""

    def latest_people_snapshot(self, asset_id: str) -> Sequence[PeopleSnapshotEntry]:
        """1.0 ``tools.py:2578-2581`` 的原样。**只取最新那条，且只取一列。**

        不复用 ``list_by_asset`` 再挑第一条：那个按 ``created_at DESC`` 排（1.0 这里是
        ``updated_at DESC``），而且它会把整行观察读出来解析一遍——这里要的是**原始 JSON
        里的 entity_id 那一位**，而 ``row_to_observation`` 走的 ``people_names``
        恰好把它丢了。读整行再解析等于把丢掉的东西再从原始列里捞一次，绕。
        """
        with self._database.connect() as connection:
            row = connection.execute(
                "SELECT people_json FROM observations WHERE asset_id = ? ORDER BY updated_at DESC LIMIT 1",
                (asset_id,),
            ).fetchone()
        return people_snapshot(row["people_json"]) if row else ()

    def list_scope(self, scope_id: str, *, limit: int) -> Sequence[Observation]:
        with self._database.connect() as connection:
            rows = connection.execute(
                f"SELECT {_OBSERVATION_COLUMNS} FROM observations WHERE scope_id = ?"
                " ORDER BY created_at DESC LIMIT ?",
                (scope_id, limit),
            ).fetchall()
        return [row_to_observation(row) for row in rows]

    def has_source_text(self, scope_id: str) -> bool:
        with self._database.connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM observations WHERE scope_id = ? AND source_text != '' LIMIT 1",
                (scope_id,),
            ).fetchone()
        return row is not None

    def enrich(self, observation_id: str, *, semantics: ObservationSemantics) -> Observation:
        """写入 VLM 语义并把 ``revision`` 加一。

        ``revision`` 自增而不是由调用方给：它是**版本号**，两个并发富集如果各自带一个
        自认为正确的号，投影的过期判断就会退化成比大小。自增在 SQL 里是原子的。
        """
        with self._database.connect() as connection, connection:
            connection.execute(
                "UPDATE observations SET caption = ?, place = ?, activity = ?, event_type = ?,"
                " ocr_text = ?, objects_json = ?, clothing_json = ?, facts_json = ?,"
                " short_caption = ?, detail_caption = ?, tags_json = ?, entities_json = ?,"
                " field_states_json = ?, active_build_id = COALESCE(NULLIF(?, ''), active_build_id),"
                " source_text = COALESCE(NULLIF(source_text, ''), ?),"
                " confidence = MAX(confidence, ?), revision = revision + 1,"
                " updated_at = datetime('now') WHERE id = ?",
                (
                    semantics.caption,
                    semantics.place,
                    semantics.activity,
                    semantics.event_type,
                    semantics.ocr_text,
                    json.dumps(list(semantics.objects), ensure_ascii=False),
                    json.dumps(list(semantics.clothing), ensure_ascii=False),
                    json.dumps([dataclasses.asdict(item) for item in semantics.facts], ensure_ascii=False),
                    semantics.short_caption,
                    semantics.detail_caption,
                    json.dumps(list(semantics.tags), ensure_ascii=False),
                    json.dumps([dataclasses.asdict(item) for item in semantics.entities], ensure_ascii=False),
                    json.dumps(dict(semantics.field_states), ensure_ascii=False),
                    semantics.active_build_id,
                    semantics.source_text,
                    float(semantics.confidence),
                    observation_id,
                ),
            )
            scope_row = connection.execute(
                "SELECT scope_id FROM observations WHERE id = ?", (observation_id,)
            ).fetchone()
            if scope_row is not None:
                touch_content(connection, str(scope_row["scope_id"]))
        enriched = self.get(observation_id)
        if enriched is None:
            raise KeyError(observation_id)
        return enriched
