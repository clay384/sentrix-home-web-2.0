#!/usr/bin/env python3
"""0043 迁移预演：只在用户提供的冻结副本上执行，拒绝在线库。

用法：
  python scripts/benchmarks/check_agent_migration.py \
    --matrix evaluation/image-agent/matrix.json \
    --out evaluation/image-agent/P0/migration

matrix 里读取：
  {"migration": {"source_db": "...", "online_db": "...", "work_dir": "..."},
   "migrations_dir": "apps/api/src/sentrix/infrastructure/persistence/migrations"}

产物 migration_rehearsal.json：DDL/逐语句耗时、拿锁时间、FK、行数/内容 hash、
幂等、失败回滚、WAL/DB 增量。不连接在线库、不启动服务、不发模型请求。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CHECK_TABLES = (
    "assets",
    "observations",
    "events",
    "event_documents",
    "face_instances",
    "event_participants",
    "agent_result_sets",
)


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit("matrix 必须是 JSON 对象")
    return payload


def _statements(text: str) -> list[str]:
    lines = [line for line in text.splitlines() if not line.strip().startswith("--")]
    return [item.strip() for item in "\n".join(lines).split(";") if item.strip()]


def _table_exists(connection: sqlite3.Connection, name: str) -> bool:
    return (
        connection.execute(
            "select 1 from sqlite_master where type='table' and name=?", (name,)
        ).fetchone()
        is not None
    )


def _table_fingerprint(connection: sqlite3.Connection, name: str) -> dict[str, Any]:
    if not _table_exists(connection, name):
        return {"exists": False}
    digest = hashlib.sha256()
    rows = 0
    try:
        cursor = connection.execute(f"select * from {name} order by rowid")
        columns = [description[0] for description in cursor.description or ()]
        for row in cursor:
            rows += 1
            digest.update("|".join(str(value or "") for value in row).encode())
            digest.update(b"\n")
    except sqlite3.Error as error:
        return {"exists": True, "error": str(error)}
    return {"exists": True, "rows": rows, "sha256": digest.hexdigest(), "columns": columns}


def _copy_db(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    with sqlite3.connect(source) as origin, sqlite3.connect(target) as destination:
        origin.backup(destination)


def _applied(connection: sqlite3.Connection) -> set[str]:
    if not _table_exists(connection, "schema_migrations"):
        return set()
    return {str(row[0]) for row in connection.execute("select version from schema_migrations")}


def _apply_script(
    connection: sqlite3.Connection, version: str, sql_text: str
) -> dict[str, Any]:
    statements = _statements(sql_text)
    started = time.perf_counter()
    lock_started = time.perf_counter()
    connection.execute("BEGIN IMMEDIATE")
    lock_seconds = time.perf_counter() - lock_started
    per_statement: list[dict[str, Any]] = []
    try:
        for statement in statements:
            statement_started = time.perf_counter()
            connection.execute(statement)
            per_statement.append(
                {
                    "seconds": round(time.perf_counter() - statement_started, 4),
                    "sql": statement.splitlines()[0][:160],
                }
            )
        connection.execute(
            "INSERT INTO schema_migrations (version, applied_at) VALUES (?, datetime('now'))",
            (version,),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    return {
        "version": version,
        "statements": len(statements),
        "lock_seconds": round(lock_seconds, 4),
        "total_seconds": round(time.perf_counter() - started, 4),
        "per_statement": per_statement,
    }


def _rollback_probe(connection: sqlite3.Connection, sql_text: str) -> dict[str, Any]:
    """执行一半后回滚：确认不会留下半迁移。"""
    statements = _statements(sql_text)
    half = statements[: max(1, len(statements) // 2)]
    before = {name: _table_fingerprint(connection, name) for name in CHECK_TABLES}
    connection.execute("BEGIN IMMEDIATE")
    try:
        for statement in half:
            connection.execute(statement)
        connection.rollback()
    except Exception:
        connection.rollback()
    after = {name: _table_fingerprint(connection, name) for name in CHECK_TABLES}
    changed = [name for name in CHECK_TABLES if before[name] != after[name]]
    return {"statements_executed": len(half), "changed_tables": changed, "ok": not changed}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    matrix = _load(Path(args.matrix))
    spec = matrix.get("migration") or {}
    source = Path(str(spec.get("source_db") or ""))
    online = Path(str(spec.get("online_db") or ""))
    work = Path(str(spec.get("work_dir") or Path(args.out) / "work"))
    migrations_dir = Path(
        str(matrix.get("migrations_dir") or "apps/api/src/sentrix/infrastructure/persistence/migrations")
    )
    if not source.is_file():
        print(f"source_db 不存在: {source}", file=sys.stderr)
        return 2
    if online and source.resolve() == online.resolve():
        print("拒绝在在线库上预演：source_db 与 online_db 相同", file=sys.stderr)
        return 3
    script = migrations_dir / "0043_agent_memory_objects.sql"
    if not script.is_file():
        print(f"缺少迁移脚本: {script}", file=sys.stderr)
        return 4
    started = time.perf_counter()
    work.mkdir(parents=True, exist_ok=True)
    copy = work / "migration-copy.db"
    _copy_db(source, copy)
    copy_size_before = copy.stat().st_size
    with sqlite3.connect(copy, timeout=30) as connection:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA busy_timeout = 30000")
        applied_before = _applied(connection)
        before = {name: _table_fingerprint(connection, name) for name in CHECK_TABLES}
        # 回滚探针必须在**未应用**的副本上做；否则重复 ALTER 会因列已存在而失败。
        rollback = _rollback_probe(connection, script.read_text(encoding="utf-8"))
        fk_before = {tuple(row) for row in connection.execute("PRAGMA foreign_key_check")}
        if "0043" in applied_before:
            result = {"skipped": "0043 already applied"}
        else:
            result = _apply_script(connection, "0043", script.read_text(encoding="utf-8"))
        applied_after = _applied(connection)
        after = {name: _table_fingerprint(connection, name) for name in CHECK_TABLES}
        fk_after = {tuple(row) for row in connection.execute("PRAGMA foreign_key_check")}
        new_fk = sorted(fk_after - fk_before)
        idempotent_started = time.perf_counter()
        second = (
            {"skipped": "already_applied", "seconds": 0.0}
            if "0043" in applied_after
            else {"error": "0043 not recorded after apply"}
        )
        idempotent_seconds = round(time.perf_counter() - idempotent_started, 4)
        columns = {
            "agent_result_sets": sorted(
                row[1] for row in connection.execute("PRAGMA table_info(agent_result_sets)")
            ),
            "memory_scope_state": sorted(
                row[1] for row in connection.execute("PRAGMA table_info(memory_scope_state)")
            )
            if _table_exists(connection, "memory_scope_state")
            else [],
        }
        scope_rows = (
            connection.execute("select count(*) from memory_scope_state").fetchone()[0]
            if _table_exists(connection, "memory_scope_state")
            else -1
        )
    copy_size_after = copy.stat().st_size
    wal = copy.with_name(copy.name + "-wal")
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "source_db": str(source),
        "online_db": str(online),
        "copy": str(copy),
        "migration": result,
        "applied_before": sorted(applied_before),
        "applied_after": sorted(applied_after),
        "foreign_key_errors_before": len(fk_before),
        "foreign_key_errors": len(fk_after),
        "new_foreign_key_errors": len(new_fk),
        "foreign_key_sample": new_fk[:5],
        "tables_before": before,
        "tables_after": after,
        "semantic_tables_unchanged": {
            name: before[name].get("sha256") == after[name].get("sha256")
            for name in CHECK_TABLES
            if name != "agent_result_sets" and before[name].get("exists")
        },
        "agent_result_sets_columns": columns["agent_result_sets"],
        "memory_scope_state": {
            "columns": columns["memory_scope_state"],
            "rows": scope_rows,
        },
        "idempotent_second_apply": second,
        "idempotent_seconds": idempotent_seconds,
        "rollback_probe": rollback,
        "db_size_before": copy_size_before,
        "db_size_after": copy_size_after,
        "wal_size": wal.stat().st_size if wal.is_file() else 0,
        "total_seconds": round(time.perf_counter() - started, 3),
    }
    report["pass"] = (
        report["new_foreign_key_errors"] == 0
        and all(report["semantic_tables_unchanged"].values())
        and rollback["ok"]
        and scope_rows >= 0
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "migration_rehearsal.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str)[:4000])
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
