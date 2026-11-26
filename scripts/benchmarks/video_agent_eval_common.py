"""Shared read-only helpers for the P8 video/ATM evaluation tooling.

No application imports: these scripts must stay runnable on a candidate checkout
without importing Sentrix or PhotoBench, so syntax/identity checks do not depend
on a model, a database server or a running service.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "video-agent-eval-v1"
IMAGE_FREEZE_SCHEMA = "video-agent-image-freeze-v1"
MEMORY_FREEZE_SCHEMA = "video-agent-memory-freeze-v1"
VIDEO_MANIFEST_SCHEMA = "video-agent-video-manifest-v1"
NATIVE_EXPORT_SCHEMA = "video-agent-native-memory-v1"
SOURCE_MAPPING_SCHEMA = "video-agent-source-mapping-v1"
INVENTORY_SCHEMA = "video-agent-memory-inventory-v1"

VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".m4v", ".avi", ".mkv"})
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"})
MEDIA_SUFFIXES = IMAGE_SUFFIXES | VIDEO_SUFFIXES | frozenset(
    {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".txt", ".md"}
)

CONFIG_BLOCKS = ("source", "candidate", "qa", "build", "evaluation", "identity")
SENSITIVE_KEY_PARTS = ("api_key", "apikey", "secret", "password", "access_token", "auth_token")


class ToolError(RuntimeError):
    """Expected, reportable failure; CLI prints it without a traceback."""


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ToolError(f"JSON 文件不存在: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ToolError(f"JSON 解析失败 {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ToolError(f"JSON 顶层必须是对象: {path}")
    return payload


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ToolError(f"JSONL 文件不存在: {path}")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ToolError(f"JSONL 第 {number} 行解析失败 {path}: {error}") from error
            if not isinstance(value, dict):
                raise ToolError(f"JSONL 第 {number} 行必须是对象: {path}")
            rows.append(value)
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _secret_key(key: str) -> bool:
    lowered = key.lower()
    return any(part in lowered for part in SENSITIVE_KEY_PARTS)


def assert_no_secret_keys(value: Any, where: str = "$") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if _secret_key(str(key)):
                raise ToolError(f"配置文件禁止写入密钥字段: {where}.{key}")
            assert_no_secret_keys(child, f"{where}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            assert_no_secret_keys(child, f"{where}[{index}]")


def load_config(path: Path) -> dict[str, Any]:
    config = read_json(path)
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ToolError(
            f"配置 schema_version 必须是 {SCHEMA_VERSION}，实际 {config.get('schema_version')!r}"
        )
    if not isinstance(config.get("scope_id"), str) or not config["scope_id"]:
        raise ToolError("配置缺少 scope_id")
    for block in CONFIG_BLOCKS:
        if not isinstance(config.get(block), dict):
            raise ToolError(f"配置缺少对象块: {block}")
    assert_no_secret_keys(config)
    return config


def dig(config: Any, dotted: str, default: Any = None) -> Any:
    value = config
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def needed(config: Any, dotted: str, *, kind: type | tuple[type, ...] = str) -> Any:
    value = dig(config, dotted)
    if value is None or value == "" or (isinstance(value, (list, dict)) and not value):
        raise ToolError(f"配置缺少必需字段: {dotted}")
    if not isinstance(value, kind):
        raise ToolError(f"配置字段类型错误: {dotted}")
    return value


def config_path(config: Any, dotted: str) -> Path:
    return Path(str(needed(config, dotted)))


def normalized_api_url(url: str) -> str:
    base = url.rstrip("/")
    if not base.endswith("/api/v1"):
        base += "/api/v1"
    return base


def _redact(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    if parts.port:
        host += f":{parts.port}"
    return urllib.parse.urlunsplit((parts.scheme, host, parts.path, parts.query, ""))


def http_json(
    url: str,
    *,
    method: str = "GET",
    payload: Any = None,
    timeout: float = 30.0,
) -> Any:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:2000]
        raise ToolError(f"HTTP {error.code} {_redact(url)}: {detail}") from error
    except urllib.error.URLError as error:
        raise ToolError(f"无法连接 {_redact(url)}: {error.reason}") from error
    try:
        return json.loads(body) if body else None
    except json.JSONDecodeError as error:
        raise ToolError(f"响应不是 JSON {_redact(url)}: {error}") from error


def git_identity(repository: Path | None) -> dict[str, Any]:
    """Actual checkout identity; no synthetic hash when Git is unavailable."""
    identity: dict[str, Any] = {
        "repository": str(repository) if repository else None,
        "revision": None,
        "dirty": None,
        "dirty_sha256": None,
        "error": None,
    }
    if repository is None or not repository.is_dir():
        identity["error"] = "repository_missing"
        return identity

    def run(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", "-C", str(repository), *args],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return None
        return result.stdout

    revision = run("rev-parse", "HEAD")
    if revision is None:
        identity["error"] = "not_a_git_checkout"
        return identity
    identity["revision"] = revision.strip()
    status = run("status", "--porcelain", "--untracked-files=normal")
    diff = run("diff", "--binary", "HEAD")
    if status is None or diff is None:
        identity["error"] = "git_identity_failed"
        return identity
    untracked = [
        line[3:]
        for line in status.splitlines()
        if line.startswith("?? ")
    ]
    digest = hashlib.sha256()
    digest.update(diff.encode("utf-8", "replace"))
    for relative in sorted(untracked):
        path = repository / relative
        digest.update(b"\0" + relative.encode("utf-8", "replace"))
        if path.is_file() and not path.is_symlink():
            digest.update(bytes.fromhex(sha256_file(path)))
    identity["dirty"] = bool(status.strip())
    identity["dirty_sha256"] = digest.hexdigest() if status.strip() else None
    identity["untracked"] = untracked
    return identity


def migrations_contract(migrations_dir: Path | None) -> dict[str, Any]:
    if migrations_dir is None or not migrations_dir.is_dir():
        return {"error": "migrations_missing", "files": {}, "sha256": None}
    files: dict[str, str] = {}
    for path in sorted(migrations_dir.glob("*.sql")):
        if path.is_file() and not path.is_symlink():
            files[path.name] = sha256_file(path)
    if not files:
        return {"error": "migrations_empty", "files": {}, "sha256": None}
    return {"error": None, "files": files, "sha256": canonical_sha(files)}


@contextlib.contextmanager
def readonly_database(data_dir: Path) -> Iterator[sqlite3.Connection]:
    """Consistent, read-only view of a live SQLite DB via the backup API."""
    database = data_dir / "sentrix.db"
    if not database.is_file():
        raise ToolError(f"候选 SQLite 不存在: {database}")
    with tempfile.TemporaryDirectory(prefix=".video-agent-sqlite-") as temporary:
        destination = Path(temporary) / "snapshot.db"
        try:
            source = sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=30)
        except sqlite3.Error as error:
            raise ToolError(f"无法只读打开 SQLite {database}: {error}") from error
        try:
            target = sqlite3.connect(destination)
            try:
                source.backup(target)
            finally:
                target.close()
        finally:
            source.close()
        connection = sqlite3.connect(destination)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        try:
            yield connection
        finally:
            connection.close()


def table_exists(connection: sqlite3.Connection, table: str) -> bool:
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    return row is not None


def columns(connection: sqlite3.Connection, table: str) -> set[str]:
    if not table_exists(connection, table):
        return set()
    return {str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})")}


def query(connection: sqlite3.Connection, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
    try:
        return [dict(row) for row in connection.execute(sql, tuple(params)).fetchall()]
    except sqlite3.Error as error:
        raise ToolError(f"SQLite 查询失败: {error}") from error


def scalar(connection: sqlite3.Connection, sql: str, params: Sequence[Any] = ()) -> Any:
    try:
        row = connection.execute(sql, tuple(params)).fetchone()
    except sqlite3.Error as error:
        raise ToolError(f"SQLite 查询失败: {error}") from error
    return None if row is None else row[0]


def fingerprint_rows(rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        values = (str(row.get(field) if row.get(field) is not None else "") for field in fields)
        digest.update("|".join(values).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _media_refs(row: dict[str, Any]) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    for key in (
        "retrieval_media_refs",
        "answer_evidence_media_refs",
        "alternative_evidence_media_refs",
    ):
        for item in row.get(key) or []:
            if isinstance(item, dict):
                refs.append(item)
    for key in ("target_media_refs",):
        definition = row.get("evaluation") or {}
        for item in definition.get(key) or []:
            if isinstance(item, dict):
                refs.append(item)
    return refs


def media_types_in_row(row: dict[str, Any]) -> set[str]:
    types = {str(ref.get("media_type") or "") for ref in _media_refs(row)} - {""}
    if row.get("retrieval_video_ids") or row.get("answer_evidence_video_ids"):
        types.add("video")
    if row.get("alternative_evidence_video_sets"):
        types.add("video")
    return types


def is_video_row(row: dict[str, Any]) -> bool:
    return "video" in media_types_in_row(row)


def is_pure_image_row(row: dict[str, Any]) -> bool:
    if is_video_row(row):
        return False
    required = row.get("required_evidence_sources") or []
    if isinstance(required, list):
        for item in required:
            if str(item) not in {"event_summary", "image", "photo"}:
                return False
    return media_types_in_row(row) <= {"image"}


def load_album_manifest(album_dir: Path) -> dict[str, Any]:
    return read_json(album_dir / "manifest.json")


def video_entries(
    album_dir: Path,
    manifest: dict[str, Any],
    *,
    hash_files: bool = True,
) -> list[dict[str, Any]]:
    relative_paths = manifest.get("videos") or []
    if not isinstance(relative_paths, list) or not relative_paths:
        raise ToolError("album manifest 没有 videos 列表")
    entries: list[dict[str, Any]] = []
    stems: set[str] = set()
    names: set[str] = set()
    for raw in relative_paths:
        relative = str(raw).replace("\\", "/")
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ToolError(f"manifest 视频路径越界: {relative}")
        path = album_dir / relative
        if not path.is_file():
            raise ToolError(f"manifest 视频不存在: {path}")
        if path.suffix.lower() not in VIDEO_SUFFIXES:
            raise ToolError(f"manifest 视频后缀不支持: {path}")
        video_id = path.stem
        if video_id in stems:
            raise ToolError(f"manifest 视频文件名主干重复，media_id 不唯一: {video_id}")
        if path.name in names:
            raise ToolError(f"manifest 视频文件名重复: {path.name}")
        stems.add(video_id)
        names.add(path.name)
        entry: dict[str, Any] = {
            "video_id": video_id,
            "file_name": path.name,
            "relative_path": relative,
            "size_bytes": path.stat().st_size,
            "readable": os.access(path, os.R_OK),
            "sha256": sha256_file(path) if hash_files else None,
        }
        if not entry["readable"]:
            raise ToolError(f"manifest 视频不可读: {path}")
        entries.append(entry)
    entries.sort(key=lambda item: (item["relative_path"], item["video_id"]))
    return entries


def probe_video(path: Path, timeout: float = 30.0) -> dict[str, Any] | None:
    executable = shutil.which("ffprobe")
    if executable is None:
        return None
    try:
        result = subprocess.run(
            [
                executable,
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        payload = json.loads(result.stdout)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return None
    streams = payload.get("streams") or []
    video = next((item for item in streams if item.get("codec_type") == "video"), None)
    audio = [item for item in streams if item.get("codec_type") == "audio"]
    duration = None
    try:
        duration = float((payload.get("format") or {}).get("duration"))
    except (TypeError, ValueError):
        duration = None
    return {
        "has_audio": bool(audio),
        "audio_streams": len(audio),
        "width": int(video.get("width") or 0) if video else 0,
        "height": int(video.get("height") or 0) if video else 0,
        "duration_sec": duration,
    }


def _buckets(values: Sequence[float | int]) -> tuple[float, float] | None:
    ordered = sorted(float(value) for value in values)
    if len(ordered) < 3:
        return None
    return ordered[len(ordered) // 3], ordered[(2 * len(ordered)) // 3]


def _bucket(value: float | int | None, thresholds: tuple[float, float] | None) -> str:
    if value is None or thresholds is None:
        return "unknown"
    low, high = thresholds
    if float(value) <= low:
        return "small"
    if float(value) <= high:
        return "medium"
    return "large"


def select_pilot(
    entries: Sequence[dict[str, Any]],
    *,
    seed: int,
    size: int,
    probe: bool,
    probe_results: dict[str, dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Deterministic, answer-independent coverage selection over probe strata."""
    if size <= 0:
        raise ToolError("pilot_size 必须为正")
    probes = probe_results or {}
    durations: list[float] = []
    sizes: list[int] = []
    for entry in entries:
        info = probes.get(entry["video_id"]) if probe else None
        if info and info.get("duration_sec") is not None:
            durations.append(float(info["duration_sec"]))
        sizes.append(int(entry["size_bytes"]))
    duration_thresholds = _buckets(durations)
    size_thresholds = _buckets(sizes)

    features: dict[str, dict[str, str]] = {}
    for entry in entries:
        info = probes.get(entry["video_id"]) if probe else None
        width = int((info or {}).get("width") or 0)
        height = int((info or {}).get("height") or 0)
        if width and height:
            orientation = "portrait" if height > width else "landscape" if width > height else "square"
        else:
            orientation = "unknown"
        audio_state = (
            "unknown"
            if info is None
            else "audio" if info.get("has_audio") else "no_audio"
        )
        features[entry["video_id"]] = {
            "audio": audio_state,
            "orientation": orientation,
            "duration": _bucket((info or {}).get("duration_sec"), duration_thresholds),
            "size": _bucket(int(entry["size_bytes"]), size_thresholds),
        }

    order = sorted(
        entries,
        key=lambda item: hashlib.sha256(f"{seed}:{item['video_id']}".encode()).hexdigest(),
    )
    selected: list[tuple[dict[str, Any], str]] = []
    seen: dict[str, set[str]] = {key: set() for key in ("audio", "orientation", "duration", "size")}
    for entry in order:
        feature = features[entry["video_id"]]
        if any(feature[key] not in seen[key] for key in seen):
            selected.append((entry, "stratum_coverage"))
            for key in seen:
                seen[key].add(feature[key])
        if len(selected) >= size:
            break
    if len(selected) < size:
        chosen = {item["video_id"] for item, _ in selected}
        for entry in order:
            if entry["video_id"] not in chosen:
                selected.append((entry, "fill"))
                if len(selected) >= size:
                    break

    coverage = {
        key: {
            value: sum(1 for item, _ in selected if features[item["video_id"]][key] == value)
            for value in sorted({features[item["video_id"]][key] for item in entries})
        }
        for key in seen
    }
    present = {key: {features[item["video_id"]][key] for item in entries} for key in seen}
    chosen = {key: {features[item["video_id"]][key] for item, _ in selected} for key in seen}
    missing = sorted(
        f"{key}:{value}"
        for key in seen
        for value in present[key] - chosen[key]
    )
    return {
        "seed": seed,
        "requested": size,
        "selected": [
            {**entry, "features": features[entry["video_id"]], "selection": reason}
            for entry, reason in selected
        ],
        "coverage": coverage,
        "missing_categories": missing,
        "probe_available": bool(probes) if probe else False,
        "duration_thresholds": duration_thresholds,
        "size_thresholds": size_thresholds,
    }


def ensure_under(path: Path, root: Path, label: str) -> None:
    resolved = path.resolve()
    root_resolved = root.resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise ToolError(f"{label} 必须位于 {root_resolved} 之下: {resolved}")



def _original_filter(connection: sqlite3.Connection, alias: str) -> str:
    asset_columns = columns(connection, "assets")
    return f"{alias}.parent_asset_id IS NULL" if "parent_asset_id" in asset_columns else "1=1"


def scope_generations(connection: sqlite3.Connection, scope_id: str) -> dict[str, Any]:
    if not table_exists(connection, "memory_scope_state"):
        return {"content_generation": 0, "index_generations": {}, "updated_at": None}
    rows = query(
        connection,
        "SELECT content_generation, index_generation_json, updated_at"
        " FROM memory_scope_state WHERE scope_id=?",
        (scope_id,),
    )
    if not rows:
        return {"content_generation": 0, "index_generations": {}, "updated_at": None}
    row = rows[0]
    try:
        generations = json.loads(str(row.get("index_generation_json") or "{}"))
    except json.JSONDecodeError:
        generations = {"unparseable": str(row.get("index_generation_json"))}
    return {
        "content_generation": int(row.get("content_generation") or 0),
        "index_generations": generations,
        "updated_at": row.get("updated_at"),
    }


def image_authority(connection: sqlite3.Connection, scope_id: str) -> dict[str, Any]:
    """Authoritative image fields plus original-image event membership hashes.

    Deliberately field-level: a whole-database file hash cannot distinguish a
    video migration from an image rewrite, and is not portable across restore.
    """
    original = _original_filter(connection, "a")
    asset_columns = columns(connection, "assets")
    derived = (
        "a.derived_kind AS derived_kind, a.parent_asset_id AS parent_asset_id"
        if "parent_asset_id" in asset_columns
        else "NULL AS derived_kind, NULL AS parent_asset_id"
    )
    assets = query(
        connection,
        f"SELECT a.id, a.file_name, a.media_type, a.content_sha256, a.status,"
        f" a.captured_at, a.size_bytes, {derived}"
        " FROM assets a WHERE a.scope_id=? AND a.media_type='image' AND "
        + original
        + " ORDER BY a.id",
        (scope_id,),
    )
    asset_ids = {str(row["id"]) for row in assets}
    observations = query(
        connection,
        "SELECT o.id, o.asset_id, o.revision, o.source_type, o.caption, o.ocr_text, o.detail_json"
        " FROM observations o JOIN assets a ON a.id=o.asset_id"
        " WHERE a.scope_id=? AND a.media_type='image' AND "
        + original
        + " ORDER BY o.id",
        (scope_id,),
    )
    observations = [
        {
            **{key: row[key] for key in ("id", "asset_id", "revision", "source_type", "caption", "ocr_text")},
            "detail_sha256": sha256_text(str(row.get("detail_json") or "")),
        }
        for row in observations
    ]
    members = query(
        connection,
        "SELECT eo.event_id, eo.observation_id, o.asset_id"
        " FROM event_observations eo"
        " JOIN observations o ON o.id=eo.observation_id"
        " JOIN assets a ON a.id=o.asset_id"
        " JOIN events e ON e.id=eo.event_id"
        " WHERE a.scope_id=? AND e.scope_id=?"
        " AND a.media_type='image' AND "
        + original
        + " ORDER BY eo.event_id, eo.observation_id",
        (scope_id, scope_id),
    )
    by_event: dict[str, dict[str, list[str]]] = {}
    for row in members:
        bucket = by_event.setdefault(str(row["event_id"]), {"observation_ids": [], "asset_ids": []})
        bucket["observation_ids"].append(str(row["observation_id"]))
        if str(row["asset_id"]) not in bucket["asset_ids"]:
            bucket["asset_ids"].append(str(row["asset_id"]))
    event_members = [
        {
            "event_id": event_id,
            "observation_ids": sorted(bucket["observation_ids"]),
            "asset_ids": sorted(bucket["asset_ids"]),
            "member_count": len(bucket["observation_ids"]),
            "members_sha256": canonical_sha(
                {
                    "event_id": event_id,
                    "observation_ids": sorted(bucket["observation_ids"]),
                    "asset_ids": sorted(bucket["asset_ids"]),
                }
            ),
        }
        for event_id, bucket in sorted(by_event.items())
    ]
    event_ids = [item["event_id"] for item in event_members]
    documents: list[dict[str, Any]] = []
    if event_ids and table_exists(connection, "event_documents"):
        placeholders = ",".join("?" for _ in event_ids)
        documents = query(
            connection,
            f"SELECT id, event_id, revision, status, input_hash, summary"
            f" FROM event_documents WHERE scope_id=? AND status='active'"
            f" AND event_id IN ({placeholders}) ORDER BY event_id, revision, id",
            (scope_id, *event_ids),
        )
        documents = [
            {
                "id": row["id"],
                "event_id": row["event_id"],
                "revision": row["revision"],
                "status": row["status"],
                "input_hash": row["input_hash"],
                "summary_sha256": sha256_text(str(row.get("summary") or "")),
            }
            for row in documents
        ]
    faces: list[dict[str, Any]] = []
    if asset_ids and table_exists(connection, "face_instances"):
        faces = query(
            connection,
            "SELECT fi.id, fi.asset_id, fi.cluster_id, fi.identity_state"
            " FROM face_instances fi JOIN assets a ON a.id=fi.asset_id"
            " WHERE a.scope_id=? AND a.media_type='image' AND "
            + original
            + " ORDER BY fi.id",
            (scope_id,),
        )
    places: list[dict[str, Any]] = []
    if asset_ids and table_exists(connection, "asset_places"):
        place_columns = columns(connection, "asset_places")
        if {"asset_id", "precision", "source"}.issubset(place_columns):
            places = query(
                connection,
                "SELECT asset_id, precision, source FROM asset_places"
                " WHERE scope_id=? ORDER BY asset_id",
                (scope_id,),
            )
    vectors: dict[str, Any] = {"count": 0, "fingerprint": canonical_sha([])}
    if table_exists(connection, "memory_vectors"):
        vector_rows = query(
            connection,
            "SELECT id, source_type, source_id, model_name, dimension, vector_json"
            " FROM memory_vectors WHERE scope_id=? ORDER BY id",
            (scope_id,),
        )
        vectors = {
            "count": len(vector_rows),
            "fingerprint": canonical_sha(
                [
                    {
                        "id": row["id"],
                        "source_type": row["source_type"],
                        "source_id": row["source_id"],
                        "model_name": row["model_name"],
                        "dimension": row["dimension"],
                        "vector_sha256": sha256_text(str(row.get("vector_json") or "")),
                    }
                    for row in vector_rows
                ]
            ),
        }
    return {
        "schema_version": IMAGE_FREEZE_SCHEMA,
        "scope_id": scope_id,
        "generations": scope_generations(connection, scope_id),
        "counts": {
            "image_assets": len(assets),
            "observations": len(observations),
            "events_with_image_members": len(event_members),
            "image_event_documents": len(documents),
            "face_instances": len(faces),
            "asset_places": len(places),
            "memory_vectors": vectors["count"],
        },
        "fingerprints": {
            "assets": fingerprint_rows(
                assets,
                ("id", "file_name", "media_type", "content_sha256", "status", "captured_at", "size_bytes"),
            ),
            "observations": fingerprint_rows(
                observations,
                ("id", "asset_id", "revision", "source_type", "caption", "ocr_text", "detail_sha256"),
            ),
            "event_members": canonical_sha(event_members),
            "event_documents": fingerprint_rows(documents, ("id", "input_hash", "summary_sha256")),
            "faces": fingerprint_rows(faces, ("id", "asset_id", "cluster_id", "identity_state")),
            "asset_places": fingerprint_rows(places, ("asset_id", "precision", "source")),
            "memory_vectors": vectors["fingerprint"],
        },
        "assets": assets,
        "observations": observations,
        "event_members": event_members,
        "event_documents": documents,
        "faces": faces,
        "asset_places": places,
        "memory_vectors": {"count": vectors["count"], "fingerprint": vectors["fingerprint"]},
    }


def native_records(
    connection: sqlite3.Connection, scope_id: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read native video JSON without trusting payload absolute paths."""
    if not table_exists(connection, "video_memory_records"):
        return [], []
    rows = query(
        connection,
        "SELECT v.video_id, v.record_id, v.payload, a.file_name, a.path AS asset_path,"
        " a.status AS asset_status, a.content_sha256, a.metadata_json"
        " FROM video_memory_records v JOIN assets a ON a.id=v.video_id"
        " WHERE a.scope_id=? ORDER BY v.video_id, v.record_id",
        (scope_id,),
    )
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for row in rows:
        try:
            payload = json.loads(str(row["payload"]))
        except json.JSONDecodeError as error:
            errors.append(
                {
                    "video_id": row["video_id"],
                    "record_id": row["record_id"],
                    "error": f"payload_json: {error}",
                }
            )
            payload = None
        if payload is not None and not isinstance(payload, dict):
            errors.append(
                {"video_id": row["video_id"], "record_id": row["record_id"], "error": "payload_not_object"}
            )
            payload = None
        record_id = str(row["record_id"])
        kind = "root" if record_id == str(row["video_id"]) else "group" if ":group:" in record_id else "other"
        records.append(
            {
                "video_id": str(row["video_id"]),
                "record_id": record_id,
                "record_kind": kind,
                "payload": payload,
                "payload_sha256": sha256_text(str(row["payload"])),
                "video_file_name": row["file_name"],
                "video_asset_path": row["asset_path"],
                "video_asset_status": row["asset_status"],
                "video_content_sha256": row["content_sha256"],
                "video_metadata_json": row["metadata_json"],
            }
        )
    return records, errors


def compare_image_authority(
    baseline: dict[str, Any], current: dict[str, Any], *, baseline_path: str = "", baseline_sha256: str = ""
) -> dict[str, Any]:
    baseline_assets = {str(item["id"]): item for item in baseline.get("assets") or []}
    current_assets = {str(item["id"]): item for item in current.get("assets") or []}
    changed_assets = [
        asset_id
        for asset_id, item in baseline_assets.items()
        if asset_id in current_assets
        and any(
            item.get(key) != current_assets[asset_id].get(key)
            for key in ("content_sha256", "status", "media_type", "captured_at", "file_name", "size_bytes")
        )
    ]
    baseline_observations = {str(item["id"]): item for item in baseline.get("observations") or []}
    current_observations = {str(item["id"]): item for item in current.get("observations") or []}
    changed_observations = [
        observation_id
        for observation_id, item in baseline_observations.items()
        if observation_id in current_observations
        and any(
            item.get(key) != current_observations[observation_id].get(key)
            for key in ("asset_id", "revision", "source_type", "caption", "ocr_text", "detail_sha256")
        )
    ]
    baseline_members = {str(item["event_id"]): item for item in baseline.get("event_members") or []}
    current_members = {str(item["event_id"]): item for item in current.get("event_members") or []}
    changed_members = [
        event_id
        for event_id, item in baseline_members.items()
        if event_id in current_members
        and item.get("members_sha256") != current_members[event_id].get("members_sha256")
    ]
    missing_members = sorted(set(baseline_members) - set(current_members))
    baseline_documents = {str(item["id"]): item for item in baseline.get("event_documents") or []}
    current_documents = {str(item["id"]): item for item in current.get("event_documents") or []}
    changed_documents = [
        document_id
        for document_id, item in baseline_documents.items()
        if document_id in current_documents
        and any(
            item.get(key) != current_documents[document_id].get(key)
            for key in ("event_id", "revision", "status", "input_hash", "summary_sha256")
        )
    ]
    missing_documents = sorted(set(baseline_documents) - set(current_documents))
    return {
        "status": "compared",
        "baseline": baseline_path,
        "baseline_sha256": baseline_sha256,
        "changed_assets": changed_assets,
        "changed_observations": changed_observations,
        "changed_event_members": changed_members,
        "changed_event_documents": changed_documents,
        "missing_event_members": missing_members,
        "missing_event_documents": missing_documents,
        "missing_assets": sorted(set(baseline_assets) - set(current_assets)),
        "new_assets": sorted(set(current_assets) - set(baseline_assets)),
        "ok": not changed_assets
        and not changed_observations
        and not changed_members
        and not changed_documents
        and not missing_members
        and not missing_documents
        and set(baseline_assets) == set(current_assets),
    }
