#!/usr/bin/env python3
"""图片 Agent 评测前置：只读预检、纯图片 QA 冻结/登记、内存冻结、run 规格。

默认 phase=inspect，只读、不发模型请求、不导入、不建库。

matrix.json 形状（执行时由用户填真实路径）：

{
  "photobench_base_url": "http://127.0.0.1:8772/api/v1",
  "instances": {
    "doubao": {
      "api_url": "http://192.168.1.119:8291",
      "scopes": {"atm": "atm-full-doubao-20261124", "pb": "photobench-album3-doubao-v2-20261125"},
      "db_paths": {"atm": "/.../doubao-full/data/sentrix.db", "pb": "/.../doubao-full/data/sentrix.db"},
      "build_model": "doubao-seed-2.1-lite",
      "answer_model": "doubao-seed-2.1-lite"
    },
    "qwen": {"api_url": "...:8292", "scopes": {"atm": "atm-full-qwen-20261124"}, "db_paths": {...}}
  },
  "qa": {
    "atm": {"album_id": "atm-bench-media", "album_dir": "/.../datasets/atm-bench-media",
            "qa_set": "atm-media-main-631q", "path": "/.../qa/atm-media-main-631q.jsonl",
            "expected_pure_image": 581},
    "pb":  {"album_id": "album3-max-video10", "album_dir": "/.../datasets/album3-max-video10",
            "qa_set": "image-related-1115q", "path": "/.../qa/image-related-1115q.jsonl",
            "expected_pure_image": 1087, "derived_set": "image-related-1087q"}
  },
  "combos": [{"id": "D-ATM", "instance": "doubao", "qa": "atm"}, ...]
}

产物：inspect.json / image_qa_manifest.json / qa_registration.json /
memory_freeze.json / fixed_queries.json / run_specs.json。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SEED = 20261125


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"JSON 必须是对象: {path}")
    return payload


def _rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                if isinstance(item, dict):
                    rows.append(item)
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _media_types(row: dict[str, Any]) -> set[str]:
    types: set[str] = set()
    for key in ("retrieval_media_refs", "answer_evidence_media_refs"):
        for item in row.get(key) or []:
            if isinstance(item, dict):
                types.add(str(item.get("media_type") or ""))
    return types


def pure_image(row: dict[str, Any]) -> tuple[bool, str]:
    """纯图片题：任一必需来源不是图片就整题排除；多轮不拆题。"""
    if row.get("retrieval_video_ids") or row.get("answer_evidence_video_ids"):
        return False, "video_refs"
    if row.get("alternative_evidence_video_sets"):
        return False, "video_alternative"
    required = row.get("required_evidence_sources") or []
    if isinstance(required, list):
        for item in required:
            text = str(item)
            if text not in {"event_summary", "image", "photo"}:
                return False, f"required_source:{text}"
    if _media_types(row) - {"image"}:
        return False, "non_image_media"
    return True, ""


def _get(url: str, timeout: int = 20) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def _now() -> str:
    return datetime.now(UTC).isoformat()


# ---- inspect ---------------------------------------------------------------


def _inspect(matrix: dict[str, Any], out: Path) -> dict[str, Any]:
    problems: list[str] = []
    report: dict[str, Any] = {"generated_at": _now(), "phases": {}}
    for name, spec in (matrix.get("instances") or {}).items():
        if not spec.get("api_url"):
            problems.append(f"instance:{name}:missing api_url")
        scopes = spec.get("scopes") or {}
        if not scopes:
            problems.append(f"instance:{name}:missing scopes")
        for scope_key, db_path in (spec.get("db_paths") or {}).items():
            path = Path(db_path)
            if not path.is_file():
                problems.append(f"instance:{name}:db_missing:{scope_key}")
    qa_report: dict[str, Any] = {}
    for key, spec in (matrix.get("qa") or {}).items():
        path = Path(str(spec.get("path") or ""))
        if not path.is_file():
            problems.append(f"qa:{key}:file_missing")
            continue
        rows = _rows(path)
        included = []
        excluded = []
        for row in rows:
            ok, reason = pure_image(row)
            qa_id = str(row.get("qa_id") or "")
            if ok:
                included.append(qa_id)
            else:
                excluded.append({"qa_id": qa_id, "reason": reason})
        expected = spec.get("expected_pure_image")
        qa_report[key] = {
            "path": str(path),
            "sha256": _sha256(path),
            "total": len(rows),
            "pure_image": len(included),
            "excluded": len(excluded),
            "expected": expected,
            "matches_expected": expected is None or expected == len(included),
            "excluded_reasons": _count_reasons(excluded),
        }
        if expected is not None and expected != len(included):
            problems.append(f"qa:{key}:pure_image_mismatch expected={expected} got={len(included)}")
    report["qa"] = qa_report
    base = str(matrix.get("photobench_base_url") or "").rstrip("/")
    if base:
        try:
            report["photobench_manifests"] = _get(base + "/manifests")
        except (urllib.error.URLError, ValueError) as error:
            problems.append(f"photobench_unreachable:{error}")
    for name, spec in (matrix.get("instances") or {}).items():
        api = str(spec.get("api_url") or "").rstrip("/")
        if not api:
            continue
        try:
            report.setdefault("spaces", {})[name] = _get(api + "/api/v1/memory-spaces")
        except (urllib.error.URLError, ValueError) as error:
            problems.append(f"instance_unreachable:{name}:{error}")
    report["problems"] = problems
    report["ok"] = not problems
    _write(out / "inspect.json", report)
    return report


def _count_reasons(items: list[dict[str, str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        counts[item["reason"]] = counts.get(item["reason"], 0) + 1
    return counts


# ---- register-qa -----------------------------------------------------------


def _register_qa(matrix: dict[str, Any], out: Path) -> dict[str, Any]:
    base = str(matrix.get("photobench_base_url") or "").rstrip("/")
    results: dict[str, Any] = {"generated_at": _now(), "sets": {}}
    for key, spec in (matrix.get("qa") or {}).items():
        source = Path(str(spec.get("path") or ""))
        album_dir = Path(str(spec.get("album_dir") or ""))
        derived_name = str(spec.get("derived_set") or "").strip()
        if not derived_name:
            results["sets"][key] = {"skipped": "no derived_set"}
            continue
        if not source.is_file() or not album_dir.is_dir():
            results["sets"][key] = {"error": "source_or_album_missing"}
            continue
        selected = [row for row in _rows(source) if pure_image(row)[0]]
        target = album_dir / "qa" / f"{derived_name}.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and _sha256(target) != _sha256(source):
            results["sets"][key] = {"error": "derived_set_exists_with_different_content"}
            continue
        with target.open("w", encoding="utf-8") as handle:
            for row in selected:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest_path = album_dir / "manifest.json"
        manifest = _read_json(manifest_path)
        backup = manifest_path.with_name(
            f"manifest.json.bak-agent-{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}"
        )
        shutil.copy2(manifest_path, backup)
        manifest.setdefault("qa_sets", {})[derived_name] = f"qa/{derived_name}.jsonl"
        derived_sha = _sha256(target)
        manifest.setdefault("qa_set_versions", {})[derived_name] = {
            "qa_sha256": derived_sha,
            "evaluation_version": str(
                (manifest.get("qa_set_versions") or {})
                .get(str(spec.get("qa_set") or ""), {})
                .get("evaluation_version")
                or "evaluation-frozen"
            ),
            "count": len(selected),
            "schema_version": "typed-v1",
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        api_check: dict[str, Any] = {}
        if base:
            album_id = str(spec.get("album_id") or manifest.get("album_id") or "")
            try:
                loaded = _get(base + f"/manifests/{album_id}")
                api_check = {
                    "visible": derived_name in (loaded.get("qa_sets") or {}),
                    "count": ((loaded.get("qa_set_versions") or {}).get(derived_name) or {}).get(
                        "count"
                    ),
                }
            except (urllib.error.URLError, ValueError) as error:
                api_check = {"error": str(error)}
        results["sets"][key] = {
            "derived_set": derived_name,
            "path": str(target),
            "count": len(selected),
            "sha256": derived_sha,
            "manifest_backup": str(backup),
            "api": api_check,
            "pass": bool(api_check.get("visible", not base) and len(selected) > 0),
        }
    _write(out / "qa_registration.json", results)
    return results


# ---- freeze ----------------------------------------------------------------


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    try:
        return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
    except sqlite3.Error:
        return set()


def _count(connection: sqlite3.Connection, sql: str, params: tuple[Any, ...] = ()) -> int:
    try:
        return int(connection.execute(sql, params).fetchone()[0])
    except sqlite3.Error:
        return -1


def _table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    try:
        return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
    except sqlite3.Error:
        return set()


def _table_hash(connection: sqlite3.Connection, sql: str, params: tuple[Any, ...]) -> dict[str, Any]:
    digest = hashlib.sha256()
    rows = 0
    try:
        for row in connection.execute(sql, params):
            rows += 1
            digest.update("|".join(str(value or "") for value in tuple(row)).encode())
            digest.update(b"\n")
    except sqlite3.Error as error:
        return {"error": str(error), "rows": -1}
    return {"rows": rows, "sha256": digest.hexdigest()}


def _freeze_scope(db_path: Path, scope_id: str) -> dict[str, Any]:
    uri = f"file:{db_path}?mode=ro"
    connection = sqlite3.connect(uri, uri=True, timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        columns = _columns(connection, "observations")
        counts = {
            "assets": _count(
                connection,
                "select count(*) from assets where scope_id=? and media_type='image'",
                (scope_id,),
            ),
            "observations": _count(
                connection, "select count(*) from observations where scope_id=?", (scope_id,)
            ),
            "empty_observations": _count(
                connection,
                "select count(*) from observations where scope_id=? and (short_caption='' or short_caption is null)",
                (scope_id,),
            ),
            "events": _count(
                connection, "select count(*) from events where scope_id=?", (scope_id,)
            ),
            "placeholder_events": _count(
                connection,
                "select count(*) from events where scope_id=? and title='待总结事件'",
                (scope_id,),
            ),
            "documents_active": _count(
                connection,
                "select count(*) from event_documents where scope_id=? and status='active'",
                (scope_id,),
            ),
            "documents_superseded": _count(
                connection,
                "select count(*) from event_documents where scope_id=? and status='superseded'",
                (scope_id,),
            ),
            "faces": _count(
                connection,
                "select count(*) from face_instances fi join assets a on a.id=fi.asset_id where a.scope_id=?",
                (scope_id,),
            ),
            "asset_places": _count(
                connection, "select count(*) from asset_places where scope_id=?", (scope_id,)
            ),
            "vectors": _count(
                connection, "select count(*) from memory_vectors where scope_id=?", (scope_id,)
            ),
        }
        identity_states = {}
        try:
            identity_states = dict(
                connection.execute(
                    "select fi.identity_state, count(*) from face_instances fi"
                    " join assets a on a.id=fi.asset_id where a.scope_id=? group by 1",
                    (scope_id,),
                ).fetchall()
            )
        except sqlite3.Error:
            identity_states = {}
        content_hash = hashlib.sha256()
        try:
            rows = connection.execute(
                "select id, revision, active_build_id, short_caption, detail_caption,"
                " ocr_text, updated_at from observations where scope_id=? order by id, revision",
                (scope_id,),
            )
            for row in rows:
                content_hash.update("|".join(str(value or "") for value in tuple(row)).encode())
                content_hash.update(b"\n")
        except sqlite3.Error:
            content_hash.update(b"unavailable")
        semantic = {
            "assets": _table_hash(
                connection,
                "select id, content_sha256, status, media_type, captured_at from assets"
                " where scope_id=? order by id",
                (scope_id,),
            ),
            "events": _table_hash(
                connection,
                "select id, title, event_type, time_start, time_end, place, status from events"
                " where scope_id=? order by id",
                (scope_id,),
            ),
            "event_documents": _table_hash(
                connection,
                "select id, event_id, revision, status, input_hash, summary from event_documents"
                " where scope_id=? order by id",
                (scope_id,),
            ),
            "face_instances": _table_hash(
                connection,
                "select fi.id, fi.cluster_id, fi.identity_state from face_instances fi"
                " join assets a on a.id=fi.asset_id where a.scope_id=? order by fi.id",
                (scope_id,),
            ),
            "asset_places": _table_hash(
                connection,
                "select asset_id, admin_province, admin_city, admin_district,"
                " nearest_township, nearest_locality, precision, source from asset_places"
                " where scope_id=? order by asset_id",
                (scope_id,),
            )
            if _table_columns(connection, "asset_places")
            else {"rows": -1, "sha256": "unavailable"},
            "memory_vectors": _table_hash(
                connection,
                "select scope_id, space, source_type, source_id, model_name, vector_json"
                " from memory_vectors where scope_id=? order by source_type, source_id",
                (scope_id,),
            ),
        }
        return {
            "scope_id": scope_id,
            "db_path": str(db_path),
            "counts": counts,
            "identity_states": identity_states,
            "content_fingerprint": content_hash.hexdigest(),
            "semantic_fingerprints": semantic,
            "observation_columns": sorted(columns),
        }
    finally:
        connection.close()


def _freeze(matrix: dict[str, Any], out: Path) -> dict[str, Any]:
    report: dict[str, Any] = {
        "generated_at": _now(),
        "instances": {},
        "pending_scopes": [],
    }
    problems: list[str] = []
    for name, spec in (matrix.get("instances") or {}).items():
        scopes = spec.get("scopes") or {}
        db_paths = spec.get("db_paths") or {}
        report["instances"][name] = {}
        for key, scope_id in scopes.items():
            db_path = Path(str(db_paths.get(key) or next(iter(db_paths.values()), "")))
            if not scope_id or not db_path.is_file():
                problems.append(f"{name}:{key}: scope_or_db_missing")
                continue
            frozen = _freeze_scope(db_path, str(scope_id))
            counts = frozen["counts"]
            if counts.get("empty_observations", 0) > 0 or counts.get("placeholder_events", 0) > 0:
                report["pending_scopes"].append(
                    {
                        "instance": name,
                        "scope_key": key,
                        "scope_id": str(scope_id),
                        "empty_observations": counts.get("empty_observations", 0),
                        "placeholder_events": counts.get("placeholder_events", 0),
                    }
                )
            # 固定只读探针：metadata/FTS 查询，不新嵌不调模型。
            probes = [
                "select count(*) from assets where scope_id=?",
                "select count(*) from event_documents where scope_id=? and status='active'",
                "select count(*) from observation_search_terms where scope_id=?",
            ]
            probe_connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
            try:
                probe_values = [
                    _count(probe_connection, sql, (str(scope_id),)) for sql in probes
                ]
            finally:
                probe_connection.close()
            frozen["probe_counts"] = probe_values
            report["instances"][name][key] = frozen
    report["problems"] = problems
    # ATM 是问答库；PhotoBench 的 8 条空观察是身份参考图，不是照片记忆缺失。
    atm_pending = [
        item for item in report["pending_scopes"] if item["scope_key"] == "atm"
    ]
    report["pending"] = bool(atm_pending)
    report["pass"] = not problems and not atm_pending
    _write(out / "memory_freeze.json", report)
    queries = {
        "version": 1,
        "generated_at": report["generated_at"],
        "queries": [
            {"name": "assets", "kind": "metadata"},
            {"name": "active_documents", "kind": "metadata"},
            {"name": "observation_terms", "kind": "fts"},
        ],
        "results": report["instances"],
    }
    _write(out / "fixed_queries.json", queries)
    (out / "fixed_queries.sha256").write_text(
        _sha256(out / "fixed_queries.json") + "\n", encoding="utf-8"
    )
    return report


# ---- verify-runs / smoke-specs --------------------------------------------


def _verify_runs(matrix: dict[str, Any], out: Path) -> dict[str, Any]:
    report: dict[str, Any] = {"generated_at": _now(), "runs": {}}
    for item in matrix.get("verify_runs") or []:
        directory = Path(str(item.get("run_dir") or ""))
        run_path = directory / "run.json"
        if not run_path.is_file():
            report["runs"][str(item.get("id") or directory)] = {"error": "run.json_missing"}
            continue
        run = _read_json(run_path)
        results = directory / "results.jsonl"
        report["runs"][str(item.get("id") or run.get("run_id") or directory)] = {
            "status": run.get("status"),
            "mode": run.get("mode"),
            "existing_scope_id": run.get("existing_scope_id"),
            "qa_set": run.get("qa_set"),
            "qa_count": run.get("qa_count"),
            "build_revision": run.get("build_revision"),
            "results_rows": sum(1 for _ in results.open(encoding="utf-8")) if results.is_file() else 0,
            "reuse_ok": run.get("mode") == "reuse" and bool(run.get("existing_scope_id")),
        }
    _write(out / "verify_runs.json", report)
    return report


def _smoke_specs(matrix: dict[str, Any], out: Path) -> dict[str, Any]:
    base = str(matrix.get("photobench_base_url") or "").rstrip("/")
    specs = []
    for combo in matrix.get("combos") or []:
        instance = (matrix.get("instances") or {}).get(str(combo.get("instance"))) or {}
        qa = (matrix.get("qa") or {}).get(str(combo.get("qa"))) or {}
        specs.append(
            {
                "combo": combo.get("id"),
                "phase": "smoke",
                "limit": min(32, int(qa.get("expected_pure_image") or 32)),
                "photo_bench_run_url": (base + "/runs") if base else "",
                "mode": "reuse",
                "switch_model": False,
                "existing_scope_id": (instance.get("scopes") or {}).get(str(combo.get("qa"))),
                "album_id": qa.get("album_id"),
                "qa_set": qa.get("derived_set") or qa.get("qa_set"),
                "answer_model": instance.get("answer_model"),
                "scoring_profile": "atm_qs_v1" if combo.get("qa") == "atm" else "photobench_open_v1",
            }
        )
    payload = {"generated_at": _now(), "seed": SEED, "specs": specs}
    _write(out / "run_specs.json", payload)
    return payload


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", default="inspect", choices=["inspect", "register-qa", "freeze", "verify-runs", "smoke-specs"])
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    matrix_path = Path(args.matrix)
    if not matrix_path.is_file():
        print(f"matrix 不存在: {matrix_path}", file=sys.stderr)
        return 2
    matrix = _read_json(matrix_path)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.phase == "inspect":
        report = _inspect(matrix, out)
    elif args.phase == "register-qa":
        report = _register_qa(matrix, out)
    elif args.phase == "freeze":
        report = _freeze(matrix, out)
    elif args.phase == "verify-runs":
        report = _verify_runs(matrix, out)
    else:
        report = _smoke_specs(matrix, out)
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str)[:4000])
    return 0 if report.get("ok", report.get("pass", True)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
