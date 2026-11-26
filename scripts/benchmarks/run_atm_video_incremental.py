#!/usr/bin/env python3
"""ATM 视频增量构建：只登记视频、按显式 asset_ids 处理、续跑与范围化 finalize。

CLI:
    --config PATH --out DIR --phase plan|register|process|finalize
    process 另支持 --selection pilot|remaining 与 --resume

不把图片或派生帧提交给 process；不生成空 asset_ids 请求。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

try:
    from video_agent_eval_common import (
        IMAGE_FREEZE_SCHEMA,
        MEDIA_SUFFIXES,
        VIDEO_MANIFEST_SCHEMA,
        VIDEO_SUFFIXES,
        ToolError,
        canonical_sha,
        columns,
        compare_image_authority,
        config_path,
        dig,
        http_json,
        image_authority,
        load_album_manifest,
        load_config,
        needed,
        normalized_api_url,
        now_iso,
        probe_video,
        query,
        read_json,
        readonly_database,
        select_pilot,
        sha256_file,
        table_exists,
        video_entries,
        write_json,
    )
except ImportError:  # pragma: no cover - module entry point
    from scripts.benchmarks.video_agent_eval_common import (  # type: ignore[no-redef]
        IMAGE_FREEZE_SCHEMA,
        MEDIA_SUFFIXES,
        VIDEO_MANIFEST_SCHEMA,
        VIDEO_SUFFIXES,
        ToolError,
        canonical_sha,
        columns,
        compare_image_authority,
        config_path,
        dig,
        http_json,
        image_authority,
        load_album_manifest,
        load_config,
        needed,
        normalized_api_url,
        now_iso,
        probe_video,
        query,
        read_json,
        readonly_database,
        select_pilot,
        sha256_file,
        table_exists,
        video_entries,
        write_json,
    )


def _api(config: dict[str, Any]) -> str:
    return normalized_api_url(str(needed(config, "candidate.api_url")))


def _manifest_path(out: Path) -> Path:
    return out / "video-manifest.json"


def _pilot_path(out: Path) -> Path:
    return out / "pilot-12.json"


def _registration_path(out: Path) -> Path:
    return out / "registration.json"


def _ledger_path(out: Path) -> Path:
    return out / "model-call-ledger.jsonl"


def _manifest_sha(manifest: dict[str, Any]) -> str:
    return canonical_sha(manifest["videos"])


def _load_manifest(out: Path) -> dict[str, Any]:
    manifest = read_json(_manifest_path(out))
    if manifest.get("schema_version") != VIDEO_MANIFEST_SCHEMA:
        raise ToolError("video-manifest.json schema_version 不匹配")
    if manifest.get("manifest_sha256") != _manifest_sha(manifest):
        raise ToolError("video-manifest.json 自校验失败")
    return manifest


def _load_registration(out: Path) -> dict[str, Any]:
    registration = read_json(_registration_path(out))
    if not registration.get("ok"):
        raise ToolError("registration.json 未通过；先修复 register")
    mapping = registration.get("assets") or {}
    if len(mapping) != int(registration.get("video_count") or 0):
        raise ToolError("registration.json 资产映射不完整")
    return registration


def _ledger_entries(out: Path) -> list[dict[str, Any]]:
    path = _ledger_path(out)
    if not path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line)
            if isinstance(value, dict):
                entries.append(value)
    return entries


def _append_ledger(out: Path, entry: dict[str, Any]) -> None:
    path = _ledger_path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")


def _operation_id(scope: str, asset_id: str, manifest_sha: str, attempt: int) -> str:
    digest = hashlib.sha256(f"{scope}:{asset_id}:{manifest_sha}:{attempt}".encode()).hexdigest()[:24]
    return f"op-video-{digest}"


def _duration_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "p50": None, "p95": None, "mean": None}
    ordered = sorted(values)
    p95 = ordered[max(0, min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1)))))]
    return {
        "count": len(values),
        "p50": round(statistics.median(ordered), 3),
        "p95": round(p95, 3),
        "mean": round(sum(ordered) / len(ordered), 3),
    }


# ---- plan ------------------------------------------------------------------


def plan(config: dict[str, Any], out: Path) -> dict[str, Any]:
    album_dir = config_path(config, "source.album_dir")
    manifest = load_album_manifest(album_dir)
    entries = video_entries(album_dir, manifest, hash_files=True)
    expected = int(dig(config, "source.expected_videos") or 0)
    problems: list[str] = []
    if expected and len(entries) != expected:
        problems.append(f"video_count:{len(entries)}!={expected}")
    probe_enabled = bool(dig(config, "build.probe_videos", True))
    probes: dict[str, dict[str, Any] | None] = {}
    if probe_enabled:
        for entry in entries:
            probes[entry["video_id"]] = probe_video(album_dir / entry["relative_path"])
    pilot_size = int(dig(config, "build.pilot_size", 12))
    seed = int(dig(config, "build.seed", 20261126))
    pilot = select_pilot(entries, seed=seed, size=pilot_size, probe=probe_enabled, probe_results=probes)
    if not probe_enabled:
        pilot["probe_available"] = False
    video_manifest = {
        "schema_version": VIDEO_MANIFEST_SCHEMA,
        "scope_id": str(config["scope_id"]),
        "album_dir": str(album_dir),
        "source_manifest_sha256": sha256_file(album_dir / "manifest.json"),
        "count": len(entries),
        "expected": expected,
        "videos": entries,
        "manifest_sha256": canonical_sha(entries),
        "probe_available": probe_enabled and bool(probes),
    }
    write_json(_manifest_path(out), video_manifest)
    write_json(
        _pilot_path(out),
        {
            "generated_at": now_iso(),
            "scope_id": str(config["scope_id"]),
            "manifest_sha256": video_manifest["manifest_sha256"],
            "pilot_size": pilot_size,
            **pilot,
        },
    )
    data_dir = config_path(config, "candidate.data_dir")
    image_protection: dict[str, Any] = {"status": "unavailable"}
    try:
        with readonly_database(data_dir) as connection:
            authority = image_authority(connection, str(config["scope_id"]))
        image_protection = {
            "schema_version": IMAGE_FREEZE_SCHEMA,
            "generated_at": now_iso(),
            "scope_id": str(config["scope_id"]),
            "counts": authority["counts"],
            "fingerprints": authority["fingerprints"],
            "assets": authority["assets"],
            "event_members": authority["event_members"],
        }
        if int(dig(config, "source.expected_images") or 0) and authority["counts"]["image_assets"] != int(
            dig(config, "source.expected_images")
        ):
            problems.append(
                "image_count:"
                f"{authority['counts']['image_assets']}!={int(dig(config, 'source.expected_images'))}"
            )
    except ToolError as error:
        problems.append(f"image_protection_unavailable:{error}")
    write_json(out / "image-protection.json", image_protection)
    video_dir = config_path(config, "candidate.video_import_dir")
    import_plan = {
        "generated_at": now_iso(),
        "directory": str(video_dir),
        "scope_id": str(config["scope_id"]),
        "expected_file_names": [entry["file_name"] for entry in entries],
        "expectation": "目录只含 manifest 中的视频；不得包含图片、音频或派生帧",
        "video_count": len(entries),
    }
    write_json(out / "video-import-plan.json", import_plan)
    report = {
        "generated_at": now_iso(),
        "count": len(entries),
        "manifest_sha256": video_manifest["manifest_sha256"],
        "pilot_count": len(pilot["selected"]),
        "pilot_missing_categories": pilot["missing_categories"],
        "probe_available": video_manifest["probe_available"],
        "image_protection": {
            "status": image_protection.get("status"),
            "counts": image_protection.get("counts"),
            "path": str(out / "image-protection.json"),
        },
        "problems": problems,
        "ok": not problems,
    }
    write_json(out / "plan-summary.json", report)
    return report


# ---- register --------------------------------------------------------------


def validate_import_dir(directory: Path, entries: list[dict[str, Any]]) -> list[str]:
    if not directory.is_dir():
        raise ToolError(f"视频登记目录不存在: {directory}")
    problems: list[str] = []
    expected_names = {entry["file_name"] for entry in entries}
    seen: set[str] = set()
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            problems.append(f"not_regular_file:{path.name}")
            continue
        if path.suffix.lower() not in MEDIA_SUFFIXES:
            continue
        if path.is_symlink():
            problems.append(f"symlink_not_scanned:{path.name}")
            continue
        if path.suffix.lower() not in VIDEO_SUFFIXES:
            problems.append(f"non_video_media_in_import_dir:{path.name}")
            continue
        if path.name not in expected_names:
            problems.append(f"unexpected_video:{path.name}")
        seen.add(path.name)
    missing = sorted(expected_names - seen)
    problems.extend(f"missing_video:{name}" for name in missing)
    return problems


def _asset_summaries(api: str, scope: str, media_type: str) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = http_json(
            api
            + f"/assets?scope_id={scope}&media_type={media_type}&limit=500"
            + f"&offset={offset}&sort=created&order=asc",
            timeout=60,
        )
        items = (page or {}).get("items") or []
        if not isinstance(items, list):
            raise ToolError("资产分页响应缺少 items")
        summaries.extend(items)
        total = int((page or {}).get("total") or 0)
        offset += len(items)
        if not items or offset >= total:
            return summaries


def _db_assets(data_dir: Path, scope: str, media_type: str) -> list[dict[str, Any]]:
    with readonly_database(data_dir) as connection:
        asset_columns = columns(connection, "assets")
        parent = "AND parent_asset_id IS NULL" if "parent_asset_id" in asset_columns else ""
        return query(
            connection,
            "SELECT id, scope_id, file_name, path, media_type, content_sha256, status"
            f", {('derived_kind' if 'derived_kind' in asset_columns else 'NULL')} AS derived_kind"
            " FROM assets WHERE scope_id=? AND media_type=?"
            + parent
            + " ORDER BY id",
            (scope, media_type),
        )


def register(config: dict[str, Any], out: Path) -> dict[str, Any]:
    manifest = _load_manifest(out)
    entries = manifest["videos"]
    scope = str(config["scope_id"])
    api = _api(config)
    video_dir = config_path(config, "candidate.video_import_dir")
    directory_problems = validate_import_dir(video_dir, entries)
    if directory_problems:
        report = {
            "generated_at": now_iso(),
            "scope_id": scope,
            "directory": str(video_dir),
            "problems": directory_problems,
            "ok": False,
        }
        write_json(_registration_path(out), report)
        return report
    before_payload = http_json(api + f"/assets?scope_id={scope}&limit=1", timeout=30) or {}
    before_counts = before_payload.get("counts") or {}
    payload = {
        "directory": str(video_dir),
        "scope_id": scope,
        "limit": max(1, len(entries)),
    }
    timeout = float(dig(config, "build.register_timeout_s", 7200) or 7200)
    response = http_json(api + "/imports/assets", method="POST", payload=payload, timeout=timeout)
    write_json(out / "registration-response.json", response)
    summaries = _asset_summaries(api, scope, "video")
    originals = [
        item
        for item in summaries
        if item.get("parent_asset_id") is None and item.get("derived_kind") is None
    ]
    after_payload = http_json(api + f"/assets?scope_id={scope}&limit=1", timeout=30) or {}
    after_counts = after_payload.get("counts") or {}
    data_dir = config_path(config, "candidate.data_dir")
    db_rows = _db_assets(data_dir, scope, "video")
    by_hash: dict[str, list[dict[str, Any]]] = {}
    for row in db_rows:
        by_hash.setdefault(str(row.get("content_sha256") or ""), []).append(row)
    problems: list[str] = []
    if len(originals) != len(entries):
        problems.append(f"readback_original_video_count:{len(originals)}!={len(entries)}")
    if int(after_counts.get("image", 0) or 0) != int(before_counts.get("image", 0) or 0):
        problems.append("register_changed_image_count")
    assets: dict[str, dict[str, Any]] = {}
    for entry in entries:
        matches = by_hash.get(str(entry["sha256"]), [])
        if len(matches) != 1:
            problems.append(f"hash_match:{entry['video_id']}:{len(matches)}")
            continue
        row = matches[0]
        item_problems: list[str] = []
        if str(row.get("file_name")) != entry["file_name"]:
            item_problems.append("file_name_mismatch")
        path_name = Path(str(row.get("path") or "")).name
        # 导入会把文件落到 media/asset_<id>_<原文件名>；文件名本身已匹配，
        # 这里只要求路径以原文件名结尾，不把导入前缀当成错误。
        if path_name != entry["file_name"] and not path_name.endswith("_" + entry["file_name"]):
            item_problems.append("path_basename_mismatch")
        if str(row.get("scope_id")) != scope:
            item_problems.append("scope_mismatch")
        if str(row.get("status")) not in {"queued", "processed"}:
            item_problems.append(f"status:{row.get('status')}")
        assets[entry["video_id"]] = {
            "asset_id": row["id"],
            "file_name": row["file_name"],
            "content_sha256": row["content_sha256"],
            "db_path": row["path"],
            "db_status": row["status"],
            "problems": item_problems,
        }
        problems.extend(f"asset:{entry['video_id']}:{problem}" for problem in item_problems)
    missing = sorted({entry["video_id"] for entry in entries} - set(assets))
    problems.extend(f"asset_not_registered:{video_id}" for video_id in missing)
    failures = (response or {}).get("failures") or []
    if failures:
        problems.append(f"import_failures:{len(failures)}")
    report = {
        "generated_at": now_iso(),
        "scope_id": scope,
        "directory": str(video_dir),
        "manifest_sha256": manifest["manifest_sha256"],
        "video_count": len(entries),
        "registered": len(assets),
        "api_counts_before": before_counts,
        "api_counts_after": after_counts,
        "import_response": {
            "imported": (response or {}).get("imported"),
            "deduplicated": (response or {}).get("deduplicated"),
            "failures": failures,
        },
        "readback_original_videos": len(originals),
        "assets": assets,
        "problems": problems,
        "ok": not problems,
    }
    write_json(_registration_path(out), report)
    write_json(out / "registration-map.json", {key: value["asset_id"] for key, value in assets.items()})
    return {
        "ok": not problems,
        "registered": len(assets),
        "problems": problems,
        "path": str(_registration_path(out)),
    }


# ---- process ---------------------------------------------------------------


def _receipt(api: str, operation_id: str) -> dict[str, Any] | None:
    try:
        value = http_json(api + f"/pipeline/operations/{operation_id}", timeout=30)
    except ToolError as error:
        if "HTTP 404" in str(error):
            return None
        raise
    return value if isinstance(value, dict) else None


def _poll_receipt(
    api: str, operation_id: str, *, timeout: float, interval: float
) -> dict[str, Any] | None:
    deadline = time.monotonic() + timeout
    while True:
        receipt = _receipt(api, operation_id)
        if receipt is not None and receipt.get("status") in {"completed", "failed"}:
            return receipt
        if time.monotonic() >= deadline:
            return receipt
        time.sleep(interval)


def _terminal_state(data_dir: Path, scope: str, asset_ids: list[str]) -> dict[str, dict[str, Any]]:
    with readonly_database(data_dir) as connection:
        result: dict[str, dict[str, Any]] = {}
        for start in range(0, len(asset_ids), 500):
            chunk = asset_ids[start : start + 500]
            placeholders = ",".join("?" for _ in chunk)
            rows = query(
                connection,
                f"SELECT id, status FROM assets WHERE scope_id=? AND id IN ({placeholders})",
                (scope, *chunk),
            )
            for row in rows:
                result[str(row["id"])] = {"status": row["status"], "root_record": False}
        if table_exists(connection, "video_memory_records") and asset_ids:
            for start in range(0, len(asset_ids), 500):
                chunk = asset_ids[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows = query(
                    connection,
                    "SELECT DISTINCT video_id FROM video_memory_records"
                    f" WHERE video_id IN ({placeholders}) AND record_id=video_id",
                    chunk,
                )
                for row in rows:
                    result.setdefault(str(row["video_id"]), {"status": None, "root_record": False})[
                        "root_record"
                    ] = True
        return result


def _latest_attempt(
    entries: list[dict[str, Any]], video_id: str, manifest_sha: str
) -> dict[str, Any] | None:
    matching = [
        entry
        for entry in entries
        if entry.get("video_id") == video_id
        and entry.get("manifest_sha256") in {None, manifest_sha}
    ]
    return matching[-1] if matching else None


def _success(entry: dict[str, Any]) -> bool:
    return entry.get("status") in {"completed", "skipped"}


def _attempt_from(entry: dict[str, Any] | None) -> int:
    if not entry:
        return 1
    value = entry.get("attempt")
    return int(value) + 1 if isinstance(value, int) else 1


def process(
    config: dict[str, Any],
    out: Path,
    *,
    selection: str,
    resume: bool,
) -> dict[str, Any]:
    manifest = _load_manifest(out)
    registration = _load_registration(out)
    entries = manifest["videos"]
    assets = registration["assets"]
    scope = str(config["scope_id"])
    api = _api(config)
    pilot = read_json(_pilot_path(out))
    pilot_ids = {str(item["video_id"]) for item in pilot.get("selected") or []}
    if selection == "pilot":
        chosen = [entry for entry in entries if entry["video_id"] in pilot_ids]
    else:
        chosen = [entry for entry in entries if entry["video_id"] not in pilot_ids]
    if not chosen:
        raise ToolError(f"selection={selection} 没有可处理视频")
    concurrency = int(dig(config, "build.video_concurrency", 1) or 1)
    if concurrency != 1:
        raise ToolError("同一 scope 的 pipeline 由其自身互斥；video_concurrency 必须是 1")
    ledger = _ledger_entries(out)
    data_dir = config_path(config, "candidate.data_dir")
    asset_ids = [str(assets[entry["video_id"]]["asset_id"]) for entry in chosen]
    terminal = _terminal_state(data_dir, scope, asset_ids) if resume else {}
    graph_enabled = bool(dig(config, "identity.agent.graph_enabled", True))
    receipt_timeout = float(dig(config, "build.receipt_timeout_s", 60) or 60)
    poll_interval = float(dig(config, "build.receipt_poll_seconds", 2) or 2)
    process_timeout = float(dig(config, "build.process_timeout_s", 86400) or 86400)
    summary: list[dict[str, Any]] = []
    durations: list[float] = []
    for entry in chosen:
        video_id = entry["video_id"]
        asset_id = str(assets[video_id]["asset_id"])
        prior = _latest_attempt(ledger, video_id, manifest["manifest_sha256"])
        if prior is not None and _success(prior):
            summary.append({"video_id": video_id, "asset_id": asset_id, "status": "skipped_ledger"})
            continue
        state = terminal.get(asset_id) if resume else None
        if resume and state and state.get("status") == "processed" and state.get("root_record"):
            summary.append({"video_id": video_id, "asset_id": asset_id, "status": "skipped_terminal"})
            continue
        if prior is not None and prior.get("status") in {"submitted", "running", "unknown"}:
            receipt = _receipt(api, str(prior.get("operation_id") or ""))
            if receipt is None:
                if not resume:
                    summary.append(
                        {"video_id": video_id, "asset_id": asset_id, "status": "unknown_no_resend"}
                    )
                    continue
            elif receipt.get("status") == "running":
                receipt = _poll_receipt(
                    api, str(prior["operation_id"]), timeout=receipt_timeout, interval=poll_interval
                )
            if receipt is not None and receipt.get("status") == "completed":
                _append_ledger(
                    out,
                    {
                        "generated_at": now_iso(),
                        "phase": "process",
                        "video_id": video_id,
                        "asset_id": asset_id,
                        "operation_id": prior["operation_id"],
                        "attempt": prior.get("attempt"),
                        "status": "completed",
                        "source": "receipt_reused",
                        "receipt": receipt,
                    },
                )
                summary.append({"video_id": video_id, "asset_id": asset_id, "status": "completed_receipt"})
                continue
            if receipt is not None and receipt.get("status") == "running":
                summary.append({"video_id": video_id, "asset_id": asset_id, "status": "running_no_resend"})
                continue
            if not resume:
                summary.append({"video_id": video_id, "asset_id": asset_id, "status": "unknown_no_resend"})
                continue
        attempt = _attempt_from(prior)
        operation_id = _operation_id(scope, asset_id, manifest["manifest_sha256"], attempt)
        started = time.monotonic()
        entry_line: dict[str, Any] = {
            "generated_at": now_iso(),
            "phase": "process",
            "video_id": video_id,
            "asset_id": asset_id,
            "operation_id": operation_id,
            "attempt": attempt,
            "manifest_sha256": manifest["manifest_sha256"],
            "selection": selection,
            "resume": resume,
        }
        _append_ledger(out, {**entry_line, "status": "submitted"})
        try:
            response = http_json(
                api + "/pipeline/process",
                method="POST",
                payload={
                    "scope_id": scope,
                    "asset_ids": [asset_id],
                    "operation_id": operation_id,
                    "graph_enabled": graph_enabled,
                    # 逐视频只写该视频的原生记录/事件；scope 级投影留给显式 finalize。
                    "skip_scope_projections": True,
                },
                timeout=process_timeout,
            )
            elapsed = round(time.monotonic() - started, 3)
            durations.append(elapsed)
            failures = (response or {}).get("failures") or []
            processed = int((response or {}).get("processed") or 0)
            skipped = int((response or {}).get("skipped") or 0)
            status = "completed" if not failures and (processed or skipped) else "failed"
            receipt = _receipt(api, operation_id)
            line = {
                **entry_line,
                "status": status,
                "duration_s": elapsed,
                "response": response,
                "receipt": receipt,
            }
            _append_ledger(out, line)
            summary.append(
                {
                    "video_id": video_id,
                    "asset_id": asset_id,
                    "status": status,
                    "processed": processed,
                    "skipped": skipped,
                    "failures": len(failures),
                    "duration_s": elapsed,
                    "operation_id": operation_id,
                }
            )
            if status == "failed" and not resume:
                break
        except ToolError as error:
            elapsed = round(time.monotonic() - started, 3)
            receipt = _receipt(api, operation_id)
            if receipt is not None and receipt.get("status") == "completed":
                _append_ledger(
                    out,
                    {
                        **entry_line,
                        "status": "completed",
                        "duration_s": elapsed,
                        "source": "receipt_after_error",
                        "receipt": receipt,
                    },
                )
                summary.append({"video_id": video_id, "asset_id": asset_id, "status": "completed_receipt"})
                continue
            _append_ledger(
                out,
                {**entry_line, "status": "failed", "duration_s": elapsed, "error": str(error)},
            )
            summary.append(
                {
                    "video_id": video_id,
                    "asset_id": asset_id,
                    "status": "failed",
                    "error": str(error),
                }
            )
            if "pipeline is already running" in str(error):
                break
    completed_ids = [
        item["asset_id"]
        for item in summary
        if item["status"] in {"completed", "completed_receipt", "skipped_terminal"}
    ]
    verification: dict[str, Any] = {"checked": len(completed_ids), "without_root": []}
    if completed_ids:
        final_state = _terminal_state(data_dir, scope, completed_ids)
        for item in summary:
            if item["status"] in {"completed", "completed_receipt", "skipped_terminal"}:
                if not (final_state.get(item["asset_id"]) or {}).get("root_record"):
                    item["status"] = "completed_without_root"
                    verification["without_root"].append(item["asset_id"])
                    _append_ledger(
                        out,
                        {
                            "generated_at": now_iso(),
                            "phase": "process",
                            "video_id": item["video_id"],
                            "asset_id": item["asset_id"],
                            "operation_id": item.get("operation_id"),
                            "manifest_sha256": manifest["manifest_sha256"],
                            "status": "unknown_no_resend",
                            "reason": "completed_without_root",
                        },
                    )
    counts: dict[str, int] = {}
    for item in summary:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    report = {
        "generated_at": now_iso(),
        "scope_id": scope,
        "selection": selection,
        "resume": resume,
        "video_concurrency": 1,
        "selected": len(chosen),
        "counts": counts,
        "durations": _duration_summary(durations),
        "verification": verification,
        "items": summary,
        "ledger": str(_ledger_path(out)),
        "ok": all(
            item["status"] not in {"failed", "unknown_no_resend", "completed_without_root"}
            for item in summary
        )
        and not any(item["status"] == "running_no_resend" for item in summary),
    }
    write_json(out / "process-summary.json", report)
    return {
        "ok": report["ok"],
        "selection": selection,
        "counts": counts,
        "durations": report["durations"],
        "problems": [
            item
            for item in summary
            if item["status"]
            not in {"completed", "completed_receipt", "skipped_ledger", "skipped_terminal"}
        ],
    }


# ---- finalize --------------------------------------------------------------


def _image_diff(config: dict[str, Any], data_dir: Path) -> dict[str, Any]:
    baseline_path = dig(config, "baselines.image_freeze")
    if not baseline_path:
        return {"status": "not_configured", "ok": True}
    baseline_file = Path(str(baseline_path))
    if not baseline_file.is_file():
        return {"status": "baseline_missing", "path": str(baseline_file), "ok": False}
    baseline = read_json(baseline_file)
    with readonly_database(data_dir) as connection:
        current = image_authority(connection, str(config["scope_id"]))
    return compare_image_authority(
        baseline, current, baseline_path=str(baseline_file), baseline_sha256=sha256_file(baseline_file)
    )

def finalize(config: dict[str, Any], out: Path) -> dict[str, Any]:
    manifest = _load_manifest(out)
    registration = _load_registration(out)
    entries = manifest["videos"]
    assets = registration["assets"]
    ledger = _ledger_entries(out)
    scope = str(config["scope_id"])
    api = _api(config)
    data_dir = config_path(config, "candidate.data_dir")
    asset_ids = [
        str(assets[entry["video_id"]]["asset_id"])
        for entry in entries
        if entry["video_id"] in assets
    ]
    terminal = _terminal_state(data_dir, scope, asset_ids)
    root_missing: list[str] = []
    affected: list[str] = []
    for entry in entries:
        video_id = entry["video_id"]
        record = assets.get(video_id)
        if record is None:
            root_missing.append(video_id)
            continue
        latest = _latest_attempt(ledger, video_id, manifest["manifest_sha256"])
        state = terminal.get(str(record["asset_id"])) or {}
        if not state.get("root_record"):
            root_missing.append(video_id)
        elif latest is not None and latest.get("status") in {
            "failed",
            "unknown_no_resend",
            "running_no_resend",
        }:
            affected.append(video_id)
    if root_missing:
        report = {
            "generated_at": now_iso(),
            "scope_id": scope,
            "root_missing": root_missing,
            "affected": affected,
            "called": False,
            "reason": "requires_reprocess_not_finalize",
            "problems": [f"video_root_missing:{len(root_missing)}"],
            "ok": False,
        }
        write_json(out / "finalize.json", report)
        return report
    if not affected:
        diff = _image_diff(config, data_dir)
        report = {
            "generated_at": now_iso(),
            "scope_id": scope,
            "affected": [],
            "called": False,
            "reason": "nothing_to_finalize",
            "image_preservation": diff,
            "problems": [] if diff.get("ok", True) else ["image_preservation_changed"],
            "ok": diff.get("ok", True),
        }
        write_json(out / "finalize.json", report)
        return report
    scope_mode = str(dig(config, "build.finalize_scope", "affected-videos-only") or "affected-videos-only")
    allow_scope = bool(dig(config, "build.finalize_allow_scope_projections", False))
    affected_asset_ids = [
        str(assets[video_id]["asset_id"]) for video_id in affected if video_id in assets
    ]
    not_processed = [
        asset_id
        for asset_id in affected_asset_ids
        if (terminal.get(asset_id) or {}).get("status") != "processed"
    ]
    if not_processed:
        report = {
            "generated_at": now_iso(),
            "scope_id": scope,
            "affected": affected,
            "affected_asset_ids": affected_asset_ids,
            "called": False,
            "reason": "affected_assets_not_processed",
            "not_processed_asset_ids": not_processed,
            "problems": ["process_must_finish_before_finalize"],
            "ok": False,
        }
        write_json(out / "finalize.json", report)
        return report
    if scope_mode != "affected-videos-only" or not allow_scope:
        report = {
            "generated_at": now_iso(),
            "scope_id": scope,
            "affected": affected,
            "affected_asset_ids": affected_asset_ids,
            "called": False,
            "reason": "scoped_finalize_unavailable",
            "problems": ["backend_finalize_runs_scope_wide_projections"],
            "hint": "P2 未限定 finalize 影响范围；显式设置 build.finalize_allow_scope_projections=true 才调用",
            "ok": False,
        }
        write_json(out / "finalize.json", report)
        return report
    if not affected_asset_ids:
        raise ToolError("finalize 拒绝空 asset_ids")
    operation_id = _operation_id(
        scope,
        "finalize:" + ",".join(sorted(affected_asset_ids)),
        manifest["manifest_sha256"],
        1,
    )
    response = http_json(
        api + "/pipeline/finalize",
        method="POST",
        payload={
            "scope_id": scope,
            "asset_ids": affected_asset_ids,
            "operation_id": operation_id,
            "graph_enabled": bool(dig(config, "identity.agent.graph_enabled", True)),
        },
        timeout=float(dig(config, "build.process_timeout_s", 86400) or 86400),
    )
    receipt = _receipt(api, operation_id)
    _append_ledger(
        out,
        {
            "generated_at": now_iso(),
            "phase": "finalize",
            "operation_id": operation_id,
            "affected_asset_ids": affected_asset_ids,
            "status": "completed" if not (response or {}).get("failures") else "failed",
            "response": response,
            "receipt": receipt,
        },
    )
    diff = _image_diff(config, data_dir)
    insights = (response or {}).get("insights") or {}
    problems: list[str] = []
    if (response or {}).get("failures"):
        problems.append("finalize_failures")
    if not diff.get("ok", True):
        problems.append("image_preservation_changed")
    warnings: list[str] = []
    if int(insights.get("portraits") or 0) > 0:
        warnings.append("scope_wide_person_portraits_ran")
    report = {
        "generated_at": now_iso(),
        "scope_id": scope,
        "affected": affected,
        "affected_asset_ids": affected_asset_ids,
        "called": True,
        "operation_id": operation_id,
        "response": response,
        "receipt": receipt,
        "scope_side_effects": {
            "memory_graph": (response or {}).get("memory_graph"),
            "family_graph": (response or {}).get("family_graph"),
            "insights": insights,
        },
        "image_preservation": diff,
        "warnings": warnings,
        "problems": problems,
        "ok": not problems,
    }
    write_json(out / "finalize.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=["plan", "register", "process", "finalize"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--selection", choices=["pilot", "remaining"], default="pilot")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        config = load_config(Path(args.config))
        if args.phase == "plan":
            report = plan(config, out)
        elif args.phase == "register":
            report = register(config, out)
        elif args.phase == "process":
            report = process(config, out, selection=args.selection, resume=args.resume)
        else:
            report = finalize(config, out)
    except ToolError as error:
        print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str)[:6000])
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
