#!/usr/bin/env python3
"""只读盘点视频记忆：结构、状态、引用、原图保护、源文件与 native 导出。

CLI:
    --config PATH --out DIR --phase inspect|pilot|full|export-native

全部只读：不重新观察、转写、嵌入，也不让模型判断对错。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent / "benchmarks"))

from video_agent_eval_common import (  # noqa: E402
    INVENTORY_SCHEMA,
    NATIVE_EXPORT_SCHEMA,
    SOURCE_MAPPING_SCHEMA,
    ToolError,
    canonical_sha,
    columns,
    compare_image_authority,
    config_path,
    dig,
    image_authority,
    load_album_manifest,
    load_config,
    native_records,
    now_iso,
    query,
    read_json,
    read_jsonl,
    readonly_database,
    scope_generations,
    sha256_file,
    table_exists,
    video_entries,
    write_json,
    write_jsonl,
)


def _manifest(config: dict[str, Any]) -> dict[str, Any]:
    explicit = dig(config, "baselines.video_manifest") or dig(config, "source.video_manifest")
    if explicit and Path(str(explicit)).is_file():
        return read_json(Path(str(explicit)))
    album_dir = config_path(config, "source.album_dir")
    manifest = load_album_manifest(album_dir)
    entries = video_entries(album_dir, manifest, hash_files=True)
    return {
        "schema_version": "video-agent-video-manifest-v1",
        "scope_id": str(config["scope_id"]),
        "album_dir": str(album_dir),
        "count": len(entries),
        "videos": entries,
        "manifest_sha256": canonical_sha(entries),
    }


def _selected_ids(config: dict[str, Any], phase: str, entries: list[dict[str, Any]]) -> set[str]:
    if phase != "pilot":
        return {str(entry["video_id"]) for entry in entries}
    pilot_path = dig(config, "baselines.pilot")
    if not pilot_path:
        raise ToolError("pilot phase 需要 baselines.pilot")
    pilot = read_json(Path(str(pilot_path)))
    ids = {str(item["video_id"]) for item in pilot.get("selected") or []}
    if not ids:
        raise ToolError("pilot-12.json 没有 selected")
    return ids


def _db_videos(connection: Any, scope: str) -> list[dict[str, Any]]:
    asset_columns = columns(connection, "assets")
    parent = "AND a.parent_asset_id IS NULL" if "parent_asset_id" in asset_columns else ""
    derived = "a.derived_kind AS derived_kind" if "derived_kind" in asset_columns else "NULL AS derived_kind"
    return query(
        connection,
        "SELECT a.id, a.file_name, a.path, a.status, a.content_sha256, a.metadata_json,"
        f" a.size_bytes, {derived}"
        " FROM assets a WHERE a.scope_id=? AND a.media_type='video'"
        + parent
        + " ORDER BY a.id",
        (scope,),
    )


def _asset_rows(connection: Any, ids: set[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    ordered = sorted(ids)
    asset_columns = columns(connection, "assets")
    parent = "parent_asset_id" if "parent_asset_id" in asset_columns else "NULL"
    for start in range(0, len(ordered), 500):
        chunk = ordered[start : start + 500]
        placeholders = ",".join("?" for _ in chunk)
        rows = query(
            connection,
            "SELECT id, scope_id, path, status, media_type, file_name,"
            f" {parent} AS parent_asset_id"
            f" FROM assets WHERE id IN ({placeholders})",
            chunk,
        )
        for row in rows:
            result[str(row["id"])] = row
    return result


def _metadata(asset: dict[str, Any]) -> dict[str, Any]:
    try:
        payload = json.loads(str(asset.get("metadata_json") or "{}"))
    except json.JSONDecodeError:
        return {}
    value = payload.get("video_metadata")
    return value if isinstance(value, dict) else {}


def _duration(asset: dict[str, Any], root: dict[str, Any] | None) -> float | None:
    metadata = _metadata(asset)
    for value in (
        metadata.get("duration_sec"),
        (root or {}).get("duration"),
    ):
        if isinstance(value, (int, float)) and value >= 0:
            return float(value)
    return None


def _scene_rows(connection: Any, scope: str) -> list[dict[str, Any]]:
    event_columns = columns(connection, "events")
    if "source_type" not in event_columns:
        return []
    start = "source_start_sec" if "source_start_sec" in event_columns else "NULL"
    end = "source_end_sec" if "source_end_sec" in event_columns else "NULL"
    index = "source_scene_index" if "source_scene_index" in event_columns else "NULL"
    source = "source_asset_id" if "source_asset_id" in event_columns else "NULL"
    return query(
        connection,
        f"SELECT id, title, status, {source} AS source_asset_id, {index} AS source_scene_index,"
        f" {start} AS source_start_sec, {end} AS source_end_sec"
        " FROM events WHERE scope_id=? AND source_type='video_scene' ORDER BY id",
        (scope,),
    )


def _job_rows(connection: Any, scope: str) -> list[dict[str, Any]]:
    if not table_exists(connection, "video_jobs"):
        return []
    return query(
        connection,
        "SELECT j.job_id, j.asset_id, j.status, j.current_stage, j.overall_progress,"
        " j.retry_count, j.error_code, j.error_message, j.pipeline_version"
        " FROM video_jobs j JOIN assets a ON a.id=j.asset_id"
        " WHERE a.scope_id=? ORDER BY j.job_id",
        (scope,),
    )


def _inventory_entries(
    config: dict[str, Any],
    entries: list[dict[str, Any]],
    selected_ids: set[str],
    *,
    hash_sources: bool,
) -> dict[str, Any]:
    scope = str(config["scope_id"])
    data_dir = config_path(config, "candidate.data_dir")
    album_dir = config_path(config, "source.album_dir")
    with readonly_database(data_dir) as connection:
        videos = _db_videos(connection, scope)
        records, parse_errors = native_records(connection, scope)
        scenes = _scene_rows(connection, scope)
        jobs = _job_rows(connection, scope)
        generations = scope_generations(connection, scope)
        by_video: dict[str, dict[str, Any]] = {
            str(video["id"]): {"root": None, "groups": []} for video in videos
        }
        for record in records:
            bucket = by_video.setdefault(record["video_id"], {"root": None, "groups": []})
            if record["record_kind"] == "root":
                bucket["root"] = record
            elif record["record_kind"] == "group":
                bucket["groups"].append(record)
        frame_ids = {
            str(frame.get("frame_id"))
            for record in records
            if record["record_kind"] == "group" and isinstance(record["payload"], dict)
            for frame in record["payload"].get("frames") or []
            if isinstance(frame, dict) and frame.get("frame_id")
        }
        frame_assets = _asset_rows(connection, frame_ids) if frame_ids else {}
        videos_by_hash = {
            str(video.get("content_sha256")): video for video in videos if video.get("content_sha256")
        }
        videos_by_name = {str(video["file_name"]): video for video in videos}
    video_scene_by_source: dict[str, list[dict[str, Any]]] = {}
    for scene in scenes:
        if scene.get("source_asset_id"):
            video_scene_by_source.setdefault(str(scene["source_asset_id"]), []).append(scene)
    job_by_asset = {str(job["asset_id"]): job for job in jobs}

    missing: dict[str, list[str]] = {}
    status_counts: dict[str, int] = {}
    audio_counts: dict[str, int] = {}
    job_counts: dict[str, int] = {}
    source_entries: dict[str, dict[str, Any]] = {}
    reference_problems: list[str] = []
    per_video: list[dict[str, Any]] = []
    for entry in entries:
        video_id = str(entry["video_id"])
        if video_id not in selected_ids:
            continue
        db_video = videos_by_hash.get(str(entry["sha256"])) if entry.get("sha256") else None
        if db_video is None:
            db_video = videos_by_name.get(str(entry["file_name"]))
        issues: list[str] = []
        if db_video is None:
            issues.append("video_asset_missing")
            db_video = {
                "id": None,
                "file_name": entry["file_name"],
                "path": None,
                "status": "missing",
                "content_sha256": None,
                "metadata_json": "{}",
            }
        if entry.get("sha256") and str(db_video.get("content_sha256")) != str(entry["sha256"]):
            issues.append("video_content_sha256_mismatch")
        asset_id = str(db_video["id"]) if db_video.get("id") else None
        bucket = by_video.get(asset_id or "", {"root": None, "groups": []})
        root = bucket["root"]
        root_payload = root["payload"] if root and isinstance(root["payload"], dict) else None
        if root is None:
            issues.append("no_root_record")
        elif root_payload is None:
            issues.append("root_payload_invalid")
        status_counts[str(db_video.get("status") or "missing")] = (
            status_counts.get(str(db_video.get("status") or "missing"), 0) + 1
        )
        audio_status = str((root_payload or {}).get("audio_status") or "missing")
        audio_counts[audio_status] = audio_counts.get(audio_status, 0) + 1
        job = job_by_asset.get(asset_id or "")
        if job:
            job_counts[str(job.get("status"))] = job_counts.get(str(job.get("status")), 0) + 1
            if str(job.get("status")) in {"FAILED", "RETRY_WAIT"}:
                issues.append(f"video_job:{job.get('status')}:{job.get('error_code') or ''}")
        groups = (root_payload or {}).get("groups") or []
        complete_groups = [
            group
            for group in groups
            if isinstance(group, dict) and group.get("status") == "complete"
        ]
        group_record_ids = {record["record_id"] for record in bucket["groups"]}
        root_group_ids = {str(group.get("group_id")) for group in groups if isinstance(group, dict)}
        if root is not None and not groups:
            issues.append("root_has_no_groups")
        if root_group_ids - group_record_ids:
            issues.append(f"root_group_record_missing:{len(root_group_ids - group_record_ids)}")
        if group_record_ids - root_group_ids:
            issues.append(f"orphan_group_record:{len(group_record_ids - root_group_ids)}")
        for group in groups:
            if not isinstance(group, dict):
                issues.append("group_payload_invalid")
                continue
            if group.get("status") != "complete":
                issues.append(f"group_not_complete:{group.get('group_id')}")
            first = group.get("first_frame_sec")
            last = group.get("last_frame_sec")
            duration = _duration(db_video, root_payload)
            if isinstance(first, (int, float)) and isinstance(last, (int, float)) and first > last:
                issues.append(f"group_time_reversed:{group.get('group_id')}")
            if duration is not None and isinstance(last, (int, float)) and last > duration + 1.0:
                issues.append(f"group_time_out_of_range:{group.get('group_id')}")
        frames: list[dict[str, Any]] = []
        for group in groups:
            if not isinstance(group, dict):
                continue
            for frame in group.get("frames") or []:
                if not isinstance(frame, dict):
                    issues.append("frame_payload_invalid")
                    continue
                frame_id = str(frame.get("frame_id") or "")
                asset = frame_assets.get(frame_id)
                native_path = frame.get("frame_path")
                frames.append(
                    {
                        "frame_id": frame_id,
                        "asset_id": frame_id if asset else None,
                        "native_path": native_path,
                        "asset_path": asset.get("path") if asset else None,
                        "timestamp_sec": frame.get("timestamp_sec"),
                    }
                )
                if asset is None:
                    issues.append(f"frame_asset_missing:{frame_id}")
                else:
                    if str(asset.get("scope_id")) != scope:
                        issues.append(f"frame_scope_mismatch:{frame_id}")
                    if asset_id and asset.get("parent_asset_id") not in {None, asset_id}:
                        issues.append(f"frame_parent_mismatch:{frame_id}")
                    if native_path and str(native_path) != str(asset.get("path")):
                        issues.append(f"frame_path_mismatch:{frame_id}")
        audio_track = (root_payload or {}).get("audio_track") or {}
        if audio_track and audio_track.get("audio_path"):
            if db_video.get("path") and str(audio_track["audio_path"]) != str(db_video["path"]):
                issues.append("audio_path_mismatch")
        offset = float(audio_track.get("source_start_sec") or 0.0) if audio_track else 0.0
        segments: list[dict[str, Any]] = []
        for segment in (root_payload or {}).get("segments") or []:
            if not isinstance(segment, dict):
                issues.append("segment_payload_invalid")
                continue
            try:
                start = float(segment.get("start_sec"))
                end = float(segment.get("end_sec"))
                video_start = float(segment.get("video_start_sec"))
                video_end = float(segment.get("video_end_sec"))
            except (TypeError, ValueError):
                issues.append(f"segment_time_invalid:{segment.get('segment_id')}")
                continue
            segments.append(
                {
                    "segment_id": segment.get("segment_id"),
                    "start_sec": start,
                    "end_sec": end,
                    "video_start_sec": video_start,
                    "video_end_sec": video_end,
                }
            )
            if start < 0 or end < start:
                issues.append(f"segment_time_reversed:{segment.get('segment_id')}")
            if abs(video_start - (start + offset)) > 1e-3 or abs(video_end - (end + offset)) > 1e-3:
                issues.append(f"segment_offset_mismatch:{segment.get('segment_id')}")
        source_group_ids = (root_payload or {}).get("source_group_ids") or []
        source_segment_ids = (root_payload or {}).get("source_segment_ids") or []
        if set(source_group_ids) - root_group_ids:
            issues.append(f"source_group_id_unresolved:{len(set(source_group_ids) - root_group_ids)}")
        if set(source_segment_ids) - {str(segment.get("segment_id")) for segment in segments}:
            issues.append("source_segment_id_unresolved")
        scene_rows = video_scene_by_source.get(asset_id or "", [])
        for scene in scene_rows:
            if scene.get("source_scene_index") is None:
                issues.append(f"scene_index_missing:{scene.get('id')}")
            start = scene.get("source_start_sec")
            end = scene.get("source_end_sec")
            if isinstance(start, (int, float)) and isinstance(end, (int, float)) and start > end:
                issues.append(f"scene_time_reversed:{scene.get('id')}")
            duration = _duration(db_video, root_payload)
            if duration is not None and isinstance(end, (int, float)) and end > duration + 1.0:
                issues.append(f"scene_time_out_of_range:{scene.get('id')}")
        if db_video.get("status") == "processed" and root is None:
            issues.append("processed_without_native_root")
        if root_payload is not None and root_payload.get("status") == "partial":
            issues.append("memory_partial")
        source_path = album_dir / str(entry["relative_path"])
        source_ok = source_path.is_file() and os.access(source_path, os.R_OK)
        source_entry = {
            "video_id": video_id,
            "path": str(source_path),
            "exists": source_path.is_file(),
            "readable": source_ok,
            "size_bytes": source_path.stat().st_size if source_path.is_file() else None,
            "sha256": entry.get("sha256"),
        }
        if source_path.is_file() and hash_sources:
            actual = sha256_file(source_path)
            source_entry["verified_sha256"] = actual
            if entry.get("sha256") and actual != entry["sha256"]:
                issues.append("source_file_sha256_changed")
        if not source_ok:
            issues.append("source_file_unreadable")
        if issues:
            missing[video_id] = sorted(set(issues))
        source_entries[video_id] = source_entry
        per_video.append(
            {
                "video_id": video_id,
                "asset_id": asset_id,
                "file_name": entry["file_name"],
                "asset_status": db_video.get("status"),
                "memory_status": (root_payload or {}).get("status"),
                "audio_status": audio_status,
                "groups": len(groups),
                "complete_groups": len(complete_groups),
                "frames": len(frames),
                "segments": len(segments),
                "scene_events": len(scene_rows),
                "job_status": job.get("status") if job else None,
                "issues": sorted(set(issues)),
            }
        )
    for entry in entries:
        if str(entry["video_id"]) not in selected_ids:
            continue
        if str(entry["video_id"]) not in source_entries:
            reference_problems.append(f"source_entry_missing:{entry['video_id']}")
    return {
        "per_video": per_video,
        "missing": missing,
        "status_counts": status_counts,
        "audio_counts": audio_counts,
        "job_counts": job_counts,
        "sources": source_entries,
        "parse_errors": parse_errors,
        "scenes": scenes,
        "jobs": jobs,
        "generations": generations,
        "videos": videos,
        "records": records,
        "frame_assets": frame_assets,
    }


def _image_preservation(config: dict[str, Any], data_dir: Path) -> dict[str, Any]:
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


def _review_selection(
    entries: list[dict[str, Any]],
    per_video: list[dict[str, Any]],
    pilot_ids: set[str],
    limit: int,
) -> list[dict[str, Any]]:
    by_id = {str(item["video_id"]): item for item in per_video}
    ordered: list[dict[str, Any]] = []
    selected: set[str] = set()

    def add(entry: dict[str, Any], focus: str) -> None:
        video_id = str(entry["video_id"])
        if video_id in selected or len(ordered) >= limit:
            return
        selected.add(video_id)
        ordered.append(
            {
                **entry,
                **(by_id.get(video_id) or {}),
                "review_focus": focus,
                "review_notes": "",
            }
        )

    for entry in entries:
        if str(entry["video_id"]) in pilot_ids:
            add(entry, "pilot")
    for item in per_video:
        entry = next((value for value in entries if value["video_id"] == item["video_id"]), None)
        if entry is None:
            continue
        issues = set(item.get("issues") or [])
        if issues & {"memory_partial", "processed_without_native_root", "no_root_record"}:
            add(entry, "missing_or_partial")
        elif item.get("audio_status") not in {"complete", "missing"}:
            add(entry, "audio_status")
        elif item.get("groups", 0) > 2:
            add(entry, "multi_group")
        elif item.get("segments", 0) > 0:
            add(entry, "transcript")
    for entry in entries:
        if len(ordered) >= limit:
            break
        add(entry, "fill")
    return ordered


def _write_manual_review(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "video_id",
        "file_name",
        "asset_id",
        "asset_status",
        "memory_status",
        "audio_status",
        "groups",
        "segments",
        "scene_events",
        "review_focus",
        "review_notes",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _export(
    out: Path,
    scope: str,
    entries: list[dict[str, Any]],
    selected_ids: set[str],
    records: list[dict[str, Any]],
    frame_assets: dict[str, dict[str, Any]],
    per_video: list[dict[str, Any]],
) -> dict[str, Any]:
    by_video = {str(entry["video_id"]): entry for entry in entries if str(entry["video_id"]) in selected_ids}
    asset_by_video = {str(item["video_id"]): item.get("asset_id") for item in per_video}
    native_rows: list[dict[str, Any]] = []
    mapping: list[dict[str, Any]] = []
    for video_id, entry in sorted(by_video.items()):
        asset_id = asset_by_video.get(video_id)
        video_records = [record for record in records if record["video_id"] == asset_id]
        for record in video_records:
            native_rows.append(
                {
                    "schema_version": NATIVE_EXPORT_SCHEMA,
                    "scope_id": scope,
                    "video_id": record["video_id"],
                    "source_video_id": video_id,
                    "record_id": record["record_id"],
                    "record_kind": record["record_kind"],
                    "payload_sha256": record["payload_sha256"],
                    "payload": record["payload"],
                }
            )
        root = next((record for record in video_records if record["record_kind"] == "root"), None)
        root_payload = root["payload"] if root and isinstance(root["payload"], dict) else {}
        frames: list[dict[str, Any]] = []
        for group in root_payload.get("groups") or []:
            if not isinstance(group, dict):
                continue
            for frame in group.get("frames") or []:
                if not isinstance(frame, dict):
                    continue
                frame_id = str(frame.get("frame_id") or "")
                asset = frame_assets.get(frame_id)
                frames.append(
                    {
                        "frame_id": frame_id,
                        "asset_id": frame_id if asset else None,
                        "path": asset.get("path") if asset else None,
                        "native_path": frame.get("frame_path"),
                        "timestamp_sec": frame.get("timestamp_sec"),
                    }
                )
        mapping.append(
            {
                "video_id": video_id,
                "asset_id": asset_id,
                "file_name": entry["file_name"],
                "content_sha256": entry.get("sha256"),
                "root_record_id": root["record_id"] if root else None,
                "group_record_ids": [
                    record["record_id"] for record in video_records if record["record_kind"] == "group"
                ],
                "frames": frames,
                "segments": [
                    {
                        "segment_id": segment.get("segment_id"),
                        "start_sec": segment.get("start_sec"),
                        "end_sec": segment.get("end_sec"),
                        "video_start_sec": segment.get("video_start_sec"),
                        "video_end_sec": segment.get("video_end_sec"),
                    }
                    for segment in root_payload.get("segments") or []
                    if isinstance(segment, dict)
                ],
            }
        )
    write_jsonl(out / "native-video-memory.jsonl", native_rows)
    write_json(
        out / "source-mapping.json",
        {
            "schema_version": SOURCE_MAPPING_SCHEMA,
            "generated_at": now_iso(),
            "scope_id": scope,
            "videos": mapping,
            "native_jsonl": str(out / "native-video-memory.jsonl"),
            "native_rows": len(native_rows),
        },
    )
    return {"native_rows": len(native_rows), "videos": len(mapping)}


def inventory(config: dict[str, Any], out: Path, phase: str) -> dict[str, Any]:
    scope = str(config["scope_id"])
    manifest = _manifest(config)
    entries = [entry for entry in manifest.get("videos") or [] if isinstance(entry, dict)]
    if not entries:
        raise ToolError("视频 manifest 没有 videos")
    selected_ids = _selected_ids(config, phase, entries)
    expected = int(dig(config, "source.expected_videos") or 0)
    problems: list[str] = []
    if phase in {"inspect", "full"} and expected and len(entries) != expected:
        problems.append(f"manifest_count:{len(entries)}!={expected}")
    data_dir = config_path(config, "candidate.data_dir")
    result = _inventory_entries(
        config, entries, selected_ids, hash_sources=phase in {"pilot", "full", "export-native"}
    )
    per_video = result["per_video"]
    missing = result["missing"]
    categories: dict[str, int] = {}
    for issues in missing.values():
        for issue in issues:
            key = issue.split(":", 1)[0]
            categories[key] = categories.get(key, 0) + 1
    reference_problems = list(result["parse_errors"])
    if result["records"] and not result["videos"]:
        reference_problems.append("native_records_without_video_assets")
    for item in per_video:
        if item.get("asset_status") == "processed" and "no_root_record" in item.get("issues", []):
            reference_problems.append(f"processed_without_native_root:{item['video_id']}")
    terminal_failures = [item["video_id"] for item in per_video if item.get("asset_status") == "failed"]
    non_terminal = [
        item["video_id"]
        for item in per_video
        if item.get("asset_status") not in {"processed", "failed"}
    ]
    if non_terminal and phase in {"pilot", "full"}:
        problems.append(f"non_terminal_videos:{len(non_terminal)}")
    expected_asset_ids = {item.get("asset_id") for item in per_video}
    unexpected_video_assets = (
        [str(video["id"]) for video in result["videos"] if str(video["id"]) not in expected_asset_ids]
        if phase == "full"
        else []
    )
    if unexpected_video_assets:
        problems.append(f"unexpected_video_assets:{len(unexpected_video_assets)}")
    image_diff = _image_preservation(config, data_dir)
    if image_diff.get("status") == "compared" and not image_diff.get("ok"):
        problems.append("image_preservation_changed")
    if image_diff.get("status") == "baseline_missing":
        problems.append("image_baseline_missing")
    if image_diff.get("status") == "not_configured" and phase in {"full", "pilot"}:
        problems.append("image_baseline_not_configured")
    if categories.get("video_asset_missing"):
        problems.append("video_asset_missing")
    if categories.get("frame_asset_missing"):
        problems.append("frame_asset_missing")
    if categories.get("source_file_unreadable") or categories.get("source_file_sha256_changed"):
        problems.append("source_file_unreadable_or_changed")
    if reference_problems:
        problems.extend(reference_problems)
    ledger_path = dig(config, "baselines.model_call_ledger")
    ledger_entries = (
        read_jsonl(Path(str(ledger_path)))
        if ledger_path and Path(str(ledger_path)).is_file()
        else []
    )
    ledger_durations = [
        float(entry["duration_s"])
        for entry in ledger_entries
        if isinstance(entry.get("duration_s"), (int, float))
    ]
    manual_rows = _review_selection(
        entries,
        per_video,
        _selected_ids(config, "pilot", entries) if dig(config, "baselines.pilot") else set(),
        int(dig(config, "build.manual_review_size", 40) or 40)
        if phase != "pilot"
        else int(dig(config, "build.pilot_size", 12) or 12),
    )
    if phase in {"pilot", "full"}:
        _write_manual_review(out / "manual-review.csv", manual_rows)
    export: dict[str, Any] = {}
    if phase == "export-native":
        export = _export(
            out,
            scope,
            entries,
            selected_ids,
            result["records"],
            result["frame_assets"],
            per_video,
        )
    report = {
        "generated_at": now_iso(),
        "schema_version": INVENTORY_SCHEMA,
        "phase": phase,
        "scope_id": scope,
        "manifest": {
            "path": str(dig(config, "baselines.video_manifest") or ""),
            "count": len(entries),
            "manifest_sha256": manifest.get("manifest_sha256"),
        },
        "database": str(data_dir / "sentrix.db"),
        "generations": result["generations"],
        "counts": {
            "selected_videos": len(selected_ids),
            "video_assets": len(result["videos"]),
            "native_records": len(result["records"]),
            "root_records": sum(1 for record in result["records"] if record["record_kind"] == "root"),
            "group_records": sum(1 for record in result["records"] if record["record_kind"] == "group"),
            "video_scene_events": len(result["scenes"]),
            "video_jobs": len(result["jobs"]),
        },
        "status": {
            "assets": result["status_counts"],
            "jobs": result["job_counts"],
            "audio": result["audio_counts"],
            "memory": {
                str(item.get("memory_status")): sum(
                    1 for value in per_video if value.get("memory_status") == item.get("memory_status")
                )
                for item in per_video
            },
        },
        "missing": {"by_video": missing, "categories": categories, "count": len(missing)},
        "references": {
            "problems": reference_problems,
            "ok": not reference_problems,
            "terminal_failures": terminal_failures,
            "non_terminal_videos": non_terminal,
            "unexpected_video_assets": unexpected_video_assets,
        },
        "source_files": {
            "checked": len(result["sources"]),
            "unreadable": [key for key, value in result["sources"].items() if not value.get("readable")],
            "hash_mismatch": [
                key
                for key, value in result["sources"].items()
                if value.get("verified_sha256") and value.get("sha256") != value.get("verified_sha256")
            ],
        },
        "image_preservation": image_diff,
        "model_calls": {
            "ledger": str(ledger_path) if ledger_path else None,
            "entries": len(ledger_entries),
            "durations_s": {
                "count": len(ledger_durations),
                "sum": round(sum(ledger_durations), 3) if ledger_durations else 0,
            },
            "not_reinvoked_by_inventory": True,
        },
        "manual_review": {
            "path": str(out / "manual-review.csv") if phase in {"pilot", "full"} else None,
            "count": len(manual_rows) if phase in {"pilot", "full"} else 0,
        },
        "export": export,
        "per_video": per_video,
        "problems": problems,
        "ok": not problems,
    }
    write_json(out / "memory-inventory.json", report)
    return {
        "ok": not problems,
        "phase": phase,
        "selected": len(selected_ids),
        "counts": report["counts"],
        "missing": report["missing"]["count"],
        "categories": categories,
        "image_preservation": image_diff.get("status"),
        "manual_review": report["manual_review"],
        "export": export,
        "problems": problems[:50],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", required=True, choices=["inspect", "pilot", "full", "export-native"]
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        config = load_config(Path(args.config))
        report = inventory(config, out, args.phase)
    except ToolError as error:
        print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str)[:6000])
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
