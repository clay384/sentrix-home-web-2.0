#!/usr/bin/env python3
"""Video/ATM 评测前置：只读预检、隔离 QA 派生、图片/记忆冻结与 run 规格。

CLI:
    --config PATH --out DIR --phase inspect|prepare-qa|freeze-images|freeze-memory|make-run-specs

默认不调用模型、不启动服务、不写候选库。只有 prepare-qa 会写隔离夹具，
make-run-specs 只生成请求文件，不自动启动 PhotoBench run。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.parse
from pathlib import Path
from typing import Any

try:
    from video_agent_eval_common import (
        MEMORY_FREEZE_SCHEMA,
        SCHEMA_VERSION,
        ToolError,
        canonical_sha,
        columns,
        config_path,
        dig,
        ensure_under,
        git_identity,
        http_json,
        image_authority,
        is_pure_image_row,
        is_video_row,
        load_album_manifest,
        load_config,
        media_types_in_row,
        migrations_contract,
        native_records,
        needed,
        normalized_api_url,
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
except ImportError:  # pragma: no cover - module entry point
    from scripts.benchmarks.video_agent_eval_common import (  # type: ignore[no-redef]
        MEMORY_FREEZE_SCHEMA,
        SCHEMA_VERSION,
        ToolError,
        canonical_sha,
        columns,
        config_path,
        dig,
        ensure_under,
        git_identity,
        http_json,
        image_authority,
        is_pure_image_row,
        is_video_row,
        load_album_manifest,
        load_config,
        media_types_in_row,
        migrations_contract,
        native_records,
        needed,
        normalized_api_url,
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


def _qa_path(config: dict[str, Any], key: str, set_key: str) -> Path:
    explicit = dig(config, f"qa.{key}_path")
    if explicit:
        return Path(str(explicit))
    album = config_path(config, "source.album_dir")
    qa_set = needed(config, f"qa.{set_key}")
    return album / "qa" / f"{qa_set}.jsonl"


def _rows_by_qa(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        qa_id = str(row.get("qa_id") or "")
        if not qa_id:
            raise ToolError("QA 行缺少 qa_id")
        if qa_id in result:
            raise ToolError(f"QA qa_id 重复: {qa_id}")
        result[qa_id] = row
    return result


def _qa_file_report(
    path: Path, expected: int | None, selector: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = read_jsonl(path)
    if selector == "video":
        selected = [row for row in rows if is_video_row(row)]
    elif selector == "image":
        selected = [row for row in rows if is_pure_image_row(row)]
    else:
        selected = rows
    return (
        {
            "path": str(path),
            "sha256": sha256_file(path),
            "count": len(rows),
            "selected": len(selected),
            "expected": expected,
            "matches_expected": expected is None or expected == len(selected),
        },
        selected,
    )


def _album_media_index(album_dir: Path, manifest: dict[str, Any]) -> dict[str, dict[str, set[str]]]:
    videos = {Path(str(item)).stem for item in manifest.get("videos") or []}
    images = {Path(str(item)).name for item in manifest.get("photos") or []}
    return {"video": videos, "image": images}


def _missing_media(row: dict[str, Any], index: dict[str, dict[str, set[str]]]) -> list[str]:
    missing: list[str] = []
    for ref in [
        *(row.get("retrieval_media_refs") or []),
        *(row.get("answer_evidence_media_refs") or []),
    ]:
        if not isinstance(ref, dict):
            continue
        media_type = str(ref.get("media_type") or "")
        media_id = str(ref.get("media_id") or "")
        if media_type == "video":
            if Path(media_id).stem not in index["video"]:
                missing.append(f"video:{media_id}")
        elif media_type == "image":
            name = Path(media_id).name
            if name not in index["image"]:
                missing.append(f"image:{media_id}")
    return missing


def _runtime_probe(config: dict[str, Any]) -> dict[str, Any]:
    api = normalized_api_url(str(needed(config, "candidate.api_url")))
    photobench = str(needed(config, "candidate.photobench_api_url")).rstrip("/")
    scope = str(config["scope_id"])
    album_id = str(needed(config, "qa.album_id"))
    report: dict[str, Any] = {"api_base": api, "photobench_base": photobench, "errors": []}

    def fetch(name: str, url: str) -> None:
        try:
            report[name] = http_json(url, timeout=20)
        except ToolError as error:
            report["errors"].append(f"{name}: {error}")
            report[name] = None

    fetch("diagnostics", api + "/diagnostics")
    fetch("speech", api + "/assistant/speech/status")
    fetch("spaces", api + "/memory-spaces")
    fetch("asset_counts", api + f"/assets?scope_id={scope}&limit=1")
    fetch("import_jobs", api + f"/import-jobs?scope_id={scope}&limit=200")
    fetch("video_jobs", api + f"/video-jobs?scope_id={scope}")
    fetch("build_tasks", api + f"/memory-builds/tasks?scope_id={scope}&limit=50")
    fetch("photobench_config", photobench + "/config")
    fetch("photobench_manifests", photobench + "/manifests")
    fetch("photobench_manifest", photobench + f"/manifests/{album_id}")
    return report


def _active_jobs(runtime: dict[str, Any]) -> list[dict[str, Any]]:
    active: list[dict[str, Any]] = []
    active_statuses = {
        "accepted",
        "queued",
        "running",
        "waiting_dependency",
        "retry_scheduled",
        "PROCESSING",
        "QUEUED",
        "RETRY_WAIT",
    }
    for job in (runtime.get("import_jobs") or {}).get("items") or []:
        if str(job.get("status")) in active_statuses:
            active.append({"kind": "import", "id": job.get("job_id"), "status": job.get("status")})
    for job in runtime.get("video_jobs") or []:
        if str(job.get("status")) in active_statuses:
            active.append({"kind": "video", "id": job.get("job_id"), "status": job.get("status")})
    for task in (runtime.get("build_tasks") or {}).get("tasks") or []:
        if str(task.get("status")) in {"queued", "running", "leased", "retry"}:
            active.append({"kind": "build_task", "id": task.get("id"), "status": task.get("status")})
    return active


def _model_capability(identity: dict[str, Any], runtime: dict[str, Any] | None = None) -> dict[str, Any]:
    base_url = identity.get("agent", {}).get("base_url") or identity.get("vlm", {}).get("base_url")
    expected = identity.get("agent", {}).get("endpoint_model")
    # 候选服务的诊断已经在自己的鉴权环境里探测过模型端点；云端密钥只在服务
    # 进程内，评测脚本不能也不该拿它再直连一次 /models。
    diagnostics = (runtime or {}).get("diagnostics") or {}
    runtime_configuration = diagnostics.get("runtime_configuration") or {}
    if (
        diagnostics.get("models_endpoint") == "ok"
        and runtime_configuration.get("vlm_model") == expected
    ):
        return {
            "status": "ok",
            "source": "candidate_diagnostics",
            "served_models": [expected],
            "expected": expected,
        }
    if not base_url:
        return {"status": "missing_base_url", "served_models": [], "expected": None}
    try:
        payload = http_json(str(base_url).rstrip("/") + "/models", timeout=15)
    except ToolError as error:
        return {"status": "unreachable", "expected": expected, "error": str(error), "served_models": []}
    models = [
        str(item.get("id"))
        for item in (payload or {}).get("data") or []
        if isinstance(item, dict) and item.get("id")
    ]
    return {
        "status": "ok" if (not models or expected in models) else "model_not_listed",
        "expected": expected,
        "served_models": models,
    }


def _resolve_identity(
    config: dict[str, Any], runtime: dict[str, Any], *, strict: bool
) -> tuple[dict[str, Any], list[str]]:
    problems: list[str] = []
    repository_raw = str(dig(config, "source.repository") or "")
    repository = Path(repository_raw)
    git = git_identity(repository if repository_raw else None)
    configured_build = dig(config, "identity.product_build")
    if not isinstance(configured_build, dict):
        configured_build = {}
    revision = configured_build.get("revision") or git.get("revision")
    dirty_sha = configured_build.get("dirty_sha256") or git.get("dirty_sha256")
    if configured_build.get("revision") and git.get("revision") != configured_build.get("revision"):
        problems.append("product_build_revision_mismatch")
    configured_dirty = configured_build.get("dirty_sha256")
    if configured_dirty and git.get("dirty_sha256") != configured_dirty:
        problems.append("product_build_dirty_sha256_mismatch")
    if strict and not revision:
        problems.append("product_build_revision_unresolved")

    pb_config = runtime.get("photobench_config") or {}
    runtime_config = pb_config.get("runtime_config") or {}
    cloud = pb_config.get("cloud_model_profile") or {}
    diagnostics = runtime.get("diagnostics") or {}
    speech = runtime.get("speech") or {}

    agent = dig(config, "identity.agent") or {}
    vlm = dig(config, "identity.vlm") or {}
    model_profile = agent.get("model_profile") or cloud.get("id")
    endpoint_model = (
        agent.get("endpoint_model")
        or runtime_config.get("endpoint_model")
        or cloud.get("model")
        or vlm.get("model")
    )
    model_base_url = agent.get("base_url") or runtime_config.get("model_base_url") or cloud.get("base_url")
    reasoning = agent.get("reasoning")
    graph_enabled = agent.get("graph_enabled")
    tool_budget = agent.get("tool_budget") or {}
    if strict:
        for field, value in (
            ("agent.model_profile", model_profile),
            ("agent.endpoint_model", endpoint_model),
            ("agent.base_url", model_base_url),
            ("vlm.model", vlm.get("model")),
        ):
            if not value:
                problems.append(f"{field}_unresolved")
        if not isinstance(reasoning, bool):
            problems.append("agent.reasoning_missing")
        if not isinstance(graph_enabled, bool):
            problems.append("agent.graph_enabled_missing")
        if not tool_budget:
            problems.append("agent.tool_budget_missing")

    asr = dig(config, "identity.asr") or {}
    asr_available = speech.get("available")
    asr_text = f"{asr.get('backend') or ''}:{asr.get('model') or ''}".lower()
    if strict and ("doubao" in asr_text or asr.get("spoken_as_doubao") is True):
        problems.append("asr_must_not_be_doubao")
    if strict and asr.get("required_for_speech", True) and asr_available is not True:
        problems.append("asr_unavailable_blocks_speech_acceptance")

    embedding = dig(config, "identity.embedding") or {}
    runtime_embedding = runtime_config.get("embedding") or {}
    embedding_signature = embedding.get("signature") or runtime_embedding or None
    if strict and not embedding_signature:
        problems.append("embedding.signature_unresolved")
    if strict and diagnostics.get("embeddings") not in {None, "ok"}:
        problems.append(f"embedding_runtime_{diagnostics.get('embeddings')}")

    judge = dig(config, "identity.judge") or {}
    judge_provider = judge.get("provider_id") or pb_config.get("default_judge_provider_id")
    judge_model = judge.get("model") or pb_config.get("judge_model")
    judge_url = (
        judge.get("url")
        or pb_config.get("judge_url")
        or pb_config.get("default_judge_url")
    )
    if strict:
        for field, value in (
            ("judge.provider_id", judge_provider),
            ("judge.model", judge_model),
            ("judge.url", judge_url),
        ):
            if not value:
                problems.append(f"{field}_unresolved")

    scoring = dig(config, "evaluation.scoring_profiles") or []
    atm_version = dig(config, "evaluation.atm_input_version")
    if strict:
        if scoring != ["atm_qs_v1"]:
            problems.append("evaluation.scoring_profiles_must_be_atm_qs_v1")
        if atm_version != "native_v2":
            problems.append("evaluation.atm_input_version_must_be_native_v2")

    return (
        {
            "product_build": {
                "repository": str(repository) if str(repository) else None,
                "revision": revision,
                "dirty": git.get("dirty"),
                "dirty_sha256": dirty_sha,
                "git": git,
                "runtime_build_revision": diagnostics.get("build_revision"),
            },
            "vlm": {
                "provider": vlm.get("provider"),
                "model": vlm.get("model"),
                "capabilities": vlm.get("capabilities") or [],
                "runtime_model_generation": diagnostics.get("model_generation"),
                "runtime_models_endpoint": diagnostics.get("models_endpoint"),
            },
            "agent": {
                "model_profile": model_profile,
                "endpoint_model": endpoint_model,
                "base_url": model_base_url,
                "reasoning": reasoning,
                "graph_enabled": graph_enabled,
                "tool_budget": tool_budget,
                "turn_timeout": agent.get("turn_timeout"),
            },
            "asr": {
                "backend": asr.get("backend"),
                "model": asr.get("model") or pb_config.get("asr_model"),
                "base_url_env": asr.get("base_url_env"),
                "configured": asr.get("configured"),
                "runtime_available": asr_available,
                "runtime_message": speech.get("message"),
                "spoken_as_doubao": False,
            },
            "embedding": {
                "backend": embedding.get("backend"),
                "signature": embedding_signature,
                "runtime": runtime_embedding,
                "runtime_status": diagnostics.get("embeddings"),
            },
            "judge": {
                "provider_id": judge_provider,
                "model": judge_model,
                "url": judge_url,
                "scoring_profiles": scoring,
                "atm_input_version": atm_version,
                "use_gt_images": dig(config, "evaluation.use_gt_images", False),
                "use_gt_metadata": dig(config, "evaluation.use_gt_metadata", False),
            },
            "migrations": migrations_contract(
                Path(str(dig(config, "identity.code.migrations_dir")))
                if dig(config, "identity.code.migrations_dir")
                else None
            ),
        },
        problems,
    )


# ---- inspect ---------------------------------------------------------------


def inspect(config: dict[str, Any], out: Path) -> dict[str, Any]:
    problems: list[str] = []
    report: dict[str, Any] = {"generated_at": now_iso(), "schema_version": SCHEMA_VERSION}
    repository = config_path(config, "source.repository")
    album_dir = config_path(config, "source.album_dir")
    image_data = config_path(config, "source.image_data")
    dataset_root = config_path(config, "candidate.dataset_root")
    data_dir = config_path(config, "candidate.data_dir")
    video_import_dir = config_path(config, "candidate.video_import_dir")
    for label, path in (
        ("repository", repository),
        ("album_dir", album_dir),
        ("image_data", image_data),
        ("dataset_root", dataset_root),
        ("video_import_dir", video_import_dir),
    ):
        if not path.exists():
            problems.append(f"source_missing:{label}:{path}")
    if not (data_dir / "sentrix.db").is_file():
        problems.append(f"candidate_sqlite_missing:{data_dir / 'sentrix.db'}")
    api_parts = urllib.parse.urlsplit(str(needed(config, "candidate.api_url")))
    pb_parts = urllib.parse.urlsplit(str(needed(config, "candidate.photobench_api_url")))
    forbidden_ports = {8291, 8292, 8772}
    if api_parts.port in forbidden_ports or pb_parts.port in forbidden_ports:
        problems.append("candidate_uses_forbidden_active_port")

    source = config["source"]
    expected_images = int(source.get("expected_images") or 0)
    expected_videos = int(source.get("expected_videos") or 0)
    report["source"] = {
        "repository": str(repository),
        "album_dir": str(album_dir),
        "image_data": str(image_data),
        "expected_images": expected_images,
        "expected_videos": expected_videos,
    }
    if album_dir.is_dir():
        manifest = load_album_manifest(album_dir)
        videos = video_entries(album_dir, manifest, hash_files=False)
        report["source"]["album"] = {
            "manifest_sha256": sha256_file(album_dir / "manifest.json"),
            "photos": len(manifest.get("photos") or []),
            "videos": len(videos),
            "missing_or_unreadable_videos": [
                item["relative_path"] for item in videos if not item["readable"]
            ],
        }
        if expected_videos and len(videos) != expected_videos:
            problems.append(f"video_count_mismatch:{len(videos)}!={expected_videos}")
        if expected_images and len(manifest.get("photos") or []) != expected_images:
            problems.append(f"image_count_mismatch:{len(manifest.get('photos') or [])}!={expected_images}")
    report["identity_git"] = git_identity(repository if repository.is_dir() else None)

    full_path = _qa_path(config, "full", "full_set")
    image_path = _qa_path(config, "image", "image_set")
    video_path = _qa_path(config, "video", "video_set")
    expected = config["qa"].get("expected") or {}
    qa_report: dict[str, Any] = {}
    selected_rows: dict[str, list[dict[str, Any]]] = {}
    for key, path, selector, expected_count in (
        ("full", full_path, "all", expected.get("full")),
        ("image", image_path, "image", expected.get("image")),
        ("video", video_path, "video", expected.get("video")),
    ):
        if not path.is_file():
            problems.append(f"qa_file_missing:{key}:{path}")
            qa_report[key] = {"path": str(path), "exists": False}
            continue
        summary, selected = _qa_file_report(path, expected_count, selector)
        selected_rows[key] = selected
        qa_report[key] = summary
        if not summary["matches_expected"]:
            problems.append(f"qa_count_mismatch:{key}:{summary['selected']}!={expected_count}")
    expected_full_sha = dig(config, "qa.full_sha256")
    if expected_full_sha and full_path.is_file() and sha256_file(full_path) != expected_full_sha:
        problems.append("qa_full_sha256_mismatch")
    if {"full", "image", "video"} <= selected_rows.keys():
        image_ids = {str(row["qa_id"]) for row in selected_rows["image"]}
        video_ids = {str(row["qa_id"]) for row in selected_rows["video"]}
        full_ids = {str(row["qa_id"]) for row in selected_rows["full"]}
        qa_report["partition"] = {
            "image_video_overlap": len(image_ids & video_ids),
            "image_only": len(full_ids & image_ids - video_ids),
            "video_only": len(full_ids & video_ids - image_ids),
            "unclassified": len(full_ids - image_ids - video_ids),
            "union_equals_full": (image_ids | video_ids) == full_ids,
        }
        if image_ids & video_ids:
            problems.append("qa_image_video_overlap")
        if (image_ids | video_ids) != full_ids:
            problems.append("qa_partition_not_union_of_full")
    mixed = [
        str(row.get("qa_id"))
        for row in selected_rows.get("video", [])
        if media_types_in_row(row) - {"video"}
    ]
    if mixed:
        problems.append(f"qa_video_rows_contain_non_video:{len(mixed)}")
    legacy_path = dig(config, "qa.legacy_50_path")
    if legacy_path:
        legacy_file = Path(str(legacy_path))
        if legacy_file.is_file():
            legacy_rows = read_jsonl(legacy_file)
            qa_report["legacy_50"] = {
                "path": str(legacy_file),
                "count": len(legacy_rows),
                "all_image": all(is_pure_image_row(row) for row in legacy_rows),
            }
            if len(legacy_rows) != 50 or not qa_report["legacy_50"]["all_image"]:
                problems.append("qa_legacy_50_set_not_50_images")
        else:
            problems.append("qa_legacy_50_missing")
    report["qa"] = qa_report

    runtime = _runtime_probe(config)
    report["runtime"] = runtime
    active = _active_jobs(runtime)
    report["active_jobs"] = active
    if runtime["errors"]:
        problems.extend(f"runtime:{error}" for error in runtime["errors"])
    diagnostics = runtime.get("diagnostics") or {}
    if diagnostics.get("status") not in {None, "ok"}:
        problems.append(f"candidate_status:{diagnostics.get('status')}")
    if diagnostics.get("database") not in {None, "ok"}:
        problems.append(f"candidate_database:{diagnostics.get('database')}")
    if diagnostics.get("embeddings") not in {None, "ok"}:
        problems.append(f"candidate_embeddings:{diagnostics.get('embeddings')}")
    spaces = runtime.get("spaces") or []
    if isinstance(spaces, list) and spaces and str(config["scope_id"]) not in {
        str(item.get("id")) for item in spaces if isinstance(item, dict)
    }:
        problems.append("candidate_scope_missing")
    counts = (runtime.get("asset_counts") or {}).get("counts") or {}
    report["candidate_counts"] = counts
    manifests = (runtime.get("photobench_manifests") or {}).get("manifests") or []
    album_id = str(needed(config, "qa.album_id"))
    if isinstance(manifests, list) and manifests:
        if album_id not in {str(item.get("album_id")) for item in manifests if isinstance(item, dict)}:
            problems.append("photobench_album_missing")
    manifest_detail = runtime.get("photobench_manifest") or {}
    qa_sets = manifest_detail.get("qa_sets") or {}
    for key, set_key in (("full", "full_set"), ("image", "image_set"), ("video", "video_set")):
        set_name = str(needed(config, f"qa.{set_key}"))
        qa_report.setdefault(key, {})["photobench_visible"] = set_name in qa_sets
        if manifests and not qa_report[key].get("photobench_visible"):
            problems.append(f"photobench_qa_set_missing:{set_name}")

    identity, identity_problems = _resolve_identity(config, runtime, strict=True)
    capability = _model_capability(identity, runtime)
    identity["model_capability"] = capability
    if capability["status"] == "model_not_listed":
        identity_problems.append("vlm_endpoint_model_not_listed")
    elif capability["status"] == "unreachable":
        identity_problems.append("vlm_endpoint_unreachable")
    problems.extend(identity_problems)
    report["identity"] = identity
    report["problems"] = problems
    report["warnings"] = [f"active_job:{item['kind']}:{item['id']}:{item['status']}" for item in active]
    report["ok"] = not problems
    write_json(out / "inspect.json", report)
    return report


# ---- prepare-qa ------------------------------------------------------------


def prepare_qa(config: dict[str, Any], out: Path) -> dict[str, Any]:
    source_album = config_path(config, "source.album_dir")
    dataset_root = config_path(config, "candidate.dataset_root")
    album_id = str(needed(config, "qa.album_id"))
    target_album = dataset_root / album_id
    ensure_under(target_album, dataset_root, "隔离 album")
    if target_album.resolve() == source_album.resolve():
        raise ToolError("隔离 album 不能与源 album 相同")
    target_album.mkdir(parents=True, exist_ok=True)
    source_manifest_path = source_album / "manifest.json"
    target_manifest_path = target_album / "manifest.json"
    if not target_manifest_path.is_file():
        shutil.copy2(source_manifest_path, target_manifest_path)
    source_manifest = load_album_manifest(source_album)
    source_qa_dir = _qa_path(config, "full", "full_set").parent
    target_qa_dir = target_album / "qa"
    target_qa_dir.mkdir(parents=True, exist_ok=True)
    for candidate in sorted(source_qa_dir.glob("*.jsonl")):
        target = target_qa_dir / candidate.name
        if not target.exists():
            shutil.copy2(candidate, target)

    full_path = _qa_path(config, "full", "full_set")
    image_path = _qa_path(config, "image", "image_set")
    source_hashes_before = {
        str(path): sha256_file(path)
        for path in (full_path, image_path, source_manifest_path)
        if path.is_file()
    }
    full_rows = read_jsonl(full_path)
    by_id = _rows_by_qa(full_rows)
    video_rows = [row for row in full_rows if is_video_row(row)]
    image_rows = [row for row in full_rows if is_pure_image_row(row)]
    expected = config["qa"].get("expected") or {}
    expected_video = int(expected.get("video") or 0)
    problems: list[str] = []
    if len(video_rows) != expected_video:
        problems.append(f"video_selected:{len(video_rows)}!={expected_video}")
    if len(image_rows) != int(expected.get("image") or 0):
        problems.append(f"image_selected:{len(image_rows)}!={int(expected.get('image') or 0)}")
    image_ids = {str(row["qa_id"]) for row in image_rows}
    video_ids = {str(row["qa_id"]) for row in video_rows}
    if image_ids & video_ids:
        problems.append("image_video_overlap")
    if (image_ids | video_ids) != set(by_id):
        problems.append("partition_not_union_of_full")
    mixed = [str(row["qa_id"]) for row in video_rows if media_types_in_row(row) - {"video"}]
    if mixed:
        problems.append("video_rows_contain_non_video_media")
    source_manifest = load_album_manifest(source_album)
    index = _album_media_index(source_album, source_manifest)
    missing_media: dict[str, list[str]] = {}
    for row in video_rows:
        missing = _missing_media(row, index)
        if missing:
            missing_media[str(row["qa_id"])] = missing
    if missing_media:
        problems.append(f"qa_media_missing:{len(missing_media)}")
    video_paths = {
        Path(str(item)).stem: source_album / str(item)
        for item in source_manifest.get("videos") or []
    }
    referenced_video_paths = sorted(
        {
            video_paths[Path(str(ref.get("media_id") or "")).stem]
            for row in video_rows
            for ref in [
                *(row.get("retrieval_media_refs") or []),
                *(row.get("answer_evidence_media_refs") or []),
            ]
            if isinstance(ref, dict)
            and str(ref.get("media_type")) == "video"
            and Path(str(ref.get("media_id") or "")).stem in video_paths
        }
    )
    source_media_hashes = {
        str(path): sha256_file(path) for path in referenced_video_paths if path.is_file()
    }
    target_manifest_for_media = load_album_manifest(target_album)
    isolated_missing = [
        str(relative)
        for relative in target_manifest_for_media.get("videos") or []
        if not (target_album / str(relative)).is_file()
    ]
    if isolated_missing:
        problems.append(f"isolated_media_missing:{len(isolated_missing)}")

    video_set = str(needed(config, "qa.video_set"))
    target = target_qa_dir / f"{video_set}.jsonl"
    if target.exists() and read_jsonl(target) != video_rows:
        raise ToolError(f"派生的视频 QA 集合已存在且内容不同: {target}")
    write_jsonl(target, video_rows)
    target_manifest = read_json(target_manifest_path)
    entry = {
        "count": len(video_rows),
        "schema_version": "typed-v1",
        "evaluation_version": (
            (target_manifest.get("qa_set_versions") or {})
            .get(str(needed(config, "qa.full_set")), {})
            .get("evaluation_version")
            or "evaluation-frozen"
        ),
        "qa_sha256": sha256_file(target),
        "derived_from": str(needed(config, "qa.full_set")),
        "derivation": "video_rows_only_v1",
        "source_sha256": sha256_file(full_path),
    }
    target_manifest.setdefault("qa_sets", {})[video_set] = f"qa/{video_set}.jsonl"
    target_manifest.setdefault("qa_set_versions", {})[video_set] = entry
    write_json(target_manifest_path, target_manifest)
    source_hashes_after = {
        str(path): sha256_file(Path(path)) for path in source_hashes_before
    }
    if source_hashes_after != source_hashes_before:
        problems.append("source_qa_changed_during_derivation")
    media_hashes_after = {
        str(path): sha256_file(Path(path)) for path in source_media_hashes
    }
    if media_hashes_after != source_media_hashes:
        problems.append("source_media_changed_during_derivation")
    report = {
        "generated_at": now_iso(),
        "album_id": album_id,
        "target_album": str(target_album),
        "video_set": video_set,
        "path": str(target),
        "count": len(video_rows),
        "sha256": entry["qa_sha256"],
        "source_full_sha256": entry["source_sha256"],
        "image_video_overlap": len(image_ids & video_ids),
        "union_equals_full": (image_ids | video_ids) == set(by_id),
        "missing_media": missing_media,
        "isolated_media_missing": isolated_missing,
        "source_hashes": source_hashes_before,
        "source_media_hashes": source_media_hashes,
        "source_unchanged": source_hashes_after == source_hashes_before
        and media_hashes_after == source_media_hashes,
        "problems": problems,
        "ok": not problems,
    }
    write_json(out / "qa-registration.json", report)
    return report


# ---- freeze-images ---------------------------------------------------------


def freeze_images(config: dict[str, Any], out: Path) -> dict[str, Any]:
    data_dir = config_path(config, "candidate.data_dir")
    scope = str(config["scope_id"])
    with readonly_database(data_dir) as connection:
        authority = image_authority(connection, scope)
        migrations = [
            str(row[0])
            for row in connection.execute(
                "SELECT version FROM schema_migrations ORDER BY version"
            ).fetchall()
        ] if table_exists(connection, "schema_migrations") else []
        scope_row = (
            query(connection, "SELECT id, name FROM memory_spaces WHERE id=?", (scope,))
            if table_exists(connection, "memory_spaces")
            else []
        )
    expected = int(dig(config, "source.expected_images") or 0)
    problems: list[str] = []
    if scope_row == []:
        problems.append("scope_missing")
    if expected and authority["counts"]["image_assets"] != expected:
        problems.append(
            f"image_authority_count:{authority['counts']['image_assets']}!={expected}"
        )
    payload = {
        "generated_at": now_iso(),
        "database": str(data_dir / "sentrix.db"),
        "migrations": migrations,
        "scope": scope_row[0] if scope_row else None,
        **authority,
        "problems": problems,
        "ok": not problems,
    }
    path = out / "image-authority.json"
    write_json(path, payload)
    (out / "image-authority.sha256").write_text(sha256_file(path) + "\n", encoding="utf-8")
    return {
        "ok": not problems,
        "path": str(path),
        "sha256": sha256_file(path),
        "counts": payload["counts"],
        "problems": problems,
    }


# ---- freeze-memory ---------------------------------------------------------


def _asset_map(connection: Any, ids: set[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    ordered = sorted(ids)
    for start in range(0, len(ordered), 500):
        chunk = ordered[start : start + 500]
        placeholders = ",".join("?" for _ in chunk)
        rows = query(
            connection,
            f"SELECT id, scope_id, path, status, media_type FROM assets WHERE id IN ({placeholders})",
            chunk,
        )
        for row in rows:
            result[str(row["id"])] = row
    return result


def _fixed_queries(config: dict[str, Any]) -> list[dict[str, Any]]:
    scope = str(config["scope_id"])
    return [
        {
            "query_id": "scope-assets",
            "kind": "metadata",
            "scope_id": scope,
            "contains_ground_truth": False,
        },
        {
            "query_id": "image-event-members", "kind": "metadata", "scope_id": scope,
            "field_types": ["event_summary", "image"], "contains_ground_truth": False,
        },
        {
            "query_id": "video-root-native", "kind": "native_read", "scope_id": scope,
            "record_selector": {"record_id": "video_id"}, "contains_ground_truth": False,
        },
        {
            "query_id": "video-group-native", "kind": "native_read", "scope_id": scope,
            "record_selector": {"record_id_suffix": ":group:"}, "contains_ground_truth": False,
        },
        {
            "query_id": "video-segments", "kind": "native_read", "scope_id": scope,
            "payload_selector": ["segments"], "contains_ground_truth": False,
        },
        {
            "query_id": "memory-source-search", "kind": "index_count", "scope_id": scope,
            "field_types": ["image", "video", "video_group", "video_segment", "ocr", "transcript"],
            "contains_ground_truth": False,
        },
    ]


def freeze_memory(config: dict[str, Any], out: Path) -> dict[str, Any]:
    data_dir = config_path(config, "candidate.data_dir")
    scope = str(config["scope_id"])
    problems: list[str] = []
    with readonly_database(data_dir) as connection:
        asset_columns = columns(connection, "assets")
        parent_clause = " AND a.parent_asset_id IS NULL" if "parent_asset_id" in asset_columns else ""
        videos = query(
            connection,
            "SELECT a.id, a.file_name, a.path, a.status, a.content_sha256, a.metadata_json"
            " FROM assets a WHERE a.scope_id=? AND a.media_type='video'"
            + parent_clause
            + " ORDER BY a.id",
            (scope,),
        )
        records, parse_errors = native_records(connection, scope)
        generations = scope_generations(connection, scope)
        source_search = (
            query(
                connection,
                "SELECT field_type, COUNT(*) AS n FROM memory_source_search"
                " WHERE scope_id=? GROUP BY field_type ORDER BY field_type",
                (scope,),
            )
            if table_exists(connection, "memory_source_search")
            else []
        )
        event_scenes = (
            query(
                connection,
                "SELECT count(*) AS n FROM events WHERE scope_id=? AND source_type='video_scene'",
                (scope,),
            )[0]["n"]
            if "source_type" in columns(connection, "events")
            else 0
        )
        frame_ids = {
            str(frame.get("frame_id"))
            for record in records
            if record["record_kind"] == "group" and isinstance(record["payload"], dict)
            for frame in record["payload"].get("frames") or []
            if isinstance(frame, dict) and frame.get("frame_id")
        }
        frame_assets = _asset_map(connection, frame_ids) if frame_ids else {}
    problems.extend(f"native_payload_parse:{item['video_id']}:{item['record_id']}" for item in parse_errors)
    expected_videos = int(dig(config, "source.expected_videos") or 0)
    if expected_videos and len(videos) != expected_videos:
        problems.append(f"video_asset_count:{len(videos)}!={expected_videos}")
    by_video: dict[str, dict[str, Any]] = {str(video["id"]): {"root": None, "groups": []} for video in videos}
    for record in records:
        bucket = by_video.setdefault(record["video_id"], {"root": None, "groups": []})
        if record["record_kind"] == "root":
            bucket["root"] = record
        elif record["record_kind"] == "group":
            bucket["groups"].append(record)
    index_videos: list[dict[str, Any]] = []
    missing: dict[str, list[str]] = {}
    for video in videos:
        video_id = str(video["id"])
        bucket = by_video[video_id]
        issues: list[str] = []
        root = bucket["root"]
        payload = root["payload"] if root else None
        if root is None:
            issues.append("no_root_record")
        if not bucket["groups"]:
            issues.append("no_group_records")
        groups = (payload or {}).get("groups") or []
        if payload is not None and not groups:
            issues.append("root_has_no_groups")
        group_ids = {str(item.get("group_id")) for item in groups if isinstance(item, dict)}
        record_ids = {record["record_id"] for record in bucket["groups"]}
        if group_ids - record_ids:
            issues.append(f"root_group_without_record:{len(group_ids - record_ids)}")
        frames: list[dict[str, Any]] = []
        segments: list[dict[str, Any]] = []
        for group in groups:
            if not isinstance(group, dict):
                continue
            if str(group.get("status")) != "complete":
                issues.append(f"group_not_complete:{group.get('group_id')}")
            for frame in group.get("frames") or []:
                if not isinstance(frame, dict):
                    continue
                frame_id = str(frame.get("frame_id") or "")
                asset = frame_assets.get(frame_id)
                frames.append(
                    {
                        "frame_id": frame_id,
                        "asset_id": frame_id if asset else None,
                        "native_path": frame.get("frame_path"),
                        "asset_path": asset.get("path") if asset else None,
                        "timestamp_sec": frame.get("timestamp_sec"),
                    }
                )
                if asset is None:
                    issues.append(f"frame_asset_missing:{frame_id}")
                elif str(asset.get("scope_id")) != scope:
                    issues.append(f"frame_scope_mismatch:{frame_id}")
        for segment in (payload or {}).get("segments") or []:
            if isinstance(segment, dict):
                segments.append(
                    {
                        "segment_id": segment.get("segment_id"),
                        "start_sec": segment.get("start_sec"),
                        "end_sec": segment.get("end_sec"),
                        "video_start_sec": segment.get("video_start_sec"),
                        "video_end_sec": segment.get("video_end_sec"),
                        "source_start_sec": segment.get("source_start_sec"),
                    }
                )
        if (payload or {}).get("status") not in {None, "complete"}:
            issues.append(f"memory_status:{(payload or {}).get('status')}")
        audio_status = (payload or {}).get("audio_status")
        if not (payload or {}).get("audio_track") and not segments:
            if audio_status in {"no_audio", "disabled"}:
                pass
            elif audio_status == "failed":
                issues.append("audio_failed")
            elif audio_status in {None, "", "unknown"}:
                issues.append("audio_status_unknown")
            else:
                issues.append(f"audio_{audio_status}_without_track")
        if issues:
            missing[video_id] = sorted(set(issues))
        index_videos.append(
            {
                "video_id": video_id,
                "file_name": video["file_name"],
                "content_sha256": video["content_sha256"],
                "asset_status": video["status"],
                "root_record_id": root["record_id"] if root else None,
                "root_payload_sha256": root["payload_sha256"] if root else None,
                "group_record_ids": [record["record_id"] for record in bucket["groups"]],
                "frames": frames,
                "segments": segments,
                "record_count": 1 + len(bucket["groups"]) if root else len(bucket["groups"]),
            }
        )
    runtime = _runtime_probe(config)
    identity, identity_problems = _resolve_identity(config, runtime, strict=True)
    problems.extend(identity_problems)
    fixed = {
        "generated_at": now_iso(),
        "version": 1,
        "scope_id": scope,
        "contains_ground_truth": False,
        "queries": _fixed_queries(config),
        "native_index": {
            "video_count": len(index_videos),
            "record_ids_sha256": canonical_sha(
                sorted((item["video_id"], tuple(item["group_record_ids"])) for item in index_videos)
            ),
        },
    }
    write_json(out / "fixed_queries.json", fixed)
    (out / "fixed_queries.sha256").write_text(
        sha256_file(out / "fixed_queries.json") + "\n", encoding="utf-8"
    )
    native_index = {
        "generated_at": now_iso(),
        "scope_id": scope,
        "videos": index_videos,
        "missing": missing,
    }
    write_json(out / "native-memory-index.json", native_index)
    report = {
        "generated_at": now_iso(),
        "schema_version": MEMORY_FREEZE_SCHEMA,
        "scope_id": scope,
        "database": str(data_dir / "sentrix.db"),
        "generations": generations,
        "counts": {
            "videos": len(videos),
            "native_records": len(records),
            "root_records": sum(1 for item in records if item["record_kind"] == "root"),
            "group_records": sum(1 for item in records if item["record_kind"] == "group"),
            "video_scene_events": int(event_scenes),
            "memory_source_search": {str(row["field_type"]): int(row["n"]) for row in source_search},
        },
        "native_index": {
            "path": str(out / "native-memory-index.json"),
            "record_ids_sha256": fixed["native_index"]["record_ids_sha256"],
        },
        "fixed_queries": {
            "path": str(out / "fixed_queries.json"),
            "sha256": sha256_file(out / "fixed_queries.json"),
            "contains_ground_truth": False,
        },
        "identity": identity,
        "missing": missing,
        "payload_parse_errors": parse_errors,
        "problems": problems,
        "ok": not problems,
    }
    write_json(out / "memory_freeze.json", report)
    return {
        "ok": not problems,
        "counts": report["counts"],
        "missing": len(missing),
        "identity": identity,
        "problems": problems,
    }


# ---- make-run-specs --------------------------------------------------------


def _baseline_runs(config: dict[str, Any]) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for spec in dig(config, "evaluation.baseline_runs") or []:
        run_dir_raw = spec.get("run_dir")
        item: dict[str, Any] = {
            "role": spec.get("role"),
            "qa_set": spec.get("qa_set"),
            "run_dir": str(run_dir_raw) if run_dir_raw else None,
            "available": False,
        }
        if not run_dir_raw:
            item["error"] = "run_dir_missing"
            items.append(item)
            continue
        run_dir = Path(str(run_dir_raw))
        run_path = run_dir / "run.json"
        if run_path.is_file():
            try:
                run = read_json(run_path)
            except ToolError as error:
                item["error"] = str(error)
            else:
                item.update(
                    {
                        "run_id": run.get("run_id"),
                        "status": run.get("status"),
                        "mode": run.get("mode"),
                        "existing_scope_id": run.get("existing_scope_id"),
                        "build_revision": run.get("build_revision"),
                        "qa_set_run": run.get("qa_set"),
                        "qa_count": run.get("qa_count"),
                        "model_identity": run.get("model_identity"),
                        "scoring": run.get("scoring_summary"),
                    }
                )
                item["available"] = run.get("status") == "completed" and run.get("mode") == "reuse"
                if spec.get("qa_set") and run.get("qa_set") != spec.get("qa_set"):
                    item["available"] = False
                    item["error"] = "qa_set_mismatch"
        else:
            item["error"] = "run.json_missing"
        items.append(item)
    return {"runs": items, "available": [item for item in items if item["available"]]}


def make_run_specs(config: dict[str, Any], out: Path) -> dict[str, Any]:
    runtime = _runtime_probe(config)
    identity, problems = _resolve_identity(config, runtime, strict=True)
    album_id = str(needed(config, "qa.album_id"))
    full_set = str(needed(config, "qa.full_set"))
    scope = str(config["scope_id"])
    agent = identity["agent"]
    judge = identity["judge"]
    tool_budget = agent.get("tool_budget") or {}
    allowed_budget = {
        "deployment_profile",
        "agent_wall_time_s",
        "chat_timeout_s",
        "vlm_timeout_s",
        "face_providers",
        "retinaface_providers",
        "agent_max_steps",
        "agent_max_tool_calls",
        "reasoning_max_model_calls",
        "reasoning_max_tool_calls",
        "reasoning_max_search_calls",
        "reasoning_max_other_tool_calls",
        "vlm_generation_profile",
        "vlm_exact_output_budget",
        "vlm_context_tokens",
    }
    unknown = set(tool_budget) - allowed_budget
    if unknown:
        problems.append(f"tool_budget_unknown_keys:{sorted(unknown)}")
    scoring_configs = {
        "atm_qs_v1": {
            "atm_input_version": judge["atm_input_version"],
            "use_gt_images": bool(judge["use_gt_images"]),
            "use_gt_metadata": bool(judge["use_gt_metadata"]),
        }
    }
    body: dict[str, Any] = {
        "mode": "reuse",
        "existing_scope_id": scope,
        "album_id": album_id,
        "qa_set": full_set,
        "models": [agent["model_profile"]],
        "endpoint_model": agent["endpoint_model"],
        "model_base_url": agent["base_url"],
        "sentrix_url": str(needed(config, "candidate.api_url")).rstrip("/"),
        "switch_model": False,
        "reasoning": bool(agent["reasoning"]),
        "graph_enabled": bool(agent["graph_enabled"]),
        "qa_concurrency": int(
            dig(config, "evaluation.qa_concurrency", dig(config, "build.video_concurrency", 1)) or 1
        ),
        "scoring_profiles": ["atm_qs_v1"],
        "scoring_configs": scoring_configs,
        "judge_provider_id": judge["provider_id"],
        "judge_model": judge["model"],
        "judge_url": judge["url"],
        "product_settings": tool_budget,
    }
    if agent.get("turn_timeout"):
        body["turn_timeout"] = int(agent["turn_timeout"])
    candidate_counts = (runtime.get("asset_counts") or {}).get("counts") or {}
    if int(candidate_counts.get("video", 0) or 0) != int(dig(config, "source.expected_videos") or 0):
        problems.append("candidate_video_count_mismatch_before_run")
    manifest = runtime.get("photobench_manifest") or {}
    sets = manifest.get("qa_sets") or {}
    for set_name in (full_set, str(needed(config, "qa.image_set")), str(needed(config, "qa.video_set"))):
        if manifest and set_name not in sets:
            problems.append(f"run_spec_qa_set_missing:{set_name}")

    baselines = _baseline_runs(config)
    warnings = [] if baselines["available"] else ["no_valid_baseline_run"]
    prompt_hashes: dict[str, str] = {}
    try:
        repository = Path(__file__).resolve().parents[2]
        for relative in ("apps/photobench/src", "apps/api/src"):
            value = str(repository / relative)
            if value not in sys.path:
                sys.path.insert(0, value)
        from photobench.domain.evaluation.profiles import PROMPTS, RULE_VERSION  # type: ignore

        prompt_hashes = {
            f"{profile}:{purpose}": canonical_sha(prompt)
            for profile, prompts in PROMPTS.items()
            for purpose, prompt in prompts.items()
        }
        rule_version = RULE_VERSION
    except Exception:  # noqa: BLE001 - prompt identity is evidence, not a runtime dependency
        rule_version = None
    if not prompt_hashes:
        problems.append("judge_prompt_identity_unavailable")
    judge_freeze = {
        "identity": judge,
        "rule_version": rule_version,
        "prompt_sha256": prompt_hashes,
        "scoring_configs": scoring_configs,
        "contains_api_key": False,
        "baseline_runs": baselines,
    }
    run_body_path = out / "run-final-631.json"
    write_json(run_body_path, body)
    write_json(out / "judge-freeze.json", judge_freeze)
    specs = {
        "generated_at": now_iso(),
        "scope_id": scope,
        "album_id": album_id,
        "qa_set": full_set,
        "request_path": str(run_body_path),
        "request_sha256": sha256_file(run_body_path),
        "request": body,
        "judge": judge_freeze,
        "baselines": baselines,
        "warnings": warnings,
        "problems": problems,
        "ok": not problems,
    }
    write_json(out / "run-specs.json", specs)
    write_json(
        out / "baseline-comparison.json",
        {
            "generated_at": now_iso(),
            "qa_sets": {
                "full": full_set,
                "image": needed(config, "qa.image_set"),
                "video": needed(config, "qa.video_set"),
            },
            "expected": dig(config, "qa.expected"),
            "bootstrap": dig(config, "evaluation.bootstrap"),
            "cluster_key": dig(config, "evaluation.cluster_key"),
            "image_non_inferiority_margin": dig(config, "evaluation.image_non_inferiority_margin"),
            "baselines": baselines,
            "comparisons": [
                {
                    "id": "video-vs-baseline",
                    "qa_set": needed(config, "qa.video_set"),
                    "profile": "atm_qs_v1",
                    "requires_baseline_role": "video",
                    "available": any(item.get("role") == "video" for item in baselines["available"]),
                },
                {
                    "id": "image-vs-frozen",
                    "qa_set": needed(config, "qa.image_set"),
                    "profile": "atm_qs_v1",
                    "requires_baseline_role": "image",
                    "available": any(item.get("role") == "image" for item in baselines["available"]),
                },
            ],
        },
    )
    return {
        "ok": not problems,
        "request": str(run_body_path),
        "sha256": specs["request_sha256"],
        "problems": problems,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        default="inspect",
        choices=["inspect", "prepare-qa", "freeze-images", "freeze-memory", "make-run-specs"],
    )
    parser.add_argument("--config", required=True, help="matrix.resolved.json")
    parser.add_argument("--out", required=True, help="输出目录")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        config = load_config(Path(args.config))
        if args.phase == "inspect":
            report = inspect(config, out)
        elif args.phase == "prepare-qa":
            report = prepare_qa(config, out)
        elif args.phase == "freeze-images":
            report = freeze_images(config, out)
        elif args.phase == "freeze-memory":
            report = freeze_memory(config, out)
        else:
            report = make_run_specs(config, out)
    except ToolError as error:
        print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str)[:6000])
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
