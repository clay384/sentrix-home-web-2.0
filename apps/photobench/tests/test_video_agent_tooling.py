"""P8 offline tooling contracts: pure derivation, read-only inventory and native export."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
BENCH = ROOT / "scripts/benchmarks"
sys.path.insert(0, str(BENCH))

import video_agent_eval_common as common  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "prepare_video_agent_eval", BENCH / "prepare_video_agent_eval.py"
)
assert spec and spec.loader
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)

spec = importlib.util.spec_from_file_location(
    "run_atm_video_incremental", BENCH / "run_atm_video_incremental.py"
)
assert spec and spec.loader
incremental = importlib.util.module_from_spec(spec)
spec.loader.exec_module(incremental)

spec = importlib.util.spec_from_file_location(
    "inventory_video_memory", ROOT / "scripts/inventory_video_memory.py"
)
assert spec and spec.loader
inventory_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory_module)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _config(tmp_path: Path, *, videos: int, images: int) -> dict[str, Any]:
    return {
        "schema_version": common.SCHEMA_VERSION,
        "scope_id": "scope-test",
        "source": {
            "repository": str(tmp_path),
            "image_data": str(tmp_path / "image-data"),
            "album_dir": str(tmp_path / "album"),
            "expected_images": images,
            "expected_videos": videos,
        },
        "candidate": {
            "api_url": "http://127.0.0.1:8295",
            "data_dir": str(tmp_path / "candidate/data"),
            "photobench_api_url": "http://127.0.0.1:8775/api/v1",
            "dataset_root": str(tmp_path / "isolation/datasets"),
            "video_import_dir": str(tmp_path / "album/videos"),
        },
        "qa": {
            "album_id": "atm-bench-media",
            "full_set": "full",
            "image_set": "images",
            "video_set": "videos",
            "expected": {"full": videos + images, "image": images, "video": videos},
        },
        "build": {
            "pilot_size": 2,
            "manual_review_size": 4,
            "video_concurrency": 1,
            "seed": 7,
            "probe_videos": False,
            "finalize_scope": "affected-videos-only",
        },
        "evaluation": {
            "scoring_profiles": ["atm_qs_v1"],
            "atm_input_version": "native_v2",
            "bootstrap": 100,
            "cluster_key": "source_qa_id",
            "image_non_inferiority_margin": -0.02,
            "qa_concurrency": 1,
            "baseline_runs": [{"role": "video", "qa_set": "videos", "run_dir": None}],
        },
        "identity": {
            "product_build": {"revision": "test-revision", "dirty_sha256": "test-dirty"},
            "vlm": {"provider": "doubao", "model": "doubao-seed-2.1-lite"},
            "agent": {
                "model_profile": "big_model",
                "endpoint_model": "doubao-seed-2.1-lite",
                "base_url": "http://127.0.0.1:8100/v1",
                "reasoning": True,
                "graph_enabled": True,
                "tool_budget": {"reasoning_max_model_calls": 3},
            },
            "asr": {"backend": "qwen_asr", "model": "Qwen3-ASR", "required_for_speech": True},
            "embedding": {"backend": "wemm", "signature": "wemm-test"},
            "judge": {
                "provider_id": "judge-provider",
                "model": "judge-model",
                "url": "http://127.0.0.1:9000",
            },
            "code": {},
        },
        "baselines": {},
    }


def _qa_row(qa_id: str, media_type: str, media_id: str) -> dict[str, Any]:
    return {
        "qa_id": qa_id,
        "source_qa_id": qa_id,
        "question": "q",
        "answer": "a",
        "retrieval_media_refs": [{"media_type": media_type, "media_id": media_id}],
        "answer_evidence_media_refs": [{"media_type": media_type, "media_id": media_id}],
        "evaluation": {"version": "typed-v1", "scorer": "atm_open"},
    }


def _write_album(tmp_path: Path, videos: int, images: int) -> Path:
    album = tmp_path / "album"
    (album / "videos").mkdir(parents=True)
    (album / "photos").mkdir(parents=True)
    (album / "qa").mkdir(parents=True)
    video_rel: list[str] = []
    for index in range(videos):
        path = album / "videos" / f"v{index}.mp4"
        path.write_bytes(f"video-{index}".encode())
        video_rel.append(f"videos/{path.name}")
    photo_rel: list[str] = []
    for index in range(images):
        path = album / "photos" / f"p{index}.jpg"
        path.write_bytes(f"photo-{index}".encode())
        photo_rel.append(f"photos/{path.name}")
    rows = [_qa_row(f"img-{index}", "image", f"p{index}.jpg") for index in range(images)]
    rows += [_qa_row(f"vid-{index}", "video", f"v{index}") for index in range(videos)]
    (album / "qa/full.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (album / "qa/images.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows if row["qa_id"].startswith("img-"))
    )
    (album / "manifest.json").write_text(
        json.dumps(
            {
                "album_id": "atm-bench-media",
                "photos": photo_rel,
                "videos": video_rel,
                "qa_sets": {"full": "qa/full.jsonl", "images": "qa/images.jsonl"},
                "qa_set_versions": {"full": {"evaluation_version": "typed-v1"}},
            }
        )
    )
    return album


def _write_image_freeze(config: dict[str, Any]) -> Path:
    data_dir = Path(config["candidate"]["data_dir"])
    with common.readonly_database(data_dir) as connection:
        authority = common.image_authority(connection, config["scope_id"])
    path = Path(config["baselines"]["image_freeze"])
    common.write_json(path, authority)
    return path


def _create_database(tmp_path: Path, *, videos: int, images: int) -> Path:
    data_dir = tmp_path / "candidate/data"
    (data_dir / "media").mkdir(parents=True)
    db_path = data_dir / "sentrix.db"
    with sqlite3.connect(db_path) as db:
        db.executescript(
            """
            CREATE TABLE assets(
                id TEXT PRIMARY KEY, scope_id TEXT, file_name TEXT, media_type TEXT,
                path TEXT, status TEXT, content_sha256 TEXT, captured_at TEXT,
                size_bytes INTEGER, parent_asset_id TEXT, derived_kind TEXT,
                metadata_json TEXT
            );
            CREATE TABLE observations(
                id TEXT PRIMARY KEY, scope_id TEXT, asset_id TEXT, revision INTEGER,
                source_type TEXT, caption TEXT, ocr_text TEXT, detail_json TEXT
            );
            CREATE TABLE events(
                id TEXT PRIMARY KEY, scope_id TEXT, title TEXT, event_type TEXT,
                time_start TEXT, time_end TEXT, place TEXT, activity TEXT, summary TEXT,
                status TEXT, revision INTEGER, source_type TEXT, source_asset_id TEXT,
                source_scene_index INTEGER, source_start_sec REAL, source_end_sec REAL
            );
            CREATE TABLE event_observations(
                event_id TEXT, observation_id TEXT, created_at TEXT
            );
            CREATE TABLE event_documents(
                id TEXT PRIMARY KEY, scope_id TEXT, event_id TEXT, revision INTEGER,
                status TEXT, input_hash TEXT, summary TEXT
            );
            CREATE TABLE face_instances(
                id TEXT PRIMARY KEY, asset_id TEXT, cluster_id TEXT, identity_state TEXT
            );
            CREATE TABLE asset_places(scope_id TEXT, asset_id TEXT, precision TEXT, source TEXT);
            CREATE TABLE memory_vectors(
                id TEXT PRIMARY KEY, scope_id TEXT, source_type TEXT, source_id TEXT,
                model_name TEXT, dimension INTEGER, vector_json TEXT
            );
            CREATE TABLE memory_scope_state(
                scope_id TEXT PRIMARY KEY, content_generation INTEGER,
                index_generation_json TEXT, updated_at TEXT
            );
            CREATE TABLE memory_spaces(id TEXT PRIMARY KEY, name TEXT);
            CREATE TABLE video_memory_records(
                video_id TEXT, record_id TEXT, payload TEXT, PRIMARY KEY(video_id, record_id)
            );
            CREATE TABLE video_jobs(
                job_id TEXT PRIMARY KEY, asset_id TEXT, status TEXT, current_stage TEXT,
                overall_progress REAL, retry_count INTEGER, error_code TEXT,
                error_message TEXT, pipeline_version TEXT
            );
            CREATE TABLE schema_migrations(version TEXT);
            """
        )
        db.execute("INSERT INTO memory_spaces VALUES ('scope-test', 'test')")
        db.execute(
            "INSERT INTO memory_scope_state VALUES ('scope-test', 3, '{\"memory_source_search\": 2}', 'now')"
        )
        db.execute("INSERT INTO schema_migrations VALUES ('0045')")
        for index in range(images):
            image_id = f"image-{index}"
            path = data_dir / "media" / f"{image_id}.jpg"
            path.write_bytes(f"photo-{index}".encode())
            db.execute(
                "INSERT INTO assets VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    image_id, "scope-test", path.name, "image", str(path), "processed",
                    _sha(path), "2026-01-01T00:00:00Z", path.stat().st_size, None, None, "{}",
                ),
            )
        db.execute(
            "INSERT INTO observations VALUES ('obs-0','scope-test','image-0',1,'image','cap','ocr','{}')"
        )
        db.execute(
            "INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "event-0", "scope-test", "t", "e", "2026-01-01", "2026-01-02", "p",
                "a", "s", "active", 1, None, None, None, None, None,
            ),
        )
        db.execute("INSERT INTO event_observations VALUES ('event-0','obs-0','now')")
        for index in range(videos):
            video_id = f"video-{index}"
            video_path = data_dir / "media" / f"{video_id}.mp4"
            video_path.write_bytes(f"video-{index}".encode())
            db.execute(
                "INSERT INTO assets VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    video_id, "scope-test", video_path.name, "video", str(video_path), "processed",
                    _sha(video_path), "2026-01-01T00:00:00Z", video_path.stat().st_size, None, None,
                    "{\"video_metadata\": {\"duration_sec\": 10.0, \"audio_stream_index\": 0}}",
                ),
            )
            frame_id = f"frame-{index}"
            frame_path = data_dir / "media" / f"{frame_id}.jpg"
            frame_path.write_bytes(f"frame-{index}".encode())
            db.execute(
                "INSERT INTO assets VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    frame_id, "scope-test", frame_path.name, "image", str(frame_path), "processed",
                    _sha(frame_path), "2026-01-01T00:00:00Z", frame_path.stat().st_size, video_id,
                    "video_keyframe", "{}",
                ),
            )
            group_id = f"{video_id}:group:1"
            group = {
                "group_id": group_id,
                "group_index": 1,
                "status": "complete",
                "first_frame_sec": 0.0,
                "last_frame_sec": 0.0,
                "frames": [
                    {
                        "frame_id": frame_id,
                        "video_id": video_id,
                        "frame_path": str(frame_path),
                        "timestamp_sec": 0.0,
                    }
                ],
            }
            root = {
                "id": video_id,
                "type": "video",
                "source_file": video_path.name,
                "duration": 10.0,
                "status": "complete",
                "audio_status": "complete",
                "groups": [group],
                "audio_track": {"audio_path": str(video_path), "source_start_sec": 0.0},
                "segments": [
                    {
                        "segment_id": f"{video_id}:audio:0:segment:1",
                        "start_sec": 0.0,
                        "end_sec": 1.0,
                        "video_start_sec": 0.0,
                        "video_end_sec": 1.0,
                    }
                ],
                "source_group_ids": [group_id],
                "source_segment_ids": [f"{video_id}:audio:0:segment:1"],
            }
            db.execute(
                "INSERT INTO video_memory_records VALUES (?,?,?)",
                (video_id, video_id, json.dumps(root)),
            )
            db.execute(
                "INSERT INTO video_memory_records VALUES (?,?,?)",
                (video_id, group_id, json.dumps(group)),
            )
            db.execute(
                "INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    f"{video_id}:scene:0", "scope-test", "scene", "video_scene", None, None,
                    "", "", "", "active", 1, "video_scene", video_id, 0, 0.0, 1.0,
                ),
            )
            db.execute(
                "INSERT INTO video_jobs VALUES (?,?,?,?,?,?,?,?,?)",
                (f"job-{index}", video_id, "COMPLETED", "DONE", 1.0, 0, None, None, "video-v2"),
            )
    return data_dir


def test_config_rejects_secret_and_requires_blocks(tmp_path):
    config = _config(tmp_path, videos=1, images=1)
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps(config))
    assert common.load_config(path)["scope_id"] == "scope-test"
    config["identity"]["judge_api_key"] = "hidden"
    path.write_text(json.dumps(config))
    with pytest.raises(common.ToolError, match="密钥"):
        common.load_config(path)
    config = _config(tmp_path, videos=1, images=1)
    config.pop("evaluation")
    path.write_text(json.dumps(config))
    with pytest.raises(common.ToolError, match="evaluation"):
        common.load_config(path)


def test_prepare_qa_derives_only_video_rows_without_touching_source(tmp_path):
    album = _write_album(tmp_path, videos=2, images=2)
    (tmp_path / "image-data").mkdir()
    (tmp_path / "candidate/data").mkdir(parents=True)
    (tmp_path / "candidate/data/sentrix.db").write_bytes(b"")
    (tmp_path / "isolation/datasets").mkdir(parents=True)
    config = _config(tmp_path, videos=2, images=2)
    config["identity"]["product_build"] = {"revision": None, "dirty_sha256": None}
    config["qa"]["full_path"] = str(album / "qa/full.jsonl")
    config["qa"]["image_path"] = str(album / "qa/images.jsonl")
    config["qa"]["video_path"] = str(tmp_path / "isolation/datasets/atm-bench-media/qa/videos.jsonl")
    isolated = tmp_path / "isolation/datasets/atm-bench-media"
    (isolated / "videos").mkdir(parents=True)
    for index in range(2):
        (isolated / "videos" / f"v{index}.mp4").write_bytes(f"video-{index}".encode())
    full_before = (album / "qa/full.jsonl").read_bytes()
    manifest_before = (album / "manifest.json").read_bytes()
    report = prepare.prepare_qa(config, tmp_path / "artifacts/qa")
    assert report["ok"] is True, report["problems"]
    assert report["count"] == 2
    assert report["image_video_overlap"] == 0
    assert report["union_equals_full"] is True
    derived_path = tmp_path / "isolation/datasets/atm-bench-media/qa/videos.jsonl"
    derived = json.loads(derived_path.read_text().splitlines()[0])
    assert derived["qa_id"] == "vid-0"
    assert (album / "qa/full.jsonl").read_bytes() == full_before
    assert (album / "manifest.json").read_bytes() == manifest_before


def test_plan_and_inventory_are_read_only_and_export_native(tmp_path):
    album = _write_album(tmp_path, videos=4, images=2)
    config = _config(tmp_path, videos=4, images=2)
    data_dir = _create_database(tmp_path, videos=4, images=2)
    config["baselines"]["video_manifest"] = str(tmp_path / "build/video-manifest.json")
    config["baselines"]["pilot"] = str(tmp_path / "build/pilot-12.json")
    config["baselines"]["image_freeze"] = str(tmp_path / "artifacts/P0/image-authority.json")
    before = common.sha256_file(data_dir / "sentrix.db")
    plan = incremental.plan(config, tmp_path / "build")
    assert plan["ok"] is True
    assert plan["count"] == 4
    assert plan["pilot_count"] == 2
    assert common.sha256_file(data_dir / "sentrix.db") == before
    _write_image_freeze(config)
    inventory = inventory_module.inventory(config, tmp_path / "artifacts/inventory", "full")
    assert inventory["ok"] is True
    assert inventory["counts"]["native_records"] == 8
    assert inventory["missing"] == 0
    report = json.loads((tmp_path / "artifacts/inventory/memory-inventory.json").read_text())
    assert report["image_preservation"]["ok"] is True
    export = inventory_module.inventory(config, tmp_path / "artifacts/export", "export-native")
    assert export["ok"] is True
    lines = (tmp_path / "artifacts/export/native-video-memory.jsonl").read_text().splitlines()
    assert len(lines) == 8
    mapping = json.loads((tmp_path / "artifacts/export/source-mapping.json").read_text())
    assert len(mapping["videos"]) == 4
    assert common.sha256_file(data_dir / "sentrix.db") == before


def test_pilot_selection_is_deterministic_and_covers_probe_strata():
    entries = [
        {
            "video_id": f"v{index}",
            "file_name": f"v{index}.mp4",
            "relative_path": f"videos/v{index}.mp4",
            "size_bytes": 1000 + index,
            "sha256": str(index),
        }
        for index in range(4)
    ]
    probes = {
        "v0": {"has_audio": True, "width": 1920, "height": 1080, "duration_sec": 10.0},
        "v1": {"has_audio": False, "width": 1080, "height": 1920, "duration_sec": 20.0},
        "v2": {"has_audio": True, "width": 1080, "height": 1080, "duration_sec": 30.0},
        "v3": {"has_audio": False, "width": 1920, "height": 1080, "duration_sec": 40.0},
    }
    first = common.select_pilot(entries, seed=7, size=3, probe=True, probe_results=probes)
    second = common.select_pilot(entries, seed=7, size=3, probe=True, probe_results=probes)
    assert [item["video_id"] for item in first["selected"]] == [
        item["video_id"] for item in second["selected"]
    ]
    assert len(first["selected"]) == 3
    assert {"audio", "no_audio"} <= set(first["coverage"]["audio"])
    assert first["duration_thresholds"] is not None


def test_register_refuses_non_video_import_directory(tmp_path):
    entries = [
        {"video_id": "v0", "file_name": "v0.mp4"},
        {"video_id": "v1", "file_name": "v1.mp4"},
    ]
    directory = tmp_path / "videos"
    directory.mkdir()
    (directory / "v0.mp4").write_bytes(b"v0")
    (directory / "photo.jpg").write_bytes(b"photo")
    problems = incremental.validate_import_dir(directory, entries)
    assert any(problem.startswith("non_video_media") for problem in problems)
    assert "missing_video:v1.mp4" in problems
    assert incremental._operation_id("scope", "asset", "manifest", 1) == incremental._operation_id(
        "scope", "asset", "manifest", 1
    )
    assert incremental._operation_id("scope", "asset", "manifest", 1) != incremental._operation_id(
        "scope", "asset", "manifest", 2
    )


def test_freeze_memory_and_run_specs_do_not_embed_ground_truth_or_keys(tmp_path, monkeypatch):
    album = _write_album(tmp_path, videos=4, images=2)
    config = _config(tmp_path, videos=4, images=2)
    data_dir = _create_database(tmp_path, videos=4, images=2)
    config["source"]["album_dir"] = str(album)
    config["source"]["repository"] = str(tmp_path)
    fake_runtime = {
        "errors": [],
        "diagnostics": {"status": "ok", "database": "ok", "embeddings": "ok", "build_revision": "svc"},
        "speech": {"available": True, "message": ""},
        "spaces": [{"id": "scope-test"}],
        "asset_counts": {"counts": {"video": 4, "image": 2}},
        "photobench_config": {
            "runtime_config": {
                "model_base_url": "http://127.0.0.1:8100/v1",
                "endpoint_model": "doubao-seed-2.1-lite",
                "embedding": {"mode": "wemm"},
            },
            "cloud_model_profile": {"id": "big_model", "model": "doubao-seed-2.1-lite"},
            "judge_model": "judge-model",
            "judge_url": "http://127.0.0.1:9000",
            "default_judge_provider_id": "judge-provider",
        },
        "photobench_manifests": {"manifests": [{"album_id": "atm-bench-media"}]},
        "photobench_manifest": {
            "qa_sets": {"full": "qa/full.jsonl", "images": "qa/images.jsonl", "videos": "qa/videos.jsonl"}
        },
        "import_jobs": {"items": []},
        "video_jobs": [],
        "build_tasks": {"tasks": []},
    }
    monkeypatch.setattr(prepare, "_runtime_probe", lambda _config: fake_runtime)
    frozen = prepare.freeze_memory(config, tmp_path / "artifacts/qa")
    assert frozen["counts"]["videos"] == 4
    assert frozen["counts"]["native_records"] == 8
    fixed = json.loads((tmp_path / "artifacts/qa/fixed_queries.json").read_text())
    assert fixed["contains_ground_truth"] is False
    assert all(item["contains_ground_truth"] is False for item in fixed["queries"])
    specs = prepare.make_run_specs(config, tmp_path / "artifacts/qa")
    body = json.loads((tmp_path / "artifacts/qa/run-final-631.json").read_text())
    assert body["mode"] == "reuse"
    assert body["existing_scope_id"] == "scope-test"
    assert body["models"] == ["big_model"]
    assert body["scoring_configs"]["atm_qs_v1"]["atm_input_version"] == "native_v2"
    assert "judge_api_key" not in json.dumps(body)
    assert specs["ok"] is True or "no_valid_baseline_run" not in json.dumps(specs["problems"])


def test_inspect_reports_partition_runtime_and_identity_without_model_calls(tmp_path, monkeypatch):
    album = _write_album(tmp_path, videos=2, images=2)
    (tmp_path / "image-data").mkdir()
    (tmp_path / "candidate/data").mkdir(parents=True)
    (tmp_path / "candidate/data/sentrix.db").write_bytes(b"")
    (tmp_path / "isolation/datasets").mkdir(parents=True)
    config = _config(tmp_path, videos=2, images=2)
    config["identity"]["product_build"] = {"revision": None, "dirty_sha256": None}
    config["qa"]["full_path"] = str(album / "qa/full.jsonl")
    config["qa"]["image_path"] = str(album / "qa/images.jsonl")
    video_path = tmp_path / "isolation/datasets/atm-bench-media/qa/videos.jsonl"
    video_path.parent.mkdir(parents=True)
    video_path.write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in map(json.loads, (album / "qa/full.jsonl").read_text().splitlines())
            if row["qa_id"].startswith("vid-")
        )
    )
    config["qa"]["video_path"] = str(video_path)
    monkeypatch.setattr(
        prepare,
        "git_identity",
        lambda _repo: {"repository": str(tmp_path), "revision": "r", "dirty": False, "dirty_sha256": None},
    )
    monkeypatch.setattr(
        prepare,
        "_model_capability",
        lambda _identity: {
            "status": "ok",
            "expected": "doubao-seed-2.1-lite",
            "served_models": ["doubao-seed-2.1-lite"],
        },
    )
    fake_runtime = {
        "errors": [],
        "diagnostics": {"status": "ok", "database": "ok", "embeddings": "ok", "build_revision": "r"},
        "speech": {"available": True, "message": ""},
        "spaces": [{"id": "scope-test"}],
        "asset_counts": {"counts": {"video": 2, "image": 2}},
        "import_jobs": {"items": []},
        "video_jobs": [],
        "build_tasks": {"tasks": []},
        "photobench_manifests": {"manifests": [{"album_id": "atm-bench-media"}]},
        "photobench_manifest": {
            "qa_sets": {"full": "qa/full.jsonl", "images": "qa/images.jsonl", "videos": "qa/videos.jsonl"}
        },
        "photobench_config": {
            "runtime_config": {
                "model_base_url": "http://127.0.0.1:8100/v1",
                "endpoint_model": "doubao-seed-2.1-lite",
                "embedding": {"mode": "wemm"},
            },
            "cloud_model_profile": {"id": "big_model", "model": "doubao-seed-2.1-lite"},
            "judge_model": "judge-model",
            "judge_url": "http://127.0.0.1:9000",
            "default_judge_provider_id": "judge-provider",
        },
    }
    monkeypatch.setattr(prepare, "_runtime_probe", lambda _config: fake_runtime)
    report = prepare.inspect(config, tmp_path / "artifacts/P0")
    assert report["ok"] is True, report["problems"]
    assert report["qa"]["partition"]["union_equals_full"] is True
    assert report["active_jobs"] == []
    assert report["identity"]["asr"]["runtime_available"] is True
    assert report["identity"]["asr"]["spoken_as_doubao"] is False
