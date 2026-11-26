"""P9 offline contracts: 12 smoke cases and read-only ATM comparison.

No service, model or database write is used here. The comparison test reads
temporary run.json files shaped like PhotoBench run state and asserts only the
frozen atm_qs_v1 projections.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
BENCH = ROOT / "scripts/benchmarks"
CASES = ROOT / "evaluation/video-agent/smoke_cases.json"
sys.path.insert(0, str(BENCH))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


smoke = _load_module("run_video_agent_smoke", BENCH / "run_video_agent_smoke.py")
compare = _load_module("compare_image_agent_runs", BENCH / "compare_image_agent_runs.py")


def _payload() -> dict[str, Any]:
    return json.loads(CASES.read_text(encoding="utf-8"))


def test_smoke_cases_are_exactly_twelve_and_audio_is_honest():
    cases = smoke.validate_cases(_payload())
    assert len(cases) == 12
    assert len({case["id"] for case in cases}) == 12
    by_id = {case["id"]: case for case in cases}
    assert set(by_id) == {
        "event_content",
        "visual_detail",
        "video_ocr",
        "speech_transcription",
        "speech_visual_alignment",
        "relative_time",
        "location_mention",
        "unconfirmed_person",
        "multiple_videos",
        "no_audio",
        "partial_availability",
        "original_event_delivery",
    }
    for case_id in ("speech_transcription", "speech_visual_alignment"):
        case = by_id[case_id]
        assert case["fixture_required"] is True
        assert case["dataset_capability"] == "no_audio"
        assert not case["dataset_capability"].startswith("atm_")
    assert by_id["no_audio"]["dataset_capability"] == "no_audio"
    assert by_id["multiple_videos"]["expected_min_distinct_roots"] == 2
    for case in cases:
        assert smoke.FORBIDDEN_CASE_FIELDS.isdisjoint(case)


def test_smoke_validation_rejects_fake_ground_truth_and_fake_speech_coverage():
    payload = copy.deepcopy(_payload())
    payload["cases"][0]["expected_answer"] = "不能编造"
    with pytest.raises(smoke.ToolError, match="标准答案"):
        smoke.validate_cases(payload)

    payload = copy.deepcopy(_payload())
    speech = next(case for case in payload["cases"] if case["id"] == "speech_transcription")
    speech["fixture_required"] = False
    speech["dataset_capability"] = "atm_video"
    with pytest.raises(smoke.ToolError):
        smoke.validate_cases(payload)


def test_smoke_mechanism_signals_are_not_a_fact_verdict():
    case = next(
        item for item in smoke.validate_cases(_payload()) if item["id"] == "original_event_delivery"
    )
    result = {
        "answer": "一个事件和原片来源。",
        "attachments": [
            {
                "source_kind": "video_scene",
                "root_asset_id": "video-root",
                "asset_id": "scene-1",
                "source_start_sec": 1.5,
                "source_end_sec": 3.0,
            }
        ],
    }
    checks = smoke.mechanism_checks(case, result, [{"tool": "read_memory"}])
    assert checks["manual_verdict_required"] is True
    assert checks["expected_source_kind_observed"] is True
    assert checks["expected_tool_observed"] is True
    assert checks["locator_observed"] is True
    assert checks["distinct_video_roots"] == ["video-root"]
    record = {
        "case": case,
        "status": "complete",
        "termination_reason": "answered",
        "wall_clock_ms": 12.3,
        "answer": result["answer"],
        "mechanism_checks": checks,
        "error": None,
    }
    markdown = smoke.manual_markdown([record], generated_at="now")
    assert "人工结论：待填写" in markdown
    assert "正确 / 不正确 / 机制失败" in markdown
    assert "一个事件和原片来源。" in markdown


def _result(score: Any, purpose: str = "open", status: str = "completed") -> dict[str, Any]:
    return {
        "profile_id": "atm_qs_v1",
        "status": status,
        "score": score,
        "max_score": 1,
        "purpose": purpose,
        "reason": "",
    }


def _row(qa_id: str, media_type: str, *, source_qa_id: str = "") -> dict[str, Any]:
    return {
        "qa_id": qa_id,
        "source_qa_id": source_qa_id or qa_id,
        "question": "机制问题",
        "answer": "参考答案不参与本比较",
        "retrieval_media_refs": [{"media_type": media_type, "media_id": f"{qa_id}.bin"}],
        "answer_evidence_media_refs": [{"media_type": media_type, "media_id": f"{qa_id}.bin"}],
        "evaluation": {"scorer": "atm_open", "applies_to_turn": 0},
    }


def _item(qa_id: str, predicted: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "qa_id": qa_id,
        "runtime_turns": [{"answer": "答案全文"}],
        "predicted_media": predicted or [],
    }


def _batch(batch_id: str, *, judge_model: str = "judge-model") -> dict[str, Any]:
    return {
        "batch_id": batch_id,
        "profile_id": "atm_qs_v1",
        "rule_version": "scoring-2026.11.12-v5",
        "config": {
            "use_gt_images": False,
            "use_gt_metadata": False,
            "atm_input_version": "native_v2",
            "prompts": {"open": "prompt"},
        },
        "judge": {"provider_id": "judge", "model": judge_model, "url": "http://judge"},
        "qa_definition_sha256": "qa-sha",
        "qa_snapshot_sha256": "snapshot-sha",
    }


def _state(
    run_id: str,
    batch_id: str,
    scores: dict[str, dict[str, Any]],
    *,
    judge_model: str = "judge-model",
) -> dict[str, Any]:
    rows = [
        _row("img-1", "image", source_qa_id="src-1"),
        _row("img-2", "image", source_qa_id="src-2"),
        _row("vid-1", "video", source_qa_id="src-3"),
    ]
    batch = _batch(batch_id, judge_model=judge_model)
    return {
        "run_id": run_id,
        "qa_snapshot": {
            "qa_set": "atm-media-main-631q",
            "rows": rows,
            "definition_sha256": "qa-sha",
        },
        "items": [
            _item("img-1"),
            _item("img-2"),
            _item(
                "vid-1",
                [
                    {
                        "media_type": "video",
                        "asset_id": "video-root",
                        "media_id": "video-root",
                        "source_keyframe_asset_id": "frame-a",
                    },
                    {
                        "media_type": "video",
                        "asset_id": "video-root",
                        "media_id": "video-root",
                        "source_keyframe_asset_id": "frame-b",
                    },
                    {"media_type": "image", "asset_id": "image-1"},
                ],
            ),
        ],
        "scoring_batches": [batch],
        "scoring_results": {
            f"{batch_id}:{qa_id}:0": result for qa_id, result in scores.items()
        },
    }


def _write_run(root: Path, name: str, state: dict[str, Any]) -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "run.json").write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    return directory


def _matrix(
    baseline: Path,
    candidate: Path,
    *,
    mode: str = "atm",
) -> dict[str, Any]:
    return {
        "mode": mode,
        "seed": 7,
        "bootstrap": 200,
        "comparisons": [
            {
                "id": "test",
                "baseline_run": str(baseline),
                "candidate_run": str(candidate),
                "scoring_profile": "atm_qs_v1",
                "cluster_key": "source_qa_id",
            }
        ],
    }


def test_atm_comparison_partitions_media_and_invalid_not_zero(tmp_path: Path):
    baseline = _write_run(
        tmp_path / "runs",
        "baseline",
        _state(
            "baseline",
            "score-base",
            {
                "img-1": _result(1),
                "img-2": _result(0),
                "vid-1": _result(1),
            },
        ),
    )
    candidate = _write_run(
        tmp_path / "runs",
        "candidate",
        _state(
            "candidate",
            "score-cand",
            {
                "img-1": _result(1),
                "img-2": _result(None, status="failed"),
                "vid-1": _result(1),
            },
        ),
    )
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps(_matrix(baseline, candidate)), encoding="utf-8")
    out = tmp_path / "out"
    assert compare.main(["--matrix", str(matrix), "--out", str(out)]) == 0
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    entry = report["comparisons"][0]
    assert entry["mode"] == "atm"
    assert entry["identity"]["comparable"] is True
    assert entry["partition_checks"]["ok"] is True
    full = entry["candidate"]["partitions"]["full"]
    assert full["rows_present"] == 3
    assert full["scored_valid"] == 2
    assert full["invalid_scores"] == 1
    assert full["invalid_score_ids"] == ["img-2"]
    # 无效题被排除而不是当 0：QS 仍是 1.0，不是 2/3。
    assert full["qs"] == 1.0
    assert full["binary_accuracy"] == 1.0
    assert entry["candidate"]["partitions"]["image"]["rows_present"] == 2
    assert entry["candidate"]["partitions"]["video"]["rows_present"] == 1
    video_media = entry["candidate"]["media"]["video"]
    assert video_media["delivered_video_refs"] == 2
    assert video_media["video_root_media"] == 1
    assert video_media["keyframe_refs_collapsed"] == 2
    assert video_media["delivered_image_refs"] == 1
    assert entry["paired"]["full"]["pairs"] == 2
    assert entry["paired"]["full"]["unpaired_or_invalid"] == 1
    assert "QS 与二元正确率是两个定义" in " ".join(entry["notes"])


def test_atm_identity_mismatch_is_reported_not_hidden(tmp_path: Path):
    baseline = _write_run(
        tmp_path / "runs",
        "baseline",
        _state(
            "baseline",
            "score-base",
            {"img-1": _result(1)},
            judge_model="other-judge",
        ),
    )
    candidate = _write_run(
        tmp_path / "runs",
        "candidate",
        _state("candidate", "score-cand", {"img-1": _result(1)}),
    )
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps(_matrix(baseline, candidate)), encoding="utf-8")
    out = tmp_path / "out"
    assert compare.main(["--matrix", str(matrix), "--out", str(out)]) == 0
    entry = json.loads((out / "report.json").read_text(encoding="utf-8"))["comparisons"][0]
    assert entry["identity"]["comparable"] is False
    assert all(decision == "identity_mismatch" for decision in entry["decisions"].values())


def test_atm_ambiguous_batches_require_explicit_freeze(tmp_path: Path):
    state = _state("r", "score-a", {"img-1": _result(1)})
    state["scoring_batches"].append(_batch("score-b", judge_model="another-judge"))
    with pytest.raises(compare.CompareError, match="显式冻结"):
        compare._select_atm_batch(
            state, batch_id="", label="candidate", profile="atm_qs_v1"
        )


def test_legacy_results_jsonl_input_still_works(tmp_path: Path):
    baseline = tmp_path / "old"
    candidate = tmp_path / "new"
    baseline.mkdir()
    candidate.mkdir()
    (baseline / "results.jsonl").write_text(
        json.dumps(
            {
                "qa_id": "q1",
                "judge": {"score": 2},
                "retrieval_recall": 0.5,
                "wall_clock_ms": 10,
                "turn_status": "complete",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (candidate / "results.jsonl").write_text(
        json.dumps(
            {
                "qa_id": "q1",
                "judge": {"score": 1},
                "retrieval_recall": 0.75,
                "wall_clock_ms": 20,
                "turn_status": "complete",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    matrix = tmp_path / "matrix.json"
    matrix.write_text(
        json.dumps(
            {
                "comparisons": [
                    {
                        "id": "legacy",
                        "baseline_run": str(baseline),
                        "candidate_run": str(candidate),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out"
    assert compare.main(["--matrix", str(matrix), "--out", str(out)]) == 0
    entry = json.loads((out / "report.json").read_text(encoding="utf-8"))["comparisons"][0]
    assert entry["mode"] == "legacy"
    assert entry["baseline"]["answer_quality"] == 1.0
    assert entry["candidate"]["answer_quality"] == 0.5
    assert entry["baseline"]["retrieval_recall"] == 0.5
    assert (out / "report.md").is_file()
