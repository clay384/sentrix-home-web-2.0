"""Offline public-path campaign fixtures. No model endpoint or released answer is used."""

import json
from threading import Event

import httpx
import pytest
from atmbench.inputs import read_json
from atmbench.product import answer_one, ingest
from atmbench.readiness import check_profile
from atmbench.score import score_answer

from sentrix.infrastructure.assistant.model_receipts import post_with_receipt


def test_resume_after_lost_start_response_reuses_original_turn(tmp_path):
    events = []
    question = {"id": "test-id", "question": "交付会议原件"}

    def server(req):
        path = req.url.path
        events.append((req.method, path))
        if path.endswith("/conversations"):
            return httpx.Response(201, json={"id": "c1"})
        if path.endswith("c1/turns"):
            assert set(json.loads(req.content)) == {"message", "reasoning", "graph_enabled"}
            assert req.headers["Idempotency-Key"] == "atm-test-id-1"
            if events.count(("POST", path)) == 1:
                raise httpx.ReadTimeout("202 response lost")
            return httpx.Response(202, json={"turn_id": "original"})
        if path.endswith("/original"):
            return httpx.Response(
                200,
                json={
                    "result": {
                        "status": "complete",
                        "answer": "rs_A:h1",
                        "attachments": [
                            {"source_id": "email20240101001"},
                            {"root_asset_id": "video-root"},
                            {"asset_id": "image-original"},
                        ],
                        "trace": {
                            "source_handles": [{"token": "rs_A:h1", "root_asset_id": "video-root"}],
                            "answer_references": [{"handle": "evidence-only"}],
                        },
                    }
                },
            )
        official = "20240101_120000" if "video-root" in path else "20240102_110000"
        return httpx.Response(200, json={"source_ids": [official]})

    ids = {"email20240101001", "20240101_120000", "20240102_110000"}
    with httpx.Client(base_url="http://unit/api/v1/", transport=httpx.MockTransport(server)) as client:

        def run():
            return answer_one(
                client,
                "album",
                tmp_path,
                "hard",
                question,
                ids,
                timeout=4,
                reasoning=True,
                retry_failed=False,
            )

        with pytest.raises(httpx.ReadTimeout):
            run()
        assert run() == "answered"
        count = len(events)
        assert run() == "answered" and len(events) == count
    attempt = read_json(tmp_path / "questions/hard/test-id.json")["attempts"][0]
    assert attempt["turn_id"] == "original" and set(attempt["selected_source_ids"]) == ids
    assert attempt["answer_aliases"] == {"rs_A:h1": "20240101_120000"}
    assert events.count(("POST", "/api/v1/assistant/conversations")) == 1


def test_batch_submits_before_wait_and_preserves_original_names(tmp_path):
    import hashlib

    data = b"original"
    source = tmp_path / "content-hash-file.mp4"
    source.write_bytes(data)
    items = [
        {
            "modality": "video",
            "asset_path": str(source),
            "source_filename": "video-1.mp4",
            "source_id": "video-1",
            "source_sha256": hashlib.sha256(data).hexdigest(),
        },
        {"modality": "email", "source_id": "email-1", "source_sha256": "record-hash", "detail": "会议内容"},
    ]
    manifest = tmp_path / "sources.jsonl"
    manifest.write_text("\n".join(map(json.dumps, items)))
    calls = []

    def handler(req):
        calls.append(req.method)
        if req.method == "POST":
            if len(calls) == 1:
                assert b'filename="video-1.mp4"' in req.content
            return httpx.Response(202, json={"operation_id": "o" + str(len(calls))})
        return httpx.Response(200, json={"operation_id": req.url.path.split("/")[-1], "status": "ready"})

    with httpx.Client(base_url="http://unit/api/v1/", transport=httpx.MockTransport(handler)) as client:
        assert ingest(client, manifest, None, "a", tmp_path / "run", workers=1, timeout=3) == {"ready": 2}
        assert calls == ["POST", "POST", "GET", "GET"]
        ingest(client, manifest, None, "a", tmp_path / "run", workers=1, timeout=3)
        assert calls.count("POST") == 2


def test_official_tracks_keep_text_and_delivered_ids_separate():
    gold = {"qtype": "list_recall", "question": "找原件", "answer": "20240101_120000"}
    attempt = {
        "answer": "rs_X:h1",
        "answer_aliases": {"rs_X:h1": "20240101_120000"},
        "selected_source_ids": ["20240202_080000"],
    }
    score = score_answer(gold, attempt)
    assert [score[k] for k in ("official_raw", "official_id_corrected", "delivered_id")] == [0, 1, 0]
    assert score_answer({**gold, "qtype": "open_end"}, attempt)["state"] == "judge_pending"
    assert (
        score_answer({**gold, "qtype": "open_end"}, attempt, lambda _: '{"accuracy":true}')["official_raw"]
        == 1
    )
    assert (
        score_answer({**gold, "qtype": "number", "answer": "2"}, {**attempt, "answer": "2"})["official_raw"]
        == 1
    )


def test_model_receipt_recovers_after_observer_timeout_without_another_post(tmp_path):
    release, sent = Event(), []

    def cloud(url, **kw):
        sent.append(kw["headers"]["Idempotency-Key"])
        release.wait(3)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    def request(wait):
        return post_with_receipt(
            tmp_path,
            turn_id="turn-1",
            url="http://mock/v1/chat/completions",
            payload={"model": "stub"},
            headers={},
            wait_s=wait,
            provider_s=5,
            poll_s=0.005,
            send=cloud,
        )

    with pytest.raises(httpx.ReadTimeout, match="pending"):
        request(0.02)
    release.set()
    assert request(1).json()["choices"][0]["message"]["content"] == "ok"
    assert len(sent) == 1


def test_profile_checks_models_and_capacity_before_import():
    info = {
        "api_version": "1.0",
        "scope_binding": {"status": "bound", "matches": True},
        "video_asr_configured": True,
        "embedding": {
            "scheme": "wemm9b",
            "model": "tencent/WeMM-Embedding-9B",
            "dimension": 4096,
            "fingerprint": "abc",
        },
        "reranker": {"model": "Qwen/Qwen3-VL-Reranker-2B"},
        "storage": {"free_bytes": 100, "min_free_bytes": 90, "used_bytes": 0, "quota_bytes": 10000},
    }
    check_profile(info)
    with pytest.raises(ValueError, match="insufficient storage"):
        check_profile(info, remaining_bytes=20, ingest=True)
    info["embedding"]["dimension"] = 2048
    with pytest.raises(ValueError, match="not bound"):
        check_profile(info)


def test_campaign_rejects_empty_changed_or_partial_serving_scope():
    import hashlib

    from atmbench.readiness import check_sources

    info = {
        "api_version": "1.0",
        "embedding": {
            "scheme": "wemm9b",
            "model": "tencent/WeMM-Embedding-9B",
            "dimension": 4096,
            "fingerprint": "abc",
        },
        "reranker": {"model": "Qwen/Qwen3-VL-Reranker-2B"},
        "scope_binding": {"status": "empty"},
    }
    with pytest.raises(ValueError, match="bound scope"):
        check_profile(info)
    info["scope_binding"] = {"status": "bound", "matches": False}
    with pytest.raises(ValueError, match="another embedding"):
        check_profile(info)
    info.update(scope_source_count=2, scope_source_ids_sha256=hashlib.sha256(b"a\nb\n").hexdigest())
    check_sources(info, {"b", "a"})
    with pytest.raises(ValueError, match="original source IDs"):
        check_sources(info, {"c", "a"})


@pytest.mark.parametrize("hold,expected", [(None, "partial_answer"), ("unknown", "model_receipt_hold")])
def test_retry_partial_preserves_previous_attempt_and_holds_uncertain_billing(tmp_path, hold, expected):
    posts = []

    def handler(req):
        if req.method == "POST":
            posts.append(req.url.path)
            return httpx.Response(202, json={"id": "chat", "turn_id": "turn-" + str(len(posts))})
        trace = {"model_receipt_hold": {"receipt_id": "abc", "state": hold}} if hold else {}
        return httpx.Response(
            200, json={"result": {"status": "partial", "answer": "incomplete", "trace": trace}}
        )

    question = {"id": "example", "question": "find my email"}
    with httpx.Client(base_url="http://unit/", transport=httpx.MockTransport(handler)) as client:
        for retry in [False, True]:
            assert (
                answer_one(
                    client,
                    "a",
                    tmp_path,
                    "main",
                    question,
                    set(),
                    timeout=2,
                    reasoning=True,
                    retry_failed=retry,
                )
                == expected
            )
    record = read_json(tmp_path / "questions/main/example.json")
    assert [a["attempt"] for a in record["attempts"]] == ([1] if hold else [1, 2])
    assert len(posts) == (2 if hold else 4)
