"""Synthetic campaign scoring contracts. No judge network, corpus, or model is required."""

import json

import pytest
from atmbench import score
from atmbench.inputs import read_json, save, sha256

GOLD = {"id": "test-open", "qtype": "open_end", "question": "什么颜色？", "answer": "红色"}
URL = "https://judge.invalid/v1"


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    root, out = tmp_path / "freeze", tmp_path / "run"
    gold = root / "evaluator_private/main.jsonl"
    gold.parent.mkdir(parents=True)
    gold.write_text(json.dumps(GOLD) + "\n", encoding="utf-8")
    monkeypatch.setitem(score.GOLD_HASH, "main", sha256(gold))
    save(
        out / "questions/main/test-open.json",
        {
            "id": GOLD["id"],
            "question": GOLD["question"],
            "attempts": [{"state": "answered", "answer": "红色"}],
        },
    )
    return root, out


def test_cloud_offline_failed_or_changed_model_and_answer(campaign, monkeypatch):
    root, out = campaign
    cache = out / "scores/main/test-open.json"
    calls = []

    def judge(url, model, prompt):
        calls.append(model)
        return {"A": '{"accuracy":true}', "B": "incorrect", "C": '{"accuracy":false}'}[model]

    monkeypatch.setattr(score, "_ask", judge)

    def run(model=None):
        return score.grade(root, "main", out, judge_url=URL if model else None, judge_model=model)["main"]

    assert run()["states"] == {"judge_pending": 1}
    assert run("A")["tracks"]["official_raw"]["full_mean"] == 1
    valid = read_json(cache)
    assert valid["scoring_version"] == score.SCORING_VERSION
    assert run("B")["states"] == {"judge_error": 1}
    assert read_json(out / "scores/main-coverage.json")[0]["state"] == "judge_error"
    assert read_json(cache) == valid
    restored = run()
    assert restored["judges"] == [{"url": URL, "model": "A", "scored": 1}]
    assert all(track["full_mean"] == 1 for track in restored["tracks"].values())

    assert run("C")["tracks"]["official_raw"]["full_mean"] == 0
    assert run("A")["tracks"]["official_raw"]["full_mean"] == 1
    assert run("C")["tracks"]["official_raw"]["full_mean"] == 0
    assert calls == ["A", "B", "C"]
    cache.unlink()
    assert run()["states"] == {"scored": 1}

    record_path = out / "questions/main/test-open.json"
    record = read_json(record_path)
    record["attempts"].append({"state": "partial_answer", "answer": "红色", "turn_id": "new-turn"})
    save(record_path, record)
    assert run()["states"] == {"scored": 1}
    record["attempts"].append({"state": "answered", "answer": "另一份答案"})
    save(record_path, record)
    assert run()["tracks"]["official_raw"]["scored"] == 0
    assert run("B")["states"] == {"judge_error": 1}
    assert read_json(out / "scores/main-coverage.json")[0]["state"] == "judge_error"
    assert run()["states"] == {"judge_pending": 1}


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        "",
        "incorrect",
        "乱码",
        "502 Bad Gateway",
        '{"accuracy":"false"}',
        '{"accuracy":true,"parse_fallback":true}',
        'broken {"accuracy":false} output',
        ' {"accuracy": true',
        '{"error":"temporarily unavailable"}',
    ],
)
def test_natural_language_or_malformed_verdict_never_counts(invalid):
    with pytest.raises(ValueError):
        score.score_answer(GOLD, {"answer": "红色"}, lambda _: invalid)


def test_valid_fenced_json_negative_is_a_score():
    item = score.score_answer(GOLD, {"answer": "蓝色"}, lambda _: '```json\n{"accuracy":false}\n```')
    assert item["state"] == "scored"
    assert [item[t] for t in score.TRACKS] == [0.0, 0.0, 0.0]


def test_known_answer_reference_extra_support_email_and_actual_deliveries_are_distinct():
    gold = {
        "qtype": "list_recall",
        "answer": "20240101_120000",
        "question": "找照片",
        "evidence_ids": ["20240101_120000", "email202410070004"],
    }
    attempt = {
        "answer": "照片是rs_A:h1。",
        "answer_aliases": {"rs_A:h1": "20240101_120000", "h1": "20240101_120000"},
        "selected_source_ids": ["email202410070004"],
    }
    item = score.score_answer(gold, attempt)
    assert [item[t] for t in score.TRACKS] == [0.0, 1.0, 0.0]
    for answer in ("rs_OTHER:h1", "h10", "not_h1", "rs_A:h10"):
        item = score.score_answer(gold, {**attempt, "answer": answer})
        assert item["official_id_corrected"] == 0
    item = score.score_answer(gold, {**attempt, "unmapped_attachments": ["unknown"]})
    assert item["delivered_id"] is None
    assert item["official_id_corrected"] == 1
    assert item["state"] == "unmapped_delivery"
    mail = score.score_answer({**gold, "answer": "email202410070004"}, attempt)
    assert [mail[t] for t in score.TRACKS] == [0.0, 0.0, 1.0]


def test_old_fallback_is_rejected_and_strict_legacy_receipt_migrates(campaign, monkeypatch):
    root, out = campaign
    cache = out / "scores/main/test-open.json"
    attempt = read_json(out / "questions/main/test-open.json")["attempts"][0]
    old_basis = score._digest([attempt, score.GOLD_HASH["main"], score.official.UPSTREAM_COMMIT, [URL, "A"]])
    old = {
        "id": GOLD["id"],
        "qtype": GOLD["qtype"],
        "basis": old_basis,
        "state": "scored",
        **dict.fromkeys(score.TRACKS, 1.0),
    }
    save(cache, {**old, "judge_response": "general error"})
    monkeypatch.setattr(score, "_ask", lambda *_: "still invalid")
    args = {"judge_url": URL, "judge_model": "A"}
    assert score.grade(root, "main", out, **args)["main"]["states"] == {"judge_error": 1}
    save(cache, {**old, "judge_response": '{"accuracy":true}'})
    assert score.grade(root, "main", out, **args)["main"]["states"] == {"scored": 1}
    assert read_json(cache)["legacy_basis"] == old_basis
    assert score.grade(root, "main", out)["main"]["tracks"]["official_raw"]["full_mean"] == 1
